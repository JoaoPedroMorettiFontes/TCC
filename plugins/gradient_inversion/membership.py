"""Inferência de pertencimento a partir da atualização de um cliente.

Inspirado no ataque por perda de Yeom et al. (IEEE CSF 2018), que compara a perda de UM
modelo num ponto com um limiar. Aqui o servidor tem dois modelos (o estado global distribuído
e o modelo do cliente, global + delta observado ou isolado), e o escore é uma perda calibrada
pelo modelo de referência: a queda da perda entre os dois.

    escore(x) = perda(modelo global, x) - perda(modelo global + delta, x)

Amostras de treino do cliente (membros) tendem a ter queda maior que amostras que ele não viu.
Métricas sem limiar fixo: AUC (probabilidade de um membro ter escore maior que um não membro,
via estatística U de Mann-Whitney) e vantagem máxima TPR - FPR sobre todos os limiares. A
vantagem é a do melhor limiar escolhido depois de ver os escores (oráculo), não a de um
adversário com limiar fixo (Definição 4 de Yeom et al.); com poucas amostras ela fica acima de
zero mesmo sem vazamento, por isso o controle (outro cliente) é a referência.
Membros e não membros só são usados na avaliação (finalize), nunca durante o ataque.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from federated.state import state_to_vector, vector_to_state


@torch.no_grad()
def _per_sample_loss(model_fn, state: dict, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    model = model_fn()
    model.load_state_dict(state)
    model.eval()
    logits = model(torch.as_tensor(np.asarray(x), dtype=torch.float32))
    return F.cross_entropy(logits, torch.as_tensor(np.asarray(y), dtype=torch.long),
                           reduction="none").numpy().astype(np.float64)


def auc_and_advantage(member_scores: np.ndarray, nonmember_scores: np.ndarray) -> tuple[float, float]:
    """(AUC com empates contando 1/2, vantagem max TPR - FPR)."""
    m = np.asarray(member_scores, dtype=np.float64)
    n = np.asarray(nonmember_scores, dtype=np.float64)
    if len(m) == 0 or len(n) == 0:
        return float("nan"), float("nan")
    greater = (m[:, None] > n[None, :]).sum()
    ties = (m[:, None] == n[None, :]).sum()
    auc = float((greater + 0.5 * ties) / (len(m) * len(n)))
    thresholds = np.unique(np.concatenate([m, n]))
    tpr = (m[None, :] >= thresholds[:, None]).mean(axis=1)
    fpr = (n[None, :] >= thresholds[:, None]).mean(axis=1)
    return auc, float(np.max(tpr - fpr))


def membership_metrics(
    model_fn, base_state: dict, delta: np.ndarray,
    members: tuple[np.ndarray, np.ndarray], nonmembers: tuple[np.ndarray, np.ndarray],
) -> dict:
    """AUC e vantagem do ataque por queda de perda para um delta (estimado) de cliente."""
    client_state = vector_to_state(state_to_vector(base_state) + np.asarray(delta, np.float64), base_state)
    scores = []
    for x, y in (members, nonmembers):
        scores.append(_per_sample_loss(model_fn, base_state, x, y)
                      - _per_sample_loss(model_fn, client_state, x, y))
    auc, adv = auc_and_advantage(scores[0], scores[1])
    return {"auc": auc, "advantage": adv,
            "member_score_median": float(np.median(scores[0])),
            "nonmember_score_median": float(np.median(scores[1])),
            # escores por amostra (queda de perda): o chamador os guarda como artefato, não no JSON
            "member_scores": np.asarray(scores[0], dtype=np.float64),
            "nonmember_scores": np.asarray(scores[1], dtype=np.float64)}
