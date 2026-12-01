"""Servidor ativo que adultera o modelo: módulo de impressão (Fowl et al., ICLR 2022 [18]).

Extensão explícita do modelo de ameaça (proposta, objetivo 5: servidor passivo x ativo). Até
aqui o servidor ativo só congelava o modelo e escolhia grupos; aqui ele altera os pesos que
envia aos clientes. O modelo global avaliado não muda: só o que os clientes recebem.

Construção (sobre a primeira camada densa de uma MLP, h neurônios):
  - todas as linhas de W1 iguais a m = (1/d, ..., 1/d): cada neurônio mede o brilho médio
    da imagem, b(x) = m . x;
  - viés b1_i = -c_i, com c_1 < ... < c_h nos quantis de b(x) numa amostra pública da mesma
    distribuição (hipótese do atacante: conhece a distribuição do brilho, não as amostras);
    o neurônio i fica ativo para as amostras com b(x) > c_i;
  - colunas da camada seguinte todas iguais a um vetor v: a derivada da perda em relação à
    saída de cada neurônio, g(x) = v . dL/dz2(x), é a mesma para todos.

Num passo de SGD em lote completo, para os neurônios ordenados por limiar:
  dW_i - dW_{i+1} = -lr/n * soma das amostras com c_i < b(x) <= c_{i+1} de g(x) x
  db_i - db_{i+1} = -lr/n * soma das mesmas amostras de g(x)
e a razão devolve x exatamente quando há uma única amostra na faixa. Com h faixas e n
amostras, colisões são raras para n bem menor que h (aniversário: ~ n^2 / 2h pares). Com vários
passos locais os pesos mudam entre passos e a reconstrução vira aproximação.

A acurácia relatada pela plataforma continua sendo a do modelo global honesto.
"""

from __future__ import annotations

import numpy as np
import torch

from attacks.gradient_inversion.update_matching import first_layer_keys


def brightness(x) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    return a.reshape(len(a), -1).mean(axis=1)


def thresholds_from_public(x_public, bins: int) -> np.ndarray:
    """Limiares crescentes nos quantis (i / (bins + 1)) do brilho de uma amostra pública."""
    qs = np.arange(1, bins + 1) / (bins + 1)
    return np.quantile(brightness(x_public), qs)


def _next_weight_key(state: dict, after: str, width: int) -> str:
    keys = list(state.keys())
    for k in keys[keys.index(after) + 1:]:
        t = state[k]
        if k.endswith("weight") and t.dim() == 2 and t.shape[1] == width:
            return k
    raise ValueError("não há camada densa depois da primeira: o módulo de impressão não se aplica")


def craft_imprint(state: dict, thresholds: np.ndarray, seed: int = 0) -> dict:
    """Estado adulterado: primeira camada mede brilho por faixas; a seguinte iguala colunas."""
    wk, bk = first_layer_keys(state)
    W = state[wk]
    h, d = W.shape
    if len(thresholds) != h:
        raise ValueError(f"{len(thresholds)} limiares para {h} neurônios")
    new = {k: v.detach().clone() for k, v in state.items()}
    new[wk] = torch.full_like(W, 1.0 / d)
    new[bk] = torch.as_tensor(-np.asarray(thresholds), dtype=W.dtype)
    nk = _next_weight_key(state, bk, h)
    rng = np.random.default_rng(seed)
    out_dim = new[nk].shape[0]
    v = torch.as_tensor(rng.standard_normal(out_dim) / np.sqrt(out_dim), dtype=new[nk].dtype)
    new[nk] = v[:, None].repeat(1, h)
    return new


def imprint_candidates(delta_state: dict, thresholds: np.ndarray, rel_eps: float = 1e-6):
    """Candidatos por faixa de brilho: (dW_i - dW_{i+1}) / (db_i - db_{i+1}).

    Retorna (candidatos [k, d] cortados em [0, 1], faixa de cada candidato, |db| da faixa).
    Faixas vazias (diferença desprezível) são descartadas.
    """
    wk, bk = first_layer_keys(delta_state)
    order = np.argsort(np.asarray(thresholds))
    dW = np.asarray(delta_state[wk], dtype=np.float64)[order]
    db = np.asarray(delta_state[bk], dtype=np.float64)[order]
    # faixa i: amostras com c_i < b(x) <= c_{i+1}; a última faixa é b(x) > c_h
    dWd = np.vstack([dW[:-1] - dW[1:], dW[-1:]])
    dbd = np.concatenate([db[:-1] - db[1:], db[-1:]])
    mags = np.abs(dbd)
    thr = max(1e-12, rel_eps * float(mags.max(initial=0.0)))
    bins = np.where(mags > thr)[0]
    if len(bins) == 0:
        return np.zeros((0, dW.shape[1])), bins, mags[bins]
    cands = dWd[bins] / dbd[bins, None]
    return np.clip(cands, 0.0, 1.0), bins, mags[bins]
