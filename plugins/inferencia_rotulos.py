"""Extensão de exemplo (ataque): inferência das contagens de rótulos do cliente-alvo.

Pelo delta do viés da camada de saída, o servidor estima quantas amostras de cada classe o
cliente tem: em lote completo, db = -lr * soma_t (p_medio_t - y_medio), logo
y_medio = p_medio + db / (lr * passos). A identidade segue Geng et al. [44] e, para vários
passos locais, Dimitrov et al. [45]; para uma amostra se reduz à regra do iDLG [6]. O erro vem
de estimar p_medio: com prior "uniform" o servidor supõe 1/10 por classe; com "public" ele usa
a predição média do modelo global numa amostra pública (dados que o servidor tem).

Funciona sobre o delta visto em claro ou isolado dos agregados (regime aggregate, com modelo
congelado). Controle: a mesma estimativa feita sobre o delta de outro cliente, comparada às
contagens do alvo; o ganho é o controle menos o ataque (em rótulos errados).

Serve de modelo para escrever um ataque: uma classe com prepare (recebe RunContext),
observe (recebe só RoundObservation, o que o servidor vê) e finalize (ataca e se mede contra a
verdade), e uma função registrada com @register_attack. Nenhum arquivo da plataforma muda.
"""

from __future__ import annotations

import numpy as np
import torch

from attacks.base import Attack
from attacks.common import UpdateCollector, infer_label_counts, local_steps_for
from experiments.catalog import Param, register_attack
from federated.state import vector_to_state


class LabelCountInference(Attack):
    name = "inferencia_rotulos"

    def __init__(self, target_client: int = 0, prior: str = "public", regime: str = "auto",
                 model_fn=None, num_classes: int = 10):
        if prior not in ("uniform", "public"):
            raise ValueError(f"prior desconhecido: {prior}")
        self.target_client = int(target_client)
        self.prior = prior
        self.regime = regime
        self.model_fn = model_fn
        self.num_classes = num_classes
        self._collector = UpdateCollector(target_client=target_client)
        self.artifacts: dict[str, np.ndarray] = {}

    # o runner define o início das observações pelo congelamento do modelo
    @property
    def start_round(self) -> int:
        return self._collector.start_round

    @start_round.setter
    def start_round(self, value: int) -> None:
        self._collector.start_round = int(value)

    def prepare(self, run) -> None:
        tr = run.training
        self.lr, self.local_epochs, self.batch_size = tr["lr"], tr["local_epochs"], tr["batch_size"]
        self.public_data = run.public_data
        # verdade: só para a medição em finalize
        self._truth = {cid: np.bincount(np.asarray(y, dtype=int), minlength=self.num_classes)
                       for cid, (_, y) in run.client_data.items()}

    def observe(self, obs) -> None:
        self._collector.observe(obs)

    def propose_participants(self, round_idx, available, history):
        return self._collector.propose_participants(round_idx, available, history)

    def live_metrics(self, ground_truth) -> dict:
        return self._collector.live_metrics(ground_truth)

    def _mean_prediction(self, base_state: dict) -> np.ndarray | None:
        if self.prior == "uniform" or self.public_data is None or self.model_fn is None:
            return None
        model = self.model_fn()
        model.load_state_dict(base_state)
        model.eval()
        with torch.no_grad():
            x = torch.as_tensor(np.asarray(self.public_data[:1000]), dtype=torch.float32)
            return torch.softmax(model(x), dim=1).mean(dim=0).numpy()

    def _estimate(self, client: int, regime: str) -> tuple[np.ndarray, dict]:
        delta, base, meta = self._collector.update_of(client, regime)
        n = self._collector.num_samples[client]
        steps, _ = local_steps_for(n, self.local_epochs, self.batch_size)
        state = vector_to_state(np.asarray(delta, dtype=np.float64), base)
        return infer_label_counts(state, n, steps, self.lr, self._mean_prediction(base)), meta

    def finalize(self, ground_truth) -> dict:
        t = self.target_client
        regime = self._collector.resolve_regime(self.regime)
        res: dict = {"attack": self.name, "target_client": t, "regime": regime, "prior": self.prior}
        try:
            est, meta = self._estimate(t, regime)
        except ValueError as exc:  # ex.: modelo sem viés treinável (LoRA), alvo nunca observado
            res["error"] = str(exc)
            return res
        res.update(meta)
        truth = self._truth[t]
        n = int(truth.sum())
        errors = int(np.abs(est - truth).sum() // 2)  # amostras atribuídas à classe errada
        res.update(label_errors=errors, label_error_frac=errors / max(1, n),
                   label_counts_exact=bool(np.array_equal(est, truth)), num_samples=n)
        self.artifacts["label_counts_estimated"] = est.astype(np.int64)
        self.artifacts["label_counts_true"] = truth.astype(np.int64)
        for c in sorted(self._collector.num_samples):
            if c == t:
                continue
            try:
                est_c, _ = self._estimate(c, regime)
            except ValueError:
                continue
            if np.array_equal(est_c, est):  # mesmo delta estimado (ex.: lote fixo de clientes)
                continue
            ctrl = int(np.abs(est_c - truth).sum() // 2)
            res.update(control_client=c, label_errors_control=ctrl, gain_label_errors=ctrl - errors)
            break
        return res


def _validate(cfg: dict):
    warnings = []
    server = cfg.get("server") or {}
    if (cfg.get("model") or {}).get("name") == "lora_mlp":
        warnings.append("o LoRA não treina o viés da saída: não há o que inferir (o ataque registra erro)")
    if server.get("observation", "individual") != "individual" and not (
            server.get("keep_global_fixed") or server.get("freeze_after_round")):
        warnings.append("observação agregada ou parcial sem modelo congelado: o delta do alvo só é obtido se o "
                        "servidor o vir em claro ou se ele for o único escondido na rodada")
    data = cfg.get("data") or {}
    if data.get("batch_size", 16) < data.get("samples_per_client", 0):
        warnings.append("minilotes menores que o cliente: a identidade do viés vale só aproximadamente")
    return [], warnings


def _summary(att: dict) -> str:
    if "error" in att:
        return f"erro: {att['error']}"
    line = f"regime={att.get('regime')} rótulos errados={att.get('label_errors')} de {att.get('num_samples')}"
    if att.get("label_errors_control") is not None:
        line += f" (controle {att['label_errors_control']})"
    return line


@register_attack(
    "inferencia_rotulos",
    label="Inferência das contagens de rótulos",
    description="Estima quantas amostras de cada classe o cliente-alvo tem, pelo delta do viés da "
                "camada de saída. Funciona sobre o delta em claro ou isolado dos agregados.",
    references="Geng et al. [44]; Dimitrov et al. [45]; iDLG [6] para uma amostra",
    params=(
        Param("target_client", "Cliente-alvo", "int", 0, min=0, max=999),
        Param("prior", "Predição média suposta", "choice", "public", choices=("public", "uniform"),
              help="public: predição média do modelo global numa amostra pública; uniform: 1/10 por classe"),
        Param("regime", "Regime de observação", "choice", "auto", choices=("auto", "individual", "aggregate"),
              advanced=True),
    ),
    validate=_validate,
    summarize=_summary,
    proposes_participants=True,
)
def build(cfg: dict, ctx):
    return LabelCountInference(target_client=cfg.get("target_client", 0), prior=cfg.get("prior", "public"),
                               regime=cfg.get("regime", "auto"), model_fn=ctx.model_fn)
