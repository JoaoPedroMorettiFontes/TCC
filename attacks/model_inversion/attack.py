"""Ataque de inversão de modelo como componente plugável da plataforma.

Entrada do ataque (o que o servidor consegue legitimamente obter):
  - regime "individual": delta pós-defesa do cliente-alvo (última rodada em que
    participou) somado ao estado global daquela rodada;
  - regime "aggregate": contribuição do cliente isolada dos agregados (G_hat), somada ao
    estado global distribuído. Exige modelo global fixo (a plataforma registra se o estado
    global variou entre rodadas) e uma extensão que faça o isolamento, como
    plugins/contribution_isolation;
  - regime "global": o próprio modelo global da última rodada observada. O servidor sempre o
    tem em claro, qualquer que seja a defesa sobre as atualizações: agregação segura e cifra
    homomórfica escondem os deltas, não o modelo. O controle, aqui, é o modelo inicial, antes
    do treino.
Com "auto": individual se o servidor viu o delta do alvo; senão, aggregate se houver quem isole
contribuições; senão, global.

Imagens reais do cliente (evaluation_data) são usadas somente em finalize(), para
medir a qualidade da reconstrução; nenhuma etapa do ataque as lê antes.
"""

from __future__ import annotations

import numpy as np

from attacks.base import Attack
from attacks.common import NO_ISOLATION, known_updates, live_isolation_metrics, new_isolation
from attacks.model_inversion.inversion import (
    best_match_metrics,
    class_match_metrics,
    invert_loss_based,
    invert_naive,
)
from evaluation.metrics import recovery_metrics
from experiments import progress
from federated.state import state_to_vector, vector_to_state
from federated.types import GroundTruth, RoundObservation

METHODS = ("loss", "naive")
REGIMES = ("auto", "individual", "aggregate", "global")
# medidas agregadas entre classes (média), com ganho sobre o controle
METRICS = ("mse", "psnr", "ssim", "corr_class", "class_hit")


class ModelInversionAttack(Attack):
    name = "model_inversion"

    def __init__(
        self,
        model_fn,
        target_client: int,
        target_classes: list[int] | None = None,
        methods: tuple = METHODS,
        regime: str = "auto",
        seed: int = 0,
        loss_params: dict | None = None,
        naive_params: dict | None = None,
        controls: bool = True,
    ):
        for m in methods:
            if m not in METHODS:
                raise ValueError(f"método de inversão desconhecido: {m}")
        if regime not in REGIMES:
            raise ValueError(f"regime desconhecido: {regime}")
        self.model_fn = model_fn
        self.target_client = int(target_client)
        self.target_classes = list(range(10)) if target_classes is None else list(target_classes)
        self.methods = tuple(methods)
        self.regime = regime
        self.seed = seed
        self.loss_params = loss_params or {}
        self.naive_params = naive_params or {}
        # controles: (i) inversão do estado global sem a contribuição do cliente (no regime
        # global, do modelo inicial, sem treino) e (ii) imagem em branco; sem eles a SSIM (que
        # favorece imagens vazias) não permite dizer quanto da reconstrução vem do cliente
        self.controls = controls
        self.start_round = 0  # rodadas anteriores (aquecimento) são ignoradas
        self.evaluation_data: tuple[np.ndarray, np.ndarray] | None = None
        # imagens reconstruidas (e melhor correspondência real) para inspeção visual;
        # salvas pelo runner em attack_artifacts.npz
        self.artifacts: dict[str, np.ndarray] = {}

        # isolamento multi-rodada, se o regime puder usá-lo e houver extensão que o ofereça
        self._isolation = new_isolation(target_client) if regime in ("auto", "aggregate") else None
        self._individual: list[tuple[int, np.ndarray, dict]] = []
        self._global_states: list[dict] = []
        self._initial_state: dict | None = None  # antes do treino: controle do regime global
        self._observed_mode: str | None = None

    def prepare(self, run) -> None:
        """Dados reais do alvo, só para a medição em finalize() (attacks/base.py, RunContext)."""
        x, y = run.client_data[self.target_client]
        self.set_evaluation_data(x, y)

    def set_evaluation_data(self, x: np.ndarray, y: np.ndarray) -> None:
        """Amostras reais do cliente-alvo, para medição em finalize() (verdade fundamental)."""
        self.evaluation_data = (np.asarray(x), np.asarray(y))
        self._class_means = {int(c): self.evaluation_data[0][self.evaluation_data[1] == c].mean(axis=0)
                             for c in np.unique(self.evaluation_data[1])}

    def observe(self, obs: RoundObservation) -> None:
        if self._initial_state is None:
            self._initial_state = obs.global_state
        if obs.round_idx < self.start_round:
            return
        self._observed_mode = obs.mode
        if obs.global_state is not None:
            self._global_states.append(obs.global_state)
        if obs.aggregate_vector is not None and self._isolation is not None:
            self._isolation.observe(obs)
        known = known_updates(obs)
        if self.target_client in known:
            self._individual.append((obs.round_idx, np.array(known[self.target_client]), obs.global_state))

    def propose_participants(self, round_idx, available, history):
        if self._isolation is None:
            return None
        return self._isolation.propose_participants(round_idx, available, history)

    def live_metrics(self, ground_truth) -> dict:
        return live_isolation_metrics(self._isolation, self.target_client, ground_truth, self.start_round)

    def _resolve_regime(self) -> str:
        if self.regime != "auto":
            return self.regime
        if self._individual:
            return "individual"
        return "aggregate" if self._isolation is not None else "global"

    def _global_fixed(self) -> bool | None:
        if len(self._global_states) < 2:
            return None
        ref = state_to_vector(self._global_states[0])
        return all(
            np.array_equal(ref, state_to_vector(s)) for s in self._global_states[1:]
        )

    def _target_weights(self) -> tuple[dict, dict, str, dict]:
        """(estado local estimado, estado global base, regime, metadados) do cliente-alvo."""
        regime = self._resolve_regime()
        meta: dict = {"regime": regime, "global_fixed": self._global_fixed()}
        if regime == "individual":
            if not self._individual:
                raise ValueError("cliente-alvo nunca observado individualmente")
            round_idx, delta, base = self._individual[-1]
            meta["source_round"] = round_idx
        elif regime == "global":
            base = self._initial_state
            return self._global_states[-1], base, regime, meta
        else:
            if self._isolation is None:
                raise ValueError(NO_ISOLATION)
            g_hat, _ = self._isolation.solve()
            delta = g_hat[self.target_client]
            base = self._global_states[0]
            meta["isolation_rank"] = int(np.linalg.matrix_rank(self._isolation.solve()[1]))
        return vector_to_state(state_to_vector(base) + delta, base), base, regime, meta

    def _invert_model(self, model, record_artifacts: bool, tag: str = "alvo") -> dict:
        """Roda os métodos em todas as classes-alvo; devolve {classe: {método: registro}}."""
        out: dict = {}
        for cls in self.target_classes:
            entry: dict = {}
            references = None
            if self.evaluation_data is not None:
                x, y = self.evaluation_data
                references = x[y == cls]
                entry["num_reference_samples"] = int(len(references))
            for method in self.methods:
                progress.emit("phase", name=f"{tag}: inversão {method}, classe {cls}")
                live = {"tag": tag, "cls": int(cls), "method": method}
                frames: list = []
                if method == "loss":
                    image, info = invert_loss_based(model, cls, progress_info=live, frames=frames,
                                                    **self.loss_params)
                else:
                    image, info = invert_naive(
                        model, cls, seed=self.seed + 7919 * (cls + 1), progress_info=live, frames=frames,
                        **self.naive_params
                    )
                # etapas da imagem se formando (attacks/visual.py): a interface as mostra num deslizante
                self.artifacts[f"{'control__' if tag == 'controle' else ''}frames__{method}__{cls}"] = np.stack(frames)
                record = dict(info)
                if record_artifacts:
                    self.artifacts[f"recon__{method}__{cls}"] = image.astype(np.float32)
                elif tag == "controle":
                    # reconstrução do controle (modelo global sem o cliente): a interface a mostra ao
                    # lado da do alvo; imagens iguais = a inversão revela a classe, não o cliente
                    self.artifacts[f"control__recon__{method}__{cls}"] = image.astype(np.float32)
                if references is not None and len(references) > 0:
                    record.update(best_match_metrics(image, references))
                    record.update(class_match_metrics(image, self._class_means, cls))
                    if record_artifacts:
                        self.artifacts[f"match__{method}__{cls}"] = references[
                            record["match_index"]
                        ].astype(np.float32)
                entry[method] = record
            out[str(cls)] = entry
        return out

    def _blank_baseline(self) -> dict:
        """Métricas da imagem em branco contra a melhor correspondência real, por classe."""
        out: dict = {}
        if self.evaluation_data is None:
            return out
        x, y = self.evaluation_data
        for cls in self.target_classes:
            refs = x[y == cls]
            if len(refs):
                blank = np.zeros(refs.shape[1])
                out[str(cls)] = {**best_match_metrics(blank, refs),
                                 **class_match_metrics(blank, self._class_means, cls)}
        return out

    @staticmethod
    def _mean(values) -> float | None:
        vals = [v for v in values if v is not None and np.isfinite(v)]
        return float(np.mean(vals)) if vals else None

    def finalize(self, ground_truth: GroundTruth | None) -> dict:
        results: dict = {"attack": self.name, "target_client": self.target_client}
        if not self._global_states:
            results["error"] = "estado global não observado"
            return results

        try:
            state, base, regime, meta = self._target_weights()
        except ValueError as exc:
            results["error"] = str(exc)
            return results
        results.update(meta)
        if regime == "aggregate":
            g_hat, p_matrix = self._isolation.solve()
            results["P_rank"] = int(np.linalg.matrix_rank(p_matrix))
            results["P_condition"] = float(np.linalg.cond(p_matrix))
            results["num_rounds"] = int(p_matrix.shape[0])
            if ground_truth is not None:
                for kind in ("post", "pre"):
                    true = ground_truth.mean_vector(
                        self.target_client, kind=kind, min_round=self.start_round
                    )
                    if true is not None:
                        results[f"recovery_rel_l2_{kind}"] = recovery_metrics(
                            g_hat[self.target_client], true
                        )["rel_l2"]

        model = self.model_fn()
        model.load_state_dict(state)
        model.eval()
        per_class = self._invert_model(model, record_artifacts=True)

        control = None
        if self.controls:
            ctrl_model = self.model_fn()
            ctrl_model.load_state_dict(base)
            ctrl_model.eval()
            control = self._invert_model(ctrl_model, record_artifacts=False, tag="controle")
            for cls, entry in per_class.items():
                entry["control"] = control[cls]
            for cls, base_metrics in self._blank_baseline().items():
                per_class[cls]["blank"] = base_metrics
        results["per_class"] = per_class

        for method in self.methods:
            for tag, source in (("", per_class), ("_control", control)):
                if source is None:
                    continue
                recs = [e[method] for e in source.values() if method in e]
                conf = self._mean(r.get("final_confidence") for r in recs)
                if conf is not None:
                    results[f"mean_confidence_{method}{tag}"] = conf
                for metric in METRICS:
                    m = self._mean(r.get(metric) for r in recs)
                    if m is not None:
                        results[f"mean_{metric}_{method}{tag}"] = m
            if control is not None:  # ganho pareado por classe: ataque menos controle
                for metric in METRICS:
                    diffs = [
                        e[method][metric] - e["control"][method][metric]
                        for e in per_class.values()
                        if metric in e.get(method, {}) and metric in e["control"].get(method, {})
                    ]
                    g = self._mean(diffs)
                    if g is not None:
                        results[f"gain_{metric}_{method}"] = g
        for metric in METRICS:
            m = self._mean(e["blank"][metric] for e in per_class.values() if "blank" in e)
            if m is not None:
                results[f"mean_{metric}_blank"] = m
        return results
