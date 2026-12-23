"""Ataque de inversão de gradientes como componente plugável da plataforma.

Reconstrói as amostras de treino do cliente-alvo a partir do delta que o servidor obtém:
diretamente (regime individual) ou pelo isolamento multi-rodada sob agregação segura,
DP ou HE (regime agregado). Métodos (ver update_matching.py):
  - "analytic": x = dW_j / db_j na primeira camada (Phong et al. 2018);
  - "matching": casamento de atualização com treino local desenrolado (Zhu et al. 2019;
    Geiping et al. 2020), com rótulos conhecidos (oráculo), inferidos pelo viés da
    saída (contagens como em Geng et al. 2021 e Dimitrov et al. 2022) ou otimizados;
  - "imprint": servidor ativo que ADULTERA o modelo enviado (Fowl et al. 2022, imprint.py):
    exige a capacidade server.model_manipulation e modelo congelado; é extensão explícita do
    modelo de ameaça, não um servidor que segue o protocolo.

Controles registrados (mesma lógica da inversão de modelo):
  - "_control": o mesmo ataque aplicado ao delta de OUTRO cliente (control_client) e
    avaliado contra as amostras do alvo. Mede quanto da semelhança vem do fato de serem
    dígitos do MNIST, e não de dados do alvo;
  - "_blank": imagem toda zero, avaliada nas duas escalas (pares um a um, como o casamento;
    melhor amostra de um candidato, como o analítico e o imprint);
  - "gain_*": ataque menos controle (por métrica; para o erro mse, controle menos ataque,
    de modo que ganho positivo sempre favorece o ataque).
Amostras reais do alvo chegam apenas em finalize(), para medição.
"""

from __future__ import annotations

import numpy as np
import torch

from attacks.base import Attack
from attacks.common import UpdateCollector
from evaluation.metrics import recovery_metrics
from experiments import progress
from federated.state import vector_to_state

from .imprint import (
    craft_imprint,
    imprint_candidates,
    max_row_cosine,
    thresholds_from_public,
)
from .membership import membership_metrics
from .update_matching import (
    SSIM_WINDOWS,
    analytic_candidates,
    candidates_vs_truth,
    first_layer_keys,
    infer_label_counts,
    invert_update,
    labels_from_counts,
    local_steps_for,
    match_batch,
)

METHODS = ("analytic", "matching", "imprint")
LABEL_MODES = ("known", "inferred", "optimize")


class GradientInversionAttack(Attack):
    name = "gradient_inversion"

    def __init__(
        self,
        model_fn,
        target_client: int,
        methods: tuple = METHODS,
        regime: str = "auto",
        seed: int = 0,
        control_client: int | None = None,
        controls: bool = True,
        matching_params: dict | None = None,
        labels: str = "inferred",
        init: str = "random",
        success_ssim: float = 0.5,
        image_shape: tuple = (28, 28),
        average_individual: bool = False,
        imprint_row_noise: float = 0.0,
        ssim_window: str = "uniform7",
    ):
        for m in methods:
            if m not in METHODS:
                raise ValueError(f"método de inversão de gradientes desconhecido: {m}")
        if labels not in LABEL_MODES:
            raise ValueError(f"modo de rótulos desconhecido: {labels}")
        if init not in ("random", "analytic"):
            raise ValueError(f"inicialização desconhecida: {init}")
        if regime not in ("auto", "individual", "aggregate"):
            raise ValueError(f"regime desconhecido: {regime}")
        if ssim_window not in SSIM_WINDOWS:
            raise ValueError(f"janela de SSIM desconhecida: {ssim_window}")
        self.model_fn = model_fn
        self.target_client = int(target_client)
        self.control_client = control_client
        self.methods = tuple(methods)
        self.regime = regime
        self.seed = seed
        self.controls = controls
        self.matching_params = dict(matching_params or {})
        self.labels = labels
        self.init = init
        self.success_ssim = success_ssim
        # janela da SSIM na avaliação (não muda o ataque, só a métrica): uniform7 ou gaussian11 [39]
        self.ssim_window = ssim_window
        self.image_shape = tuple(image_shape)
        # regime individual com modelo fixo: média das observações repetidas do cliente
        self.average_individual = average_individual
        self.training_spec = {"lr": 0.1, "local_epochs": 5, "batch_size": None}
        self.evaluation_data: tuple[np.ndarray, np.ndarray] | None = None
        self.label_oracle: dict[int, np.ndarray] = {}
        # não membros (amostras que o alvo não viu) para a inferência de pertencimento
        self.nonmember_data: tuple[np.ndarray, np.ndarray] | None = None
        self.artifacts: dict[str, np.ndarray] = {}
        self._collector = UpdateCollector(target_client=target_client)
        # servidor ativo que adultera o modelo (método "imprint"): amostra pública para os
        # limiares de brilho e o estado adulterado (fixo: o mesmo em toda rodada congelada)
        self.public_data: np.ndarray | None = None
        self._thresholds: np.ndarray | None = None
        self._crafted: dict | None = None
        self.imprint_row_noise = float(imprint_row_noise)
        self._first_layer_cos: tuple[float, float] | None = None

    # ------------------------------------------------------------------ configuração
    @property
    def start_round(self) -> int:
        return self._collector.start_round

    @start_round.setter
    def start_round(self, value: int) -> None:
        self._collector.start_round = int(value)

    def prepare(self, run) -> None:
        """Recebe da execução (attacks/base.py, RunContext): os dados reais do alvo (só para
        medir), os hiperparâmetros de treino local (o servidor os prescreve), o oráculo de
        rótulos (só lido com labels="known"), não membros para o pertencimento (amostras do
        teste, mesmo tamanho do alvo) e a amostra pública do módulo de impressão."""
        x_t, y_t = run.client_data[self.target_client]
        self.set_evaluation_data(x_t, y_t)
        tr = run.training
        self.set_training_spec(lr=tr.get("lr", 0.1), local_epochs=tr.get("local_epochs", 5),
                               batch_size=tr.get("batch_size"), momentum=tr.get("momentum", 0.0))
        self.set_label_oracle({cid: y for cid, (_, y) in run.client_data.items()})
        if run.test_data is not None:
            x_test, y_test = run.test_data
            rng_mia = np.random.default_rng([run.seed, 4242])
            idx = rng_mia.choice(len(x_test), size=max(1, len(x_t)), replace=False)
            self.set_membership_data(x_test[idx], y_test[idx])
        if run.public_data is not None:
            self.set_public_data(run.public_data)

    def set_training_spec(self, lr: float, local_epochs: int, batch_size: int | None,
                          momentum: float = 0.0) -> None:
        """Hiperparâmetros de treino local (o servidor os prescreve, logo os conhece)."""
        if momentum:
            raise ValueError("simulação do treino local supõe SGD sem momento")
        self.training_spec = {"lr": float(lr), "local_epochs": int(local_epochs),
                              "batch_size": batch_size}

    def set_evaluation_data(self, x: np.ndarray, y: np.ndarray) -> None:
        self.evaluation_data = (np.asarray(x), np.asarray(y))

    def set_membership_data(self, x: np.ndarray, y: np.ndarray) -> None:
        """Não membros para a métrica de pertencimento (somente avaliação, em finalize)."""
        self.nonmember_data = (np.asarray(x), np.asarray(y))

    def set_public_data(self, x: np.ndarray) -> None:
        """Amostra pública da mesma distribuição (ex.: parte do teste): só o brilho é usado,
        para os limiares do módulo de impressão."""
        self.public_data = np.asarray(x)

    def set_label_oracle(self, labels: dict[int, np.ndarray]) -> None:
        """Rótulos reais por cliente; usados apenas no modo labels="known" (hipótese forte)."""
        self.label_oracle = {int(c): np.asarray(v) for c, v in labels.items()}

    # ------------------------------------------------------------------ observação
    def observe(self, obs) -> None:
        self._collector.observe(obs)

    def propose_participants(self, round_idx, available, history):
        return self._collector.propose_participants(round_idx, available, history)

    def live_metrics(self, ground_truth) -> dict:
        return self._collector.live_metrics(ground_truth)

    def manipulate_state(self, round_idx: int, state: dict) -> dict | None:
        """Capacidade do servidor ativo (server.model_manipulation): o estado que os clientes
        recebem nas rodadas congeladas. None = envia o modelo global honesto."""
        if "imprint" not in self.methods:
            return None
        if self._crafted is None:
            wk, _ = first_layer_keys(state)
            if self.public_data is None:
                raise ValueError("o módulo de impressão exige set_public_data (limiares de brilho)")
            self._thresholds = thresholds_from_public(self.public_data, int(state[wk].shape[0]))
            self._crafted = craft_imprint(state, self._thresholds, seed=self.seed,
                                          row_noise=self.imprint_row_noise)
            # estatística de uma verificação do lado do cliente (linhas repetidas na 1a camada):
            # no modelo honesto que seria enviado e no adulterado que de fato é enviado
            self._first_layer_cos = (max_row_cosine(state[wk]), max_row_cosine(self._crafted[wk]))
        return {k: v.clone() for k, v in self._crafted.items()}

    # ------------------------------------------------------------------ ataque
    def _align_labels(self, init: np.ndarray, labels: np.ndarray, base_state: dict) -> np.ndarray:
        """Reordena os rótulos (um multiconjunto) para casar com as imagens iniciais.

        Com início analítico, a posição i do lote fictício começa no i-ésimo candidato; o
        rótulo da posição i deve ser o que o modelo base mais atribui a esse candidato, e não
        o i-ésimo de uma lista ordenada por classe. Pareamento húngaro pela log-probabilidade.
        """
        from scipy.optimize import linear_sum_assignment

        k = min(len(init), len(labels))
        if k == 0:
            return labels
        model = self.model_fn()
        model.load_state_dict(base_state)
        model.eval()
        with torch.no_grad():
            logp = torch.log_softmax(
                model(torch.as_tensor(np.asarray(init[:k]), dtype=torch.float32)), dim=1).numpy()
        labels = np.asarray(labels)
        rows, cols = linear_sum_assignment(-logp[:, labels])  # candidato i -> posição de rótulo
        chosen = np.empty(k, dtype=labels.dtype)
        chosen[rows] = labels[cols]
        rest = np.delete(labels, cols)
        return np.concatenate([chosen, rest])

    def _labels_for(self, client: int, delta_state: dict, n: int, steps: int,
                    base_state: dict, cands: np.ndarray) -> tuple[np.ndarray | None, dict]:
        if self.labels == "optimize":
            return None, {}
        if self.labels == "known":
            if client not in self.label_oracle:
                raise ValueError("labels=known exige set_label_oracle")
            return self.label_oracle[client], {}
        pbar = None
        if len(cands):
            model = self.model_fn()
            model.load_state_dict(base_state)
            model.eval()
            with torch.no_grad():
                logits = model(torch.as_tensor(cands, dtype=torch.float32))
                pbar = torch.softmax(logits, dim=1).mean(dim=0).numpy()
        try:
            counts = infer_label_counts(delta_state, n, steps, self.training_spec["lr"], pbar)
        except ValueError:
            # sem viés treinável (ex.: só adaptadores LoRA): cai para rótulos otimizados
            return None, {"labels_fallback": "optimize"}
        return labels_from_counts(counts), {"label_counts": counts}

    def _attack_client(self, client: int, regime: str, record: bool, tag: str = "alvo") -> dict:
        """Roda os métodos sobre o delta (estimado) de `client`; devolve imagens e metadados."""
        progress.emit("phase", name=f"{tag}: obtendo o delta do cliente {client} (regime {regime})")
        delta, base, meta = self._collector.update_of(client, regime, self.average_individual)
        n = self._collector.num_samples.get(client)
        if n is None:
            raise ValueError(f"número de amostras do cliente {client} desconhecido")
        delta_state = vector_to_state(np.asarray(delta, dtype=np.float64), base)
        steps, exact = local_steps_for(n, self.training_spec["local_epochs"],
                                       self.training_spec["batch_size"])
        out: dict = {"meta": meta, "num_samples": n, "local_steps": steps,
                     "simulation_exact": exact, "delta": delta, "base": base}
        cands, units, mags = analytic_candidates(delta_state)
        order = np.argsort(-mags)
        out["analytic"] = cands[order]
        if "analytic" in self.methods:
            progress.emit("analytic", tag=tag, count=int(len(cands)),
                          images=progress.encode_images(cands[order][:32]) if len(cands) else None)
        if "imprint" in self.methods:
            if self._thresholds is None:
                raise ValueError("método imprint sem modelo adulterado: ative server.model_manipulation "
                                 "e congele o modelo (freeze_after_round)")
            icands, _, imags = imprint_candidates(delta_state, self._thresholds)
            out["imprint"] = icands[np.argsort(-imags)]
            progress.emit("imprint", tag=tag, count=int(len(icands)),
                          images=progress.encode_images(out["imprint"][:32]) if len(icands) else None)
            if self.init == "analytic" or not len(cands):
                cands, order = out["imprint"], np.arange(len(out["imprint"]))
        if "matching" in self.methods:
            progress.emit("phase", name=f"{tag}: casamento de atualização ({n} amostras, {steps} passos "
                                        f"locais simulados)")
            labels, lab_meta = self._labels_for(client, delta_state, n, steps, base, cands)
            params = dict(self.matching_params)
            init = cands[order] if self.init == "analytic" else None
            if init is not None and labels is not None:
                labels = self._align_labels(init, labels, base)
            recon, info = invert_update(
                self.model_fn, base, delta, n, steps, self.training_spec["lr"],
                labels=labels, image_shape=self.image_shape, seed=self.seed + 31 * (client + 1),
                init=init, progress_tag=tag, **params,
            )
            out["matching"] = recon
            out["matching_info"] = info
            out["labels_used"] = labels
            out.update(lab_meta)
            out["meta"]["labels_effective"] = lab_meta.get("labels_fallback", self.labels)
        return out

    def _evaluate(self, res: dict, truth: np.ndarray, prefix: str, record: bool) -> dict:
        metrics: dict = {}
        if "analytic" in self.methods:
            ev = candidates_vs_truth(res["analytic"], truth, self.image_shape, self.success_ssim,
                                     window=self.ssim_window)
            for k in ("ssim", "best_ssim_max", "recovered_frac", "exact_frac", "num_candidates"):
                metrics[f"analytic_{k}"] = ev[k]
            if record:
                self.artifacts[f"{prefix}analytic__cands"] = res["analytic"].astype(np.float32)
                self.artifacts[f"{prefix}analytic__best_truth"] = truth[ev["best_match"]].astype(np.float32) \
                    if len(res["analytic"]) else np.zeros((0, truth.shape[1]), np.float32)
                self.artifacts[f"{prefix}analytic__cand_ssim"] = np.asarray(ev["cand_ssim"], np.float32)
        if "imprint" in res:
            ev = candidates_vs_truth(res["imprint"], truth, self.image_shape, self.success_ssim,
                                     window=self.ssim_window)
            for k in ("ssim", "best_ssim_max", "recovered_frac", "exact_frac", "num_candidates"):
                metrics[f"imprint_{k}"] = ev[k]
            if record:
                self.artifacts[f"{prefix}imprint__cands"] = res["imprint"].astype(np.float32)
                self.artifacts[f"{prefix}imprint__best_truth"] = (
                    truth[ev["best_match"]].astype(np.float32) if len(res["imprint"])
                    else np.zeros((0, truth.shape[1]), np.float32))
                self.artifacts[f"{prefix}imprint__cand_ssim"] = np.asarray(ev["cand_ssim"], np.float32)
        if "matching" in res:
            ev = match_batch(res["matching"], truth, self.image_shape, self.success_ssim,
                             window=self.ssim_window)
            for k in ("ssim", "ssim_median", "mse", "psnr", "recovered_frac", "best_ssim_max"):
                metrics[f"matching_{k}"] = ev[k]
            metrics["matching_delta_cosine"] = res["matching_info"]["final_delta_cosine"]
            if record:
                rows, cols = ev["assignment"][:, 0], ev["assignment"][:, 1]
                self.artifacts[f"{prefix}matching__recon"] = res["matching"][rows].astype(np.float32)
                self.artifacts[f"{prefix}matching__truth"] = truth[cols].astype(np.float32)
                self.artifacts[f"{prefix}matching__pair_ssim"] = np.asarray(ev["pair_ssim"], np.float32)
                self.artifacts[f"{prefix}matching__trajectory"] = res["matching_info"]["trajectory"]
                self.artifacts[f"{prefix}matching__loss_history"] = res["matching_info"]["loss_history"]
                # posição de cada imagem de matching__recon na trajetória (que segue a ordem da otimização)
                self.artifacts[f"{prefix}matching__rows"] = np.asarray(rows, np.int64)
        return metrics

    def _pick_control(self, target_delta: np.ndarray, regime: str) -> int | None:
        """Primeiro outro cliente cujo delta (estimado) difere do delta do alvo.

        Na seleção por lotes fixos, clientes do mesmo lote recebem a mesma média isolada, que
        contém o alvo: usá-los como controle zeraria o ganho artificialmente. Registra quantos
        candidatos foram pulados (control_skipped).
        """
        others = sorted(c for c in self._collector.num_samples if c != self.target_client)
        self._control_skipped = 0
        t = np.asarray(target_delta, dtype=np.float64)
        scale = float(np.linalg.norm(t)) or 1.0
        for c in others:
            try:
                d, _, _ = self._collector.update_of(c, regime, self.average_individual)
            except ValueError:
                continue
            if np.linalg.norm(np.asarray(d, dtype=np.float64) - t) / scale > 1e-6:
                return c
            self._control_skipped += 1
        # todos os outros clientes têm o mesmo delta estimado (ex.: participação total no
        # modo agregado): não existe controle informativo, e o ganho ficaria zero por construção
        return None

    def _blank(self, truth: np.ndarray) -> dict:
        """Imagem toda zero como referência, nas duas escalas de avaliação.

        blank_ssim: escala do casamento (média dos pares um a um).
        blank_best_ssim / blank_recovered_frac: escala dos candidatos (analítico e imprint),
        isto é, a melhor amostra real de um candidato todo zero.
        """
        ev = match_batch(np.zeros_like(truth), truth, self.image_shape, self.success_ssim,
                         window=self.ssim_window)
        best = candidates_vs_truth(np.zeros((1, truth.shape[1])), truth, self.image_shape,
                                   self.success_ssim, window=self.ssim_window)
        return {"blank_ssim": ev["ssim"], "blank_psnr": ev["psnr"], "blank_mse": ev["mse"],
                "blank_best_ssim": best["ssim"],
                "blank_recovered_frac": best["recovered_frac"]}

    def finalize(self, ground_truth) -> dict:
        results: dict = {"attack": self.name, "target_client": self.target_client,
                         "labels_assumption": self.labels, "init": self.init,
                         "methods": list(self.methods), "ssim_window": self.ssim_window}
        regime = self._collector.resolve_regime(self.regime)
        results["regime"] = regime
        results["global_fixed"] = self._collector.global_fixed()
        try:
            res = self._attack_client(self.target_client, regime, record=True)
        except ValueError as exc:
            results["error"] = str(exc)
            return results
        results.update(res["meta"])
        results.update(num_samples=res["num_samples"], local_steps=res["local_steps"],
                       simulation_exact=res["simulation_exact"])
        if regime == "aggregate" and ground_truth is not None:
            g_hat = self._collector.isolation.solve()[0][self.target_client]
            for kind in ("post", "pre"):
                true = ground_truth.mean_vector(self.target_client, kind=kind,
                                                min_round=self.start_round)
                if true is not None:
                    results[f"recovery_rel_l2_{kind}"] = recovery_metrics(g_hat, true)["rel_l2"]
        if self.evaluation_data is None:
            return results
        x_t, y_t = self.evaluation_data
        self.artifacts["gi__truth"] = x_t.astype(np.float32)
        results.update(self._evaluate(res, x_t, "gi__", record=True))
        if "labels_used" in res and res["labels_used"] is not None:
            true_counts = np.bincount(y_t, minlength=10)
            used = np.bincount(np.asarray(res["labels_used"], int), minlength=len(true_counts))
            results["label_errors"] = int(np.abs(used - true_counts).sum() // 2)

        if self._thresholds is not None:
            results["model_manipulated"] = "imprint"
            results["imprint_bins"] = int(len(self._thresholds))
            results["imprint_row_noise"] = self.imprint_row_noise
            if self._first_layer_cos is not None:
                results["first_layer_max_cos_honest"] = self._first_layer_cos[0]
                results["first_layer_max_cos_sent"] = self._first_layer_cos[1]
        progress.emit("result", stage="alvo", **{k: results[k] for k in (
            "analytic_ssim", "analytic_recovered_frac", "matching_ssim", "matching_recovered_frac",
            "imprint_ssim", "imprint_recovered_frac") if k in results})
        if self.nonmember_data is not None:
            progress.emit("phase", name="pertencimento: queda de perda nas amostras do alvo x não membros")
            mia = membership_metrics(self.model_fn, res["base"], res["delta"], (x_t, y_t),
                                     self.nonmember_data)
            self.artifacts["mia__member_scores"] = mia.pop("member_scores").astype(np.float32)
            self.artifacts["mia__nonmember_scores"] = mia.pop("nonmember_scores").astype(np.float32)
            results.update({f"mia_{k}": v for k, v in mia.items()})
            progress.emit("membership", auc=mia["auc"], advantage=mia.get("advantage"))

        if self.controls:
            results.update(self._blank(x_t))
            ctrl = self.control_client
            if ctrl is None:
                ctrl = self._pick_control(res["delta"], regime)
                if ctrl is None:
                    results["control_skipped"] = int(getattr(self, "_control_skipped", 0))
                    results["control_error"] = "sem controle: os outros clientes têm o mesmo delta estimado"
            if ctrl is not None:
                try:
                    cres = self._attack_client(int(ctrl), regime, record=False, tag="controle")
                    cm = self._evaluate(cres, x_t, "gi_control__", record=True)
                    progress.emit("result", stage="controle", **{
                        k: v for k, v in cm.items() if k in ("analytic_ssim", "matching_ssim", "imprint_ssim")})
                    if self.nonmember_data is not None:
                        cmia = membership_metrics(self.model_fn, cres["base"], cres["delta"],
                                                  (x_t, y_t), self.nonmember_data)
                        for key in ("member_scores", "nonmember_scores"):
                            self.artifacts[f"mia_control__{key}"] = cmia.pop(key).astype(np.float32)
                        results["mia_auc_control"] = cmia["auc"]
                        results["gain_mia_auc"] = results["mia_auc"] - cmia["auc"]
                        progress.emit("membership", auc=results["mia_auc"], control_auc=cmia["auc"])
                    results["control_client"] = int(ctrl)
                    results["control_skipped"] = int(getattr(self, "_control_skipped", 0))
                    for k, v in cm.items():
                        results[f"{k}_control"] = v
                        if k.endswith(("ssim", "psnr", "recovered_frac", "exact_frac")) and k in results:
                            results[f"gain_{k}"] = results[k] - v
                        elif k.endswith("mse") and k in results:
                            # erro: ganho positivo = ataque mais perto do alvo que o controle
                            results[f"gain_{k}"] = v - results[k]
                except ValueError as exc:
                    results["control_error"] = str(exc)
        return results
