"""Runner de experimentos: monta componentes pela configuração e executa o laço.

Uso:
    python -m experiments.runner --config experiments/configs/<arquivo>.yaml
    python -m experiments.runner --config ... --set experiment.seed=7
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from attacks.gradient_inversion import GradientInversionAttack, ModelInversionAttack
from attacks.isolation import ContributionIsolationAttack
from data.datasets import load_dataset_flat, make_client_tensors
from data.partitions import build_partition
from defenses.dp.local_dp import LocalDPDefense
from defenses.he import build_he_defense
from defenses.secure_agg import SimulatedSecureAggregation
from evaluation.metrics import evaluate_model
from evaluation.registry import RunRegistry
from experiments import progress
from federated.aggregation import build_aggregator
from federated.client import FederatedClient
from federated.participant_selection import build_selector
from federated.server import FederatedServer, GroundTruthRecorder, ServerConfig
from federated.state import clone_state
from models import count_parameters, make_model_fn

# componentes aceitos pela configuração (a interface confere que lista os mesmos)
ATTACKS = ("none", "contribution_isolation", "model_inversion", "gradient_inversion")
DEFENSES = ("none", "dp_local", "secure_agg", "he_ckks")

# limite (rodadas x dimensão) para recalcular o erro do isolamento a cada rodada ao vivo
LIVE_ISOLATION_BUDGET = 2e7


def seed_everything(seed: int) -> None:
    """Semente única da execução para random, numpy e torch."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def client_batch_size(cfg: dict) -> int:
    """Tamanho do minilote do treino local.

    A chave canônica é data.batch_size (usada pelos YAML e pela interface). Até
    2026-11-15 o runner lia training.batch_size, ausente em todas as configurações, e
    caía no padrão 16: todas as execuções anteriores usaram minilote 16 (ver
    docs/guia_completo.md, registro de mudanças). training.batch_size continua aceito.
    """
    data = cfg.get("data", {})
    training = cfg.get("training", {})
    if "batch_size" in data:
        return int(data["batch_size"])
    return int(training.get("batch_size", 16))


def client_seed(base_seed: int, client_id: int) -> int:
    """Derivação determinística da semente do cliente (fixa entre rodadas)."""
    return base_seed + 1000 * (client_id + 1)


def build_attack(cfg: dict, model_fn=None, seed: int = 0):
    name = (cfg or {}).get("name", "none")
    if name in (None, "none"):
        return None
    if name == "contribution_isolation":
        return ContributionIsolationAttack(target_client=cfg.get("target_client"))  # start_round: ver run_experiment
    if name == "model_inversion":
        return ModelInversionAttack(
            model_fn=model_fn,
            target_client=cfg.get("target_client", 0),
            target_classes=cfg.get("target_classes"),
            methods=tuple(cfg.get("methods", ("loss", "naive"))),
            regime=cfg.get("regime", "auto"),
            seed=seed,
            loss_params=cfg.get("loss_params"),
            naive_params=cfg.get("naive_params"),
            controls=cfg.get("controls", True),
        )
    if name == "gradient_inversion":
        return GradientInversionAttack(
            model_fn=model_fn,
            target_client=cfg.get("target_client", 0),
            methods=tuple(cfg.get("methods", ("analytic", "matching"))),
            regime=cfg.get("regime", "auto"),
            seed=seed,
            control_client=cfg.get("control_client"),
            controls=cfg.get("controls", True),
            matching_params=cfg.get("matching_params"),
            labels=cfg.get("labels", "inferred"),
            init=cfg.get("init", "random"),
            success_ssim=cfg.get("success_ssim", 0.5),
            average_individual=cfg.get("average_individual", False),
        )
    raise ValueError(f"ataque desconhecido: {name}")


def _process_rss_mb() -> float | None:
    """Memória residente do processo (MB), para o custo de memória por rodada."""
    try:
        import psutil

        return psutil.Process().memory_info().rss / 2**20
    except Exception:
        return None


def build_defenses(cfg: dict, seed: int):
    """Retorna (defesa de cliente, agregação segura, backend HE)."""
    cfg = cfg or {}
    name = cfg.get("name", "none")
    if name == "none":
        return None, None, None
    if name == "dp_local":
        dp = cfg.get("dp", {})
        return (
            LocalDPDefense(
                noise_scale=dp.get("noise_scale", 0.0),
                clip_norm=dp.get("clip_norm"),
                convention=dp.get("convention", "relative_delta"),
                seed=seed,
            ),
            None,
            None,
        )
    if name == "secure_agg":
        return None, SimulatedSecureAggregation(seed=seed), None
    if name == "he_ckks":
        backend, defense = build_he_defense(cfg)
        return defense, None, backend
    raise ValueError(f"defesa desconhecida: {name}")


def _isolation_of(attack):
    """Componente de isolamento multi-rodada do ataque (se houver), para o painel ao vivo."""
    if attack is None:
        return None
    if isinstance(attack, ContributionIsolationAttack):
        return attack
    collector = getattr(attack, "_collector", None)
    if collector is not None:
        return collector.isolation
    return getattr(attack, "_isolation", None)


def _live_isolation(iso, target, gt_recorder, start_round: int) -> dict:
    """Posto e condição de P acumulada; erro do delta isolado do alvo contra a verdade.

    O posto e a condição são o que o próprio servidor calcula. O erro usa a verdade
    fundamental (medição da plataforma, não do atacante) e só é recalculado enquanto
    rodadas x dimensão couberem em LIVE_ISOLATION_BUDGET.
    """
    if iso is None or not iso.rounds:
        return {}
    ids = sorted({c for _, w, _ in iso.rounds for c in w})
    num_clients = max(ids) + 1
    P = np.zeros((len(iso.rounds), num_clients))
    for r, (_, w, _) in enumerate(iso.rounds):
        for c, p in w.items():
            P[r, c] = p
    out = {"iso_rounds": len(iso.rounds), "iso_clients": len(ids),
           "iso_rank": int(np.linalg.matrix_rank(P)), "iso_cond": float(np.linalg.cond(P))}
    dim = iso.rounds[0][2].size
    if target is not None and target < num_clients and len(iso.rounds) * dim <= LIVE_ISOLATION_BUDGET:
        coef = np.linalg.pinv(P)[target]
        g_t = sum(c * a for c, (_, _, a) in zip(coef, iso.rounds))
        true = gt_recorder.ground_truth.mean_vector(target, kind="post", min_round=start_round)
        if true is not None and np.linalg.norm(true) > 0:
            out["iso_err"] = float(np.linalg.norm(g_t - true) / np.linalg.norm(true))
    return out


def run_experiment(cfg: dict) -> dict:
    exp = cfg["experiment"]
    name = exp["name"]
    seed = exp.get("seed", 0)
    seed_everything(seed)

    dcfg = cfg["data"]
    x_train, y_train, x_test, y_test = load_dataset_flat(
        dcfg.get("dataset", "mnist"), root=dcfg.get("root", "data/raw")
    )
    num_clients = dcfg["num_clients"]
    parts = build_partition(dcfg, y_train.numpy(), num_clients, seed)

    mcfg = cfg["model"]
    model_fn = make_model_fn(
        mcfg["name"], seed=seed, **{k: v for k, v in mcfg.items() if k != "name"}
    )
    global_state = clone_state(model_fn().state_dict())

    client_defense, secure_agg, he_backend = build_defenses(cfg.get("defense"), seed)

    tcfg = cfg["training"]
    device = tcfg.get("device", "cpu")
    batch_size = client_batch_size(cfg)
    clients = {}
    for cid in range(num_clients):
        xc, yc = make_client_tensors(x_train, y_train, parts[cid])
        clients[cid] = FederatedClient(
            client_id=cid,
            x=xc,
            y=yc,
            model_fn=model_fn,
            seed=client_seed(seed, cid),
            device=device,
            local_epochs=tcfg.get("local_epochs", 5),
            lr=tcfg.get("lr", 0.1),
            momentum=tcfg.get("momentum", 0.0),
            batch_size=batch_size,
            defense=client_defense,
            reseed_each_round=tcfg.get("reseed_each_round", False),
        )

    selector = build_selector(cfg.get("participation", {}), num_clients, seed)
    aggregator = build_aggregator(cfg.get("aggregation", {}).get("name", "fedavg"))

    scfg = cfg.get("server", {})
    server_config = ServerConfig(
        observation_mode=scfg.get("observation", "individual"),
        keep_global_fixed=scfg.get("keep_global_fixed", False),
        active_composition=scfg.get("active_composition", False),
        freeze_after_round=scfg.get("freeze_after_round"),
        model_manipulation=bool(scfg.get("model_manipulation", False)),
    )
    if he_backend is not None and server_config.observation_mode != "aggregate":
        raise ValueError("defesa he_ckks exige server.observation: aggregate")

    attack = build_attack(cfg.get("attack"), model_fn=model_fn, seed=seed)
    if attack is not None and server_config.freeze_after_round is not None:
        attack.start_round = server_config.freeze_after_round  # o servidor sabe quando congelou
    if isinstance(attack, (ModelInversionAttack, GradientInversionAttack)):
        # verdade fundamental para medição em finalize(); o ataque não a lê antes
        target = clients[attack.target_client]
        x_t, y_t = target.dataset.tensors
        attack.set_evaluation_data(x_t.numpy(), y_t.numpy())
    if isinstance(attack, GradientInversionAttack):
        # hiperparâmetros de treino local: o servidor os prescreve, logo os conhece
        attack.set_training_spec(
            lr=tcfg.get("lr", 0.1),
            local_epochs=tcfg.get("local_epochs", 5),
            batch_size=batch_size,
            momentum=tcfg.get("momentum", 0.0),
        )
        # oráculo de rótulos: só é lido no modo labels="known" (hipótese registrada)
        attack.set_label_oracle({cid: c.dataset.tensors[1].numpy() for cid, c in clients.items()})
        # não membros para a inferência de pertencimento: amostras do teste, mesmo tamanho do alvo
        rng_mia = np.random.default_rng([seed, 4242])
        idx = rng_mia.choice(len(x_test), size=max(1, len(x_t)), replace=False)
        attack.set_membership_data(x_test[idx].numpy(), y_test[idx].numpy())
        if hasattr(attack, "set_public_data"):
            # amostra pública (teste, disjunta do treino) para o servidor que adultera o modelo:
            # só a distribuição do brilho é usada, nos limiares do módulo de impressão
            attack.set_public_data(x_test[:2000].numpy())
    gt_recorder = GroundTruthRecorder(min_round=server_config.freeze_after_round or 0)
    registry = RunRegistry(exp.get("output_root", "results"), name, seed, cfg)

    live = progress.active()
    template = model_fn().state_dict()
    atk_cfg = cfg.get("attack") or {}
    target = atk_cfg.get("target_client", 0) if atk_cfg.get("name", "none") != "none" else None
    iso = _isolation_of(attack)
    if live:
        y_np = y_train.numpy()
        setup = {
            "name": name, "seed": seed, "run_dir": str(registry.run_dir),
            "dataset": dcfg.get("dataset", "mnist"), "partition": dcfg.get("partition", "iid"),
            "num_clients": num_clients, "rounds": int(tcfg["rounds"]),
            "client_sizes": [int(c.num_samples) for c in clients.values()],
            "class_hist": [np.bincount(y_np[np.asarray(parts[c], dtype=int)], minlength=10).tolist()
                           for c in range(num_clients)],
            "model": mcfg, "num_params": count_parameters(model_fn()),
            "local_epochs": tcfg.get("local_epochs", 5), "lr": tcfg.get("lr", 0.1),
            "batch_size": batch_size, "defense": cfg.get("defense") or {"name": "none"},
            "attack": atk_cfg.get("name", "none"), "target_client": target,
            "observation": server_config.observation_mode,
            "participation": (cfg.get("participation") or {}).get("mode", "full"),
            "freeze_after_round": server_config.freeze_after_round,
            "keep_global_fixed": server_config.keep_global_fixed,
            "active_composition": server_config.active_composition,
        }
        if target is not None and target in clients:
            xt, yt = clients[target].dataset.tensors
            setup["target_images"] = progress.encode_images(xt[:32].numpy())
            setup["target_labels"] = yt[:32].tolist()
        progress.emit("setup", **setup)
        progress.emit("phase", name="treinamento federado")
    truth_norms: dict[int, float] = {}

    def on_client_end(round_idx, participants, update):
        if not live:
            return
        pre = update.meta.get("vector_pre_defense")
        if pre is not None:
            truth_norms[update.client_id] = float(np.linalg.norm(pre))
        progress.emit("client", round=round_idx, client=update.client_id,
                      done=participants.index(update.client_id) + 1, total=len(participants),
                      local_loss=update.meta.get("local_loss"))

    server = FederatedServer(
        global_state=global_state,
        clients=clients,
        selector=selector,
        aggregator=aggregator,
        secure_agg=secure_agg,
        he_backend=he_backend,
        config=server_config,
    )

    def on_round_end(round_idx, obs, state):
        model = model_fn()
        model.load_state_dict(state)
        metrics = evaluate_model(model, x_test, y_test, device=device)
        record = {
            "round": round_idx,
            "participants": " ".join(map(str, obs.participants)),
            "num_participants": len(obs.participants),
            "test_accuracy": metrics["accuracy"],
            "test_loss": metrics["loss"],
            "aggregate_norm": float(np.linalg.norm(obs.aggregate_vector))
            if obs.aggregate_vector is not None
            else None,
        }
        for key, value in obs.efficiency.items():
            if isinstance(value, (int, float)):
                record[key] = value
        rss = _process_rss_mb()
        if rss is not None:
            record["process_rss_mb"] = rss
        registry.log_round(record)
        if live:
            _emit_round(round_idx, obs, record)
        return record

    def _emit_round(round_idx, obs, record):
        frozen = server_config.keep_global_fixed or (
            server_config.freeze_after_round is not None and round_idx >= server_config.freeze_after_round)
        payload = {k: v for k, v in record.items() if k != "participants"}
        payload.update(
            participants=list(obs.participants), frozen=bool(frozen), mode=obs.mode,
            weights={str(c): float(p) for c, p in obs.weights.items()},
            truth_norms={str(c): v for c, v in truth_norms.items() if c in obs.participants},
        )
        if obs.individual_vectors:
            payload["visible_norms"] = {str(c): float(np.linalg.norm(v))
                                        for c, v in obs.individual_vectors.items()}
        truth_norms.clear()
        # o que o servidor vê: o delta do alvo (individual) ou o agregado A_r
        if obs.individual_vectors and target in obs.individual_vectors:
            vec, label = obs.individual_vectors[target], f"delta do cliente {target} (em claro)"
        else:
            vec, label = obs.aggregate_vector, "agregado A_r (só a média ponderada)"
        if vec is not None:
            imgs, desc = progress.first_layer_view(vec, template)
            if imgs is not None:
                payload.update(view=progress.encode_images(imgs, signed=True, shape=imgs.shape[1:]),
                               view_label=label, view_desc=desc)
        payload.update(_live_isolation(iso, target, gt_recorder, getattr(attack, "start_round", 0) or 0))
        progress.emit("round", **payload)

    t0 = time.perf_counter()
    server.run(
        tcfg["rounds"],
        attack=attack,
        on_round_end=on_round_end,
        ground_truth_recorder=gt_recorder,
        on_client_end=on_client_end,
    )
    wall_time = time.perf_counter() - t0

    if attack is not None:
        progress.emit("phase", name=f"ataque {atk_cfg.get('name')}: início")
    attack_results = attack.finalize(gt_recorder.ground_truth) if attack else {}

    final_model = model_fn()
    final_model.load_state_dict(server.global_state)
    final_metrics = evaluate_model(final_model, x_test, y_test, device=device)
    # acurácia do modelo global nos dados de cada cliente (métrica do artigo SBSeg 2025)
    final_metrics["client_accuracy"] = {
        str(cid): evaluate_model(final_model, *c.dataset.tensors, device=device)["accuracy"]
        for cid, c in clients.items()
    }

    summary = {
        "run": {
            "name": name,
            "seed": seed,
            "rounds": tcfg["rounds"],
            "wall_time_s": wall_time,
            "run_dir": str(registry.run_dir),
        },
        "final": final_metrics,
        "defense": {"name": (cfg.get("defense") or {}).get("name", "none")},
        "attack": attack_results,
    }

    registry.save_rounds()
    registry.save_observations(server.history)
    registry.save_ground_truth(gt_recorder.ground_truth)
    registry.save_attack_results(attack_results)
    artifacts = getattr(attack, "artifacts", None)
    if artifacts:
        np.savez_compressed(registry.run_dir / "attack_artifacts.npz", **artifacts)
    registry.save_summary(summary)
    if live:
        scalars = {k: v for k, v in attack_results.items()
                   if isinstance(v, (int, float, bool, str)) and not isinstance(v, bool)}
        progress.emit("done", run_dir=str(registry.run_dir), accuracy=final_metrics["accuracy"],
                      wall_time_s=wall_time, attack=scalars)
    return summary


def run_with_live(cfg: dict, events_path: str | Path) -> dict:
    """Executa com eventos de progresso em `events_path` (usado pela interface).

    Se a pasta ainda não tem job.json (execução disparada pela linha de comando), grava o pid
    deste processo: a aba Ao vivo passa a reconhecê-la como em andamento.
    """
    import json
    import os
    import traceback

    job = Path(events_path).parent / "job.json"
    job.parent.mkdir(parents=True, exist_ok=True)
    if not job.exists():
        job.write_text(json.dumps({"pid": os.getpid(), "started": time.time(), "inline": False}),
                       encoding="utf-8")
    sink = progress.JsonlSink(events_path)
    try:
        with progress.use_sink(sink):
            try:
                return run_experiment(cfg)
            except BaseException as exc:
                progress.emit("error", message=f"{type(exc).__name__}: {exc}",
                              traceback=traceback.format_exc())
                raise
    finally:
        sink.close()


def _apply_override(cfg: dict, dotted_key: str, raw_value: str) -> None:
    value = yaml.safe_load(raw_value)
    keys = dotted_key.split(".")
    node = cfg
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Executa um experimento da plataforma")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="CHAVE=VALOR",
        help="sobrescreve campos da configuração (pode repetir)",
    )
    parser.add_argument(
        "--live",
        type=str,
        default=None,
        metavar="EVENTS.jsonl",
        help="grava eventos de progresso (acompanhamento ao vivo na interface)",
    )
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    for override in args.set:
        key, _, raw = override.partition("=")
        _apply_override(cfg, key.strip(), raw.strip())

    summary = run_with_live(cfg, args.live) if args.live else run_experiment(cfg)
    final = summary["final"]
    print(
        f"[{summary['run']['name']}] seed={summary['run']['seed']} "
        f"acurácia final={final['accuracy']:.4f} "
        f"tempo={summary['run']['wall_time_s']:.1f}s "
        f"dir={summary['run']['run_dir']}"
    )
    attack = summary.get("attack") or {}
    if attack.get("attack") == "model_inversion":
        parts = [f"regime={attack.get('regime')}"]
        for method in ("loss", "naive"):
            ssim = attack.get(f"mean_ssim_{method}")
            if ssim is not None:
                parts.append(f"SSIM {method}={ssim:.3f}")
        print("  ataque: " + " ".join(parts))
    elif attack:
        line = f"  ataque: posto(P)={attack.get('P_rank')} cond(P)={attack.get('P_condition')}"
        mean_rel = attack.get("mean_rel_l2_post")
        if mean_rel is not None:
            line += f" rel_l2 médio={mean_rel:.4f}"
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
