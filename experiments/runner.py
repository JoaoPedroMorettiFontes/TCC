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

from attacks.base import RunContext
from data.datasets import load_dataset_flat, make_client_tensors
from data.partitions import build_partition
from evaluation.metrics import evaluate_model
from evaluation.registry import RunRegistry
from experiments import catalog, progress
from federated.aggregation import build_aggregator
from federated.client import FederatedClient
from federated.participant_selection import build_selector
from federated.server import FederatedServer, GroundTruthRecorder, ServerConfig
from federated.state import clone_state
from models import count_parameters, make_model_fn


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
    """Ataque do bloco `attack` do YAML, montado pelo catálogo (experiments/catalog.py)."""
    return catalog.build_attack(cfg, catalog.BuildContext(seed=seed, model_fn=model_fn))


def _process_rss_mb() -> float | None:
    """Memória residente do processo (MB), para o custo de memória por rodada."""
    try:
        import psutil

        return psutil.Process().memory_info().rss / 2**20
    except Exception:
        return None


def _process_peak_rss_mb() -> float | None:
    """Pico de memória residente do processo (MB) desde que ele começou. Só mede uma execução
    isolada se o processo for novo (suítes com fresh_process: true)."""
    try:
        import psutil

        info = psutil.Process().memory_info()
        if hasattr(info, "peak_wset"):  # Windows
            return info.peak_wset / 2**20
        import resource  # Linux: ru_maxrss em KB

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**10
    except Exception:
        return None


def server_config(cfg: dict) -> ServerConfig:
    """Capacidades do servidor (bloco `server` do YAML). Usado também pela prévia da interface."""
    scfg = cfg.get("server") or {}
    return ServerConfig(
        observation_mode=scfg.get("observation", "individual"),
        visible_clients=tuple(int(c) for c in scfg.get("visible_clients") or ()),
        keep_global_fixed=scfg.get("keep_global_fixed", False),
        active_composition=scfg.get("active_composition", False),
        freeze_after_round=scfg.get("freeze_after_round"),
        model_manipulation=bool(scfg.get("model_manipulation", False)),
    )


def attack_round_of(cfg: dict) -> int | None:
    """Rodada em que o ataque acontece (attack.attack_round, contada a partir de 1); None = depois da última.

    O ataque usa só o que o servidor viu até ela; o treino continua até o fim.
    """
    block = cfg.get("attack") or {}
    n = block.get("attack_round")
    if not n or block.get("name", "none") in (None, "none"):
        return None
    n, rounds = int(n), int(cfg["training"]["rounds"])
    freeze = int((cfg.get("server") or {}).get("freeze_after_round") or 0)
    if not 1 <= n <= rounds:
        raise ValueError(f"attack.attack_round {n} fora de 1..{rounds}")
    if n <= freeze:
        raise ValueError(f"attack.attack_round {n}: com congelamento após a rodada {freeze}, o ataque só começa a "
                         f"observar na rodada {freeze + 1}")
    return n


def run_experiment(cfg: dict) -> dict:
    exp = cfg["experiment"]
    name = exp["name"]
    seed = exp.get("seed", 0)
    seed_everything(seed)
    catalog.load_plugins(cfg.get("plugins"))  # extensões pedidas pelo YAML (além de plugins/)

    dcfg = cfg["data"]
    x_train, y_train, x_test, y_test = load_dataset_flat(
        dcfg.get("dataset", "mnist"), root=dcfg.get("root", "data/raw"), params=dcfg.get("dataset_params")
    )
    num_clients = dcfg["num_clients"]
    parts = build_partition(dcfg, y_train.numpy(), num_clients, seed)

    mcfg = cfg["model"]
    model_fn = make_model_fn(
        mcfg["name"], seed=seed, **{k: v for k, v in mcfg.items() if k != "name"}
    )
    global_state = clone_state(model_fn().state_dict())

    parts_def = catalog.build_defense(cfg.get("defense"), catalog.BuildContext(seed=seed))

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
            defense=parts_def.client,
            reseed_each_round=tcfg.get("reseed_each_round", False),
        )

    selector = build_selector(cfg.get("participation", {}), num_clients, seed)
    aggregator = parts_def.aggregator or build_aggregator(cfg.get("aggregation", {}).get("name", "fedavg"))

    srv = server_config(cfg)
    attack_round = attack_round_of(cfg)
    dname = (cfg.get("defense") or {}).get("name", "none")
    if dname not in (None, "none") and catalog.get("defense", dname).requires_aggregate \
            and srv.observation_mode == "individual":
        raise ValueError(f"defesa {dname} exige server.observation: aggregate")

    attack = build_attack(cfg.get("attack"), model_fn=model_fn, seed=seed)
    if attack is not None and srv.freeze_after_round is not None:
        attack.start_round = srv.freeze_after_round  # o servidor sabe quando congelou
    if attack is not None:
        # o que a execução oferece ao ataque (hipóteses do servidor e, só para medição em
        # finalize, os dados reais dos clientes; ver attacks/base.py, RunContext)
        attack.prepare(RunContext(
            seed=seed, num_clients=num_clients,
            training={"lr": tcfg.get("lr", 0.1), "local_epochs": tcfg.get("local_epochs", 5),
                      "batch_size": batch_size, "momentum": tcfg.get("momentum", 0.0)},
            client_data={cid: tuple(t.numpy() for t in c.dataset.tensors) for cid, c in clients.items()},
            test_data=(x_test.numpy(), y_test.numpy()),
            # amostra pública (teste, disjunta do treino), por exemplo para o servidor que adultera o
            # modelo calibrar os limiares de brilho do módulo de impressão
            public_data=x_test[:2000].numpy(),
            freeze_after_round=srv.freeze_after_round,
        ))
    gt_recorder = GroundTruthRecorder(min_round=srv.freeze_after_round or 0, max_round=attack_round)
    registry = RunRegistry(exp.get("output_root", "results"), name, seed, cfg)

    live = progress.active()
    template = model_fn().state_dict()
    atk_cfg = cfg.get("attack") or {}
    target = atk_cfg.get("target_client", 0) if atk_cfg.get("name", "none") != "none" else None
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
            "attack": atk_cfg.get("name", "none"), "attack_regime": atk_cfg.get("regime"),
            "target_client": target,
            "observation": srv.observation_mode, "visible_clients": list(srv.visible_clients),
            "participation": (cfg.get("participation") or {}).get("mode", "full"),
            "freeze_after_round": srv.freeze_after_round, "attack_round": attack_round,
            "keep_global_fixed": srv.keep_global_fixed,
            "active_composition": srv.active_composition,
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
        secure_agg=parts_def.secure_agg,
        he_backend=parts_def.he_backend,
        config=srv,
        server_defense=parts_def.server,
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
        frozen = srv.keep_global_fixed or (
            srv.freeze_after_round is not None and round_idx >= srv.freeze_after_round)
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
        if attack is not None:
            payload.update(attack.live_metrics(gt_recorder.ground_truth))
        progress.emit("round", **payload)

    t0 = time.perf_counter()
    server.run(
        tcfg["rounds"],
        attack=attack,
        on_round_end=on_round_end,
        ground_truth_recorder=gt_recorder,
        on_client_end=on_client_end,
        attack_until=attack_round,
    )
    wall_time = time.perf_counter() - t0

    if attack is not None:
        progress.emit("phase", name=f"ataque {atk_cfg.get('name')}: início")
    attack_results = attack.finalize(gt_recorder.ground_truth) if attack else {}
    if attack_round is not None:
        attack_results["attack_round"] = attack_round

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
            "peak_rss_mb": _process_peak_rss_mb(),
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
    parser.add_argument("--config", required=True, type=str,
                        help="arquivo YAML ou só o nome (procura no núcleo e nas extensões)")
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

    config_path = catalog.find_file(args.config)
    if not Path(args.config).is_file():
        print(f"configuração encontrada em {config_path}")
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
    aname = (cfg.get("attack") or {}).get("name", "none")
    if attack and aname not in (None, "none"):
        comp = catalog.get("attack", aname)
        if comp.summarize is not None:
            line = comp.summarize(attack)
        else:
            scalars = [f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in attack.items()
                       if isinstance(v, (int, float)) and not isinstance(v, bool)]
            line = " ".join(scalars[:8])
        print("  ataque: " + line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
