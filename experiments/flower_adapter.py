"""Adapter Flower: reproduz o cenário controlado com o framework de mercado.

Objetivo (validação de realismo da plataforma): o mesmo laço FedAvg, as mesmas
partições, sementes e defesas de cliente rodam sobre a simulação do Flower
(ClientApp/NumPyClient + Strategy), e o que o servidor observa é registrado com
a mesma semântica do núcleo próprio. As trajetórias são comparadas: participantes
por rodada, vetores agregados e acurácia final.

Escopo: defesas de cliente suportadas aqui são "none" e "dp_local". O protótipo
HE e a agregação segura simulada rodam no núcleo próprio (o primeiro não trafega
como ndarray; o segundo tem implementação nativa própria no Flower, deixada como
extensão de comparação).

Uso:
    python -m experiments.flower_adapter --config experiments/configs/controlled_baseline.yaml --rounds 5
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import yaml
from flwr.client import NumPyClient
from flwr.common import (
    FitIns,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server import ServerConfig
from flwr.server.strategy import FedAvg
from flwr.simulation import start_simulation

from attacks.isolation import ContributionIsolationAttack
from data.datasets import load_dataset_flat, make_client_tensors
from data.partitions import build_partition
from defenses.dp.local_dp import LocalDPDefense
from evaluation.metrics import evaluate_model
from experiments.runner import client_batch_size, client_seed, seed_everything
from federated.client import FederatedClient
from federated.participant_selection import build_selector
from federated.state import state_to_vector, vector_to_state
from federated.types import (
    GroundTruth,
    GroundTruthRound,
    RoundObservation,
)
from models import make_model_fn


def _state_from_arrays(arrays, template) -> OrderedDict:
    return OrderedDict(
        (key, torch.as_tensor(arr.copy())) for key, arr in zip(template.keys(), arrays)
    )


class PlatformNumPyClient(NumPyClient):
    """Cliente Flower que delega o treino local ao FederatedClient da plataforma."""

    def __init__(self, cid, x, y, model_fn, seed, local_epochs, lr, batch_size, defense):
        self.cid = cid
        self.template = OrderedDict(model_fn().state_dict())
        self.client = FederatedClient(
            client_id=cid,
            x=x,
            y=y,
            model_fn=model_fn,
            seed=seed,
            device="cpu",
            local_epochs=local_epochs,
            lr=lr,
            batch_size=batch_size,
            defense=defense,
        )

    def fit(self, parameters, config):
        global_state = _state_from_arrays(parameters, self.template)
        server_round = int(config.get("server_round", 1))
        update = self.client.local_train(global_state, round_idx=server_round - 1)
        if update.vector is None:
            raise ValueError("adapter Flower não suporta defesas que enviam apenas cifras")
        delta_state = vector_to_state(update.vector, self.template)
        arrays = [v.numpy() for v in delta_state.values()]
        metrics = {
            "partition-id": float(self.cid),
            "local_loss": float(update.meta.get("local_loss", 0.0)),
        }
        return arrays, update.num_samples, metrics

    def evaluate(self, parameters, config):  # pragma: no cover
        raise NotImplementedError("avaliação centralizada é feita pelo driver")


class RecordingFedAvg(FedAvg):
    """Strategy que escolhe participantes pela plataforma e registra observações.

    Registra exatamente o que o servidor vê em cada rodada: participantes, pesos
    FedAvg e o agregado (deltas). Pode manter o modelo global fixo (condição de
    contribuição constante) e alimentar o ataque de isolamento em tempo real.
    """

    def __init__(
        self,
        initial_parameters,
        selector,
        keep_global_fixed: bool,
        num_clients: int,
        attack=None,
    ):
        super().__init__(
            fraction_fit=1.0,
            fraction_evaluate=0.0,
            min_fit_clients=1,
            min_evaluate_clients=0,
            min_available_clients=num_clients,
            initial_parameters=initial_parameters,
        )
        self.selector = selector
        self.keep_global_fixed = keep_global_fixed
        self.attack = attack
        self.current_parameters = initial_parameters
        self.observations: list[RoundObservation] = []
        self.truth = GroundTruth()
        self.global_history: list[list[np.ndarray]] = []

    @staticmethod
    def _partition_of(proxy) -> int:
        return int(getattr(proxy, "partition_id", proxy.cid))

    def configure_fit(self, server_round, parameters, client_manager):
        self.current_parameters = parameters
        proxies = client_manager.all()
        chosen = self.selector.select(server_round - 1, len(proxies))
        by_partition = {self._partition_of(p): p for p in proxies.values()}
        return [
            (by_partition[cid], FitIns(parameters, {"server_round": server_round}))
            for cid in chosen
        ]

    def aggregate_fit(self, server_round, results, failures):
        deltas: dict[int, list[np.ndarray]] = {}
        num_samples: dict[int, int] = {}
        for proxy, fit_res in results:
            cid = self._partition_of(proxy)
            deltas[cid] = [
                np.asarray(arr, dtype=np.float64)
                for arr in parameters_to_ndarrays(fit_res.parameters)
            ]
            num_samples[cid] = fit_res.num_examples

        total = sum(num_samples.values())
        weights = {cid: n / total for cid, n in num_samples.items()}
        num_arrays = len(next(iter(deltas.values())))
        aggregate = [
            sum(deltas[cid][k] * weights[cid] for cid in deltas)
            for k in range(num_arrays)
        ]

        agg_vec = np.concatenate([arr.reshape(-1) for arr in aggregate])
        obs = RoundObservation(
            round_idx=server_round - 1,
            participants=sorted(deltas.keys()),
            weights=weights,
            num_samples=num_samples,
            mode="aggregate",
            aggregate_vector=agg_vec,
        )
        self.observations.append(obs)
        if self.attack is not None:
            self.attack.observe(obs)

        gt_round = GroundTruthRound(
            round_idx=server_round - 1, participants=sorted(deltas.keys())
        )
        for cid, arrays in deltas.items():
            vec = np.concatenate([a.reshape(-1) for a in arrays])
            gt_round.vectors_post_defense[cid] = vec
            gt_round.vectors_pre_defense[cid] = vec.copy()
        self.truth.rounds.append(gt_round)

        if self.keep_global_fixed:
            new_parameters = self.current_parameters
        else:
            old = parameters_to_ndarrays(self.current_parameters)
            new = [(o.astype(np.float64) + a).astype(np.float32) for o, a in zip(old, aggregate)]
            new_parameters = ndarrays_to_parameters(new)

        self.global_history.append(parameters_to_ndarrays(new_parameters))
        return new_parameters, {}


def build_client_fn(cfg: dict, seed: int):
    dcfg = cfg["data"]
    mcfg = cfg["model"]
    tcfg = cfg["training"]
    num_clients = dcfg["num_clients"]

    def client_fn(context):
        """Devolve um Client do Flower (NumPyClient convertido por to_client())."""
        cid = int(context.node_config["partition-id"])
        x_train, y_train, _, _ = load_dataset_flat(
            dcfg.get("dataset", "mnist"), root=dcfg.get("root", "data/raw"), download=False
        )
        parts = build_partition(dcfg, y_train.numpy(), num_clients, seed)
        x, y = make_client_tensors(x_train, y_train, parts[cid])
        model_fn = make_model_fn(
            mcfg["name"], seed=seed, **{k: v for k, v in mcfg.items() if k != "name"}
        )
        defense = None
        dname = (cfg.get("defense") or {}).get("name", "none")
        if dname == "dp_local":
            dp = (cfg.get("defense") or {}).get("dp", {})
            defense = LocalDPDefense(
                noise_scale=dp.get("noise_scale", 0.0),
                clip_norm=dp.get("clip_norm"),
                convention=dp.get("convention", "relative_delta"),
                seed=seed,
            )
        elif dname not in ("none",):
            raise ValueError(f"defesa '{dname}' não suportada no adapter Flower")
        return PlatformNumPyClient(
            cid=cid,
            x=x,
            y=y,
            model_fn=model_fn,
            seed=client_seed(seed, cid),
            local_epochs=tcfg.get("local_epochs", 5),
            lr=tcfg.get("lr", 0.1),
            batch_size=client_batch_size(cfg),
            defense=defense,
        ).to_client()

    return client_fn


def run_flower(cfg: dict, rounds: int) -> dict:
    """Executa o cenário no Flower e devolve observações, verdade e acurácia final."""
    exp = cfg["experiment"]
    seed = exp.get("seed", 0)
    seed_everything(seed)

    dcfg = cfg["data"]
    mcfg = cfg["model"]
    num_clients = dcfg["num_clients"]

    _, _, x_test, y_test = load_dataset_flat(
        dcfg.get("dataset", "mnist"), root=dcfg.get("root", "data/raw")
    )

    model_fn = make_model_fn(
        mcfg["name"], seed=seed, **{k: v for k, v in mcfg.items() if k != "name"}
    )
    global_state = model_fn().state_dict()
    initial_parameters = ndarrays_to_parameters(
        [v.numpy() for v in global_state.values()]
    )

    selector = build_selector(cfg.get("participation", {}), num_clients, seed)
    attack_cfg = cfg.get("attack") or {}
    attack = None
    if attack_cfg.get("name") not in (None, "none"):
        attack = ContributionIsolationAttack(target_client=attack_cfg.get("target_client"))

    strategy = RecordingFedAvg(
        initial_parameters=initial_parameters,
        selector=selector,
        keep_global_fixed=(cfg.get("server") or {}).get("keep_global_fixed", False),
        num_clients=num_clients,
        attack=attack,
    )

    # Ray enxuto (a simulação é pequena): CPUs e memória de objetos limitadas por ambiente
    ray_init_args = {
        "num_cpus": int(os.environ.get("TCC_RAY_CPUS", "2")),
        "object_store_memory": int(os.environ.get("TCC_RAY_OBJECT_MB", "256")) * 1024**2,
        "include_dashboard": False,
        "ignore_reinit_error": True,
    }
    t0 = time.perf_counter()
    start_simulation(
        client_fn=build_client_fn(cfg, seed),
        num_clients=num_clients,
        config=ServerConfig(num_rounds=rounds),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0.0},
        ray_init_args=ray_init_args,
    )
    wall_time = time.perf_counter() - t0

    final_arrays = strategy.global_history[-1] if strategy.global_history else [
        v.numpy() for v in global_state.values()
    ]
    final_model = model_fn()
    final_model.load_state_dict(
        {
            key: torch.as_tensor(arr.copy())
            for key, arr in zip(final_model.state_dict().keys(), final_arrays)
        }
    )
    metrics = evaluate_model(final_model, x_test, y_test)

    attack_results = attack.finalize(strategy.truth) if attack is not None else {}
    return {
        "strategy": strategy,
        "final_metrics": metrics,
        "attack_results": attack_results,
        "wall_time_s": wall_time,
    }


def compare_with_engine(cfg: dict, flower_result: dict) -> dict:
    """Compara a trajetória do Flower com a do núcleo próprio na mesma configuração."""
    from experiments.runner import run_experiment

    load_cfg = yaml.safe_load(yaml.safe_dump(cfg))
    engine_summary = run_experiment(load_cfg)
    run_dir = Path(engine_summary["run"]["run_dir"])

    data = np.load(run_dir / "observations.npz")
    engine_A = data["A"]
    strategy = flower_result["strategy"]
    flower_A = np.stack([o.aggregate_vector for o in strategy.observations])

    import pandas as pd

    engine_rounds = pd.read_csv(run_dir / "rounds.csv")
    engine_participants = [
        [int(c) for c in str(row).split()] for row in engine_rounds["participants"]
    ]

    rounds = min(len(engine_A), len(flower_A), len(engine_participants))
    rel_diffs = [
        float(np.linalg.norm(engine_A[r] - flower_A[r]) / max(np.linalg.norm(engine_A[r]), 1e-12))
        for r in range(rounds)
    ]
    participants_match = all(
        engine_participants[r] == strategy.observations[r].participants
        for r in range(rounds)
    )

    comparison = {
        "rounds_compared": rounds,
        "aggregate_rel_diff_max": max(rel_diffs) if rel_diffs else None,
        "aggregate_rel_diff_mean": float(np.mean(rel_diffs)) if rel_diffs else None,
        "engine_final_accuracy": engine_summary["final"]["accuracy"],
        "flower_final_accuracy": flower_result["final_metrics"]["accuracy"],
        "accuracy_abs_diff": abs(
            engine_summary["final"]["accuracy"] - flower_result["final_metrics"]["accuracy"]
        ),
        "participants_match": participants_match,
        "engine_run_dir": str(run_dir),
        "flower_wall_time_s": flower_result["wall_time_s"],
    }
    if flower_result["attack_results"]:
        comparison["engine_attack"] = engine_summary.get("attack", {})
        comparison["flower_attack"] = flower_result["attack_results"]
    return comparison


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Valida o núcleo próprio contra o Flower")
    parser.add_argument("--config", required=True)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--skip-engine", action="store_true")
    args = parser.parse_args(argv)

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    rounds = args.rounds or cfg["training"]["rounds"]

    flower_result = run_flower(cfg, rounds)
    print(
        f"[flower] acurácia final={flower_result['final_metrics']['accuracy']:.4f} "
        f"tempo={flower_result['wall_time_s']:.1f}s"
    )

    out_dir = Path("results") / f"flower_comparison__{cfg['experiment']['name']}"
    out_dir.mkdir(parents=True, exist_ok=True)

    comparison = {}
    if not args.skip_engine:
        # mesma quantidade de rodadas dos dois lados para comparação justa
        cfg["training"]["rounds"] = rounds
        comparison = compare_with_engine(cfg, flower_result)
        print(json.dumps(comparison, indent=2, ensure_ascii=False, default=str))

    with open(out_dir / "comparison.json", "w", encoding="utf-8") as fh:
        json.dump(comparison, fh, indent=2, ensure_ascii=False, default=str)
    print(f"comparação salva em {out_dir / 'comparison.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
