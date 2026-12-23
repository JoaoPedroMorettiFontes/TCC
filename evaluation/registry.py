"""Registro de execuções: configuração efetiva, ambiente, métricas e artefatos.

Schema (ver docs/especificacao.md, seção 4): cada execução gera um diretório
results/<timestamp>__<nome>__seed<N>/ com config.yaml, environment.json,
rounds.csv, observations.npz, ground_truth.npz, attack_results.json e summary.json.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from federated.types import GroundTruth, RoundObservation

PACKAGES = [
    "torch",
    "torchvision",
    "numpy",
    "scipy",
    "pandas",
    "tenseal",
    "flwr",
    "scikit-image",
]


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _torch_threads() -> int | None:
    try:
        import torch

        return int(torch.get_num_threads())
    except Exception:
        return None


def environment_info() -> dict:
    info: dict = {
        "python": sys.version,
        "platform": platform.platform(),
        "git_commit": _git_commit(),
        # os resultados em ponto flutuante dependem do número de threads do torch (as suítes
        # usam 1); reproduzir bit a bit exige o mesmo valor
        "torch_num_threads": _torch_threads(),
        "packages": {},
    }
    for pkg in PACKAGES:
        try:
            info["packages"][pkg] = metadata.version(pkg)
        except Exception:
            info["packages"][pkg] = None
    return info


class RunRegistry:
    """Escreve os artefatos de uma execução num diretório único."""

    def __init__(self, output_root: str | Path, name: str, seed: int, config: dict):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = Path(output_root) / f"{timestamp}__{name}__seed{seed}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._round_records: list[dict] = []

        with open(self.run_dir / "config.yaml", "w", encoding="utf-8") as fh:
            yaml.safe_dump(config, fh, allow_unicode=True, sort_keys=False)
        with open(self.run_dir / "environment.json", "w", encoding="utf-8") as fh:
            json.dump(environment_info(), fh, indent=2, ensure_ascii=False)

    def log_round(self, record: dict) -> None:
        self._round_records.append(record)

    def save_rounds(self) -> None:
        df = pd.DataFrame(self._round_records)
        df.to_csv(self.run_dir / "rounds.csv", index=False)

    def save_observations(self, observations: list[RoundObservation]) -> None:
        used = [o for o in observations if o.aggregate_vector is not None]
        if not used:
            return
        num_clients = max(max(o.participants) for o in used) + 1
        A = np.stack([o.aggregate_vector for o in used])
        P = np.zeros((len(used), num_clients), dtype=np.float64)
        for r, obs in enumerate(used):
            for cid, p in obs.weights.items():
                P[r, cid] = p
        np.savez_compressed(
            self.run_dir / "observations.npz",
            A=A,
            P=P,
            rounds=np.array([o.round_idx for o in used], dtype=np.int64),
            modes=np.array([o.mode for o in used]),
        )

    def save_ground_truth(self, ground_truth: GroundTruth) -> None:
        if not ground_truth.rounds:
            return
        ids = ground_truth.client_ids()
        num_clients = max(ids) + 1
        rounds = ground_truth.rounds
        first = next(
            (v for r in rounds for v in r.vectors_post_defense.values()), None
        )
        if first is None:
            return
        dim = first.size
        R = len(rounds)
        G_post = np.zeros((R, num_clients, dim), dtype=np.float64)
        G_pre = np.zeros((R, num_clients, dim), dtype=np.float64)
        M_post = np.zeros((R, num_clients), dtype=bool)
        M_pre = np.zeros((R, num_clients), dtype=bool)
        for r, gt_round in enumerate(rounds):
            for cid, vec in gt_round.vectors_post_defense.items():
                G_post[r, cid] = vec
                M_post[r, cid] = True
            for cid, vec in gt_round.vectors_pre_defense.items():
                G_pre[r, cid] = vec
                M_pre[r, cid] = True
        np.savez_compressed(
            self.run_dir / "ground_truth.npz",
            G_post=G_post,
            G_pre=G_pre,
            M_post=M_post,
            M_pre=M_pre,
            round_indices=np.array([r.round_idx for r in rounds], dtype=np.int64),
        )

    def save_attack_results(self, results: dict) -> None:
        with open(self.run_dir / "attack_results.json", "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2, ensure_ascii=False, default=str)

    def save_summary(self, summary: dict) -> None:
        with open(self.run_dir / "summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False, default=str)
