"""Varredura de inversão de modelo: sementes x escala de ruído de DP local.

Para cada (semente, ruído) executa o cenário com `model_inversion` (os dois sobre o mesmo modelo) e
registra SSIM/PSNR/MSE médios de cada ataque (loss-based e naive). Compara cada ruído contra o ruído 0 com o
teste de Mann-Whitney (metodologia do artigo SBSeg 2025). Saída:
results/inversion_sweep.csv e results/inversion_sweep_stats.csv.

Usa por padrão experiments/configs/paper_replication.yaml (cenário do artigo, DP absoluta
sobre os pesos, mesma escala de noise_scale do artigo).

Uso: python scripts/run_inversion_sweep.py [--seeds 30] [--noise 0 0.02 0.05 0.07 0.1]
         [--workers 6] [--config experiments/configs/paper_replication.yaml]
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.stats import mann_whitney  # noqa: E402
from experiments.runner import run_experiment  # noqa: E402

METRICS = ("ssim", "psnr", "mse")
METHODS = ("loss", "naive")


def _init_worker() -> None:
    import torch

    torch.set_num_threads(1)


def _run_one(job) -> dict:
    base, seed, noise, keep_runs = job
    cfg = copy.deepcopy(base)
    cfg["experiment"].update(seed=seed, name=f"inv_dp{noise}")
    if cfg["defense"]["name"] == "dp_local":
        cfg["defense"]["dp"]["noise_scale"] = noise
    elif noise != 0.0:
        raise ValueError("a varredura de ruído exige defense.name = dp_local")
    summary = run_experiment(cfg)
    if not keep_runs:  # cada execução grava ~23 MB (observações e verdade fundamental)
        shutil.rmtree(summary["run"]["run_dir"], ignore_errors=True)
    att = summary["attack"]
    row = {"seed": seed, "noise_scale": noise,
           "final_accuracy": summary["final"]["accuracy"], "regime": att.get("regime")}
    for method in METHODS:
        for metric in METRICS:
            row[f"{metric}_{method}"] = att.get(f"mean_{metric}_{method}")
    print(f"seed={seed} ruído={noise} ssim_loss={row['ssim_loss']:.4f} "
          f"ssim_naive={row['ssim_naive']:.4f} acc={row['final_accuracy']:.3f}", flush=True)
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="experiments/configs/paper_replication.yaml")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--start-seed", type=int, default=1)
    ap.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.02, 0.05, 0.07, 0.1])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--keep-runs", action="store_true", help="não apagar os diretórios de execução")
    ap.add_argument("--output-root", default="results/inversion_sweep_runs")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    base = yaml.safe_load(open(args.config, encoding="utf-8"))
    base["experiment"]["output_root"] = args.output_root
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    partial = out / "inversion_sweep_partial.jsonl"
    done = {}
    if partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # linha truncada por uma interrupção: refaz o par
                continue
            done[(r["seed"], r["noise_scale"])] = r
    todo = [(seed, noise) for seed in range(args.start_seed, args.start_seed + args.seeds)
            for noise in args.noise if (seed, noise) not in done]
    print(f"{len(done)} já concluídas, {len(todo)} a executar", flush=True)
    jobs = [(base, seed, noise, args.keep_runs) for seed, noise in todo]
    rows = []

    def _record(row: dict) -> None:
        # Só o processo principal escreve o progresso (anexar de vários processos não é atômico).
        rows.append(row)
        with open(partial, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + chr(10))

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
            for row in pool.map(_run_one, jobs):
                _record(row)
    else:
        _init_worker()
        for j in jobs:
            _record(_run_one(j))
    rows = list(done.values()) + rows
    rows.sort(key=lambda r: (r["seed"], r["noise_scale"]))

    df = pd.DataFrame(rows)
    df.to_csv(out / "inversion_sweep.csv", index=False)

    stats = []
    ref = df[df.noise_scale == args.noise[0]]
    for noise in args.noise[1:]:
        cur = df[df.noise_scale == noise]
        for method in METHODS:
            for metric in METRICS:
                col = f"{metric}_{method}"
                a, b = ref[col].dropna(), cur[col].dropna()
                if len(a) and len(b):
                    stats.append({"vs_noise": args.noise[0], "noise_scale": noise,
                                  "method": method, "metric": metric,
                                  "median_ref": float(a.median()), "median_cur": float(b.median()),
                                  **mann_whitney(a, b)})
    stats_df = pd.DataFrame(stats)
    stats_df.to_csv(out / "inversion_sweep_stats.csv", index=False)
    if not stats_df.empty:
        print(stats_df[["noise_scale", "method", "metric", "median_ref", "median_cur", "p_value"]]
              .to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
