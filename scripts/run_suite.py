"""Executa uma suite de experimentos (condições x sementes) em paralelo, com retomada.

Uso:
    python scripts/run_suite.py <suite> --out results/suites/<suite> --workers 4

<suite> é o nome ou o caminho do YAML; o nome é procurado em experiments/suites/ e na pasta suites/
de cada extensão (experiments/catalog.py, suite_files).

Cada execução é removida após a extração das métricas (cada uma grava ~20 MB de
observações e verdade fundamental); use --keep-runs para preservá-las. O progresso é
gravado em <out>/rows.jsonl e a execução pode ser retomada: pares (condição, semente)
já concluídos são pulados. Saídas: rows.csv, summary.csv e stats.csv (Wilcoxon pareado por semente contra
a condição de referência da suite).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.suite import (  # noqa: E402
    DEFAULT_STATS_METRICS,
    apply_overrides,
    compare_to_reference,
    extract_row,
    summarize,
)
from experiments import catalog  # noqa: E402
from experiments.runner import run_experiment  # noqa: E402


def _init_worker() -> None:
    import torch

    torch.set_num_threads(1)


def _run_job(job: dict) -> dict:
    cfg = apply_overrides(job["base"], job["overrides"])
    cfg["experiment"].update(
        name=f"{job['suite']}__{job['condition']}", seed=job["seed"], output_root=job["runs_root"]
    )
    summary = run_experiment(cfg)
    row = {"condition": job["condition"], "seed": job["seed"]}
    row.update(extract_row(summary, summary["run"]["run_dir"]))
    if not job["keep_runs"]:
        shutil.rmtree(summary["run"]["run_dir"], ignore_errors=True)
    print(f"{job['condition']} seed={job['seed']} acc={row.get('final_accuracy')}", flush=True)
    return row


def _append_row(path: Path, row: dict) -> None:
    """Somente o processo principal escreve (no Windows, anexar a partir de vários processos
    não é atômico e chegou a intercalar linhas)."""
    with open(path, "ab") as fh:
        fh.write((json.dumps(row) + chr(10)).encode("utf-8"))
        fh.flush()


def read_rows(path: Path) -> list[dict]:
    """Lê rows.jsonl tolerando linhas em branco, truncadas ou coladas (vários objetos numa linha).

    Linhas irrecuperáveis são descartadas; os pares (condição, semente) correspondentes não
    contam como concluídos e são refeitos na retomada.
    """
    rows: list[dict] = []
    if not path.exists():
        return rows
    decoder = json.JSONDecoder()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        text = line.strip()
        while text:
            try:
                obj, end = decoder.raw_decode(text)
            except json.JSONDecodeError:
                break
            if isinstance(obj, dict) and "condition" in obj and "seed" in obj:
                rows.append(obj)
            text = text[end:].strip()
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("suite")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, help="sobrescreve o número de sementes da suite")
    ap.add_argument("--keep-runs", action="store_true")
    args = ap.parse_args(argv)

    suite = yaml.safe_load(catalog.find_file(args.suite, "suite").read_text(encoding="utf-8"))
    base = yaml.safe_load(catalog.find_file(suite["base"]).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs_root = out / "runs"
    rows_path = out / "rows.jsonl"

    existing = read_rows(rows_path)
    if rows_path.exists():
        # reescreve o arquivo só com linhas válidas (repara escritas concorrentes antigas)
        rows_path.write_text("".join(json.dumps(r) + chr(10) for r in existing), encoding="utf-8")
    done = {(r["condition"], r["seed"]) for r in existing}

    start = suite.get("start_seed", 1)
    jobs = []
    for cond in suite["conditions"]:
        n = args.seeds or cond.get("seeds", suite.get("seeds", 30))
        for seed in range(start, start + n):
            if (cond["name"], seed) in done:
                continue
            jobs.append(
                {
                    "suite": suite["name"],
                    "condition": cond["name"],
                    "overrides": cond.get("set", {}),
                    "seed": seed,
                    "base": base,
                    "runs_root": str(runs_root),
                    "keep_runs": args.keep_runs,
                    "rows_path": str(rows_path),
                }
            )
    print(f"{len(done)} concluídas, {len(jobs)} a executar", flush=True)

    if args.workers > 1:
        # fresh_process: um processo novo por execução, para que o pico de memória
        # (peak_rss_mb) seja o da execução e não o acumulado das anteriores no mesmo processo
        per_child = 1 if suite.get("fresh_process") else None
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                                 max_tasks_per_child=per_child) as pool:
            futures = [pool.submit(_run_job, job) for job in jobs]
            for fut in as_completed(futures):
                _append_row(rows_path, fut.result())
    else:
        _init_worker()  # mesmo número de threads do caminho paralelo: os resultados dependem dele
        for job in jobs:
            _append_row(rows_path, _run_job(job))

    rows = read_rows(rows_path)
    df = pd.DataFrame(rows)
    # duas execuções da mesma suíte ao mesmo tempo (por exemplo, uma retomada enquanto a
    # anterior ainda rodava) gravam o mesmo par (condição, semente) duas vezes; com a mesma
    # semente e 1 thread as linhas são idênticas, então fica uma
    df = df.drop_duplicates(["condition", "seed"], keep="last")
    order = [c["name"] for c in suite["conditions"]]
    df["condition"] = pd.Categorical(df["condition"], order, ordered=True)
    df = df.sort_values(["condition", "seed"]).reset_index(drop=True)
    df["condition"] = df["condition"].astype(str)
    df.to_csv(out / "rows.csv", index=False)

    metrics = suite.get("metrics") or DEFAULT_STATS_METRICS
    extra = [c for c in df.columns if c.startswith("eff_")]
    summarize(df, metrics + extra).to_csv(out / "summary.csv", index=False)
    ref = suite.get("reference")
    if ref:
        compare_to_reference(df, ref, metrics).to_csv(out / "stats.csv", index=False)
    if runs_root.exists() and not any(runs_root.iterdir()):
        runs_root.rmdir()
    print(f"saídas em {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
