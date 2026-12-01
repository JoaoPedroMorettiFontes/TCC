"""Consolida os resultados das execuções em uma tabela única.

Lê results/*/summary.json e results/*/attack_results.json e produz
results/results_summary.csv com uma linha por execução.

Uso: python scripts/collect_results.py [--root results]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def load_rows(root: Path) -> list[dict]:
    rows = []
    for run_dir in sorted(root.glob("*__seed*")):
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            continue
        with open(summary_path, "r", encoding="utf-8") as fh:
            summary = json.load(fh)
        attack = summary.get("attack") or {}
        target = attack.get("target_metrics") or {}
        rows.append(
            {
                "run_dir": run_dir.name,
                "name": summary["run"]["name"],
                "seed": summary["run"]["seed"],
                "rounds": summary["run"]["rounds"],
                "defense": summary.get("defense", {}).get("name"),
                "final_accuracy": summary["final"]["accuracy"],
                "wall_time_s": summary["run"]["wall_time_s"],
                "attack_P_rank": attack.get("P_rank"),
                "attack_P_condition": attack.get("P_condition"),
                "attack_mean_rel_l2": attack.get("mean_rel_l2_post"),
                "target_rel_l2_post": target.get("rel_l2_post"),
                "target_rel_l2_pre": target.get("rel_l2_pre"),
                "target_cosine_post": target.get("cosine_post"),
                "target_contribution_rel_std": target.get("contribution_rel_std"),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    root = Path(args.root)
    rows = load_rows(root)
    if not rows:
        print("nenhuma execução encontrada em", root)
        return 1

    df = pd.DataFrame(rows).sort_values(["name", "seed"])
    out_path = Path(args.out) if args.out else root / "results_summary.csv"
    df.to_csv(out_path, index=False)
    print(df.to_string(index=False))
    print(f"\ntabela salva em {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
