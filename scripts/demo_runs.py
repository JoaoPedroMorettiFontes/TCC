"""Execuções de demonstração, uma semente cada, para abrir na interface (aba Resultados).

Uso:
    python scripts/demo_runs.py                  # roda as demonstrações em results/
    python scripts/demo_runs.py --figure-only    # só refaz as figuras a partir de results/

Primeiro as do núcleo; as demais usam configurações de extensões e são puladas se a extensão não
estiver em plugins/:
  1. loss_based: ataque loss-based no cenário de [12], com controles (4 classes);
  2. naive: ataque naive no mesmo cenário;
  3. isolation_random: isolamento de contribuições sob agregação segura;
  4. gi_individual: inversão de gradientes, servidor vê o delta (h=100, n=16);
  5. gi_secure_agg: a mesma, mas o servidor só vê agregados e isola o alvo (pares ativos);
  6. gi_paper_model: inversão de gradientes no modelo e tamanho de [12] (h=10, n=50).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluation.suite import apply_overrides  # noqa: E402
from experiments import catalog  # noqa: E402
from experiments.runner import run_experiment  # noqa: E402
from vitrine_runs import draw_figures, print_run  # noqa: E402

DEMOS = {
    "demo_loss_based": ("vitrine_loss_based", {"attack.target_classes": [0, 3, 7, 9]}),
    "demo_naive": ("vitrine_naive", {"attack.target_classes": [0, 3, 7, 9]}),
    "demo_isolation_random": ("controlled_isolation_random", {}),
    "demo_gi_individual": ("gradient_inversion", {}),
    "demo_gi_secure_agg": ("gradient_inversion", {
        "server": {"observation": "aggregate", "freeze_after_round": 30, "active_composition": True},
        "defense": {"name": "secure_agg"}, "participation": {"mode": "pairs"}, "training.rounds": 40}),
    "demo_gi_paper_model": ("gradient_inversion", {
        "model.hidden_dims": [10], "data.samples_per_client": 50, "data.batch_size": 50}),
}


def run_demos(out_root: Path) -> dict[str, Path]:
    dirs = {}
    for name, (config, overrides) in DEMOS.items():
        if config not in catalog.config_files():
            print(name, f"pulada: configuração {config} não instalada", flush=True)
            continue
        base = yaml.safe_load(catalog.find_file(config).read_text(encoding="utf-8"))
        cfg = apply_overrides(base, overrides)
        cfg["experiment"].update(name=name, output_root=str(out_root))
        summary = run_experiment(cfg)
        dirs[name] = Path(summary["run"]["run_dir"])
        print_run(name, summary)
    return dirs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--figures", default=str(ROOT / "notes" / "figuras"), help="pasta das figuras")
    ap.add_argument("--figure-only", action="store_true")
    args = ap.parse_args(argv)
    out_root = Path(args.out)
    if not args.figure_only:
        import torch

        torch.set_num_threads(1)  # como nas suítes: a soma em ponto flutuante depende das threads
        run_demos(out_root)
    draw_figures(out_root, Path(args.figures))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
