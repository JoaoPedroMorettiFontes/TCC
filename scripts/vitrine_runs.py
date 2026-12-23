"""Cenários de vitrine: as execuções que a página inicial da interface e as figuras do texto usam.

Uso:
    python scripts/vitrine_runs.py                  # roda todas as configurações vitrine_*
    python scripts/vitrine_runs.py loss_based       # só as que contêm o texto (loss_based, naive, gi...)
    python scripts/vitrine_runs.py --figure-only    # refaz só as figuras, a partir de results/

As configurações vitrine_*.yaml vêm do catálogo: primeiro as do núcleo (loss-based e naive, cada um
nas condições de [12], com ruído gaussiano e com agregação segura), depois as que cada extensão traz.
Cada ataque desenha as próprias figuras (gancho figures do módulo `analysis` do registro).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import catalog  # noqa: E402
from experiments.runner import run_experiment  # noqa: E402


def run_all(out_root: Path, only: list[str]) -> None:
    import torch

    torch.set_num_threads(1)  # como nas suítes: a soma em ponto flutuante depende das threads
    for name, path in catalog.config_files().items():
        if not name.startswith("vitrine_") or (only and not any(o in name for o in only)):
            continue
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not catalog.is_enabled("attack", cfg["attack"]["name"]):
            print(name, "pulado: ataque desligado", flush=True)
            continue
        cfg["experiment"]["output_root"] = str(out_root)
        print_run(name, run_experiment(cfg))


def print_run(name: str, summary: dict) -> None:
    """Uma linha por execução: acurácia e as medidas de destaque do ataque (chave highlights do registro)."""
    att = summary["attack"]
    keys = catalog.get("attack", att["attack"]).extra.get("highlights", ())
    shown = {k: round(float(att[k]), 4) for k in keys if att.get(k) is not None}
    print(name, f"acurácia {summary['final']['accuracy']:.3f}", shown, flush=True)


def draw_figures(out_root: Path, fig_dir: Path) -> None:
    for figures in catalog.analysis_hooks("figures"):
        for path in figures(out_root, fig_dir):
            print("figura em", path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("only", nargs="*", help="só os cenários cujo nome contém estes textos")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--figures", default=str(ROOT / "notes" / "figuras"), help="pasta das figuras")
    ap.add_argument("--figure-only", action="store_true")
    args = ap.parse_args(argv)
    out_root = Path(args.out)
    if not args.figure_only:
        run_all(out_root, args.only)
    draw_figures(out_root, Path(args.figures))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
