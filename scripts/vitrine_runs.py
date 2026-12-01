"""Cenários de vitrine: cada ataque no melhor caso para o atacante, e a defesa que o desfaz.

Uso:
    python scripts/vitrine_runs.py                 # roda todos (experiments/configs/vitrine_*.yaml)
    python scripts/vitrine_runs.py gi_individual   # só os que contêm o texto
    python scripts/vitrine_runs.py --figure-only   # refaz notes/figuras/vitrine.png a partir de results/

As configurações vêm de varreduras registradas no guia (seção 6.8): muitos clientes com poucas
amostras cada (o modelo global aprende com o conjunto; o delta de cada cliente cobre só 8
imagens), camada oculta larga (mais neurônios ativados por uma única amostra) e treino local em
lote completo (o atacante simula o treino exatamente). A interface mostra as execuções na
página inicial; a figura vai para o texto.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.runner import run_experiment  # noqa: E402

CONFIGS = ROOT / "experiments" / "configs"
KEYS = ("analytic_recovered_frac", "analytic_ssim", "gain_analytic_ssim", "matching_ssim",
        "matching_recovered_frac", "gain_matching_ssim", "blank_ssim", "mia_auc", "mia_auc_control",
        "recovery_rel_l2_post", "mean_rel_l2_post", "P_rank", "imprint_recovered_frac", "imprint_ssim",
        "mean_ssim_loss", "mean_ssim_loss_control", "gain_ssim_loss")


def run_all(out_root: Path, only: list[str]) -> None:
    for path in sorted(CONFIGS.glob("vitrine_*.yaml")):
        if only and not any(o in path.stem for o in only):
            continue
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        cfg["experiment"]["output_root"] = str(out_root)
        summary = run_experiment(cfg)
        att = summary["attack"]
        shown = {k: round(float(att[k]), 4) for k in KEYS if att.get(k) is not None}
        print(path.stem, f"acurácia {summary['final']['accuracy']:.3f}", shown, flush=True)


def figure(out_root: Path, fig_path: Path) -> None:
    """Uma faixa por cenário com reconstruções: real, analítico, casamento (mesma amostra por coluna)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ui import viz

    bands = []
    for name, label in (("vitrine_gi_individual", "servidor vê o delta"),
                        ("vitrine_gi_secure_agg", "agregação segura\n+ isolamento"),
                        ("vitrine_gi_dp", "com DP no delta"),
                        ("vitrine_gi_imprint", "servidor adultera\no modelo (64 amostras)")):
        found = sorted(out_root.glob(f"*__{name}__seed*"))
        if not found or not (found[-1] / "attack_artifacts.npz").exists():
            continue
        grid = viz.aligned_reconstructions(dict(np.load(found[-1] / "attack_artifacts.npz")), k=8)
        if grid is None:
            continue
        bands.append((f"{label}\nreal", grid["truth"], None))
        if grid.get("imprint") is not None:
            bands.append(("imprint", grid["imprint"], grid["imprint_ssim"]))
            # referência honesta: o mesmo cenário sem adulterar o modelo (o analítico da própria
            # execução opera sobre o delta adulterado e não representa o servidor passivo)
            passive = sorted(out_root.glob(f"*__{name}_passivo__seed*"))
            if passive and (passive[-1] / "attack_artifacts.npz").exists():
                hit = viz.candidates_for_truths(dict(np.load(passive[-1] / "attack_artifacts.npz")), grid["truth"])
                if hit is not None:
                    bands.append(("servidor passivo\n(mesmo cenário)", hit[0], hit[1]))
        elif grid["analytic"] is not None:
            bands.append(("analítico", grid["analytic"], grid["analytic_ssim"]))
        if grid["matching"] is not None:
            bands.append(("casamento", grid["matching"], grid["matching_ssim"]))
    if not bands:
        print("nenhuma execução de vitrine com artefatos em", out_root)
        return
    k = max(len(b[1]) for b in bands)
    fig, axes = plt.subplots(len(bands), k, figsize=(1.25 * k, 1.4 * len(bands)))
    axes = np.atleast_2d(axes)
    for r, (label, imgs, scores) in enumerate(bands):
        for c in range(k):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(imgs) and np.isfinite(imgs[c]).all():
                ax.imshow(np.asarray(imgs[c]).reshape(28, 28), cmap="gray", vmin=0, vmax=1)
                if scores is not None and np.isfinite(scores[c]):
                    ax.set_title(f"{scores[c]:.2f}", fontsize=7, pad=1)
        axes[r, 0].text(-0.15, 0.5, label, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=7)
    fig.suptitle("Vitrine: amostras do cliente-alvo e o que o servidor reconstrói (número = SSIM)", fontsize=9)
    fig.tight_layout(rect=(0.12, 0, 1, 0.96))
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print("figura em", fig_path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("only", nargs="*", help="só os cenários cujo nome contém estes textos")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--figure", default=str(ROOT / "notes" / "figuras" / "vitrine.png"))
    ap.add_argument("--figure-only", action="store_true")
    args = ap.parse_args(argv)
    out_root = Path(args.out)
    if not args.figure_only:
        run_all(out_root, args.only)
    figure(out_root, Path(args.figure))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
