"""Execuções de demonstração (para a interface) e galeria de reconstruções (para o texto).

Uso:
    python scripts/demo_runs.py                  # roda as demonstrações em results/
    python scripts/demo_runs.py --figure-only    # só refaz a galeria a partir de results/

Demonstrações (uma semente cada, rápidas):
  1. gi_individual: inversão de gradientes, servidor vê o delta (h=100, n=16);
  2. gi_secure_agg: a mesma, mas o servidor só vê agregados e isola o alvo (pares ativos);
  3. gi_paper_model: inversão de gradientes no modelo e tamanho do artigo (h=10, n=50);
  4. isolation_random: isolamento sob agregação segura (laboratório do isolamento);
  5. paper_inversion: inversão de modelo do artigo com controles (4 classes).
A galeria (notes/figuras/gi_galeria.png) mostra amostras reais e reconstruções de 1 a 3.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.suite import apply_overrides  # noqa: E402
from experiments.runner import run_experiment  # noqa: E402

CONFIGS = ROOT / "experiments" / "configs"

DEMOS = {
    "demo_gi_individual": ("gradient_inversion.yaml", {}),
    "demo_gi_secure_agg": ("gradient_inversion.yaml", {
        "server": {"observation": "aggregate", "freeze_after_round": 30, "active_composition": True},
        "defense": {"name": "secure_agg"}, "participation": {"mode": "pairs"}, "training.rounds": 40}),
    "demo_gi_paper_model": ("gradient_inversion.yaml", {
        "model.hidden_dims": [10], "data.samples_per_client": 50, "data.batch_size": 50}),
    "demo_isolation_random": ("controlled_isolation_random.yaml", {}),
    "demo_paper_inversion": ("paper_replication.yaml", {"attack.target_classes": [0, 3, 7, 9]}),
}


def run_demos(out_root: Path) -> dict[str, Path]:
    dirs = {}
    for name, (cfg_file, overrides) in DEMOS.items():
        base = yaml.safe_load((CONFIGS / cfg_file).read_text(encoding="utf-8"))
        cfg = apply_overrides(base, overrides)
        cfg["experiment"].update(name=name, output_root=str(out_root))
        summary = run_experiment(cfg)
        dirs[name] = Path(summary["run"]["run_dir"])
        att = summary["attack"]
        keys = [k for k in ("analytic_ssim", "analytic_recovered_frac", "matching_ssim",
                            "matching_recovered_frac", "gain_analytic_ssim", "mean_rel_l2_post",
                            "mean_ssim_loss", "gain_ssim_loss") if k in att]
        print(name, {k: round(float(att[k]), 4) for k in keys}, flush=True)
    return dirs


def latest(out_root: Path, name: str) -> Path | None:
    found = sorted(out_root.glob(f"*__{name}__seed*"))
    return found[-1] if found else None


def gallery(out_root: Path, fig_path: Path, k: int = 8) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for name, label in (("demo_gi_individual", "servidor vê o delta"),
                        ("demo_gi_secure_agg", "agregação segura + isolamento"),
                        ("demo_gi_paper_model", "modelo do artigo (h=10, n=50)")):
        d = latest(out_root, name)
        if d is None or not (d / "attack_artifacts.npz").exists():
            continue
        art = np.load(d / "attack_artifacts.npz")
        if "gi__analytic__cands" in art and len(art["gi__analytic__cands"]):
            # uma coluna por amostra real distinta: o melhor candidato que a recupera
            cs, cands, truth = (art["gi__analytic__cand_ssim"], art["gi__analytic__cands"],
                                art["gi__analytic__best_truth"])
            picked, seen = [], []
            for i in np.argsort(-cs):
                if not any(np.array_equal(truth[i], t) for t in seen):
                    seen.append(truth[i])
                    picked.append(i)
                if len(picked) == k:
                    break
            picked = np.array(picked)
            rows.append((f"{label}\nreal", truth[picked], None))
            rows.append(("analítico\n(dW_j / db_j)", cands[picked], cs[picked]))
        if "gi__matching__recon" in art:
            ssim = art["gi__matching__pair_ssim"]
            order = np.argsort(-ssim)[:k]
            rows.append(("real", art["gi__matching__truth"][order], None))
            rows.append(("casamento de\natualização", art["gi__matching__recon"][order], ssim[order]))
    if not rows:
        print("nenhuma demonstração com artefatos em", out_root)
        return
    fig, axes = plt.subplots(len(rows), k, figsize=(1.3 * k, 1.45 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, (label, imgs, scores) in enumerate(rows):
        for c in range(k):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(imgs):
                ax.imshow(np.asarray(imgs[c]).reshape(28, 28), cmap="gray", vmin=0, vmax=1)
                if scores is not None:
                    ax.set_title(f"{scores[c]:.2f}", fontsize=7, pad=1)
        axes[r, 0].text(-0.15, 0.5, label, transform=axes[r, 0].transAxes, ha="right",
                        va="center", fontsize=7)
    fig.suptitle("Inversão de gradientes: amostras reais e reconstruções (número = SSIM)", fontsize=9)
    fig.tight_layout(rect=(0.12, 0, 1, 0.96))
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print("galeria em", fig_path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--figure", default=str(ROOT / "notes" / "figuras" / "gi_galeria.png"))
    ap.add_argument("--figure-only", action="store_true")
    args = ap.parse_args(argv)
    out_root = Path(args.out)
    if not args.figure_only:
        run_demos(out_root)
    gallery(out_root, Path(args.figure))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
