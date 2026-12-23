"""Leituras da inversão de modelo (sem Streamlit): imagens por classe e a figura do texto."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ui import services as svc

BASE, DP, SECURE_AGG = "vitrine_model_inversion", "vitrine_mi_dp", "vitrine_mi_secure_agg"
FIGURE = "vitrine_inversao_modelo.png"


def classes_of(att: dict) -> list[int]:
    return sorted(int(c) for c in att.get("per_class") or {})


def stack_images(artifacts: dict, classes: list, key: str) -> np.ndarray | None:
    """Uma imagem por classe (chaves de services.inversion_images); NaN onde a classe não tem imagem."""
    imgs = [svc.inversion_images(artifacts, c)[key] for c in classes]
    if all(i is None for i in imgs):
        return None
    return np.stack([np.clip(np.nan_to_num(i), 0, 1).ravel() if i is not None else np.full(784, np.nan)
                     for i in imgs])


def scores_of(att: dict, classes: list, path: tuple, metric: str = "ssim") -> list[float]:
    """Uma medida por classe em per_class (NaN onde falta); path: ("loss",) ou ("control", "loss")."""
    out = []
    for c in classes:
        entry = (att.get("per_class") or {}).get(str(c)) or {}
        for part in path:
            entry = (entry or {}).get(part) or {}
        out.append(entry.get(metric, float("nan")))
    return out


def figures(out_root: Path, fig_dir: Path) -> list[Path]:
    """Uma faixa por ataque e cenário, uma coluna por dígito, a partir das execuções vitrine_* de out_root."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = {}
    for name in (BASE, DP, SECURE_AGG):
        found = sorted(out_root.glob(f"*__{name}__seed*"))
        if found:
            runs[name] = svc.load_run(found[-1])
    if BASE not in runs:
        return []
    classes = classes_of(runs[BASE]["attack"])
    bands = [("foto real mais\nparecida", stack_images(runs[BASE]["artifacts"], classes, "real"), None)]
    spec = ((BASE, "loss", ("loss",), "loss-based\nmodelo do cliente"),
            (BASE, "loss_control", ("control", "loss"), "loss-based\nmodelo global (controle)"),
            (DP, "loss", ("loss",), "loss-based\ncom ruído gaussiano"),
            (SECURE_AGG, "loss", ("loss",), "loss-based\nmodelo global,\nagregação segura"),
            (BASE, "naive", ("naive",), "naive\nmodelo do cliente"),
            (BASE, "naive_control", ("control", "naive"), "naive\nmodelo global (controle)"),
            (DP, "naive", ("naive",), "naive\ncom ruído gaussiano"))
    for name, key, path, label in spec:
        imgs = stack_images(runs[name]["artifacts"], classes, key) if name in runs else None
        if imgs is not None:
            bands.append((label, imgs, scores_of(runs[name]["attack"], classes, path, "corr_class")))
    fig, axes = plt.subplots(len(bands), len(classes), figsize=(1.0 * len(classes) + 1.6, 1.15 * len(bands)),
                             squeeze=False)
    for row, (label, imgs, scores) in zip(axes, bands):
        for c, ax in enumerate(row):
            ax.axis("off")
            if imgs is not None and np.isfinite(imgs[c]).all():
                ax.imshow(imgs[c].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
            title = f"{classes[c]}" if scores is None else (f"{scores[c]:.2f}" if np.isfinite(scores[c]) else "")
            ax.set_title(title, fontsize=7, pad=1)
        row[0].text(-0.15, 0.5, label, transform=row[0].transAxes, ha="right", va="center", fontsize=7)
    fig.suptitle("Inversão de modelo, um dígito por coluna (número = correlação com a média das fotos reais do "
                 "dígito)", fontsize=9)
    fig.tight_layout(rect=(0.1, 0, 1, 0.97))
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / FIGURE, dpi=150)
    plt.close(fig)
    return [fig_dir / FIGURE]
