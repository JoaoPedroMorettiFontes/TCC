"""Leituras dos ataques loss-based e naive (sem Streamlit): imagens por classe, tabela e figuras do texto.

`key` é o sufixo do ataque nos resultados: "loss" (loss-based) ou "naive".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

LABELS = {"loss": "loss-based", "naive": "naive"}
# execuções da vitrine de cada ataque: sem defesa, com ruído gaussiano, com agregação segura
SHOWCASE_RUNS = {"loss": ("vitrine_loss_based", "vitrine_loss_based_dp", "vitrine_loss_based_secure_agg"),
                 "naive": ("vitrine_naive", "vitrine_naive_dp", "vitrine_naive_secure_agg")}
# o cenário sem defesa em outros conjuntos de dados: {conjunto: execução}
DATASET_RUNS = {"loss": {"fashion_mnist": "vitrine_loss_based_fashion", "kmnist": "vitrine_loss_based_kmnist"},
                "naive": {"fashion_mnist": "vitrine_naive_fashion", "kmnist": "vitrine_naive_kmnist"}}
# imagens gravadas em attack_artifacts.npz: a do ataque, a do controle e a foto real mais parecida
KINDS = {"recon": "recon", "control": "control__recon", "real": "match"}


def keys_of(att: dict) -> list[str]:
    """Ataques de inversão que uma execução traz: um só ou, no registro combinado das suítes, os dois."""
    entries = list((att.get("per_class") or {}).values())
    return [k for k in LABELS if any(k in e for e in entries) or att.get(f"mean_ssim_{k}") is not None]


def classes_of(att: dict) -> list[int]:
    return sorted(int(c) for c in att.get("per_class") or {})


def class_labels(config: dict, classes: list, noun: str = "classe") -> list[str]:
    """Nome de cada classe, quando o conjunto de dados os informa (chave classes do registro); senão, "classe 3"."""
    from experiments import catalog

    comp = catalog.find("dataset", (config.get("data") or {}).get("dataset", "mnist"))
    names = (comp.extra.get("classes") if comp is not None else None) or ()
    return [names[c] if c < len(names) else f"{noun} {c}" for c in classes]


def stack_images(artifacts: dict, classes: list, key: str, kind: str = "recon") -> np.ndarray | None:
    """Uma imagem por classe; NaN onde a classe não tem imagem; None se nenhuma tem. kind: ver KINDS."""
    imgs = [artifacts.get(f"{KINDS[kind]}__{key}__{c}") for c in classes]
    if all(i is None for i in imgs):
        return None
    return np.stack([np.clip(np.nan_to_num(np.asarray(i, dtype=float)), 0, 1).ravel() if i is not None
                     else np.full(784, np.nan) for i in imgs])


def stack_frames(artifacts: dict, classes: list, key: str, control: bool = False) -> np.ndarray | None:
    """[etapas, classes, 784]: as imagens se formando; None se a execução não gravou todas."""
    found = [artifacts.get(f"{'control__' if control else ''}frames__{key}__{c}") for c in classes]
    return np.stack(found, axis=1) if found and all(f is not None for f in found) else None


def scores_of(att: dict, classes: list, key: str, control: bool = False, metric: str = "ssim") -> list[float]:
    """Uma medida por classe em per_class (NaN onde falta)."""
    out = []
    for c in classes:
        entry = (att.get("per_class") or {}).get(str(c)) or {}
        out.append((((entry.get("control") or {}) if control else entry).get(key) or {}).get(metric, float("nan")))
    return out


def class_table(att: dict, key: str) -> pd.DataFrame:
    """Medidas do ataque por classe, com as do controle ao lado."""
    rows = []
    for cls, entry in (att.get("per_class") or {}).items():
        if key in entry:
            control = (entry.get("control") or {}).get(key) or {}
            row = {"classe": int(cls)}
            for name, value in entry[key].items():
                if name != "match_index":
                    row[name] = value
                    if name in control and name not in ("iterations",):
                        row[f"{name} (controle)"] = control[name]
            rows.append(row)
    return pd.DataFrame(rows)


def iterations_of(config: dict, key: str) -> int:
    """Orçamento de iterações do ataque na configuração da execução."""
    atk = config.get("attack") or {}
    name = {"loss": "iterations", "naive": "max_iterations"}[key]
    nested = atk.get({"loss": "loss_params", "naive": "naive_params"}[key]) or {}
    return int(atk.get(name) or nested.get(name) or 3000)


def figures(out_root: Path, fig_dir: Path) -> list[Path]:
    """Uma figura por ataque: uma faixa por cenário e uma coluna por dígito, das execuções vitrine_* de out_root."""
    return [f for key in LABELS if (f := _figure(key, out_root, fig_dir)) is not None]


def _figure(key: str, out_root: Path, fig_dir: Path) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ui import services as svc

    runs = {}
    for name in SHOWCASE_RUNS[key]:
        found = sorted(out_root.glob(f"*__{name}__seed*"))
        if found:
            runs[name] = svc.load_run(found[-1])
    base, dp, secure_agg = SHOWCASE_RUNS[key]
    if base not in runs:
        return None
    classes = classes_of(runs[base]["attack"])
    bands = [("foto real mais\nparecida", stack_images(runs[base]["artifacts"], classes, key, "real"), None)]
    for name, control, label in ((base, False, "modelo do cliente"), (base, True, "modelo global\n(controle)"),
                                 (dp, False, "modelo do cliente,\nruído gaussiano"),
                                 (secure_agg, False, "modelo global,\nagregação segura"),
                                 (secure_agg, True, "modelo inicial\n(controle)")):
        imgs = stack_images(runs[name]["artifacts"], classes, key, "control" if control else "recon") \
            if name in runs else None
        if imgs is not None:
            bands.append((label, imgs, scores_of(runs[name]["attack"], classes, key, control, "corr_class")))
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
    fig.suptitle(f"Ataque {LABELS[key]}, um dígito por coluna (número = correlação com a média das fotos reais do "
                 "dígito)", fontsize=9)
    fig.tight_layout(rect=(0.1, 0, 1, 0.97))
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"{base}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
