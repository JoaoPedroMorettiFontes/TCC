"""Gera tabelas (Markdown) e figuras a partir das saídas das suites.

Uso:
    python scripts/make_report.py --results results/suites --out notes/figuras

Lê <results>/<suite>/rows.csv, summary.csv e stats.csv; grava PNGs em --out e um arquivo
Markdown com as tabelas (mediana [Q1, Q3] por condição e p-valor de Wilcoxon pareado contra
a referência, ajustado por Holm) em <out>/tabelas.md. Suites ausentes são puladas.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(ROOT))
from evaluation.suite import DEFAULT_STATS_METRICS, compare_suite, gain_tests, summarize  # noqa: E402
from experiments import catalog  # noqa: E402

# métricas exibidas na tabela de cada suite (além de n); suíte sem entrada: todas as do resumo
_INVERSION = ["mean_corr_class_loss", "mean_corr_class_loss_control", "gain_corr_class_loss",
              "mean_class_hit_loss", "mean_ssim_loss", "mean_ssim_loss_control",
              "mean_corr_class_naive", "mean_corr_class_naive_control", "gain_corr_class_naive",
              "mean_class_hit_naive", "mean_ssim_naive", "mean_ssim_naive_control", "mean_ssim_blank",
              "final_accuracy"]
TABLE_METRICS = {
    "replication_check": ["target_client_accuracy", "final_accuracy", "mean_ssim_loss",
                          "mean_ssim_loss_control", "gain_ssim_loss", "mean_ssim_blank",
                          "mean_corr_class_loss", "mean_corr_class_loss_control",
                          "gain_corr_class_loss", "mean_class_hit_loss",
                          "mean_psnr_loss", "mean_psnr_blank", "mean_confidence_loss", "mean_ssim_naive",
                          "mean_ssim_naive_control", "gain_ssim_naive", "mean_corr_class_naive",
                          "mean_corr_class_naive_control", "gain_corr_class_naive", "mean_class_hit_naive"],
    "defesas_inversao": _INVERSION + ["eff_upload_bytes_per_client", "wall_time_s"],
    "lora_inversao": _INVERSION + ["eff_upload_bytes_per_client"],
    "conjuntos_inversao": _INVERSION + ["mean_confidence_loss", "mean_confidence_naive"],
    "rodadas_inversao": _INVERSION + ["mean_confidence_loss", "mean_confidence_naive", "target_client_accuracy"],
    "iteracoes_inversao": _INVERSION + ["mean_confidence_loss", "mean_confidence_naive"],
    "inversion_regimes": ["mean_ssim_loss", "mean_ssim_loss_control", "gain_ssim_loss",
                          "gain_psnr_loss", "mean_ssim_naive", "mean_ssim_naive_control", "gain_ssim_naive",
                          "recovery_rel_l2_post", "P_rank"],
    "inversion_signal": ["mean_ssim_loss", "mean_ssim_loss_control", "gain_ssim_loss",
                         "gain_psnr_loss", "mean_corr_class_loss", "gain_corr_class_loss", "mean_confidence_loss",
                         "mean_ssim_naive", "mean_ssim_naive_control", "gain_ssim_naive", "mean_corr_class_naive",
                         "gain_corr_class_naive", "target_client_accuracy"],
    "sens_clients": ["mean_rel_l2_post", "P_rank", "P_condition"],
    "sens_overlap": ["mean_rel_l2_post", "P_rank", "P_condition"],
    "sens_rounds": ["mean_rel_l2_post", "P_rank", "P_condition"],
    "sens_violation": ["mean_rel_l2_post", "mean_contribution_rel_std", "final_accuracy"],
    "sens_dp_rounds": ["mean_rel_l2_post", "final_accuracy"],
    "sens_he": ["mean_rel_l2_post", "eff_ckks_numeric_error_rel", "eff_ciphertext_bytes_mean",
                "eff_aggregate_time_s", "eff_decrypt_time_s"],
    "def_batch_partition": ["target_rel_l2_post", "mean_rel_l2_post", "P_rank"],
    "gi_regimes": ["analytic_ssim", "analytic_ssim_control", "analytic_recovered_frac",
                   "matching_ssim", "matching_ssim_control", "matching_recovered_frac",
                   "blank_ssim", "recovery_rel_l2_post", "P_rank"],
    "gi_capacity": ["analytic_ssim", "analytic_recovered_frac", "gain_analytic_ssim",
                    "matching_ssim", "matching_recovered_frac", "gain_matching_ssim",
                    "blank_ssim", "target_client_accuracy"],
    "gi_dp": ["analytic_ssim", "analytic_recovered_frac", "gain_analytic_ssim", "matching_ssim",
              "matching_recovered_frac", "recovery_rel_l2_post"],
    "gi_labels": ["matching_ssim", "matching_recovered_frac", "gain_matching_ssim",
                  "matching_delta_cosine", "label_errors"],
    "gi_datasets": ["analytic_ssim", "analytic_ssim_control", "analytic_recovered_frac",
                    "matching_ssim", "matching_ssim_control", "matching_recovered_frac",
                    "blank_ssim", "final_accuracy", "mia_auc"],
    "gi_conjuntos_favoravel": ["analytic_ssim", "analytic_ssim_control", "analytic_recovered_frac",
                               "analytic_exact_frac", "matching_ssim", "matching_recovered_frac",
                               "imprint_ssim", "imprint_ssim_control", "imprint_recovered_frac",
                               "imprint_exact_frac", "blank_ssim", "blank_recovered_frac", "final_accuracy"],
    "gi_utility": ["final_accuracy", "target_client_accuracy", "analytic_ssim",
                   "analytic_recovered_frac", "matching_ssim", "mia_auc", "gain_mia_auc"],
    "mia_regimes": ["mia_auc", "mia_auc_control", "gain_mia_auc", "mia_advantage",
                    "analytic_recovered_frac", "recovery_rel_l2_post"],
    "lora_rank": ["analytic_ssim", "analytic_ssim_control", "analytic_recovered_frac",
                  "matching_ssim", "matching_recovered_frac", "mia_auc", "mia_auc_control",
                  "final_accuracy"],
    "lora_he": ["eff_ciphertext_bytes_mean", "eff_defense_time_s", "eff_aggregate_time_s",
                "eff_decrypt_time_s", "recovery_rel_l2_post", "analytic_ssim", "final_accuracy"],
    "gi_imprint": ["imprint_recovered_frac", "imprint_exact_frac", "analytic_recovered_frac",
                   "analytic_exact_frac", "blank_recovered_frac", "first_layer_max_cos_sent",
                   "first_layer_max_cos_honest", "recovery_rel_l2_post"],
    "custos_defesas": ["wall_time_s", "eff_defense_time_s", "eff_aggregate_time_s",
                       "eff_decrypt_time_s", "eff_secure_agg_time_s", "eff_upload_bytes_per_client",
                       "peak_rss_mb", "mean_rel_l2_post"],
    "gi_janela_ssim": ["analytic_recovered_frac", "gain_analytic_recovered_frac",
                       "matching_recovered_frac", "gain_matching_recovered_frac",
                       "blank_ssim", "blank_recovered_frac"],
    "lora_camadas": ["analytic_ssim", "analytic_ssim_control", "analytic_recovered_frac",
                     "matching_ssim", "matching_recovered_frac", "mia_auc", "mia_auc_control",
                     "final_accuracy"],
    "gi_orcamento": ["matching_ssim", "matching_recovered_frac", "gain_matching_recovered_frac",
                     "matching_delta_cosine", "blank_ssim"],
}


def read_csv_safe(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:  # stats.csv vazio (poucas sementes)
        return pd.DataFrame()


def _fmt(x: float) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    ax = abs(x)
    return f"{x:.2e}" if (ax != 0 and (ax < 1e-3 or ax >= 1e5)) else f"{x:.4g}"


def _pfmt(p: float) -> str:
    return "<1e-4" if p < 1e-4 else f"{p:.3f}"


def table(suite: str, summary: pd.DataFrame, stats: pd.DataFrame, order: list[str]) -> str:
    wanted = TABLE_METRICS.get(suite) or [c[:-len("_median")] for c in summary if c.endswith("_median")]
    metrics = [m for m in wanted if f"{m}_median" in summary]
    lines = [f"### {suite}", ""]
    header = ["condição", "n"] + [f"{m}" for m in metrics]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    pmap = {}
    if not stats.empty:
        pcol = "p_holm" if "p_holm" in stats else "p_value"
        for _, r in stats.iterrows():
            pmap[(r["condition"], r["metric"])] = r[pcol]
    for cond in order:
        row = summary[summary["condition"] == cond]
        if row.empty:
            continue
        row = row.iloc[0]
        cells = [cond, str(int(row["n"]))]
        for m in metrics:
            cell = f"{_fmt(row[f'{m}_median'])} [{_fmt(row[f'{m}_q1'])}, {_fmt(row[f'{m}_q3'])}]"
            if (cond, m) in pmap:
                cell += f" (p={_pfmt(pmap[(cond, m)])})"
            cells.append(cell)
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def gain_table(gains: pd.DataFrame, order: list[str]) -> str:
    """Ganho pareado sobre o controle: mediana, fração de sementes com ganho > 0 e Wilcoxon (Holm)."""
    metrics = list(dict.fromkeys(gains["metric"]))
    lines = ["Ganho sobre o controle (mesma semente): mediana; % de sementes com ganho > 0; "
             "p de Wilcoxon pareado ajustado por Holm. Para MSE, ganho negativo = ataque melhor.", "",
             "| condição | " + " | ".join(metrics) + " |", "| --- |" + " --- |" * len(metrics)]
    for cond in order:
        sub = gains[gains["condition"] == cond]
        if sub.empty:
            continue
        cells = []
        for m in metrics:
            r = sub[sub["metric"] == m]
            if r.empty:
                cells.append("-")
                continue
            r = r.iloc[0]
            cells.append(f"{_fmt(r['median_gain'])}; {100 * r['frac_positive']:.0f}%; p={_pfmt(r['p_holm'])}")
        lines.append(f"| {cond} | " + " | ".join(cells) + " |")
    lines.append("")
    return chr(10).join(lines)


def boxplot(df, order, metric, path, title, ylabel, log=False, hline=None):
    data = [df[df["condition"] == c][metric].dropna().values for c in order]
    if not any(len(d) for d in data):
        return
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(order) + 2), 4))
    ax.boxplot(data, tick_labels=order, showfliers=True, flierprops={"markersize": 3})
    if hline is not None:
        value, label = hline
        ax.axhline(value, color="#7f8c8d", ls=":", lw=1, label=label)
        ax.legend(fontsize=8, loc="lower right")
    if log:
        ax.set_yscale("log")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def band(ax, x, df, metric, label, color=None, ls="-"):
    g = df.groupby("x")[metric]
    med, q1, q3 = g.median(), g.quantile(0.25), g.quantile(0.75)
    line, = ax.plot(med.index, med.values, marker="o", label=label, color=color, ls=ls)
    ax.fill_between(med.index, q1.values, q3.values, alpha=0.2, color=line.get_color(), lw=0)


# loss-based e naive são dois ataques: cada um tem o próprio painel, com o próprio controle
INVERSIONS = (("loss", "loss-based", "#2a78d6"), ("naive", "naive", "#eb6834"))
CONTROL_GRAY = "#7f8c8d"


def fig_replication(df, out):
    """Uma linha por ataque (correlação com a classe e SSIM, com controle e imagem em branco) e a acurácia."""
    df = df.copy()
    df["x"] = df["condition"].str.replace("dp", "").astype(float)
    fig = plt.figure(figsize=(14, 7.2))
    grid = fig.add_gridspec(2, 3)
    for row, (key, label, color) in enumerate(INVERSIONS):
        for col, (metric, name, blank, top) in enumerate((
                ("corr_class", "correlação com a imagem média da classe", 0.0, 0.8),
                ("ssim", "SSIM com a foto real mais parecida", df["mean_ssim_blank"].median(), 0.35))):
            if f"mean_{metric}_{key}" not in df:
                continue
            ax = fig.add_subplot(grid[row, col])
            band(ax, "x", df, f"mean_{metric}_{key}", "modelo do cliente", color)
            band(ax, "x", df, f"mean_{metric}_{key}_control", "controle: modelo global", CONTROL_GRAY, "--")
            ax.axhline(blank, color="k", ls=":", lw=1, label="imagem em branco")
            ax.set_title(f"{label[0].upper()}{label[1:]}: {name}", fontsize=10)
            ax.set(xlabel="desvio do ruído em cada peso", ylim=(-0.07 if blank == 0 else 0, top))
            ax.legend(fontsize=8)
    ax = fig.add_subplot(grid[:, 2])
    band(ax, "x", df, "target_client_accuracy", "dados do cliente-alvo", "#1baf7a")
    band(ax, "x", df, "final_accuracy", "teste MNIST", "#1baf7a", "--")
    ax.set_title("Acurácia do modelo global (a mesma para os dois ataques)", fontsize=10)
    ax.set(xlabel="desvio do ruído em cada peso", ylim=(0, 1))
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "replication_check.png", dpi=140)
    plt.close(fig)


def fig_inversion(df, order, out, name, title):
    """Por condição: correlação com a classe de cada ataque, ao lado do controle dele, e acurácia."""
    shown = [a for a in INVERSIONS if f"mean_corr_class_{a[0]}" in df]
    if not shown:
        return
    fig, axes = plt.subplots(1, len(shown) + 1, figsize=(4.4 * (len(shown) + 1), 0.55 * len(order) + 1.9), sharey=True)
    y = np.arange(len(order))

    def points(ax, col, shift, **style):
        stats = [_med_iqr(df, c, col) for c in order]
        ax.errorbar([s[0] for s in stats], y + shift, ms=6, capsize=2, lw=1.2, ls="none",
                    xerr=np.array([[s[1] for s in stats], [s[2] for s in stats]]), **style)

    for ax, (key, label, color) in zip(axes, shown):
        points(ax, f"mean_corr_class_{key}", -0.12, marker="o", color=color, label="ataque")
        if f"mean_corr_class_{key}_control" in df:
            points(ax, f"mean_corr_class_{key}_control", 0.12, marker="D", color=CONTROL_GRAY, label="controle")
        ax.axvline(0, color="k", ls=":", lw=1, label="imagem em branco")
        ax.set(xlabel="correlação com a imagem média da classe", title=f"{label[0].upper()}{label[1:]}")
        ax.legend(fontsize=8)
    lims = [ax.get_xlim() for ax in axes[:-1]]  # mesma escala: os painéis dos ataques são comparáveis
    for ax in axes[:-1]:
        ax.set_xlim(min(lo for lo, _ in lims), max(hi for _, hi in lims))
    points(axes[-1], "final_accuracy", 0, marker="o", color="#2c3e50")
    axes[-1].set(xlabel="acurácia no teste", title="Utilidade")
    axes[0].set_yticks(y, order)
    axes[0].invert_yaxis()
    for ax in axes:
        ax.grid(axis="x", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=140)
    plt.close(fig)


DATASETS = (("mnist", "MNIST"), ("fashion_mnist", "Fashion-MNIST"), ("kmnist", "KMNIST"))
VARIANTS = (("mlp10", "10\nneurônios"), ("mlp100", "100\nneurônios"), ("cnn", "CNN"),
            ("mlp10_dp", "10 neur.\n+ ruído"), ("mlp100_dp", "100 neur.\n+ ruído"),
            ("mlp10_forte", "10 neur.\nloss-based\nmais forte"))
ROUNDS = (("r50", "50 rodadas\n(como em [12])"), ("r100", "100\nrodadas"), ("r200", "200\nrodadas"),
          ("r200_dp", "200 rodadas\n+ ruído"))

ITERATIONS = (("it3000", "3000\niterações\n(como em [12])"), ("it10000", "10000"), ("it30000", "30000"),
              ("it30000_dp", "30000\n+ ruído"))


def fig_datasets(df, out, variants, name, gain=False):
    """Uma coluna por conjunto; linhas: correlação do loss-based, do naive (com controle), o ganho dos dois
    sobre o controle (opcional) e a acurácia."""
    rows = 4 if gain else 3
    fig, axes = plt.subplots(rows, len(DATASETS), figsize=(15, 3 * rows), sharex=True, sharey="row")
    x = np.arange(len(variants))

    def points(ax, ds, col, shift, **style):
        stats = [_med_iqr(df, f"{ds}_{v}", col) if df.loc[df["condition"] == f"{ds}_{v}", col].notna().any()
                 else (np.nan, 0.0, 0.0) for v, _ in variants]
        ax.errorbar(x + shift, [s[0] for s in stats], ms=6, capsize=2, lw=1.2, ls="none",
                    yerr=np.array([[s[1] for s in stats], [s[2] for s in stats]]), **style)

    for col, (ds, title) in enumerate(DATASETS):
        for row, (key, label, color) in enumerate(INVERSIONS):
            ax = axes[row, col]
            points(ax, ds, f"mean_corr_class_{key}", -0.1, marker="o", color=color, label=label)
            points(ax, ds, f"mean_corr_class_{key}_control", 0.1, marker="D", color=CONTROL_GRAY,
                   label="controle: modelo global")
            ax.axhline(0, color="k", ls=":", lw=1, label="imagem em branco")
        if gain:
            for shift, (key, label, color) in zip((-0.1, 0.1), INVERSIONS):
                points(axes[2, col], ds, f"gain_corr_class_{key}", shift, marker="o", color=color, label=label)
            axes[2, col].axhline(0, color="k", ls=":", lw=1)
        points(axes[-1, col], ds, "final_accuracy", 0, marker="o", color="#2c3e50")
        axes[0, col].set_title(title)
        axes[-1, col].set_xticks(x, [text for _, text in variants], fontsize=7.5)
    ylabels = ["Loss-based:\ncorrelação com a classe", "Naive:\ncorrelação com a classe", "Acurácia no teste"]
    if gain:
        ylabels.insert(2, "O que o cliente\nacrescenta (ganho)")
    for row, text in enumerate(ylabels):
        axes[row, 0].set_ylabel(text)
    axes[-1, 0].set_ylim(0, 1)
    for row in range(rows - 1):
        axes[row, 0].legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=140)
    plt.close(fig)


FAVORABLE = (("n8", "analytic", "analítico\n8 fotos"), ("n8", "matching", "casamento\n8 fotos"),
             ("n64", "analytic", "analítico\n64 fotos"), ("n64_imprint", "imprint", "modelo\nadulterado\n64 fotos"))


def fig_favorable(df, out, name):
    """Uma coluna por conjunto: SSIM do ataque, do controle e da imagem em branco; embaixo, a fração das
    fotos do cliente recuperadas (SSIM acima do limiar) e a das cópias exatas."""
    fig, axes = plt.subplots(2, len(DATASETS), figsize=(14, 7), sharex=True, sharey="row")
    x = np.arange(len(FAVORABLE))

    def points(ax, ds, metric, shift, **style):
        stats = [_med_iqr(df, f"{ds}_{cond}", metric.format(p)) if metric.format(p) in df else (np.nan, 0.0, 0.0)
                 for cond, p, _ in FAVORABLE]
        ax.errorbar(x + shift, [s[0] for s in stats], ms=6, capsize=2, lw=1.2, ls="none",
                    yerr=np.array([[s[1] for s in stats], [s[2] for s in stats]]), **style)

    for col, (ds, title) in enumerate(DATASETS):
        top, bottom = axes[:, col]
        points(top, ds, "{}_ssim", -0.15, marker="o", color="#c0392b", label="ataque")
        points(top, ds, "{}_ssim_control", 0, marker="D", color=CONTROL_GRAY, label="controle: outro cliente")
        points(top, ds, "blank_ssim", 0.15, marker="s", color="k", mfc="none", label="imagem em branco")
        points(bottom, ds, "{}_recovered_frac", -0.15, marker="o", color="#c0392b", label="recuperadas")
        points(bottom, ds, "{}_exact_frac", 0, marker="*", color="#2c3e50", label="cópias exatas")
        points(bottom, ds, "{}_recovered_frac_control", 0.15, marker="D", color=CONTROL_GRAY,
               label="recuperadas no controle")
        top.set_title(title)
        bottom.set_xticks(x, [text for _, _, text in FAVORABLE], fontsize=8)
    axes[0, 0].set(ylabel="SSIM", ylim=(0, 1.02))
    axes[1, 0].set(ylabel="Fração das fotos do cliente", ylim=(-0.03, 1.05))
    for row in (0, 1):
        axes[row, -1].legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=140)
    plt.close(fig)


def fig_dp_rounds(df, out):
    d = df[df["condition"] != "dp0_r10"].copy()
    parts = d["condition"].str.extract(r"dp([\d.]+)_r(\d+)")
    d["noise"], d["rounds"] = parts[0].astype(float), parts[1].astype(int)
    fig, ax = plt.subplots(figsize=(6, 4))
    for noise, sub in d.groupby("noise"):
        med = sub.groupby("rounds")["mean_rel_l2_post"].median()
        ax.plot(med.index, med.values, marker="o", label=f"noise {noise:g}")
        ref = med.iloc[0] * np.sqrt(med.index[0] / med.index.values.astype(float))
        ax.plot(med.index, ref, "k:", linewidth=0.8)
    ax.set(xscale="log", yscale="log", xlabel="rodadas (agenda de pares repetida)",
           ylabel="erro relativo L2 médio", title="Atenuação multi-rodada do ruído de DP")
    ax.text(0.02, 0.04, "pontilhado: 1/sqrt(rodadas)", transform=ax.transAxes, fontsize=8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "sens_dp_rounds.png", dpi=140)
    plt.close(fig)


def _med_iqr(df, cond, metric):
    v = df[df["condition"] == cond][metric].dropna()
    if v.empty:
        return np.nan, 0.0, 0.0
    m = v.median()
    return m, m - v.quantile(0.25), v.quantile(0.75) - m


def fig_attack_vs_control(df, order, prefix, out, name, title):
    """Barras (mediana e IQR) do ataque, do controle (outro cliente) e da imagem em branco."""
    series = [(f"{prefix}_ssim", "ataque", "#c0392b"),
              (f"{prefix}_ssim_control", "controle: outro cliente", "#7f8c8d")]
    series = [s for s in series if s[0] in df]
    if not series:
        return
    fig, axes = plt.subplots(1, 2, figsize=(max(9, 1.2 * len(order) + 4), 4.2))
    x = np.arange(len(order))
    w = 0.38
    for k, (col, label, color) in enumerate(series):
        stats = [_med_iqr(df, c, col) for c in order]
        axes[0].bar(x + (k - 0.5) * w, [s[0] for s in stats], w, label=label, color=color,
                    yerr=np.array([[s[1] for s in stats], [s[2] for s in stats]]), capsize=2)
    if "blank_ssim" in df:
        axes[0].axhline(df["blank_ssim"].median(), color="k", ls=":", label="imagem em branco")
    axes[0].set_xticks(x, order, rotation=35, ha="right")
    axes[0].set(ylabel="SSIM médio (pares)", title=f"{title}: SSIM")
    top = axes[0].get_ylim()[1]
    axes[0].set_ylim(top=top * 1.3)  # espaço para a legenda acima das barras
    axes[0].legend(fontsize=8, ncol=3, loc="upper center")
    col = f"{prefix}_recovered_frac"
    if col in df:
        stats = [_med_iqr(df, c, col) for c in order]
        axes[1].bar(x, [s[0] for s in stats], 0.6, color="#c0392b",
                    yerr=np.array([[s[1] for s in stats], [s[2] for s in stats]]), capsize=2)
        if f"{col}_control" in df:
            axes[1].scatter(x, [_med_iqr(df, c, f"{col}_control")[0] for c in order], color="#2c3e50",
                            zorder=3, label="controle", marker="_", s=300)
            axes[1].legend(fontsize=8)
        axes[1].set_xticks(x, order, rotation=35, ha="right")
        axes[1].set(ylabel="fração com SSIM >= 0,5", ylim=(0, 1), title="Amostras recuperadas")
    fig.tight_layout()
    fig.savefig(out / f"{name}_{prefix}.png", dpi=140)
    plt.close(fig)


def fig_capacity(df, out):
    parts = df["condition"].str.extract(r"^h(\d+)_n(\d+)$").astype(float)
    d = pd.concat([df, parts.rename(columns={0: "h", 1: "n"})], axis=1).dropna(subset=["h", "n"])
    metrics = [m for m in ("analytic_recovered_frac", "matching_recovered_frac") if m in d]
    if not metrics:
        return
    fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 3.6))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, metrics):
        piv = d.groupby(["h", "n"])[m].median().unstack("n")
        piv = piv.sort_index(ascending=False)
        cmap = plt.get_cmap("Reds").copy()
        cmap.set_bad("#d5d8dc")  # combinação não medida (distinta de zero)
        im = ax.imshow(np.ma.masked_invalid(piv.values), cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(piv.shape[1]), [int(v) for v in piv.columns])
        ax.set_yticks(range(piv.shape[0]), [int(v) for v in piv.index])
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if v > 0.6 else "black")
                else:
                    ax.text(j, i, "n/d", ha="center", va="center", fontsize=7, color="#7f8c8d")
        ax.set(xlabel="amostras por cliente (n)", ylabel="neurônios ocultos (h)",
               title=m.replace("_recovered_frac", ": fração recuperada"))
        fig.colorbar(im, ax=ax, fraction=0.04)
    fig.suptitle("Capacidade do modelo x tamanho do lote (artigo SBSeg 2025: h=10, n=50)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "gi_capacity.png", dpi=140)
    plt.close(fig)


def fig_gi_dp(df, out):
    parts = df["condition"].str.extract(r"^(?P<forma>.+)_dp(?P<sigma>[0-9.eE-]+)$")
    d = pd.concat([df, parts], axis=1).dropna(subset=["forma", "sigma"])
    d["sigma"] = d["sigma"].astype(float)
    d = d[d["sigma"] > 0]
    labels = {"ind_last": "individual, última rodada", "ind_avg20": "individual, média de 20 rodadas",
              "agg_pairs20": "agregado, isolamento em 20 rodadas"}
    metrics = [m for m in ("analytic_ssim", "matching_ssim", "mia_auc") if m in d]
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.5 * len(metrics), 4))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, metrics):
        for forma, sub in d.groupby("forma"):
            g = sub.groupby("sigma")[m]
            med = g.median()
            ax.plot(med.index, med.values, marker="o", label=labels.get(forma, forma))
            ax.fill_between(med.index, g.quantile(0.25).values, g.quantile(0.75).values, alpha=0.15)
        ref = df[df["condition"] == "ind_last_dp0"][m].median() if "ind_last_dp0" in set(df["condition"]) else None
        if ref is not None and np.isfinite(ref):
            ax.axhline(ref, color="#c0392b", ls="--", lw=0.8, label="sem ruído")
        if m == "mia_auc":
            ax.axhline(0.5, color="k", ls=":", lw=0.8, label="acaso (AUC 0,5)")
            if "mia_auc_control" in d:
                ax.axhline(d["mia_auc_control"].median(), color="#7f8c8d", ls="--", lw=0.8,
                           label="controle (outro cliente)")
        elif "blank_ssim" in df:
            ax.axhline(df["blank_ssim"].median(), color="k", ls=":", lw=0.8, label="imagem em branco")
        ax.set(xscale="log", xlabel="sigma (DP absoluta)", ylabel=m, title=m)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "gi_dp.png", dpi=140)
    plt.close(fig)


def fig_utility(df, out):
    """Fronteira privacidade x utilidade: acurácia e vazamento nos mesmos níveis de ruído."""
    d = df.copy()
    d["sigma"] = d["condition"].str.extract(r"_dp([0-9.eE-]+)$")[0].astype(float)
    d = d.dropna(subset=["sigma"])
    if d.empty:
        return
    sigmas = sorted(d["sigma"].unique())
    x = np.arange(len(sigmas))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    series = [("final_accuracy", "acurácia no teste", "#2471a3", "-"),
              ("target_client_accuracy", "acurácia nos dados do alvo", "#5dade2", "-"),
              ("analytic_recovered_frac", "amostras recuperadas (analítico)", "#c0392b", "--"),
              ("mia_auc", "AUC de pertencimento", "#e67e22", "--")]
    for col, label, color, ls in series:
        if col not in d:
            continue
        g = d.groupby("sigma")[col]
        med = g.median().reindex(sigmas)
        ax.plot(x, med.values, marker="o", color=color, ls=ls, label=label)
        ax.fill_between(x, g.quantile(0.25).reindex(sigmas).values, g.quantile(0.75).reindex(sigmas).values,
                        color=color, alpha=0.12)
    ax.axhline(0.5, color="#e67e22", lw=0.6, ls=":")
    ax.set_xticks(x, [f"{s:g}" for s in sigmas])
    ax.set(xlabel="sigma da DP local (convenção absoluta)", ylim=(0, 1.02),
           title="Privacidade x utilidade com o modelo evoluindo")
    # legenda abaixo do eixo: dentro dele cobria o ponto sem ruído das amostras recuperadas
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "gi_utility.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def _rank_of(cond: str) -> float:
    m = pd.Series([cond]).str.extract(r"r(\d+)$")[0].iloc[0]
    return float(m) if isinstance(m, str) else np.nan


def fig_lora(df, out, name):
    """Métricas em função do posto r; o ajuste fino completo aparece como linha horizontal."""
    d = df.copy()
    d["r"] = d["condition"].map(_rank_of)
    full = d[d["r"].isna()]
    d = d.dropna(subset=["r"])
    if d.empty:
        return
    if name == "lora_rank":
        panels = [("analytic_recovered_frac", "amostras recuperadas (analítico)", "analytic_recovered_frac_control"),
                  ("analytic_ssim", "SSIM (analítico)", "analytic_ssim_control"),
                  ("mia_auc", "AUC de pertencimento", "mia_auc_control"),
                  ("final_accuracy", "acurácia no teste", None)]
    else:
        panels = [("eff_ciphertext_bytes_mean", "bytes de cifra por cliente", None),
                  ("eff_defense_time_s", "tempo de cifragem por rodada (s)", None),
                  ("eff_aggregate_time_s", "tempo de agregação por rodada (s)", None),
                  ("recovery_rel_l2_post", "erro do isolamento", None)]
    panels = [p for p in panels if p[0] in d]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6))
    axes = np.atleast_1d(axes)
    for ax, (col, label, ctrl) in zip(axes, panels):
        g = d.groupby("r")[col]
        med = g.median()
        ax.plot(med.index, med.values, marker="o", color="#c0392b", label="LoRA")
        ax.fill_between(med.index, g.quantile(0.25).values, g.quantile(0.75).values, color="#c0392b", alpha=0.15)
        if ctrl and ctrl in d:
            ax.plot(med.index, d.groupby("r")[ctrl].median().values, ls="--", color="#7f8c8d",
                    label="controle (outro cliente)")
        if not full.empty and col in full:
            ax.axhline(full[col].median(), color="#2c3e50", ls=":", label="ajuste fino completo")
        ax.set(xscale="log", xlabel="posto r", title=label)
        if col == "recovery_rel_l2_post":
            ax.set_yscale("log")  # erro sempre positivo; symlog criava ticks negativos sem sentido
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=140)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "resultados_suites"),
                    help="pasta com <suite>/rows.csv (padrão: a cópia versionada)")
    ap.add_argument("--out", default=str(ROOT / "notes" / "figuras"))
    args = ap.parse_args(argv)
    res, out = Path(args.results), Path(args.out)
    # na cópia congelada só se lê: regravar stats.csv/gains.csv nela invalidaria o MANIFEST
    write_back = res.resolve() != (ROOT / "resultados_suites").resolve()
    suites = catalog.suite_files()  # núcleo primeiro, depois as extensões
    if not any((res / name / "rows.csv").exists() for name in suites):
        raise SystemExit(f"nenhuma suíte com rows.csv em {res}; nada foi escrito")
    out.mkdir(parents=True, exist_ok=True)
    md = ["# Tabelas das suites (geradas por scripts/make_report.py)", "",
          "Formato: mediana [Q1, Q3] entre sementes; (p=...) é o Wilcoxon pareado por semente "
          "contra a condição de referência da suite, ajustado por Holm entre as condições.", ""]

    for suite_file in suites.values():
        suite = yaml.safe_load(open(suite_file, encoding="utf-8"))
        name = suite["name"]
        d = res / name
        if not (d / "rows.csv").exists():
            print(f"pulando {name} (sem resultados)")
            continue
        df = pd.read_csv(d / "rows.csv")
        # resumo recalculado de rows.csv com todas as métricas da tabela (inclui controles)
        wanted = list(dict.fromkeys((suite.get("metrics") or []) + TABLE_METRICS.get(name, [])))
        summary = summarize(df, [m for m in wanted if m in df])
        # estatística recalculada de rows.csv: todas as suites com a mesma correção (Holm)
        if suite.get("reference"):
            metrics = suite.get("metrics") or DEFAULT_STATS_METRICS
            stats = compare_suite(df, suite, metrics)
            if write_back:
                stats.to_csv(d / "stats.csv", index=False)
        else:
            stats = pd.DataFrame()
        order = [c["name"] for c in suite["conditions"]]
        md.append(table(name, summary, stats, order))
        gains = gain_tests(df)
        if not gains.empty:
            if write_back:
                gains.to_csv(d / "gains.csv", index=False)
            md.append(gain_table(gains, order))

        if name == "replication_check":
            fig_replication(df, out)
        elif name == "defesas_inversao":
            fig_inversion(df, order, out, name, "Inversão de modelo sob cada defesa")
        elif name == "lora_inversao":
            fig_inversion(df, order, out, name, "Inversão de modelo com adaptadores LoRA de posto r")
        elif name == "conjuntos_inversao":
            fig_datasets(df, out, VARIANTS, name)
        elif name == "rodadas_inversao":
            fig_datasets(df, out, ROUNDS, name, gain=True)
        elif name == "iteracoes_inversao":
            fig_datasets(df, out, ITERATIONS, name, gain=True)
        elif name == "gi_conjuntos_favoravel":
            fig_favorable(df, out, name)
        elif name in ("inversion_regimes", "inversion_signal"):
            boxplot(df, order, "gain_ssim_loss", out / f"{name}_gain_ssim_loss.png",
                    "Ganho de SSIM do loss-based sobre o controle (modelo global)", "SSIM ataque - controle")
            boxplot(df, order, "mean_ssim_loss", out / f"{name}_ssim_loss.png",
                    "SSIM do loss-based", "SSIM")
            if name == "inversion_signal":
                continue
            boxplot(df, order, "mean_ssim_naive", out / "inversion_regimes_ssim_naive.png",
                    "Inversão naive por regime de observação", "SSIM")
            boxplot(df, order, "recovery_rel_l2_post", out / "inversion_regimes_recovery.png",
                    "Erro do isolamento (agregado -> contribuição)", "erro relativo L2", log=True)
        elif name == "sens_dp_rounds":
            fig_dp_rounds(df, out)
        elif name in ("sens_clients", "sens_overlap", "sens_rounds", "sens_violation"):
            boxplot(df, order, "mean_rel_l2_post", out / f"{name}.png",
                    f"{name}: erro relativo L2 do isolamento", "erro relativo L2", log=True)
        elif name == "sens_he":
            boxplot(df, order, "eff_ciphertext_bytes_mean", out / "sens_he_bytes.png",
                    "Tamanho médio da cifra por cliente", "bytes")
            boxplot(df, order, "eff_ckks_numeric_error_rel", out / "sens_he_error.png",
                    "Erro numérico da agregação CKKS", "erro relativo", log=True)
        elif name == "def_batch_partition":
            boxplot(df, order, "target_rel_l2_post", out / "def_batch_partition.png",
                    "Seleção por lotes fixos: erro do isolamento no alvo", "erro relativo L2", log=True)
        elif name in ("gi_regimes", "gi_datasets", "gi_labels"):
            fig_attack_vs_control(df, order, "analytic", out, name, f"{name} (analítico)")
            fig_attack_vs_control(df, order, "matching", out, name, f"{name} (casamento)")
        elif name == "gi_capacity":
            fig_capacity(df, out)
        elif name == "gi_dp":
            fig_gi_dp(df, out)
        elif name == "gi_utility":
            fig_utility(df, out)
        elif name in ("lora_rank", "lora_he"):
            fig_lora(df, out, name)
        elif name == "mia_regimes":
            boxplot(df, order, "mia_auc", out / "mia_regimes.png",
                    "Inferência de pertencimento por regime (AUC; 0,5 = acaso)", "AUC",
                    hline=(0.5, "acaso"))

    (out / "tabelas.md").write_text("\n".join(md), encoding="utf-8")
    print(f"escrito {out / 'tabelas.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
