"""Figura notes/figuras/imprint_lote.png a partir das varreduras D e E de scripts/sweep_vitrine.py
(notes/varreduras/D.jsonl e E.jsonl): amostras recuperadas x amostras por cliente, imprint x
passivo. Regrava notes/figuras/imprint_lote.csv a partir das varreduras quando elas existem."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1].as_posix()
VARR = Path(ROOT) / "notes" / "varreduras"
if (VARR / "D.jsonl").exists() and (VARR / "E.jsonl").exists():
    linhas = []
    for etapa, metodo, chave in (("D", "imprint", "imprint"), ("E", "passivo", "analytic")):
        for line in (VARR / f"{etapa}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "error" in r:
                continue
            linhas.append({"metodo": metodo, "amostras": r["set"]["data.samples_per_client"],
                           "epocas": r["set"]["training.local_epochs"], "semente": r["seed"],
                           "recuperadas": r.get(f"{chave}_recovered_frac"),
                           "exatas": r.get(f"{chave}_exact_frac"), "acuracia": r.get("acc")})
    pd.DataFrame(linhas).sort_values(["metodo", "epocas", "amostras", "semente"]).to_csv(
        f"{ROOT}/notes/figuras/imprint_lote.csv", index=False)
df = pd.read_csv(f"{ROOT}/notes/figuras/imprint_lote.csv")
INK, MUTED, GRID = "#1f2328", "#5b6470", "#e6e8eb"
series = [  # ordem fixa das cores categóricas da plataforma
    ("imprint", 5, "servidor adultera o modelo (imprint)", "#2a78d6", "o"),
    ("passivo", 1, "servidor passivo, 1 época local", "#eb6834", "s"),
    ("passivo", 5, "servidor passivo, 5 épocas locais", "#1baf7a", "^"),
]
fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=150)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
for spine in ("left", "bottom"):
    ax.spines[spine].set_color(GRID)
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for method, ep, label, color, marker in series:
    d = df[(df.metodo == method) & (df.epocas == ep)]
    mean = d.groupby("amostras")["recuperadas"].mean() * 100
    ax.scatter(d.amostras, d.recuperadas * 100, s=14, color=color, alpha=0.35, linewidths=0, zorder=2)
    ax.plot(mean.index, mean.values, color=color, linewidth=2, marker=marker, markersize=7,
            markeredgecolor="white", markeredgewidth=1.2, label=label, zorder=3)
    ax.annotate(f"{mean.values[-1]:.0f}%", (mean.index[-1], mean.values[-1]), xytext=(8, 0),
                textcoords="offset points", va="center", fontsize=9, color=INK)
if "exatas" in df:  # cópias exatas do imprint (erro por pixel < 1/255), abaixo da fração por SSIM
    d = df[(df.metodo == "imprint") & (df.epocas == 5)]
    ex = d.groupby("amostras")["exatas"].mean() * 100
    ax.plot(ex.index, ex.values, color="#2a78d6", linewidth=1.5, linestyle="--", marker="o", markersize=5,
            markerfacecolor="white", label="imprint, só cópias exatas", zorder=3)
    ax.annotate(f"{ex.values[-1]:.0f}%", (ex.index[-1], ex.values[-1]), xytext=(8, 0),
                textcoords="offset points", va="center", fontsize=9, color=INK)
ax.set_xscale("log", base=2)
ax.set_xticks([16, 64, 128, 256])
ax.set_xticklabels(["16", "64", "128", "256"])
ax.set_xlim(13, 330)
ax.set_ylim(0, 105)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
ax.tick_params(colors=MUTED, labelsize=9)
ax.set_xlabel("amostras por cliente (lote completo)", color=MUTED, fontsize=9)
ax.set_ylabel("amostras do alvo recuperadas", color=MUTED, fontsize=9)
ax.set_title("Lote grande protege do servidor passivo, não do que adultera o modelo",
             fontsize=11, color=INK, loc="left", pad=30)
ax.text(0, 1.03, "20 clientes, MLP 784-512-10, 40 rodadas de aquecimento. Linha: média de 2 sementes;"
        + chr(10) + "pontos: cada semente. Recuperada: SSIM >= 0,5; exata: erro por pixel < 1/255.",
        transform=ax.transAxes, fontsize=7.5, color=MUTED, va="bottom")
ax.legend(frameon=False, fontsize=8.5, loc="lower left", labelcolor=INK)
fig.tight_layout()
fig.savefig(f"{ROOT}/notes/figuras/imprint_lote.png")
print("ok")
