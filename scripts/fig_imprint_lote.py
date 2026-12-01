"""Figura notes/figuras/imprint_lote.png a partir de notes/figuras/imprint_lote.csv (varreduras D e E
de scripts/sweep_vitrine.py): amostras recuperadas x amostras por cliente, imprint x passivo."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1].as_posix()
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
        + chr(10) + "pontos: cada semente. O imprint dá o mesmo resultado com 1 e 5 épocas locais.",
        transform=ax.transAxes, fontsize=7.5, color=MUTED, va="bottom")
ax.legend(frameon=False, fontsize=8.5, loc="lower left", labelcolor=INK)
fig.tight_layout()
fig.savefig(f"{ROOT}/notes/figuras/imprint_lote.png")
print("ok")
