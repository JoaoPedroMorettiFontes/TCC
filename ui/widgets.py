"""Peças de desenho comuns da interface: gráficos, mosaicos de imagens, tabelas e leitura de execuções.

Usadas por ui/app.py e pelos painéis de cada ataque (interface.py do núcleo e das extensões), para
que todos tenham a mesma aparência.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from attacks.visual import Comparison, from_artifacts
from experiments import catalog
from ui import services as svc
from ui import viz

# paleta categórica em ordem fixa (alvo, controle, terceiro) e neutro para referências/verdade
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
NEUTRAL = "#8c8c8c"


def stamp(path: Path) -> float:
    """Marca de modificação de uma execução: invalida o cache quando algum arquivo muda."""
    files = [path / f for f in ("summary.json", "attack_results.json", "attack_artifacts.npz",
                                "rounds.csv", "observations.npz", "isolation_evolution.csv")]
    return max((f.stat().st_mtime for f in files if f.exists()), default=0.0)


@st.cache_data(max_entries=64, show_spinner=False)
def _load_run_cached(path: str, stamp: float) -> dict:
    return svc.load_run(Path(path))


def load_run(name: str) -> dict:
    """Execução por nome (results/ ou cópia versionada), lida uma vez por versão dos arquivos."""
    p = svc.run_path(name)
    return _load_run_cached(str(p), stamp(p))


@st.cache_data(max_entries=32, show_spinner=False)
def _derived_cached(path: str, stamp: float, module: str, name: str):
    return getattr(importlib.import_module(module), name)(svc.load_run(Path(path)))


def derived(run: dict, fn):
    """fn(run) com cache por versão dos arquivos: para cálculos que leem os .npz pesados."""
    return _derived_cached(str(run["dir"]), stamp(Path(run["dir"])), fn.__module__, fn.__name__)


def finite(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Só as linhas com valor numérico finito em `col` (NaN e infinito quebram o Vega)."""
    d = df.copy()
    d[col] = pd.to_numeric(d[col], errors="coerce")
    return d[np.isfinite(d[col].to_numpy(dtype=float))]


def line(df: pd.DataFrame, x: str, y: str, title: str, xtitle: str, ytitle: str, log: bool = False,
          color: str = SERIES[0], height: int = 220, vline: float | None = None,
          hline: float | None = None, fmt: str = ".4g", domain: list | None = None,
          zero: bool = False, ref: tuple[float, str] | None = None) -> alt.LayerChart | alt.Chart:
    """Linha de uma série com dica ao passar o mouse; regras opcionais (congelamento, alvo).

    domain fixa o eixo y (ex.: [0, 1] para acurácia). Sem domain, uma série constante ganha
    folga em volta do valor (senão o eixo vira um traço com um rótulo só). ref = (valor, rótulo)
    desenha uma referência rotulada, como o acaso.
    """
    df = finite(df, y)
    if log:
        df = df[df[y] > 0]
    if domain is not None:
        scale = alt.Scale(type="log", domain=domain) if log else alt.Scale(domain=domain, clamp=True)
    elif log:
        scale = alt.Scale(type="log")
    else:
        scale = alt.Scale(zero=zero)
        if len(df):
            lo, hi = float(df[y].min()), float(df[y].max())
            if hi - lo <= 1e-9 * max(1.0, abs(hi)):
                pad = max(abs(hi) * 0.1, 1e-3)
                scale = alt.Scale(domain=[0 if zero else lo - pad, hi + pad])
    # rodadas e iterações são contagens: eixo só com inteiros (sem 1,5 rodada)
    integer_x = len(df) > 0 and pd.api.types.is_integer_dtype(df[x])
    xaxis = alt.Axis(tickMinStep=1, format="d") if integer_x else alt.Axis()
    enc = dict(x=alt.X(f"{x}:Q", title=xtitle, axis=xaxis), y=alt.Y(f"{y}:Q", title=ytitle, scale=scale),
               tooltip=[alt.Tooltip(f"{x}:Q", title=xtitle), alt.Tooltip(f"{y}:Q", title=ytitle, format=fmt)])
    chart = alt.Chart(df).mark_line(color=color, strokeWidth=2, point=len(df) <= 60).encode(**enc)
    layers = [chart]
    if vline is not None:
        layers.append(alt.Chart(pd.DataFrame({"v": [vline]})).mark_rule(
            color=NEUTRAL, strokeDash=[4, 4]).encode(x="v:Q"))
    if hline is not None:
        layers.append(alt.Chart(pd.DataFrame({"h": [hline]})).mark_rule(
            color=NEUTRAL, strokeDash=[4, 4]).encode(y="h:Q"))
    if ref is not None and len(df):
        rdf = pd.DataFrame({"h": [ref[0]], "t": [ref[1]], "x": [df[x].min()]})  # mesmo tipo do eixo x
        layers.append(alt.Chart(rdf).mark_rule(color=NEUTRAL, strokeDash=[2, 3]).encode(y="h:Q"))
        layers.append(alt.Chart(rdf).mark_text(align="left", dy=-6, fontSize=11, color=NEUTRAL).encode(
            x="x:Q", y="h:Q", text="t:N"))
    return alt.layer(*layers).properties(height=height, title=title)


def acc_chart(df: pd.DataFrame, x: str, y: str, title: str, num_classes: int = 10,
               vline: float | None = None, height: int = 220):
    """Acurácia sempre de 0 a 1, com o acaso marcado: o ruído em volta de 0,10 não vira serra."""
    return line(df, x, y, title, "rodada", "acurácia", vline=vline, height=height, domain=[0, 1],
                 ref=(1.0 / num_classes, f"acaso ({1.0 / num_classes:.2f})"))


def loss_chart(df: pd.DataFrame, x: str, y: str, title: str, num_classes: int = 10,
                vline: float | None = None, height: int = 220):
    """Perda a partir do zero, com ln(classes) marcado; escala log automática se houver valores
    explosivos (divergência). Devolve (gráfico, nota) e a nota explica o que foi feito."""
    d = finite(df, y)
    dropped = len(df) - len(d)
    note = f"{dropped} rodada(s) com perda não finita (NaN/inf) omitidas. " if dropped else ""
    pos = d[y][d[y] > 0]
    log = bool(len(pos) >= 2 and pos.max() / max(pos.median(), 1e-12) > 20)
    if log:
        note += "Valores muito acima da mediana: eixo em escala log."
    chance = float(np.log(num_classes))
    chart = line(d, x, y, title, "rodada", "perda (log)" if log else "perda", vline=vline, height=height,
                  log=log, zero=not log, ref=(chance, f"acaso (ln {num_classes} = {chance:.2f})"))
    return chart, note


def bars(df: pd.DataFrame, x: str, y: str, title: str, ytitle: str, log: bool = False,
           color: str | None = None, color_domain: list | None = None, color_range: list | None = None,
           offset: str | None = None, height: int = 200, fmt: str = ".4g", tooltip: list | None = None):
    """Barras; em escala log vira haste + ponto a partir de uma base (barras em log somem no Vega,
    porque a base zero não existe em escala log)."""
    d = finite(df, y)
    if log:
        d = d[d[y] > 0]
    tip = tooltip or [x, alt.Tooltip(f"{y}:Q", format=fmt)] + ([color] if color else [])
    col = (alt.Color(f"{color}:N", scale=alt.Scale(domain=color_domain, range=color_range),
                     legend=alt.Legend(title=None)) if color else alt.value(SERIES[0]))
    enc = dict(x=alt.X(f"{x}:O", title=x), color=col, tooltip=tip)
    if offset:
        enc["xOffset"] = f"{offset}:N"
    if not log:
        return alt.Chart(d).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y(f"{y}:Q", title=ytitle), **enc).properties(height=height, title=title)
    lo = float(d[y].min()) if len(d) else 1e-16
    hi = float(d[y].max()) if len(d) else 1.0
    base = 10 ** np.floor(np.log10(lo)) / 10
    scale = alt.Scale(type="log", domain=[base, 10 ** np.ceil(np.log10(hi)) if hi > 0 else 1.0])
    yenc = alt.Y(f"{y}:Q", title=ytitle, scale=scale)
    rule = alt.Chart(d).mark_rule(strokeWidth=3).encode(y=yenc, y2=alt.datum(base), **enc)
    dot = alt.Chart(d).mark_circle(size=110, opacity=1).encode(y=yenc, **enc)
    return (rule + dot).properties(height=height, title=title)


def sci_columns(df: pd.DataFrame) -> dict:
    """Colunas numéricas com valores minúsculos ou enormes em notação científica (2.16e-14 em vez
    de 0.00000000000002)."""
    cfg = {}
    for c in df.columns:
        v = pd.to_numeric(df[c], errors="coerce").abs()
        v = v[np.isfinite(v) & (v > 0)]
        if len(v) and (v.min() < 1e-3 or v.max() > 1e5):
            cfg[c] = st.column_config.NumberColumn(c, format="%.2e")
    return cfg


def mosaic_image(imgs, ncols: int = 8, factor: int = 3, signed: bool = False):
    imgs = np.asarray(imgs)
    shape = imgs.shape[1:] if imgs.ndim == 3 else (28, 28)
    if signed:
        return viz.upscale(viz.signed_mosaic(imgs, ncols=ncols, shape=shape, pad=1), factor)
    return viz.upscale(viz.mosaic(imgs, ncols=ncols, shape=shape), factor)


def labeled_rows(rows: list, factor: int = 3) -> None:
    """Linhas de imagens com o nome à esquerda e o SSIM de cada coluna embaixo.

    rows: (título, explicação, imagens [k, 784] ou None, SSIMs ou None[, rótulo do SSIM]). Colunas
    alinhadas: a mesma amostra em todas as linhas; quadro cinza = o método não produziu candidato."""
    for row in rows:
        title, desc, imgs, ssim = row[:4]
        ssim_label = row[4] if len(row) > 4 else "SSIM com a amostra real da coluna (1 = idêntica)"
        if imgs is None:
            continue
        left, right = st.columns([1.3, 5], vertical_alignment="center")
        left.markdown(f"**{title}**")
        left.caption(desc)
        pic = viz.mosaic(np.nan_to_num(np.asarray(imgs, dtype=np.float64), nan=0.82), len(imgs))
        right.image(viz.upscale(pic, factor), width="content")
        if ssim is not None:
            right.caption(ssim_label + ": " + "   ".join(
                f"{s:.2f}" if np.isfinite(s) else "sem" for s in np.asarray(ssim, dtype=float)))


def comparisons_of(run: dict) -> list[Comparison]:
    """Comparações da execução: as que o ataque gravou (Attack.compare) ou as que o painel dele monta."""
    mod = catalog.interface_of(svc.component("attack", (run.get("attack") or {}).get("attack")))
    if hasattr(mod, "comparisons") and run.get("artifacts"):
        return mod.comparisons(run)
    return from_artifacts(run.get("artifacts") or {})


def compare_panel(items: list[Comparison], key: str) -> None:
    """Ataque lado a lado: imagem real, reconstrução e controle, com as etapas num controle deslizante."""
    if not items:
        return
    st.subheader("Ataque lado a lado")
    if len(items) > 1:
        i = st.radio("O que comparar", range(len(items)), format_func=lambda j: items[j].title, horizontal=True,
                     key=f"cmp_g::{key}")
    else:
        i = 0
    c = items[i]
    if c.note:
        st.caption(c.note)
    t = None
    if c.frames is not None and len(c.frames) > 1:
        t = st.select_slider("Iteração do ataque", range(len(c.frames)), len(c.frames) - 1, key=f"cmp_t::{key}::{i}",
                             format_func=lambda j: f"{int(c.steps[j])}",
                             help="arraste para ver a imagem se formando")
    recon, control = c.stage(t)
    rows = [(name, img) for name, img in ((c.real_name, c.real), (c.recon_name, recon), (c.control_name, control))
            if img is not None]
    left, right = st.columns([3, 2], gap="large")
    with left:
        for name, img in rows:
            st.markdown(f"**{name}**")
            st.image(viz.upscale(viz.mosaic(np.nan_to_num(img, nan=0.82), min(len(img), 10)), 2), width="stretch")
        if c.scores is not None:
            vals = [f"{lab}: {s:.2f}" for lab, s in zip(c.labels, np.asarray(c.scores, dtype=float)) if np.isfinite(s)]
            st.caption(f"No fim do ataque, {c.score_name}: " + "; ".join(vals) + ".")
    with right:
        j = st.selectbox("Ver de perto", range(len(c.labels)), format_func=lambda k: c.labels[k], key=f"cmp_z::{key}::{i}")
        cols = st.columns(len(rows))
        for col, (name, img) in zip(cols, rows):
            col.image(viz.upscale(np.clip(np.nan_to_num(img[j]).reshape(28, 28), 0, 1), 8), width="stretch",
                      caption=name)
        if c.scores is not None and np.isfinite(float(c.scores[j])):
            name = c.score_name if t is None or t == len(c.frames) - 1 else f"no fim do ataque, {c.score_name}"
            st.metric(name[0].upper() + name[1:], f"{float(c.scores[j]):.2f}")


def verdict(s: float) -> str:
    """Uma palavra para a semelhança com a foto original (SSIM)."""
    if not np.isfinite(s):
        return "sem resultado"
    if s >= 0.9:
        return f"igual · {s:.2f}"
    if s >= 0.5:
        return f"parecida · {s:.2f}"
    return f"não recuperada · {s:.2f}"


def photo_grid(rows: list) -> None:
    """Grade de fotos: uma linha por (nome, explicação, fotos [k, 784], legendas por foto).

    Todas as linhas têm as mesmas colunas: a coluna j é a mesma foto do cliente em todas elas."""
    k = max(len(r[2]) for r in rows if r[2] is not None)
    for label, sub, imgs, caps in rows:
        if imgs is None:
            continue
        cols = st.columns([2.2] + [1] * k, vertical_alignment="center")
        cols[0].markdown(f"**{label}**")
        if sub:
            cols[0].caption(sub)
        for j in range(k):
            img = np.asarray(imgs[j], dtype=np.float64) if j < len(imgs) else None
            if img is None or not np.isfinite(img).all():
                cols[j + 1].caption("sem resultado")
                continue
            cols[j + 1].image(viz.upscale(np.clip(img.reshape(28, 28), 0, 1), 4),
                              caption=caps[j] if caps else None, width="content")


def xray(run: dict) -> None:
    model_cfg = run["config"].get("model") or {}
    delta = derived(run, viz.target_delta)
    if delta is None:
        return
    name = model_cfg.get("name", "mlp")
    if name == "cnn":
        with st.expander("Raio X da atualização do cliente-alvo (filtros da primeira convolução)"):
            chans = (model_cfg.get("channels") or [8, 16])[0]
            ksz = int(model_cfg.get("kernel_size", 5))
            filt = viz.conv_filters(delta, int(chans), ksz)
            st.caption("Cada quadro é o delta de um filtro k x k da primeira convolução. Diferente da camada "
                       "densa, o filtro é compartilhado por todas as posições da imagem: o delta soma recortes "
                       "de todo lugar, e não há uma linha que seja a própria imagem.")
            st.image(mosaic_image(filt, ncols=8, factor=12, signed=True), width="content")
        return
    hidden = (model_cfg.get("hidden_dims") or [None])[0]
    if not hidden:
        return
    with st.expander("Raio X da atualização do cliente-alvo (primeira camada)", expanded=False):
        if name == "lora_mlp":
            rank = int(model_cfg.get("rank", 4))
            st.caption("Cada quadro é uma linha de dA do adaptador LoRA da primeira camada (28x28). O "
                       "gradiente de A é B^T (dL/dz) x^T: cada linha é um múltiplo da entrada. Com posto r há "
                       "só r linhas, que misturam as amostras do cliente.")
            rows = np.asarray(delta[: rank * 784]).reshape(rank, 784)
        else:
            st.caption("Cada quadro é uma linha de W1 do delta enviado (28x28), em azul (negativo) e "
                       "vermelho (positivo). Para uma única amostra, cada linha é a própria imagem "
                       "multiplicada por um escalar: dW_j = (dL/db_j) x. É isso que o ataque analítico explora.")
            w, b = viz.first_layer_rows(delta, int(hidden))
            rows = w[np.argsort(-np.abs(b))[:20]]
        st.image(viz.upscale(viz.signed_mosaic(rows, ncols=10), 2), width="content")


def isolation_panel(run: dict) -> None:
    """Painel do isolamento multi-rodada, se a extensão que o oferece trouxer um."""
    mod = catalog.interface_of(catalog.provider("isolate_updates"))
    if hasattr(mod, "isolation_lab"):
        mod.isolation_lab(run)
