"""Interface local da plataforma de ataques e defesas de privacidade em FL.

Uso:  streamlit run ui/app.py
Abas: início (modelo de ameaça e achados); configurar e executar; ao vivo (treino e ataque
acompanhados enquanto rodam); resultados de uma execução (laboratório do isolamento, raio X
da atualização, galerias de inversão); explorador de suites (distribuições, mapa de
capacidade, curvas de DP); comparar execuções; guia completo; referências.

As execuções disparadas pela interface rodam num processo separado (ui/live.py) que grava
eventos de progresso; a aba Ao vivo os lê a cada 1,5 s. TCC_UI_INLINE=1 roda no próprio
processo (bloqueante), como nos testes.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import yaml  # noqa: E402

from ui import diagnostics as dg  # noqa: E402
from ui import live  # noqa: E402
from ui import services as svc  # noqa: E402
from ui import viz  # noqa: E402

st.set_page_config(page_title="Privacidade em FL", layout="wide")
st.title("Plataforma de ataques e defesas de privacidade em aprendizado federado")
st.caption(
    "Resultados negativos são válidos: a plataforma mede quando cada ataque funciona e quando "
    "deixa de funcionar, sempre com as condições explícitas e com controles."
)

TAB_LABELS = ["Início", "Configurar e executar", "Ao vivo", "Resultados", "Explorar suites",
              "Comparar execuções", "Guia", "Referências"]
# com chave, a aba ativa fica em st.session_state["aba"]: botões podem levar a outra aba
# (o Streamlit não troca de aba sozinho; sem isso "Abrir na aba Resultados" não dava sinal nenhum)
tab_home, tab_run, tab_live, tab_res, tab_suite, tab_cmp, tab_guide, tab_ref = st.tabs(
    TAB_LABELS, key="aba", on_change="rerun")
# Só a aba aberta é desenhada (cada troca de aba reexecuta o script). O Streamlit descarta o
# estado de um widget que não foi desenhado, então os seletores das outras abas são
# reatribuídos aqui para sobreviver; a aba Configurar e executar é sempre desenhada (o
# formulário nunca perde o que foi preenchido).
for _key in ("res_run", "live_sel", "suite_name", "suite_metric", "guide_sec", "cmp_runs", "home_preset",
             "vit_sel"):
    if _key in st.session_state:
        st.session_state[_key] = st.session_state[_key]


def _default_choice(key: str, options: list, default) -> None:
    """Valor inicial (ou inválido) de um seletor com chave, sem passar `index` ao widget (que
    conflitaria com o valor guardado no estado da sessão)."""
    if st.session_state.get(key) not in options:
        st.session_state[key] = default if default in options else options[0]


def _stamp(path: Path) -> float:
    """Marca de modificação de uma execução: invalida o cache quando algum arquivo muda."""
    files = [path / f for f in ("summary.json", "attack_results.json", "attack_artifacts.npz",
                                "rounds.csv", "observations.npz", "isolation_evolution.csv")]
    return max((f.stat().st_mtime for f in files if f.exists()), default=0.0)


@st.cache_data(max_entries=64, show_spinner=False)
def _load_run_cached(path: str, stamp: float) -> dict:
    return svc.load_run(Path(path))


def _run(name: str) -> dict:
    """Execução por nome (results/ ou cópia versionada), lida uma vez por versão dos arquivos."""
    p = svc.run_path(name)
    return _load_run_cached(str(p), _stamp(p))


@st.cache_data(max_entries=32, show_spinner=False)
def _derived_cached(path: str, stamp: float, what: str):
    run = svc.load_run(Path(path))
    return {"evo": viz.isolation_evolution, "part": viz.participation_long, "delta": viz.target_delta}[what](run)


def _derived(run: dict, what: str):
    """Isolamento a cada rodada, matriz P e delta do alvo: lêem os .npz pesados; uma vez por versão."""
    return _derived_cached(str(run["dir"]), _stamp(Path(run["dir"])), what)

# paleta categórica em ordem fixa (alvo, controle, terceiro) e neutro para referências/verdade
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
NEUTRAL = "#8c8c8c"
STATUS_PT = {"running": "rodando", "done": "concluída", "error": "erro", "interrupted": "interrompida"}


def _idx(options: list, value, default: int = 0) -> int:
    return options.index(value) if value in options else default


def _img(col, arr, caption, width=None, factor=3):
    """Imagem em escala de cinza [0, 1] ampliada sem suavização."""
    if arr is None:
        return
    a = np.asarray(arr)
    up = viz.upscale(a, factor)
    col.image(np.clip(up, 0, 1) if up.dtype != np.uint8 else up, caption=caption, clamp=True,
              width=width or "content")


def _finite(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Só as linhas com valor numérico finito em `col` (NaN e infinito quebram o Vega)."""
    d = df.copy()
    d[col] = pd.to_numeric(d[col], errors="coerce")
    return d[np.isfinite(d[col].to_numpy(dtype=float))]


def _line(df: pd.DataFrame, x: str, y: str, title: str, xtitle: str, ytitle: str, log: bool = False,
          color: str = SERIES[0], height: int = 220, vline: float | None = None,
          hline: float | None = None, fmt: str = ".4g", domain: list | None = None,
          zero: bool = False, ref: tuple[float, str] | None = None) -> alt.LayerChart | alt.Chart:
    """Linha de uma série com dica ao passar o mouse; regras opcionais (congelamento, alvo).

    domain fixa o eixo y (ex.: [0, 1] para acurácia). Sem domain, uma série constante ganha
    folga em volta do valor (senão o eixo vira um traço com um rótulo só). ref = (valor, rótulo)
    desenha uma referência rotulada, como o acaso.
    """
    df = _finite(df, y)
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


def _acc_chart(df: pd.DataFrame, x: str, y: str, title: str, num_classes: int = 10,
               vline: float | None = None, height: int = 220):
    """Acurácia sempre de 0 a 1, com o acaso marcado: o ruído em volta de 0,10 não vira serra."""
    return _line(df, x, y, title, "rodada", "acurácia", vline=vline, height=height, domain=[0, 1],
                 ref=(1.0 / num_classes, f"acaso ({1.0 / num_classes:.2f})"))


def _loss_chart(df: pd.DataFrame, x: str, y: str, title: str, num_classes: int = 10,
                vline: float | None = None, height: int = 220):
    """Perda a partir do zero, com ln(classes) marcado; escala log automática se houver valores
    explosivos (divergência). Devolve (gráfico, nota) e a nota explica o que foi feito."""
    d = _finite(df, y)
    dropped = len(df) - len(d)
    note = f"{dropped} rodada(s) com perda não finita (NaN/inf) omitidas. " if dropped else ""
    pos = d[y][d[y] > 0]
    log = bool(len(pos) >= 2 and pos.max() / max(pos.median(), 1e-12) > 20)
    if log:
        note += "Valores muito acima da mediana: eixo em escala log."
    chance = float(np.log(num_classes))
    chart = _line(d, x, y, title, "rodada", "perda (log)" if log else "perda", vline=vline, height=height,
                  log=log, zero=not log, ref=(chance, f"acaso (ln {num_classes} = {chance:.2f})"))
    return chart, note


def _bars(df: pd.DataFrame, x: str, y: str, title: str, ytitle: str, log: bool = False,
           color: str | None = None, color_domain: list | None = None, color_range: list | None = None,
           offset: str | None = None, height: int = 200, fmt: str = ".4g", tooltip: list | None = None):
    """Barras; em escala log vira haste + ponto a partir de uma base (barras em log somem no Vega,
    porque a base zero não existe em escala log)."""
    d = _finite(df, y)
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


def _sci_columns(df: pd.DataFrame) -> dict:
    """Colunas numéricas com valores minúsculos ou enormes em notação científica (2.16e-14 em vez
    de 0.00000000000002)."""
    cfg = {}
    for c in df.columns:
        v = pd.to_numeric(df[c], errors="coerce").abs()
        v = v[np.isfinite(v) & (v > 0)]
        if len(v) and (v.min() < 1e-3 or v.max() > 1e5):
            cfg[c] = st.column_config.NumberColumn(c, format="%.2e")
    return cfg


_LEVEL_STYLE = {"erro": ("red", "Problema"), "aviso": ("orange", "Atenção"), "ok": ("green", "OK"),
                "info": ("blue", "Nota")}


def _diagnosis(findings: list, title: str = "Diagnóstico") -> None:
    """Caixa com o diagnóstico automático (ui/diagnostics.py), do mais grave ao informativo."""
    if not findings:
        return
    with st.container(border=True):
        st.markdown(f"**{title}**")
        lines = []
        for f in findings:
            color, label = _LEVEL_STYLE.get(f.level, ("gray", f.level))
            lines.append(f"- :{color}[**{label}: {f.title}**]" + (f". {f.text}" if f.text else ""))
        st.markdown("\n".join(lines))


def _mosaic_image(imgs, ncols: int = 8, factor: int = 3, signed: bool = False):
    imgs = np.asarray(imgs)
    shape = imgs.shape[1:] if imgs.ndim == 3 else (28, 28)
    if signed:
        return viz.upscale(viz.signed_mosaic(imgs, ncols=ncols, shape=shape, pad=1), factor)
    return viz.upscale(viz.mosaic(imgs, ncols=ncols, shape=shape), factor)


def _queue_progress() -> None:
    """Suites sendo produzidas agora (fila em segundo plano): feitas x previstas."""
    pending = viz.queue_status()
    if not pending:
        return
    st.markdown("**Suites em produção**")
    for q in pending:
        total = q["previstas"] or max(q["feitas"], 1)
        st.progress(min(1.0, q["feitas"] / total), text=f"{q['suite']}: {q['feitas']} de {total} execuções")
    tail = viz.queue_log_tail(lines=1)
    if tail:
        st.caption("Fila: " + tail[-1])


def _membership_chart(artifacts: dict, height: int = 200) -> None:
    """Distribuições da queda de perda (pertencimento): membros x não membros, alvo x controle."""
    scores = viz.membership_scores(artifacts or {})
    if scores.empty:
        return
    scores = _finite(scores, "escore")
    lo, hi = scores["escore"].quantile([0.01, 0.99]).tolist()
    clipped = int(((scores["escore"] < lo) | (scores["escore"] > hi)).sum())
    scores["escore"] = scores["escore"].clip(lo, hi)  # extremos vão para a borda, não esticam o eixo
    # rótulos em linguagem direta: um ponto por foto, duas faixas (treino x nunca vista)
    groups = {"membros (treino do alvo)": "fotos do treino do cliente", "não membros": "fotos que ele nunca viu"}
    deltas = {"delta do alvo": "Com a atualização do cliente-alvo",
              "delta de outro cliente (controle)": "Com a atualização de outro cliente (comparação)"}
    scores["grupo"] = scores["grupo"].map(groups)
    scores["delta"] = scores["delta"].map(deltas)
    order_g, order_d = list(groups.values()), list(deltas.values())
    dots = alt.Chart().mark_circle(size=60, opacity=0.75).encode(
        x=alt.X("escore:Q", title="quanto a atualização melhorou o modelo naquela foto (queda da perda)"),
        y=alt.Y("grupo:N", title=None, sort=order_g, axis=alt.Axis(labelLimit=240)),
        yOffset=alt.YOffset("jitter:Q", scale=alt.Scale(domain=[-0.5, 1.5])),
        color=alt.Color("grupo:N", scale=alt.Scale(domain=order_g, range=[SERIES[1], NEUTRAL]), legend=None),
        tooltip=[alt.Tooltip("grupo:N", title="foto"), alt.Tooltip("escore:Q", title="melhora", format=".3f")],
    ).transform_calculate(jitter="random()")
    zero = alt.Chart().mark_rule(color=NEUTRAL, strokeDash=[3, 3]).encode(x=alt.datum(0))
    chart = alt.layer(dots, zero, data=scores).properties(height=max(90, height // 2), width=720).facet(
        row=alt.Row("delta:N", title=None, sort=order_d,
                    header=alt.Header(labelAngle=0, labelAlign="left", labelAnchor="start", labelFontWeight="bold",
                                      labelFontSize=12, labelOrient="top")))
    st.altair_chart(chart)
    st.caption("Cada ponto é uma foto. Com a atualização do cliente-alvo, as fotos do treino dele (laranja) ficam "
               "mais à direita: o modelo melhorou mais justamente nelas, e é isso que denuncia o treino. Com a "
               "atualização de outro cliente, as duas cores se misturam."
               + (f" {clipped} valores extremos foram encostados na borda do eixo." if clipped else ""))


def _model_inversion_rows(att: dict, artifacts: dict, classes: list, keys: tuple) -> list:
    """Linhas (título, explicação, imagens, SSIM por classe) da inversão de modelo, uma coluna por classe."""
    info = {
        "real": ("Amostra real mais parecida",
                 "a imagem do conjunto de avaliação da classe mais parecida com a reconstrução", None),
        "loss": ("Inversão do modelo do alvo (loss-based)",
                 "imagem otimizada até o modelo do cliente-alvo classificá-la como a classe (ataque do artigo)",
                 ("loss",)),
        "loss_control": ("Inversão do modelo global (controle)",
                         "o mesmo ataque sobre o modelo global que o alvo recebeu, sem a atualização local "
                         "dele", ("control", "loss")),
        "naive": ("Inversão do modelo do alvo (naive)",
                  "perturbações locais aceitas quando aumentam a confiança na classe", ("naive",)),
        "naive_control": ("Naive sobre o modelo global (controle)",
                          "o mesmo ataque naive sobre o modelo global que o alvo recebeu, sem a atualização "
                          "local dele", ("control", "naive")),
    }
    rows = []
    for key in keys:
        imgs = [svc.inversion_images(artifacts, c)[key] for c in classes]
        if all(i is None for i in imgs):
            continue
        stack = np.stack([np.clip(np.nan_to_num(i), 0, 1).ravel() if i is not None else np.full(784, np.nan)
                          for i in imgs])
        path = info[key][2]
        ssim = None
        if path:
            ssim = []
            for c in classes:
                entry = (att.get("per_class") or {}).get(str(c)) or {}
                for part in path:
                    entry = (entry or {}).get(part) or {}
                ssim.append(entry.get("ssim", float("nan")))
        rows.append((info[key][0], info[key][1], stack, ssim,
                     "SSIM com a amostra real mais parecida da classe (escala do artigo)"))
    return rows


def _labeled_rows(rows: list, factor: int = 3) -> None:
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


def _start_run() -> None:
    """Dispara a execução configurada e leva para a aba Ao vivo (callback do botão Executar)."""
    cfg = st.session_state.get("_cfg_to_run")
    if not cfg:
        return
    inline = os.environ.get("TCC_UI_INLINE") == "1"
    job = live.start_job(cfg, inline=inline)
    st.session_state["live_job"] = job.name
    st.session_state["live_sel"] = job.name  # a aba Ao vivo abre nesta execução
    if inline:
        state = live.load_state(job)
        if state["done"]:
            st.session_state["last_run"] = state["done"]["run_dir"]
            st.session_state["_run_msg"] = ("ok", f"Concluído: acurácia final {state['done']['accuracy']:.4f} em "
                                                  f"{state['done']['wall_time_s']:.1f}s. Veja as abas Ao vivo e "
                                                  "Resultados.")
        else:
            st.session_state["_run_msg"] = ("erro", (state["error"] or {}).get("message", "execução interrompida"))
    else:
        st.session_state["_run_msg"] = ("ok", "Execução iniciada em segundo plano; cliques na interface não a "
                                              "interrompem. Para mudar a configuração e disparar outra, volte à "
                                              "aba Configurar e executar.")
    st.session_state["aba"] = "Ao vivo"


def _open_in_results(run_name: str) -> None:
    """Seleciona a execução na aba Resultados e muda para ela."""
    st.session_state["res_run"] = run_name
    st.session_state["aba"] = "Resultados"


# cenários de vitrine (experiments/configs/vitrine_*.yaml, rodados por scripts/vitrine_runs.py).
# Cada um responde, em linguagem direta, "o que o servidor consegue ver?". Linhas de fotos:
# a de cima é sempre a foto original do cliente; as de baixo, o que o servidor reconstruiu.
VITRINE = [
    {"name": "vitrine_gi_individual", "short": "1. Servidor vê a atualização", "kind": "photos",
     "title": "O servidor refaz as fotos de um cliente a partir da atualização que ele envia",
     "story": "Cada um dos 20 clientes treina o modelo com 8 fotos suas e envia ao servidor só a "
              "**atualização do modelo**: as fotos nunca saem do cliente. O servidor pega a atualização "
              "do cliente 0 e tenta refazer as fotos dele.",
     "rows": [("analytic", "Refeita pelo servidor", "método analítico (uma conta direta sobre a atualização)"),
              ("matching", "Refeita pelo servidor", "método de casamento (ajusta fotos falsas até imitarem "
                                                    "a atualização)")]},
    {"name": "vitrine_gi_secure_agg", "short": "2. Agregação segura", "kind": "photos",
     "title": "Agregação segura não impede: o servidor separa o cliente da soma",
     "story": "Agora o servidor nunca vê a atualização de um cliente sozinha, só a **soma** das "
              "atualizações dos clientes de cada rodada (agregação segura). Mas ele escolhe quem participa "
              "de cada rodada e, combinando as somas de várias rodadas, obtém a atualização exata do "
              "cliente 0. Com ela, refaz as mesmas fotos do cenário 1.",
     "rows": [("analytic", "Refeita pelo servidor", "a partir da atualização separada da soma"),
              ("matching", "Refeita pelo servidor", "método de casamento, mesma atualização")]},
    {"name": "vitrine_gi_dp", "short": "3. Defesa com ruído (DP)", "kind": "photos",
     "title": "Privacidade diferencial: com ruído na atualização, o servidor não refaz nada",
     "story": "Mesmo cenário do 1, mas cada cliente soma um ruído aleatório à atualização antes de "
              "enviar (privacidade diferencial). O servidor tenta o mesmo ataque e só obtém ruído.",
     "rows": [("analytic", "Refeita pelo servidor", "método analítico, atualização com ruído"),
              ("matching", "Refeita pelo servidor", "método de casamento, atualização com ruído")]},
    {"name": "vitrine_isolation", "short": "4. Separar um cliente da soma", "kind": "isolation",
     "title": "Como o servidor separa a atualização de um cliente das somas",
     "story": "O servidor só vê, a cada rodada, a soma das atualizações de 3 clientes sorteados. Como o "
              "modelo está congelado, cada cliente envia sempre a mesma atualização; juntando as somas de "
              "várias rodadas, o servidor monta um sistema de equações e obtém a atualização de cada "
              "cliente. O gráfico mostra o erro dessa estimativa: ele cai para quase zero quando há "
              "rodadas suficientes. É esse passo que torna possível o cenário 2."},
    {"name": "vitrine_mia", "short": "5. Quem estava no treino", "kind": "membership",
     "title": "Pertencimento: o servidor descobre se uma foto estava no treino do cliente",
     "story": "O servidor pega uma foto e pergunta: o cliente 0 treinou com ela? Ele compara o erro do "
              "modelo nessa foto antes e depois da atualização do cliente. Fotos que o cliente usou no "
              "treino (laranja) tendem a melhorar mais do que fotos que ele nunca viu (cinza)."},
    {"name": "vitrine_gi_imprint", "short": "6. Servidor desonesto", "kind": "photos",
     "title": "Servidor desonesto: adulterando o modelo, ele refaz quase todas as fotos",
     "story": "Aqui cada cliente tem 64 fotos, o que normalmente atrapalha o ataque (as fotos se misturam "
              "na atualização). O servidor desonesto envia aos clientes uma versão **adulterada** do "
              "modelo, montada para separar as fotos uma a uma pelo brilho. A última linha mostra o que um "
              "servidor honesto consegue no mesmo cenário.",
     "rows": [("imprint", "Refeita pelo servidor desonesto", "com o modelo adulterado"),
              ("passive", "Refeita por um servidor honesto", "mesmo cenário, modelo sem adulteração")]},
    {"name": "vitrine_model_inversion", "short": "7. Ataque do artigo", "kind": "model_inversion",
     "title": "O ataque do artigo SBSeg 2025 revela o dígito, não as fotos do cliente",
     "story": "Neste ataque o servidor não refaz fotos a partir da atualização: ele pede ao modelo do "
              "cliente que \"desenhe\" cada dígito de 0 a 9 (inversão de modelo). O artigo usa dois jeitos "
              "de desenhar: o **loss-based**, que ajusta a imagem até o modelo reconhecer o dígito, e o "
              "**naive**, que muda pixels ao acaso e fica com as mudanças que aumentam a certeza do modelo. "
              "Para comparar, o servidor faz o mesmo com o **modelo global** que ele enviou ao cliente na "
              "última rodada, antes de o cliente treinar com as fotos dele. Os dois modelos só diferem nesse "
              "último treino do cliente. Nos dois ataques os desenhos saem iguais: eles mostram como o "
              "modelo enxerga cada dígito, aprendido com as fotos de todos os clientes, e não as fotos "
              "deste cliente."},
]
VITRINE_BY_NAME = {v["name"]: v for v in VITRINE}


def _verdict(s: float) -> str:
    """Uma palavra para a semelhança com a foto original (SSIM)."""
    if not np.isfinite(s):
        return "sem resultado"
    if s >= 0.9:
        return f"igual · {s:.2f}"
    if s >= 0.5:
        return f"parecida · {s:.2f}"
    return f"não recuperada · {s:.2f}"


def _photo_grid(rows: list) -> None:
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


def _vitrine_photos(spec: dict, run: dict, runs: pd.DataFrame) -> str:
    """Cenários com fotos (inversão de gradientes). Devolve a linha de resultado."""
    att = run["attack"]
    grid = viz.aligned_reconstructions(run["artifacts"], k=8) if run["artifacts"] else None
    if grid is None:
        st.info("Esta execução não guardou as fotos.")
        return ""
    n_i = att.get("num_samples") or len(grid["truth"])
    rows = [("Foto original do cliente", "fica no aparelho do cliente; o servidor nunca a recebe",
             grid["truth"], [f"foto {j + 1}" for j in range(len(grid["truth"]))])]
    result = ""
    for method, label, sub in spec["rows"]:
        if method == "passive":
            hit = None
            passive_runs = runs[runs["name"] == f"{spec['name']}_passivo"]
            if not passive_runs.empty:
                prun = _run(passive_runs["run"].iloc[0])
                if prun["artifacts"]:
                    hit = viz.candidates_for_truths(prun["artifacts"], grid["truth"])
                rec_p = prun["attack"].get("analytic_recovered_frac")
                if rec_p is not None:
                    result += f"; servidor honesto: **{round(rec_p * n_i)} de {n_i}**"
            imgs, ssim = (hit if hit else (None, None))
        else:
            imgs, ssim = grid.get(method), grid.get(f"{method}_ssim")
        if imgs is None:
            continue
        rows.append((label, sub, imgs, [_verdict(s) for s in ssim]))
    key = "imprint_recovered_frac" if att.get("imprint_recovered_frac") is not None else "analytic_recovered_frac"
    rec = att.get(key) or 0.0
    who = "o servidor desonesto" if key.startswith("imprint") else "o servidor"
    result = f"**Resultado:** {who} refez **{round(rec * n_i)} de {n_i}** fotos do cliente" + result + "."
    if n_i > 8:
        result += f" Abaixo, 8 das {n_i} fotos, escolhidas da melhor para a pior reconstrução."
    _photo_grid(rows)
    st.caption("Embaixo de cada foto refeita: semelhança com a foto original da mesma coluna (SSIM, de 0 a 1; "
               "a partir de 0.5 a foto foi recuperada, a partir de 0.9 é praticamente igual).")
    return result


def _vitrine_model_inversion(spec: dict, run: dict) -> str:
    att = run["attack"]
    classes = sorted(int(c) for c in att.get("per_class", {}))
    if not classes or not run["artifacts"]:
        return ""

    def ssims(path):
        out = []
        for c in classes:
            entry = (att.get("per_class") or {}).get(str(c)) or {}
            for part in path:
                entry = (entry or {}).get(part) or {}
            out.append(entry.get("ssim", float("nan")))
        return out

    def images(key):
        imgs = [svc.inversion_images(run["artifacts"], c)[key] for c in classes]
        return None if all(i is None for i in imgs) else np.stack(
            [np.clip(np.nan_to_num(i), 0, 1).ravel() if i is not None else np.full(784, np.nan) for i in imgs])

    _photo_grid([
        ("Foto do cliente mais parecida", "a foto real de cada dígito que mais se parece com o desenho",
         images("real"), [f"dígito {c}" for c in classes]),
        ("Loss-based: desenhada pelo modelo do cliente", "1º ataque do artigo; o modelo depois do treino "
         "do cliente na última rodada", images("loss"), [f"{s:.2f}" for s in ssims(("loss",))]),
        ("Loss-based: desenhada pelo modelo global", "comparação: o mesmo modelo antes desse treino do "
         "cliente", images("loss_control"), [f"{s:.2f}" for s in ssims(("control", "loss"))]),
        ("Naive: desenhada pelo modelo do cliente", "2º ataque do artigo; o modelo depois do treino do "
         "cliente na última rodada", images("naive"), [f"{s:.2f}" for s in ssims(("naive",))]),
        ("Naive: desenhada pelo modelo global", "comparação: o mesmo modelo antes desse treino do "
         "cliente", images("naive_control"), [f"{s:.2f}" for s in ssims(("control", "naive"))]),
    ])
    st.caption("Número embaixo de cada desenho: semelhança com a foto real do cliente mais parecida com ele, "
               "naquele dígito (SSIM, de 0 a 1).")
    parts = []
    for method, name in (("loss", "loss-based"), ("naive", "naive")):
        s, c = att.get(f"mean_ssim_{method}"), att.get(f"mean_ssim_{method}_control")
        if s is not None and c is not None:
            parts.append(f"{name}: {s:.2f} pelo modelo do cliente e {c:.2f} pelo modelo global")
    if not parts:
        return ""
    return ("**Resultado:** semelhança média com fotos reais do cliente, " + "; ".join(parts) + ". Nos dois "
            "ataques o treino do cliente não muda o desenho: ele vem do que o modelo global já sabia sobre "
            "cada dígito, não das fotos do cliente. "
            "O naive fica abaixo do loss-based porque produz imagens ruidosas, com o dígito apenas esboçado.")


def _vitrine_isolation(run: dict) -> str:
    att = run["attack"]
    evo = _derived(run, "evo")
    if not evo.empty:
        st.altair_chart(_line(evo.assign(erro_alvo=evo["erro_alvo"].clip(lower=1e-17)), "rodadas", "erro_alvo",
                              "Erro da estimativa da atualização do cliente 0", "rodadas observadas pelo servidor",
                              "erro (escala log)", log=True, height=220, fmt=".2e"), width="stretch")
    err = att.get("mean_rel_l2_post")
    if err is None:
        return ""
    return (f"**Resultado:** erro final de {err:.0e}, ou seja, a atualização obtida é igual à verdadeira até a "
            "precisão do computador. O servidor nunca viu a atualização de nenhum cliente sozinha.")


def _vitrine_membership(run: dict) -> str:
    att = run["attack"]
    _membership_chart(run["artifacts"], height=170)
    auc, ctrl = att.get("mia_auc"), att.get("mia_auc_control")
    if auc is None:
        return ""
    txt = (f"**Resultado:** o servidor acerta quem estava no treino com AUC de {auc:.2f} "
           "(0.5 é chute, 1 é acerto total)")
    if ctrl is not None:
        txt += f"; usando a atualização de outro cliente, {ctrl:.2f}, perto do chute"
    return txt + ". O sinal existe, mas é bem mais fraco que a reconstrução das fotos."


def _vitrine() -> None:
    runs = svc.list_runs()
    latest = {v["name"]: runs[runs["name"] == v["name"]]["run"].iloc[0] for v in VITRINE
              if not runs.empty and (runs["name"] == v["name"]).any()}
    if not latest:
        st.info("Nenhuma execução de vitrine ainda. Rode `python scripts/vitrine_runs.py` (cerca de 20 min) "
                "para ver cada ataque no melhor caso e a defesa que o desfaz.")
        return
    st.subheader("Vitrine: o que o servidor consegue descobrir")
    options = [v["name"] for v in VITRINE if v["name"] in latest]
    _default_choice("vit_sel", options, options[0])
    name = st.radio("Cenário", options, key="vit_sel", horizontal=True, label_visibility="collapsed",
                    format_func=lambda n: VITRINE_BY_NAME[n]["short"])
    spec = VITRINE_BY_NAME[name]
    run = _run(latest[name])
    with st.container(border=True):
        st.markdown(f"#### {spec['title']}")
        st.markdown(spec["story"])
        if spec["kind"] == "photos":
            result = _vitrine_photos(spec, run, runs)
        elif spec["kind"] == "model_inversion":
            result = _vitrine_model_inversion(spec, run)
        elif spec["kind"] == "isolation":
            result = _vitrine_isolation(run)
        else:
            result = _vitrine_membership(run)
        if result:
            st.markdown(result)
        st.button("Ver esta execução completa na aba Resultados", key=f"vit::{name}",
                  on_click=_open_in_results, args=(latest[name],))
        with st.expander("Detalhes técnicos"):
            st.markdown(f"- **Precisão do modelo global** (acertos no teste): "
                        f"{run['summary']['final']['accuracy']:.3f}\n"
                        f"- **Configuração**: {svc.config_summary(run['config'])}\n"
                        f"- **Execução**: `{latest[name]}`")


# --------------------------------------------------------------------------- início
def _render_home() -> None:
    st.markdown(
        "No aprendizado federado, vários clientes treinam um modelo juntos **sem enviar suas fotos**: "
        "cada um manda ao servidor só uma atualização do modelo. A plataforma mede o que um servidor "
        "curioso ou desonesto consegue descobrir sobre as fotos a partir dessas atualizações, e quais "
        "defesas impedem."
    )
    _vitrine()
    with st.expander("Como a plataforma funciona: o que circula, o que o servidor vê e como navegar"):
        _home_overview()
    _home_matrix()


def _home_overview() -> None:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("O que circula e o que o servidor vê")
        presets = svc.list_presets()
        _default_choice("home_preset", list(presets), "gradient_inversion")
        demo = st.selectbox("Cenário", list(presets), key="home_preset")
        st.graphviz_chart(viz.threat_model_dot(svc.load_preset(demo)), width="stretch")
        st.caption("Vermelho: informação útil ao atacante. Cinza: protegida por rodada. "
                   "Tracejado azul: capacidades do servidor ativo.")
    with c2:
        st.subheader("Como navegar")
        st.markdown(
            "1. **Configurar e executar**: escolha um cenário base e ajuste dados, modelo, treino, "
            "servidor, defesa e ataque. A execução roda em segundo plano.\n"
            "2. **Ao vivo**: acompanhe a execução enquanto roda: acurácia por rodada, quem "
            "participa, o que o servidor vê, o posto de P e as reconstruções se formando.\n"
            "3. **Resultados**: a execução completa, com controles e métricas finais.\n"
            "4. **Explorar suites**: distribuições sobre dezenas de sementes, com testes estatísticos.\n"
            "5. **Guia**: o documento que explica cada conceito, decisão e citação."
        )
        suites = viz.list_suites()
        st.metric("Suites com resultados", len(suites))
        st.caption(f"Diretório de suites: {viz.SUITES_DIR}")
        _queue_progress()


def _home_matrix() -> None:
    surv = viz.survival_matrix()
    if surv.empty:
        st.info("A matriz **O que sobrevive a cada proteção** (o resumo dos achados) aparece aqui quando as "
                "suites gi_regimes e mia_regimes tiverem resultados em "
                f"`{viz.SUITES_DIR}`. Para produzi-las: `python scripts/run_queue.py gi_regimes mia_regimes "
                "--root results/suites --workers 5` (cerca de 1 h com 5 processos).")
    else:
        st.subheader("O que sobrevive a cada proteção")
        st.caption("Mediana sobre 30 sementes (suites gi_regimes e mia_regimes). Vermelho = vazamento. "
                   "Pertencimento: AUC do ataque e do controle (outro cliente); a cor mede quanto o "
                   "ataque supera o acaso e o controle. Na participação completa a AUC fica acima "
                   "do acaso, mas igual à do controle: vaza a federação, não o cliente.")
        st.dataframe(viz.survival_styler(surv), width="content",
                     height=36 * (surv["regime"].nunique() + 1) + 4)


with tab_home:
    if tab_home.open:  # só a aba aberta é desenhada
        _render_home()


# --------------------------------------------------------------------------- executar
def _model_fields(base: dict, k, form: dict, form_errors: list) -> None:
    """Campos do bloco Modelo; mudam conforme o tipo escolhido."""
    bmodel = base.get("model") or {"name": "mlp"}
    mname = st.selectbox("Arquitetura", svc.MODELS, _idx(svc.MODELS, bmodel.get("name", "mlp")),
                         key=k("model"), help="; ".join(f"{m}: {h}" for m, h in svc.MODEL_HELP.items()))
    form["model_name"] = mname
    same = bmodel.get("name", "mlp") == mname
    src = bmodel if same else {}
    mk = lambda f: k(f"{mname}::{f}")  # noqa: E731  (campos por arquitetura)
    st.caption(svc.MODEL_HELP[mname])

    def dims_input(label, default, help_text, allow_empty=False):
        text = st.text_input(label, svc.dims_text(src.get("hidden_dims", default)), key=mk("hid"),
                             help=help_text)
        try:
            dims = svc.parse_dims(text)
            if not dims and not allow_empty:
                raise ValueError
            return dims
        except ValueError:
            form_errors.append(f"{label}: use inteiros positivos separados por vírgula")
            return None

    if mname == "mlp":
        form["hidden_dims"] = dims_input(
            "Camadas ocultas (neurônios por camada)", [10],
            "ex.: 10 (artigo SBSeg 2025), 100, ou 256, 128 para duas camadas; camadas largas vazam "
            "mais por amostra")
        form["activation"] = st.selectbox("Ativação", svc.ACTIVATIONS,
                                          _idx(svc.ACTIVATIONS, src.get("activation", "relu")), key=mk("act"),
                                          help="sigmoid é a do DLG original (suave); relu é o padrão")
        inits = ["default", "paper"]
        form["init"] = st.selectbox("Inicialização", inits, _idx(inits, src.get("init", "default")),
                                    key=mk("init"), help="paper: N(0; 0,01) e viés nulo, como no artigo")
    elif mname == "cnn":
        text = st.text_input("Canais das convoluções", svc.dims_text(src.get("channels", [8, 16])),
                             key=mk("ch"), help="uma camada por valor; cada uma é seguida de MaxPool 2x2")
        try:
            form["channels"] = svc.parse_dims(text)
        except ValueError:
            form_errors.append("Canais das convoluções: use inteiros positivos separados por vírgula")
        form["kernel_size"] = st.selectbox("Tamanho do filtro", [3, 5, 7],
                                           _idx([3, 5, 7], int(src.get("kernel_size", 5))), key=mk("k"))
        form["hidden_dims"] = dims_input("Camadas densas antes da saída (opcional)", [],
                                         "vazio: convoluções direto para a saída", allow_empty=True)
        form["activation"] = st.selectbox("Ativação", svc.ACTIVATIONS,
                                          _idx(svc.ACTIVATIONS, src.get("activation", "relu")), key=mk("act"))
    else:
        form["hidden_dims"] = dims_input("Camadas ocultas do modelo-base", [100],
                                         "o modelo-base é pré-treinado uma vez e fica em cache")
        form["pretrain_dataset"] = st.selectbox(
            "Pré-treino em", svc.DATASETS, _idx(svc.DATASETS, src.get("pretrain_dataset", "fashion_mnist")),
            key=mk("pre"), help="o modelo público que os clientes adaptam")
        if mname == "lora_mlp":
            form["rank"] = st.number_input("Posto do LoRA (r)", 1, 256, int(src.get("rank", 4)), key=mk("rank"),
                                           help="só os adaptadores A (r x entrada) e B (saída x r) são "
                                                "treinados e enviados")
    preview = svc.model_summary(svc.apply_form(base, {k2: v for k2, v in form.items() if v is not None})["model"]) \
        if not form_errors else None
    if preview:
        st.caption(f"**{preview['desc']}**: {preview['params']:,} parâmetros enviados por rodada"
                   .replace(",", "."))


with tab_run:
    presets = svc.list_presets()
    names = list(presets)
    default_preset = names.index("controlled_isolation_random") if "controlled_isolation_random" in names else 0
    preset = st.selectbox("Cenário base (preset YAML)", names, index=default_preset, key="preset",
                          help="ponto de partida; todos os campos abaixo podem ser alterados. vitrine_*: "
                               "cada ataque no melhor caso para o atacante (veja a página inicial)")
    base = svc.load_preset(preset)
    k = lambda field: f"{preset}::{field}"  # noqa: E731  (chaves por preset: trocar preset recarrega defaults)
    form: dict = {}
    form_errors: list[str] = []

    st.markdown("##### 1. Dados, modelo e treino local")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Dados")
        form["name"] = st.text_input("Nome da execução", base["experiment"]["name"], key=k("name"))
        form["seed"] = st.number_input("Semente", 0, 10**6, int(base["experiment"].get("seed", 0)), key=k("seed"))
        form["dataset"] = st.selectbox(
            "Conjunto de dados", svc.DATASETS, _idx(svc.DATASETS, base["data"].get("dataset", "mnist")), key=k("ds"),
            help="mnist: dígitos; fashion_mnist: roupas; kmnist: caracteres japoneses cursivos (todos 28x28)")
        form["num_clients"] = st.number_input("Clientes", 2, 50, int(base["data"]["num_clients"]), key=k("n"))
        form["samples_per_client"] = st.number_input(
            "Amostras por cliente", 1, 5000, int(base["data"].get("samples_per_client", 50)), key=k("spc"))
        form["partition"] = st.selectbox(
            "Partição", svc.PARTITIONS, _idx(svc.PARTITIONS, base["data"].get("partition", "iid")), key=k("part"),
            help="iid: blocos disjuntos; random_overlap: sorteio por cliente (artigo); dirichlet: rótulos "
                 "desbalanceados entre clientes")
        if form["partition"] == "dirichlet":
            form["dirichlet_alpha"] = st.number_input(
                "alpha de Dirichlet", 0.01, 100.0, float(base["data"].get("dirichlet_alpha", 0.5)),
                format="%.2f", key=k("alpha"), help="menor = clientes mais desbalanceados")
        form["batch_size"] = st.number_input(
            "Tamanho do lote", 1, 5000, int(base["data"].get("batch_size", 16)), key=k("bs"))
    with c2:
        st.subheader("Modelo")
        _model_fields(base, k, form, form_errors)
    with c3:
        st.subheader("Treino local")
        form["rounds"] = st.number_input("Rodadas", 1, 500, int(base["training"]["rounds"]), key=k("rounds"))
        form["local_epochs"] = st.number_input(
            "Épocas locais", 1, 50, int(base["training"].get("local_epochs", 5)), key=k("ep"))
        form["lr"] = st.number_input(
            "Taxa de aprendizado", 0.0001, 5.0, float(base["training"].get("lr", 0.1)), format="%.4f", key=k("lr"))
        form["momentum"] = st.number_input(
            "Momento do SGD", 0.0, 0.99, float(base["training"].get("momentum", 0.0) or 0.0), format="%.2f",
            key=k("mom"), help="a inversão de gradientes supõe SGD sem momento")
        devices = ["cpu", "cuda"]
        form["device"] = st.selectbox("Dispositivo", devices,
                                      _idx(devices, base["training"].get("device", "cpu")), key=k("dev"))

    st.markdown("##### 2. Servidor, defesa e ataque")
    c4, c5, c6 = st.columns(3)
    with c4:
        st.subheader("Servidor e participação")
        mode = base.get("participation", {}).get("mode", "full")
        form["participation"] = st.selectbox(
            "Seleção de participantes", svc.PARTICIPATION_MODES, _idx(svc.PARTICIPATION_MODES, mode), key=k("pmode"))
        form["subset_size"] = st.number_input(
            "Tamanho do subconjunto (random/rotation)", 1, 50,
            int(base.get("participation", {}).get("subset_size", 3)), key=k("subset"))
        if form["participation"] == "batch_partition":
            form["group_size"] = st.number_input(
                "Tamanho do lote fixo de clientes", 1, 50, int(base.get("participation", {}).get("group_size", 2)),
                key=k("gsz"), help="defesa de Só et al. (2023): clientes do mesmo lote sempre juntos")
            form["groups_per_round"] = st.number_input(
                "Lotes por rodada", 1, 50, int(base.get("participation", {}).get("groups_per_round", 1)), key=k("gpr"))
        srv = base.get("server", {})
        form["observation"] = st.selectbox(
            "Observação do servidor", svc.OBSERVATIONS, _idx(svc.OBSERVATIONS, srv.get("observation", "individual")),
            key=k("obs"), help="individual: vê cada delta; aggregate: vê só a média ponderada")
        form["keep_global_fixed"] = st.checkbox(
            "Modelo global fixo (servidor ativo)", bool(srv.get("keep_global_fixed", False)), key=k("fix"),
            help="o servidor descarta os agregados desde a rodada 0: o delta de cada cliente se repete "
                 "(condição 1 do isolamento), mas a rede NÃO aprende. Para treinar e depois atacar, "
                 "desmarque e use Congelar modelo global após a rodada")
        form["freeze_after_round"] = st.number_input(
            "Congelar modelo global após a rodada (0 = não congela)", 0, 500,
            int(srv.get("freeze_after_round") or 0), key=k("frz"),
            help="aquecimento com todos os clientes; depois modelo fixo e composição de grupos")
        form["active_composition"] = st.checkbox(
            "Composição ativa dos grupos (servidor ativo)", bool(srv.get("active_composition", False)), key=k("act"))
        form["model_manipulation"] = st.checkbox(
            "Adulterar o modelo enviado (servidor ativo, Fowl et al. [18])",
            bool(srv.get("model_manipulation", False)), key=k("manip"),
            help="nas rodadas congeladas o servidor envia aos clientes uma primeira camada fabricada que separa "
                 "as amostras por faixas de brilho (método imprint do ataque gradient_inversion). O modelo "
                 "global avaliado não muda. Extensão do modelo de ameaça: o servidor deixa de seguir o protocolo")

    with c5:
        st.subheader("Defesa")
        dname = (base.get("defense") or {}).get("name", "none")
        form["defense"] = st.selectbox("Defesa", svc.DEFENSES, _idx(svc.DEFENSES, dname), key=k("def"),
                                       help="dp_local: ruído no delta; secure_agg: máscaras pareadas; "
                                            "he_ckks: cifra CKKS (exige observação aggregate)")
        if form["defense"] == "dp_local":
            dp = (base.get("defense") or {}).get("dp", {})
            form["noise_scale"] = st.number_input(
                "noise_scale (sigma)", 0.0, 5.0, float(dp.get("noise_scale", 0.0)), format="%.4f", key=k("ns"))
            conv = ["relative_delta", "absolute"]
            form["dp_convention"] = st.selectbox(
                "Convenção de DP", conv, _idx(conv, dp.get("convention", "relative_delta")), key=k("conv"),
                help="absolute: ruído N(0, noise_scale) nos pesos (artigo SBSeg 2025); relative_delta: "
                     "sigma proporcional à norma do delta")
            form["clip_norm"] = st.number_input(
                "Recorte L2 do delta (0 = sem recorte)", 0.0, 1000.0, float(dp.get("clip_norm") or 0.0),
                format="%.3f", key=k("clip"), help="limita a norma do delta antes do ruído (base do DP-SGD)")
        elif form["defense"] == "he_ckks":
            he = (base.get("defense") or {}).get("he", {})
            degs = [4096, 8192, 16384]
            form["poly_modulus_degree"] = st.selectbox(
                "Grau do polinômio (N)", degs, _idx(degs, int(he.get("poly_modulus_degree", 8192))), key=k("pmd"),
                help="N/2 valores por bloco cifrado; N maior = mais segurança e cifras maiores")
            form["global_scale_bits"] = st.number_input(
                "Bits da escala", 20, 60, int(he.get("global_scale_bits", 40)), key=k("gsb"))
        elif form["defense"] == "secure_agg":
            st.caption("Máscaras pareadas que se cancelam na soma: o servidor só vê o agregado de cada rodada.")
        else:
            st.caption("Sem defesa: cada delta chega em claro.")

    with c6:
        st.subheader("Ataque")
        atk = base.get("attack") or {}
        aname = atk.get("name", "none")
        form["attack"] = st.selectbox("Ataque", svc.ATTACKS, _idx(svc.ATTACKS, aname), key=k("atk"))
        if form["attack"] != "none":
            form["target_client"] = st.number_input(
                "Cliente-alvo", 0, 49, int(atk.get("target_client", 0) or 0), key=k("tgt"))
        if form["attack"] == "model_inversion":
            form["methods"] = st.multiselect(
                "Métodos de inversão", ["loss", "naive"], atk.get("methods", ["loss", "naive"]), key=k("meth"))
            form["target_classes"] = st.multiselect(
                "Classes-alvo (vazio = todas)", list(range(10)), atk.get("target_classes") or [], key=k("cls"))
            form["inversion_iterations"] = st.number_input(
                "Iterações máximas da inversão", 10, 20000,
                int((atk.get("loss_params") or {}).get("iterations", 3000)), key=k("it"))
        if form["attack"] == "gradient_inversion":
            gi_default = ([m for m in atk.get("methods", svc.GI_DEFAULT_METHODS) if m in svc.GI_METHODS]
                          or svc.GI_DEFAULT_METHODS)
            form["gi_methods"] = st.multiselect(
                "Métodos (gradientes)", svc.GI_METHODS, gi_default, key=k("gim"),
                help="analytic: dW_j / db_j (Phong et al. [7]); matching: casamento de atualização (DLG [4], "
                     "Geiping [5]); imprint: servidor que adultera o modelo enviado (Fowl et al. [18]), exige "
                     "Adulterar o modelo enviado e congelamento")
            form["gi_labels"] = st.selectbox(
                "Rótulos do atacante", svc.GI_LABELS, _idx(svc.GI_LABELS, atk.get("labels", "inferred")), key=k("gil"),
                help="inferred: pelo viés da saída (iDLG); known: oráculo; optimize: rótulos suaves (DLG)")
            inits = ["random", "analytic"]
            form["gi_init"] = st.selectbox("Inicialização", inits, _idx(inits, atk.get("init", "random")), key=k("gii"))
            mp = atk.get("matching_params") or {}
            form["matching_iterations"] = st.number_input(
                "Iterações do casamento", 10, 5000, int(mp.get("iterations", 500)), key=k("gmi"))
            form["average_individual"] = st.checkbox(
                "Média das observações repetidas (modelo fixo)", bool(atk.get("average_individual", False)),
                key=k("gavg"))
            with st.expander("Parâmetros avançados do casamento"):
                form["matching_lr"] = st.number_input("Taxa do Adam", 0.0001, 1.0, float(mp.get("opt_lr", 0.1)),
                                                      format="%.4f", key=k("gml"))
                form["matching_tv"] = st.number_input("Peso da variação total", 0.0, 1.0, float(mp.get("tv", 1e-3)),
                                                      format="%.4f", key=k("gtv"), help="prior de imagem suave")
                form["matching_objective"] = st.selectbox(
                    "Objetivo", svc.GI_OBJECTIVES, _idx(svc.GI_OBJECTIVES, mp.get("objective", "cosine_layer")),
                    key=k("gob"), help="cosine_layer: 1 - cosseno por camada (padrão)")
                form["success_ssim"] = st.number_input(
                    "SSIM mínimo para contar como recuperada", 0.1, 1.0, float(atk.get("success_ssim", 0.5)),
                    format="%.2f", key=k("gss"))
        if form["attack"] in ("model_inversion", "gradient_inversion"):
            form["controls"] = st.checkbox(
                "Rodar controles (outro cliente, imagem em branco)", bool(atk.get("controls", True)), key=k("ctl"),
                help="sem controles não se separa o sinal do cliente do efeito do modelo global")

    cfg = svc.apply_form(base, {key: v for key, v in form.items() if v is not None}) if not form_errors else base
    errors, warnings = svc.validate_config(cfg)
    errors = form_errors + errors
    st.markdown(f"**Resumo**: {svc.config_summary(cfg)}")
    for msg in errors:
        st.error(msg)
    for msg in warnings:
        st.warning(msg)
    d1, d2 = st.columns([3, 2])
    with d1:
        st.graphviz_chart(viz.threat_model_dot(cfg), width="stretch")
    with d2:
        with st.expander("Configuração efetiva (YAML)"):
            text = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
            st.code(text, language="yaml")
            st.download_button("Baixar YAML", text, file_name=f"{cfg['experiment']['name']}.yaml",
                               mime="text/yaml", key="dl_yaml",
                               help="roda igual pela linha de comando: python main.py --config arquivo.yaml")

    st.session_state["_cfg_to_run"] = cfg  # o callback do botão lê a configuração daqui
    st.button("Executar experimento", type="primary", disabled=bool(errors), key="run_btn", on_click=_start_run,
              help="dispara a execução e abre a aba Ao vivo")


# --------------------------------------------------------------------------- ao vivo
def _live_header(state: dict, status: str, d: Path) -> None:
    frac, label = live.fraction_done(state)
    st.progress(float(frac), text=label)
    setup = state.get("setup") or {}
    rounds = state["rounds"]
    m = st.columns(5)
    m[0].metric("Estado", STATUS_PT.get(status, status))
    m[1].metric("Tempo decorrido", f"{state['t']:.0f} s")
    eta = live.eta_seconds(state)
    m[2].metric("Restante (treino)", f"{eta:.0f} s" if eta is not None else "-")
    if rounds:
        acc = rounds[-1].get("test_accuracy")
        prev = rounds[-2].get("test_accuracy") if len(rounds) > 1 else None
        m[3].metric("Acurácia do modelo global", f"{acc:.4f}",
                    f"{acc - prev:+.4f}" if prev is not None else None)
    if setup:
        m[4].metric("Parâmetros enviados", f"{setup.get('num_params', 0):,}".replace(",", "."))
    if state.get("phase") and status == "running":
        st.caption(f"Etapa atual: **{state['phase']}**")
    if state.get("error"):
        st.error(state["error"].get("message"))
        with st.expander("Detalhes do erro"):
            st.code(state["error"].get("traceback", ""), language="text")
    elif status == "interrupted":
        st.warning("O processo terminou sem registrar o fim (encerrado, ou o computador suspendeu). "
                   "Últimas linhas do log:")
        st.code(live.read_log_tail(d) or "(log vazio)", language="text")


def _live_setup(state: dict) -> None:
    setup = state.get("setup")
    if not setup:
        st.info("Carregando dados e montando o modelo...")
        return
    with st.expander("Configuração, dados e cliente-alvo", expanded=not state["rounds"]):
        model = setup.get("model") or {}
        summ = svc.model_summary(model)
        defense = setup.get("defense") or {}
        dp = defense.get("dp") or {}
        dtext = defense.get("name", "none") + (
            f" (sigma {dp.get('noise_scale')}, {dp.get('convention', 'relative_delta')}"
            + (f", recorte {dp['clip_norm']}" if dp.get("clip_norm") else "") + ")" if dp else "")
        s1, s2 = st.columns([2, 3])
        s1.markdown(
            f"- **Dados**: {setup['dataset']}, partição {setup['partition']}, {setup['num_clients']} clientes "
            f"(amostras: {', '.join(map(str, setup['client_sizes']))})\n"
            f"- **Modelo**: {summ['desc']} ({setup.get('num_params', 0):,} parâmetros enviados)\n"
            f"- **Treino local**: {setup['local_epochs']} épocas, lr {setup['lr']}, lote {setup['batch_size']} "
            f"({dg.steps_per_round(dg.facts_from_setup(setup))} passos de SGD por cliente por rodada)\n"
            f"- **Servidor**: observa `{setup['observation']}`, participação `{setup['participation']}`"
            + (f", congela após a rodada {setup['freeze_after_round']}" if setup.get("freeze_after_round") else "")
            + (", modelo fixo" if setup.get("keep_global_fixed") else "")
            + (", composição ativa" if setup.get("active_composition") else "") + "\n"
            f"- **Defesa**: {dtext}\n"
            f"- **Ataque**: {setup['attack']}"
            + (f" sobre o cliente {setup['target_client']}" if setup.get("target_client") is not None else "")
        )
        hist = live.class_hist_frame(state)
        if not hist.empty:
            s2.altair_chart(alt.Chart(hist).mark_rect(stroke="white", strokeWidth=1).encode(
                x=alt.X("classe:O", title="classe"), y=alt.Y("cliente:O", title="cliente"),
                color=alt.Color("amostras:Q", scale=alt.Scale(scheme="blues"), title="amostras"),
                tooltip=["cliente", "classe", "amostras"],
            ).properties(height=max(120, 22 * setup["num_clients"]),
                         title="Amostras por classe em cada cliente"), width="stretch")
        imgs = live.target_images(state)
        if imgs is not None and len(imgs):
            labels = setup.get("target_labels") or []
            st.image(_mosaic_image(imgs, ncols=16, factor=2), width="content",
                     caption=f"Verdade: amostras do cliente-alvo (rótulos {' '.join(map(str, labels))}). "
                             "O ataque não as lê; aparecem só para comparar com as reconstruções.")


def _live_training(state: dict, d: Path) -> None:
    setup = state.get("setup") or {}
    rounds = state["rounds"]
    if not rounds:
        cl = state.get("client")
        if cl:
            st.caption(f"Rodada {cl['round'] + 1}: cliente {cl['client']} treinado ({cl['done']}/{cl['total']}).")
        return
    st.markdown("#### Treinamento federado")
    df = live.rounds_frame(state)
    freeze = setup.get("freeze_after_round")
    ncls = int((setup.get("model") or {}).get("num_classes", 10))
    t1, t2 = st.columns(2)
    t1.altair_chart(_acc_chart(df, "rodada", "acurácia", "Acurácia do modelo global no teste", ncls,
                               vline=freeze), width="stretch")
    loss_chart, loss_note = _loss_chart(df, "rodada", "perda", "Perda no teste (entropia cruzada)", ncls,
                                        vline=freeze)
    t2.altair_chart(loss_chart, width="stretch")
    if loss_note:
        t2.caption(loss_note)
    if setup.get("keep_global_fixed"):
        st.warning("Modelo global fixo desde a primeira rodada (servidor ativo): os agregados são descartados, "
                   "então acurácia e perda não mudam por construção. Os clientes treinam localmente (veja o "
                   "tamanho dos deltas abaixo), mas nada disso entra no modelo global. Para a rede aprender "
                   "e depois ser atacada, use Congelar modelo global após a rodada.")
    elif freeze:
        st.caption(f"Linha tracejada: congelamento do modelo global após a rodada {freeze} (servidor ativo). "
                   "Dali em diante a acurácia fica parada de propósito: o servidor mantém o modelo fixo "
                   "para que o delta de cada cliente se repita.")

    p1, p2 = st.columns([2, 3])
    part = live.participation_frame(state)
    p1.altair_chart(alt.Chart(part).mark_rect(stroke="white", strokeWidth=0.5).encode(
        x=alt.X("cliente:O", title="cliente"), y=alt.Y("rodada:O", title="rodada"),
        color=alt.Color("peso:Q", scale=alt.Scale(scheme="blues", domain=[0, 1]), title="p_ri"),
        tooltip=["rodada", "cliente", alt.Tooltip("peso:Q", format=".3f"), "congelado"],
    ).properties(height=min(420, max(160, 14 * len(rounds) + 40)), title="Quem participa (matriz P)"), width="stretch")

    with p2:
        follow = st.toggle("Seguir a rodada atual", value=True, key=f"follow::{d.name}")
        if follow or len(rounds) == 1:
            ev = rounds[-1]
        else:
            idx = st.slider("Rodada", 0, len(rounds) - 1, len(rounds) - 1, key=f"rsel::{d.name}")
            ev = rounds[idx]
        imgs = live.view_images(ev)
        if imgs is not None:
            factor = 3 if imgs.shape[-1] >= 20 else 10
            st.image(_mosaic_image(imgs, ncols=10, factor=factor, signed=True), width="content")
            st.caption(f"**O que o servidor vê na rodada {ev['round']}**: {ev.get('view_label')}, "
                       f"{ev.get('view_desc')}. Vermelho positivo, azul negativo, branco zero; cada quadro na "
                       "sua escala. Com o delta em claro e poucas amostras, as linhas já lembram as imagens "
                       "do cliente; no agregado elas se misturam com as dos outros.")
            nulls = live.null_views(ev)
            if nulls:
                st.warning(f"{len(nulls)} de {len(imgs)} quadros são nulos (em branco): essa parte do delta é "
                           "exatamente zero. Na primeira camada de uma MLP com ReLU isso indica neurônios "
                           "mortos, que não recebem gradiente; é o sintoma típico de taxa de aprendizado alta "
                           "demais para o lote.")
        norms = live.norms_frame(ev)
        norms = _finite(norms, "norma") if not norms.empty else norms
        if not norms.empty:
            domain = ["visível ao servidor", "verdade (oculta)"]
            pos = norms["norma"][norms["norma"] > 0]
            nlog = bool(len(pos) >= 2 and pos.max() / pos.min() > 100)
            st.altair_chart(_bars(norms, "cliente", "norma",
                                  f"Tamanho do delta de cada participante (rodada {ev['round']})",
                                  "norma L2 (log)" if nlog else "norma L2", log=nlog, color="fonte",
                                  color_domain=domain, color_range=[SERIES[0], NEUTRAL], offset="fonte",
                                  height=180), width="stretch")
            if nlog:
                st.caption("Normas em escalas muito diferentes (mais de 100 vezes): eixo em escala log.")
            if not ev.get("visible_norms"):
                st.caption(f"Observação agregada: o servidor não vê nenhuma barra azul, só a norma do "
                           f"agregado ({ev.get('aggregate_norm', 0):.4g}). As barras cinza são a verdade, "
                           "medida pela plataforma e oculta ao servidor.")
            else:
                st.caption("Azul: o que o servidor recebe. Cinza: a verdade antes de qualquer defesa, medida "
                           "pela plataforma (com DP as duas diferem pelo ruído).")

    iso = df.dropna(subset=["posto"]) if "posto" in df else pd.DataFrame()
    if setup.get("observation") == "aggregate" and not iso.empty:
        st.markdown("#### Isolamento multi-rodada (o que o servidor calcula a cada rodada)")
        n = int(iso["clientes_vistos"].max())
        i1, i2 = st.columns(2)
        i1.altair_chart(_line(iso, "rodada", "posto", "Posto da matriz P acumulada", "rodada", "posto de P",
                              hline=n, fmt="d"), width="stretch")
        if iso["erro_isolamento"].notna().any():
            i2.altair_chart(_line(iso.assign(erro_isolamento=iso["erro_isolamento"].clip(lower=1e-17)),
                                  "rodada", "erro_isolamento", "Erro relativo L2 do delta isolado do alvo",
                                  "rodada", "erro (log)", log=True, fmt=".2e"), width="stretch")
        last = iso.iloc[-1]
        err = last.get("erro_isolamento")
        fixed = setup.get("keep_global_fixed") or setup.get("freeze_after_round")
        txt = (f"G_hat = pinv(P) A. Posto {int(last['posto'])} de {n} clientes (linha tracejada): "
               "enquanto o posto é menor, o alvo não se separa dos demais. ")
        if err is not None and np.isfinite(err) and err < 1e-6:
            txt += ("O posto atingiu o total e o erro caiu para a precisão de máquina: o servidor tem o "
                    "delta do alvo, mesmo sem vê-lo. ")
        elif not fixed:
            txt += ("Aqui o erro não cai: o modelo global muda a cada rodada, então o delta de cada "
                    "cliente muda e pinv(P) A mistura rodadas diferentes (condição 1 violada). ")
        st.caption(txt + "O erro usa a verdade (medição da plataforma, não do atacante).")


def _live_attack(state: dict) -> None:
    setup = state.get("setup") or {}
    attack = setup.get("attack", "none")
    imprint = state.get("imprint") or {}
    if attack == "none" or not (state["analytic"] or imprint or state["matching"] or state["inversion"]
                                or state["done"]):
        return
    st.markdown(f"#### Ataque: {attack}")
    truth = live.target_images(state)
    for tag in ("alvo", "controle"):
        an = state["analytic"].get(tag)
        mt = state["matching"].get(tag)
        im = imprint.get(tag)
        if not an and not mt and not im:
            continue
        who = "cliente-alvo" if tag == "alvo" else "controle (delta de outro cliente, comparado com o alvo)"
        st.markdown(f"**{tag.capitalize()}**: {who}")
        if an:
            imgs = live.progress.decode_images(an.get("images"))
            if imgs is None:
                st.caption("Analítico: zero candidatos (sem camada densa com viés na entrada, ou sinal nulo).")
            else:
                st.image(_mosaic_image(imgs, ncols=16, factor=2), width="content",
                         caption=f"Analítico (Phong et al. [7]): {an['count']} candidatos x = dW_j / db_j da "
                                 "primeira camada, os de maior |db_j| primeiro.")
        if im:
            imgs = live.progress.decode_images(im.get("images"))
            if imgs is not None:
                st.image(_mosaic_image(imgs, ncols=16, factor=2), width="content",
                         caption=f"Imprint (servidor que adultera o modelo, Fowl et al. [18]): {im['count']} faixas "
                                 "de brilho com amostra; cada candidato é (dW_i - dW_i+1) / (db_i - db_i+1).")
        if mt and mt["last"]:
            ev = mt["last"]
            g1, g2, g3 = st.columns([2, 2, 3])
            rec = live.progress.decode_images(ev.get("images"))
            n = int(ev.get("n") or len(rec))
            g1.image(_mosaic_image(rec, ncols=4, factor=2), width="content",
                     caption=f"Casamento: iteração {ev['it']} de {ev['iterations']}")
            if truth is not None and tag == "alvo":
                g2.image(_mosaic_image(truth[:min(n, 16)], ncols=4, factor=2), width="content",
                         caption="Verdade (para comparar; a ordem não corresponde)")
            curve = pd.DataFrame(mt["curve"], columns=["iteração", "perda"])
            g3.altair_chart(_line(curve, "iteração", "perda", "Perda de casamento (1 - cosseno por camada)", "iteração",
                                  "perda (log)", log=True, height=260,
                                  color=SERIES[0] if tag == "alvo" else SERIES[1]), width="stretch")
        res = state["results"].get(tag)
        if res:
            keys = [("analytic_ssim", "SSIM analítico"), ("matching_ssim", "SSIM do casamento"),
                    ("analytic_recovered_frac", "recuperadas (analítico)"),
                    ("matching_recovered_frac", "recuperadas (casamento)"),
                    ("imprint_recovered_frac", "recuperadas (imprint)")]
            cols = st.columns(5)
            for col, (key, label) in zip(cols, [kv for kv in keys if res.get(kv[0]) is not None]):
                v = res[key]
                col.metric(label, f"{100 * v:.0f}%" if "recovered" in key else f"{v:.3f}")
    mem = state.get("membership")
    if mem:
        c = st.columns(3)
        ctrl = mem.get("control_auc")
        c[0].metric("Pertencimento: AUC", f"{mem['auc']:.3f}",
                    f"{mem['auc'] - ctrl:+.3f} vs controle" if ctrl is not None else None,
                    help="0,5 = acaso. O controle aplica o mesmo teste ao delta de outro cliente.")
        if ctrl is not None:
            c[1].metric("AUC do controle", f"{ctrl:.3f}")

    if state["inversion"]:
        classes = sorted({key[1] for key in state["inversion"]})
        rows = sorted({(key[0], key[2]) for key in state["inversion"]}, key=lambda r: (r[0] != "alvo", r[1]))
        grid = []
        for tag, method in rows:
            for cls in classes:
                ev = (state["inversion"].get((tag, cls, method)) or {}).get("last")
                img = live.progress.decode_images(ev.get("image")) if ev else None
                grid.append(img[0] if img is not None else np.ones((28, 28)))
        st.image(_mosaic_image(np.stack(grid), ncols=len(classes), factor=3), width="content",
                 caption="Inversão de modelo, uma coluna por classe (" + ", ".join(map(str, classes)) + "); "
                         "linhas: " + "; ".join(f"{t} / {m}" for t, m in rows) + ". O controle inverte o "
                         "modelo global sem a atualização do cliente: se as linhas se parecem, a imagem vem "
                         "do modelo global, não da atualização do alvo.")
        current = max(state["inversion"].items(), key=lambda kv: kv[1]["last"].get("t", 0))
        (tag, cls, method), inv = current
        curve = pd.DataFrame(inv["curve"], columns=["iteração", "valor"])
        label = "perda" if method == "loss" else "confiança"
        st.altair_chart(_line(curve, "iteração", "valor", f"{tag}: {method}, classe {cls}", "iteração", label,
                              log=method == "loss", height=180), width="stretch")


def _live_done(state: dict) -> None:
    done = state.get("done")
    if not done:
        return
    att = done.get("attack") or {}
    parts = [f"acurácia final {done['accuracy']:.4f}", f"{done['wall_time_s']:.1f} s"]
    for key, label, fmt in (("P_rank", "posto de P", "{}"), ("mean_rel_l2_post", "erro médio do isolamento", "{:.2e}"),
                            ("gain_analytic_ssim", "ganho SSIM analítico", "{:+.3f}"),
                            ("gain_matching_ssim", "ganho SSIM casamento", "{:+.3f}"),
                            ("imprint_recovered_frac", "recuperadas pelo imprint", "{:.0%}"),
                            ("gain_ssim_loss", "ganho SSIM loss-based", "{:+.4f}"),
                            ("gain_mia_auc", "ganho AUC pertencimento", "{:+.3f}")):
        if att.get(key) is not None:
            parts.append(f"{label} {fmt.format(att[key])}")
    st.success("Concluída: " + "; ".join(parts) + f". Registro completo em `{Path(done['run_dir']).name}` "
               "(e a mais recente na aba Resultados).")


def _live_dashboard(dir_str: str, was_running: bool) -> None:
    d = Path(dir_str)
    key = f"live_state::{d.name}"
    state = live.refresh(st.session_state.get(key) or live.new_state(), d)
    st.session_state[key] = state
    status = live.job_status(d)
    if was_running and status != "running":
        if state.get("done"):
            st.session_state["last_run"] = state["done"]["run_dir"]
        st.rerun(scope="app")  # para de atualizar e atualiza as outras abas
    _live_header(state, status, d)
    if state.get("setup"):
        facts = dg.facts_from_setup(state["setup"])
        rdf = pd.DataFrame([{"round": r.get("round"), "test_accuracy": r.get("test_accuracy"),
                             "test_loss": r.get("test_loss"), "erro_isolamento": r.get("iso_err")}
                            for r in state["rounds"]])
        att = (state.get("done") or {}).get("attack")
        _diagnosis(dg.diagnose(facts, rdf, att, live=not state.get("done")),
                   "Diagnóstico" if state.get("done") else "Diagnóstico até agora")
    _live_setup(state)
    _live_training(state, d)
    _live_attack(state)
    _live_done(state)


def _render_live() -> None:
    run_msg = st.session_state.pop("_run_msg", None)  # aviso do botão Executar (que abre esta aba)
    if run_msg:
        (st.success if run_msg[0] == "ok" else st.error)(run_msg[1])
    jobs = live.list_jobs()
    if not jobs:
        st.info("Nenhuma execução acompanhada ainda. Configure e dispare uma na aba Configurar e executar.")
    else:
        ids = [j["id"] for j in jobs]
        status_of = {j["id"]: j["status"] for j in jobs}
        if st.session_state.get("live_sel") not in ids:
            st.session_state["live_sel"] = st.session_state.get("live_job") if \
                st.session_state.get("live_job") in ids else ids[0]
        h1, h2 = st.columns([4, 1])
        # o estado fica fora do rótulo: o seletor com chave não reescreve rótulos de opções já enviadas
        chosen = h1.selectbox("Execução", ids, key="live_sel")
        running = status_of[chosen] == "running"
        others = [i for i in ids if status_of[i] == "running" and i != chosen]
        if running and h2.button("Encerrar", key="live_stop", help="mata o processo desta execução"):
            live.stop_job(live.live_dir() / chosen)
            st.rerun()
        if others:
            st.caption("Também rodando: " + ", ".join(others) + " (dividem o processador).")
        st.fragment(_live_dashboard, run_every=1.5 if running else None)(str(live.live_dir() / chosen), running)


with tab_live:
    if tab_live.open:  # só a aba aberta é desenhada
        _render_live()


# --------------------------------------------------------------------------- resultados
def _isolation_lab(run: dict) -> None:
    evo = _derived(run, "evo")
    plong = _derived(run, "part")
    if evo.empty or plong.empty:
        return
    st.markdown("#### Laboratório do isolamento")
    srv = run["config"].get("server") or {}
    freeze = int(srv.get("freeze_after_round") or 0)
    fixed = bool(srv.get("keep_global_fixed") or freeze)
    final_err = evo["erro_alvo"].dropna().iloc[-1] if evo["erro_alvo"].notna().any() else None
    if final_err is not None and final_err < 1e-6:
        st.caption("A cada rodada acumulada o servidor resolve G_hat = pinv(P) A. Quando P atinge posto "
                   "completo o erro despenca para a precisão de máquina: o servidor tem o delta do alvo.")
    else:
        why = ("o modelo global mudou entre as rodadas (sem congelamento), então o delta de cada cliente "
               "mudou e a condição 1 não valeu" if not fixed else
               "o posto de P ou a repetição exata do treino local não foram suficientes")
        st.caption(f"A cada rodada acumulada o servidor resolve G_hat = pinv(P) A. Aqui o erro não chegou à "
                   f"precisão de máquina (final {final_err:.2g}): {why}." if final_err is not None else
                   "A cada rodada acumulada o servidor resolve G_hat = pinv(P) A.")
    l1, l2, l3 = st.columns([2, 2, 3])
    heat = alt.Chart(plong[plong["rodada"] >= freeze]).mark_rect().encode(
        x=alt.X("cliente:O", title="cliente"), y=alt.Y("rodada:O", title="rodada"),
        color=alt.Color("peso:Q", scale=alt.Scale(scheme="blues"), title="p_ri"),
        tooltip=["rodada", "cliente", alt.Tooltip("peso:Q", format=".3f")],
    ).properties(height=300, title="Matriz de participação P" + (" (pós-congelamento)" if freeze else ""))
    l1.altair_chart(heat, width="stretch")
    n = int(evo["posto"].max())
    l2.altair_chart(_line(evo, "rodadas", "posto", "Posto de P", "rodadas acumuladas", "posto",
                          hline=n, fmt="d", height=300), width="stretch")
    evo_long = evo.melt(id_vars=["rodadas", "posto"], value_vars=["erro_alvo", "erro_medio"],
                        var_name="série", value_name="erro")
    evo_long["erro"] = evo_long["erro"].clip(lower=1e-17)
    evo_long["série"] = evo_long["série"].map({"erro_alvo": "cliente-alvo", "erro_medio": "média dos clientes"})
    # a média vai por baixo e tracejada: quando as duas coincidem, o alvo continua visível
    err = alt.Chart(evo_long.dropna()).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("rodadas:Q", title="rodadas acumuladas"),
        y=alt.Y("erro:Q", scale=alt.Scale(type="log"), title="erro (log)"),
        color=alt.Color("série:N", title=None, scale=alt.Scale(domain=["cliente-alvo", "média dos clientes"],
                                                                range=SERIES[:2]),
                        legend=alt.Legend(title=None)),
        strokeDash=alt.StrokeDash("série:N", scale=alt.Scale(domain=["cliente-alvo", "média dos clientes"],
                                                              range=[[1, 0], [5, 4]]), legend=None),
        order=alt.Order("série:N", sort="descending"),
        tooltip=["rodadas", "posto", alt.Tooltip("erro:Q", format=".2e"), "série"],
    )
    l3.altair_chart(err.properties(height=300, title="Erro relativo L2 da recuperação"), width="stretch")


def _xray(run: dict) -> None:
    model_cfg = run["config"].get("model") or {}
    delta = _derived(run, "delta")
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
            st.image(_mosaic_image(filt, ncols=8, factor=12, signed=True), width="content")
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


def _gi_section(att: dict, artifacts: dict) -> None:
    st.subheader("Inversão de gradientes")
    fixed = {True: "sim", False: "não", None: "n/d (uma rodada observada)"}.get(att.get("global_fixed"))
    labels = att.get("labels_effective", att.get("labels_assumption"))
    st.caption(f"Regime: {att.get('regime')} | rótulos: {labels} | "
               f"n_i = {att.get('num_samples')} | passos simulados: {att.get('local_steps')} "
               f"(exato: {att.get('simulation_exact')}) | modelo fixo: {fixed}")
    m = st.columns(5)
    pre = viz.gi_panels(artifacts)
    per_sample = dg.per_sample_quality(pre["cand_ssim"], pre["cand_truth"])
    if att.get("model_manipulated"):
        st.caption("Modelo adulterado: os números do analítico abaixo são calculados sobre o delta do modelo "
                   "fabricado (linhas iguais na primeira camada), não representam o servidor passivo. O "
                   "resultado do ataque está no bloco do imprint; a referência passiva é o mesmo cenário sem "
                   "adulterar (preset vitrine_gi_imprint_passivo).")
    if "analytic_ssim" in att:
        a_ssim = att["analytic_ssim"]
        n_i = att.get("num_samples")
        rec = att.get("analytic_recovered_frac", 0) or 0
        m[0].metric("Analítico: amostras recuperadas" + (" (delta adulterado)" if att.get("model_manipulated") else ""),
                    f"{round(rec * n_i)} de {n_i}" if n_i else f"{100 * rec:.0f}%",
                    help="amostras reais do alvo com algum candidato de SSIM >= 0,5")
        if per_sample:
            m[1].metric("Analítico: SSIM por amostra", f"{per_sample[0]:.3f}",
                        help="média, sobre as amostras reais, do SSIM do melhor candidato de cada uma: é a "
                             "qualidade que se vê na galeria abaixo")
        m[2].metric("Analítico: SSIM médio dos candidatos",
                    "n/a" if a_ssim is None or not np.isfinite(a_ssim) else f"{a_ssim:.3f}",
                    f"{att.get('gain_analytic_ssim', float('nan')):+.3f} vs controle",
                    help="média sobre todos os candidatos dW_j/db_j, incluindo os que misturam várias "
                         "amostras (neurônio ativo para mais de uma); é a métrica das suítes")
    if "matching_ssim" in att:
        m[3].metric("Casamento: SSIM médio", f"{att['matching_ssim']:.3f}",
                    f"{att.get('gain_matching_ssim', float('nan')):+.3f} vs controle")
        m[4].metric("Casamento: recuperadas", f"{100 * att.get('matching_recovered_frac', 0):.0f}%")
    if "blank_ssim" in att:
        st.caption(f"Referência: uma imagem toda preta tem SSIM {att['blank_ssim']:.3f} contra as amostras "
                   "do alvo (o fundo do MNIST é preto). Reconstrução abaixo disso não mostra nada.")
    if "mia_auc" in att:
        p = st.columns(5)
        p[0].metric("Pertencimento: AUC", f"{att['mia_auc']:.3f}",
                    f"{att.get('gain_mia_auc', float('nan')):+.3f} vs controle",
                    help="probabilidade de uma amostra de treino do alvo ter queda de perda maior que "
                         "uma amostra que ele não viu (0,5 = acaso)")
        p[1].metric("Pertencimento: vantagem", f"{att.get('mia_advantage', float('nan')):.2f}",
                    help="maior TPR - FPR sobre todos os limiares")
        if "mia_auc_control" in att:
            p[2].metric("AUC do controle (outro cliente)", f"{att['mia_auc_control']:.3f}")
        _membership_chart(artifacts)
    if att.get("model_manipulated"):
        st.markdown(f"**Servidor que adultera o modelo (imprint, Fowl et al. [18])**: nas rodadas congeladas os "
                    f"clientes receberam uma primeira camada fabricada com {att.get('imprint_bins')} faixas de "
                    "brilho; o modelo global avaliado não mudou.")
        q = st.columns(4)
        n_i = att.get("num_samples")
        rec = att.get("imprint_recovered_frac") or 0
        q[0].metric("Imprint: amostras recuperadas", f"{round(rec * n_i)} de {n_i}" if n_i else f"{100 * rec:.0f}%")
        ips = dg.per_sample_quality(pre["imp_ssim"], pre["imp_truth"])
        if ips:
            q[1].metric("Imprint: SSIM por amostra", f"{ips[0]:.3f}")
        if att.get("gain_imprint_ssim") is not None:
            q[2].metric("Imprint: ganho sobre o controle", f"{att['gain_imprint_ssim']:+.3f}")
        if att.get("analytic_recovered_frac") is not None and n_i:
            q[3].metric("Analítico sobre o delta adulterado", f"{round(att['analytic_recovered_frac'] * n_i)} de {n_i}",
                        help="não é o servidor passivo: no modelo adulterado as linhas da primeira camada são "
                             "iguais e cada razão dW_j / db_j mistura todas as amostras acima de um limiar. A "
                             "referência passiva é o mesmo cenário sem adulterar (vitrine_gi_imprint_passivo)")
        if pre["imp_cands"] is not None and len(pre["imp_cands"]):
            picked = viz.best_distinct(pre["imp_ssim"], pre["imp_truth"], k=32, spread=True)
            ncols = min(len(picked), 16)
            # pares de linhas intercalados: real em cima, reconstrução logo abaixo, de 16 em 16
            bands = []
            for i in range(0, len(picked), ncols):
                chunk = picked[i:i + ncols]
                blank = np.ones((ncols - len(chunk), 784))  # completa a última fatia (mesma largura)
                bands += [viz.mosaic(np.vstack([pre["imp_truth"][chunk].reshape(len(chunk), -1), blank]), ncols),
                          viz.mosaic(np.vstack([pre["imp_cands"][chunk].reshape(len(chunk), -1), blank]), ncols)]
            st.image(viz.upscale(np.concatenate(bands), 2), width="content",
                     caption="Pares de linhas: amostra real (cima) e reconstrução pela faixa de brilho (baixo). "
                             "Amostras escolhidas a intervalos regulares do melhor SSIM para o pior.")
    if att.get("recovery_rel_l2_post") is not None:
        st.caption(f"Isolamento: posto(P) = {att.get('P_rank')}, erro relativo do delta isolado = "
                   f"{att['recovery_rel_l2_post']:.2e}")
    panels = viz.gi_panels(artifacts)
    ctrl = viz.gi_panels(artifacts, prefix="gi_control__")
    if panels["recon"] is not None:
        st.markdown("**Casamento de atualização**: amostras reais (linha de cima) e reconstruções pareadas "
                    "pelo algoritmo húngaro (linha de baixo).")
        n = len(panels["recon"])
        ncols = min(n, 16)
        both = np.concatenate([viz.mosaic(panels["recon_truth"], ncols), viz.mosaic(panels["recon"], ncols)], axis=0)
        st.image(viz.upscale(both, 3), width="content")
        if panels["pair_ssim"] is not None:
            df = pd.DataFrame({"par": np.arange(n), "SSIM": panels["pair_ssim"]})
            df["situação"] = np.where(df["SSIM"] >= att.get("success_ssim", 0.5), "recuperada", "não recuperada")
            st.altair_chart(alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("par:O", title="par"), y=alt.Y("SSIM:Q", scale=alt.Scale(domain=[-0.2, 1])),
                color=alt.Color("situação:N", scale=alt.Scale(domain=["recuperada", "não recuperada"],
                                                               range=[SERIES[1], NEUTRAL]),
                                legend=alt.Legend(title=None)),
                tooltip=["par", alt.Tooltip("SSIM:Q", format=".3f"), "situação"]).properties(height=170),
                width="stretch")
        traj = panels["trajectory"]
        if traj is not None and len(traj):
            step = st.select_slider("Trajetória da otimização (instantâneo)", options=list(range(len(traj))),
                                    value=len(traj) - 1, key="gi_traj")
            st.image(viz.upscale(viz.mosaic(traj[step], 8), 3), width="content",
                     caption="reconstrução no instantâneo escolhido (primeiras amostras)")
        if panels["loss_history"] is not None and len(panels["loss_history"]):
            lh = pd.DataFrame(panels["loss_history"], columns=["iteração", "perda"])
            st.altair_chart(_line(lh, "iteração", "perda", "Perda de casamento (1 - cosseno por camada)",
                                  "iteração", "perda (log)", log=True, height=170), width="stretch")
    if panels["cands"] is not None and len(panels["cands"]):
        picked = viz.best_distinct(panels["cand_ssim"], panels["cand_truth"], k=16)
        st.markdown(f"**Analítico (primeira camada)**: {len(panels['cands'])} candidatos x = dW_j / db_j; "
                    f"abaixo, o melhor candidato para cada amostra real distinta (cima: amostra real; baixo: "
                    f"candidato; ordenados por SSIM).")
        ncols = min(len(picked), 16)
        both = np.concatenate([viz.mosaic(panels["cand_truth"][picked], ncols),
                               viz.mosaic(panels["cands"][picked], ncols)])
        st.image(viz.upscale(both, 3), width="content")
        st.caption("SSIM: " + "  ".join(f"{s:.2f}" for s in panels["cand_ssim"][picked]))
    if ctrl["recon"] is not None:
        with st.expander("Controle: o mesmo ataque sobre o delta de outro cliente"):
            st.caption("Se o controle se parecer tanto quanto o ataque com as amostras do alvo, a semelhança "
                       "vem do conjunto de dados, não do vazamento do cliente.")
            ncols = min(len(ctrl["recon"]), 16)
            both = np.concatenate([viz.mosaic(ctrl["recon_truth"], ncols), viz.mosaic(ctrl["recon"], ncols)])
            st.image(viz.upscale(both, 3), width="content")


def _render_results() -> None:
    runs = svc.list_runs()
    if runs.empty:
        st.info("Nenhuma execução registrada em results/.")
    else:
        options = runs["run"].tolist()
        last = Path(st.session_state.get("last_run", "")).name
        # execução recém-terminada: passa a ser a selecionada (uma vez; depois vale a escolha do usuário)
        if last in options and st.session_state.get("_res_seen") != last:
            st.session_state["_res_seen"] = last
            st.session_state["res_run"] = last
        _default_choice("res_run", options, options[0])
        chosen = st.selectbox("Execução", options, key="res_run")
        run = _run(chosen)
        summ = run["summary"]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Acurácia final", f"{summ['final']['accuracy']:.4f}")
        m2.metric("Rodadas", summ["run"]["rounds"])
        m3.metric("Defesa", summ["defense"]["name"])
        m4.metric("Modelo", svc.model_summary(run["config"].get("model") or {})["desc"])
        m5.metric("Tempo (s)", f"{summ['run']['wall_time_s']:.1f}")
        st.caption(svc.config_summary(run["config"]))
        att = run["attack"]
        facts = dg.facts_from_config(run["config"])
        per_sample = None
        if att.get("attack") == "gradient_inversion" and run["artifacts"]:
            pan = viz.gi_panels(run["artifacts"])
            per_sample = dg.per_sample_quality(pan["cand_ssim"], pan["cand_truth"])
        _diagnosis(dg.diagnose(facts, run["rounds"], att, per_sample))

        if not run["rounds"].empty:
            r = run["rounds"]
            st.subheader("Utilidade por rodada")
            u1, u2 = st.columns(2)
            freeze = (run["config"].get("server") or {}).get("freeze_after_round")
            u1.altair_chart(_acc_chart(r, "round", "test_accuracy", "Acurácia no teste", facts["num_classes"],
                                       vline=freeze), width="stretch")
            if "test_loss" in r:
                lchart, lnote = _loss_chart(r, "round", "test_loss", "Perda no teste (entropia cruzada)",
                                            facts["num_classes"], vline=freeze)
                u2.altair_chart(lchart, width="stretch")
                if lnote:
                    u2.caption(lnote)
            if "process_rss_mb" in r:
                st.caption(f"Memória do processo: pico {r['process_rss_mb'].max():.0f} MB")

        if att.get("attack") == "contribution_isolation":
            st.subheader("Isolamento de contribuições")
            a1, a2, a3 = st.columns(3)
            a1.metric("Posto de P", f"{att['P_rank']} / {att['num_clients_observed']}")
            a2.metric("Número de condição", f"{att['P_condition']:.2f}")
            a3.metric("Erro relativo L2 médio", f"{att.get('mean_rel_l2_post', float('nan')):.2e}")
            table = svc.isolation_table(att)
            if not table.empty:
                st.altair_chart(_bars(table.assign(erro=table["rel_l2_post"].clip(lower=1e-17)), "cliente", "erro",
                                      "Erro relativo L2 do delta isolado, por cliente", "erro (log)", log=True,
                                      fmt=".2e"), width="stretch")
                st.dataframe(table, width="stretch", hide_index=True, column_config=_sci_columns(table))
            st.caption("Condições: modelo global fixo, treino local determinístico, posto completo de P. "
                       "Erro perto de 1e-14 é a precisão de máquina: recuperação exata.")
            _isolation_lab(run)
            _xray(run)
        elif att.get("attack") == "model_inversion":
            st.subheader("Inversão de modelo (ataque do artigo SBSeg 2025)")
            st.caption(f"Regime: {att.get('regime')} | modelo global fixo: {att.get('global_fixed')}")
            mi = st.columns(4)
            for col, (key, label) in zip(mi, [("mean_ssim_loss", "SSIM loss-based (alvo)"),
                                              ("mean_ssim_loss_control", "SSIM loss-based (controle)"),
                                              ("mean_ssim_blank", "SSIM da imagem em branco"),
                                              ("mean_ssim_naive", "SSIM naive (alvo)")]):
                if att.get(key) is not None:
                    col.metric(label, f"{att[key]:.3f}")
            if "mean_ssim_blank" in att:
                st.caption(f"Ganho sobre o controle {att.get('gain_ssim_loss', float('nan')):+.4f}. O controle "
                           "inverte o modelo global que o cliente recebeu, sem a atualização local dele; "
                           "ganho perto de zero indica que a imagem reflete a classe aprendida pelo modelo, "
                           "não a atualização do cliente. A imagem em "
                           "branco mostra quanto do SSIM vem só do fundo preto.")
            classes = sorted(int(c) for c in att.get("per_class", {}))
            if classes and run["artifacts"]:
                mrows = _model_inversion_rows(att, run["artifacts"], classes,
                                              ("real", "loss", "loss_control", "naive", "naive_control"))
                st.caption(f"Cada coluna é uma classe ({', '.join(map(str, classes))})."
                           + ("" if any(r[0].startswith("Inversão do modelo global") for r in mrows)
                              or not att.get("mean_ssim_loss_control")
                              else " Execução anterior a 2026-11-22: as imagens do controle não eram gravadas."))
                _labeled_rows(mrows)
            st.dataframe(svc.inversion_table(att), width="stretch", hide_index=True,
                         column_config=_sci_columns(svc.inversion_table(att)))
            if att.get("regime") == "aggregate":
                _isolation_lab(run)
        elif att.get("attack") == "gradient_inversion":
            _gi_section(att, run["artifacts"])
            if att.get("regime") == "aggregate":
                _isolation_lab(run)
            _xray(run)
        elif att:
            st.json(att)

        with st.expander("Configuração e ambiente"):
            st.code(yaml.safe_dump(run["config"], sort_keys=False, allow_unicode=True), language="yaml")
            st.json(run["environment"])


with tab_res:
    if tab_res.open:  # só a aba aberta é desenhada
        _render_results()


# --------------------------------------------------------------------------- suites
def _render_suites() -> None:
    suites = viz.list_suites()
    if not suites:
        st.info(f"Nenhuma suite com rows.csv em {viz.SUITES_DIR}. Rode scripts/run_suite.py ou "
                "scripts/run_queue.py (ou aponte TCC_SUITES_DIR).")
        _queue_progress()
    else:
        _queue_progress()
        _default_choice("suite_name", suites, suites[0])
        name = st.selectbox("Suite", suites, key="suite_name")
        data = viz.load_suite(name)
        rows, spec = data["rows"], data["spec"]
        if data["description"]:
            st.caption(data["description"])
        metrics = viz.numeric_metrics(rows)
        preferred = [m for m in (spec.get("metrics") or []) if m in metrics] or metrics[:1]
        c1, c2, c3 = st.columns([3, 1, 1])
        _default_choice("suite_metric", metrics, preferred[0])
        metric = c1.selectbox("Métrica", metrics, key="suite_metric")
        vals = rows[metric].dropna()
        spans = bool(len(vals) and (vals > 0).all()
                     and vals.quantile(0.95) / max(vals.quantile(0.05), 1e-300) > 100)
        logy = c2.checkbox("Escala log", value=spans, key=f"suite_log::{name}::{metric}",
                           help="ligada por padrão quando a métrica cobre várias ordens de grandeza")
        ref = spec.get("reference")
        c3.metric("Execuções", len(rows))
        df = rows[["condition", "seed", metric]].dropna()
        if logy:
            df = df[df[metric] > 0]
        df["referência"] = np.where(df["condition"] == ref, "referência", "condição")
        order = list(dict.fromkeys(df["condition"]))
        scale = alt.Scale(type="log") if logy else alt.Scale(zero=False)
        box = alt.Chart(df).mark_boxplot(extent="min-max", opacity=0.5).encode(
            y=alt.Y("condition:N", sort=order, title="", axis=alt.Axis(labelLimit=320)),
            x=alt.X(f"{metric}:Q", scale=scale),
            color=alt.Color("referência:N", scale=alt.Scale(domain=["referência", "condição"],
                                                             range=[SERIES[1], SERIES[0]]),
                            legend=alt.Legend(title=None)))
        pts = alt.Chart(df).mark_circle(size=22, opacity=0.6, color="#2c3e50").encode(
            y=alt.Y("condition:N", sort=order), x=alt.X(f"{metric}:Q", scale=scale),
            yOffset=alt.YOffset("jitter:Q"), tooltip=["condition", "seed", alt.Tooltip(f"{metric}:Q", format=".4g")],
        ).transform_calculate(jitter="random()")
        st.altair_chart((box + pts).properties(height=max(220, 34 * len(order))), width="stretch")

        grid = viz.capacity_grid(rows, metric)
        if not grid.empty:
            st.markdown("#### Mapa de capacidade: largura da camada x amostras por cliente (mediana)")
            heat = alt.Chart(grid).mark_rect().encode(
                x=alt.X("n:O", title="amostras por cliente (n)"), y=alt.Y("h:O", title="neurônios ocultos (h)", sort="descending"),
                color=alt.Color(f"{metric}:Q", scale=alt.Scale(scheme="reds")),
                tooltip=["h", "n", alt.Tooltip(f"{metric}:Q", format=".3f")])
            text = alt.Chart(grid).mark_text(fontSize=11).encode(
                x="n:O", y=alt.Y("h:O", sort="descending"), text=alt.Text(f"{metric}:Q", format=".2f"))
            st.altair_chart((heat + text).properties(height=220), width="stretch")
            st.caption("O modelo e o tamanho do artigo SBSeg 2025 correspondem a h = 10, n = 50.")
        curves = viz.dp_curves(rows, metric)
        if not curves.empty:
            st.markdown("#### Ruído de DP x forma de observação")
            band = alt.Chart(curves).mark_area(opacity=0.15).encode(
                x=alt.X("sigma:Q", scale=alt.Scale(type="log"), title="sigma (convenção absoluta)"),
                y="q1:Q", y2="q3:Q", color="forma:N")
            line = alt.Chart(curves).mark_line(point=True).encode(
                x=alt.X("sigma:Q", scale=alt.Scale(type="log")), y=alt.Y("mediana:Q", title=metric),
                color=alt.Color("forma:N", title="observação"),
                tooltip=["forma", "sigma", alt.Tooltip("mediana:Q", format=".4g")])
            st.altair_chart((band + line).properties(height=280), width="stretch")
        with st.expander("Resumo por condição (mediana, média, desvio, quartis)"):
            st.dataframe(data["summary"], width="stretch")
        if not data["stats"].empty:
            with st.expander(f"Mann-Whitney contra a referência ({ref})"):
                st.dataframe(data["stats"], width="stretch")

    sweep, sweep_stats = svc.load_sweep()
    if not sweep.empty:
        with st.expander("Varredura antiga de inversão de modelo (scripts/run_inversion_sweep.py)"):
            metric_sw = st.selectbox("Métrica", ["ssim", "psnr", "mse"], key="sw_metric")
            agg = sweep.groupby("noise_scale")[[f"{metric_sw}_loss", f"{metric_sw}_naive"]].median()
            st.line_chart(agg)
            if not sweep_stats.empty:
                st.dataframe(sweep_stats, width="stretch")


with tab_suite:
    if tab_suite.open:  # só a aba aberta é desenhada
        _render_suites()


# --------------------------------------------------------------------------- comparar
def _render_compare() -> None:
    runs = svc.list_runs()
    if runs.empty:
        st.info("Nenhuma execução registrada.")
    else:
        if "cmp_runs" in st.session_state:  # execuções apagadas saem da seleção guardada
            st.session_state["cmp_runs"] = [r for r in st.session_state["cmp_runs"] if r in set(runs["run"])]
        picked = st.multiselect("Execuções a comparar", runs["run"].tolist(), key="cmp_runs",
                                help="vazio: a tabela mostra todas; escolhidas: tabela e curvas só delas")
        table = runs[runs["run"].isin(picked)] if picked else runs
        table = table.dropna(axis=1, how="all")  # colunas de ataques que nenhuma execução usou
        st.dataframe(table, width="stretch", hide_index=True, column_config=_sci_columns(table))
        st.caption("mean_rel_l2: erro relativo do delta isolado (isolamento ou regime agregado). "
                   "*_recovered_frac: fração das amostras do alvo com reconstrução de SSIM >= 0,5. "
                   "mia_auc: pertencimento (0,5 = acaso), comparar com mia_auc_control.")
        if picked:
            curves = []
            for name in picked:
                rr = _run(name)["rounds"]
                if not rr.empty and "test_accuracy" in rr:
                    curves.append(rr[["round", "test_accuracy"]].assign(**{"execução": name}))
            if curves:
                cdf = pd.concat(curves)
                st.altair_chart(alt.Chart(cdf).mark_line(strokeWidth=2).encode(
                    x=alt.X("round:Q", title="rodada"), y=alt.Y("test_accuracy:Q", title="acurácia",
                                                                 scale=alt.Scale(zero=False)),
                    color=alt.Color("execução:N", legend=alt.Legend(title=None, labelLimit=360)),
                    tooltip=["execução", "round", alt.Tooltip("test_accuracy:Q", format=".4f")],
                ).properties(height=280, title="Acurácia por rodada"), width="stretch")


with tab_cmp:
    if tab_cmp.open:  # só a aba aberta é desenhada
        _render_compare()


# --------------------------------------------------------------------------- guia
def _render_guide() -> None:
    sections = viz.guide_sections()
    titles = [t for t, _ in sections]
    _default_choice("guide_sec", titles, titles[0])
    pick = st.selectbox("Seção", titles, key="guide_sec")
    st.markdown(dict(sections)[pick])


with tab_guide:
    if tab_guide.open:  # só a aba aberta é desenhada
        _render_guide()


# --------------------------------------------------------------------------- referências
def _render_references() -> None:
    ref = ROOT / "docs" / "referencias.md"
    st.markdown(ref.read_text(encoding="utf-8") if ref.exists() else "docs/referencias.md ainda não existe.")


with tab_ref:
    if tab_ref.open:  # só a aba aberta é desenhada
        _render_references()

