"""Painéis da inversão de modelo na interface: vitrine, resultados, ao vivo e diagnóstico.

Usa os mesmos ganchos que as extensões (plugins/README.md, seção Painéis próprios).
"""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from attacks.visual import Comparison, snapshot_steps
from experiments import progress
from ui import diagnostics as dg
from ui import services as svc
from ui import viz
from ui import widgets as w

from .analysis import BASE, DP, SECURE_AGG, classes_of, scores_of, stack_images

# =========================================================================== vitrine
# Configurações vitrine_*.yaml, rodadas por scripts/vitrine_runs.py. Em "rows": (rótulo, explicação,
# execução, imagem em services.inversion_images, caminho da medida em per_class).
_REAL = ("Foto do cliente mais parecida", "a foto real de cada dígito que mais se parece com o desenho")
SHOWCASES = [
    {"name": BASE, "short": "O que a inversão mostra",
     "title": "O servidor pede ao modelo que desenhe cada dígito",
     "story": "Cada cliente treina com 50 fotos e envia ao servidor só a atualização do modelo. O servidor "
              "soma essa atualização ao modelo global, obtém o **modelo do cliente** e procura, para cada "
              "dígito, a imagem que esse modelo mais reconhece (inversão de modelo, Fredrikson et al. [11]). "
              "O **loss-based** ajusta a imagem pelo gradiente da perda; o **naive** muda pixels ao acaso e "
              "fica com o que aumenta a certeza do modelo. Para saber quanto vem deste cliente, o mesmo é "
              "feito com o **modelo global** que ele recebeu, antes de treinar com as fotos dele.",
     "rows": [("Loss-based: desenhada pelo modelo do cliente", "o modelo depois do treino do cliente na última "
               "rodada", BASE, "loss", ("loss",)),
              ("Loss-based: desenhada pelo modelo global", "comparação: o mesmo modelo antes desse treino",
               BASE, "loss_control", ("control", "loss")),
              ("Naive: desenhada pelo modelo do cliente", "o modelo depois do treino do cliente na última rodada",
               BASE, "naive", ("naive",)),
              ("Naive: desenhada pelo modelo global", "comparação: o mesmo modelo antes desse treino",
               BASE, "naive_control", ("control", "naive"))]},
    {"name": DP, "short": "Defesa com ruído (DP)",
     "title": "Com ruído gaussiano nas atualizações, os desenhos se desfazem",
     "story": "Mesmo cenário, mas cada cliente soma ruído gaussiano (desvio 0,05 em cada peso) antes de enviar. "
              "O ruído entra no modelo a cada rodada, e as imagens que o modelo mais reconhece deixam de "
              "parecer dígitos. O preço é uma acurácia menor.",
     "rows": [("Loss-based, sem ruído", "o servidor inverte o modelo do cliente", BASE, "loss", ("loss",)),
              ("Loss-based, com ruído", "mesmo ataque, clientes com DP", DP, "loss", ("loss",)),
              ("Naive, sem ruído", "o servidor inverte o modelo do cliente", BASE, "naive", ("naive",)),
              ("Naive, com ruído", "mesmo ataque, clientes com DP", DP, "naive", ("naive",))]},
    {"name": SECURE_AGG, "short": "Agregação segura",
     "title": "Agregação segura esconde as atualizações, não o modelo",
     "story": "Agora o servidor só recebe a soma das atualizações de cada rodada. Ele não tem mais o modelo do "
              "cliente, mas continua com o **modelo global**, que é dele, e inverte esse. Para comparar, o "
              "mesmo ataque é feito sobre o modelo inicial, antes de qualquer treino.",
     "rows": [("Loss-based: modelo global treinado", "o que o servidor sempre tem, com ou sem agregação segura",
               SECURE_AGG, "loss", ("loss",)),
              ("Loss-based: modelo inicial", "comparação: antes de qualquer treino",
               SECURE_AGG, "loss_control", ("control", "loss")),
              ("Naive: modelo global treinado", "o que o servidor sempre tem, com ou sem agregação segura",
               SECURE_AGG, "naive", ("naive",)),
              ("Naive: modelo inicial", "comparação: antes de qualquer treino",
               SECURE_AGG, "naive_control", ("control", "naive"))]},
]


def render_showcase(spec: dict, runs: dict[str, dict]) -> str:
    """Fotos de um cenário da vitrine. runs: {nome da configuração: execução}. Devolve o resultado."""
    run = runs[spec["name"]]
    att, classes = run["attack"], classes_of(run["attack"])
    if not classes or not run["artifacts"]:
        st.info("Esta execução não guardou as imagens.")
        return ""
    rows = [(*_REAL, stack_images(run["artifacts"], classes, "real"), [f"dígito {c}" for c in classes])]
    for label, sub, name, key, path in spec["rows"]:
        src = runs.get(name)
        if src is None:
            continue
        scores = scores_of(src["attack"], classes, path, "corr_class")
        rows.append((label, sub, stack_images(src["artifacts"], classes, key),
                     [f"{s:.2f}" if np.isfinite(s) else "sem" for s in scores]))
    w.photo_grid(rows)
    st.caption("Número embaixo de cada desenho: semelhança com a média das fotos do cliente naquele dígito "
               "(correlação: 1 é a mesma forma, 0 é nenhuma relação).")
    return _showcase_result(spec["name"], att, runs)


def _reading(att: dict, method: str, tag: str = "") -> str:
    """'0,75 (10 de 10 dígitos certos)' a partir das médias por classe do ataque."""
    corr, hit = att.get(f"mean_corr_class_{method}{tag}"), att.get(f"mean_class_hit_{method}{tag}")
    if corr is None or hit is None:
        return ""
    n = len(classes_of(att))
    return f"{corr:.2f} ({round(hit * n)} de {n} dígitos certos)"


def _showcase_result(name: str, att: dict, runs: dict[str, dict]) -> str:
    methods = (("loss", "loss-based"), ("naive", "naive"))
    how = (" Um dígito está certo quando o desenho se parece mais com a média dele do que com a de qualquer outro.")
    if name == BASE:
        got = [(n, _reading(att, m), _reading(att, m, "_control")) for m, n in methods]
        parts = [f"{n}, {a} pelo modelo do cliente e {b} pelo modelo global" for n, a, b in got if a and b]
        return ("**Resultado:** semelhança média com o dígito pedido: " + "; ".join(parts) + "." + how + " O ataque "
                "revela o que o modelo aprendeu sobre cada dígito, com as fotos de todos os clientes. O treino deste "
                "cliente quase não muda os desenhos: eles não são cópias das fotos dele.") if parts else ""
    if name == DP and BASE in runs:
        base = runs[BASE]
        got = [(n, _reading(base["attack"], m), _reading(att, m)) for m, n in methods]
        parts = [f"{n}, de {a} para {b}" for n, a, b in got if a and b]
        acc = (base["summary"]["final"]["accuracy"], runs[name]["summary"]["final"]["accuracy"])
        return ("**Resultado:** semelhança média com o dígito pedido: " + "; ".join(parts) + "." + how + " A acurácia "
                f"do modelo global vai de {acc[0]:.2f} para {acc[1]:.2f}. O gráfico abaixo mostra essa troca para "
                "vários níveis de ruído.") if parts else ""
    if name == SECURE_AGG:
        got = [(n, _reading(att, m), _reading(att, m, "_control")) for m, n in methods]
        parts = [f"{n}, {a} no modelo treinado e {b} no inicial" for n, a, b in got if a and b]
        return ("**Resultado:** semelhança média com o dígito pedido: " + "; ".join(parts) + "." + how + " A agregação "
                "segura não muda este ataque, porque ele não usa as atualizações, e sim o modelo que o servidor "
                "distribui.") if parts else ""
    return ""


# =========================================================================== página inicial
def render_home() -> None:
    """Privacidade e utilidade por nível de ruído (suíte replication_check)."""
    rows = viz.load_suite("replication_check")["rows"]
    if rows.empty:
        return
    rows = rows.assign(sigma=rows["condition"].str.extract(r"dp([0-9.]+)", expand=False).astype(float))
    st.markdown("**Quanto ruído protege, e quanto ele custa**")
    has_corr = "mean_corr_class_loss" in rows
    cols = st.columns(3 if has_corr else 2)
    if has_corr:
        cols[0].altair_chart(_band(rows, {"mean_corr_class_loss": "loss-based", "mean_corr_class_naive": "naive"},
                                   "Forma do dígito (correlação com a média)", [0, 1]), width="stretch")
    cols[-2].altair_chart(_band(rows, {"mean_ssim_loss": "loss-based", "mean_ssim_naive": "naive"},
                                "Semelhança com fotos reais (SSIM)", [0, 0.4]), width="stretch")
    cols[-1].altair_chart(_band(rows, {"target_client_accuracy": "nos dados do cliente-alvo",
                                 "final_accuracy": "no conjunto de teste"},
                          "Acurácia do modelo global", [0, 1]), width="stretch")
    n = int(rows.groupby("condition")["seed"].nunique().min())
    main = "mean_corr_class_loss" if has_corr else "mean_ssim_loss"
    med = rows.groupby("sigma")[[main, "target_client_accuracy", "mean_ssim_blank"]].median()
    lo, hi = med.index[0], med.index[1]
    st.caption(f"Mediana de {n} sementes por nível (faixa: do primeiro ao terceiro quartil), 5 clientes, 50 "
               f"rodadas. Com desvio {hi:g} a {'forma' if has_corr else 'semelhança'} cai de {med.loc[lo, main]:.2f} para "
               f"{med.loc[hi, main]:.2f} (loss-based) e a acurácia nos dados do cliente não diminui "
               f"({med.loc[lo, 'target_client_accuracy']:.2f} e {med.loc[hi, 'target_client_accuracy']:.2f}). Para "
               f"ler o SSIM: uma imagem toda preta tem {med.loc[lo, 'mean_ssim_blank']:.2f}, porque o fundo das "
               "fotos é preto. Ele serve para comparar níveis de ruído, não para dizer que uma foto foi "
               "recuperada.")


def _band(rows: pd.DataFrame, series: dict, title: str, domain: list) -> alt.LayerChart:
    parts = []
    for col, label in series.items():
        g = rows.groupby("sigma")[col]
        parts.append(pd.DataFrame({"mediana": g.median(), "q1": g.quantile(0.25), "q3": g.quantile(0.75)})
                     .reset_index().assign(série=label))
    df = pd.concat(parts)
    x = alt.X("sigma:Q", title="desvio do ruído somado a cada peso")
    color = alt.Color("série:N", scale=alt.Scale(domain=list(series.values()), range=w.SERIES[:len(series)]),
                      legend=alt.Legend(title=None, orient="bottom", symbolOpacity=1))
    yscale = alt.Scale(domain=domain)
    area = alt.Chart(df).mark_area(opacity=0.15).encode(x=x, y=alt.Y("q1:Q", scale=yscale), y2="q3:Q", color=color)
    line = alt.Chart(df).mark_line(point=True, strokeWidth=2).encode(
        x=x, y=alt.Y("mediana:Q", title=None, scale=yscale), color=color,
        tooltip=["série", alt.Tooltip("sigma:Q", title="desvio"), alt.Tooltip("mediana:Q", format=".3f"),
                 alt.Tooltip("q1:Q", format=".3f"), alt.Tooltip("q3:Q", format=".3f")])
    return (area + line).properties(height=260, title=title)


# =========================================================================== resultados
def _rows(att: dict, artifacts: dict, classes: list) -> list:
    """Linhas (título, explicação, imagens, SSIM por classe), uma coluna por classe."""
    if att.get("regime") == "global":
        who, control = "modelo global treinado", "modelo inicial, antes do treino (controle)"
    else:
        who, control = "modelo do alvo", "modelo global que o alvo recebeu, sem a atualização dele (controle)"
    label = "SSIM com a amostra real mais parecida da classe (escala 0-255)"
    spec = [("real", "Amostra real mais parecida", "a imagem do cliente-alvo, da mesma classe, mais parecida com a "
             "reconstrução", None),
            ("loss", "Loss-based", f"imagem otimizada pela perda sobre o {who}", ("loss",)),
            ("loss_control", "Loss-based, controle", f"o mesmo ataque sobre o {control}", ("control", "loss")),
            ("naive", "Naive", f"perturbações aceitas quando aumentam a confiança do {who}", ("naive",)),
            ("naive_control", "Naive, controle", f"o mesmo ataque sobre o {control}", ("control", "naive"))]
    out = []
    for key, title, desc, path in spec:
        imgs = stack_images(artifacts, classes, key)
        if imgs is not None:
            out.append((title, desc, imgs, scores_of(att, classes, path) if path else None, label))
    return out


def comparisons(run: dict) -> list[Comparison]:
    """Painel lado a lado (attacks/visual.py), um por método, com as etapas gravadas pelo ataque."""
    att, art, classes, out = run["attack"], run["artifacts"], classes_of(run["attack"]), []
    params = (run["config"].get("attack") or {})
    limits = {"loss": int((params.get("loss_params") or {}).get("iterations", 3000)),
              "naive": int((params.get("naive_params") or {}).get("max_iterations", 3000))}
    whole = att.get("regime") == "global"
    for method, title in (("loss", "Loss-based"), ("naive", "Naive")):
        recon = stack_images(art, classes, method)
        if recon is None:
            continue

        def stages(prefix):
            found = [art.get(f"{prefix}frames__{method}__{c}") for c in classes]
            return np.stack(found, axis=1) if all(f is not None for f in found) else None

        frames = stages("")
        out.append(Comparison(
            title, recon, real=stack_images(art, classes, "real"), control=stack_images(art, classes, f"{method}_control"),
            frames=frames, control_frames=stages("control__") if frames is not None else None,
            steps=snapshot_steps(limits[method]) if frames is not None else None,
            labels=[f"classe {c}" for c in classes], scores=np.array(scores_of(att, classes, (method,), "corr_class")),
            score_name="semelhança com a classe pedida (1 = mesma forma, 0 = nenhuma)",
            real_name="Foto real mais parecida",
            recon_name="Modelo global treinado" if whole else "Modelo do cliente-alvo",
            control_name="Controle: modelo inicial" if whole else "Controle: modelo global, sem o cliente",
            note="A imagem que o modelo mais associa a cada classe. Se reconstrução e controle são iguais, o "
                 + ("treino não acrescentou nada." if whole else "ataque mostra a classe, não este cliente.")))
    return out


def render_results(run: dict) -> None:
    att = run["attack"]
    st.subheader("Inversão de modelo (loss-based e naive)")
    st.caption(f"Regime: {att.get('regime')} | modelo global fixo: {att.get('global_fixed')}")
    if att.get("error"):
        st.error(att["error"])
        return
    for metric, name, fmt in (("ssim", "SSIM", ".3f"), ("corr_class", "Correlação com a classe", ".2f")):
        shown = [(f"mean_{metric}_loss", f"{name} loss-based"), (f"mean_{metric}_loss_control", "Loss-based, controle"),
                 (f"mean_{metric}_naive", f"{name} naive"), (f"mean_{metric}_naive_control", "Naive, controle"),
                 (f"mean_{metric}_blank", "Imagem em branco")]
        if any(att.get(key) is not None for key, _ in shown):
            for col, (key, label) in zip(st.columns(5), shown):
                if att.get(key) is not None:
                    col.metric(label, f"{att[key]:{fmt}}")
    if att.get("gain_ssim_loss") is not None:
        if att.get("regime") == "global":
            text = ("O controle inverte o modelo inicial, antes do treino: a diferença é o que o treino federado, "
                    "com os dados de todos, pôs no modelo.")
        else:
            text = ("O controle inverte o modelo global que o cliente recebeu, sem a atualização dele: ganho perto "
                    "de zero indica que a imagem reflete a classe aprendida pelo modelo, não este cliente.")
        st.caption(f"Ganho sobre o controle {att['gain_ssim_loss']:+.4f}. {text} A imagem em branco mostra quanto "
                   "da SSIM vem só do fundo preto; a correlação com a média da classe não tem esse efeito (0 para a "
                   "imagem em branco).")
    classes = classes_of(att)
    with st.expander("Todas as imagens e medidas por classe"):
        if classes and run["artifacts"]:
            rows = _rows(att, run["artifacts"], classes)
            old = att.get("mean_ssim_loss_control") and not any("controle" in r[0] for r in rows)
            st.caption(f"Cada coluna é uma classe ({', '.join(map(str, classes))})."
                       + (" Execução anterior a 2026-11-22: as imagens do controle não eram gravadas." if old else ""))
            w.labeled_rows(rows)
        table = svc.inversion_table(att)
        st.dataframe(table, width="stretch", hide_index=True, column_config=w.sci_columns(table))
    if att.get("regime") == "aggregate":
        w.isolation_panel(run)


# =========================================================================== ao vivo
def render_live(state: dict) -> None:
    if not state["inversion"]:
        return
    classes = sorted({key[1] for key in state["inversion"]})
    rows = sorted({(key[0], key[2]) for key in state["inversion"]}, key=lambda r: (r[0] != "alvo", r[1]))
    grid = []
    for tag, method in rows:
        for cls in classes:
            ev = (state["inversion"].get((tag, cls, method)) or {}).get("last")
            img = progress.decode_images(ev.get("image")) if ev else None
            grid.append(img[0] if img is not None else np.ones((28, 28)))
    st.image(w.mosaic_image(np.stack(grid), ncols=len(classes), factor=3), width="content",
             caption="Inversão de modelo, uma coluna por classe (" + ", ".join(map(str, classes)) + "); "
                     "linhas: " + "; ".join(f"{t} / {m}" for t, m in rows) + ". O controle é o mesmo ataque sem a "
                     "contribuição do cliente: se as linhas se parecem, a imagem vem do modelo global.")
    (tag, cls, method), inv = max(state["inversion"].items(), key=lambda kv: kv[1]["last"].get("t", 0))
    curve = pd.DataFrame(inv["curve"], columns=["iteração", "valor"])
    st.altair_chart(w.line(curve, "iteração", "valor", f"{tag}: {method}, classe {cls}", "iteração",
                           "perda" if method == "loss" else "confiança", log=method == "loss", height=180),
                    width="stretch")


# =========================================================================== diagnóstico
def findings(f: dict, att: dict | None, rounds=None, artifacts=None) -> list[dg.Finding]:
    if not att:
        return []
    out = []
    s, blank = att.get("mean_ssim_loss"), att.get("mean_ssim_blank")
    if s is not None and blank is not None and abs(s - blank) < 0.01:
        out.append(dg.Finding("aviso", "A inversão devolveu o equivalente a uma imagem em branco",
                              f"SSIM {s:.3f} igual ao da imagem vazia ({blank:.3f}): a otimização não produziu "
                              "traço nenhum (modelo sem sinal, ou a rede não aprendeu)."))
    gain = att.get("gain_ssim_loss")
    if gain is None:
        return out
    if att.get("regime") == "global":
        out.append(dg.Finding("info", "Ganho sobre o modelo inicial", f"{gain:+.4f}: o que o treino federado mudou "
                              "na imagem invertida. Este regime não fala de um cliente em particular."))
    else:
        out.append(dg.Finding("info" if abs(gain) < 0.02 else "ok", dg.GAIN_TITLE,
                              f"{gain:+.4f}: " + ("a imagem reflete o modelo global (a classe), não os dados do "
                                                  "cliente. Resultado negativo válido." if abs(gain) < 0.02
                                                  else "há sinal específico do cliente.")))
    return out
