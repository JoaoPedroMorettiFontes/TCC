"""Painéis dos ataques loss-based e naive na interface: vitrine, resultados, ao vivo e diagnóstico.

Cada ataque tem os seus (LOSS_BASED e NAIVE, apontados pelo registro em attacks/catalogo.py): o
desenho das telas é o mesmo, o texto, as imagens e os números são só dele. PAIRED mostra uma execução
que trouxe os dois (registro combinado das suítes): a seção de um e, depois, a do outro.

Ganchos: os mesmos das extensões (plugins/README.md, seção Painéis próprios).
"""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from attacks.visual import Comparison, snapshot_steps
from experiments import progress
from ui import diagnostics as dg
from ui import viz
from ui import widgets as w

from .analysis import (DATASET_RUNS, LABELS, SHOWCASE_RUNS, class_labels, class_table, classes_of, iterations_of,
                       keys_of, scores_of, stack_frames, stack_images)

# o que muda de um ataque para o outro nos textos
HOW = {"loss": "O **loss-based** parte de uma imagem vazia e a ajusta pelo gradiente da perda, usando os pesos do "
               "modelo (variante do ataque de Fredrikson et al. [11]).",
       "naive": "O **naive** acende alguns pixels ao acaso, muda um punhado deles por vez e fica com a mudança se a "
                "confiança do modelo não diminui. Não usa gradiente: só consulta a resposta do modelo."}
HOW_SHORT = {"loss": "imagem ajustada pelo gradiente da perda",
             "naive": "mudanças ao acaso, aceitas quando a confiança não diminui"}
# cenários em outros conjuntos: rótulo, o que são as fotos
DATASET_TEXT = {"fashion_mnist": ("Fashion-MNIST", "peças de roupa"),
                "kmnist": ("KMNIST", "caracteres japoneses")}


class InversionPanels:
    """Painéis de um ataque de inversão. key: sufixo dele nos resultados ("loss" ou "naive")."""

    def __init__(self, key: str):
        self.key = key
        self.label = LABELS[key]
        self.SHOWCASES = self._showcases()

    # ======================================================================= vitrine
    # Configurações vitrine_*.yaml, rodadas por scripts/vitrine_runs.py. Em "rows": (rótulo,
    # explicação, execução, é o controle?).
    def _showcases(self) -> list[dict]:
        base, dp, secure_agg = SHOWCASE_RUNS[self.key]
        seen = "o modelo depois do treino do cliente na última rodada"
        return [
            {"name": base, "short": "Sem defesa",
             "title": "O servidor pede ao modelo que desenhe cada dígito",
             "story": "Cada cliente treina com 50 fotos e envia ao servidor só a atualização do modelo. O servidor "
                      "soma essa atualização ao modelo global, obtém o **modelo do cliente** e procura, para cada "
                      f"dígito, a imagem que esse modelo mais reconhece. {HOW[self.key]} Para saber quanto vem deste "
                      "cliente, o mesmo é feito com o **modelo global** que ele recebeu, antes de treinar com as "
                      "fotos dele.",
             "rows": [("Desenhada pelo modelo do cliente", seen, base, False),
                      ("Desenhada pelo modelo global", "comparação: o mesmo modelo antes desse treino", base, True)]},
            {"name": dp, "short": "Defesa com ruído (DP)",
             "title": "Com ruído gaussiano nas atualizações, os desenhos se desfazem",
             "story": "Mesmo ataque, mas cada cliente soma ruído gaussiano (desvio 0,05 em cada peso) antes de "
                      "enviar. O ruído entra no modelo a cada rodada, e as imagens que o modelo mais reconhece "
                      "deixam de parecer dígitos. O preço é uma acurácia menor.",
             "rows": [("Sem ruído", "o servidor inverte o modelo do cliente", base, False),
                      ("Com ruído", "mesmo ataque, clientes com DP", dp, False)]},
            {"name": secure_agg, "short": "Agregação segura",
             "title": "Agregação segura esconde as atualizações, não o modelo",
             "story": "Agora o servidor só recebe a soma das atualizações de cada rodada. Ele não tem mais o modelo "
                      "do cliente, mas continua com o **modelo global**, que é dele, e inverte esse. Para comparar, "
                      "o mesmo ataque é feito sobre o modelo inicial, antes de qualquer treino.",
             "rows": [("Modelo global treinado", "o que o servidor sempre tem, com ou sem agregação segura",
                       secure_agg, False),
                      ("Modelo inicial", "comparação: antes de qualquer treino", secure_agg, True)]},
        ] + [self._dataset_showcase(ds, name) for ds, name in DATASET_RUNS[self.key].items()]

    def _dataset_showcase(self, dataset: str, name: str) -> dict:
        """O cenário sem defesa com as fotos de outro conjunto de dados."""
        label, photos = DATASET_TEXT[dataset]
        longer = (" Uma diferença: aqui o ataque tem 10.000 iterações, e não as 3.000 do cenário sem defesa, porque "
                  "com 3.000 ele para antes de o desenho se formar." if self.key == "naive" else "")
        return {"name": name, "short": label, "title": f"O mesmo ataque com {photos}",
                "story": "Nada muda na federação nem no servidor em relação ao cenário sem defesa: 5 clientes, 50 fotos "
                         f"cada, 50 rodadas. Só as fotos são outras, as do **{label}** ({photos}). O servidor procura "
                         "a imagem que o modelo mais reconhece em cada uma das dez classes, primeiro no **modelo do "
                         f"cliente** e depois no **modelo global** que ele recebeu.{longer} Compare os números de uma "
                         "linha com os da outra, e não com os de outro conjunto: a escala muda com as fotos.",
                "rows": [("Desenhada pelo modelo do cliente", "o modelo depois do treino do cliente na última rodada",
                          name, False),
                         ("Desenhada pelo modelo global", "comparação: o mesmo modelo antes desse treino", name, True)]}

    def render_showcase(self, spec: dict, runs: dict[str, dict]) -> str:
        """Fotos de um cenário da vitrine. runs: {nome da configuração: execução}. Devolve o resultado."""
        run = runs[spec["name"]]
        att, classes = run["attack"], classes_of(run["attack"])
        if not classes or not run["artifacts"]:
            st.info("Esta execução não guardou as imagens.")
            return ""
        noun = self._noun(spec["name"])
        rows = [("Foto do cliente mais parecida", f"a foto real de cada {noun} que mais se parece com o desenho",
                 stack_images(run["artifacts"], classes, self.key, "real"), class_labels(run["config"], classes, noun))]
        for label, sub, name, control in spec["rows"]:
            src = runs.get(name)
            if src is None:
                continue
            scores = scores_of(src["attack"], classes, self.key, control, "corr_class")
            rows.append((label, sub, stack_images(src["artifacts"], classes, self.key, "control" if control else "recon"),
                         [f"{s:.2f}" if np.isfinite(s) else "sem" for s in scores]))
        w.photo_grid(rows)
        st.caption(f"Número embaixo de cada desenho: semelhança com a média das fotos do cliente em cada {noun} "
                   "(correlação: 1 é a mesma forma, 0 é nenhuma relação).")
        return self._showcase_result(spec["name"], att, runs)

    def _noun(self, name: str) -> str:
        return "classe" if name in DATASET_RUNS[self.key].values() else "dígito"

    def _reading(self, att: dict, tag: str = "", unit: str = "dígitos certos") -> str:
        """'0,75 (10 de 10 dígitos certos)' a partir das médias por classe do ataque."""
        corr, hit = att.get(f"mean_corr_class_{self.key}{tag}"), att.get(f"mean_class_hit_{self.key}{tag}")
        if corr is None or hit is None:
            return ""
        n = len(classes_of(att))
        return f"{corr:.2f} ({round(hit * n)} de {n} {unit})"

    def _showcase_result(self, name: str, att: dict, runs: dict[str, dict]) -> str:
        base, dp, secure_agg = SHOWCASE_RUNS[self.key]
        how = " Um dígito está certo quando o desenho se parece mais com a média dele do que com a de qualquer outro."
        if name in DATASET_RUNS[self.key].values():
            here, control = (self._reading(att, tag, "classes certas") for tag in ("", "_control"))
            return (f"**Resultado:** semelhança média com a classe pedida de {here} pelo modelo do cliente e {control} "
                    "pelo modelo global. Uma classe está certa quando o desenho se parece mais com a média dela do que "
                    "com a de qualquer outra. Como no MNIST, o ataque mostra o que o modelo aprendeu sobre a classe com "
                    "as fotos de todos, e não as fotos deste cliente.") if here and control else ""
        here, control = self._reading(att), self._reading(att, "_control")
        if name == base and here and control:
            return (f"**Resultado:** semelhança média com o dígito pedido de {here} pelo modelo do cliente e {control} "
                    f"pelo modelo global.{how} O ataque revela o que o modelo aprendeu sobre cada dígito, com as fotos "
                    "de todos os clientes. O treino deste cliente quase não muda os desenhos: eles não são cópias das "
                    "fotos dele.")
        if name == dp and base in runs and here:
            before = self._reading(runs[base]["attack"])
            acc = (runs[base]["summary"]["final"]["accuracy"], runs[name]["summary"]["final"]["accuracy"])
            return (f"**Resultado:** a semelhança média com o dígito pedido vai de {before} para {here}.{how} A acurácia "
                    f"do modelo global vai de {acc[0]:.2f} para {acc[1]:.2f}. O gráfico abaixo mostra essa troca para "
                    "vários níveis de ruído.")
        if name == secure_agg and here and control:
            return (f"**Resultado:** semelhança média com o dígito pedido de {here} no modelo treinado e {control} no "
                    f"inicial.{how} A agregação segura não muda este ataque, porque ele não usa as atualizações, e sim "
                    "o modelo que o servidor distribui.")
        return ""

    # ======================================================================= página inicial
    def render_home(self) -> None:
        """Privacidade e utilidade por nível de ruído (suíte replication_check), só deste ataque."""
        rows = viz.load_suite("replication_check")["rows"]
        corr, ssim = f"mean_corr_class_{self.key}", f"mean_ssim_{self.key}"
        if rows.empty or ssim not in rows:
            return
        rows = rows.assign(sigma=rows["condition"].str.extract(r"dp([0-9.]+)", expand=False).astype(float))
        st.markdown(f"**Quanto ruído protege do {self.label}, e quanto ele custa**")
        has_corr = corr in rows
        cols = st.columns(3 if has_corr else 2)
        if has_corr:
            cols[0].altair_chart(_band(rows, {corr: self.label}, "Forma do dígito (correlação com a média)", [0, 1],
                                       self._color()), width="stretch")
        cols[-2].altair_chart(_band(rows, {ssim: self.label}, "Semelhança com fotos reais (SSIM)", [0, 0.4],
                                    self._color()), width="stretch")
        cols[-1].altair_chart(_band(rows, {"target_client_accuracy": "nos dados do cliente-alvo",
                                           "final_accuracy": "no conjunto de teste"},
                                    "Acurácia do modelo global", [0, 1], w.SERIES[2]), width="stretch")
        n = int(rows.groupby("condition")["seed"].nunique().min())
        main = corr if has_corr else ssim
        med = rows.groupby("sigma")[[main, "target_client_accuracy", "mean_ssim_blank"]].median()
        lo, hi = med.index[0], med.index[1]
        st.caption(f"Mediana de {n} sementes por nível (faixa: do primeiro ao terceiro quartil), 5 clientes, 50 "
                   f"rodadas. Com desvio {hi:g} a {'forma' if has_corr else 'semelhança'} vai de {med.loc[lo, main]:.2f} "
                   f"para {med.loc[hi, main]:.2f}, e a acurácia nos dados do cliente, de "
                   f"{med.loc[lo, 'target_client_accuracy']:.2f} para {med.loc[hi, 'target_client_accuracy']:.2f}. Para "
                   f"ler o SSIM: uma imagem toda preta tem {med.loc[lo, 'mean_ssim_blank']:.2f}, porque o fundo das "
                   "fotos é preto. Ele serve para comparar níveis de ruído, não para dizer que uma foto foi "
                   "recuperada.")

    def _color(self) -> str:
        """Cada ataque tem a mesma cor em todos os gráficos."""
        return w.SERIES[list(LABELS).index(self.key)]

    # ======================================================================= resultados
    def comparisons(self, run: dict) -> list[Comparison]:
        """Painel lado a lado (attacks/visual.py), com as etapas gravadas pelo ataque."""
        att, art, classes = run["attack"], run["artifacts"], classes_of(run["attack"])
        recon = stack_images(art, classes, self.key)
        if recon is None:
            return []
        whole = att.get("regime") == "global"
        frames = stack_frames(art, classes, self.key)
        return [Comparison(
            self.label.capitalize(), recon, real=stack_images(art, classes, self.key, "real"),
            control=stack_images(art, classes, self.key, "control"), frames=frames,
            control_frames=stack_frames(art, classes, self.key, control=True) if frames is not None else None,
            steps=snapshot_steps(iterations_of(run["config"], self.key)) if frames is not None else None,
            labels=class_labels(run["config"], classes), scores=np.array(scores_of(att, classes, self.key, False, "corr_class")),
            score_name="semelhança com a classe pedida (1 = mesma forma, 0 = nenhuma)",
            real_name="Foto real mais parecida",
            recon_name="Modelo global treinado" if whole else "Modelo do cliente-alvo",
            control_name="Controle: modelo inicial" if whole else "Controle: modelo global, sem o cliente",
            note="A imagem que o modelo mais associa a cada classe. Se reconstrução e controle são iguais, o "
                 + ("treino não acrescentou nada." if whole else "ataque mostra a classe, não este cliente."))]

    def render_results(self, run: dict) -> None:
        self.render_section(run)
        if run["attack"].get("regime") == "aggregate" and not run["attack"].get("error"):
            w.isolation_panel(run)

    def render_section(self, run: dict) -> None:
        att, key = run["attack"], self.key
        st.subheader(f"Inversão de modelo {self.label}")
        st.caption(f"Como funciona: {HOW_SHORT[key]}. Regime: {att.get('regime')} | modelo global fixo: "
                   f"{att.get('global_fixed')}")
        if att.get("error"):
            st.error(att["error"])
            return
        for metric, name, fmt in (("corr_class", "Correlação com a classe", ".2f"), ("ssim", "SSIM", ".3f")):
            shown = [(f"mean_{metric}_{key}", name), (f"mean_{metric}_{key}_control", f"{name}, controle"),
                     (f"mean_{metric}_blank", f"{name}, imagem em branco")]
            if att.get(shown[0][0]) is not None:
                for col, (k, label) in zip(st.columns(3), shown):
                    if att.get(k) is not None:
                        col.metric(label, f"{att[k]:{fmt}}")
        if att.get(f"gain_ssim_{key}") is not None:
            if att.get("regime") == "global":
                text = ("O controle inverte o modelo inicial, antes do treino: a diferença é o que o treino federado, "
                        "com os dados de todos, pôs no modelo.")
            else:
                text = ("O controle inverte o modelo global que o cliente recebeu, sem a atualização dele: ganho perto "
                        "de zero indica que a imagem reflete a classe aprendida pelo modelo, não este cliente.")
            st.caption(f"Ganho de SSIM sobre o controle {att[f'gain_ssim_{key}']:+.4f}. {text} A imagem em branco "
                       "mostra quanto da SSIM vem só do fundo preto; a correlação com a média da classe não tem esse "
                       "efeito (0 para a imagem em branco).")
        classes = classes_of(att)
        with st.expander(f"Todas as imagens e medidas por classe ({self.label})"):
            if classes and run["artifacts"]:
                rows = self._rows(att, run["artifacts"], classes)
                old = att.get(f"mean_ssim_{key}_control") and not any("Controle" in r[0] for r in rows)
                st.caption(f"Cada coluna é uma classe ({', '.join(map(str, classes))})."
                           + (" Execução anterior a 2026-11-22: as imagens do controle não eram gravadas." if old else ""))
                w.labeled_rows(rows)
            table = class_table(att, key)
            st.dataframe(table, width="stretch", hide_index=True, column_config=w.sci_columns(table))

    def _rows(self, att: dict, artifacts: dict, classes: list) -> list:
        """Linhas (título, explicação, imagens, SSIM por classe), uma coluna por classe."""
        if att.get("regime") == "global":
            who, control = "modelo global treinado", "modelo inicial, antes do treino"
        else:
            who, control = "modelo do alvo", "modelo global que o alvo recebeu, sem a atualização dele"
        label = "SSIM com a amostra real mais parecida da classe (escala 0-255)"
        out = []
        for kind, title, desc in (
                ("real", "Amostra real mais parecida", "a imagem do cliente-alvo, da mesma classe, mais parecida com a "
                 "reconstrução"),
                ("recon", self.label.capitalize(), f"o ataque sobre o {who}"),
                ("control", "Controle", f"o mesmo ataque sobre o {control}")):
            imgs = stack_images(artifacts, classes, self.key, kind)
            if imgs is not None:
                scores = None if kind == "real" else scores_of(att, classes, self.key, kind == "control")
                out.append((title, desc, imgs, scores, label))
        return out

    # ======================================================================= ao vivo
    def render_live(self, state: dict) -> None:
        events = {k: v for k, v in state["inversion"].items() if k[2] == self.key}
        if not events:
            return
        classes = sorted({cls for _, cls, _ in events})
        tags = sorted({tag for tag, _, _ in events}, key=lambda t: t != "alvo")
        grid = []
        for tag in tags:
            for cls in classes:
                ev = (events.get((tag, cls, self.key)) or {}).get("last")
                img = progress.decode_images(ev.get("image")) if ev else None
                grid.append(img[0] if img is not None else np.ones((28, 28)))
        st.image(w.mosaic_image(np.stack(grid), ncols=len(classes), factor=3), width="content",
                 caption=f"{self.label.capitalize()}, uma coluna por classe (" + ", ".join(map(str, classes)) + "); "
                         "linhas: " + "; ".join(tags) + ". O controle é o mesmo ataque sem a contribuição do cliente: "
                         "se as linhas se parecem, a imagem vem do modelo global.")
        (tag, cls, _), inv = max(events.items(), key=lambda kv: kv[1]["last"].get("t", 0))
        curve = pd.DataFrame(inv["curve"], columns=["iteração", "valor"])
        loss = self.key == "loss"
        st.altair_chart(w.line(curve, "iteração", "valor", f"{self.label}, {tag}, classe {cls}", "iteração",
                               "perda" if loss else "confiança", log=loss, height=180), width="stretch")

    # ======================================================================= diagnóstico
    def findings(self, f: dict, att: dict | None, rounds=None, artifacts=None) -> list[dg.Finding]:
        if not att:
            return []
        out = []
        s, blank = att.get(f"mean_ssim_{self.key}"), att.get("mean_ssim_blank")
        # só o loss-based parte da imagem vazia e pode ficar nela; o naive começa com pixels acesos
        if self.key == "loss" and s is not None and blank is not None and abs(s - blank) < 0.01:
            out.append(dg.Finding("aviso", "A inversão devolveu o equivalente a uma imagem em branco",
                                  f"SSIM {s:.3f} igual ao da imagem vazia ({blank:.3f}): a otimização não produziu "
                                  "traço nenhum (modelo sem sinal, ou a rede não aprendeu)."))
        gain = att.get(f"gain_ssim_{self.key}")
        if gain is None:
            return out
        who = f"{self.label.capitalize()}, SSIM {gain:+.4f}: "
        if att.get("regime") == "global":
            out.append(dg.Finding("info", "Ganho sobre o modelo inicial", who + "o que o treino federado mudou na "
                                  "imagem invertida. Este regime não fala de um cliente em particular."))
        elif gain < 0.02:
            out.append(dg.Finding("info", dg.GAIN_TITLE, who + "a imagem reflete o modelo global (a classe), não os "
                                  "dados do cliente. Resultado negativo válido."))
        else:
            out.append(dg.Finding("ok", dg.GAIN_TITLE, who + "a imagem se parece mais com as fotos do cliente do que a "
                                  "do controle. Confirme com várias sementes (aba Explorar suites)."))
        return out


class PairedPanels:
    """Execução com os dois ataques: cada gancho chama o de cada um, em seções separadas."""

    parts = tuple(InversionPanels(key) for key in LABELS)

    def _of(self, att: dict) -> list[InversionPanels]:
        keys = keys_of(att)
        return [p for p in self.parts if p.key in keys]

    def comparisons(self, run: dict) -> list[Comparison]:
        return [c for p in self.parts for c in p.comparisons(run)]

    def render_results(self, run: dict) -> None:
        att = run["attack"]
        for part in self._of(att) or self.parts[:1]:  # execução com erro: a mensagem aparece uma vez
            part.render_section(run)
        if att.get("regime") == "aggregate" and not att.get("error"):
            w.isolation_panel(run)

    def render_live(self, state: dict) -> None:
        for part in self.parts:
            part.render_live(state)

    def findings(self, f: dict, att: dict | None, rounds=None, artifacts=None) -> list[dg.Finding]:
        return [x for p in self._of(att or {}) for x in p.findings(f, att, rounds, artifacts)]


def _band(rows: pd.DataFrame, series: dict, title: str, domain: list, color: str) -> alt.LayerChart:
    """Mediana e quartis por nível de ruído. Uma cor por gráfico; duas séries se distinguem pelo traço."""
    parts = []
    for col, label in series.items():
        g = rows.groupby("sigma")[col]
        parts.append(pd.DataFrame({"mediana": g.median(), "q1": g.quantile(0.25), "q3": g.quantile(0.75)})
                     .reset_index().assign(série=label))
    df = pd.concat(parts)
    x = alt.X("sigma:Q", title="desvio do ruído somado a cada peso")
    names = list(series.values())
    legend = alt.Legend(title=None, orient="bottom", symbolType="stroke", symbolSize=400) if len(series) > 1 else None
    hue = alt.Color("série:N", scale=alt.Scale(domain=names, range=[color] * len(names)), legend=legend)
    dash = alt.StrokeDash("série:N", scale=alt.Scale(domain=names, range=[[1, 0], [5, 4]][:len(names)]), legend=legend)
    yscale = alt.Scale(domain=domain)
    area = alt.Chart(df).mark_area(opacity=0.15, color=color).encode(
        x=x, y=alt.Y("q1:Q", scale=yscale), y2="q3:Q", detail="série:N")
    line = alt.Chart(df).mark_line(point=True, strokeWidth=2).encode(
        x=x, y=alt.Y("mediana:Q", title=None, scale=yscale), color=hue, strokeDash=dash,
        tooltip=["série", alt.Tooltip("sigma:Q", title="desvio"), alt.Tooltip("mediana:Q", format=".3f"),
                 alt.Tooltip("q1:Q", format=".3f"), alt.Tooltip("q3:Q", format=".3f")])
    return (area + line).properties(height=260, title=title)


LOSS_BASED, NAIVE, PAIRED = InversionPanels("loss"), InversionPanels("naive"), PairedPanels()
