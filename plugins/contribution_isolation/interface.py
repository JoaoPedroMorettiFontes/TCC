"""Painéis do isolamento de contribuições: vitrine, resultados, ao vivo e diagnóstico.

isolation_lab, render_live_rounds e isolation_findings servem também aos outros ataques quando eles
usam o delta isolado dos agregados (regime aggregate).
"""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from ui import diagnostics as dg
from ui import live
from ui import widgets as w

from .analysis import isolation_evolution, isolation_table, participation_long

SHOWCASES = [
    {"name": "vitrine_isolation", "short": "Separar um cliente da soma",
     "title": "Como o servidor separa a atualização de um cliente das somas",
     "story": "O servidor só vê, a cada rodada, a soma das atualizações de 3 clientes sorteados. Como o "
              "modelo está congelado, cada cliente envia sempre a mesma atualização; juntando as somas de "
              "várias rodadas, o servidor monta um sistema de equações e obtém a atualização de cada "
              "cliente. O gráfico mostra o erro dessa estimativa: ele cai para quase zero quando há "
              "rodadas suficientes. É esse passo que permite atacar um cliente mesmo com agregação segura."},
]


def render_showcase(spec: dict, runs: dict[str, dict]) -> str:
    run = runs[spec["name"]]
    att = run["attack"]
    evo = w.derived(run, isolation_evolution)
    if not evo.empty:
        st.altair_chart(w.line(evo.assign(erro_alvo=evo["erro_alvo"].clip(lower=1e-17)), "rodadas", "erro_alvo",
                              "Erro da estimativa da atualização do cliente 0", "rodadas observadas pelo servidor",
                              "erro (escala log)", log=True, height=220, fmt=".2e"), width="stretch")
    err = att.get("mean_rel_l2_post")
    if err is None:
        return ""
    return (f"**Resultado:** erro final de {err:.0e}, ou seja, a atualização obtida é igual à verdadeira até a "
            "precisão do computador. O servidor nunca viu a atualização de nenhum cliente sozinha.")


def isolation_lab(run: dict) -> None:
    if (run["config"].get("server") or {}).get("observation") == "partial":
        st.caption("Observação parcial: cada cliente visível entra como uma equação própria. A evolução por rodada "
                   "é desenhada só para a observação agregada.")
        return
    evo = w.derived(run, isolation_evolution)
    plong = w.derived(run, participation_long)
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
    l2.altair_chart(w.line(evo, "rodadas", "posto", "Posto de P", "rodadas acumuladas", "posto",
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
                                                                range=w.SERIES[:2]),
                        legend=alt.Legend(title=None)),
        strokeDash=alt.StrokeDash("série:N", scale=alt.Scale(domain=["cliente-alvo", "média dos clientes"],
                                                              range=[[1, 0], [5, 4]]), legend=None),
        order=alt.Order("série:N", sort="descending"),
        tooltip=["rodadas", "posto", alt.Tooltip("erro:Q", format=".2e"), "série"],
    )
    l3.altair_chart(err.properties(height=300, title="Erro relativo L2 da recuperação"), width="stretch")


def render_results(run: dict) -> None:
    att = run["attack"]
    st.subheader("Isolamento de contribuições")
    a1, a2, a3 = st.columns(3)
    a1.metric("Posto de P", f"{att['P_rank']} / {att['num_clients_observed']}")
    a2.metric("Número de condição", f"{att['P_condition']:.2f}")
    a3.metric("Erro relativo L2 médio", f"{att.get('mean_rel_l2_post', float('nan')):.2e}")
    table = isolation_table(att)
    if not table.empty:
        st.altair_chart(w.bars(table.assign(erro=table["rel_l2_post"].clip(lower=1e-17)), "cliente", "erro",
                               "Erro relativo L2 do delta isolado, por cliente", "erro (log)", log=True,
                               fmt=".2e"), width="stretch")
        st.dataframe(table, width="stretch", hide_index=True, column_config=w.sci_columns(table))
    st.caption("Condições: modelo global fixo, treino local determinístico, posto completo de P. "
               "Erro perto de 1e-14 é a precisão de máquina: recuperação exata.")
    isolation_lab(run)
    w.xray(run)


def render_live_rounds(state: dict) -> None:
    """Posto de P e erro do delta isolado a cada rodada (qualquer ataque que use o isolamento)."""
    setup, df = state.get("setup") or {}, live.rounds_frame(state)
    iso = df.dropna(subset=["posto"]) if "posto" in df else pd.DataFrame()
    if setup.get("observation") in ("aggregate", "partial") and not iso.empty:
        st.markdown("#### Isolamento multi-rodada (o que o servidor calcula a cada rodada)")
        n = int(iso["clientes_vistos"].max())
        i1, i2 = st.columns(2)
        i1.altair_chart(w.line(iso, "rodada", "posto", "Posto da matriz P acumulada", "rodada", "posto de P",
                              hline=n, fmt="d"), width="stretch")
        if iso["erro_isolamento"].notna().any():
            i2.altair_chart(w.line(iso.assign(erro_isolamento=iso["erro_isolamento"].clip(lower=1e-17)),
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


def isolation_findings(f: dict, att: dict | None, rounds: pd.DataFrame | None = None) -> list[dg.Finding]:
    """As condições do isolamento valeram? Vale para todo ataque no regime aggregate."""
    out: list[dg.Finding] = []
    fixed = f.get("keep_global_fixed") or f.get("freeze_after_round")
    err = None
    if att:
        err = att.get("mean_rel_l2_post", att.get("recovery_rel_l2_post"))
    elif rounds is not None and "erro_isolamento" in rounds and rounds["erro_isolamento"].notna().any():
        err = float(rounds["erro_isolamento"].dropna().iloc[-1])
    if not fixed:
        txt = ("O isolamento resolve G_hat = pinv(P) A supondo que cada cliente manda o mesmo delta "
               "em todas as rodadas (condição 1). Com o modelo global mudando, o delta muda, e a "
               "solução mistura rodadas diferentes")
        if err is not None:
            txt += f": erro relativo {err:.2g} (exato seria perto de 1e-14)"
        out.append(dg.Finding("erro", "Condição 1 violada: o modelo global não estava fixo",
                           txt + ". Marque Congelar modelo global após a rodada (ex.: 30)."))
    if f.get("participation") == "full":
        out.append(dg.Finding("aviso", "Participação completa: P tem posto 1",
                           "Todos participam juntos em toda rodada; o servidor nunca separa um "
                           "cliente dos outros. É o controle negativo do isolamento."))
    if att and att.get("P_rank") is not None and att.get("num_clients_observed"):
        if att["P_rank"] < att["num_clients_observed"]:
            out.append(dg.Finding("aviso", "Posto de P incompleto",
                               f"Posto {att['P_rank']} de {att['num_clients_observed']} clientes: "
                               "faltam rodadas ou composições distintas."))
    if fixed and err is not None and err < 1e-6:
        out.append(dg.Finding("ok", "Isolamento exato",
                           f"Erro relativo {err:.1e}: o servidor recuperou o delta do alvo a partir "
                           "só dos agregados."))
    return out


def findings(f: dict, att: dict | None, rounds=None, artifacts=None) -> list[dg.Finding]:
    out = isolation_findings(f, att, rounds)
    err = (att or {}).get("mean_rel_l2_post")
    if err is not None and err > 1e-6 and not any(x.title.startswith("Condição 1") for x in out):
        out.append(dg.Finding("aviso", "Isolamento inexato", f"Erro relativo médio {err:.2g}."))
    return out
