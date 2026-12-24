"""Painéis da inversão de gradientes e do pertencimento: vitrine, matriz do que sobrevive a cada
proteção, resultados, ao vivo e diagnóstico."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from attacks.visual import Comparison
from experiments import progress
from ui import diagnostics as dg
from ui import live, viz
from ui import widgets as w

from .analysis import (
    aligned_reconstructions,
    best_distinct,
    candidates_for_truths,
    gi_panels,
    membership_scores,
    per_sample_quality,
    survival_matrix,
    survival_styler,
)

# "rows": linhas de fotos do cenário; a de cima é sempre a foto original do cliente
SHOWCASES = [
    {"name": "vitrine_gi_individual", "short": "Servidor vê a atualização", "kind": "photos",
     "title": "O servidor refaz as fotos de um cliente a partir da atualização que ele envia",
     "story": "Cada um dos 20 clientes treina o modelo com 8 fotos suas e envia ao servidor só a "
              "**atualização do modelo**: as fotos nunca saem do cliente. O servidor pega a atualização "
              "do cliente 0 e tenta refazer as fotos dele.",
     "rows": [("analytic", "Refeita pelo servidor", "método analítico (uma conta direta sobre a atualização)"),
              ("matching", "Refeita pelo servidor", "método de casamento (ajusta fotos falsas até imitarem "
                                                    "a atualização)")]},
    {"name": "vitrine_gi_secure_agg", "short": "Agregação segura", "kind": "photos",
     "title": "Agregação segura não impede: o servidor separa o cliente da soma",
     "story": "Agora o servidor nunca vê a atualização de um cliente sozinha, só a **soma** das "
              "atualizações dos clientes de cada rodada (agregação segura). Mas ele escolhe quem participa "
              "de cada rodada e, combinando as somas de várias rodadas, obtém a atualização exata do "
              "cliente 0. Com ela, refaz as mesmas fotos do cenário anterior.",
     "rows": [("analytic", "Refeita pelo servidor", "a partir da atualização separada da soma"),
              ("matching", "Refeita pelo servidor", "método de casamento, mesma atualização")]},
    {"name": "vitrine_gi_dp", "short": "Defesa com ruído (DP)", "kind": "photos",
     "title": "Privacidade diferencial: com ruído na atualização, o servidor não refaz nada",
     "story": "O servidor volta a ver a atualização do cliente, mas cada cliente soma um ruído aleatório à atualização antes de "
              "enviar (privacidade diferencial). O servidor tenta o mesmo ataque e só obtém ruído.",
     "rows": [("analytic", "Refeita pelo servidor", "método analítico, atualização com ruído"),
              ("matching", "Refeita pelo servidor", "método de casamento, atualização com ruído")]},
    {"name": "vitrine_mia", "short": "Quem estava no treino", "kind": "membership",
     "title": "Pertencimento: o servidor descobre se uma foto estava no treino do cliente",
     "story": "O servidor pega uma foto e pergunta: o cliente 0 treinou com ela? Ele compara o erro do "
              "modelo nessa foto antes e depois da atualização do cliente. Fotos que o cliente usou no "
              "treino (laranja) tendem a melhorar mais do que fotos que ele nunca viu (cinza)."},
    {"name": "vitrine_gi_imprint", "short": "Servidor desonesto", "kind": "photos",
     "title": "Servidor desonesto: adulterando o modelo, ele refaz quase todas as fotos",
     "story": "Aqui cada cliente tem 64 fotos, o que normalmente atrapalha o ataque (as fotos se misturam "
              "na atualização). O servidor desonesto envia aos clientes uma versão **adulterada** do "
              "modelo, montada para separar as fotos uma a uma pelo brilho. A última linha mostra o que um "
              "servidor honesto consegue no mesmo cenário.",
     "rows": [("imprint", "Refeita pelo servidor desonesto", "com o modelo adulterado"),
              ("passive", "Refeita por um servidor honesto", "mesmo cenário, modelo sem adulteração")]},
]
# o servidor desonesto em outros conjuntos de dados (cada um com a sua referência _passivo)
SHOWCASES += [
    {**SHOWCASES[-1], "name": f"vitrine_gi_imprint_{tag}", "short": f"Servidor desonesto, {label}",
     "title": f"O servidor desonesto também refaz {photos}",
     "story": f"O mesmo cenário do servidor desonesto, com as fotos do **{label}** ({photos}): 20 clientes com 64 "
              "fotos cada, e um modelo **adulterado** para separar as fotos uma a uma pelo brilho. Ao contrário da "
              "inversão de modelo, o que aparece são fotos deste cliente, e não um desenho da classe. A última linha "
              "mostra o que um servidor honesto consegue no mesmo cenário."}
    for tag, label, photos in (("fashion", "Fashion-MNIST", "peças de roupa"),
                               ("kmnist", "KMNIST", "caracteres japoneses"))]


def render_showcase(spec: dict, runs: dict[str, dict]) -> str:
    run = runs[spec["name"]]
    return _showcase_photos(spec, run, runs) if spec["kind"] == "photos" else _showcase_membership(run)


def _showcase_photos(spec: dict, run: dict, runs: dict[str, dict]) -> str:
    """Cenários com fotos (inversão de gradientes). Devolve a linha de resultado."""
    att = run["attack"]
    grid = aligned_reconstructions(run["artifacts"], k=8) if run["artifacts"] else None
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
            prun = runs.get(f"{spec['name']}_passivo")
            if prun is not None:
                if prun["artifacts"]:
                    hit = candidates_for_truths(prun["artifacts"], grid["truth"])
                rec_p = prun["attack"].get("analytic_recovered_frac")
                if rec_p is not None:
                    result += f"; servidor honesto: **{round(rec_p * n_i)} de {n_i}**"
            imgs, ssim = (hit if hit else (None, None))
        else:
            imgs, ssim = grid.get(method), grid.get(f"{method}_ssim")
        if imgs is None:
            continue
        rows.append((label, sub, imgs, [w.verdict(s) for s in ssim]))
    key = "imprint_recovered_frac" if att.get("imprint_recovered_frac") is not None else "analytic_recovered_frac"
    rec = att.get(key) or 0.0
    who = "o servidor desonesto" if key.startswith("imprint") else "o servidor"
    result = f"**Resultado:** {who} refez **{round(rec * n_i)} de {n_i}** fotos do cliente" + result + "."
    if n_i > 8:
        result += f" Acima, 8 das {n_i} fotos, escolhidas da melhor para a pior reconstrução."
    w.photo_grid(rows)
    st.caption("Embaixo de cada foto refeita: semelhança com a foto original da mesma coluna (SSIM, de 0 a 1; "
               "a partir de 0.5 a foto foi recuperada, a partir de 0.9 é praticamente igual).")
    return result


def _showcase_membership(run: dict) -> str:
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


def _membership_chart(artifacts: dict, height: int = 200) -> None:
    """Distribuições da queda de perda (pertencimento): membros x não membros, alvo x controle."""
    scores = membership_scores(artifacts or {})
    if scores.empty:
        return
    scores = w.finite(scores, "escore")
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
        color=alt.Color("grupo:N", scale=alt.Scale(domain=order_g, range=[w.SERIES[1], w.NEUTRAL]), legend=None),
        tooltip=[alt.Tooltip("grupo:N", title="foto"), alt.Tooltip("escore:Q", title="melhora", format=".3f")],
    ).transform_calculate(jitter="random()")
    zero = alt.Chart().mark_rule(color=w.NEUTRAL, strokeDash=[3, 3]).encode(x=alt.datum(0))
    chart = alt.layer(dots, zero, data=scores).properties(height=max(90, height // 2), width=720).facet(
        row=alt.Row("delta:N", title=None, sort=order_d,
                    header=alt.Header(labelAngle=0, labelAlign="left", labelAnchor="start", labelFontWeight="bold",
                                      labelFontSize=12, labelOrient="top")))
    st.altair_chart(chart)
    st.caption("Cada ponto é uma foto. Com a atualização do cliente-alvo, as fotos do treino dele (laranja) ficam "
               "mais à direita: o modelo melhorou mais justamente nelas, e é isso que denuncia o treino. Com a "
               "atualização de outro cliente, as duas cores se misturam."
               + (f" {clipped} valores extremos foram encostados na borda do eixo." if clipped else ""))


def render_home() -> None:
    surv = survival_matrix()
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
                   "do acaso, mas não há controle: o servidor só obtém o agregado, igual para "
                   "qualquer cliente. Vaza a federação, não o cliente.")
        st.dataframe(survival_styler(surv), width="content",
                     height=36 * (surv["regime"].nunique() + 1) + 4)


def comparisons(run: dict) -> list[Comparison]:
    """Painel lado a lado (attacks/visual.py) a partir dos artefatos desta extensão."""
    art, out = run["artifacts"], []
    recon, truth = art.get("gi__matching__recon"), art.get("gi__matching__truth")
    traj, rows = art.get("gi__matching__trajectory"), art.get("gi__matching__rows")
    if recon is not None and len(recon):
        score = np.asarray(art.get("gi__matching__pair_ssim", np.full(len(recon), np.nan)), dtype=float)
        # a trajetória guarda as 8 primeiras imagens da otimização: com etapas, mostra só essas
        keep = np.arange(len(recon)) if rows is None else np.where(np.asarray(rows) < (traj.shape[1] if traj is not None
                                                                                      else 0))[0]
        frames, steps = None, None
        if traj is not None and rows is not None and len(keep):
            frames, steps = traj[:, np.asarray(rows)[keep]], np.asarray(art["gi__matching__loss_history"])[:, 0] + 1
        keep = keep[:16] if len(keep) else np.arange(min(16, len(recon)))
        ctrl = art.get("gi_control__matching__recon")
        control = ctrl[: len(keep)] if ctrl is not None and len(ctrl) >= len(keep) else None
        out.append(Comparison("Casamento da atualização", recon[keep], real=truth[keep], control=control,
                              frames=frames, steps=steps, scores=score[keep], control_name="Controle: outro cliente",
                              labels=[f"foto {i + 1}" for i in range(len(keep))],
                              note="O servidor ajusta imagens até que o treino simulado com elas produza a "
                                   "atualização que ele viu. O controle ataca a atualização de outro cliente."))
    for key, title in (("imprint", "Módulo de impressão"), ("analytic", "Analítico, primeira camada")):
        cands, best = art.get(f"gi__{key}__cands"), art.get(f"gi__{key}__best_truth")
        if cands is None or best is None or not len(cands) or (key == "analytic" and run["attack"].get(
                "model_manipulated")):  # sobre o modelo adulterado o analítico não representa o ataque
            continue
        ssim = np.asarray(art[f"gi__{key}__cand_ssim"], dtype=float)
        pick = best_distinct(ssim, best, k=16)
        out.append(Comparison(title, cands[pick], real=best[pick], scores=ssim[pick],
                              labels=[f"foto {i + 1}" for i in range(len(pick))],
                              note="Conta direta sobre a atualização, sem otimização: não há etapas. Uma coluna por "
                                   "foto real distinta, com o melhor candidato de cada uma."))
    return out


def render_results(run: dict) -> None:
    att, artifacts = run["attack"], run["artifacts"]
    st.subheader("Inversão de gradientes")
    fixed = {True: "sim", False: "não", None: "n/d (uma rodada observada)"}.get(att.get("global_fixed"))
    labels = att.get("labels_effective", att.get("labels_assumption"))
    st.caption(f"Regime: {att.get('regime')} | rótulos: {labels} | "
               f"n_i = {att.get('num_samples')} | passos simulados: {att.get('local_steps')} "
               f"(exato: {att.get('simulation_exact')}) | modelo fixo: {fixed}")
    m = st.columns(5)
    pre = gi_panels(artifacts)
    per_sample = per_sample_quality(pre["cand_ssim"], pre["cand_truth"])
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
                   "do alvo (o fundo das imagens é preto). Reconstrução abaixo disso não mostra nada.")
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
        exact = att.get("imprint_exact_frac")
        q[0].metric("Imprint: amostras recuperadas", f"{round(rec * n_i)} de {n_i}" if n_i else f"{100 * rec:.0f}%",
                    help="SSIM >= 0,5 com atribuição um a um"
                         + (f"; cópias exatas (erro máximo abaixo de 1/255): {round(exact * n_i)} de {n_i}"
                            if exact is not None and n_i else ""))
        ips = per_sample_quality(pre["imp_ssim"], pre["imp_truth"])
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
            picked = best_distinct(pre["imp_ssim"], pre["imp_truth"], k=32, spread=True)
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
    panels = gi_panels(artifacts)
    ctrl = gi_panels(artifacts, prefix="gi_control__")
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
                                                               range=[w.SERIES[1], w.NEUTRAL]),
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
            st.altair_chart(w.line(lh, "iteração", "perda", "Perda de casamento (1 - cosseno por camada)",
                                  "iteração", "perda (log)", log=True, height=170), width="stretch")
    if panels["cands"] is not None and len(panels["cands"]):
        picked = best_distinct(panels["cand_ssim"], panels["cand_truth"], k=16)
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
    if att.get("regime") == "aggregate":
        w.isolation_panel(run)
    w.xray(run)


def render_live(state: dict) -> None:
    imprint = state.get("imprint") or {}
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
            imgs = progress.decode_images(an.get("images"))
            if imgs is None:
                st.caption("Analítico: zero candidatos (sem camada densa com viés na entrada, ou sinal nulo).")
            else:
                st.image(w.mosaic_image(imgs, ncols=16, factor=2), width="content",
                         caption=f"Analítico (Phong et al. [7]): {an['count']} candidatos x = dW_j / db_j da "
                                 "primeira camada, os de maior |db_j| primeiro.")
        if im:
            imgs = progress.decode_images(im.get("images"))
            if imgs is not None:
                st.image(w.mosaic_image(imgs, ncols=16, factor=2), width="content",
                         caption=f"Imprint (servidor que adultera o modelo, Fowl et al. [18]): {im['count']} faixas "
                                 "de brilho com amostra; cada candidato é (dW_i - dW_i+1) / (db_i - db_i+1).")
        if mt and mt["last"]:
            ev = mt["last"]
            g1, g2, g3 = st.columns([2, 2, 3])
            rec = progress.decode_images(ev.get("images"))
            n = int(ev.get("n") or len(rec))
            g1.image(w.mosaic_image(rec, ncols=4, factor=2), width="content",
                     caption=f"Casamento: iteração {ev['it']} de {ev['iterations']}")
            if truth is not None and tag == "alvo":
                g2.image(w.mosaic_image(truth[:min(n, 16)], ncols=4, factor=2), width="content",
                         caption="Verdade (para comparar; a ordem não corresponde)")
            curve = pd.DataFrame(mt["curve"], columns=["iteração", "perda"])
            g3.altair_chart(w.line(curve, "iteração", "perda", "Perda de casamento (1 - cosseno por camada)", "iteração",
                                  "perda (log)", log=True, height=260,
                                  color=w.SERIES[0] if tag == "alvo" else w.SERIES[1]), width="stretch")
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


def findings(f: dict, att: dict | None, rounds=None, artifacts=None) -> list[dg.Finding]:
    out: list[dg.Finding] = []
    n, b = f.get("samples_per_client", 0), f.get("batch_size", 0)
    if b and n and b < n:
        out.append(dg.Finding("info", "Treino local em minilotes",
                           f"Lote {b} < {n} amostras: a ordem dos minilotes é desconhecida, então o "
                           "casamento simula o treino só aproximadamente. O analítico não depende disso."))
    if f.get("momentum"):
        out.append(dg.Finding("aviso", "SGD com momento",
                           "O casamento simula SGD sem momento; a simulação fica inexata."))
    if not att:
        return out
    panels = gi_panels(artifacts or {})
    per_sample = per_sample_quality(panels["cand_ssim"], panels["cand_truth"])
    a_rec = att.get("analytic_recovered_frac")
    # com o modelo adulterado, o analítico lê o delta do modelo fabricado: não é o servidor passivo
    if a_rec is not None and "analytic_ssim" in att and not att.get("model_manipulated"):
        gain = att.get("gain_analytic_ssim")
        txt = f"{100 * a_rec:.0f}% das amostras do alvo têm um candidato com SSIM >= 0,5"
        if per_sample:
            txt += f"; SSIM médio do melhor candidato por amostra {per_sample[0]:.2f}"
        if gain is not None:
            txt += f"; ganho sobre o controle {gain:+.2f}"
        good = a_rec >= 0.5 and (gain is None or gain > 0.05)
        title = ("Ataque analítico reconstruiu amostras" if good else
                 "Ataque analítico reconstruiu parte das amostras" if a_rec >= 0.15 else "Ataque analítico fraco")
        out.append(dg.Finding("ok" if good else "info", title, txt + "."))
    i_rec = att.get("imprint_recovered_frac")
    if i_rec is not None:
        n = att.get("num_samples")
        txt = (f"o servidor enviou uma primeira camada fabricada ({att.get('imprint_bins')} faixas de brilho) e "
               f"recuperou {round(i_rec * n) if n else f'{100 * i_rec:.0f}%'}"
               + (f" de {n}" if n else "") + " amostras")
        out.append(dg.Finding("ok" if i_rec >= 0.5 else "info", "Servidor que adultera o modelo (imprint)",
                           txt + ". Compare com o mesmo cenário sem adulterar o modelo "
                           "(preset vitrine_gi_imprint_passivo)."))
    if att.get("analytic_num_candidates") == 0 or (a_rec == 0 and att.get("analytic_ssim") is None):
        out.append(dg.Finding("info", "Analítico sem candidatos",
                           "Sem camada densa com viés na entrada (CNN/LoRA) ou sem sinal."))
    m = att.get("matching_ssim")
    if m is not None:
        blank = att.get("blank_ssim")
        gain = att.get("gain_matching_ssim")
        if blank is not None and m <= blank + 0.02:
            out.append(dg.Finding("aviso", "Casamento não supera a imagem em branco",
                               f"SSIM {m:.3f} contra {blank:.3f} de uma imagem vazia: o SSIM alto vem do "
                               "fundo preto do MNIST, não da reconstrução."))
        else:
            out.append(dg.Finding("ok" if (gain or 0) > 0.05 else "info", "Casamento de atualização",
                               f"SSIM {m:.3f}, {100 * att.get('matching_recovered_frac', 0):.0f}% recuperadas"
                               + (f", ganho {gain:+.3f} sobre o controle" if gain is not None else "") + "."))
    if att.get("mia_auc") is not None:
        auc, ctrl = att["mia_auc"], att.get("mia_auc_control")
        if ctrl is not None and auc - ctrl > 0.1:
            out.append(dg.Finding("ok", "Pertencimento: o servidor distingue membros",
                               f"AUC {auc:.3f} contra {ctrl:.3f} do controle (0,5 = acaso)."))
        else:
            out.append(dg.Finding("info", "Pertencimento sem vantagem clara",
                               f"AUC {auc:.3f}" + (f", controle {ctrl:.3f}" if ctrl is not None else "")
                               + " (0,5 = acaso)."))
    return out
