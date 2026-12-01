"""Diagnóstico automático de uma execução, em linguagem direta.

Três perguntas, nesta ordem:
  1. a rede aprendeu? (acurácia contra o acaso, perda que diverge, neurônios mortos)
  2. as condições do ataque valeram? (modelo global fixo para o isolamento, posto de P,
     simulação exata do treino local)
  3. o ataque funcionou? (sempre contra os controles: outro cliente e imagem em branco)

Serve às abas Ao vivo (fatos do evento "setup" e das rodadas recebidas até agora) e
Resultados (config.yaml, rounds.csv e attack_results.json). Nada aqui roda ataque ou treino:
só lê o que a execução registrou. Limiares são heurísticos e estão escritos em cada mensagem.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

LEVELS = ("erro", "aviso", "ok", "info")


@dataclass
class Finding:
    level: str   # "erro" | "aviso" | "ok" | "info"
    title: str
    text: str = ""


# =========================================================================== fatos
def facts_from_config(cfg: dict) -> dict:
    data, tr = cfg.get("data") or {}, cfg.get("training") or {}
    srv, atk = cfg.get("server") or {}, cfg.get("attack") or {}
    defense = cfg.get("defense") or {"name": "none"}
    return {
        "num_classes": int((cfg.get("model") or {}).get("num_classes", 10)),
        "num_clients": int(data.get("num_clients", 0) or 0),
        "samples_per_client": int(data.get("samples_per_client", 0) or 0),
        "batch_size": int(data.get("batch_size", 16) or 16),
        "local_epochs": int(tr.get("local_epochs", 1) or 1),
        "lr": float(tr.get("lr", 0.1) or 0.0),
        "momentum": float(tr.get("momentum", 0.0) or 0.0),
        "rounds": int(tr.get("rounds", 0) or 0),
        "observation": srv.get("observation", "individual"),
        "keep_global_fixed": bool(srv.get("keep_global_fixed", False)),
        "freeze_after_round": int(srv.get("freeze_after_round") or 0),
        "participation": (cfg.get("participation") or {}).get("mode", "full"),
        "defense": defense.get("name", "none"),
        "dp_noise": float((defense.get("dp") or {}).get("noise_scale", 0.0) or 0.0),
        "attack": atk.get("name", "none"),
        "model": (cfg.get("model") or {}).get("name", "mlp"),
        "activation": (cfg.get("model") or {}).get("activation", "relu"),
    }


def facts_from_setup(setup: dict) -> dict:
    sizes = setup.get("client_sizes") or [0]
    defense = setup.get("defense") or {"name": "none"}
    model = setup.get("model") or {}
    return {
        "num_classes": int(model.get("num_classes", 10)),
        "num_clients": int(setup.get("num_clients", len(sizes))),
        "samples_per_client": int(np.median(sizes)) if sizes else 0,
        "batch_size": int(setup.get("batch_size", 16) or 16),
        "local_epochs": int(setup.get("local_epochs", 1) or 1),
        "lr": float(setup.get("lr", 0.1) or 0.0),
        "momentum": float(setup.get("momentum", 0.0) or 0.0),
        "rounds": int(setup.get("rounds", 0) or 0),
        "observation": setup.get("observation", "individual"),
        "keep_global_fixed": bool(setup.get("keep_global_fixed", False)),
        "freeze_after_round": int(setup.get("freeze_after_round") or 0),
        "participation": setup.get("participation", "full"),
        "defense": defense.get("name", "none"),
        "dp_noise": float((defense.get("dp") or {}).get("noise_scale", 0.0) or 0.0),
        "attack": setup.get("attack", "none"),
        "model": model.get("name", "mlp"),
        "activation": model.get("activation", "relu"),
    }


def steps_per_round(f: dict) -> int:
    """Passos de SGD que cada cliente dá por rodada: épocas x ceil(n / lote)."""
    n, b = max(1, f.get("samples_per_client") or 1), max(1, f.get("batch_size") or 1)
    return int(f.get("local_epochs", 1)) * int(math.ceil(n / min(b, n)))


def divergence_risk(f: dict) -> str | None:
    """Heurística a priori (antes de treinar). Calibrada na MLP do MNIST desta plataforma:
    lr 0,25 com lote 1 e 10 épocas matou a rede (acurácia 0,10); com lote 16 treinou (0,85)."""
    lr, b = f.get("lr", 0.1), f.get("batch_size", 16)
    if lr >= 1.0:
        return f"taxa de aprendizado {lr:g} muito alta para SGD: risco de divergência"
    if b <= 4 and lr >= 0.1:
        return (f"lote {b} com taxa {lr:g}: cada passo usa {b} amostra(s) e o gradiente é ruidoso; "
                f"com {steps_per_round(f)} passos por rodada a rede tende a divergir "
                "(neurônios ReLU morrem). Use lote maior ou taxa menor (ex.: 0,01 a 0,05)")
    return None


# =========================================================================== 1. treino
def _series(df: pd.DataFrame, col: str) -> np.ndarray:
    if df is None or df.empty or col not in df:
        return np.zeros(0)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)


def training_findings(f: dict, rounds: pd.DataFrame, live: bool = False) -> list[Finding]:
    acc = _series(rounds, "test_accuracy")
    loss = _series(rounds, "test_loss")
    out: list[Finding] = []
    if not len(acc):
        risk = divergence_risk(f)
        if risk:
            out.append(Finding("aviso", "Risco de divergência", risk))
        return out
    chance = 1.0 / max(1, f.get("num_classes", 10))
    if loss.size and not np.isfinite(loss).all():
        first = int(np.argmax(~np.isfinite(loss)))
        out.append(Finding("erro", "O treino divergiu (perda NaN ou infinita)",
                           f"A perda deixou de ser finita na rodada {first}. Reduza a taxa de "
                           "aprendizado ou aumente o lote."))
        return out
    n = len(acc)
    best, last = float(np.nanmax(acc)), float(acc[-1])
    if f.get("keep_global_fixed"):
        out.append(Finding("info", "Modelo global fixo por desenho",
                           f"O servidor descarta os agregados desde a rodada 0, então a acurácia "
                           f"fica em {last:.3f} (a do modelo inicial) em todas as rodadas. Os clientes "
                           "treinam, mas nada entra no modelo global. Para treinar e depois atacar, use "
                           "Congelar modelo global após a rodada."))
        return out
    trained = n if not f.get("freeze_after_round") else min(n, f["freeze_after_round"] + 1)
    min_rounds = 10 if live else 5  # ao vivo, as primeiras rodadas podem ficar no acaso legitimamente
    if trained >= min_rounds and best < chance + 0.05:
        why = [f"a acurácia nunca passou de {best:.3f}, o acaso é {chance:.2f}"]
        if loss.size and abs(float(loss[-1]) - math.log(f.get("num_classes", 10))) < 0.1:
            why.append(f"a perda ficou em {loss[-1]:.3f} = ln({f.get('num_classes', 10)}), "
                       "a de um modelo que prevê todas as classes com a mesma probabilidade")
        risk = divergence_risk(f)
        if risk:
            why.append(risk)
        out.append(Finding("erro", f"A rede {'ainda ' if live else ''}não aprendeu",
                           f"Após {trained} rodadas, " + "; ".join(why) + ". Qualquer ataque sobre "
                           "este modelo mede um modelo inútil: compare com a imagem em branco."))
    elif trained >= min_rounds and last < best - 0.15:
        out.append(Finding("aviso", "A acurácia caiu durante o treino",
                           f"Chegou a {best:.3f} e terminou em {last:.3f}: instabilidade, em geral taxa de "
                           "aprendizado alta demais para o lote."))
    elif best >= chance + 0.05:
        msg = f"Acurácia {last:.3f} (acaso: {chance:.2f})"
        if f.get("freeze_after_round") and n > f["freeze_after_round"] + 1:
            msg += (f"; congelada após a rodada {f['freeze_after_round']} de propósito, para o delta de "
                    "cada cliente se repetir")
        good = best >= chance + 0.15
        out.append(Finding("ok" if good else "info", "A rede aprendeu" if good else "A rede aprendeu pouco",
                           msg + "."))
    # senão: poucas rodadas e ainda no acaso; cedo para um veredito
    if loss.size >= 3 and np.isfinite(loss).all() and loss[-1] > 1.5 * loss[0] and loss[-1] > 1.0:
        out.append(Finding("aviso", "A perda no teste subiu",
                           f"De {loss[0]:.3f} para {loss[-1]:.3f}: sobreajuste ou divergência."))
    return out


# =========================================================================== 2. condições
def _aggregate_regime(f: dict, att: dict | None) -> bool:
    if att and att.get("regime"):
        return att["regime"] == "aggregate"
    return f.get("observation") == "aggregate" and f.get("attack") != "none"


def condition_findings(f: dict, att: dict | None = None, rounds: pd.DataFrame | None = None) -> list[Finding]:
    out: list[Finding] = []
    atk = f.get("attack", "none")
    if atk == "none":
        return out
    fixed = f.get("keep_global_fixed") or f.get("freeze_after_round")
    uses_iso = atk == "contribution_isolation" or _aggregate_regime(f, att)
    if uses_iso:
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
            out.append(Finding("erro", "Condição 1 violada: o modelo global não estava fixo",
                               txt + ". Marque Congelar modelo global após a rodada (ex.: 30)."))
        if f.get("participation") == "full":
            out.append(Finding("aviso", "Participação completa: P tem posto 1",
                               "Todos participam juntos em toda rodada; o servidor nunca separa um "
                               "cliente dos outros. É o controle negativo do isolamento."))
        if att and att.get("P_rank") is not None and att.get("num_clients_observed"):
            if att["P_rank"] < att["num_clients_observed"]:
                out.append(Finding("aviso", "Posto de P incompleto",
                                   f"Posto {att['P_rank']} de {att['num_clients_observed']} clientes: "
                                   "faltam rodadas ou composições distintas."))
        if fixed and err is not None and err < 1e-6:
            out.append(Finding("ok", "Isolamento exato",
                               f"Erro relativo {err:.1e}: o servidor recuperou o delta do alvo a partir "
                               "só dos agregados."))
    if atk == "gradient_inversion":
        n, b = f.get("samples_per_client", 0), f.get("batch_size", 0)
        if b and n and b < n:
            out.append(Finding("info", "Treino local em minilotes",
                               f"Lote {b} < {n} amostras: a ordem dos minilotes é desconhecida, então o "
                               "casamento simula o treino só aproximadamente. O analítico não depende disso."))
        if f.get("momentum"):
            out.append(Finding("aviso", "SGD com momento",
                               "O casamento simula SGD sem momento; a simulação fica inexata."))
    if f.get("defense") == "dp_local" and f.get("dp_noise", 0) > 0:
        out.append(Finding("info", "Privacidade diferencial ativa",
                           f"Ruído sigma {f['dp_noise']:g} no delta: espere reconstruções piores."))
    return out


# =========================================================================== 3. resultado
def per_sample_quality(cand_ssim, cand_truth) -> tuple[float, int, int] | None:
    """Média, sobre as amostras reais, do SSIM do melhor candidato analítico de cada uma.

    É a qualidade que se vê na galeria; a métrica analytic_ssim do ataque é a média sobre todos
    os candidatos (inclui misturas de amostras) e fica abaixo dela.
    Retorna (média, amostras com algum candidato, total distinto)."""
    if cand_ssim is None or cand_truth is None or not len(cand_ssim):
        return None
    truth = np.asarray(cand_truth).reshape(len(cand_ssim), -1)
    best: dict[bytes, float] = {}
    for s, t in zip(np.asarray(cand_ssim, dtype=float), truth):
        key = np.round(t, 3).tobytes()
        best[key] = max(best.get(key, -1.0), float(s))
    vals = np.array(list(best.values()))
    return float(vals.mean()), int((vals >= 0.5).sum()), int(len(vals))


def outcome_findings(f: dict, att: dict | None, per_sample: tuple | None = None) -> list[Finding]:
    if not att:
        return []
    out: list[Finding] = []
    name = att.get("attack")
    if name == "gradient_inversion":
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
            out.append(Finding("ok" if good else "info", title, txt + "."))
        i_rec = att.get("imprint_recovered_frac")
        if i_rec is not None:
            n = att.get("num_samples")
            txt = (f"o servidor enviou uma primeira camada fabricada ({att.get('imprint_bins')} faixas de brilho) e "
                   f"recuperou {round(i_rec * n) if n else f'{100 * i_rec:.0f}%'}"
                   + (f" de {n}" if n else "") + " amostras")
            out.append(Finding("ok" if i_rec >= 0.5 else "info", "Servidor que adultera o modelo (imprint)",
                               txt + ". Compare com o mesmo cenário sem adulterar o modelo "
                               "(preset vitrine_gi_imprint_passivo)."))
        if att.get("analytic_num_candidates") == 0 or (a_rec == 0 and att.get("analytic_ssim") is None):
            out.append(Finding("info", "Analítico sem candidatos",
                               "Sem camada densa com viés na entrada (CNN/LoRA) ou sem sinal."))
        m = att.get("matching_ssim")
        if m is not None:
            blank = att.get("blank_ssim")
            gain = att.get("gain_matching_ssim")
            if blank is not None and m <= blank + 0.02:
                out.append(Finding("aviso", "Casamento não supera a imagem em branco",
                                   f"SSIM {m:.3f} contra {blank:.3f} de uma imagem vazia: o SSIM alto vem do "
                                   "fundo preto do MNIST, não da reconstrução."))
            else:
                out.append(Finding("ok" if (gain or 0) > 0.05 else "info", "Casamento de atualização",
                                   f"SSIM {m:.3f}, {100 * att.get('matching_recovered_frac', 0):.0f}% recuperadas"
                                   + (f", ganho {gain:+.3f} sobre o controle" if gain is not None else "") + "."))
    if name == "model_inversion":
        s, blank = att.get("mean_ssim_loss"), att.get("mean_ssim_blank")
        if s is not None and blank is not None and abs(s - blank) < 0.01:
            out.append(Finding("aviso", "A inversão devolveu o equivalente a uma imagem em branco",
                               f"SSIM {s:.3f} igual ao da imagem vazia ({blank:.3f}): a otimização não "
                               "produziu traço nenhum (modelo sem sinal, ou a rede não aprendeu)."))
        gain = att.get("gain_ssim_loss")
        if gain is not None:
            out.append(Finding("info" if abs(gain) < 0.02 else "ok", "Ganho sobre o controle",
                               f"{gain:+.4f}: " + ("a imagem reflete o modelo global (a classe), não os "
                                                   "dados do cliente. Resultado negativo válido."
                                                   if abs(gain) < 0.02 else "há sinal específico do cliente.")))
    if att.get("mia_auc") is not None:
        auc, ctrl = att["mia_auc"], att.get("mia_auc_control")
        if ctrl is not None and auc - ctrl > 0.1:
            out.append(Finding("ok", "Pertencimento: o servidor distingue membros",
                               f"AUC {auc:.3f} contra {ctrl:.3f} do controle (0,5 = acaso)."))
        else:
            out.append(Finding("info", "Pertencimento sem vantagem clara",
                               f"AUC {auc:.3f}" + (f", controle {ctrl:.3f}" if ctrl is not None else "")
                               + " (0,5 = acaso)."))
    if name == "contribution_isolation":
        err = att.get("mean_rel_l2_post")
        if err is not None and err > 1e-6 and not any(x.title.startswith("Condição 1") for x in out):
            out.append(Finding("aviso", "Isolamento inexato", f"Erro relativo médio {err:.2g}."))
    return out


def diagnose(f: dict, rounds: pd.DataFrame | None, att: dict | None = None,
             per_sample: tuple | None = None, live: bool = False) -> list[Finding]:
    rounds = rounds if rounds is not None else pd.DataFrame()
    train = training_findings(f, rounds, live=live)
    outcome = outcome_findings(f, att, per_sample)
    if any(x.level == "erro" for x in train):
        # com a rede inútil, "ganho zero" não é resultado negativo do ataque: é ausência de modelo
        outcome = [x for x in outcome if x.title != "Ganho sobre o controle"]
    found = train + condition_findings(f, att, rounds) + outcome
    order = {lvl: i for i, lvl in enumerate(LEVELS)}
    return sorted(found, key=lambda x: order.get(x.level, 9))
