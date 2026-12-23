"""Diagnóstico automático de uma execução, em linguagem direta.

Três perguntas, nesta ordem:
  1. a rede aprendeu? (acurácia contra o acaso, perda que diverge, neurônios mortos)
  2. as condições do ataque valeram? (modelo global fixo para o isolamento, posto de P,
     simulação exata do treino local)
  3. o ataque funcionou? (sempre contra os controles: outro cliente e imagem em branco)

Serve às abas Ao vivo (fatos do evento "setup" e das rodadas recebidas até agora) e
Resultados (config.yaml, rounds.csv e attack_results.json). Nada aqui roda ataque ou treino:
só lê o que a execução registrou. Limiares são heurísticos e estão escritos em cada mensagem.
As perguntas 2 e 3 são respondidas por quem implementa cada ataque (findings, no interface.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from experiments import catalog

LEVELS = ("erro", "aviso", "ok", "info")
GAIN_TITLE = "Ganho sobre o controle"  # omitido quando a própria rede não aprendeu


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
        "visible_clients": [int(c) for c in srv.get("visible_clients") or []],
        "target_client": int(atk.get("target_client") or 0),
        "keep_global_fixed": bool(srv.get("keep_global_fixed", False)),
        "freeze_after_round": int(srv.get("freeze_after_round") or 0),
        "participation": (cfg.get("participation") or {}).get("mode", "full"),
        "defense": defense.get("name", "none"),
        "dp_noise": float((defense.get("dp") or {}).get("noise_scale", 0.0) or 0.0),
        "attack": atk.get("name", "none"),
        "attack_regime": atk.get("regime", "auto"),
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
        "visible_clients": [int(c) for c in setup.get("visible_clients") or []],
        "target_client": int(setup.get("target_client") or 0),
        "keep_global_fixed": bool(setup.get("keep_global_fixed", False)),
        "freeze_after_round": int(setup.get("freeze_after_round") or 0),
        "participation": setup.get("participation", "full"),
        "defense": defense.get("name", "none"),
        "dp_noise": float((defense.get("dp") or {}).get("noise_scale", 0.0) or 0.0),
        "attack": setup.get("attack", "none"),
        "attack_regime": setup.get("attack_regime") or "auto",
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


# =========================================================================== 2 e 3. defesa e ataque
def defense_findings(f: dict) -> list[Finding]:
    if f.get("defense") == "dp_local" and f.get("dp_noise", 0) > 0:
        return [Finding("info", "Privacidade diferencial ativa",
                        f"Ruído sigma {f['dp_noise']:g} no delta: espere reconstruções piores.")]
    return []


def _uses_isolation(f: dict, att: dict | None) -> bool:
    if att and att.get("regime"):
        return att["regime"] == "aggregate"
    hidden = f.get("observation") == "aggregate" or (
        f.get("observation") == "partial" and f.get("target_client", 0) not in f.get("visible_clients", []))
    return hidden and f.get("attack_regime", "auto") in ("auto", "aggregate")


def attack_findings(f: dict, att: dict | None = None, rounds: pd.DataFrame | None = None,
                    artifacts: dict | None = None) -> list[Finding]:
    """Condições e resultado do ataque, na leitura de quem o implementa.

    Cada ataque com painéis próprios traz `findings` no seu interface.py; se ele usou o delta
    isolado dos agregados, entram também as condições do isolamento.
    """
    name = f.get("attack", "none")
    if name in (None, "none"):
        return []
    comp = catalog.attacks(include_disabled=True).get(name)
    isolator = catalog.provider("isolate_updates")
    out: list[Finding] = []
    if isolator is not None and isolator.name != name and _uses_isolation(f, att):
        mod = catalog.interface_of(isolator)
        if hasattr(mod, "isolation_findings"):
            out += mod.isolation_findings(f, att, rounds)
    mod = catalog.interface_of(comp)
    if hasattr(mod, "findings"):
        out += mod.findings(f, att, rounds, artifacts)
    return out


def diagnose(f: dict, rounds: pd.DataFrame | None, att: dict | None = None,
             artifacts: dict | None = None, live: bool = False) -> list[Finding]:
    rounds = rounds if rounds is not None else pd.DataFrame()
    train = training_findings(f, rounds, live=live)
    attack = attack_findings(f, att, rounds, artifacts)
    if any(x.level == "erro" for x in train):
        # com a rede inútil, "ganho zero" não é resultado negativo do ataque: é ausência de modelo
        attack = [x for x in attack if x.title != GAIN_TITLE]
    order = {lvl: i for i, lvl in enumerate(LEVELS)}
    return sorted(train + defense_findings(f) + attack, key=lambda x: order.get(x.level, 9))
