"""Leituras de uma execução com isolamento (sem Streamlit): evolução do erro, matriz P e tabela por cliente."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ui.viz import load_npz


def isolation_evolution(run: dict, target: int | None = None) -> pd.DataFrame:
    """Posto de P e erro do isolamento a cada rodada acumulada (após o congelamento).

    Recalcula G_hat = pinv(P[:k]) A[:k] para k = 1..K a partir de observations.npz e
    compara com a contribuição média real (ground_truth.npz). Mostra a transição abrupta
    quando P atinge posto completo.
    """
    obs = load_npz(run["dir"], "observations.npz")
    gt = load_npz(run["dir"], "ground_truth.npz")
    if not obs or not gt:
        # cópia versionada (resultados_vitrine/): a curva vem pré-calculada, sem os .npz pesados
        pre = Path(run["dir"]) / "isolation_evolution.csv"
        return pd.read_csv(pre) if pre.exists() else pd.DataFrame()
    freeze = int(((run.get("config") or {}).get("server") or {}).get("freeze_after_round") or 0)
    mask = obs["rounds"] >= freeze
    A, P = obs["A"][mask], obs["P"][mask]
    gmask = gt["round_indices"] >= freeze
    G, M = gt["G_post"][gmask], gt["M_post"][gmask]
    truths = {}
    for cid in range(min(G.shape[1], P.shape[1])):
        if M[:, cid].any():
            truths[cid] = G[M[:, cid], cid].mean(axis=0)
    if target is None:
        target = (run.get("attack") or {}).get("target_client", 0)
    rows = []
    for k in range(1, len(A) + 1):
        Pk = P[:k]
        g_hat = np.linalg.pinv(Pk) @ A[:k]
        errs = {cid: float(np.linalg.norm(g_hat[cid] - t) / (np.linalg.norm(t) or 1.0))
                for cid, t in truths.items()}
        rows.append({"rodadas": k, "posto": int(np.linalg.matrix_rank(Pk)),
                     "erro_alvo": errs.get(int(target), np.nan),
                     "erro_medio": float(np.mean(list(errs.values()))) if errs else np.nan})
    return pd.DataFrame(rows)


def participation_long(run: dict) -> pd.DataFrame:
    """Matriz P em formato longo (rodada, cliente, peso) para o mapa de calor."""
    obs = load_npz(run["dir"], "observations.npz")
    if not obs:
        pre = Path(run["dir"]) / "participation.csv"  # cópia versionada, pré-calculada
        return pd.read_csv(pre) if pre.exists() else pd.DataFrame()
    P, rounds = obs["P"], obs["rounds"]
    return pd.DataFrame([{"rodada": int(r), "cliente": int(c), "peso": float(P[i, c])}
                         for i, r in enumerate(rounds) for c in range(P.shape[1])])


def isolation_table(attack: dict) -> pd.DataFrame:
    """Recuperação por cliente (isolamento): erro relativo L2 e cosseno."""
    rows = [{"cliente": int(cid), **vals} for cid, vals in (attack.get("per_client") or {}).items()]
    return pd.DataFrame(rows).sort_values("cliente").reset_index(drop=True) if rows else pd.DataFrame()


def light_tables(run: dict) -> dict[str, pd.DataFrame]:
    """O que a cópia versionada (scripts/freeze_results.py --vitrine) guarda no lugar dos .npz."""
    return {"isolation_evolution.csv": isolation_evolution(run), "participation.csv": participation_long(run)}
