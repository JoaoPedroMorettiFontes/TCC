"""Comparações estatísticas não paramétricas entre condições experimentais."""

from __future__ import annotations

import numpy as np
from scipy.stats import mannwhitneyu


def bootstrap_median_ci(values, n_boot: int = 2000, level: float = 0.95, seed: int = 0):
    """Intervalo de confiança percentil (bootstrap) para a mediana; (nan, nan) se n < 2.

    Reamostra os valores com reposição n_boot vezes (semente fixa: resultado reprodutível) e
    toma os quantis (1 - level) / 2 e (1 + level) / 2 das medianas reamostradas.
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    meds = np.median(v[rng.integers(0, len(v), size=(n_boot, len(v)))], axis=1)
    alpha = (1 - level) / 2
    return float(np.quantile(meds, alpha)), float(np.quantile(meds, 1 - alpha))


def holm(p_values) -> np.ndarray:
    """P-valores ajustados por Holm-Bonferroni (controla a taxa de erro da família).

    Ordena os m p-valores, multiplica o k-ésimo menor por (m - k + 1), impõe monotonia e
    corta em 1. Usado quando várias condições são comparadas com a mesma referência.
    """
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def wilcoxon_gain(diffs) -> dict:
    """Teste de Wilcoxon de postos sinalizados para um ganho pareado (ataque - controle).

    Pareado por semente: mesma execução, mesmas amostras do alvo. H0: mediana do ganho = 0.
    Diferenças nulas são descartadas (zero_method="wilcox"); sem diferenças não nulas, p = 1.
    """
    from scipy.stats import wilcoxon

    d = np.asarray(diffs, dtype=np.float64)
    d = d[np.isfinite(d)]
    nonzero = d[d != 0]
    out = {"n": int(len(d)), "median_gain": float(np.median(d)) if len(d) else float("nan"),
           "frac_positive": float(np.mean(d > 0)) if len(d) else float("nan")}
    if len(nonzero) == 0:
        out["p_value"] = 1.0
    else:
        out["p_value"] = float(wilcoxon(nonzero).pvalue)
    return out


def mann_whitney(a, b, alternative: str = "two-sided") -> dict:
    """Teste U de Mann-Whitney (metodologia do artigo SBSeg 2025) entre duas amostras.

    Retorna estatística, p-valor, tamanhos e o efeito de superioridade comum
    (probabilidade de um valor de `a` exceder um de `b`, com empates = 0.5).
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        raise ValueError("amostras vazias")
    res = mannwhitneyu(a, b, alternative=alternative)
    return {
        "u": float(res.statistic),
        "p_value": float(res.pvalue),
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "common_language_effect": float(res.statistic / (len(a) * len(b))),
    }
