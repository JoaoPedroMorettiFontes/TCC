"""Suites de experimentos: condições x sementes, extração de métricas e estatística.

Uma suite (experiments/suites/*.yaml) define uma configuração base, uma lista de
condições (cada uma com sobrescritas em notação pontuada) e o número de sementes.
Este módulo contém a lógica pura (sobrescritas, extração de linha, agregação,
comparação Mann-Whitney); a execução paralela fica em scripts/run_suite.py.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.stats import bootstrap_median_ci, holm, mann_whitney, wilcoxon_gain

# colunas de eficiência de rounds.csv cuja média por execução é registrada
EFFICIENCY_COLUMNS = [
    "local_train_time_s",
    "defense_time_s",
    "aggregate_time_s",
    "decrypt_time_s",
    "ciphertext_bytes_mean",
    "ckks_numeric_error_rel",
    "secure_agg_comm_bytes",
    "secure_agg_time_s",
    "upload_bytes_per_client",
    "process_rss_mb",
]

# métricas comparadas por padrão entre condições
DEFAULT_STATS_METRICS = [
    "final_accuracy",
    "target_client_accuracy",
    "mean_ssim_loss",
    "mean_ssim_naive",
    "mean_rel_l2_post",
    "target_rel_l2_post",
]


def apply_overrides(cfg: dict, overrides: dict | None) -> dict:
    """Cópia de `cfg` com chaves pontuadas aplicadas (ex.: {"training.rounds": 20})."""
    out = copy.deepcopy(cfg)
    for dotted, value in (overrides or {}).items():
        node = out
        keys = dotted.split(".")
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value
    return out


def _is_scalar(v) -> bool:
    return isinstance(v, (int, float, bool)) and not (isinstance(v, float) and math.isnan(v))


def extract_row(summary: dict, run_dir: Path | None = None) -> dict:
    """Linha plana de métricas a partir de summary.json (e rounds.csv, se existir)."""
    row: dict = {}
    final = summary.get("final", {})
    row["final_accuracy"] = final.get("accuracy")
    row["wall_time_s"] = summary.get("run", {}).get("wall_time_s")
    if summary.get("run", {}).get("peak_rss_mb") is not None:
        row["peak_rss_mb"] = summary["run"]["peak_rss_mb"]
    attack = summary.get("attack") or {}
    target = attack.get("target_client")
    client_acc = final.get("client_accuracy") or {}
    if client_acc:
        key = str(target if target is not None else 0)
        row["target_client_accuracy"] = client_acc.get(key)
    for k, v in attack.items():
        if _is_scalar(v):
            row[k] = v
    for k, v in (attack.get("target_metrics") or {}).items():
        if _is_scalar(v):
            row[f"target_{k}"] = v
    if run_dir is not None and (Path(run_dir) / "rounds.csv").exists():
        rounds = pd.read_csv(Path(run_dir) / "rounds.csv")
        for col in EFFICIENCY_COLUMNS:
            if col in rounds.columns and rounds[col].notna().any():
                row[f"eff_{col}"] = float(rounds[col].mean())
    return row


def summarize(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Mediana, média, desvio e quartis por condição, para cada métrica presente."""
    rows = []
    for cond, sub in df.groupby("condition", sort=False):
        entry = {"condition": cond, "n": int(len(sub))}
        for m in metrics:
            if m in sub and sub[m].notna().any():
                v = sub[m].dropna().astype(float)
                ci_low, ci_high = bootstrap_median_ci(v.values)
                entry.update(
                    {
                        f"{m}_median": float(v.median()),
                        f"{m}_ci95_low": ci_low,
                        f"{m}_ci95_high": ci_high,
                        f"{m}_mean": float(v.mean()),
                        f"{m}_std": float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
                        f"{m}_q1": float(v.quantile(0.25)),
                        f"{m}_q3": float(v.quantile(0.75)),
                    }
                )
        rows.append(entry)
    return pd.DataFrame(rows)


def gain_tests(df: pd.DataFrame, min_n: int = 3) -> pd.DataFrame:
    """Wilcoxon pareado de cada coluna gain_* por condição, com Holm entre as condições."""
    rows = []
    for metric in [c for c in df.columns if c.startswith("gain_")]:
        for cond, sub in df.groupby("condition", sort=False):
            vals = sub[metric].dropna()
            if len(vals) < min_n:
                continue
            rows.append({"condition": cond, "metric": metric, **wilcoxon_gain(vals.values)})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = np.nan
        for metric, idx in out.groupby("metric").groups.items():
            out.loc[idx, "p_holm"] = holm(out.loc[idx, "p_value"].values)
    return out


def references(suite: dict) -> dict[str, str]:
    """{condição: condição de referência}. A chave `reference` de uma condição vale mais que a da suíte."""
    return {c["name"]: c.get("reference") or suite["reference"] for c in suite["conditions"]
            if c.get("reference") or suite.get("reference")}


def compare_suite(df: pd.DataFrame, suite: dict, metrics: list[str], min_n: int = 3) -> pd.DataFrame:
    """compare_to_reference para a suíte inteira, com a referência de cada condição.

    Com mais de uma referência, a correção de Holm continua valendo para a suíte toda: é refeita, por
    métrica, sobre todas as comparações.
    """
    by_ref: dict[str, list[str]] = {}
    for cond, ref in references(suite).items():
        by_ref.setdefault(ref, []).append(cond)
    parts = [compare_to_reference(df[df["condition"].isin([ref, *conds])], ref, metrics, min_n)
             for ref, conds in by_ref.items()]
    parts = [p for p in parts if not p.empty]
    if len(parts) < 2:
        return parts[0] if parts else pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    _holm_by_metric(out)
    return out


def _holm_by_metric(out: pd.DataFrame) -> None:
    """Preenche p_holm e mw_p_holm: correção de Holm entre as condições, em cada métrica."""
    out["p_holm"] = np.nan
    out["mw_p_holm"] = np.nan
    for _, idx in out.groupby("metric").groups.items():
        out.loc[idx, "p_holm"] = holm(out.loc[idx, "p_value"].values)
        out.loc[idx, "mw_p_holm"] = holm(out.loc[idx, "mw_p_value"].values)


def compare_to_reference(
    df: pd.DataFrame, reference: str, metrics: list[str], min_n: int = 3
) -> pd.DataFrame:
    """Cada condição contra a de referência, por métrica.

    Teste principal (p_value, p_holm): Wilcoxon pareado por semente quando as duas condições
    têm sementes em comum (mesma partição, mesmo alvo e mesma inicialização em cada semente);
    sem sementes em comum, Mann-Whitney. As colunas mw_* guardam sempre o Mann-Whitney entre
    as duas amostras, o teste do artigo SBSeg 2025, para comparação com ele.
    """
    from scipy.stats import wilcoxon

    ref = df[df["condition"] == reference]
    rows = []
    for cond in df["condition"].unique():
        if cond == reference:
            continue
        cur = df[df["condition"] == cond]
        for m in metrics:
            if m not in df:
                continue
            a, b = ref[m].dropna().astype(float), cur[m].dropna().astype(float)
            if len(a) < min_n or len(b) < min_n:
                continue
            if np.allclose(a.values, a.values[0]) and np.allclose(b.values, a.values[0]):
                continue  # amostras idênticas e constantes: teste não informativo
            mw = mann_whitney(a, b)
            entry = {
                "reference": reference,
                "condition": cond,
                "metric": m,
                "median_ref": float(a.median()),
                "median_cond": float(b.median()),
                "n_a": mw["n_a"],
                "n_b": mw["n_b"],
                "common_language_effect": mw["common_language_effect"],
                "mw_p_value": mw["p_value"],
            }
            pares = None
            if "seed" in df.columns:
                sa = ref.dropna(subset=[m]).drop_duplicates("seed").set_index("seed")[m]
                sb = cur.dropna(subset=[m]).drop_duplicates("seed").set_index("seed")[m]
                comuns = sa.index.intersection(sb.index)
                if len(comuns) >= min_n:
                    pares = (sb.loc[comuns].astype(float) - sa.loc[comuns].astype(float)).values
            if pares is not None:
                nz = pares[pares != 0]
                entry.update(test="wilcoxon_pareado", n_pairs=int(len(pares)),
                             median_diff=float(np.median(pares)),
                             p_value=float(wilcoxon(nz).pvalue) if len(nz) else 1.0)
            else:
                entry.update(test="mann_whitney", n_pairs=0, median_diff=float("nan"),
                             p_value=mw["p_value"])
            rows.append(entry)
    out = pd.DataFrame(rows)
    if not out.empty:
        # correção de Holm por métrica: várias condições comparadas com a mesma referência
        _holm_by_metric(out)
    return out
