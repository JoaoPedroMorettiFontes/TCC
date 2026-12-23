"""Leituras dos resultados da inversão de gradientes (sem Streamlit): reconstruções, pertencimento e
a matriz do que sobrevive a cada proteção (suítes gi_regimes e mia_regimes)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ui import viz


def gi_panels(artifacts: dict, prefix: str = "gi__") -> dict:
    """Painéis da inversão de gradientes a partir de attack_artifacts.npz."""
    def get(key):
        arr = artifacts.get(prefix + key)
        return None if arr is None else np.asarray(arr)

    return {
        "truth": artifacts.get("gi__truth"),
        "recon": get("matching__recon"),
        "recon_truth": get("matching__truth"),
        "pair_ssim": get("matching__pair_ssim"),
        "trajectory": get("matching__trajectory"),
        "loss_history": get("matching__loss_history"),
        "cands": get("analytic__cands"),
        "cand_truth": get("analytic__best_truth"),
        "cand_ssim": get("analytic__cand_ssim"),
        "imp_cands": get("imprint__cands"),
        "imp_truth": get("imprint__best_truth"),
        "imp_ssim": get("imprint__cand_ssim"),
    }


def membership_scores(artifacts: dict) -> pd.DataFrame:
    """Escores do pertencimento (queda de perda) em formato longo: grupo, delta e escore.

    Grupos: membros (amostras de treino do alvo) e não membros (teste), para o delta do alvo e,
    se houver, para o delta de outro cliente (controle). Vazio em execuções antigas."""
    rows = []
    for prefix, who in (("mia__", "delta do alvo"), ("mia_control__", "delta de outro cliente (controle)")):
        for key, group in (("member_scores", "membros (treino do alvo)"), ("nonmember_scores", "não membros")):
            arr = artifacts.get(prefix + key)
            if arr is not None:
                rows += [{"delta": who, "grupo": group, "escore": float(v)} for v in np.asarray(arr).ravel()]
    return pd.DataFrame(rows, columns=["delta", "grupo", "escore"])


def best_distinct(scores, truths, k: int = 16, spread: bool = False) -> np.ndarray:
    """Índices de k candidatos, um por amostra real distinta, do melhor escore para o pior.

    spread=False: os k melhores. spread=True: k escolhidos a intervalos regulares no ranking
    inteiro (do melhor ao pior), para uma amostra representativa quando há mais amostras que
    colunas; a ordem por escore agrupa classes (o gradiente depende do rótulo) e os k melhores
    podem sair todos do mesmo dígito."""
    scores = np.asarray(scores) if scores is not None else np.zeros(0)
    picked, seen = [], []
    for i in np.argsort(-scores, kind="stable"):
        t = np.asarray(truths[i])
        if not any(np.array_equal(t, s) for s in seen):
            seen.append(t)
            picked.append(int(i))
        if len(picked) == k and not spread:
            break
    if spread and len(picked) > k:
        picked = [picked[j] for j in np.unique(np.linspace(0, len(picked) - 1, k).round().astype(int))]
    return np.array(picked, dtype=int)


def aligned_reconstructions(artifacts: dict, k: int = 8) -> dict | None:
    """Colunas alinhadas por amostra real: verdade, melhor candidato analítico e reconstrução do
    casamento pareada à mesma amostra (ou None onde o método não a recuperou).

    Ordem: amostras com melhor candidato analítico primeiro (ou melhor par do casamento, se o
    analítico não rodou). Devolve truth [m, 784], analytic/matching [m, 784] com NaN onde falta,
    e os SSIMs correspondentes."""
    p = gi_panels(artifacts)
    truths, a_img, a_s = [], [], []
    # a ordem das colunas vem do imprint (se houver: recupera mais amostras) ou do analítico
    has_imprint = p["imp_cands"] is not None and len(p["imp_cands"]) > 0
    primary = ("imp_cands", "imp_truth", "imp_ssim") if has_imprint else ("cands", "cand_truth", "cand_ssim")
    if p[primary[0]] is not None and len(p[primary[0]]):
        for i in best_distinct(p[primary[2]], p[primary[1]], k=k, spread=True):
            truths.append(np.asarray(p[primary[1]][i], dtype=np.float64).ravel())
    best_by_truth = {}
    if p["cands"] is not None and len(p["cands"]):
        for c, t, sc in zip(p["cands"], p["cand_truth"], p["cand_ssim"]):
            key = np.round(np.asarray(t, dtype=np.float64).ravel(), 3).tobytes()
            if sc > best_by_truth.get(key, (None, -9))[1]:
                best_by_truth[key] = (np.asarray(c, dtype=np.float64).ravel(), float(sc))
        for t in truths:
            hit = best_by_truth.get(np.round(t, 3).tobytes())
            a_img.append(hit[0] if hit else np.full(t.shape, np.nan))
            a_s.append(hit[1] if hit else float("nan"))
    i_img, i_s = [], []
    if primary[0] == "imp_cands":
        best_imp = {}
        for c, t, sc in zip(p["imp_cands"], p["imp_truth"], p["imp_ssim"]):
            key = np.round(np.asarray(t, dtype=np.float64).ravel(), 3).tobytes()
            if sc > best_imp.get(key, (None, -9))[1]:
                best_imp[key] = (np.asarray(c, dtype=np.float64).ravel(), float(sc))
        for t in truths:
            hit = best_imp.get(np.round(t, 3).tobytes())
            i_img.append(hit[0] if hit else np.full(t.shape, np.nan))
            i_s.append(hit[1] if hit else float("nan"))
    m_by_truth = {}
    if p["recon"] is not None and p["recon_truth"] is not None:
        for r, t, s in zip(p["recon"], p["recon_truth"], p["pair_ssim"]):
            m_by_truth[np.round(np.asarray(t, dtype=np.float64).ravel(), 3).tobytes()] = (
                np.asarray(r, dtype=np.float64).ravel(), float(s))
        if not truths:  # sem analítico: ordena pelos pares do casamento
            order = np.argsort(-np.asarray(p["pair_ssim"]))[:k]
            truths = [np.asarray(p["recon_truth"][i], dtype=np.float64).ravel() for i in order]
    if not truths:
        return None
    nan = np.full(len(truths[0]), np.nan)
    m_img, m_s = [], []
    for t in truths:
        hit = m_by_truth.get(np.round(t, 3).tobytes())
        m_img.append(hit[0] if hit else nan)
        m_s.append(hit[1] if hit else float("nan"))
    return {"truth": np.stack(truths),
            "analytic": np.stack(a_img) if a_img else None, "analytic_ssim": np.array(a_s),
            "imprint": np.stack(i_img) if i_img else None, "imprint_ssim": np.array(i_s),
            "matching": np.stack(m_img) if m_by_truth else None, "matching_ssim": np.array(m_s)}


def candidates_for_truths(artifacts: dict, truths: np.ndarray, method: str = "analytic") -> tuple | None:
    """Melhor candidato de `method` (de outra execução) para cada amostra real dada, na mesma ordem.

    Serve para pôr, na mesma coluna, a reconstrução de duas execuções sobre os mesmos dados (ex.:
    imprint x servidor passivo, mesma semente e partição). Devolve (imagens [m, d] com NaN onde não
    há candidato, SSIMs) ou None se a outra execução não tem esse método."""
    p = gi_panels(artifacts)
    key = {"analytic": ("cands", "cand_truth", "cand_ssim"), "imprint": ("imp_cands", "imp_truth", "imp_ssim")}
    c, t, s = (p[k] for k in key[method])
    if c is None or not len(c):
        return None
    best = {}
    for ci, ti, si in zip(c, t, s):
        k = np.round(np.asarray(ti, dtype=np.float64).ravel(), 3).tobytes()
        if si > best.get(k, (None, -9))[1]:
            best[k] = (np.asarray(ci, dtype=np.float64).ravel(), float(si))
    imgs, ss = [], []
    for tr in np.asarray(truths, dtype=np.float64):
        hit = best.get(np.round(tr.ravel(), 3).tobytes())
        imgs.append(hit[0] if hit else np.full(tr.size, np.nan))
        ss.append(hit[1] if hit else float("nan"))
    return np.stack(imgs), np.array(ss)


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


SURVIVAL_LABELS = {
    "ind_frozen": "servidor vê o delta (referência)",
    "ind_evolving": "servidor vê o delta, modelo evoluindo (artigo)",
    "agg_random_k3": "agregação segura, grupos aleatórios",
    "agg_pairs_active": "agregação segura, servidor ativo (pares)",
    "agg_pairs_he": "CKKS, servidor ativo (pares)",
    "agg_batch_partition": "lotes fixos, servidor passivo",
    "agg_batch_partition_active": "lotes fixos, servidor ativo",
    "agg_pairs_dp0.002": "DP sigma=0,002 + servidor ativo",
    "agg_full_negative": "participação completa",
}


def survival_matrix(root: Path | None = None) -> pd.DataFrame:
    """O que sobrevive a cada proteção: mediana por regime das suites gi_regimes e mia_regimes.

    Colunas (formato longo): regime, medida, valor (0 a 1) e texto. Medidas: "isolamento"
    (1 - erro do isolamento; 1 quando o servidor vê o delta), "amostras recuperadas" (fração
    com SSIM >= 0,5, ataque analítico) e "pertencimento" (2 (AUC - max(AUC do controle, 0,5)):
    0 quando o ataque não supera o acaso nem o controle). O controle importa na participação
    completa: a AUC fica acima do acaso, mas igual à do controle, pois o vazamento é da
    federação e não do cliente. Vazio se nenhuma das suites existir.
    """
    base = Path(root or viz.SUITES_DIR)
    rows = []
    for suite, cols in (("gi_regimes", ("recovery_rel_l2_post", "analytic_recovered_frac")),
                        ("mia_regimes", ("mia_auc",))):
        p = base / suite / "rows.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        for cond, sub in df.groupby("condition", sort=False):
            label = SURVIVAL_LABELS.get(cond, cond)
            if "recovery_rel_l2_post" in cols:
                # erro contra o delta LIMPO do alvo (pré-defesa) quando disponível: sob DP, o
                # erro pós-defesa mede a distância à média dos vetores já ruidosos
                col = "recovery_rel_l2_pre" if "recovery_rel_l2_pre" in sub else "recovery_rel_l2_post"
                vals = sub[col].dropna()
                err = float(vals.median()) if len(vals) else np.nan
                val = 1.0 if not np.isfinite(err) else float(np.clip(1 - err, 0, 1))
                rows.append({"regime": label, "medida": "delta do alvo obtido", "valor": val,
                             "texto": "vê direto" if not np.isfinite(err) else f"erro {err:.1e}"})
                rec = sub["analytic_recovered_frac"].median()
                rows.append({"regime": label, "medida": "amostras recuperadas", "valor": float(rec),
                             "texto": f"{100 * rec:.0f}%"})
            if "mia_auc" in cols and "mia_auc" in sub:
                auc = sub["mia_auc"].median()
                ctrl = sub["mia_auc_control"].median() if "mia_auc_control" in sub else np.nan
                floor = max(ctrl, 0.5) if np.isfinite(ctrl) else 0.5
                text = f"{auc:.2f}" if not np.isfinite(ctrl) else f"{auc:.2f} (controle {ctrl:.2f})"
                rows.append({"regime": label, "medida": "pertencimento (AUC)",
                             "valor": float(np.clip(2 * (auc - floor), 0, 1)), "texto": text})
    return pd.DataFrame(rows)


def survival_styler(surv: pd.DataFrame):
    """Tabela (regime x medida) com o texto de cada célula e fundo vermelho pela intensidade."""
    from matplotlib import colormaps
    from matplotlib.colors import to_hex

    cols = [c for c in ("delta do alvo obtido", "amostras recuperadas", "pertencimento (AUC)")
            if c in set(surv["medida"])]
    order = list(dict.fromkeys(surv["regime"]))
    text = surv.pivot(index="regime", columns="medida", values="texto").reindex(order)[cols]
    vals = surv.pivot(index="regime", columns="medida", values="valor").reindex(order)[cols]
    cmap = colormaps["Reds"]

    def colors(_):
        out = pd.DataFrame("", index=text.index, columns=text.columns)
        for r in text.index:
            for c in text.columns:
                v = vals.loc[r, c]
                if pd.notna(v):
                    fg = "white" if v > 0.55 else "#2c3e50"
                    out.loc[r, c] = f"background-color: {to_hex(cmap(0.1 + 0.85 * v))}; color: {fg}"
        return out

    return text.fillna("-").style.apply(colors, axis=None)


# --------------------------------------------------------------------------- figuras do texto
def figures(out_root: Path, fig_dir: Path) -> list[Path]:
    """vitrine.png (execuções vitrine_gi_*) e gi_galeria.png (demo_gi_*); só as que têm execuções."""
    made = (showcase_figure(out_root, fig_dir / "vitrine.png"), gallery_figure(out_root, fig_dir / "gi_galeria.png"))
    return [m for m in made if m is not None]


def showcase_figure(out_root: Path, fig_path: Path) -> Path | None:
    """Uma faixa por cenário com reconstruções: real, analítico, casamento (mesma amostra por coluna)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bands = []
    for name, label in (("vitrine_gi_individual", "servidor vê o delta"),
                        ("vitrine_gi_secure_agg", "agregação segura\n+ isolamento"),
                        ("vitrine_gi_dp", "com DP no delta"),
                        ("vitrine_gi_imprint", "servidor adultera\no modelo (64 amostras)")):
        found = sorted(out_root.glob(f"*__{name}__seed*"))
        if not found or not (found[-1] / "attack_artifacts.npz").exists():
            continue
        grid = aligned_reconstructions(dict(np.load(found[-1] / "attack_artifacts.npz")), k=8)
        if grid is None:
            continue
        bands.append((f"{label}\nreal", grid["truth"], None))
        if grid.get("imprint") is not None:
            bands.append(("imprint", grid["imprint"], grid["imprint_ssim"]))
            # referência honesta: o mesmo cenário sem adulterar o modelo (o analítico da própria
            # execução opera sobre o delta adulterado e não representa o servidor passivo)
            passive = sorted(out_root.glob(f"*__{name}_passivo__seed*"))
            if passive and (passive[-1] / "attack_artifacts.npz").exists():
                hit = candidates_for_truths(dict(np.load(passive[-1] / "attack_artifacts.npz")), grid["truth"])
                if hit is not None:
                    bands.append(("servidor passivo\n(mesmo cenário)", hit[0], hit[1]))
        elif grid["analytic"] is not None:
            bands.append(("analítico", grid["analytic"], grid["analytic_ssim"]))
        if grid["matching"] is not None:
            bands.append(("casamento", grid["matching"], grid["matching_ssim"]))
    if not bands:
        return None
    k = max(len(b[1]) for b in bands)
    fig, axes = plt.subplots(len(bands), k, figsize=(1.25 * k, 1.4 * len(bands)))
    axes = np.atleast_2d(axes)
    for r, (label, imgs, scores) in enumerate(bands):
        for c in range(k):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(imgs) and np.isfinite(imgs[c]).all():
                ax.imshow(np.asarray(imgs[c]).reshape(28, 28), cmap="gray", vmin=0, vmax=1)
                if scores is not None and np.isfinite(scores[c]):
                    ax.set_title(f"{scores[c]:.2f}", fontsize=7, pad=1)
        axes[r, 0].text(-0.15, 0.5, label, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=7)
    fig.suptitle("Vitrine: amostras do cliente-alvo e o que o servidor reconstrói (número = SSIM)", fontsize=9)
    fig.tight_layout(rect=(0.12, 0, 1, 0.96))
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    return fig_path


def gallery_figure(out_root: Path, fig_path: Path, k: int = 8) -> Path | None:
    """Amostras reais e reconstruções das execuções demo_gi_* (scripts/demo_runs.py)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for name, label in (("demo_gi_individual", "servidor vê o delta"),
                        ("demo_gi_secure_agg", "agregação segura + isolamento"),
                        ("demo_gi_paper_model", "modelo do artigo (h=10, n=50)")):
        found = sorted(out_root.glob(f"*__{name}__seed*"))
        d = found[-1] if found else None
        if d is None or not (d / "attack_artifacts.npz").exists():
            continue
        art = np.load(d / "attack_artifacts.npz")
        if "gi__analytic__cands" in art and len(art["gi__analytic__cands"]):
            # uma coluna por amostra real distinta: o melhor candidato que a recupera
            cs, cands, truth = (art["gi__analytic__cand_ssim"], art["gi__analytic__cands"],
                                art["gi__analytic__best_truth"])
            picked, seen = [], []
            for i in np.argsort(-cs):
                if not any(np.array_equal(truth[i], t) for t in seen):
                    seen.append(truth[i])
                    picked.append(i)
                if len(picked) == k:
                    break
            picked = np.array(picked)
            rows.append((f"{label}\nreal", truth[picked], None))
            rows.append(("analítico\n(dW_j / db_j)", cands[picked], cs[picked]))
        if "gi__matching__recon" in art:
            ssim = art["gi__matching__pair_ssim"]
            order = np.argsort(-ssim)[:k]
            rows.append(("real", art["gi__matching__truth"][order], None))
            rows.append(("casamento de\natualização", art["gi__matching__recon"][order], ssim[order]))
    if not rows:
        return None
    fig, axes = plt.subplots(len(rows), k, figsize=(1.3 * k, 1.45 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, (label, imgs, scores) in enumerate(rows):
        for c in range(k):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(imgs):
                ax.imshow(np.asarray(imgs[c]).reshape(28, 28), cmap="gray", vmin=0, vmax=1)
                if scores is not None:
                    ax.set_title(f"{scores[c]:.2f}", fontsize=7, pad=1)
        axes[r, 0].text(-0.15, 0.5, label, transform=axes[r, 0].transAxes, ha="right",
                        va="center", fontsize=7)
    fig.suptitle("Inversão de gradientes: amostras reais e reconstruções (número = SSIM)", fontsize=9)
    fig.tight_layout(rect=(0.12, 0, 1, 0.96))
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    return fig_path
