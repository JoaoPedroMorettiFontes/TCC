"""Visualizações e leitura de suites para a interface, sem dependência de Streamlit.

Três grupos de funções (todas testáveis por pytest):
  - imagens: mosaicos de reconstruções, mapas divergentes de deltas (raio X da atualização);
  - isolamento: evolução do posto de P e do erro a cada rodada acumulada, matriz P longa;
  - suites: listagem, leitura, grades de capacidade e curvas de DP; diagrama do modelo de
    ameaça (DOT) e seções do guia.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SUITE_DEFS_DIR = ROOT / "experiments" / "suites"
GUIDE_PATH = ROOT / "docs" / "guia_completo.md"


def default_suites_dir() -> Path:
    """TCC_SUITES_DIR, senão D:/tcc_results, senão results/suites (se tiver alguma suíte
    concluída), senão a cópia versionada resultados_suites/ (scripts/freeze_results.py)."""
    env = os.environ.get("TCC_SUITES_DIR")
    if env:
        return Path(env)
    d = Path("D:/tcc_results")
    if d.exists():
        return d
    local = ROOT / "results" / "suites"
    frozen = ROOT / "resultados_suites"
    if local.exists() and (any(local.glob("*/rows.csv")) or not frozen.exists()):
        return local
    return frozen if frozen.exists() else local


SUITES_DIR = default_suites_dir()


# =========================================================================== imagens
def mosaic(images, ncols: int = 8, shape=(28, 28), pad: int = 2, fill: float = 1.0) -> np.ndarray:
    """Junta imagens achatadas [k, d] numa grade 2D (valores em [0, 1]); vazio -> 1x1."""
    imgs = np.asarray(images, dtype=np.float64) if images is not None else np.zeros(0)
    if imgs.size == 0:
        return np.full((1, 1), fill)
    imgs = imgs.reshape(-1, *shape)
    k = len(imgs)
    ncols = max(1, min(ncols, k))
    nrows = int(np.ceil(k / ncols))
    h, w = shape
    out = np.full((nrows * (h + pad) + pad, ncols * (w + pad) + pad), fill)
    for i, img in enumerate(imgs):
        r, c = divmod(i, ncols)
        y, x = pad + r * (h + pad), pad + c * (w + pad)
        out[y:y + h, x:x + w] = np.clip(img, 0.0, 1.0)
    return out


def signed_rgb(arr: np.ndarray, vmax: float | None = None) -> np.ndarray:
    """Mapa divergente (azul negativo, branco zero, vermelho positivo) em RGB uint8."""
    from matplotlib import colormaps

    a = np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if vmax is None:
        # escala robusta: um pixel extremo não apaga o resto do quadro; quadro nulo fica branco
        mag = np.abs(a)
        vmax = float(np.percentile(mag, 99.5)) if mag.max() > 0 else 0.0
        vmax = vmax if vmax > 0 else float(mag.max())
    vmax = float(vmax) or 1.0
    norm = np.clip((a / vmax + 1.0) / 2.0, 0.0, 1.0)
    return (colormaps["RdBu_r"](norm)[..., :3] * 255).astype(np.uint8)


def signed_mosaic(rows: np.ndarray, ncols: int = 10, shape=(28, 28), pad: int = 2) -> np.ndarray:
    """Mosaico RGB de linhas com sinal (ex.: linhas de W1 do delta), cada uma na sua escala."""
    rows = np.asarray(rows, dtype=np.float64).reshape(-1, *shape)
    k = len(rows)
    ncols = max(1, min(ncols, k))
    nrows = int(np.ceil(k / ncols))
    h, w = shape
    out = np.full((nrows * (h + pad) + pad, ncols * (w + pad) + pad, 3), 255, dtype=np.uint8)
    for i, img in enumerate(rows):
        r, c = divmod(i, ncols)
        y, x = pad + r * (h + pad), pad + c * (w + pad)
        out[y:y + h, x:x + w] = signed_rgb(img)
    return out


def first_layer_rows(vector: np.ndarray, hidden: int, input_dim: int = 784):
    """(linhas de W1 [h, input_dim], viés b1 [h]) do vetor achatado de uma MLP."""
    v = np.asarray(vector, dtype=np.float64)
    w = v[: hidden * input_dim].reshape(hidden, input_dim)
    b = v[hidden * input_dim: hidden * input_dim + hidden]
    return w, b


def conv_filters(vector: np.ndarray, channels: int, kernel: int) -> np.ndarray:
    """Filtros [c, k, k] da primeira convolução (entrada de 1 canal) no vetor achatado de uma CNN."""
    v = np.asarray(vector, dtype=np.float64)
    return v[: channels * kernel * kernel].reshape(channels, kernel, kernel)


def upscale(img: np.ndarray, factor: int = 4) -> np.ndarray:
    """Amplia por repetição de pixels (imagens 28x28 ficam legíveis sem suavização)."""
    a = np.asarray(img)
    return np.repeat(np.repeat(a, factor, axis=0), factor, axis=1)


# =========================================================================== isolamento
def load_npz(run_dir: Path, name: str) -> dict:
    p = Path(run_dir) / name
    return dict(np.load(p, allow_pickle=False)) if p.exists() else {}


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


def target_delta(run: dict, client: int | None = None) -> np.ndarray | None:
    """Contribuição média real do cliente (ground_truth.npz, pós-defesa), para o raio X."""
    gt = load_npz(run["dir"], "ground_truth.npz")
    if not gt:
        return None
    if client is None:
        client = (run.get("attack") or {}).get("target_client", 0)
    if client >= gt["M_post"].shape[1] or not gt["M_post"][:, client].any():
        return None
    return gt["G_post"][gt["M_post"][:, client], client].mean(axis=0)


# =========================================================================== inversão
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


def threat_model_dot(cfg: dict) -> str:
    """Diagrama (DOT/Graphviz) do que circula e do que o servidor vê nesta configuração."""
    server = cfg.get("server") or {}
    defense = (cfg.get("defense") or {}).get("name", "none")
    attack = (cfg.get("attack") or {}).get("name", "none")
    obs = server.get("observation", "individual")
    active = bool(server.get("active_composition") or server.get("keep_global_fixed")
                  or server.get("freeze_after_round"))
    n = int(cfg["data"]["num_clients"])
    leak, safe = "#c0392b", "#7f8c8d"
    if defense == "dp_local":
        sigma = ((cfg.get("defense") or {}).get("dp") or {}).get("noise_scale", 0)
        sent, send_color = f"G_i + ruído (sigma={sigma})", leak
    elif defense == "he_ckks":
        sent, send_color = "cifra CKKS de G_i", safe
    elif defense == "secure_agg":
        sent, send_color = "G_i + máscara pareada", safe
    else:
        sent, send_color = "delta G_i em claro", leak
    model = cfg.get("model") or {}
    if model.get("name") == "lora_mlp":
        sent = f"adaptadores LoRA (r={model.get('rank', 4)}): " + sent
    if defense == "he_ckks":
        agg = "soma sobre cifras\\n+ decifração colaborativa (simulada)"
    elif defense == "secure_agg":
        agg = "soma mascarada\\n(máscaras se cancelam)"
    else:
        agg = "média ponderada FedAvg"
    sees = ["composição do grupo (P)", "modelo global", "n_i (pesos FedAvg)"]
    individual = obs == "individual" and defense not in ("he_ckks", "secure_agg")
    sees.append("cada delta G_i" if individual else "só o agregado A_r")
    role = "ATIVO" if active else "passivo"
    lines = [
        "digraph G {", "rankdir=LR;", 'bgcolor="transparent";',
        'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, '
        'fillcolor="#f4f6f7", color="#95a5a6"];',
        'edge [fontname="Helvetica", fontsize=10];',
        "subgraph cluster_c {", 'label="Clientes (dados locais)"; color="#bdc3c7"; fontname="Helvetica";',
    ]
    target = (cfg.get("attack") or {}).get("target_client", 0)
    shown = list(range(min(n, 4)))
    for c in shown:
        is_target = attack != "none" and c == target
        extra = ', fillcolor="#fdebd0"' if is_target else ""
        tag = " (alvo)" if is_target else ""
        lines.append(f'c{c} [label="cliente {c}{tag}"{extra}];')
    if n > len(shown):
        lines.append(f'cx [label="... ({n} no total)", style="dashed"];')
    lines.append("}")
    lines.append(f'agg [label="{agg}"];')
    lines.append(f'srv [label="servidor {role}\\nvê: ' + "\\n".join(sees) + '", fillcolor="#eaf2f8"];')
    for c in shown:
        lines.append(f'c{c} -> agg [label="{sent}", color="{send_color}", fontcolor="{send_color}"];')
    lines.append(f'agg -> srv [label="A_r = soma p_ri G_i", color="{leak}", fontcolor="{leak}"];')
    if server.get("model_manipulation"):
        lines.append('srv -> c0 [label="MODELO ADULTERADO\\n(primeira camada por faixas de brilho)", '
                     'style="bold", color="#c0392b", fontcolor="#c0392b"];')
    elif active:
        lines.append('srv -> c0 [label="composição escolhida /\\nmodelo congelado", style="dashed", '
                     'color="#2471a3", fontcolor="#2471a3"];')
    if attack != "none":
        methods = (cfg.get("attack") or {}).get("methods") or ["analytic", "matching"]
        gi_label = "inversão de gradientes\\n(" + ", ".join(
            {"analytic": "analítico", "matching": "casamento", "imprint": "imprint"}.get(m, m)
            for m in methods) + ")"
        names = {"contribution_isolation": "isolamento multi-rodada\\nG_hat = pinv(P) A",
                 "model_inversion": "inversão de modelo\\n(loss-based, naive)",
                 "gradient_inversion": gi_label}
        lines.append(f'atk [label="{names.get(attack, attack)}", shape=ellipse, '
                     f'fillcolor="#fadbd8", color="{leak}"];')
        lines.append('srv -> atk [style="bold"];')
    lines.append("}")
    return "\n".join(lines)


# =========================================================================== suites
def list_suites(root: Path | None = None) -> list[str]:
    """Suites com rows.csv no diretório de resultados (ignora pastas iniciadas por _)."""
    base = Path(root or SUITES_DIR)
    if not base.exists():
        return []
    return sorted(p.name for p in base.iterdir()
                  if p.is_dir() and not p.name.startswith("_") and (p / "rows.csv").exists())


def suite_expected_runs(name: str) -> int | None:
    """Execuções previstas de uma suite: soma, por condição, das sementes (a condição pode sobrescrever)."""
    p = SUITE_DEFS_DIR / f"{name}.yaml"
    if not p.exists():
        return None
    spec = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    seeds = int(spec.get("seeds", 1))
    return sum(int(c.get("seeds", seeds)) for c in spec.get("conditions") or [])


def queue_status(root: Path | None = None) -> list[dict]:
    """Suites em andamento ou pendentes no diretório (rows.jsonl sem rows.csv): feitas x previstas."""
    base = Path(root or SUITES_DIR)
    if not base.exists():
        return []
    out = []
    for d in sorted(base.iterdir()):
        if not d.is_dir() or d.name.startswith("_") or (d / "rows.csv").exists():
            continue
        rows = d / "rows.jsonl"
        done = sum(1 for line in rows.read_text(encoding="utf-8", errors="ignore").splitlines()
                   if line.strip()) if rows.exists() else 0
        out.append({"suite": d.name, "feitas": done, "previstas": suite_expected_runs(d.name)})
    return out


def queue_log_tail(root: Path | None = None, lines: int = 3) -> list[str]:
    p = Path(root or SUITES_DIR) / "_queue.log"
    if not p.exists():
        return []
    return p.read_text(encoding="utf-8", errors="ignore").splitlines()[-lines:]


def suite_description(name: str) -> str:
    """Comentários de cabeçalho do YAML da suite (a pergunta que ela responde)."""
    p = SUITE_DEFS_DIR / f"{name}.yaml"
    if not p.exists():
        return ""
    lines = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            break
        lines.append(line.lstrip("#").strip())
    return " ".join(lines)


def load_suite(name: str, root: Path | None = None) -> dict:
    base = Path(root or SUITES_DIR) / name

    def read(fname):
        p = base / fname
        try:
            return pd.read_csv(p) if p.exists() else pd.DataFrame()
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    spec_path = SUITE_DEFS_DIR / f"{name}.yaml"
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8")) if spec_path.exists() else {}
    rows = read("rows.csv")
    if not rows.empty and (spec or {}).get("conditions"):
        present = set(rows["condition"].astype(str))
        order = [c["name"] for c in spec["conditions"] if c["name"] in present]
        order += sorted(present - set(order))
        rows["condition"] = pd.Categorical(rows["condition"].astype(str), order, ordered=True)
        rows = rows.sort_values(["condition", "seed"]).reset_index(drop=True)
        rows["condition"] = rows["condition"].astype(str)
    return {"rows": rows, "summary": read("summary.csv"), "stats": read("stats.csv"),
            "spec": spec or {}, "description": suite_description(name)}


def numeric_metrics(rows: pd.DataFrame) -> list[str]:
    return [c for c in rows.columns if c != "seed" and pd.api.types.is_numeric_dtype(rows[c])
            and rows[c].notna().any()]


def capacity_grid(rows: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Mediana de `metric` por (largura h, amostras n) a partir de condições 'h{h}_n{n}'."""
    if rows.empty or metric not in rows:
        return pd.DataFrame()
    parsed = rows["condition"].astype(str).str.extract(r"^h(?P<h>\d+)_n(?P<n>\d+)$")
    if parsed.isna().all().all():
        return pd.DataFrame()
    df = pd.concat([rows[[metric]], parsed], axis=1).dropna()
    df[["h", "n"]] = df[["h", "n"]].astype(int)
    return df.groupby(["h", "n"])[metric].median().reset_index()


def dp_curves(rows: pd.DataFrame, metric: str) -> pd.DataFrame:
    """(forma, sigma, mediana, q1, q3) a partir de condições '<forma>_dp<sigma>'."""
    if rows.empty or metric not in rows:
        return pd.DataFrame()
    parsed = rows["condition"].astype(str).str.extract(r"^(?P<forma>.+)_dp(?P<sigma>[0-9.eE-]+)$")
    if parsed.isna().all().all():
        return pd.DataFrame()
    df = pd.concat([rows[[metric]], parsed], axis=1).dropna()
    df["sigma"] = df["sigma"].astype(float)
    # só faz sentido como curva: alguma forma de observação com ao menos dois níveis de ruído
    if df.groupby("forma")["sigma"].nunique().max() < 2:
        return pd.DataFrame()
    g = df.groupby(["forma", "sigma"])[metric]
    return pd.DataFrame({"mediana": g.median(), "q1": g.quantile(0.25),
                         "q3": g.quantile(0.75)}).reset_index()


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
    base = Path(root or SUITES_DIR)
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
                err = sub["recovery_rel_l2_post"].median() if "recovery_rel_l2_post" in sub else np.nan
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


# =========================================================================== guia
def guide_text(path: Path = GUIDE_PATH) -> str:
    p = Path(path)
    return p.read_text(encoding="utf-8") if p.exists() else "docs/guia_completo.md ainda não existe."


def guide_sections(path: Path = GUIDE_PATH) -> list[tuple[str, str]]:
    """Seções de nível 2 (## ...) do guia: [(título, texto)], para navegação na interface."""
    text = guide_text(path)
    sections: list[tuple[str, str]] = []
    title, buf = "Abertura", []
    in_code = False
    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        if line.startswith("## ") and not in_code:
            if any(s.strip() for s in buf):
                sections.append((title, "\n".join(buf)))
            title, buf = line[3:].strip(), [line]
        else:
            buf.append(line)
    if any(s.strip() for s in buf):
        sections.append((title, "\n".join(buf)))
    return sections
