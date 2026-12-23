"""Visualizações e leitura de suites para a interface, sem dependência de Streamlit.

Dois grupos de funções (todas testáveis por pytest):
  - imagens: mosaicos de reconstruções, mapas divergentes de deltas (raio X da atualização);
  - suites: listagem, leitura, grades de capacidade e curvas de DP; diagrama do modelo de
    ameaça (DOT) e seções do guia.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from experiments import catalog

ROOT = Path(__file__).resolve().parents[1]
GUIDE_PATH = ROOT / "docs" / "guia_completo.md"


def default_suites_dir() -> Path:
    """TCC_SUITES_DIR, senão results/suites (se tiver alguma suíte concluída), senão a
    cópia versionada resultados_suites/ (scripts/freeze_results.py)."""
    env = os.environ.get("TCC_SUITES_DIR")
    if env:
        return Path(env)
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


# =========================================================================== registros pesados
def load_npz(run_dir: Path, name: str) -> dict:
    p = Path(run_dir) / name
    return dict(np.load(p, allow_pickle=False)) if p.exists() else {}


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


# =========================================================================== suites
def list_suites(root: Path | None = None) -> list[str]:
    """Suites com rows.csv no diretório de resultados (ignora pastas iniciadas por _).

    Ordem: as do núcleo, depois as de cada extensão e, por fim, pastas sem YAML conhecido."""
    base = Path(root or SUITES_DIR)
    if not base.exists():
        return []
    found = sorted(p.name for p in base.iterdir()
                   if p.is_dir() and not p.name.startswith("_") and (p / "rows.csv").exists())
    known = list(catalog.suite_files())
    return sorted(found, key=lambda n: known.index(n) if n in known else len(known))


def _suite_file(name: str) -> Path | None:
    return catalog.suite_files().get(name)


def suite_expected_runs(name: str) -> int | None:
    """Execuções previstas de uma suite: soma, por condição, das sementes (a condição pode sobrescrever)."""
    p = _suite_file(name)
    if p is None:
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
    p = _suite_file(name)
    if p is None:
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

    spec_path = _suite_file(name)
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8")) if spec_path else {}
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
            and not pd.api.types.is_bool_dtype(rows[c]) and rows[c].notna().any()]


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
