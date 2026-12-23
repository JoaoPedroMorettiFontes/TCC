"""Versão congelada dos resultados das suítes, versionada no git.

Copia, de cada suíte concluída, só os arquivos leves (rows.csv, summary.csv, stats.csv,
gains.csv) para resultados_suites/<suite>/ e grava resultados_suites/MANIFEST.sha256 com o hash
de cada arquivo. A interface usa essa cópia quando não houver TCC_SUITES_DIR nem
results/suites: um clone novo do repositório já mostra a página inicial e a aba de suítes.

Uso:
    python scripts/freeze_results.py                         # de results/suites
    python scripts/freeze_results.py --src <pasta das suítes>
    python scripts/freeze_results.py --check                 # confere os hashes da cópia
    python scripts/freeze_results.py --vitrine               # cópia leve das execuções vitrine_* (resultados_vitrine/)
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "resultados_suites"
FILES = ("rows.csv", "summary.csv", "stats.csv", "gains.csv")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def default_src() -> Path:
    p = ROOT / "results" / "suites"
    if p.exists():
        return p
    raise SystemExit("nenhuma pasta de suítes encontrada; use --src")


def freeze(src: Path, dest: Path = DEST) -> list[str]:
    if src.resolve() == dest.resolve():
        raise SystemExit("--src é a própria pasta congelada; congele a partir das pastas das suítes")
    copied = []
    for suite in sorted(p for p in src.iterdir() if p.is_dir() and not p.name.startswith("_")):
        if not (suite / "rows.csv").exists():
            continue  # suíte ainda em andamento
        (dest / suite.name).mkdir(parents=True, exist_ok=True)
        for name in FILES:
            if (suite / name).exists():
                shutil.copy2(suite / name, dest / suite.name / name)
                copied.append(f"{suite.name}/{name}")
    lines = [f"{sha256(dest / rel)}  {rel}" for rel in sorted(
        p.relative_to(dest).as_posix() for p in dest.rglob("*.csv"))]
    (dest / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return copied


VITRINE_DEST = ROOT / "resultados_vitrine"
RUN_FILES = ("summary.json", "attack_results.json", "config.yaml", "environment.json", "rounds.csv",
             "attack_artifacts.npz")


def _relative_paths(out: Path) -> None:
    """Troca caminhos absolutos por relativos em summary.json e config.yaml da cópia."""
    import json

    import yaml

    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    s["run"]["run_dir"] = f"resultados_vitrine/{out.name}"
    (out / "summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
    cfg_path = out / "config.yaml"
    if cfg_path.exists():
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        cfg.setdefault("experiment", {})["output_root"] = "results"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


def freeze_vitrine(results: Path = ROOT / "results", dest: Path = VITRINE_DEST) -> list[str]:
    """Cópia leve da execução mais recente de cada cenário vitrine_* (results/ fica fora do git).

    Copia só o que a vitrine e a aba Resultados leem; no lugar de observations.npz e
    ground_truth.npz (dezenas de MB), grava as tabelas que cada ataque calcula deles (light_tables)."""
    import sys

    sys.path.insert(0, str(ROOT))
    from experiments import catalog
    from ui import services as svc

    latest: dict[str, Path] = {}
    for run in sorted(results.glob("*__vitrine_*__seed*")):
        name = run.name.split("__")[1]
        if (run / "summary.json").exists() and name in catalog.config_files():  # cenário retirado não volta
            latest[name] = run  # ordem crescente: fica a mais recente
    if not latest:
        raise SystemExit(f"nenhuma execução vitrine_* em {results}; a cópia congelada foi mantida")
    if dest.exists():
        shutil.rmtree(dest)
    copied = []
    for name, run in sorted(latest.items()):
        out = dest / run.name
        out.mkdir(parents=True)
        for f in RUN_FILES:
            if (run / f).exists():
                shutil.copy2(run / f, out / f)
        _relative_paths(out)  # sem caminhos absolutos da máquina (nome de usuário) no repositório
        loaded = svc.load_run(run)
        for tables in catalog.analysis_hooks("light_tables"):
            for fname, df in tables(loaded).items():
                if not df.empty:
                    df.to_csv(out / fname, index=False)
        copied.append(run.name)
    lines = [f"{sha256(dest / rel)}  {rel}" for rel in sorted(
        p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file() and p.name != "MANIFEST.sha256")]
    (dest / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return copied


def check(dest: Path = DEST) -> list[str]:
    bad = []
    for line in (dest / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        digest, rel = line.split("  ", 1)
        if not (dest / rel).exists() or sha256(dest / rel) != digest:
            bad.append(rel)
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--vitrine", action="store_true",
                    help="copia as execuções vitrine_* de results/ para resultados_vitrine/")
    args = ap.parse_args(argv)
    if args.check:
        bad = check() + ([f"vitrine: {b}" for b in check(VITRINE_DEST)] if VITRINE_DEST.exists()
                         else ["vitrine: pasta resultados_vitrine ausente"])
        print("ok" if not bad else "divergentes: " + ", ".join(bad))
        return 1 if bad else 0
    if args.vitrine:
        copied = freeze_vitrine()
        print(f"{len(copied)} execuções de vitrine em {VITRINE_DEST}: " + ", ".join(copied))
        return 0
    src = Path(args.src) if args.src else default_src()
    copied = freeze(src)
    print(f"{len(copied)} arquivos de {src} em {DEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
