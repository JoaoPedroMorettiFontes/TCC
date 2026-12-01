"""Reproduz todos os resultados do TCC com um único comando (Etapa 6).

Uso:
    python scripts/reproduzir_tudo.py --root D:/tcc_results --workers 5          # completo (~20 h)
    python scripts/reproduzir_tudo.py --root D:/tcc_teste --workers 4 --rapido   # 2 sementes (~1 h)

Passos: (1) testes automatizados; (2) todas as suites de experiments/suites (fila com retomada;
uma suite interrompida continua de onde parou); (3) relatório (tabelas com Mann-Whitney e
Wilcoxon ajustados por Holm, figuras) em <saída>; (4) execuções de demonstração e galeria.
A validação com o Flower (Linux/WSL) fica à parte: ver README.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> int:
    print("\n>>", " ".join(cmd), flush=True)
    # sem o PYTHONPATH que algum .pth do ambiente possa ter injetado (ver run_queue.py)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    return subprocess.call(cmd, cwd=ROOT, env=env)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="pasta das saídas das suites")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rapido", action="store_true", help="2 sementes por condição (conferência)")
    ap.add_argument("--figuras", default=None, help="pasta das figuras (padrão: <root>/figuras)")
    ap.add_argument("--pular-testes", action="store_true")
    args = ap.parse_args(argv)
    py = sys.executable
    figs = args.figuras or str(Path(args.root) / "figuras")

    if not args.pular_testes and run([py, "-m", "pytest", "-q", "-p", "no:warnings"]) != 0:
        print("testes falharam; abortando")
        return 1
    queue = [py, "scripts/run_queue.py", "--all", "--root", args.root, "--workers", str(args.workers)]
    if args.rapido:
        queue += ["--seeds", "2"]
    code = run(queue)
    run([py, "scripts/make_report.py", "--results", args.root, "--out", figs])
    run([py, "scripts/demo_runs.py", "--figure", str(Path(figs) / "gi_galeria.png")])
    print(f"\nconcluído (fila: código {code}). Tabelas e figuras em {figs}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
