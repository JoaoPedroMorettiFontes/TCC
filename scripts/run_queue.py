"""Executa várias suites em sequência, com retomada automática em caso de falha.

Uso:
    python scripts/run_queue.py gi_regimes gi_capacity --root D:/tcc_results --workers 5
    python scripts/run_queue.py --all --root D:/tcc_results

Cada suite roda via scripts/run_suite.py (paralela e retomável). Se um processo cair
(por exemplo, falta de memória derrubando o pool), a suite é reiniciada até --retries
vezes e continua de onde parou. O progresso vai para <root>/_queue.log.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITES_DIR = ROOT / "experiments" / "suites"


def log(path: Path, msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("suites", nargs="*")
    ap.add_argument("--all", action="store_true", help="todas as suites de experiments/suites")
    ap.add_argument("--root", required=True, help="diretório de saída (uma pasta por suite)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--seeds", type=int, help="sobrescreve o número de sementes (teste rápido)")
    ap.add_argument("--after-pid", type=int, help="espera este processo (outra fila) terminar")
    args = ap.parse_args(argv)
    if args.after_pid:
        import psutil

        while psutil.pid_exists(args.after_pid):
            time.sleep(60)

    names = sorted(p.stem for p in SUITES_DIR.glob("*.yaml")) if args.all else args.suites
    # Nesta máquina, gstreamer_bundle.pth define PYTHONPATH (site-packages na frente) no
    # processo pai; os filhos herdariam e importariam o pathlib.py obsoleto do site-packages
    # no lugar da biblioteca padrão. Os filhos rodam sem esse PYTHONPATH.
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    logfile = root / "_queue.log"
    # sem isso o Windows suspende de madrugada e a fila para (aconteceu em 2026-11-15)
    sys.path.insert(0, str(ROOT / "scripts"))
    from keep_awake import prevent_sleep

    log(logfile, f"suspensão bloqueada enquanto a fila roda: {prevent_sleep()}")
    failed = []
    for name in names:
        cmd = [sys.executable, str(ROOT / "scripts" / "run_suite.py"),
               str(SUITES_DIR / f"{name}.yaml"), "--out", str(root / name),
               "--workers", str(args.workers)]
        if args.seeds:
            cmd += ["--seeds", str(args.seeds)]
        for attempt in range(1, args.retries + 1):
            t0 = time.perf_counter()
            log(logfile, f"início {name} (tentativa {attempt})")
            code = subprocess.call(cmd, cwd=ROOT, env=env)
            log(logfile, f"fim {name} código={code} em {time.perf_counter() - t0:.0f}s")
            if code == 0:
                break
        else:
            failed.append(name)
    log(logfile, f"fila concluída; falhas: {failed or 'nenhuma'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
