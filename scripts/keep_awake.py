"""Impede a suspensão do Windows enquanto um processo (ou este script) estiver rodando.

Uso:
    python scripts/keep_awake.py --pid 1234     # mantém acordado até o processo 1234 terminar

Usa SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED), o mesmo pedido que players
de vídeo fazem: não altera as configurações de energia, a tela pode apagar normalmente, e o
pedido some quando o processo que o fez termina. Em outros sistemas não faz nada.
"""

from __future__ import annotations

import argparse
import sys
import time

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def prevent_sleep() -> bool:
    """Pede ao Windows para não suspender enquanto o processo atual viver. True se aplicado."""
    if sys.platform != "win32":
        return False
    import ctypes

    return bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))


def allow_sleep() -> None:
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)


def _alive(pid: int) -> bool:
    try:
        import psutil

        return psutil.pid_exists(pid)
    except ImportError:  # sem psutil: confia no laço até ser interrompido
        return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True, help="processo a acompanhar")
    ap.add_argument("--interval", type=float, default=60.0)
    args = ap.parse_args(argv)
    ok = prevent_sleep()
    print(f"suspensão bloqueada: {ok}; acompanhando pid {args.pid}", flush=True)
    try:
        while _alive(args.pid):
            time.sleep(args.interval)
    finally:
        allow_sleep()
    print("processo terminou; suspensão liberada", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
