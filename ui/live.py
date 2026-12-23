"""Execuções acompanhadas ao vivo: disparo em segundo plano, estado e leitura dos eventos.

Sem dependência de Streamlit (testável por pytest). Cada execução disparada pela interface
ganha um diretório results/_live/<data>__<nome>/ com:
  config.yaml   configuração efetiva
  events.jsonl  eventos de progresso (experiments/progress.py), escritos pelo processo
  run.log       saída padrão e de erro do processo
  job.json      pid, horário de início e comando
O experimento roda num processo Python separado (python -m experiments.runner --live ...):
cliques na interface não o interrompem, vários podem rodar ao mesmo tempo e uma execução
terminada pode ser revista depois, evento por evento.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from experiments import progress
from ui import services as svc

ROOT = Path(__file__).resolve().parents[1]


def live_dir() -> Path:
    return Path(svc.RESULTS_DIR) / "_live"


# =========================================================================== disparo
def _job_dir(name: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = live_dir() / f"{stamp}__{name}"
    d, k = base, 1
    while d.exists():
        k += 1
        d = base.with_name(f"{base.name}_{k}")
    d.mkdir(parents=True)
    return d


def start_job(cfg: dict, inline: bool = False) -> Path:
    """Dispara a execução; devolve o diretório do acompanhamento.

    inline=True roda no próprio processo (bloqueia até terminar; usado nos testes). Os
    eventos vão para o mesmo arquivo nos dois modos, então o painel é o mesmo.
    """
    cfg = dict(cfg)
    cfg["experiment"] = {**cfg["experiment"], "output_root": str(svc.RESULTS_DIR)}
    d = _job_dir(cfg["experiment"]["name"])
    cfg_path, events, log = d / "config.yaml", d / "events.jsonl", d / "run.log"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    cmd = [sys.executable, "-m", "experiments.runner", "--config", str(cfg_path), "--live", str(events)]
    meta = {"started": time.time(), "cmd": cmd, "inline": inline, "pid": None}
    if inline:
        from experiments.runner import run_with_live

        meta["pid"] = os.getpid()
        (d / "job.json").write_text(json.dumps(meta), encoding="utf-8")
        try:
            run_with_live(cfg, events)
        except Exception:
            pass  # o evento "error" já foi gravado; o painel o mostra
        return d
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    # sem o PYTHONPATH que um .pth do ambiente (gstreamer) injeta em todo processo Python: herdado,
    # ele põe site-packages antes da biblioteca padrão e um pacote "pathlib" antigo a encobre
    # (mesma proteção de scripts/run_queue.py)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"  # run.log é lido como UTF-8 (mensagens acentuadas)
    with open(log, "w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, creationflags=flags, env=env)
    meta["pid"] = proc.pid
    (d / "job.json").write_text(json.dumps(meta), encoding="utf-8")
    return d


def _process_alive(pid: int | None, started: float | None) -> bool:
    if not pid:
        return False
    try:
        import psutil

        p = psutil.Process(int(pid))
        # pid reaproveitado pelo sistema: o processo atual começou depois do disparo
        if started is not None and p.create_time() > started + 5:
            return False
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE
    except Exception:
        return False


def _last_event_kind(events_path: Path) -> str | None:
    """Tipo do último evento terminal (done/error) lendo só o fim do arquivo."""
    if not events_path.exists():
        return None
    with open(events_path, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        fh.seek(max(0, size - 65536))
        tail = fh.read().decode("utf-8", errors="ignore")
    for line in reversed(tail.strip().splitlines()):
        if '"kind": "done"' in line:
            return "done"
        if '"kind": "error"' in line:
            return "error"
    return None


def job_status(d: Path) -> str:
    """running | done | error | interrupted."""
    d = Path(d)
    last = _last_event_kind(d / "events.jsonl")
    if last:
        return last
    try:
        meta = json.loads((d / "job.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "interrupted"
    if meta.get("inline"):
        return "interrupted"
    return "running" if _process_alive(meta.get("pid"), meta.get("started")) else "interrupted"


def list_jobs() -> list[dict]:
    """Execuções acompanhadas, mais recentes primeiro: {id, dir, status, started}."""
    root = live_dir()
    if not root.exists():
        return []
    jobs = []
    for d in sorted(root.iterdir(), reverse=True):
        if d.is_dir() and ((d / "config.yaml").exists() or (d / "events.jsonl").exists()):
            jobs.append({"id": d.name, "dir": d, "status": job_status(d)})
    return jobs


def stop_job(d: Path) -> bool:
    """Encerra o processo de uma execução em andamento (o diretório fica, como interrompido)."""
    try:
        meta = json.loads((Path(d) / "job.json").read_text(encoding="utf-8"))
        if meta.get("inline") or not _process_alive(meta.get("pid"), meta.get("started")):
            return False
        import psutil

        psutil.Process(int(meta["pid"])).kill()
        return True
    except Exception:
        return False


def read_log_tail(d: Path, lines: int = 30) -> str:
    p = Path(d) / "run.log"
    if not p.exists():
        return ""
    return "\n".join(p.read_text(encoding="utf-8", errors="ignore").splitlines()[-lines:])


# =========================================================================== estado
def new_state() -> dict:
    return {"offset": 0, "setup": None, "rounds": [], "client": None, "phase": None,
            "phases": [], "analytic": {}, "imprint": {}, "matching": {}, "inversion": {}, "membership": None,
            "results": {}, "other": {}, "done": None, "error": None, "t": 0.0}


def apply_events(state: dict, events: list[dict]) -> dict:
    """Incorpora eventos ao estado (incremental: só os novos precisam ser aplicados)."""
    for ev in events:
        kind = ev.get("kind")
        state["t"] = ev.get("t", state["t"])
        if kind == "setup":
            state["setup"] = ev
        elif kind == "client":
            state["client"] = ev
        elif kind == "round":
            state["rounds"].append(ev)
            state["client"] = None
        elif kind == "phase":
            state["phase"] = ev.get("name")
            state["phases"].append((ev.get("t", 0.0), ev.get("name")))
        elif kind == "analytic":
            state["analytic"][ev.get("tag") or "alvo"] = ev
        elif kind == "imprint":
            state.setdefault("imprint", {})[ev.get("tag") or "alvo"] = ev
        elif kind == "matching":
            m = state["matching"].setdefault(ev.get("tag") or "alvo", {"curve": [], "last": None})
            m["curve"].append((ev.get("it"), ev.get("loss")))
            m["last"] = ev
        elif kind == "inversion":
            key = (ev.get("tag") or "alvo", int(ev.get("cls", -1)), ev.get("method") or "")
            inv = state["inversion"].setdefault(key, {"curve": [], "last": None})
            inv["curve"].append((ev.get("it"), ev.get("loss", ev.get("confidence"))))
            inv["last"] = ev
        elif kind == "membership":
            state["membership"] = ev
        elif kind == "result":
            state["results"][ev.get("stage") or "alvo"] = ev
        elif kind == "done":
            state["done"] = ev
        elif kind == "error":
            state["error"] = ev
        elif kind != "round_start":  # evento próprio de uma extensão: o painel dela o lê daqui
            state["other"].setdefault(kind, []).append(ev)
    return state


def refresh(state: dict, d: Path) -> dict:
    events, state["offset"] = progress.read_events(Path(d) / "events.jsonl", state["offset"])
    return apply_events(state, events)


def load_state(d: Path) -> dict:
    return refresh(new_state(), d)


# =========================================================================== tabelas
def fraction_done(state: dict) -> tuple[float, str]:
    """(fração concluída, rótulo). Treino até 0,7 quando há ataque (o resto é o ataque)."""
    setup = state.get("setup") or {}
    total = int(setup.get("rounds") or 0)
    has_attack = setup.get("attack", "none") != "none"
    train_share = 0.7 if has_attack else 1.0
    if state.get("done"):
        return 1.0, "concluído"
    if not total:
        return 0.0, "preparando (carregando dados e modelo)"
    done = len(state["rounds"])
    cl = state.get("client")
    partial = (cl["done"] / max(1, cl["total"])) if cl and cl.get("round") == done else 0.0
    if done < total:
        frac = train_share * (done + partial) / total
        label = f"rodada {done + 1} de {total}"
        if cl and cl.get("round") == done:
            label += f" (cliente {cl['client']}, {cl['done']}/{cl['total']} treinados)"
        return frac, label
    match = [m["last"] for m in state["matching"].values() if m["last"]]
    inv = [i["last"] for i in state["inversion"].values() if i["last"]]
    frac = train_share
    last = max(match + inv, key=lambda e: e.get("t", 0), default=None)
    if last is not None and last.get("iterations"):
        frac += (1 - train_share) * 0.9 * min(1.0, last["it"] / last["iterations"])
    return min(frac, 0.99), state.get("phase") or "ataque"


def eta_seconds(state: dict) -> float | None:
    """Estimativa do tempo restante do treino a partir do ritmo das rodadas."""
    setup = state.get("setup") or {}
    rounds = state["rounds"]
    total = int(setup.get("rounds") or 0)
    if len(rounds) < 2 or len(rounds) >= total:
        return None
    t0, t1 = rounds[0]["t"], rounds[-1]["t"]
    per = (t1 - t0) / (len(rounds) - 1)
    return per * (total - len(rounds))


def rounds_frame(state: dict) -> pd.DataFrame:
    rows = [{"rodada": r["round"], "acurácia": r.get("test_accuracy"), "perda": r.get("test_loss"),
             "norma_agregado": r.get("aggregate_norm"), "congelado": r.get("frozen"),
             "participantes": len(r.get("participants") or []), "t": r.get("t"),
             "posto": r.get("iso_rank"), "clientes_vistos": r.get("iso_clients"),
             "erro_isolamento": r.get("iso_err"), "condição": r.get("iso_cond")}
            for r in state["rounds"]]
    return pd.DataFrame(rows)


def participation_frame(state: dict) -> pd.DataFrame:
    n = int((state.get("setup") or {}).get("num_clients") or 0)
    rows = []
    for r in state["rounds"]:
        w = r.get("weights") or {}
        for c in range(n):
            rows.append({"rodada": r["round"], "cliente": c, "peso": float(w.get(str(c), 0.0)),
                         "congelado": bool(r.get("frozen"))})
    return pd.DataFrame(rows)


def norms_frame(round_event: dict) -> pd.DataFrame:
    """Normas do delta por cliente numa rodada: o que o servidor vê e a verdade."""
    rows = []
    for c, v in (round_event.get("visible_norms") or {}).items():
        rows.append({"cliente": int(c), "norma": v, "fonte": "visível ao servidor"})
    for c, v in (round_event.get("truth_norms") or {}).items():
        rows.append({"cliente": int(c), "norma": v, "fonte": "verdade (oculta)"})
    return pd.DataFrame(rows)


def class_hist_frame(state: dict) -> pd.DataFrame:
    hist = (state.get("setup") or {}).get("class_hist") or []
    return pd.DataFrame([{"cliente": c, "classe": k, "amostras": int(v)}
                         for c, row in enumerate(hist) for k, v in enumerate(row)])


def view_images(round_event: dict) -> np.ndarray | None:
    """Quadros do que o servidor vê; quadros nulos (delta zero) saem exatamente zerados."""
    enc = round_event.get("view")
    imgs = progress.decode_images(enc)
    if imgs is None:
        return None
    imgs = imgs.copy()
    for i in null_views(round_event):
        imgs[i] = 0.0
    return imgs


def null_views(round_event: dict) -> list[int]:
    """Índices dos quadros nulos: escala 0 (codificação nova) ou, em eventos antigos, quadro
    constante (o zero era gravado como +1/255 e a normalização o pintava saturado)."""
    enc = round_event.get("view") or {}
    imgs = progress.decode_images(enc)
    if imgs is None:
        return []
    flat = imgs.reshape(len(imgs), -1)
    scales = enc.get("scale") or [None] * len(imgs)
    out = []
    for i, row in enumerate(flat):
        if (scales[i] is not None and scales[i] == 0) or np.ptp(row) < 1e-9:
            out.append(i)
    return out


def target_images(state: dict) -> np.ndarray | None:
    return progress.decode_images((state.get("setup") or {}).get("target_images"))
