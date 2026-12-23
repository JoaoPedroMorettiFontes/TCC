"""Eventos de progresso de uma execução (acompanhamento ao vivo pela interface).

O runner, os ataques e os laços de otimização chamam emit(tipo, **dados). Sem destino
ativo, emit não faz nada (custo desprezível, nenhuma mudança nos resultados). A interface
roda o experimento num processo separado com um JsonlSink, que acrescenta uma linha JSON
por evento em events.jsonl; a interface lê o arquivo de forma incremental e redesenha os
painéis. Por ser um processo separado, a execução sobrevive a cliques na interface e pode
ser acompanhada de novo depois (o arquivo fica gravado).

Imagens viajam quantizadas em uint8 e codificadas em base64 (encode_images), o que mantém
cada instantâneo com poucos KB. Eventos frequentes (passos de otimização) são limitados
por tempo (min_interval); o primeiro e o último passo de cada laço sempre passam (force).

Tipos de evento usados pela plataforma (dados principais):
  setup        configuração resumida, histograma de classes por cliente, amostras do alvo
  round_start  rodada, participantes
  client       rodada, cliente, perda local média (um por cliente treinado)
  round        métricas da rodada, pesos p_ri, normas visíveis, visão do servidor, posto de P
  phase        etapa atual do ataque (texto)
  analytic     candidatos do ataque analítico
  matching     passo do casamento de atualização (perda, imagens atuais)
  inversion    passo da inversão de modelo (classe, método, perda/confiança, imagem)
  membership   AUC do pertencimento (ataque e controle)
  done         diretório da execução e métricas finais
  error        mensagem e traceback
Uma extensão pode emitir tipos próprios: a interface os guarda em state["other"][tipo], para o
painel ao vivo dela (render_live, em plugins/README.md).
"""

from __future__ import annotations

import base64
import json
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Callable

import numpy as np

_SINK: ContextVar[Callable[[str, dict], None] | None] = ContextVar("progress_sink", default=None)


def active() -> bool:
    """Há um destino de eventos? (permite pular cálculos feitos só para exibição)."""
    return _SINK.get() is not None


def emit(kind: str, **data) -> None:
    sink = _SINK.get()
    if sink is not None:
        sink(kind, data)


@contextmanager
def use_sink(sink: Callable[[str, dict], None]):
    token = _SINK.set(sink)
    try:
        yield sink
    finally:
        _SINK.reset(token)


# --------------------------------------------------------------------------- imagens
def encode_images(arr, signed: bool = False, shape: tuple | None = None) -> dict:
    """Quantiza [k, ...] em uint8 (base64). signed: escala simétrica por imagem (deltas).

    No modo signed o zero cai exatamente no nível 127 (0..254), e `scale` guarda o máximo |v|
    real de cada imagem: 0 indica imagem nula. Valores não finitos viram 0.
    """
    a = np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if a.ndim == 1:
        a = a[None]
    k = a.shape[0]
    flat = a.reshape(k, -1)
    out = {"shape": list(shape or a.shape[1:]), "k": int(k), "signed": bool(signed)}
    if signed:
        scale = np.abs(flat).max(axis=1, keepdims=True)
        safe = np.where(scale > 0, scale, 1.0)
        q = np.round(flat / safe * 127.0) + 127.0
        out["scale"] = scale.ravel().tolist()
        out["center"] = 127
    else:
        q = np.round(np.clip(flat, 0.0, 1.0) * 255.0)
    out["b64"] = base64.b64encode(q.astype(np.uint8).tobytes()).decode("ascii")
    return out


def decode_images(enc: dict | None) -> np.ndarray | None:
    """Inverso de encode_images: [k, *shape] em [0, 1] (ou [-1, 1] se signed)."""
    if not enc:
        return None
    q = np.frombuffer(base64.b64decode(enc["b64"]), dtype=np.uint8).astype(np.float64)
    shape = tuple(enc["shape"])
    q = q.reshape(int(enc["k"]), *shape)
    if enc.get("signed"):
        if enc.get("center") == 127:
            return (q - 127.0) / 127.0
        return q / 127.5 - 1.0  # eventos gravados antes de 2026-11-22 (zero virava +1/255)
    return q / 255.0


# --------------------------------------------------------------------------- destino em arquivo
THROTTLED = ("matching", "inversion", "client")


class JsonlSink:
    """Acrescenta eventos em `path` (uma linha JSON por evento, com tempo decorrido)."""

    def __init__(self, path: str | Path, min_interval: float = 0.35):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.min_interval = float(min_interval)
        self.t0 = time.time()
        self._last: dict[str, float] = {}
        self._fh = open(self.path, "a", encoding="utf-8")

    def __call__(self, kind: str, data: dict) -> None:
        now = time.time()
        if kind in THROTTLED and not data.pop("force", False):
            if now - self._last.get(kind, 0.0) < self.min_interval:
                return
        data.pop("force", None)
        self._last[kind] = now
        record = {"kind": kind, "t": round(now - self.t0, 3), **data}
        self._fh.write(json.dumps(record, default=_json_default, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def read_events(path: str | Path, offset: int = 0) -> tuple[list[dict], int]:
    """Eventos a partir do byte `offset`; devolve (eventos, novo offset).

    Uma linha final incompleta (o processo ainda escrevendo) fica para a próxima leitura.
    """
    p = Path(path)
    if not p.exists():
        return [], offset
    with open(p, "rb") as fh:
        fh.seek(offset)
        chunk = fh.read()
    end = chunk.rfind(b"\n")
    if end < 0:
        return [], offset
    events = []
    for line in chunk[: end + 1].splitlines():
        if not line.strip():
            continue
        try:
            events.append(json.loads(line.decode("utf-8")))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
    return events, offset + end + 1


# --------------------------------------------------------------------------- visões do delta
def first_layer_view(vector, template: dict, k: int = 10) -> tuple[np.ndarray | None, str]:
    """Imagens com sinal da primeira camada de um vetor achatado (o que o servidor vê).

    Densa com entrada 784: as k linhas de W1 de maior |db_j| (cada linha é uma combinação
    das imagens do cliente). LoRA: as linhas de dA. Convolucional: os filtros da primeira
    camada. Devolve (imagens [k, h, w], descrição) ou (None, motivo).
    """
    v = np.asarray(vector, dtype=np.float64)
    keys = list(template.keys())
    sizes = [int(np.prod(tuple(template[key].shape))) for key in keys]
    offs = np.cumsum([0] + sizes)
    blocks = {key: v[offs[i]:offs[i + 1]].reshape(tuple(template[key].shape)) for i, key in enumerate(keys)}
    lora = [key for key in keys if "lora_A" in key]
    if lora:
        rows = blocks[lora[0]]
        if rows.shape[1] != 784:
            return None, "sem visão"
        return rows[:k].reshape(-1, 28, 28), "linhas de dA (adaptador LoRA da primeira camada)"
    first = keys[0]
    w = blocks[first]
    if w.ndim == 4:  # convolução [c_out, c_in, kh, kw]
        return w[:, 0][: max(k, 16)], "filtros da primeira convolução"
    if w.ndim == 2 and w.shape[1] == 784:
        bias = blocks[keys[1]] if len(keys) > 1 and blocks[keys[1]].ndim == 1 else np.abs(w).sum(1)
        order = np.argsort(-np.abs(bias))[:k]
        return w[order].reshape(-1, 28, 28), "linhas de W1 com maior |db_j|"
    return None, "sem visão"
