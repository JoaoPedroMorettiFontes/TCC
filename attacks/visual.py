"""Comparação visual de um ataque: imagem real, reconstrução e controle, com as etapas da otimização.

É o formato comum que a interface sabe desenhar. Um ataque chama self.compare(...) (attacks/base.py) em
finalize; as imagens vão para attack_artifacts.npz com chaves `cmp__<grupo>__<parte>` e a aba Resultados
mostra o painel lado a lado, com um controle deslizante se houver etapas. Ataques que já gravam as imagens com
outros nomes oferecem `comparisons(run) -> list[Comparison]` no interface.py.

Sem Streamlit e sem PyTorch.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

PREFIX = "cmp__"
PARTS = ("real", "recon", "control", "frames", "control_frames", "steps", "labels", "scores")


@dataclass
class Comparison:
    """k imagens 28x28 achatadas por parte; frames: [etapas, k, 784], a última igual a recon."""

    title: str
    recon: np.ndarray
    real: np.ndarray | None = None
    control: np.ndarray | None = None
    frames: np.ndarray | None = None
    control_frames: np.ndarray | None = None
    steps: np.ndarray | None = None  # iteração de cada etapa
    labels: list[str] = field(default_factory=list)  # nome de cada coluna
    scores: np.ndarray | None = None  # uma medida por coluna
    score_name: str = "SSIM com a imagem real"
    real_name: str = "Imagem real"
    recon_name: str = "Reconstrução"
    control_name: str = "Controle"
    note: str = ""

    def __post_init__(self):
        self.recon = _images(self.recon, "recon")
        k = len(self.recon)
        for part in ("real", "control"):
            value = getattr(self, part)
            if value is not None:
                value = _images(value, part)
                if len(value) != k:
                    raise ValueError(f"comparação: {part} tem {len(value)} imagens e recon tem {k}")
                setattr(self, part, value)
        for part in ("frames", "control_frames"):
            value = getattr(self, part)
            if value is None:
                continue
            value = np.asarray(value)
            value = value.astype(np.float32) / (255.0 if value.dtype == np.uint8 else 1.0)
            if value.ndim < 3 or value.shape[1] != k or value.reshape(*value.shape[:2], -1).shape[2] != 784:
                raise ValueError(f"comparação: {part} deve ter forma [etapas, {k}, 784]; veio {value.shape}")
            setattr(self, part, value.reshape(value.shape[0], k, 784))
        if self.frames is not None and self.steps is None:
            self.steps = np.arange(len(self.frames))
        if not len(self.labels):
            self.labels = [str(i) for i in range(k)]

    def stage(self, t: int | None) -> tuple[np.ndarray, np.ndarray | None]:
        """(reconstrução, controle) na etapa t; None = resultado final."""
        if t is None or self.frames is None:
            return self.recon, self.control
        control = self.control_frames[t] if self.control_frames is not None else self.control
        return self.frames[t], control


def _images(value, part: str) -> np.ndarray:
    a = np.asarray(value, dtype=np.float32)
    a = a.reshape(1, -1) if a.ndim == 1 else a.reshape(len(a), -1)
    if a.shape[1] != 784:
        raise ValueError(f"comparação: {part} deve ter imagens 28x28 ([k, 784]); veio {np.shape(value)}")
    return a


def to_artifacts(group: str, comparison: Comparison) -> dict[str, np.ndarray]:
    """Vetores gravados em attack_artifacts.npz (etapas em uint8, para ocupar pouco)."""
    c, out = comparison, {}
    for part in ("real", "recon", "control"):
        if getattr(c, part) is not None:
            out[part] = getattr(c, part)
    for part in ("frames", "control_frames"):
        if getattr(c, part) is not None:
            out[part] = quantize(getattr(c, part))
    if c.steps is not None:
        out["steps"] = np.asarray(c.steps, dtype=np.int64)
    out["labels"] = np.asarray([str(s) for s in c.labels])
    if c.scores is not None:
        out["scores"] = np.asarray(c.scores, dtype=np.float32)
    out["texts"] = np.asarray([c.title, c.score_name, c.real_name, c.recon_name, c.control_name, c.note])
    return {f"{PREFIX}{group}__{k}": v for k, v in out.items()}


def from_artifacts(artifacts: dict) -> list[Comparison]:
    """As comparações gravadas por self.compare, na ordem em que foram gravadas."""
    groups: dict[str, dict] = {}
    for key, value in (artifacts or {}).items():
        if key.startswith(PREFIX):
            group, _, part = key[len(PREFIX):].rpartition("__")
            groups.setdefault(group, {})[part] = value
    out = []
    for parts in groups.values():
        title, score_name, real_name, recon_name, control_name, note = [str(s) for s in parts.pop("texts")]
        parts["labels"] = [str(s) for s in parts.get("labels", [])]
        out.append(Comparison(title=title, score_name=score_name, real_name=real_name, recon_name=recon_name,
                              control_name=control_name, note=note, **parts))
    return out


def quantize(images) -> np.ndarray:
    return np.round(np.clip(np.asarray(images, dtype=np.float32), 0.0, 1.0) * 255.0).astype(np.uint8)


def snapshot_steps(iterations: int, count: int = 14) -> list[int]:
    """Iterações em que vale guardar uma etapa: começo denso, porque é onde a imagem muda mais."""
    if iterations <= 0:
        return [0]
    ticks = np.unique(np.round(np.geomspace(1, iterations, count)).astype(int))
    return [0, *(int(t) for t in ticks)]
