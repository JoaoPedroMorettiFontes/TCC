"""Privacidade diferencial local: ruído gaussiano sobre o delta do cliente.

Convenção padrão ("relative_delta"): sigma = noise_scale * ||v||_2 / sqrt(d), aplicada após
clipping L2 opcional (clip_norm). A convenção "absolute" usa sigma = noise_scale, que
equivale a somar N(0, noise_scale) aos pesos locais (artigo SBSeg 2025, pois pesos =
estado global + delta). noise_scale = 0 é no-op determinístico.
A semente do ruído varia por (cliente, rodada), como requer o mecanismo.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from defenses.base import ClientDefense


@dataclass
class LocalDPDefense(ClientDefense):
    noise_scale: float = 0.0
    clip_norm: float | None = None
    seed: int = 0
    convention: str = "relative_delta"  # ou "absolute" (sigma = noise_scale, como no artigo)
    name: str = "dp_local"

    def transform(self, vector: np.ndarray, client_id: int, round_idx: int):
        t0 = time.perf_counter()
        v = np.array(vector, dtype=np.float64, copy=True)
        norm_pre = float(np.linalg.norm(v))
        meta: dict = {"l2_norm_pre": norm_pre}

        if self.clip_norm is not None and norm_pre > 0:
            scale = min(1.0, self.clip_norm / norm_pre)
            v *= scale
            meta["clip_scale"] = scale

        if self.noise_scale > 0:
            rng = np.random.default_rng([self.seed, client_id, round_idx])
            if self.convention == "absolute":
                sigma = self.noise_scale
            elif self.convention == "relative_delta":
                sigma = self.noise_scale * (float(np.linalg.norm(v)) / np.sqrt(v.size))
            else:
                raise ValueError(f"convenção de DP desconhecida: {self.convention}")
            v = v + rng.normal(0.0, sigma, size=v.size)
            meta["noise_sigma"] = float(sigma)

        meta["defense_time_s"] = time.perf_counter() - t0
        return v, meta
