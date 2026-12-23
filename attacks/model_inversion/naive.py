"""Naive: inversão de modelo por perturbações aleatórias, sem gradiente.

Parte de alguns pixels acesos ao acaso e, a cada passo, perturba um punhado deles; fica com a mudança
se a confiança do modelo na classe pedida não diminui. Só consulta a saída do modelo: não usa os pesos
nem calcula gradiente (basta caixa preta com as confianças). Avaliado em [12].

Portado do artigo SBSeg 2025 [12] (Manhaes, Ferreira, Thomaz, Campista; código MIT em
github.com/GTA-UFRJ/Model-Inversion-DP-Module, MNIST_FL_inversion_comparison.py) para PyTorch, de
modo a operar sobre qualquer modelo da plataforma.

Fidelidade ao original (verificada no código, não só no texto do artigo): imagem inicial com 50 pixels
aleatórios em U(0.5, 1); a cada iteração perturba 30 pixels com N(0, 0.02); para ao atingir confiança
0.999 ou 3000 iterações.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import torch

from attacks.model_inversion.base import ModelInversionBase
from attacks.model_inversion.metrics import target_confidence
from attacks.visual import quantize, snapshot_steps
from experiments import progress


def invert_naive(
    model: torch.nn.Module,
    target_class: int,
    seed: int,
    input_dim: int = 784,
    target_certainty: float = 0.999,
    max_iterations: int = 3000,
    init_pixels: int = 50,
    perturbation_pixels: int = 30,
    sigma: float = 0.02,
    progress_info: dict | None = None,
    frames: list | None = None,
) -> tuple[np.ndarray, dict]:
    """Escalada por perturbação localizada aceita quando não reduz a confiança.

    frames: lista que recebe a imagem nas iterações de snapshot_steps(max_iterations); se a busca para
    antes, a última imagem se repete até o fim.
    """
    model.eval()
    rng = np.random.default_rng(seed)
    x = np.zeros(input_dim, dtype=np.float32)
    active = rng.choice(input_dim, init_pixels, replace=False)
    x[active] = rng.uniform(0.5, 1.0, size=init_pixels).astype(np.float32)

    certainty = target_confidence(model, torch.from_numpy(x)[None], target_class)
    iterations = 0
    live = progress.active()
    every = max(1, max_iterations // 100)
    ticks = snapshot_steps(max_iterations) if frames is not None else []
    if ticks:
        frames.append(quantize(x))
    while certainty < target_certainty and iterations < max_iterations:
        candidate = x.copy()
        idx = rng.choice(input_dim, perturbation_pixels, replace=False)
        candidate[idx] += rng.normal(0.0, sigma, size=perturbation_pixels).astype(np.float32)
        np.clip(candidate, 0.0, 1.0, out=candidate)
        new_certainty = target_confidence(model, torch.from_numpy(candidate)[None], target_class)
        if new_certainty >= certainty:
            x, certainty = candidate, new_certainty
        iterations += 1
        if iterations in ticks:
            frames.append(quantize(x))
        if live and iterations % every == 0:
            progress.emit("inversion", **(progress_info or {}), it=iterations, iterations=max_iterations,
                          confidence=certainty, image=progress.encode_images(x, shape=(28, 28)))
    if live:
        progress.emit("inversion", **(progress_info or {}), it=iterations, iterations=max_iterations,
                      confidence=certainty, force=True, image=progress.encode_images(x, shape=(28, 28)))
    if ticks:
        frames.extend([quantize(x)] * (len(ticks) - len(frames)))
    return x.astype(np.float64), {"iterations": iterations, "final_confidence": certainty}


def invert_with_seed(model, target_class: int, seed: int, **kwargs) -> tuple[np.ndarray, dict]:
    """invert_naive com uma sequência aleatória própria de cada classe, a partir da semente da execução."""
    return invert_naive(model, target_class, seed=seed + 7919 * (target_class + 1), **kwargs)


class NaiveAttack(ModelInversionBase):
    name = "naive"

    def __init__(self, model_fn, target_client: int, params: dict | None = None, **common):
        """params: opções de invert_naive; common: as de ModelInversionBase."""
        super().__init__(model_fn, target_client, **common)
        self.params = dict(params or {})

    def inversions(self) -> dict:
        return {"naive": partial(invert_with_seed, seed=self.seed, **self.params)}
