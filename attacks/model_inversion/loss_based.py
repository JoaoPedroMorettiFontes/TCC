"""Loss-based: inversão de modelo guiada pelo gradiente da perda.

Parte de uma imagem vazia e a ajusta, pixel a pixel, na direção que mais reduz a perda do modelo para
a classe pedida. Precisa dos pesos do modelo, para calcular o gradiente (caixa branca). É uma
variante do MI-FACE de Fredrikson et al. [11, seção 5.2].

Portado do artigo SBSeg 2025 [12] (Manhaes, Ferreira, Thomaz, Campista; código MIT em
github.com/GTA-UFRJ/Model-Inversion-DP-Module, MNIST_FL_inversion_comparison.py) para PyTorch, de
modo a operar sobre qualquer modelo da plataforma.

Fidelidade ao original (verificada no código, não só no texto do artigo): imagem inicial nula; descida
de gradiente na entropia cruzada da classe-alvo; clip em [0, 1] a cada passo; 3000 iterações; taxa
0.01. O código original declara momentum=0.9 mas não o aplica (velocity = -lr * grad), então o padrão
aqui é momentum=0.0; o parâmetro existe para estudar o efeito.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import torch
import torch.nn.functional as F

from attacks.model_inversion.base import ModelInversionBase
from attacks.model_inversion.metrics import target_confidence
from attacks.visual import quantize, snapshot_steps
from experiments import progress


def invert_loss_based(
    model: torch.nn.Module,
    target_class: int,
    input_dim: int = 784,
    iterations: int = 3000,
    learning_rate: float = 0.01,
    momentum: float = 0.0,
    progress_info: dict | None = None,
    frames: list | None = None,
) -> tuple[np.ndarray, dict]:
    """Reconstrói uma entrada minimizando a entropia cruzada da classe-alvo.

    frames: lista que recebe a imagem nas iterações de snapshot_steps(iterations), para a interface
    mostrar a imagem se formando. Só copia; não muda o cálculo.

    progress_info: identificação (classe, ataque, alvo/controle) dos eventos "inversion"
    emitidos durante a otimização quando o acompanhamento ao vivo está ativo.
    """
    model.eval()
    x = torch.zeros(1, input_dim, dtype=torch.float32)
    velocity = torch.zeros_like(x)
    target = torch.tensor([target_class], dtype=torch.long)
    last_loss = float("nan")
    live = progress.active()
    every = max(1, iterations // 100)
    ticks = set(snapshot_steps(iterations)) if frames is not None else set()
    if 0 in ticks:
        frames.append(quantize(x.numpy()[0]))
    for it in range(iterations):
        x.requires_grad_(True)
        loss = F.cross_entropy(model(x), target)
        (grad,) = torch.autograd.grad(loss, x)
        last_loss = float(loss.item())
        with torch.no_grad():
            velocity = momentum * velocity - learning_rate * grad
            x = (x.detach() + velocity).clamp_(0.0, 1.0)
        if it + 1 in ticks:
            frames.append(quantize(x.numpy()[0]))
        if live and (it % every == 0 or it == iterations - 1):
            progress.emit("inversion", **(progress_info or {}), it=it + 1, iterations=iterations,
                          loss=last_loss, force=it in (0, iterations - 1),
                          image=progress.encode_images(x.numpy(), shape=(28, 28)))
    return x.detach().reshape(-1).numpy().astype(np.float64), {
        "iterations": iterations,
        "final_loss": last_loss,
        "final_confidence": target_confidence(model, x, target_class),
    }


class LossBasedAttack(ModelInversionBase):
    name = "loss_based"

    def __init__(self, model_fn, target_client: int, params: dict | None = None, **common):
        """params: opções de invert_loss_based; common: as de ModelInversionBase."""
        super().__init__(model_fn, target_client, **common)
        self.params = dict(params or {})

    def inversions(self) -> dict:
        return {"loss": partial(invert_loss_based, **self.params)}
