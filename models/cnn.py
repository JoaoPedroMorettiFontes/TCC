"""Rede convolucional pequena para imagens 28x28 (entrada achatada [n, 784], como a MLP).

Topologia: para cada c em `channels`, Conv2d(k x k, preenchimento que preserva o tamanho)
+ ativação + MaxPool 2x2; depois camadas densas opcionais (`hidden_dims`) e a saída linear.
Com channels=(8, 16) e k=5: 28 -> 14 -> 7, 16*7*7 = 784 entradas na parte densa e 11274
parâmetros (a MLP 784-10-10 do artigo SBSeg 2025 tem 7960).

Por que importa para os ataques: o ataque analítico de Phong et al. [7] exige uma camada
DENSA na entrada (dW_j = (dL/db_j) x). Numa convolução cada filtro vê só recortes k x k de
todas as posições, e a razão dW/db deixa de reconstruir a imagem: a plataforma registra o
ataque analítico como não aplicável. O casamento de atualização (DLG [4], Geiping [5]) e o
isolamento multi-rodada não dependem da arquitetura.
"""

from __future__ import annotations

import torch
import torch.nn as nn

ACTIVATIONS = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}


class CNN(nn.Module):
    def __init__(
        self,
        channels: tuple = (8, 16),
        kernel_size: int = 5,
        hidden_dims: tuple = (),
        num_classes: int = 10,
        image_shape: tuple = (28, 28),
        activation: str = "relu",
    ):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"ativação desconhecida: {activation}")
        act = ACTIVATIONS[activation]
        self.image_shape = tuple(image_shape)
        layers: list[nn.Module] = []
        c_in, h, w = 1, *self.image_shape
        for c in channels:
            layers += [nn.Conv2d(c_in, int(c), int(kernel_size), padding=int(kernel_size) // 2),
                       act(), nn.MaxPool2d(2)]
            c_in, h, w = int(c), h // 2, w // 2
        layers.append(nn.Flatten())
        prev = c_in * h * w
        for hidden in hidden_dims:
            layers += [nn.Linear(prev, int(hidden)), act()]
            prev = int(hidden)
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.reshape(-1, 1, *self.image_shape))
