"""MLP do cenário controlado (entrada achatada, camadas ocultas configuráveis)."""

from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Perceptron de múltiplas camadas com ativação ReLU e saída linear."""

    def __init__(
        self,
        input_dim: int = 784,
        hidden_dims: tuple = (10,),
        num_classes: int = 10,
        init: str = "default",
        activation: str = "relu",
    ):
        """init="paper": pesos N(0, 0.01) e vieses nulos (inicialização do artigo SBSeg 2025).

        activation: relu (padrão), sigmoid (a do DLG original, suave) ou tanh. Ativações não
        têm parâmetros: o state_dict é o mesmo para qualquer escolha.
        """
        super().__init__()
        acts = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}
        if activation not in acts:
            raise ValueError(f"ativação desconhecida: {activation}")
        layers: list[nn.Module] = []
        prev = input_dim
        for hidden in hidden_dims:
            layers += [nn.Linear(prev, int(hidden)), acts[activation]()]
            prev = int(hidden)
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)
        if init == "paper":
            for layer in self.net:
                if isinstance(layer, nn.Linear):
                    nn.init.normal_(layer.weight, mean=0.0, std=0.01)
                    nn.init.zeros_(layer.bias)
        elif init != "default":
            raise ValueError(f"inicialização desconhecida: {init}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
