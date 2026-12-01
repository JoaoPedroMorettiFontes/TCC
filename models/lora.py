"""Cenário de adaptação eficiente: MLP pré-treinada congelada + adaptadores LoRA (Hu et al. 2022).

Cada camada densa adaptada calcula y = (W0 + (alpha / r) B A) x + b0, em que W0 e b0 vêm do
modelo pré-treinado e ficam congelados, e só A (r x entrada) e B (saída x r) são treinados.
Inicialização padrão do LoRA: A aleatória (Kaiming uniforme), B = 0, de modo que o modelo
adaptado começa idêntico ao pré-treinado.

Os pesos congelados são buffers NÃO persistentes: ficam fora do state_dict. Assim o "estado"
federado (o que os clientes treinam, enviam e o servidor agrega) contém apenas os parâmetros
LoRA, e todo o resto da plataforma (isolamento, DP, agregação segura, CKKS, ataques) funciona
sem mudança, só que sobre vetores muito menores.

O modelo-base é pré-treinado de forma determinística (CPU, semente fixa) num conjunto público
e guardado em data/processed/ (fora do git); execuções paralelas gravam de forma atômica.
"""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.mlp import MLP

CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "processed" / "pretrained"


class LoRALinear(nn.Module):
    """Camada densa congelada com adaptador de baixo posto treinável."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor, rank: int, alpha: float):
        super().__init__()
        out_dim, in_dim = weight.shape
        self.register_buffer("w0", weight.detach().clone(), persistent=False)
        self.register_buffer("b0", bias.detach().clone(), persistent=False)
        self.rank = rank
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, in_dim))
        self.lora_B = nn.Parameter(torch.zeros(out_dim, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.w0, self.b0)
        return base + self.scaling * F.linear(F.linear(x, self.lora_A), self.lora_B)


class LoRAMLP(nn.Module):
    """MLP com todas as camadas densas substituídas por LoRALinear (mesma topologia)."""

    def __init__(self, base_state: dict, hidden_dims=(100,), input_dim: int = 784,
                 num_classes: int = 10, rank: int = 4, alpha: float | None = None):
        super().__init__()
        alpha = float(alpha if alpha is not None else rank)  # alpha = r: escala 1
        dims = [input_dim, *hidden_dims, num_classes]
        layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            idx = 2 * i  # mesma numeração do nn.Sequential da MLP (Linear, ReLU, ...)
            layers.append(LoRALinear(base_state[f"net.{idx}.weight"], base_state[f"net.{idx}.bias"],
                                     rank, alpha))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def pretrained_base(dataset: str = "fashion_mnist", hidden_dims=(100,), epochs: int = 3,
                    seed: int = 0, root: str = "data/raw", lr: float = 0.1,
                    batch_size: int = 64) -> dict:
    """state_dict de uma MLP pré-treinada centralmente em `dataset` (com cache em disco)."""
    hid = "-".join(str(h) for h in hidden_dims)
    path = CACHE_DIR / f"{dataset}_h{hid}_e{epochs}_s{seed}_lr{lr}_b{batch_size}.pt"
    if path.exists():
        return torch.load(path, map_location="cpu")
    from data.datasets import load_dataset_flat

    x, y, _, _ = load_dataset_flat(dataset, root=root)
    torch.manual_seed(seed)
    model = MLP(hidden_dims=tuple(hidden_dims))
    gen = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=batch_size,
                                         shuffle=True, generator=gen, num_workers=0)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            F.cross_entropy(model(xb), yb).backward()
            opt.step()
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=CACHE_DIR, suffix=".tmp")
    os.close(fd)
    torch.save(state, tmp)
    os.replace(tmp, path)  # escrita atômica: vários processos podem pré-treinar ao mesmo tempo
    return state
