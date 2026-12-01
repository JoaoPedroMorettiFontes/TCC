"""Carregamento dos conjuntos de dados do cenário controlado (imagens achatadas em [0, 1]).

Conjuntos suportados (todos 28x28, 10 classes, licenças abertas, baixados pelo
torchvision na primeira execução):
  - mnist: dígitos manuscritos (LeCun et al. 1998), o conjunto do artigo SBSeg 2025;
  - fashion_mnist: peças de roupa (Xiao et al. 2017), mesmo formato e mais textura;
  - kmnist: caracteres japoneses cursivos (Clanuwat et al. 2018), traços mais complexos.
"""

from __future__ import annotations

import torch

DATASETS = ("mnist", "fashion_mnist", "kmnist")
IMAGE_SHAPE = (28, 28)


def load_dataset_flat(name: str = "mnist", root: str = "data/raw", download: bool = True):
    """Retorna (x_train, y_train, x_test, y_test) com imagens achatadas em float32."""
    from torchvision import datasets

    classes = {
        "mnist": datasets.MNIST,
        "fashion_mnist": datasets.FashionMNIST,
        "kmnist": datasets.KMNIST,
    }
    if name not in classes:
        raise ValueError(f"conjunto de dados desconhecido: {name} (opções: {DATASETS})")
    cls = classes[name]
    train = cls(root=root, train=True, download=download)
    test = cls(root=root, train=False, download=download)

    x_train = train.data.float().reshape(-1, 784) / 255.0
    y_train = torch.as_tensor(train.targets).clone().long()
    x_test = test.data.float().reshape(-1, 784) / 255.0
    y_test = torch.as_tensor(test.targets).clone().long()
    return x_train, y_train, x_test, y_test


def load_mnist_flat(root: str = "data/raw", download: bool = True):
    """Compatibilidade: MNIST achatado."""
    return load_dataset_flat("mnist", root=root, download=download)


def make_client_tensors(x, y, indices):
    """Extrai as amostras de um cliente a partir dos índices da partição."""
    idx = torch.as_tensor(indices, dtype=torch.long)
    return x.index_select(0, idx).clone(), y.index_select(0, idx).clone()
