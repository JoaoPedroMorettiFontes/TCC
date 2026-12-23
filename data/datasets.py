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


def _plugin_dataset(name: str, params: dict | None):
    """Conjunto registrado por uma extensão (experiments/catalog.py, register_dataset), conferido."""
    from experiments import catalog

    if name not in catalog.datasets(True):
        raise ValueError(f"conjunto de dados desconhecido: {name} (opções: {', '.join(catalog.datasets())})")
    out = catalog.get("dataset", name).build(dict(params or {}), catalog.BuildContext())
    x_train, y_train, x_test, y_test = (torch.as_tensor(v) for v in out)
    x_train, x_test = x_train.float(), x_test.float()
    y_train, y_test = y_train.long(), y_test.long()
    for x, y in ((x_train, y_train), (x_test, y_test)):
        if x.ndim != 2 or x.shape[1] != 784 or len(x) != len(y):
            raise ValueError(f"conjunto {name}: esperadas imagens 28x28 achatadas [n, 784] com um rótulo cada; "
                             f"veio {tuple(x.shape)} e {tuple(y.shape)}")
        if len(x) and (float(x.min()) < 0 or float(x.max()) > 1 or int(y.min()) < 0 or int(y.max()) > 9):
            raise ValueError(f"conjunto {name}: os pixels vão de 0 a 1 e os rótulos de 0 a 9")
    return x_train, y_train, x_test, y_test


def load_dataset_flat(name: str = "mnist", root: str = "data/raw", download: bool = True,
                      params: dict | None = None):
    """Retorna (x_train, y_train, x_test, y_test) com imagens achatadas em float32.

    params: parâmetros de um conjunto registrado por extensão (data.dataset_params no YAML)."""
    from torchvision import datasets

    classes = {
        "mnist": datasets.MNIST,
        "fashion_mnist": datasets.FashionMNIST,
        "kmnist": datasets.KMNIST,
    }
    if name not in classes:
        return _plugin_dataset(name, params)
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
