"""Fixtures compartilhadas dos testes (deixa o diretório raiz no sys.path)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def mnist():
    """Carrega o MNIST uma vez por sessão (dados já baixados em data/raw)."""
    from data.datasets import load_mnist_flat

    return load_mnist_flat(root="data/raw", download=False)


@pytest.fixture(scope="session")
def mnist_small(mnist):
    """Primeiras 64 amostras de treino do MNIST (x [64, 784] em [0, 1], y [64])."""
    x, y, _, _ = mnist
    return x[:64].clone(), y[:64].clone()
