"""Fixtures compartilhadas dos testes (deixa o diretório raiz no sys.path)."""

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
for _p in (str(ROOT / "tests"), str(ROOT)):  # tests/: apoio_testes.py, usado também pelas extensões
    if _p not in sys.path:
        sys.path.insert(0, _p)
# os testes usam o catálogo completo, sem os componentes que o usuário tenha desligado na interface
os.environ["TCC_DESATIVADOS"] = str(ROOT / "nenhum_componente_desligado.yaml")


@pytest.fixture(scope="session")
def mnist():
    """Carrega o MNIST uma vez por sessão (baixa para data/raw na primeira vez)."""
    from data.datasets import load_mnist_flat

    return load_mnist_flat(root="data/raw", download=True)


@pytest.fixture(scope="session")
def mnist_small(mnist):
    """Primeiras 64 amostras de treino do MNIST (x [64, 784] em [0, 1], y [64])."""
    x, y, _, _ = mnist
    return x[:64].clone(), y[:64].clone()


@pytest.fixture
def results_dir(tmp_path, monkeypatch):
    """Interface apontada para pastas vazias, com as execuções no próprio processo."""
    from ui import services as svc
    from ui import viz

    monkeypatch.setenv("TCC_RESULTS_DIR", str(tmp_path))
    monkeypatch.setenv("TCC_UI_INLINE", "1")  # executa no próprio processo (sem subprocesso)
    monkeypatch.setattr(svc, "RESULTS_DIR", tmp_path)  # constante já avaliada no import
    monkeypatch.setattr(svc, "FROZEN_RUNS_DIR", tmp_path / "sem_copia_versionada")
    suites = tmp_path / "suites"
    suites.mkdir()
    monkeypatch.setattr(viz, "SUITES_DIR", suites)
    return tmp_path
