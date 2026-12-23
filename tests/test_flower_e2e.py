"""Validação de ponta a ponta: o mesmo cenário no Flower (simulação com Ray) e no núcleo próprio.

Pulado onde o Ray não está disponível (Windows). No Linux/WSL:
    PYTHONPATH=$PWD python -m pytest -q tests/test_flower_e2e.py
"""

import sys

import pytest

if sys.platform == "win32":  # o Ray importa no Windows, mas o raylet não inicializa
    pytest.skip("simulação do Flower exige Ray funcional (Linux/WSL)", allow_module_level=True)
pytest.importorskip("ray")
pytest.importorskip("flwr")

from experiments.flower_adapter import compare_with_engine, run_flower  # noqa: E402


def test_flower_matches_engine_on_model_inversion(tmp_path):
    cfg = {
        "experiment": {"name": "flower_e2e", "seed": 7, "output_root": str(tmp_path)},
        "data": {"dataset": "mnist", "root": "data/raw", "num_clients": 3, "samples_per_client": 12,
                 "partition": "iid", "batch_size": 12},
        "model": {"name": "mlp", "input_dim": 784, "hidden_dims": [8], "num_classes": 10},
        "training": {"rounds": 4, "local_epochs": 2, "lr": 0.1, "device": "cpu"},
        "participation": {"mode": "full"},
        "server": {"observation": "individual"},
        "defense": {"name": "none"},
        "attack": {"name": "model_inversion", "target_client": 0, "target_classes": [0, 1],
                   "loss_params": {"iterations": 50}, "naive_params": {"max_iterations": 50}},
    }
    flower = run_flower(cfg, rounds=4)
    cmp = compare_with_engine(cfg, flower)
    assert cmp["participants_match"] and cmp["rounds_compared"] == 4
    assert cmp["aggregate_rel_diff_max"] < 1e-5  # transporte em float32 no Flower
    fa, ea = cmp["flower_attack"], cmp["engine_attack"]
    assert fa["regime"] == ea["regime"] == "individual"
    assert abs(fa["mean_confidence_loss"] - ea["mean_confidence_loss"]) < 1e-3
