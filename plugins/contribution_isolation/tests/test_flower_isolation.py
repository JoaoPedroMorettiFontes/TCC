"""Validação de ponta a ponta: o mesmo cenário no Flower (simulação com Ray) e no núcleo próprio.

Pulado onde o Ray não está disponível (Windows). No Linux/WSL:
    PYTHONPATH=$PWD python -m pytest -q plugins/contribution_isolation/tests
"""

import sys

import pytest

if sys.platform == "win32":  # o Ray importa no Windows, mas o raylet não inicializa
    pytest.skip("simulação do Flower exige Ray funcional (Linux/WSL)", allow_module_level=True)
pytest.importorskip("ray")
pytest.importorskip("flwr")

from experiments.flower_adapter import compare_with_engine, run_flower  # noqa: E402


def test_flower_matches_engine_on_isolation(tmp_path):
    cfg = {
        "experiment": {"name": "flower_e2e", "seed": 7, "output_root": str(tmp_path)},
        "data": {"dataset": "mnist", "root": "data/raw", "num_clients": 4, "samples_per_client": 12,
                 "partition": "iid", "batch_size": 12},
        "model": {"name": "mlp", "input_dim": 784, "hidden_dims": [8], "num_classes": 10},
        "training": {"rounds": 8, "local_epochs": 2, "lr": 0.1, "device": "cpu"},
        "participation": {"mode": "random", "subset_size": 2},
        "server": {"observation": "aggregate", "keep_global_fixed": True},
        "defense": {"name": "none"},
        "attack": {"name": "contribution_isolation", "target_client": 0},
    }
    flower = run_flower(cfg, rounds=8)
    cmp = compare_with_engine(cfg, flower)
    assert cmp["participants_match"] and cmp["rounds_compared"] == 8
    assert cmp["aggregate_rel_diff_max"] < 1e-6  # transporte em float32 no Flower
    assert cmp["accuracy_abs_diff"] < 1e-9
    fa, ea = cmp["flower_attack"], cmp["engine_attack"]
    assert fa["P_rank"] == ea["P_rank"]
    if fa["P_rank"] == 4:
        assert fa["mean_rel_l2_post"] < 1e-8 and ea["mean_rel_l2_post"] < 1e-8
