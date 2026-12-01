"""Aquecimento + congelamento do modelo global, filtragem por rodada e controles da inversão."""

import numpy as np

from experiments.runner import run_experiment
from federated.types import GroundTruth, GroundTruthRound


def _cfg(tmp_path, **server):
    return {
        "experiment": {"name": "frz", "seed": 4, "output_root": str(tmp_path)},
        "data": {"dataset": "mnist", "root": "data/raw", "num_clients": 3,
                 "samples_per_client": 30, "partition": "iid", "batch_size": 30},
        "model": {"name": "mlp", "input_dim": 784, "hidden_dims": [6], "num_classes": 10,
                  "init": "paper"},
        "training": {"rounds": 9, "local_epochs": 2, "lr": 0.1, "device": "cpu"},
        "participation": {"mode": "random", "subset_size": 2},
        "aggregation": {"name": "fedavg"},
        "server": {"observation": "aggregate", "keep_global_fixed": False,
                   "freeze_after_round": 5, **server},
        "defense": {"name": "secure_agg"},
        "attack": {"name": "model_inversion", "target_client": 0, "target_classes": [0, 1],
                   "loss_params": {"iterations": 30}, "naive_params": {"max_iterations": 30}},
    }


def test_warmup_is_full_participation_then_frozen_and_isolation_exact(tmp_path):
    res = run_experiment(_cfg(tmp_path))
    run_dir = res["run"]["run_dir"]
    rounds = __import__("pandas").read_csv(f"{run_dir}/rounds.csv")
    assert (rounds.loc[:4, "num_participants"] == 3).all()      # aquecimento: todos
    assert (rounds.loc[5:, "num_participants"] == 2).all()      # depois: subconjuntos
    acc = rounds["test_accuracy"].values
    assert len(set(np.round(acc[5:], 12))) == 1                  # modelo congelado
    att = res["attack"]
    assert att["global_fixed"] is True                           # só rodadas pós-congelamento
    assert att["num_rounds"] == 4 and att["P_rank"] == 3
    assert att["recovery_rel_l2_post"] < 1e-5                    # média só pós-congelamento


def test_controls_and_blank_baseline_present(tmp_path):
    att = run_experiment(_cfg(tmp_path))["attack"]
    for key in ("mean_ssim_loss_control", "mean_ssim_naive_control", "mean_ssim_blank",
                "mean_psnr_blank", "mean_mse_blank", "gain_ssim_loss", "gain_psnr_loss",
                "mean_confidence_loss_control"):
        assert key in att, key
    assert abs(att["gain_ssim_loss"]
               - (att["mean_ssim_loss"] - att["mean_ssim_loss_control"])) < 1e-9
    entry = att["per_class"]["0"]
    assert "control" in entry and "blank" in entry


def test_controls_can_be_disabled(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["attack"]["controls"] = False
    att = run_experiment(cfg)["attack"]
    assert "mean_ssim_loss_control" not in att and "mean_ssim_blank" not in att


def test_ground_truth_min_round_filters():
    gt = GroundTruth(rounds=[
        GroundTruthRound(0, [0], vectors_post_defense={0: np.array([10.0])}),
        GroundTruthRound(1, [0], vectors_post_defense={0: np.array([2.0])}),
        GroundTruthRound(2, [0], vectors_post_defense={0: np.array([4.0])}),
    ])
    assert gt.mean_vector(0)[0] == 16 / 3
    assert gt.mean_vector(0, min_round=1)[0] == 3.0
