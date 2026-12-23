"""Execução ponta a ponta em escala mínima (runner + artefatos)."""

from pathlib import Path

from experiments.runner import run_experiment


def _tiny_config(tmp_path, defense="none", attack="none"):
    return {
        "experiment": {"name": "smoke", "seed": 3, "output_root": str(tmp_path)},
        "data": {
            "dataset": "mnist",
            "root": "data/raw",
            "num_clients": 2,
            "samples_per_client": 12,
            "partition": "iid",
            "batch_size": 4,
        },
        "model": {"name": "mlp", "input_dim": 784, "hidden_dims": [4], "num_classes": 10},
        "training": {"rounds": 2, "local_epochs": 1, "lr": 0.1, "device": "cpu"},
        "participation": {"mode": "full"},
        "aggregation": {"name": "fedavg"},
        "server": {
            "observation": "aggregate" if (defense != "none" or attack != "none") else "individual",
            "keep_global_fixed": attack != "none",
        },
        "defense": {"name": defense},
        "attack": {"name": attack, "target_client": 0},
    }


def test_runner_smoke_with_attack_and_defense(tmp_path):
    cfg = _tiny_config(tmp_path, defense="secure_agg", attack="model_inversion")
    cfg["attack"].update(target_classes=[0], regime="global", loss_params={"iterations": 20},
                         naive_params={"max_iterations": 20})
    summary = run_experiment(cfg)
    run_dir = Path(summary["run"]["run_dir"])
    for artifact in [
        "config.yaml",
        "environment.json",
        "rounds.csv",
        "observations.npz",
        "ground_truth.npz",
        "attack_results.json",
        "summary.json",
    ]:
        assert (run_dir / artifact).exists(), artifact
    assert "accuracy" in summary["final"]
    assert summary["attack"]["regime"] == "global" and "mean_confidence_loss" in summary["attack"]


def test_runner_smoke_no_defense(tmp_path):
    cfg = _tiny_config(tmp_path)
    summary = run_experiment(cfg)
    assert 0.0 <= summary["final"]["accuracy"] <= 1.0
