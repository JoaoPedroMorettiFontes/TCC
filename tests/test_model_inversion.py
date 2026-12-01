"""Inversão de modelo: algoritmos, regimes de entrada e integração com o runner."""

import numpy as np
import torch

from attacks.gradient_inversion import (
    ModelInversionAttack,
    best_match_metrics,
    invert_loss_based,
    invert_naive,
)
from evaluation.stats import mann_whitney
from experiments.runner import run_experiment
from federated.state import clone_state, state_to_vector
from federated.types import GroundTruth, RoundObservation
from models import make_model_fn


def _confidence(model, x, cls):
    with torch.no_grad():
        return float(torch.softmax(model(torch.as_tensor(x, dtype=torch.float32)[None]), 1)[0, cls])


def test_loss_based_increases_target_confidence():
    model = make_model_fn("mlp", seed=0, hidden_dims=(10,))()
    base = _confidence(model, np.zeros(784), 3)
    x, info = invert_loss_based(model, 3, iterations=300, learning_rate=0.05)
    assert x.min() >= 0.0 and x.max() <= 1.0
    assert _confidence(model, x, 3) > base


def test_naive_monotone_and_reproducible():
    model = make_model_fn("mlp", seed=0, hidden_dims=(10,))()
    a, info_a = invert_naive(model, 2, seed=5, max_iterations=200)
    b, _ = invert_naive(model, 2, seed=5, max_iterations=200)
    assert np.array_equal(a, b)
    start = _confidence(model, invert_naive(model, 2, seed=5, max_iterations=0)[0], 2)
    assert info_a["final_confidence"] >= start


def test_best_match_perfect_and_requires_reference():
    rng = np.random.default_rng(0)
    refs = rng.uniform(size=(3, 784))
    m = best_match_metrics(refs[1], refs)
    assert m["match_index"] == 1 and m["mse"] == 0.0 and m["ssim"] > 0.999
    try:
        best_match_metrics(refs[0], refs[:0])
    except ValueError:
        return
    raise AssertionError("deveria exigir amostras de referência")


def test_isolation_regime_matches_individual_regime():
    """Com modelo global fixo e posto completo, os pesos estimados coincidem nos dois regimes."""
    model_fn = make_model_fn("mlp", seed=1, hidden_dims=(4,))
    base = clone_state(model_fn().state_dict())
    dim = state_to_vector(base).size
    rng = np.random.default_rng(0)
    G = rng.normal(scale=0.05, size=(4, dim))

    ind = ModelInversionAttack(model_fn, target_client=0, regime="individual")
    agg = ModelInversionAttack(model_fn, target_client=0, regime="aggregate")
    for r, parts in enumerate([[0, 1], [1, 2], [2, 3], [0, 3], [0, 2], [1, 3]]):
        w = {c: 0.5 for c in parts}
        common = dict(
            round_idx=r, participants=parts, weights=w, num_samples={c: 1 for c in parts},
            aggregate_vector=sum(w[c] * G[c] for c in parts), global_state=base,
        )
        ind.observe(RoundObservation(mode="individual", individual_vectors={c: G[c] for c in parts}, **common))
        agg.observe(RoundObservation(mode="aggregate", **common))

    s_ind, _, regime_i, meta_i = ind._target_weights()
    s_agg, _, regime_a, meta_a = agg._target_weights()
    assert (regime_i, regime_a) == ("individual", "aggregate")
    assert meta_a["global_fixed"] is True and meta_a["isolation_rank"] == 4
    assert np.allclose(state_to_vector(s_ind), state_to_vector(s_agg), atol=1e-5)


def test_runner_integration(tmp_path):
    cfg = {
        "experiment": {"name": "inv", "seed": 3, "output_root": str(tmp_path)},
        "data": {"dataset": "mnist", "root": "data/raw", "num_clients": 2,
                 "samples_per_client": 20, "partition": "iid", "batch_size": 4},
        "model": {"name": "mlp", "input_dim": 784, "hidden_dims": [4], "num_classes": 10},
        "training": {"rounds": 2, "local_epochs": 1, "lr": 0.1, "device": "cpu"},
        "participation": {"mode": "full"},
        "aggregation": {"name": "fedavg"},
        "server": {"observation": "individual"},
        "defense": {"name": "none"},
        "attack": {"name": "model_inversion", "target_client": 0, "target_classes": [0, 1],
                   "loss_params": {"iterations": 50}, "naive_params": {"max_iterations": 50}},
    }
    res = run_experiment(cfg)["attack"]
    assert res["regime"] == "individual"
    assert set(res["per_class"]) == {"0", "1"}
    assert "mean_ssim_loss" in res or all(
        "ssim" not in e["loss"] for e in res["per_class"].values()  # classe ausente no cliente
    )


def test_mann_whitney_detects_shift():
    rng = np.random.default_rng(0)
    out = mann_whitney(rng.normal(0, 1, 30), rng.normal(2, 1, 30))
    assert out["p_value"] < 1e-3 and out["common_language_effect"] < 0.2


# ---------------------------------------------------------------------------
# Fidelidade ao código original (GTA-UFRJ/Model-Inversion-DP-Module, MIT).
# Cópia mínima de reconstruct_via_loss (NumPy) usada como referência.
# ---------------------------------------------------------------------------
def _reference_reconstruct_via_loss(W1, b1, W2, b2, target_label, learning_rate, iterations):
    X = np.zeros((784, 1))
    for _ in range(iterations):
        Z1 = np.dot(W1, X) + b1
        A1 = np.maximum(0, Z1)
        Z2 = np.dot(W2, A1) + b2
        A2 = np.exp(Z2) / np.sum(np.exp(Z2), axis=0)
        one_hot = np.zeros((10, 1))
        one_hot[target_label] = 1
        dZ2 = A2 - one_hot
        dZ1 = np.dot(W2.T, dZ2) * (Z1 > 0)
        X = X + (-learning_rate * np.dot(W1.T, dZ1))
        X = np.clip(X, 0, 1)
    return X.reshape(-1)


def test_loss_based_matches_original_reference():
    rng = np.random.default_rng(0)
    W1, b1 = rng.normal(0, 0.3, (10, 784)), rng.normal(0, 0.1, (10, 1))
    W2, b2 = rng.normal(0, 0.5, (10, 10)), rng.normal(0, 0.1, (10, 1))
    model = make_model_fn("mlp", seed=0, hidden_dims=(10,))()
    with torch.no_grad():
        model.net[0].weight.copy_(torch.tensor(W1)); model.net[0].bias.copy_(torch.tensor(b1[:, 0]))
        model.net[2].weight.copy_(torch.tensor(W2)); model.net[2].bias.copy_(torch.tensor(b2[:, 0]))
    ref = _reference_reconstruct_via_loss(W1, b1, W2, b2, 4, learning_rate=0.01, iterations=300)
    ours, _ = invert_loss_based(model, 4, iterations=300, learning_rate=0.01)
    assert np.abs(ref - ours).max() < 1e-3  # diferença de float32 vs float64


def test_paper_init_and_dp_absolute_and_overlap_partition():
    from data.partitions import build_partition
    from defenses.dp.local_dp import LocalDPDefense

    m = make_model_fn("mlp", seed=0, hidden_dims=(10,), init="paper")()
    assert float(m.net[0].bias.abs().max()) == 0.0
    assert abs(float(m.net[0].weight.std()) - 0.01) < 2e-3

    dp = LocalDPDefense(noise_scale=0.05, seed=0, convention="absolute")
    v, meta = dp.transform(np.zeros(20000), 0, 0)
    assert abs(meta["noise_sigma"] - 0.05) < 1e-12 and abs(v.std() - 0.05) < 2e-3

    parts = build_partition(
        {"partition": "random_overlap", "samples_per_client": 50}, np.zeros(1000), 5, 1
    )
    assert all(len(p) == len(set(p.tolist())) == 50 for p in parts.values())
