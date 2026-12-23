"""Ataques loss-based e naive: algoritmos, regimes de entrada e integração com o runner."""

import numpy as np
import torch

from attacks.model_inversion import (
    LossBasedAttack,
    best_match_metrics,
    class_match_metrics,
    invert_loss_based,
    invert_naive,
)
from attacks.visual import quantize
from evaluation.stats import mann_whitney
from experiments import catalog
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


def test_recording_the_stages_does_not_change_the_attack():
    model = make_model_fn("mlp", seed=0, hidden_dims=(10,))()
    for run in (lambda **kw: invert_loss_based(model, 3, iterations=60, learning_rate=0.05, **kw)[0],
                lambda **kw: invert_naive(model, 2, seed=5, max_iterations=60, **kw)[0]):
        frames: list = []
        with_stages = run(frames=frames)
        assert np.array_equal(run(), with_stages)
        assert len(frames) > 2 and np.array_equal(frames[-1], quantize(with_stages))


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


def test_each_attack_alone_matches_the_paired_run(tmp_path):
    """Cada ataque roda sozinho pelo próprio nome, só com as medidas dele, e dá os mesmos números e
    imagens que na execução das suítes, que mede os dois sobre o mesmo modelo treinado."""
    def run(attack):
        cfg = {
            "experiment": {"name": attack["name"], "seed": 3, "output_root": str(tmp_path)},
            "data": {"dataset": "mnist", "root": "data/raw", "num_clients": 2,
                     "samples_per_client": 40, "partition": "iid", "batch_size": 8},
            "model": {"name": "mlp", "input_dim": 784, "hidden_dims": [4], "num_classes": 10},
            "training": {"rounds": 2, "local_epochs": 1, "lr": 0.1, "device": "cpu"},
            "participation": {"mode": "full"},
            "aggregation": {"name": "fedavg"},
            "server": {"observation": "individual"},
            "defense": {"name": "none"},
            "attack": {"target_client": 0, "target_classes": [0, 1], **attack},
        }
        summary = run_experiment(cfg)
        with np.load(f"{summary['run']['run_dir']}/attack_artifacts.npz") as art:
            return summary["attack"], dict(art)

    both, both_art = run({"name": "model_inversion", "loss_params": {"iterations": 50, "learning_rate": 0.02},
                          "naive_params": {"max_iterations": 50, "sigma": 0.05}})
    for name, options, key, other in (("loss_based", {"iterations": 50, "learning_rate": 0.02}, "loss", "naive"),
                                      ("naive", {"max_iterations": 50, "sigma": 0.05}, "naive", "loss")):
        res, art = run({"name": name, **options})
        assert res["attack"] == name and res["regime"] == "individual" and set(res["per_class"]) == {"0", "1"}
        assert res[f"mean_ssim_{key}"] and not any(f"_{other}" in k for k in res)
        assert all(other not in e for e in res["per_class"].values())
        assert {k: v for k, v in both.items() if f"_{key}" in k} == {k: v for k, v in res.items() if f"_{key}" in k}
        assert set(art) == {k for k in both_art if f"__{key}__" in k}
        assert all(np.array_equal(art[k], both_art[k]) for k in art)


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
    assert float(m.net[0].bias.detach().abs().max()) == 0.0
    assert abs(float(m.net[0].weight.detach().std()) - 0.01) < 2e-3

    dp = LocalDPDefense(noise_scale=0.05, seed=0, convention="absolute")
    v, meta = dp.transform(np.zeros(20000), 0, 0)
    assert abs(meta["noise_sigma"] - 0.05) < 1e-12 and abs(v.std() - 0.05) < 2e-3

    parts = build_partition(
        {"partition": "random_overlap", "samples_per_client": 50}, np.zeros(1000), 5, 1
    )
    assert all(len(p) == len(set(p.tolist())) == 50 for p in parts.values())


def _observe(attack, states, deltas=None):
    for r, st in enumerate(states):
        vec = {0: deltas[r]} if deltas else None
        attack.observe(RoundObservation(mode="individual" if deltas else "aggregate", round_idx=r, participants=[0, 1],
                                        weights={0: 0.5, 1: 0.5}, num_samples={0: 1, 1: 1}, individual_vectors=vec,
                                        aggregate_vector=np.zeros(state_to_vector(st).size), global_state=st))


def test_global_regime_inverts_the_model_the_server_already_has():
    """Regime global: inverte o último modelo distribuído; o controle é o modelo inicial."""
    model_fn = make_model_fn("mlp", seed=0, hidden_dims=(4,))
    first, last = clone_state(model_fn().state_dict()), clone_state(model_fn().state_dict())
    for v in last.values():
        v += 0.5
    attack = LossBasedAttack(model_fn, target_client=0, regime="global")
    attack.start_round = 1  # mesmo com aquecimento ignorado, o controle é o modelo da primeira rodada
    _observe(attack, [first, last, last])
    state, base, regime, _ = attack._target_weights()
    assert regime == "global"
    assert np.array_equal(state_to_vector(state), state_to_vector(last))
    assert np.array_equal(state_to_vector(base), state_to_vector(first))
    assert attack.propose_participants(3, [0, 1], []) is None and attack.live_metrics(GroundTruth()) == {}


def test_auto_regime_without_isolation(monkeypatch):
    """Sem extensão que isole contribuições, auto usa o delta visto em claro ou, sem ele, o modelo global."""
    monkeypatch.setattr(catalog, "provider", lambda capability: None)
    model_fn = make_model_fn("mlp", seed=0, hidden_dims=(4,))
    st = clone_state(model_fn().state_dict())
    n = state_to_vector(st).size
    seen = LossBasedAttack(model_fn, target_client=0)
    _observe(seen, [st], [np.ones(n)])
    assert seen._target_weights()[2] == "individual"
    hidden = LossBasedAttack(model_fn, target_client=0)
    _observe(hidden, [st, st])
    assert hidden._target_weights()[2] == "global"
    forced = LossBasedAttack(model_fn, target_client=0, regime="aggregate")
    _observe(forced, [st, st])
    assert "isola contribuições" in forced.finalize(None)["error"]


def test_class_match_metrics_tell_a_digit_from_an_empty_image():
    """A SSIM da imagem vazia é alta por causa do fundo; a correlação com a classe é 0."""
    rng = np.random.default_rng(0)
    means = {c: np.clip(rng.normal(0, 1, 784), 0, 1) for c in (0, 1, 2)}
    right = class_match_metrics(0.3 * means[1] + 0.2, means, 1)  # brilho e contraste não importam
    assert np.isclose(right["corr_class"], 1.0) and right["class_hit"] == 1.0
    wrong = class_match_metrics(means[2], means, 1)
    assert wrong["class_hit"] == 0.0 and wrong["corr_class"] < 0.5
    assert class_match_metrics(np.zeros(784), means, 1) == {"corr_class": 0.0, "class_hit": 0.0}
