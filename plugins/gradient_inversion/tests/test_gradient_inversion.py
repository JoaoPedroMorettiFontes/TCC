"""Inversão de gradientes, defesa por lotes fixos, conjuntos de dados e tamanho do lote."""

import numpy as np
import pytest
import torch

from plugins.gradient_inversion.update_matching import (
    analytic_first_layer,
    infer_label_counts,
    invert_update,
    local_steps_for,
    match_batch,
    ssim_matrix,
)
from evaluation.metrics import ssim_image
from experiments.runner import client_batch_size, run_experiment
from federated.participant_selection import BatchPartitionSelection, build_selector
from federated.state import clone_state, state_to_vector, vector_to_state
from models import make_model_fn


def _train(model_fn, base, x, y, steps=5, lr=0.1):
    m = model_fn()
    m.load_state_dict(base)
    opt = torch.optim.SGD(m.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(m(x), y).backward()
        opt.step()
    return state_to_vector(m.state_dict()) - state_to_vector(base)


def test_ssim_matrix_matches_scikit_image():
    rng = np.random.default_rng(3)
    a, b = rng.random((3, 784)) * 255, rng.random((2, 784)) * 255
    b[1] = a[0] * 0.5 + 40
    s = ssim_matrix(a, b)
    ref = [[ssim_image(i.reshape(28, 28), j.reshape(28, 28), 255.0) for j in b] for i in a]
    assert np.allclose(s, ref, atol=1e-10)
    from skimage.metrics import structural_similarity

    g = ssim_matrix(a, b, window="gaussian11")  # configuração de Wang et al. [39]
    ref_g = [[structural_similarity(i.reshape(28, 28), j.reshape(28, 28), data_range=255.0,
                                    gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
              for j in b] for i in a]
    assert np.allclose(g, ref_g, atol=1e-10)
    with pytest.raises(ValueError):
        ssim_matrix(a, b, window="box")


def test_analytic_exact_for_single_sample_multi_step(mnist_small):
    x, y = mnist_small
    model_fn = make_model_fn("mlp", seed=1, hidden_dims=[10], init="paper")
    base = clone_state(model_fn().state_dict())
    delta = _train(model_fn, base, x[:1], y[:1], steps=5)
    cands, units, _ = analytic_first_layer(vector_to_state(delta, base))
    assert len(units) > 0
    assert np.allclose(cands, x[:1].numpy(), atol=1e-4)  # exato apesar dos 5 passos


def test_label_inference_single_sample_is_idlg_rule(mnist_small):
    x, y = mnist_small
    model_fn = make_model_fn("mlp", seed=2, hidden_dims=[10], init="paper")
    base = clone_state(model_fn().state_dict())
    for i in range(5):
        delta = _train(model_fn, base, x[i:i + 1], y[i:i + 1], steps=3)
        counts = infer_label_counts(vector_to_state(delta, base), 1, 3, 0.1)
        assert counts.sum() == 1 and int(counts.argmax()) == int(y[i])


def test_matching_recovers_single_sample(mnist_small):
    x, y = mnist_small
    model_fn = make_model_fn("mlp", seed=1, hidden_dims=[10], init="paper")
    base = clone_state(model_fn().state_dict())
    delta = _train(model_fn, base, x[:1], y[:1], steps=5)
    rec, info = invert_update(model_fn, base, delta, 1, 5, 0.1, labels=y[:1].numpy(),
                              iterations=300, seed=1)
    assert match_batch(rec, x[:1].numpy())["ssim"] > 0.95
    assert info["final_delta_cosine"] > 0.95  # cosseno global; o objetivo é por camada
    assert info["trajectory"].shape[1:] == (1, 784)


def test_matching_restarts_keep_single_start_and_pick_lowest_loss(mnist_small):
    x, y = mnist_small
    model_fn = make_model_fn("mlp", seed=1, hidden_dims=[10], init="paper")
    base = clone_state(model_fn().state_dict())
    delta = _train(model_fn, base, x[:2], y[:2], steps=2)
    kw = dict(labels=y[:2].numpy(), iterations=20, seed=4)
    one, info1 = invert_update(model_fn, base, delta, 2, 2, 0.1, **kw)
    same, _ = invert_update(model_fn, base, delta, 2, 2, 0.1, restarts=1, **kw)
    assert np.array_equal(one, same)  # restarts=1 é o comportamento de antes
    rec, info = invert_update(model_fn, base, delta, 2, 2, 0.1, restarts=3, **kw)
    losses = info["restart_losses"]
    assert len(losses) == 3 and info["final_match_loss"] == losses.min()
    assert losses[0] == info1["final_match_loss"]  # o primeiro início é o de restarts=1
    signed, _ = invert_update(model_fn, base, delta, 2, 2, 0.1, signed=True, **kw)
    assert not np.array_equal(signed, one)
    with pytest.raises(ValueError):
        invert_update(model_fn, base, delta, 2, 2, 0.1, restarts=0, **kw)


def test_local_steps_for():
    assert local_steps_for(50, 5, 50) == (5, True)
    assert local_steps_for(50, 5, 16) == (20, False)
    assert local_steps_for(10, 2, None) == (2, True)


def test_client_batch_size_reads_data_section():
    # regressão: até 2026-11-15 o runner ignorava data.batch_size e usava 16
    assert client_batch_size({"data": {"batch_size": 50}, "training": {}}) == 50
    assert client_batch_size({"data": {}, "training": {"batch_size": 8}}) == 8
    assert client_batch_size({"data": {}, "training": {}}) == 16


def test_batch_partition_limits_rank():
    for seed in range(20):
        groups = BatchPartitionSelection(group_size=2, seed=seed).groups(5)
        flat = [c for g in groups for c in g]
        assert sorted(flat) == list(range(5))  # partição: cada cliente em exatamente um grupo
        assert sorted(len(g) for g in groups) == [2, 3]  # resto fundido: ninguém sozinho
    sel = BatchPartitionSelection(group_size=2, groups_per_round=1, seed=0)
    groups = sel.groups(5)
    P = np.zeros((30, 5))
    for r in range(30):
        part = sel.select(r, 5)
        P[r, part] = 1.0 / len(part)
    assert np.linalg.matrix_rank(P) <= len(groups)
    assert isinstance(build_selector({"mode": "batch_partition", "group_size": 2}, 6, 0),
                      BatchPartitionSelection)


def _gi_cfg(tmp_path, **over):
    cfg = {
        "experiment": {"name": "gi", "seed": 3, "output_root": str(tmp_path)},
        "data": {"root": "data/raw", "num_clients": 3, "samples_per_client": 1,
                 "partition": "iid", "batch_size": 1},
        "model": {"name": "mlp", "hidden_dims": [10], "init": "paper"},
        "training": {"rounds": 6, "local_epochs": 2, "lr": 0.1},
        "participation": {"mode": "full"},
        "server": {"observation": "individual"},
        "defense": {"name": "none"},
        "attack": {"name": "gradient_inversion", "target_client": 0, "methods": ["analytic"]},
    }
    for k, v in over.items():
        node = cfg
        *path, last = k.split(".")
        for p in path:
            node = node.setdefault(p, {})
        node[last] = v
    return cfg


def test_runner_gradient_inversion_individual(tmp_path):
    s = run_experiment(_gi_cfg(tmp_path))
    att = s["attack"]
    assert att["regime"] == "individual" and att["num_samples"] == 1
    assert att["analytic_ssim"] > 0.99 and att["analytic_recovered_frac"] == 1.0
    assert att["gain_analytic_ssim"] > 0.2  # controle (outro cliente) bem pior
    art = np.load(next(tmp_path.glob("*/attack_artifacts.npz")))
    assert "gi__analytic__cands" in art and "gi__truth" in art


def test_runner_gradient_inversion_isolated_under_secure_agg(tmp_path):
    cfg = _gi_cfg(tmp_path, **{
        "server": {"observation": "aggregate", "freeze_after_round": 2},
        "defense.name": "secure_agg",
        "participation": {"mode": "random", "subset_size": 2},
        "training.rounds": 14,
        "attack.methods": ["analytic", "matching"],
        "attack.matching_params": {"iterations": 150},
    })
    att = run_experiment(cfg)["attack"]
    assert att["regime"] == "aggregate" and att["P_rank"] == 3
    assert att["recovery_rel_l2_post"] < 1e-8
    assert att["analytic_ssim"] > 0.99
    assert "matching_ssim" in att and "matching_ssim_control" in att


def test_control_client_never_shares_the_target_lot(tmp_path):
    cfg = _gi_cfg(tmp_path, **{
        "data.num_clients": 4,
        "server": {"observation": "aggregate", "freeze_after_round": 2},
        "defense.name": "secure_agg",
        "participation": {"mode": "batch_partition", "group_size": 2, "groups_per_round": 1},
        "training.rounds": 10,
    })
    cfg["experiment"]["seed"] = 0  # semente 0: lotes [[0, 1], [2, 3]], o cliente 1 divide o lote do alvo
    att = run_experiment(cfg)["attack"]
    lots = BatchPartitionSelection(group_size=2, seed=0).groups(4)
    assert [0, 1] in lots
    assert att["control_client"] not in (0, 1) and att["control_skipped"] == 1


def test_membership_auc_and_advantage():
    from plugins.gradient_inversion.membership import auc_and_advantage

    assert auc_and_advantage([3, 4, 5], [0, 1, 2]) == (1.0, 1.0)
    auc, adv = auc_and_advantage([1, 1], [1, 1])
    assert auc == 0.5 and adv == 0.0
    auc, _ = auc_and_advantage([0, 1], [2, 3])
    assert auc == 0.0


def test_runner_reports_membership_inference(tmp_path):
    cfg = _gi_cfg(tmp_path, **{"data.samples_per_client": 12, "data.batch_size": 12,
                               "model.hidden_dims": [32], "training.local_epochs": 5})
    att = run_experiment(cfg)["attack"]
    assert 0.0 <= att["mia_auc"] <= 1.0 and "mia_auc_control" in att
    assert att["mia_auc"] > 0.7  # o delta do alvo reduz a perda das amostras dele
    assert att["gain_mia_auc"] > 0.0


def test_unknown_dataset_raises():
    from data.datasets import load_dataset_flat

    with pytest.raises(ValueError):
        load_dataset_flat("cifar_inexistente")


def test_fracao_recuperada_do_casamento_e_um_a_um():
    """Uma reconstrução só recupera a amostra com que foi pareada (Húngaro), nunca duas."""
    from plugins.gradient_inversion.update_matching import match_batch

    rng = np.random.default_rng(0)
    um = np.zeros((28, 28))
    um[4:24, 13:15] = 1.0
    quase = um + rng.normal(0, 0.01, um.shape).clip(-0.01, 0.01)
    truth = np.stack([um.ravel(), quase.clip(0, 1).ravel()])
    recon = np.stack([um.ravel(), np.full(784, 0.5)])  # uma perfeita e uma inútil
    ev = match_batch(recon, truth)
    assert ev["recovered_frac"] == 0.5


def test_branco_nas_duas_escalas():
    """O candidato todo zero é avaliado na mesma regra dos candidatos analíticos."""
    from plugins.gradient_inversion.update_matching import candidates_vs_truth, match_batch

    rng = np.random.default_rng(0)
    truth = rng.uniform(0, 1, (4, 784))
    um = np.zeros((28, 28))
    um[4:24, 13:15] = 1.0
    truth[0] = um.ravel()
    media = match_batch(np.zeros_like(truth), truth)["ssim"]
    melhor = candidates_vs_truth(np.zeros((1, 784)), truth)["ssim"]
    assert melhor > media  # o melhor par do branco é o "1", bem acima da média dos pares


def test_rotulos_alinhados_ao_inicio_analitico():
    """Com início analítico, cada posição recebe o rótulo mais provável do seu candidato,
    preservando o multiconjunto de rótulos."""
    import torch

    from plugins.gradient_inversion.attack import GradientInversionAttack
    from models import make_model_fn

    model_fn = make_model_fn("mlp", seed=0, input_dim=4, hidden_dims=(8,), num_classes=3)
    atk = GradientInversionAttack.__new__(GradientInversionAttack)
    atk.model_fn = model_fn
    base = model_fn().state_dict()
    rng = np.random.default_rng(0)
    init = rng.uniform(0, 1, (3, 4))
    with torch.no_grad():
        pred = model_fn()(torch.as_tensor(init, dtype=torch.float32)).argmax(1).numpy()
    labels = np.sort(pred)[::-1].copy()  # mesmo multiconjunto, ordem trocada
    out = atk._align_labels(init, labels, base)
    assert sorted(out) == sorted(labels)
    assert (out == pred).all()
