"""Servidor que adultera o modelo (módulo de impressão, Fowl et al. 2022): construção, recuperação
exata num passo, integração com o servidor e com o runner, validação da interface."""

import numpy as np
import torch

from plugins.gradient_inversion.imprint import (
    brightness,
    craft_imprint,
    imprint_candidates,
    thresholds_from_public,
)
from experiments.runner import run_experiment
from models.mlp import MLP
from ui import services as svc


def _one_sgd_step_delta(state: dict, x: np.ndarray, y: np.ndarray, lr: float = 0.1) -> dict:
    model = MLP(hidden_dims=(64,))
    model.load_state_dict(state)
    loss = torch.nn.functional.cross_entropy(model(torch.as_tensor(x, dtype=torch.float32)),
                                             torch.as_tensor(y))
    grads = torch.autograd.grad(loss, list(model.parameters()))
    return {k: -lr * g.detach() for k, g in zip(state.keys(), grads)}


def test_crafted_layer_measures_brightness_by_bins():
    rng = np.random.default_rng(0)
    public = rng.random((500, 784)) * rng.random((500, 1))  # brilhos espalhados
    thr = thresholds_from_public(public, 64)
    assert np.all(np.diff(thr) > 0) and len(thr) == 64
    state = craft_imprint(MLP(hidden_dims=(64,)).state_dict(), thr, seed=1)
    w = state["net.0.weight"].numpy() if "net.0.weight" in state else list(state.values())[0].numpy()
    assert np.allclose(w, 1.0 / 784)
    nxt = list(state.values())[2].numpy()
    assert np.allclose(nxt, nxt[:, :1])  # colunas iguais: dL/da_i igual em todos os neurônios


def test_one_step_recovers_samples_in_distinct_bins_exactly():
    rng = np.random.default_rng(3)
    public = rng.random((2000, 784)) * rng.uniform(0.05, 0.6, (2000, 1))
    thr = thresholds_from_public(public, 64)
    # oito amostras com brilhos em faixas distintas (entre limiares consecutivos espaçados)
    targets = thr[[2, 9, 17, 25, 33, 41, 50, 58]] + 1e-4
    x = rng.random((8, 784))
    x = x / x.mean(axis=1, keepdims=True) * targets[:, None]
    assert np.all(np.digitize(brightness(x), thr) == [3, 10, 18, 26, 34, 42, 51, 59])
    y = rng.integers(0, 10, 8)
    state = craft_imprint(MLP(hidden_dims=(64,)).state_dict(), thr, seed=5)
    delta = _one_sgd_step_delta(state, x, y)
    cands, bins, _ = imprint_candidates(delta, thr)
    assert len(cands) == 8
    err = max(np.abs(cands - x[i]).max() for i, cands in
              [(i, min(cands, key=lambda c: np.abs(c - x[i]).max())) for i in range(8)])
    assert err < 1e-4, err


def test_server_sends_crafted_model_only_when_frozen_and_global_model_is_untouched(tmp_path):
    cfg = svc.apply_form(svc.load_preset("vitrine_gi_imprint"), {
        "num_clients": 3, "samples_per_client": 8, "batch_size": 8, "rounds": 4, "freeze_after_round": 2,
        "hidden_dims": [64], "local_epochs": 1, "attack": "gradient_inversion",
        "attack_params": {"methods": ["imprint"]}})
    cfg["experiment"]["output_root"] = str(tmp_path)
    summary = run_experiment(cfg)
    att = summary["attack"]
    assert att["model_manipulated"] == "imprint" and att["imprint_bins"] == 64
    # um passo local em lote completo: a maior parte das 8 amostras sai exata
    assert att["imprint_recovered_frac"] >= 0.75, att
    assert att["imprint_ssim"] > att.get("imprint_ssim_control", 0)
    import pandas as pd

    rounds = pd.read_csv(next(tmp_path.glob("*__seed*")) / "rounds.csv")
    assert rounds["model_manipulated"].tolist() == [False, False, True, True]
    # a acurácia relatada é a do modelo global honesto: igual nas rodadas congeladas
    assert rounds["test_accuracy"].iloc[2] == rounds["test_accuracy"].iloc[3]


def test_validation_requires_capability_freeze_and_relu_mlp():
    base = svc.load_preset("vitrine_gi_imprint")
    assert svc.validate_config(base)[0] == []
    no_cap = svc.apply_form(base, {"model_manipulation": False})
    assert any("model_manipulation" in e for e in svc.validate_config(no_cap)[0])
    no_freeze = svc.apply_form(base, {"freeze_after_round": 0})
    assert any("congelado" in e for e in svc.validate_config(no_freeze)[0])
    sig = svc.apply_form(base, {"activation": "sigmoid"})
    assert any("relu" in e for e in svc.validate_config(sig)[0])
    cnn = svc.apply_form(base, {"model_name": "cnn"})
    assert any("MLP" in e for e in svc.validate_config(cnn)[0])
    only_cap = svc.apply_form(svc.load_preset("gradient_inversion"), {"model_manipulation": True})
    assert any("só tem efeito" in w for w in svc.validate_config(only_cap)[1])


def test_row_noise_keeps_noiseless_state_and_lowers_row_similarity():
    from plugins.gradient_inversion.imprint import max_row_cosine

    rng = np.random.default_rng(0)
    thr = thresholds_from_public(rng.random((500, 784)) * rng.random((500, 1)), 64)
    base = MLP(hidden_dims=(64,)).state_dict()
    plain = craft_imprint(base, thr, seed=3)
    again = craft_imprint(base, thr, seed=3, row_noise=0.0)
    assert all(torch.equal(plain[k], again[k]) for k in plain)  # sem ruído: o mesmo estado de antes
    noisy = craft_imprint(base, thr, seed=3, row_noise=1.0)
    wk = list(plain.keys())[0]
    assert max_row_cosine(plain[wk]) > 1 - 1e-9  # linhas idênticas
    assert max_row_cosine(noisy[wk]) < 0.8       # esperado perto de 1 / (1 + 1) = 0,5
    keys = list(plain.keys())
    assert torch.equal(plain[keys[2]], noisy[keys[2]])  # só a primeira camada muda
    assert torch.equal(plain[keys[1]], noisy[keys[1]])


def test_max_row_cosine_of_random_rows_is_small():
    from plugins.gradient_inversion.imprint import max_row_cosine

    w = np.random.default_rng(1).standard_normal((64, 784))
    assert max_row_cosine(w) < 0.25
    w[5] = 2 * w[9]
    assert abs(max_row_cosine(w) - 1.0) < 1e-12
