"""Cenário LoRA: modelo-base congelado fora do estado federado e vazamento pelo adaptador."""

import numpy as np
import torch

from attacks.gradient_inversion.update_matching import analytic_candidates, candidates_vs_truth
from federated.state import clone_state, state_to_vector, vector_to_state
from models import make_model_fn

# pré-treino pequeno (1 época, 16 neurônios) para o teste ser rápido num clone novo
KW = {"hidden_dims": [16], "rank": 2, "pretrain_dataset": "fashion_mnist", "pretrain_epochs": 1}


def test_lora_state_contains_only_adapters_and_base_is_frozen(mnist_small):
    x, y = mnist_small
    f = make_model_fn("lora_mlp", seed=1, **KW)
    m = f()
    assert list(m.state_dict()) == ["net.0.lora_A", "net.0.lora_B", "net.2.lora_A", "net.2.lora_B"]
    assert all(float(v.abs().sum()) == 0 for k, v in m.state_dict().items() if "lora_B" in k)
    w0 = m.net[0].w0.clone()
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    for _ in range(3):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(m(x[:8]), y[:8]).backward()
        opt.step()
    assert torch.equal(m.net[0].w0, w0)  # modelo-base congelado
    assert float(m.net[0].lora_B.abs().sum()) > 0
    full = make_model_fn("pretrained_mlp", seed=1, **KW)()
    with torch.no_grad():  # LoRA com B = 0 começa idêntico ao modelo-base
        assert torch.allclose(f()(x[:4]), full(x[:4]), atol=1e-5)


def test_lora_analytic_recovers_single_sample(mnist_small):
    x, y = mnist_small
    f = make_model_fn("lora_mlp", seed=2, **KW)
    m = f()
    base = clone_state(m.state_dict())
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    for _ in range(5):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(m(x[3:4]), y[3:4]).backward()
        opt.step()
    delta = state_to_vector(m.state_dict()) - state_to_vector(base)
    cands, units, _ = analytic_candidates(vector_to_state(delta, base))
    assert len(units) == 2  # uma linha de dA por posto
    assert candidates_vs_truth(cands, x[3:4].numpy())["ssim"] > 0.99
    assert np.isclose(cands.max(), 1.0)
