"""O treino local deve ser determinístico e constante entre rodadas."""

from collections import OrderedDict

import numpy as np
import torch

from federated.client import FederatedClient
from federated.state import apply_delta
from models import make_model_fn


def _client(mnist, client_id=0, seed=123):
    x_train, y_train, _, _ = mnist
    x = x_train[:30]
    y = y_train[:30]
    model_fn = make_model_fn("mlp", seed=0, input_dim=784, hidden_dims=(4,), num_classes=10)
    return FederatedClient(
        client_id=client_id,
        x=x,
        y=y,
        model_fn=model_fn,
        seed=seed,
        local_epochs=2,
        lr=0.1,
        batch_size=8,
    ), model_fn


def test_repeated_local_train_is_bitwise_identical(mnist):
    client, model_fn = _client(mnist)
    state = OrderedDict(model_fn().state_dict())
    u1 = client.local_train(state, round_idx=0)
    u2 = client.local_train(state, round_idx=1)
    assert u1.vector is not None and u2.vector is not None
    assert np.array_equal(u1.vector, u2.vector)


def test_local_train_changes_with_input_state(mnist):
    client, model_fn = _client(mnist)
    state = OrderedDict(model_fn().state_dict())
    u1 = client.local_train(state, round_idx=0)
    perturbed = apply_delta(state, np.full(u1.vector.size, 0.01))
    u2 = client.local_train(perturbed, round_idx=0)
    assert not np.array_equal(u1.vector, u2.vector)
