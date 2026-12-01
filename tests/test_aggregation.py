"""Corretude da agregação FedAvg e equivalência delta/estado."""

import numpy as np
from collections import OrderedDict

from federated.aggregation import FedAvg
from federated.state import apply_delta, state_to_vector, weighted_average


def _state(values):
    return OrderedDict(
        {
            "w": values[0],
            "b": values[1],
        }
    )


def test_fedavg_weighted_mean():
    import torch

    v1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    v2 = np.array([0.0, 3.0, 0.0], dtype=np.float64)
    agg = FedAvg().aggregate([v1, v2], np.array([1, 3]))
    expected = (1 * v1 + 3 * v2) / 4
    assert np.allclose(agg, expected)


def test_delta_update_matches_weighted_average_states():
    import torch

    w0 = _state([torch.zeros(2), torch.zeros(1)])
    s1 = _state([torch.ones(2), torch.zeros(1)])
    s2 = _state([torch.zeros(2), torch.full((1,), 2.0)])

    d1 = state_to_vector(s1) - state_to_vector(w0)
    d2 = state_to_vector(s2) - state_to_vector(w0)
    weights = np.array([1.0, 1.0])
    agg = FedAvg().aggregate([d1, d2], weights)

    updated = apply_delta(w0, agg)
    expected = weighted_average([w0, s1, s2], np.array([0.0, 0.5, 0.5]))
    for key in expected:
        assert np.allclose(updated[key].numpy(), expected[key].numpy())
