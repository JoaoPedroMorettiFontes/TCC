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


def test_servidor_agrega_pelo_agregador_configurado():
    """O caminho do servidor passa pelo agregador recebido (não por uma cópia da média)."""
    from federated.aggregation import Aggregator
    from federated.server import FederatedServer
    from federated.types import ClientUpdate

    class Marcador(Aggregator):
        name = "marcador"

        def __init__(self):
            self.chamadas = 0

        def aggregate(self, vectors, weights):
            self.chamadas += 1
            return FedAvg().aggregate(vectors, weights)

    agregador = Marcador()
    servidor = FederatedServer(global_state=OrderedDict(), clients={}, selector=None,
                               aggregator=agregador)
    ups = [ClientUpdate(0, 10, np.array([1.0, 2.0])), ClientUpdate(1, 30, np.array([5.0, 6.0]))]
    media = servidor._weighted_mean(ups, {u.client_id: u.vector for u in ups})
    assert agregador.chamadas == 1
    assert np.allclose(media, (10 * ups[0].vector + 30 * ups[1].vector) / 40)


def test_media_do_servidor_coincide_com_o_flower():
    """A média ponderada da plataforma coincide com flwr.server.strategy.aggregate.aggregate,
    a função que a estratégia FedAvg do Flower usa (diferença só de arredondamento)."""
    import pytest

    flwr_aggregate = pytest.importorskip("flwr.server.strategy.aggregate").aggregate
    rng = np.random.default_rng(0)
    base = rng.standard_normal(50)
    n = [16, 40, 7]
    deltas = [rng.standard_normal(50) * 1e-2 for _ in n]
    # Flower agrega os pesos locais; a plataforma agrega os deltas e soma ao modelo global.
    flower = flwr_aggregate([([base + d], ni) for d, ni in zip(deltas, n)])[0]
    plataforma = base + FedAvg().aggregate(deltas, np.array(n, dtype=np.float64))
    assert np.allclose(flower, plataforma, rtol=0, atol=1e-12)
