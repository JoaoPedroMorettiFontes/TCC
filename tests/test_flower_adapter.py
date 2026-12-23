"""Valida a lógica do adapter Flower (RecordingFedAvg) sem o backend Ray.

A execução completa via start_simulation exige Ray (Linux/WSL; no Windows o raylet não
inicia): ver tests/test_flower_e2e.py. Estes testes cobrem a lógica da strategy:
seleção de participantes, agregação ponderada, modelo global fixo, observações e
verdade fundamental e repasse das observações ao ataque.
"""

import numpy as np
import pytest

from flwr.common import FitRes, Status, Code, ndarrays_to_parameters, parameters_to_ndarrays

from experiments.flower_adapter import RecordingFedAvg
from federated.participant_selection import FullSelection, PairsSelection


class MockProxy:
    def __init__(self, partition_id):
        self.partition_id = partition_id
        self.cid = str(1000 + partition_id)


class MockClientManager:
    def __init__(self, num_clients):
        self._proxies = {MockProxy(i).cid: MockProxy(i) for i in range(num_clients)}

    def all(self):
        return dict(self._proxies)


def make_fit_res(value: float, dim: int = 4, num_examples: int = 1) -> FitRes:
    return FitRes(
        status=Status(code=Code.OK, message="ok"),
        parameters=ndarrays_to_parameters(
            [np.full(dim, value, dtype=np.float32)]
        ),
        num_examples=num_examples,
        metrics={},
    )


def make_strategy(keep_global_fixed=True, selector=None, attack=None, initial_value=0.0):
    initial = ndarrays_to_parameters(
        [np.full(4, initial_value, dtype=np.float32)]
    )
    return RecordingFedAvg(
        initial_parameters=initial,
        selector=selector or FullSelection(),
        keep_global_fixed=keep_global_fixed,
        num_clients=2,
        attack=attack,
    )


def test_configure_fit_respects_selector():
    strategy = make_strategy(selector=PairsSelection())
    manager = MockClientManager(num_clients=3)
    pairs = [strategy.configure_fit(r, strategy.current_parameters, manager) for r in (1, 2, 3)]
    partitions = [[p.partition_id for p, _ in ins] for ins in pairs]
    assert partitions == [[0, 1], [0, 2], [1, 2]]
    for r, ins in enumerate(pairs, start=1):
        assert all(fit_ins.config["server_round"] == r for _, fit_ins in ins)


def test_aggregate_fit_weighted_mean_and_fixed_model():
    strategy = make_strategy(keep_global_fixed=True)
    manager = MockClientManager(num_clients=2)
    strategy.configure_fit(1, strategy.current_parameters, manager)
    results = [(MockProxy(0), make_fit_res(1.0, num_examples=1)),
               (MockProxy(1), make_fit_res(3.0, num_examples=3))]
    new_params, _ = strategy.aggregate_fit(1, results, [])

    obs = strategy.observations[0]
    assert obs.participants == [0, 1]
    assert obs.weights[0] == pytest.approx(0.25)
    assert obs.weights[1] == pytest.approx(0.75)
    assert np.allclose(obs.aggregate_vector, np.full(4, 2.5))

    # modelo global fixo: parâmetros retornados são os mesmos (zeros)
    assert np.allclose(parameters_to_ndarrays(new_params)[0], 0.0)
    assert strategy.truth.rounds[0].vectors_post_defense[0] is not None


def test_aggregate_fit_applies_update_when_not_fixed():
    strategy = make_strategy(keep_global_fixed=False, initial_value=1.0)
    manager = MockClientManager(num_clients=2)
    strategy.configure_fit(1, strategy.current_parameters, manager)
    results = [(MockProxy(0), make_fit_res(1.0, num_examples=1)),
               (MockProxy(1), make_fit_res(3.0, num_examples=3))]
    new_params, _ = strategy.aggregate_fit(1, results, [])
    assert np.allclose(parameters_to_ndarrays(new_params)[0], 1.0 + 2.5)


def test_attack_receives_recorded_observations():
    class Registra:
        def __init__(self):
            self.vistas = []

        def observe(self, obs):
            self.vistas.append(obs)

    attack = Registra()
    strategy = make_strategy(keep_global_fixed=True, attack=attack)
    manager = MockClientManager(num_clients=2)
    strategy.configure_fit(1, strategy.current_parameters, manager)
    strategy.aggregate_fit(1, [(MockProxy(0), make_fit_res(1.0)), (MockProxy(1), make_fit_res(2.0))], [])
    assert [o.weights for o in attack.vistas] == [{0: 0.5, 1: 0.5}]


def test_configuracoes_nao_suportadas_sao_recusadas():
    import yaml

    from experiments import catalog
    from experiments.flower_adapter import unsupported_settings

    for nome in ("controlled_baseline", "paper_replication"):
        cfg = yaml.safe_load(catalog.find_file(nome).read_text(encoding="utf-8"))
        assert unsupported_settings(cfg) == []
    cfg = {"server": {"freeze_after_round": 30}, "training": {"momentum": 0.9},
           "defense": {"name": "he_ckks"}}
    assert unsupported_settings(cfg) == ["server.freeze_after_round", "training.momentum",
                                         "defense.name=he_ckks"]
