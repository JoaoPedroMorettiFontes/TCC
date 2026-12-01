"""Coleta do que o servidor observa sobre as atualizações dos clientes.

Usado por ataques que precisam da atualização (delta) de um cliente específico:
  - regime "individual": o servidor vê cada delta (FedAvg clássico); guarda-se o delta
    de cada cliente na última rodada em que participou, com o estado global daquela rodada;
  - regime "aggregate": o servidor vê só agregados; o delta de cada cliente é estimado
    pelo isolamento multi-rodada (G_hat = pinv(P) A), que exige modelo global fixo.
O número de amostras de cada cliente (n_i) é conhecido do servidor: entra nos pesos FedAvg.
"""

from __future__ import annotations

import numpy as np

from attacks.isolation import ContributionIsolationAttack
from federated.state import state_to_vector
from federated.types import RoundObservation


class UpdateCollector:
    def __init__(self, target_client: int | None = None):
        self.start_round = 0
        self.isolation = ContributionIsolationAttack(target_client=target_client)
        # cid -> (rodada, delta observado, estado global da rodada)
        self.individual: dict[int, tuple[int, np.ndarray, dict]] = {}
        # cid -> (estado base achatado, soma dos deltas observados sobre essa base, contagem):
        # com modelo global fixo, o servidor que vê cada delta pode fazer a média das
        # observações repetidas (atenua ruído de DP por 1/raiz(k), como no isolamento)
        self._sums: dict[int, tuple[np.ndarray | None, np.ndarray, int]] = {}
        self.global_states: list[dict] = []
        self.num_samples: dict[int, int] = {}
        self.mode: str | None = None

    def observe(self, obs: RoundObservation) -> None:
        if obs.round_idx < self.start_round:
            return
        self.mode = obs.mode
        self.num_samples.update({int(c): int(n) for c, n in obs.num_samples.items()})
        if obs.global_state is not None:
            self.global_states.append(obs.global_state)
        if obs.aggregate_vector is not None:
            self.isolation.observe(obs)
        if obs.individual_vectors:
            base_vec = state_to_vector(obs.global_state) if obs.global_state is not None else None
            for cid, vec in obs.individual_vectors.items():
                cid = int(cid)
                v = np.array(vec, dtype=np.float64)
                self.individual[cid] = (obs.round_idx, v, obs.global_state)
                prev = self._sums.get(cid)
                if prev is not None and base_vec is not None and prev[0] is not None \
                        and np.array_equal(prev[0], base_vec):
                    self._sums[cid] = (prev[0], prev[1] + v, prev[2] + 1)
                else:
                    self._sums[cid] = (base_vec, v.copy(), 1)

    def resolve_regime(self, requested: str) -> str:
        if requested != "auto":
            return requested
        return "individual" if self.individual else "aggregate"

    def global_fixed(self) -> bool | None:
        if len(self.global_states) < 2:
            return None
        ref = state_to_vector(self.global_states[0])
        return all(np.array_equal(ref, state_to_vector(s)) for s in self.global_states[1:])

    def update_of(
        self, client: int, regime: str, average: bool = False
    ) -> tuple[np.ndarray, dict, dict]:
        """(delta estimado do cliente, estado global base, metadados) no regime dado.

        average=True (regime individual): média dos deltas do cliente observados sobre o
        mesmo estado global da última observação (modelo fixo); senão, só a última.
        """
        meta: dict = {"regime": regime}
        if regime == "individual":
            if client not in self.individual:
                raise ValueError(f"cliente {client} nunca observado individualmente")
            round_idx, delta, base = self.individual[client]
            meta["source_round"] = round_idx
            if average:
                _, total, count = self._sums[client]
                delta = total / count
                meta["averaged_rounds"] = int(count)
            return delta, base, meta
        if not self.isolation.rounds:
            raise ValueError("nenhum agregado observado")
        g_hat, p_matrix = self.isolation.solve()
        if client >= g_hat.shape[0]:
            raise ValueError(f"cliente {client} nunca participou")
        meta.update(
            P_rank=int(np.linalg.matrix_rank(p_matrix)),
            P_condition=float(np.linalg.cond(p_matrix)),
            num_rounds=int(p_matrix.shape[0]),
        )
        return g_hat[client], self.global_states[0], meta
