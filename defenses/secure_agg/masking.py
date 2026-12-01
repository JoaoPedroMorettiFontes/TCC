"""Simulação de agregação segura por máscaras aditivas pareadas.

Fidelidade no essencial do protocolo de Bonawitz et al. (CCS 2017): para cada
par de clientes, ambos derivam a mesma máscara; um soma +m, o outro -m, de modo
que as máscaras se cancelam na soma. O servidor recebe apenas a soma final, e
nenhum vetor individual existe em claro do lado do servidor. Não há tratamento
de abandono (extensão), e os clientes pré-escalam pelo peso FedAvg p_ri antes de
mascarar, de modo que a soma observada é a média ponderada do agregado.
"""

from __future__ import annotations

import time

import numpy as np

from federated.types import ClientUpdate


class SimulatedSecureAggregation:
    name = "secure_agg"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def run_round(
        self, updates: list[ClientUpdate], round_idx: int
    ) -> tuple[np.ndarray, dict]:
        """Retorna (agregado observado pelo servidor, metadados de custo)."""
        t0 = time.perf_counter()
        total_samples = sum(u.num_samples for u in updates)
        d = updates[0].vector.size

        # Pré-escala FedAvg: cada cliente aplica seu peso p_i = n_i / N antes de mascarar.
        masked = [
            np.array(u.vector, dtype=np.float64, copy=True) * (u.num_samples / total_samples)
            for u in updates
        ]

        comm_bytes = 0
        num_pairs = 0
        for i in range(len(updates)):
            for j in range(i + 1, len(updates)):
                a = updates[i].client_id
                b = updates[j].client_id
                rng = np.random.default_rng([self.seed, round_idx, min(a, b), max(a, b)])
                mask = rng.standard_normal(d)
                masked[i] += mask
                masked[j] -= mask
                comm_bytes += 2 * d * 8
                num_pairs += 1

        # O servidor observa apenas a soma; as máscaras se cancelam (até erro de ponto flutuante).
        observed = np.sum(masked, axis=0)

        meta = {
            "secure_agg_time_s": time.perf_counter() - t0,
            "secure_agg_comm_bytes": comm_bytes,
            "secure_agg_num_pairs": num_pairs,
        }
        return observed, meta
