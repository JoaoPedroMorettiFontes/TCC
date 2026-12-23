"""Simulação de agregação segura por máscaras aditivas pareadas.

Simula a FUNCIONALIDADE da agregação segura de Bonawitz et al. (CCS 2017), o servidor
recebe só a soma, com o mascaramento pareado do protocolo básico: para cada par de clientes,
ambos derivam a mesma máscara; um soma +m, o outro -m, e as máscaras se cancelam na soma.
Os clientes pré-escalam pelo peso FedAvg p_ri antes de mascarar, de modo que a soma observada
é a média ponderada do agregado.

Diferenças em relação ao protocolo (nenhuma muda o que o ataque recebe, só a soma):
  - as máscaras vêm da semente do experimento, no lugar do acordo de chaves Diffie-Hellman
    seguido de gerador pseudoaleatório;
  - as máscaras são gaussianas em ponto flutuante, não uniformes num anel inteiro (sem
    quantização nem aritmética modular): o cancelamento é exato até o erro de ponto
    flutuante, e um vetor mascarado isolado não teria sigilo perfeito;
  - não há máscara dupla, compartilhamento de segredos, limiar de sobreviventes nem
    tratamento de abandono.

secure_agg_comm_bytes conta 2·d·8 bytes por par, isto é, o volume das máscaras SE fossem
transmitidas por inteiro (cresce com n²·d). No protocolo real as máscaras não trafegam: cada
cliente envia um vetor de d posições mais material de chaves de ordem n. A coluna não é o
custo de comunicação do protocolo.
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
