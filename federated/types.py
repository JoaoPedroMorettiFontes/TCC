"""Tipos compartilhados entre cliente, servidor, defesas e ataques."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ClientUpdate:
    """Resultado do treino local, já transformado pelas defesas de cliente.

    vector: delta pós-defesa (o que o cliente envia). None quando a defesa produz
    apenas cifra (HE), impedindo uso acidental do texto claro pelo servidor.
    meta: métricas locais, custos e, para avaliação, o vetor pré-defesa.
    """

    client_id: int
    num_samples: int
    vector: np.ndarray | None
    meta: dict = field(default_factory=dict)

    @property
    def ciphertext(self) -> bytes | None:
        return self.meta.get("ciphertext")


@dataclass
class RoundObservation:
    """Registro explícito do que o servidor observa numa rodada.

    mode:
      "individual": o servidor vê cada delta G_i, sem ponderação (FedAvg clássico); os
        pesos p_ri vêm em `weights`;
      "aggregate": o servidor vê apenas o agregado A_r = sum_i p_ri * G_i;
      "partial": o agregado e, em claro, o delta de alguns clientes (server.visible_clients).
    aggregate_vector: média ponderada dos deltas (sempre disponível ao servidor,
    pois é o que atualiza o modelo global).
    global_state: estado global distribuído na rodada (preenchido pelo servidor).
    individual_vectors: todos os participantes no modo "individual"; só os visíveis no "partial".
    linear_aggregate: o agregado é a média ponderada; False se uma defesa trocou o agregador
    (aí não vale subtrair deltas conhecidos nem isolar por mínimos quadrados).
    """

    round_idx: int
    participants: list[int]
    weights: dict[int, float]
    num_samples: dict[int, int]
    mode: str
    aggregate_vector: np.ndarray | None
    individual_vectors: dict[int, np.ndarray] | None = None
    ciphertexts: dict[int, bytes] | None = None
    efficiency: dict = field(default_factory=dict)
    # Estado global que o servidor distribuiu nesta rodada (o próprio servidor o conhece).
    # Necessário aos ataques que reconstroem os pesos locais como estado global + delta.
    global_state: dict | None = None
    linear_aggregate: bool = True


@dataclass
class GroundTruthRound:
    """Verdade fundamental de uma rodada, usada apenas na avaliação pós-execução."""

    round_idx: int
    participants: list[int]
    vectors_post_defense: dict[int, np.ndarray] = field(default_factory=dict)
    vectors_pre_defense: dict[int, np.ndarray] = field(default_factory=dict)


@dataclass
class GroundTruth:
    rounds: list[GroundTruthRound] = field(default_factory=list)

    def mean_vector(
        self, client_id: int, kind: str = "post", min_round: int = 0
    ) -> np.ndarray | None:
        vecs = [
            (r.vectors_post_defense if kind == "post" else r.vectors_pre_defense)[client_id]
            for r in self.rounds
            if r.round_idx >= min_round
            and client_id
            in (r.vectors_post_defense if kind == "post" else r.vectors_pre_defense)
        ]
        if not vecs:
            return None
        return np.mean(np.stack(vecs), axis=0)

    def client_ids(self) -> list[int]:
        ids: set[int] = set()
        for r in self.rounds:
            ids.update(r.vectors_post_defense.keys())
            ids.update(r.vectors_pre_defense.keys())
        return sorted(ids)
