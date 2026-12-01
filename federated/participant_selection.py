"""Políticas de seleção de participantes.

Todas as políticas são determinísticas dada a semente da execução. O servidor
passivo segue a política configurada; o servidor ativo pode delegar a escolha ao
ataque (participação controlada), o que é um campo rastreável do modelo de ameaça.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from itertools import combinations

import numpy as np


class ParticipantSelector(ABC):
    """Interface de seleção de participantes por rodada."""

    name: str = "base"

    @abstractmethod
    def select(self, round_idx: int, num_clients: int) -> list[int]:
        ...


class FullSelection(ParticipantSelector):
    """Todos os clientes em todas as rodadas (P de posto 1)."""

    name = "full"

    def select(self, round_idx, num_clients):
        return list(range(num_clients))


class FixedGroupSelection(ParticipantSelector):
    """Grupo fixo em todas as rodadas (P de posto 1)."""

    name = "fixed_group"

    def __init__(self, group: list[int]):
        self.group = sorted(group)

    def select(self, round_idx, num_clients):
        return list(self.group)


class RandomSelection(ParticipantSelector):
    """Subconjuntos aleatórios de tamanho k por rodada, com semente."""

    name = "random"

    def __init__(self, subset_size: int, seed: int = 0):
        self.subset_size = subset_size
        self.seed = seed

    def select(self, round_idx, num_clients):
        rng = np.random.default_rng([self.seed, round_idx])
        k = min(self.subset_size, num_clients)
        return sorted(rng.choice(num_clients, size=k, replace=False).tolist())


class PairsSelection(ParticipantSelector):
    """Enumera pares (i, j) em ordem determinística, ciclando depois.

    Para até 8 clientes cobre todos os pares antes de ciclar, o que garante
    posto completo de P (no espaço de pesos uniformes) com número de rodadas
    linear no número de clientes.
    """

    name = "pairs"

    def __init__(self, include_target: int | None = None):
        self.include_target = include_target
        self._pairs: list[tuple[int, int]] | None = None
        self._num_clients: int | None = None

    def _build(self, num_clients: int):
        pairs = list(combinations(range(num_clients), 2))
        if self.include_target is not None:
            pairs.sort(key=lambda p: (self.include_target not in p, p))
        self._pairs = pairs
        self._num_clients = num_clients

    def select(self, round_idx, num_clients):
        if self._pairs is None or self._num_clients != num_clients:
            self._build(num_clients)
        pair = self._pairs[round_idx % len(self._pairs)]
        return list(pair)


class RotationSelection(ParticipantSelector):
    """Janelas cíclicas de tamanho k sobre os clientes (sobreposição estruturada)."""

    name = "rotation"

    def __init__(self, subset_size: int, stride: int = 1):
        self.subset_size = subset_size
        self.stride = stride

    def select(self, round_idx, num_clients):
        k = min(self.subset_size, num_clients)
        start = (round_idx * self.stride) % num_clients
        return sorted((start + i) % num_clients for i in range(k))


class BatchPartitionSelection(ParticipantSelector):
    """Seleção estruturada por lotes fixos de clientes (defesa contra vazamento multi-rodada).

    Inspirada na partição em lotes do Multi-RoundSecAgg (Só et al., AAAI 2023): os
    clientes são divididos uma única vez em grupos fixos de tamanho `group_size`; cada
    rodada seleciona `groups_per_round` grupos inteiros. Clientes do mesmo grupo sempre
    participam juntos, então suas colunas em P são idênticas (pesos iguais) e nenhuma
    combinação linear dos agregados separa um cliente dos demais do seu grupo:
    posto(P) <= número de grupos. Não é a reprodução completa do protocolo de Só et al.
    (que também trata justiça de seleção e garantias formais); é o mecanismo central.
    """

    name = "batch_partition"

    def __init__(self, group_size: int, groups_per_round: int = 1, seed: int = 0):
        if group_size < 1:
            raise ValueError("group_size deve ser >= 1")
        self.group_size = group_size
        self.groups_per_round = groups_per_round
        self.seed = seed
        self._groups: list[list[int]] | None = None

    def groups(self, num_clients: int) -> list[list[int]]:
        if self._groups is None:
            perm = np.random.default_rng([self.seed, 104729]).permutation(num_clients)
            groups = [
                sorted(perm[i : i + self.group_size].tolist())
                for i in range(0, num_clients, self.group_size)
            ]
            # um resto menor que group_size formaria um grupo pequeno (no limite, um
            # cliente sozinho, totalmente exposto): ele é fundido ao grupo anterior
            if len(groups) > 1 and len(groups[-1]) < self.group_size:
                rest = groups.pop()  # pop antes: o alvo da atribuição é avaliado depois do lado direito
                groups[-1] = sorted(groups[-1] + rest)
            self._groups = groups
        return self._groups

    def select(self, round_idx, num_clients):
        groups = self.groups(num_clients)
        g = min(self.groups_per_round, len(groups))
        rng = np.random.default_rng([self.seed, round_idx, 7])
        chosen = rng.choice(len(groups), size=g, replace=False)
        return sorted(c for i in chosen for c in groups[i])


def build_selector(cfg: dict, num_clients: int, seed: int) -> ParticipantSelector:
    """Constrói o seletor a partir do bloco participation da configuração."""
    mode = cfg.get("mode", "full")
    if mode == "full":
        return FullSelection()
    if mode == "fixed_group":
        return FixedGroupSelection(cfg["group"])
    if mode == "random":
        return RandomSelection(cfg.get("subset_size", num_clients), seed=seed)
    if mode == "pairs":
        return PairsSelection(include_target=cfg.get("include_target"))
    if mode == "rotation":
        return RotationSelection(cfg.get("subset_size", num_clients), cfg.get("stride", 1))
    if mode == "batch_partition":
        return BatchPartitionSelection(
            cfg.get("group_size", 2), cfg.get("groups_per_round", 1), seed=seed
        )
    raise ValueError(f"modo de participação desconhecido: {mode}")
