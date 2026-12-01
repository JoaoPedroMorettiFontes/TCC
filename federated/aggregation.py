"""Agregadores de contribuições federadas."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict

import numpy as np


class Aggregator(ABC):
    """Interface de agregação sobre vetores de delta ponderados por amostras."""

    name: str = "base"

    @abstractmethod
    def aggregate(self, vectors: list[np.ndarray | None], weights: np.ndarray) -> np.ndarray:
        """Retorna a média ponderada dos vetores (pesos normalizados internamente)."""


class FedAvg(Aggregator):
    """Média ponderada pelo número de amostras (McMahan et al. 2017)."""

    name = "fedavg"

    def aggregate(self, vectors, weights):
        weights = np.asarray(weights, dtype=np.float64)
        weights = weights / weights.sum()
        acc = np.zeros_like(vectors[0], dtype=np.float64)
        for vec, w in zip(vectors, weights):
            if vec is None:
                raise ValueError("FedAvg em texto claro não aceita vetores cifrados")
            acc += vec * float(w)
        return acc


AGGREGATORS: dict[str, type[Aggregator]] = {"fedavg": FedAvg}


def build_aggregator(name: str) -> Aggregator:
    if name not in AGGREGATORS:
        raise ValueError(f"agregador desconhecido: {name}")
    return AGGREGATORS[name]()
