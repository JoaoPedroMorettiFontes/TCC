"""Utilitários de estado de modelo.

A representação canônica de contribuição é o delta (estado local menos estado global)
achatado em float64, numa ordem determinística (ordem de inserção do state_dict). A
agregação FedAvg é linear, então atualizar o modelo global por w + média(deltas) é
algebricamente idêntico à média ponderada dos estados locais.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch


def clone_state(state: dict) -> OrderedDict:
    """Cópia profunda de um state_dict para CPU."""
    return OrderedDict(
        (k, v.detach().cpu().clone()) for k, v in state.items()
    )


def state_to_vector(state: dict) -> np.ndarray:
    """Achata o estado em vetor float64 com ordem determinística."""
    return np.concatenate(
        [v.detach().cpu().numpy().reshape(-1).astype(np.float64) for v in state.values()]
    )


def vector_to_state(vector: np.ndarray, template: dict) -> OrderedDict:
    """Reconstrói o estado a partir do vetor, usando o template para formas e dtypes."""
    out = OrderedDict()
    offset = 0
    for key, ref in template.items():
        n = ref.numel()
        chunk = vector[offset : offset + n]
        out[key] = torch.as_tensor(chunk, dtype=ref.dtype).reshape(ref.shape).clone()
        offset += n
    if offset != vector.size:
        raise ValueError(
            f"vetor com {vector.size} elementos não casa com o template ({offset})"
        )
    return out


def apply_delta(state: dict, delta: np.ndarray) -> OrderedDict:
    """Retorna novo estado igual ao estado somado ao delta achatado."""
    updated_vector = state_to_vector(state) + delta
    return vector_to_state(updated_vector, state)


def weighted_average(states: list[dict], weights: np.ndarray) -> OrderedDict:
    """Média ponderada de estados (pesos normalizados internamente)."""
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()
    template = states[0]
    out = OrderedDict()
    for key in template:
        acc = torch.zeros_like(template[key], dtype=torch.float64)
        for state, w in zip(states, weights):
            acc += state[key].detach().cpu().double() * float(w)
        out[key] = acc.to(template[key].dtype).clone()
    return out
