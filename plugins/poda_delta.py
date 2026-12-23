"""Extensão de exemplo (defesa): poda do delta pelas menores magnitudes.

Cada cliente zera a fração `prune_ratio` das coordenadas do delta de menor valor absoluto
antes de enviar, e manda só as maiores. É a esparsificação do gradiente que Zhu et al. [4]
avaliam como defesa contra o DLG; aqui ela age sobre o delta de vários passos locais.

Serve de modelo para escrever uma defesa de cliente: uma classe com transform(vetor, cliente,
rodada) -> (vetor, metadados) e uma função registrada com @register_defense que a monta a
partir do bloco `defense` do YAML. Nenhum arquivo da plataforma precisa mudar: este arquivo
estar em plugins/ basta para a defesa aparecer na interface e valer no YAML
(defense: {name: poda_delta, prune_ratio: 0.9}).
"""

from __future__ import annotations

import time

import numpy as np

from defenses.base import ClientDefense
from experiments.catalog import Param, register_defense


class DeltaPruning(ClientDefense):
    name = "poda_delta"

    def __init__(self, prune_ratio: float = 0.5):
        if not 0.0 <= prune_ratio < 1.0:
            raise ValueError("prune_ratio deve estar em [0, 1)")
        self.prune_ratio = float(prune_ratio)

    def transform(self, vector: np.ndarray, client_id: int, round_idx: int):
        t0 = time.perf_counter()
        v = np.array(vector, dtype=np.float64, copy=True)
        k = int(np.floor(self.prune_ratio * v.size))  # quantas coordenadas zerar
        if k > 0:
            v[np.argpartition(np.abs(v), k - 1)[:k]] = 0.0
        return v, {"pruned_frac": k / max(1, v.size), "defense_time_s": time.perf_counter() - t0}


def _validate(cfg: dict):
    ratio = float((cfg.get("defense") or {}).get("prune_ratio", 0.5))
    errors = [] if 0.0 <= ratio < 1.0 else ["prune_ratio deve estar em [0, 1)"]
    return errors, []


@register_defense(
    "poda_delta",
    label="Poda do delta (menores magnitudes zeradas)",
    description="Cada cliente zera a fração prune_ratio das coordenadas de menor magnitude do delta "
                "e envia só as maiores (esparsificação). O servidor continua vendo cada delta podado.",
    references="Zhu et al. (DLG) [4], seção de defesas",
    params=(
        Param("prune_ratio", "Fração zerada", "float", 0.5, min=0.0, max=0.999,
              help="0,9 = só os 10% maiores em magnitude são enviados"),
    ),
    validate=_validate,
    sends="delta G_i podado",
)
def build(cfg: dict, ctx):
    return DeltaPruning(prune_ratio=cfg.get("prune_ratio", 0.5))
