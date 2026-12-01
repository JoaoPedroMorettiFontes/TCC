"""Interface comum de ataques.

O ataque observa apenas RoundObservation (o que o servidor legitimamente vê ou o
que lhe é concedido explicitamente). A verdade fundamental só chega em finalize(), para
medição pós-execução. Ataques podem implementar propose_participants para atuar
como servidor ativo (capacidade declarada no modelo de ameaça).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from federated.types import GroundTruth, RoundObservation


class Attack(ABC):
    name: str = "base"

    @abstractmethod
    def observe(self, obs: RoundObservation) -> None:
        ...

    def finalize(self, ground_truth: GroundTruth | None) -> dict:
        return {}

    def propose_participants(
        self, round_idx: int, available: list[int], history: list[RoundObservation]
    ) -> list[int] | None:
        return None
