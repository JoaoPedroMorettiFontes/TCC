"""Interface comum de ataques.

O ataque observa apenas RoundObservation (o que o servidor legitimamente vê ou o
que lhe é concedido explicitamente). A verdade fundamental só chega em finalize(), para
medição pós-execução. Ataques podem implementar propose_participants para atuar
como servidor ativo (capacidade declarada no modelo de ameaça) e manipulate_state para
adulterar o modelo enviado (server.model_manipulation).

Para registrar um ataque novo, ver experiments/catalog.py (decorador register_attack) e os
exemplos em plugins/.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from attacks.visual import Comparison, to_artifacts
from federated.types import GroundTruth, RoundObservation


@dataclass
class RunContext:
    """O que a execução oferece ao ataque antes do treino (Attack.prepare).

    Hipóteses do servidor (ele as conhece): training (lr, local_epochs, batch_size, momentum,
    que ele prescreve), num_clients, freeze_after_round, test_data e public_data (dados
    públicos da mesma distribuição, disjuntos do treino).
    Medição da plataforma (o ataque NÃO deve usá-los para atacar, só para se medir em
    finalize): client_data, os dados reais de cada cliente.
    """

    seed: int
    num_clients: int
    training: dict
    client_data: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    test_data: tuple[np.ndarray, np.ndarray] | None = None
    public_data: np.ndarray | None = None
    freeze_after_round: int | None = None


class Attack(ABC):
    name: str = "base"

    def prepare(self, run: RunContext) -> None:
        """Chamado uma vez antes do treino. Padrão: não faz nada."""

    @abstractmethod
    def observe(self, obs: RoundObservation) -> None:
        ...

    def finalize(self, ground_truth: GroundTruth | None) -> dict:
        return {}

    def compare(self, group: str, recon, title: str = "", **parts) -> None:
        """Entrega à interface uma comparação lado a lado (attacks/visual.py, Comparison).

        recon: [k, 784], imagens 28x28 em [0, 1]. Opcionais: real, control, frames [etapas, k, 784] com
        steps, labels, scores, note e os nomes das linhas. Chamar em finalize, uma vez por grupo.
        """
        self.artifacts = getattr(self, "artifacts", None) or {}
        self.artifacts.update(to_artifacts(group, Comparison(title=title or group, recon=recon, **parts)))

    def live_metrics(self, ground_truth: GroundTruth) -> dict:
        """Medições extras de cada rodada para o acompanhamento ao vivo (padrão: nenhuma)."""
        return {}

    def propose_participants(
        self, round_idx: int, available: list[int], history: list[RoundObservation]
    ) -> list[int] | None:
        return None
