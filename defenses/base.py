"""Interfaces de defesas de cliente."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class ClientDefense(ABC):
    """Transforma o delta do cliente antes do envio.

    Retorna (novo_vetor, metadados). novo_vetor None significa que o envio é
    apenas cifra (HE); o servidor não recebe texto claro algum.
    """

    name: str = "base"

    @abstractmethod
    def transform(
        self, vector: np.ndarray, client_id: int, round_idx: int
    ) -> tuple[np.ndarray | None, dict]:
        ...
