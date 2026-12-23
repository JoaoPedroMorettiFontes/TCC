"""Interfaces de defesas: no cliente, antes do envio, e no servidor, depois da agregação."""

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


class ServerDefense(ABC):
    """Transforma o agregado antes de ele entrar no modelo global (ex.: ruído no modelo publicado).

    Quem aplica é o próprio servidor, então o que ele observou na rodada não muda: a defesa vale
    contra quem só recebe o modelo global, e contra o servidor só se ele guardar apenas o modelo.
    Retorna (novo_agregado, metadados); metadados numéricos vão para os custos da rodada.
    """

    name: str = "base"

    @abstractmethod
    def transform_aggregate(self, vector: np.ndarray, round_idx: int) -> tuple[np.ndarray, dict]:
        ...
