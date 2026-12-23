"""Loss-based e naive medidos sobre o mesmo modelo treinado, numa execução só.

Não é um terceiro ataque: é como as suítes comparam os dois. Treinar uma vez e atacar duas dá a mesma
comparação pareada que duas execuções com a mesma semente, na metade do tempo de treino; cada ataque
roda separado, sem saber do outro, e grava as próprias medidas (sufixos loss e naive). Os números são
iguais aos de cada ataque rodando sozinho (tests/test_model_inversion.py).
"""

from __future__ import annotations

from attacks.model_inversion.base import ModelInversionBase
from attacks.model_inversion.loss_based import LossBasedAttack
from attacks.model_inversion.naive import NaiveAttack

ATTACKS = {"loss": LossBasedAttack, "naive": NaiveAttack}


class PairedInversions(ModelInversionBase):
    name = "model_inversion"

    def __init__(self, model_fn, target_client: int, methods: tuple = tuple(ATTACKS), loss_params: dict | None = None,
                 naive_params: dict | None = None, **common):
        super().__init__(model_fn, target_client, **common)
        for m in methods:
            if m not in ATTACKS:
                raise ValueError(f"ataque de inversão desconhecido: {m}")
        params = {"loss": loss_params, "naive": naive_params}
        self.parts = [ATTACKS[m](model_fn, target_client, params=params[m], **common) for m in methods]

    def inversions(self) -> dict:
        return {key: fn for part in self.parts for key, fn in part.inversions().items()}
