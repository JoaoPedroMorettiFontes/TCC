"""Inversão a partir do que o servidor observa sobre um cliente.

- ModelInversionAttack: inversão de MODELO (ataques loss-based e naive do artigo SBSeg
  2025) sobre os pesos do cliente (estado global + delta).
- GradientInversionAttack: inversão de GRADIENTES sobre o próprio delta (analítico da
  primeira camada e casamento de atualização, estilo DLG/Inverting Gradients).

Ambos recebem o delta individual (regime individual) ou a contribuição recuperada pelo
isolamento multi-rodada (regime agregado); ver docs/especificacao.md, seções 6.4 e 6.5.
"""

from attacks.gradient_inversion.attack import ModelInversionAttack
from attacks.gradient_inversion.gradient_attack import GradientInversionAttack
from attacks.gradient_inversion.model_inversion import (
    best_match_metrics,
    invert_loss_based,
    invert_naive,
)

__all__ = [
    "GradientInversionAttack",
    "ModelInversionAttack",
    "best_match_metrics",
    "invert_loss_based",
    "invert_naive",
]
