"""Inversão de modelo (núcleo): ataques loss-based e naive, avaliados em [12].

Inverte os pesos que o servidor tem de um cliente (estado global + delta), a contribuição dele
isolada dos agregados ou o próprio modelo global; ver docs/especificacao.md, seção 6.1.
"""

from attacks.model_inversion.attack import ModelInversionAttack
from attacks.model_inversion.inversion import (
    best_match_metrics,
    class_match_metrics,
    invert_loss_based,
    invert_naive,
)

__all__ = ["ModelInversionAttack", "best_match_metrics", "class_match_metrics", "invert_loss_based", "invert_naive"]
