"""Ataques de inversão de modelo do núcleo, avaliados em [12]: loss-based e naive.

São dois ataques, cada um no próprio arquivo (loss_based.py e naive.py) e com o próprio nome no
catálogo. Têm a mesma entrada: os pesos que o servidor tem de um cliente (estado global + delta), a
contribuição dele isolada dos agregados ou o próprio modelo global (base.py). paired.py mede os dois
sobre o mesmo modelo treinado, para as suítes. Ver docs/especificacao.md, seção 6.1.
"""

from attacks.model_inversion.base import ModelInversionBase
from attacks.model_inversion.loss_based import LossBasedAttack, invert_loss_based
from attacks.model_inversion.metrics import best_match_metrics, class_match_metrics
from attacks.model_inversion.naive import NaiveAttack, invert_naive
from attacks.model_inversion.paired import PairedInversions

__all__ = ["LossBasedAttack", "ModelInversionBase", "NaiveAttack", "PairedInversions", "best_match_metrics",
           "class_match_metrics", "invert_loss_based", "invert_naive"]
