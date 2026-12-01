"""Protótipo de criptografia homomórfica (CKKS sobre TenSEAL).

IMPORTANTE: não é FHE multi-chave. A decifração colaborativa é simulada pelo
ambiente controlado; ver docs/especificacao.md, seção 7.3.
"""

from defenses.he.ckks import CKKSBackend, CKKSConfig, HEUpdateDefense, build_he_defense

__all__ = ["CKKSBackend", "CKKSConfig", "HEUpdateDefense", "build_he_defense"]
