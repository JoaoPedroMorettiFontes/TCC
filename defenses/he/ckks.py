"""Protótipo CKKS (TenSEAL): cifra do delta, soma sobre cifras, decifração colaborativa simulada.

Escopo explícito (ver docs/especificacao.md, seção 7.3):
 - o servidor opera sobre cifras com um contexto SEM chave secreta;
 - a decifração colaborativa é simulada: o ambiente controlado detém a chave
   secreta no lugar da coalizão de clientes. Não há arranjo multi-chave real;
 - uma decifração do agregado por rodada, com o erro numérico registrado.

O adversário considerado no TCC não quebra a criptografia: ele usa os agregados
decifrados legitimamente e a matriz de participação (ver seção 5.3 da especificação).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

import tenseal as ts

from defenses.base import ClientDefense


@dataclass
class CKKSConfig:
    poly_modulus_degree: int = 8192
    coeff_mod_bit_sizes: tuple = (60, 40, 40, 60)
    global_scale_bits: int = 40
    name: str = "he_ckks"

    @property
    def slot_count(self) -> int:
        return self.poly_modulus_degree // 2


class CKKSBackend:
    """Dono dos contextos CKKS: público (servidor) e completo (decifração simulada)."""

    def __init__(self, config: CKKSConfig | None = None):
        self.config = config or CKKSConfig()
        self.full_ctx = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=self.config.poly_modulus_degree,
            coeff_mod_bit_sizes=list(self.config.coeff_mod_bit_sizes),
        )
        self.full_ctx.global_scale = float(2 ** self.config.global_scale_bits)
        self.public_bytes = self.full_ctx.serialize(save_secret_key=False)
        self.server_ctx = ts.context_from(self.public_bytes)

    def client_encrypt(self, vector: np.ndarray) -> tuple[list[bytes], dict]:
        """Cifra o vetor no lado do cliente, em blocos de slot_count valores.

        Retorna (lista de cifras serializadas, metadados). O particionamento em
        múltiplas cifras é necessário sempre que a dimensão do modelo excede o
        número de slots do contexto.
        """
        slot_count = self.config.slot_count
        chunks = [
            vector[i : i + slot_count] for i in range(0, vector.size, slot_count)
        ]
        t0 = time.perf_counter()
        payloads = [
            ts.ckks_vector(self.full_ctx, chunk.tolist()).serialize() for chunk in chunks
        ]
        meta = {
            "encrypt_time_s": time.perf_counter() - t0,
            "ciphertext_bytes": sum(len(p) for p in payloads),
            "num_ciphertext_chunks": len(payloads),
        }
        return payloads, meta

    def server_aggregate(
        self, ciphertext_lists: list[list[bytes]], weights: np.ndarray
    ) -> tuple[list[bytes], dict]:
        """Soma ponderada sobre cifras, com contexto público (sem chave secreta).

        ciphertext_lists: uma lista de blocos por cliente, na mesma ordem.
        """
        t0 = time.perf_counter()
        num_chunks = len(ciphertext_lists[0])
        acc: list = [None] * num_chunks
        for payloads, w in zip(ciphertext_lists, weights):
            for i, payload in enumerate(payloads):
                ct = ts.ckks_vector_from(self.server_ctx, payload)
                if w != 1.0:
                    ct = ct * float(w)
                acc[i] = ct if acc[i] is None else acc[i] + ct
        out = [ct.serialize() for ct in acc]
        meta = {
            "aggregate_time_s": time.perf_counter() - t0,
            "aggregate_ciphertext_bytes": sum(len(b) for b in out),
            "num_aggregate_chunks": num_chunks,
        }
        return out, meta

    def cooperative_decrypt(
        self, ciphertexts: list[bytes], output_dim: int | None = None
    ) -> tuple[np.ndarray, dict]:
        """Decifração colaborativa simulada (o ambiente controlado detém a chave)."""
        t0 = time.perf_counter()
        values: list[float] = []
        for payload in ciphertexts:
            ct = ts.ckks_vector_from(self.full_ctx, payload)
            values.extend(ct.decrypt())
        plain = np.asarray(values, dtype=np.float64)
        if output_dim is not None:
            plain = plain[:output_dim]
        return plain, {"decrypt_time_s": time.perf_counter() - t0}


class HEUpdateDefense(ClientDefense):
    """Defesa de cliente que envia apenas a cifra do delta."""

    name = "he_ckks"

    def __init__(self, backend: CKKSBackend):
        self.backend = backend

    def transform(self, vector: np.ndarray, client_id: int, round_idx: int):
        payload, meta = self.backend.client_encrypt(vector)
        meta["ciphertext"] = payload
        meta["defense_time_s"] = meta["encrypt_time_s"]
        return None, meta


def build_he_defense(cfg: dict) -> tuple[CKKSBackend, HEUpdateDefense]:
    he_cfg = cfg.get("he", {}) if cfg else {}
    coeffs = he_cfg.get("coeff_mod_bit_sizes", CKKSConfig.coeff_mod_bit_sizes)
    config = CKKSConfig(
        poly_modulus_degree=he_cfg.get("poly_modulus_degree", 8192),
        coeff_mod_bit_sizes=tuple(coeffs),
        global_scale_bits=he_cfg.get("global_scale_bits", 40),
    )
    backend = CKKSBackend(config)
    return backend, HEUpdateDefense(backend)
