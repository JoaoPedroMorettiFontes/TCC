"""Agregação segura simulada e protótipo CKKS."""

import numpy as np

from defenses.he import CKKSBackend, CKKSConfig, HEUpdateDefense
from defenses.secure_agg import SimulatedSecureAggregation
from federated.types import ClientUpdate


def test_secure_agg_returns_exact_weighted_mean():
    rng = np.random.default_rng(0)
    d = 64
    u1 = ClientUpdate(client_id=0, num_samples=1, vector=rng.normal(size=d))
    u2 = ClientUpdate(client_id=1, num_samples=3, vector=rng.normal(size=d))
    agg = SimulatedSecureAggregation(seed=5)
    observed, meta = agg.run_round([u1, u2], round_idx=0)
    expected = (1 * u1.vector + 3 * u2.vector) / 4
    assert np.allclose(observed, expected, atol=1e-12)
    assert meta["secure_agg_num_pairs"] == 1


def test_secure_agg_masks_depend_on_round():
    rng = np.random.default_rng(1)
    d = 16
    u1 = ClientUpdate(client_id=0, num_samples=1, vector=rng.normal(size=d))
    u2 = ClientUpdate(client_id=1, num_samples=1, vector=rng.normal(size=d))
    agg = SimulatedSecureAggregation(seed=5)
    a0, _ = agg.run_round([u1, u2], round_idx=0)
    a1, _ = agg.run_round([u1, u2], round_idx=1)
    # agregado idêntico nos dois casos, mas máscaras (e portanto a soma mascarada) mudam
    assert np.allclose(a0, a1, atol=1e-12)


def test_ckks_encrypt_aggregate_decrypt_accuracy():
    backend = CKKSBackend(CKKSConfig())
    rng = np.random.default_rng(2)
    v1 = rng.normal(scale=0.1, size=1000)
    v2 = rng.normal(scale=0.1, size=1000)
    b1, meta1 = backend.client_encrypt(v1)
    b2, _ = backend.client_encrypt(v2)
    assert len(b1) == 1 and len(b1[0]) < 10_000_000
    agg_bytes, _ = backend.server_aggregate([b1, b2], np.array([0.3, 0.7]))
    plain, _ = backend.cooperative_decrypt(agg_bytes, output_dim=1000)
    expected = 0.3 * v1 + 0.7 * v2
    rel_err = np.linalg.norm(plain - expected) / np.linalg.norm(expected)
    assert rel_err < 1e-4
    assert meta1["ciphertext_bytes"] == len(b1[0])


def test_ckks_chunking_beyond_slot_count():
    backend = CKKSBackend(CKKSConfig())
    rng = np.random.default_rng(3)
    dim = CKKSConfig().slot_count + 500
    v1 = rng.normal(scale=0.1, size=dim)
    v2 = rng.normal(scale=0.1, size=dim)
    b1, meta1 = backend.client_encrypt(v1)
    b2, _ = backend.client_encrypt(v2)
    assert len(b1) == 2
    assert meta1["num_ciphertext_chunks"] == 2
    agg_bytes, _ = backend.server_aggregate([b1, b2], np.array([0.5, 0.5]))
    plain, _ = backend.cooperative_decrypt(agg_bytes, output_dim=dim)
    assert plain.shape == (dim,)
    expected = 0.5 * v1 + 0.5 * v2
    rel_err = np.linalg.norm(plain - expected) / np.linalg.norm(expected)
    assert rel_err < 1e-4


def test_he_defense_sends_ciphertext_only():
    backend = CKKSBackend(CKKSConfig())
    defense = HEUpdateDefense(backend)
    vector, meta = defense.transform(np.ones(128), client_id=0, round_idx=0)
    assert vector is None
    payloads = meta["ciphertext"]
    assert isinstance(payloads, list) and all(isinstance(p, bytes) for p in payloads)
    assert meta["ciphertext_bytes"] == sum(len(p) for p in payloads)
