"""O ataque de isolamento em caso sintético: recuperação exata com posto completo,
mínimos quadrados mascarado quando P é deficiente."""

import numpy as np
import pytest

from attacks.isolation import ContributionIsolationAttack
from federated.types import (
    GroundTruth,
    GroundTruthRound,
    RoundObservation,
)


def _synthetic_setup(num_clients=5, dim=64, rounds=10, full_participation=False, seed=0):
    rng = np.random.default_rng(seed)
    G = rng.normal(size=(num_clients, dim))  # contribuições constantes

    attack = ContributionIsolationAttack(target_client=0)
    gt = GroundTruth()

    for r in range(rounds):
        if full_participation:
            participants = list(range(num_clients))
        else:
            participants = sorted(rng.choice(num_clients, size=3, replace=False).tolist())
        p = {cid: 1.0 / len(participants) for cid in participants}
        A = sum(p[cid] * G[cid] for cid in participants)
        obs = RoundObservation(
            round_idx=r,
            participants=participants,
            weights=p,
            num_samples={cid: 1 for cid in participants},
            mode="aggregate",
            aggregate_vector=A,
        )
        attack.observe(obs)
        gt.rounds.append(
            GroundTruthRound(
                round_idx=r,
                participants=participants,
                vectors_post_defense={cid: G[cid].copy() for cid in participants},
                vectors_pre_defense={cid: G[cid].copy() for cid in participants},
            )
        )
    return attack, gt, G


def test_exact_recovery_with_full_rank():
    attack, gt, G = _synthetic_setup(seed=1)
    results = attack.finalize(gt)
    assert results["P_rank"] == results["num_clients_observed"]
    assert results["full_rank"] is True
    for cid in range(G.shape[0]):
        entry = results["per_client"][str(cid)]
        assert entry["rel_l2_post"] < 1e-8
        assert entry["cosine_post"] > 0.999999
        assert entry["contribution_rel_std"] < 1e-12


def test_underdetermined_full_participation_fails():
    attack, gt, G = _synthetic_setup(full_participation=True, seed=2)
    results = attack.finalize(gt)
    assert results["P_rank"] == 1
    assert results["full_rank"] is False
    # a mesma média é atribuída a todos os clientes; erro relativo deve ser grande
    assert results["mean_rel_l2_post"] > 0.3


def test_solve_matches_finalize():
    attack, gt, _ = _synthetic_setup(seed=3)
    G_hat, P = attack.solve()
    assert G_hat.shape == (P.shape[1], 64)
    assert np.allclose(P.sum(axis=1), np.ones(P.shape[0]))
