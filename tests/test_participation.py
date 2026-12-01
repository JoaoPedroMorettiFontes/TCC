"""Determinismo e invariantes das políticas de seleção."""

from federated.participant_selection import (
    FullSelection,
    PairsSelection,
    RandomSelection,
    RotationSelection,
)


def test_random_selection_is_deterministic_and_sized():
    s1 = RandomSelection(subset_size=2, seed=7)
    s2 = RandomSelection(subset_size=2, seed=7)
    seq1 = [s1.select(r, 5) for r in range(8)]
    seq2 = [s2.select(r, 5) for r in range(8)]
    assert seq1 == seq2
    assert all(len(x) == 2 for x in seq1)
    assert all(len(set(x)) == 2 for x in seq1)


def test_pairs_selection_covers_all_pairs():
    selector = PairsSelection()
    seen = {tuple(selector.select(r, 4)) for r in range(6)}
    assert seen == {(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)}


def test_pairs_selection_prioritizes_target():
    selector = PairsSelection(include_target=2)
    first_four = [selector.select(r, 5) for r in range(4)]
    assert all(2 in group for group in first_four)


def test_full_and_rotation():
    assert FullSelection().select(0, 4) == [0, 1, 2, 3]
    rot = RotationSelection(subset_size=2, stride=1)
    assert rot.select(0, 4) == [0, 1]
    assert rot.select(3, 4) == [0, 3]


def test_dirichlet_resamples_until_every_client_has_enough_samples():
    import numpy as np

    from data.datasets import load_mnist_flat
    from data.partitions import partition_dirichlet

    _, y, _, _ = load_mnist_flat()
    y = y.numpy()
    for seed in (1, 7):  # a semente 7 deixava um cliente com 15 amostras antes da correção
        parts = partition_dirichlet(y, 5, 0.1, seed, 50)
        assert all(len(v) == 50 for v in parts.values())
    # partição já válida não muda: mesma semente, mesma resposta
    a = partition_dirichlet(y, 5, 0.1, 1, 50)
    b = partition_dirichlet(y, 5, 0.1, 1, 50)
    assert all(np.array_equal(a[c], b[c]) for c in a)
