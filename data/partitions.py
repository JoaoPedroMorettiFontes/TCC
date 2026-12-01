"""Partições federais dos dados: IID e Dirichlet (Non-IID por rótulo)."""

from __future__ import annotations

import numpy as np


def partition_iid(
    num_total: int, num_clients: int, samples_per_client: int | None, seed: int
) -> dict[int, list[int]]:
    """Partição IID: embaralha o dataset e fatia blocos disjuntos por cliente."""
    rng = np.random.default_rng(seed)
    samples = samples_per_client or num_total // num_clients
    if num_clients * samples > num_total:
        raise ValueError(
            f"partição pede {num_clients * samples} amostras, há apenas {num_total}"
        )
    perm = rng.permutation(num_total)
    return {
        cid: perm[cid * samples : (cid + 1) * samples].copy()
        for cid in range(num_clients)
    }


def partition_dirichlet(
    y,
    num_clients: int,
    alpha: float,
    seed: int,
    samples_per_client: int | None = None,
) -> dict[int, list[int]]:
    """Partição Non-IID: proporções de rótulos por cliente amostradas de Dirichlet(alpha)."""
    labels = np.asarray(y)
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)

    # Com alpha pequeno um cliente pode ficar com poucas amostras; re-sorteia (mesma
    # semente, fluxo continuado) até todos terem ao menos samples_per_client. A primeira
    # tentativa é idêntica à versão sem re-sorteio, então partições já válidas não mudam.
    for _ in range(200):
        per_client: dict[int, list[int]] = {cid: [] for cid in range(num_clients)}
        for cls in classes:
            idx = np.where(labels == cls)[0]
            rng.shuffle(idx)
            props = rng.dirichlet([alpha] * num_clients)
            cuts = (np.cumsum(props) * len(idx)).astype(int)[:-1]
            for cid, chunk in enumerate(np.split(idx, cuts)):
                per_client[cid].extend(chunk.tolist())
        if samples_per_client is None or all(
            len(v) >= samples_per_client for v in per_client.values()
        ):
            break
    else:
        raise ValueError(
            f"não foi possível dar {samples_per_client} amostras a cada um dos "
            f"{num_clients} clientes com alpha={alpha}"
        )

    if samples_per_client is not None:
        for cid in per_client:
            rng.shuffle(per_client[cid])
            per_client[cid] = per_client[cid][:samples_per_client]
    return per_client


def partition_random_overlap(
    num_total: int, num_clients: int, samples_per_client: int, seed: int
) -> dict[int, list[int]]:
    """Amostragem independente por cliente (sem reposição dentro do cliente), como no
    artigo SBSeg 2025: clientes distintos podem compartilhar amostras."""
    rng = np.random.default_rng(seed)
    return {
        cid: rng.choice(num_total, samples_per_client, replace=False)
        for cid in range(num_clients)
    }


def build_partition(cfg: dict, y, num_clients: int, seed: int) -> dict[int, list[int]]:
    """Constrói a partição a partir do bloco data da configuração."""
    kind = cfg.get("partition", "iid")
    if kind == "iid":
        return partition_iid(len(y), num_clients, cfg.get("samples_per_client"), seed)
    if kind == "random_overlap":
        return partition_random_overlap(
            len(y), num_clients, cfg.get("samples_per_client", 50), seed
        )
    if kind == "dirichlet":
        return partition_dirichlet(
            y,
            num_clients,
            cfg.get("dirichlet_alpha", 0.5),
            seed,
            cfg.get("samples_per_client"),
        )
    raise ValueError(f"partição desconhecida: {kind}")
