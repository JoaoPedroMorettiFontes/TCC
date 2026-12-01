"""Cliente federado com treino local determinístico.

A semente do cliente é fixa entre rodadas (não depende da rodada). Enquanto o
estado global recebido e a ordem dos dados não mudarem, a contribuição G_i é
idêntica a cada rodada, o que é a condição experimental do ataque de isolamento.
Defesas de cliente (DP, HE) transformam o delta antes do envio.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from federated.state import state_to_vector
from federated.types import ClientUpdate


class FederatedClient:
    """Cliente que treina localmente sobre uma partição própria de dados."""

    def __init__(
        self,
        client_id: int,
        x: torch.Tensor,
        y: torch.Tensor,
        model_fn: Callable[[], nn.Module],
        seed: int,
        device: str = "cpu",
        local_epochs: int = 5,
        lr: float = 0.1,
        momentum: float = 0.0,
        batch_size: int = 16,
        defense=None,
        reseed_each_round: bool = False,
    ):
        self.client_id = client_id
        self.dataset = TensorDataset(x.clone(), y.clone())
        self.model_fn = model_fn
        self.seed = seed
        self.device = device
        self.local_epochs = local_epochs
        self.lr = lr
        self.momentum = momentum
        self.batch_size = batch_size
        self.defense = defense
        # True viola a condição 2 do ataque de isolamento (treino local determinístico):
        # a semente passa a variar por rodada, mudando a ordem dos lotes.
        self.reseed_each_round = reseed_each_round

    @property
    def num_samples(self) -> int:
        return len(self.dataset)

    def _make_loader(self, seed: int | None = None) -> DataLoader:
        """Loader determinístico: ordem de embaralhamento derivada da semente fixa."""
        generator = torch.Generator()
        generator.manual_seed(self.seed if seed is None else seed)
        return DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
            num_workers=0,
            drop_last=False,
        )

    def local_train(self, global_state: dict, round_idx: int) -> ClientUpdate:
        """Treina localmente e retorna o delta pós-defesas de cliente."""
        seed = self.seed + (7919 * (round_idx + 1) if self.reseed_each_round else 0)
        torch.manual_seed(seed)
        np.random.seed(seed % (2**32))

        model = self.model_fn()
        model.load_state_dict(
            OrderedDict((k, v.clone()) for k, v in global_state.items())
        )
        model.to(self.device)
        model.train()

        optimizer = torch.optim.SGD(
            model.parameters(), lr=self.lr, momentum=self.momentum
        )
        loss_fn = nn.CrossEntropyLoss()
        loader = self._make_loader(seed)

        t0 = time.perf_counter()
        losses: list[float] = []
        for _ in range(self.local_epochs):
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                optimizer.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
        train_time = time.perf_counter() - t0

        local_vec = state_to_vector(model.state_dict())
        global_vec = state_to_vector(global_state)
        delta_pre = local_vec - global_vec

        meta: dict = {
            "local_loss": float(np.mean(losses)) if losses else float("nan"),
            "local_train_time_s": train_time,
            "vector_pre_defense": delta_pre,
        }

        delta = delta_pre
        if self.defense is not None:
            delta, defense_meta = self.defense.transform(
                delta_pre, self.client_id, round_idx
            )
            meta.update(defense_meta)

        return ClientUpdate(
            client_id=self.client_id,
            num_samples=self.num_samples,
            vector=delta,
            meta=meta,
        )
