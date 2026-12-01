"""Servidor federado com registro explícito das observações.

O servidor recebe apenas o que o modelo de ameaça lhe concede. A observação de
cada rodada é composta conforme o modo configurado ("individual" ou "aggregate"),
com caminhos dedicados para agregação segura simulada e para o protótipo HE.
A verdade fundamental (vetores reais) é gravada em estrutura separada, usada
somente na avaliação pós-execução.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from federated.aggregation import Aggregator, FedAvg
from federated.participant_selection import ParticipantSelector
from federated.state import apply_delta, clone_state, state_to_vector
from federated.types import (
    ClientUpdate,
    GroundTruth,
    GroundTruthRound,
    RoundObservation,
)


@dataclass
class ServerConfig:
    """Capacidades concedidas ao servidor (campos rastreáveis do modelo de ameaça)."""

    observation_mode: str = "individual"  # "individual" | "aggregate"
    keep_global_fixed: bool = False
    active_composition: bool = False
    # Se definido, o modelo global evolui normalmente (todos os clientes participam) nas
    # primeiras `freeze_after_round` rodadas e depois permanece fixo; a seleção de
    # participantes só entra em vigor após o congelamento (índice reiniciado em 0).
    freeze_after_round: int | None = None
    # Servidor ativo que adultera o modelo enviado aos clientes nas rodadas congeladas
    # (attack.manipulate_state; ex.: módulo de impressão de Fowl et al. 2022). O modelo global
    # avaliado não muda; obs.global_state registra o que os clientes de fato receberam.
    model_manipulation: bool = False


class GroundTruthRecorder:
    """Registra os vetores individuais reais por rodada (somente avaliação)."""

    def __init__(self, min_round: int = 0):
        # rodadas anteriores a min_round (aquecimento) não são usadas por nenhum ataque nem
        # pela avaliação; não gravá-las economiza memória em modelos maiores
        self.min_round = int(min_round or 0)
        self.ground_truth = GroundTruth()

    def record(self, obs: RoundObservation, updates: list[ClientUpdate]) -> None:
        if obs.round_idx < self.min_round:
            return
        gt_round = GroundTruthRound(
            round_idx=obs.round_idx, participants=list(obs.participants)
        )
        for update in updates:
            sent = (
                update.vector
                if update.vector is not None
                else update.meta.get("vector_pre_defense")
            )
            if sent is not None:
                gt_round.vectors_post_defense[update.client_id] = np.array(
                    sent, dtype=np.float64
                )
            pre = update.meta.get("vector_pre_defense")
            if pre is not None:
                gt_round.vectors_pre_defense[update.client_id] = np.array(
                    pre, dtype=np.float64
                )
        self.ground_truth.rounds.append(gt_round)


class FederatedServer:
    """Laço de rodadas com seleção, defesas de servidor e observação configurada."""

    def __init__(
        self,
        global_state: dict,
        clients: dict,
        selector: ParticipantSelector,
        aggregator: Aggregator | None = None,
        secure_agg=None,
        he_backend=None,
        config: ServerConfig | None = None,
    ):
        self.global_state = clone_state(global_state)
        self.clients = clients
        self.selector = selector
        self.aggregator = aggregator or FedAvg()
        self.secure_agg = secure_agg
        self.he_backend = he_backend
        self.config = config or ServerConfig()
        self.history: list[RoundObservation] = []

    def _select_participants(self, round_idx: int, attack=None) -> list[int]:
        num_clients = len(self.clients)
        warmup = self.config.freeze_after_round
        if warmup is not None:
            if round_idx < warmup:
                return sorted(int(c) for c in self.clients)
            round_idx -= warmup
        if (
            self.config.active_composition
            and attack is not None
            and hasattr(attack, "propose_participants")
        ):
            proposed = attack.propose_participants(
                round_idx, list(self.clients.keys()), self.history
            )
            if proposed:
                return sorted(int(c) for c in proposed)
        return sorted(int(c) for c in self.selector.select(round_idx, num_clients))

    def _weighted_mean(self, updates: list[ClientUpdate], values: dict) -> np.ndarray:
        total = sum(u.num_samples for u in updates)
        acc = None
        for update in updates:
            p = update.num_samples / total
            contrib = values[update.client_id] * p
            acc = contrib if acc is None else acc + contrib
        return acc

    def _compose_observation(
        self, round_idx: int, updates: list[ClientUpdate]
    ) -> RoundObservation:
        participants = [u.client_id for u in updates]
        total_samples = sum(u.num_samples for u in updates)
        weights = {u.client_id: u.num_samples / total_samples for u in updates}
        num_samples = {u.client_id: u.num_samples for u in updates}

        efficiency: dict = {
            "local_train_time_s": float(
                sum(u.meta.get("local_train_time_s", 0.0) for u in updates)
            ),
            "defense_time_s": float(
                sum(u.meta.get("defense_time_s", 0.0) for u in updates)
            ),
        }

        if self.he_backend is not None:
            return self._compose_he_observation(
                round_idx, participants, weights, num_samples, updates, efficiency
            )

        if self.secure_agg is not None:
            aggregate, agg_meta = self.secure_agg.run_round(updates, round_idx)
            efficiency.update(agg_meta)
            return RoundObservation(
                round_idx=round_idx,
                participants=participants,
                weights=weights,
                num_samples=num_samples,
                mode="aggregate",
                aggregate_vector=aggregate,
                individual_vectors=None,
                efficiency=efficiency,
            )

        values = {}
        for u in updates:
            if u.vector is None:
                raise ValueError("vetor ausente sem defesa de cifragem configurada")
            values[u.client_id] = u.vector
        aggregate = self._weighted_mean(updates, values)

        individual = None
        mode = self.config.observation_mode
        if mode == "individual":
            individual = {cid: vec.copy() for cid, vec in values.items()}
        elif mode != "aggregate":
            raise ValueError(f"modo de observação desconhecido: {mode}")

        return RoundObservation(
            round_idx=round_idx,
            participants=participants,
            weights=weights,
            num_samples=num_samples,
            mode=mode,
            aggregate_vector=aggregate,
            individual_vectors=individual,
            efficiency=efficiency,
        )

    def _compose_he_observation(
        self, round_idx, participants, weights, num_samples, updates, efficiency
    ) -> RoundObservation:
        """Cifras individuais opacas ao servidor; agregado por decifração colaborativa simulada."""
        ciphertexts = {}
        for u in updates:
            ct = u.ciphertext
            if ct is None:
                raise ValueError("defesa HE não produziu cifra para o cliente")
            ciphertexts[u.client_id] = ct

        w_vec = np.array([weights[cid] for cid in participants], dtype=np.float64)
        agg_bytes, agg_meta = self.he_backend.server_aggregate(
            [ciphertexts[cid] for cid in participants], w_vec
        )
        model_dim = state_to_vector(self.global_state).size
        plain, dec_meta = self.he_backend.cooperative_decrypt(
            agg_bytes, output_dim=model_dim
        )

        # Medição da plataforma (não do adversário): erro numérico do agregado decifrado
        # contra a média ponderada em texto claro, obtida apenas para avaliação.
        reference = self._weighted_mean(
            updates, {u.client_id: u.meta["vector_pre_defense"] for u in updates}
        )
        denom = float(np.linalg.norm(reference))
        numeric_error = (
            float(np.linalg.norm(plain - reference) / denom) if denom > 0 else 0.0
        )

        efficiency.update(agg_meta)
        efficiency.update(dec_meta)
        sizes = {
            cid: sum(len(chunk) for chunk in ciphertexts[cid]) for cid in participants
        }
        efficiency["ciphertext_sizes_bytes"] = sizes
        efficiency["ciphertext_bytes_mean"] = float(np.mean(list(sizes.values())))
        efficiency["ckks_numeric_error_rel"] = numeric_error

        return RoundObservation(
            round_idx=round_idx,
            participants=participants,
            weights=weights,
            num_samples=num_samples,
            mode="aggregate",
            aggregate_vector=plain,
            individual_vectors=None,
            efficiency=efficiency,
        )

    def run(
        self,
        rounds: int,
        attack=None,
        on_round_end: Callable[[int, RoundObservation, dict], dict] | None = None,
        ground_truth_recorder: GroundTruthRecorder | None = None,
        on_client_end: Callable[[int, list[int], ClientUpdate], None] | None = None,
    ) -> list[RoundObservation]:
        """Executa o laço federado por `rounds` rodadas.

        on_client_end(rodada, participantes, atualização): chamado após o treino local de cada
        participante (acompanhamento ao vivo); não altera o protocolo.
        """
        for round_idx in range(rounds):
            participants = self._select_participants(round_idx, attack=attack)
            frozen = self.config.keep_global_fixed or (
                self.config.freeze_after_round is not None
                and round_idx >= self.config.freeze_after_round
            )
            snapshot = clone_state(self.global_state)
            sent, manipulated = snapshot, False
            if (self.config.model_manipulation and frozen and attack is not None
                    and hasattr(attack, "manipulate_state")):
                crafted = attack.manipulate_state(round_idx, snapshot)
                if crafted is not None:
                    sent, manipulated = crafted, True
            updates = []
            for cid in participants:
                updates.append(self.clients[cid].local_train(sent, round_idx))
                if on_client_end is not None:
                    on_client_end(round_idx, participants, updates[-1])

            obs = self._compose_observation(round_idx, updates)
            obs.global_state = sent
            obs.efficiency["model_manipulated"] = manipulated

            if not frozen and obs.aggregate_vector is not None:
                self.global_state = apply_delta(self.global_state, obs.aggregate_vector)

            self.history.append(obs)

            if ground_truth_recorder is not None:
                ground_truth_recorder.record(obs, updates)
            if attack is not None:
                attack.observe(obs)
            if on_round_end is not None:
                record = on_round_end(round_idx, obs, self.global_state) or {}
                obs.efficiency.update(record)

            # o histórico guarda o agregado, os pesos e os custos; os vetores individuais e o
            # estado distribuído já foram entregues ao ataque (que guarda o que precisar)
            obs.individual_vectors = None
            obs.global_state = None

        return self.history
