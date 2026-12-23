"""Isolamento de contribuições individuais (desagregação de gradientes multi-rodada).

Modelo: o servidor observa A_r = sum_i p_ri G_i (média ponderada do agregado) e
conhece a matriz de participação P (linhas r, colunas i, entradas p_ri). Se a
contribuição G_i for constante entre rodadas, A = P G e a solução de mínimos
quadrados G_hat = pinv(P) A isola as contribuições quando P tem posto completo.

Origem: este é o ataque com P conhecida descrito por So et al. (AAAI 2023, apêndice H.2,
eq. 31-32), que também mostra que, com lotes fixos de clientes, o melhor que o servidor obtém
é a média do lote. Lam et al. (ICML 2021) tratam o caso mais difícil em que P é desconhecida
e a reconstroem a partir dos agregados e de contagens de participação; com P conhecida, o
passo final deles é o mesmo mínimos quadrados. Aqui o servidor conhece P porque ele mesmo
escolhe os participantes.

Condições verificadas empiricamente (não assumidas): modelo global fixo, treino local
determinístico e posto de P. São condições da recuperação EXATA; com o modelo evoluindo a
solução é uma aproximação (a média das contribuições do cliente), e o erro é medido. O ataque também pode propor composições de
grupo (servidor ativo), enumerando pares de clientes em ordem determinística.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from attacks.base import Attack
from attacks.common import live_isolation_metrics
from evaluation.metrics import recovery_metrics
from federated.types import GroundTruth, RoundObservation


class ContributionIsolationAttack(Attack):
    name = "contribution_isolation"

    def __init__(self, target_client: int | None = None, start_round: int = 0):
        self.target_client = target_client
        # rodadas anteriores (aquecimento, com modelo global ainda evoluindo) são ignoradas
        self.start_round = start_round
        self.rounds: list[tuple[int, dict[int, float], np.ndarray]] = []
        self._pair_schedule: list[tuple[int, int]] | None = None

    def observe(self, obs: RoundObservation) -> None:
        if obs.round_idx < self.start_round:
            return
        if obs.aggregate_vector is None:
            raise ValueError("ataque requer modo de observação agregado")
        known = obs.individual_vectors if obs.mode == "partial" else None
        if known:  # cada cliente visível é uma linha de P com um só peso; o agregado fica sem eles
            hidden = {c: p for c, p in obs.weights.items() if c not in known}
            if hidden:
                rest = obs.aggregate_vector - sum(obs.weights[c] * v for c, v in known.items())
                self.rounds.append((obs.round_idx, hidden, np.asarray(rest)))
            self.rounds += [(obs.round_idx, {c: 1.0}, np.array(v)) for c, v in known.items()]
            return
        self.rounds.append((obs.round_idx, dict(obs.weights), np.array(obs.aggregate_vector)))

    def propose_participants(self, round_idx, available, history):
        """Composição ativa: enumera pares, priorizando os que contém o alvo.

        Pares {i, j} geram linhas que, combinadas linearmente, varrem o espaço
        das contribuições (para >= 3 clientes); o alvo aparece no início da
        agenda para acelerar sua resolução.
        """
        if self._pair_schedule is None or len(self._pair_schedule[0]) == 0:
            pairs = list(combinations(sorted(available), 2))
            if self.target_client is not None:
                pairs.sort(key=lambda p: (self.target_client not in p, p))
            self._pair_schedule = pairs
        if not self._pair_schedule:
            return None
        pair = self._pair_schedule[round_idx % len(self._pair_schedule)]
        return list(pair)

    def live_metrics(self, ground_truth) -> dict:
        return live_isolation_metrics(self, self.target_client, ground_truth, self.start_round)

    def _build_system(self) -> tuple[np.ndarray, np.ndarray]:
        all_ids = set()
        for _, weights, _ in self.rounds:
            all_ids.update(weights.keys())
        num_clients = max(all_ids) + 1
        A = np.stack([agg for _, _, agg in self.rounds])
        P = np.zeros((len(self.rounds), num_clients), dtype=np.float64)
        for r, (_, weights, _) in enumerate(self.rounds):
            for cid, p in weights.items():
                P[r, cid] = p
        return A, P

    def solve(self) -> tuple[np.ndarray, np.ndarray]:
        """Retorna (G_hat [clientes x dimensão], P [rodadas x clientes])."""
        A, P = self._build_system()
        G_hat = np.linalg.pinv(P) @ A
        return G_hat, P

    def finalize(self, ground_truth: GroundTruth | None) -> dict:
        A, P = self._build_system()
        rank = int(np.linalg.matrix_rank(P))
        cond = float(np.linalg.cond(P))
        G_hat = np.linalg.pinv(P) @ A

        results: dict = {
            "attack": self.name,
            "num_rounds": len({r for r, _, _ in self.rounds}),
            "num_clients_observed": int(P.shape[1]),
            "P_rank": rank,
            "P_condition": cond,
            "full_rank": rank == P.shape[1],
            "target_client": self.target_client,
            "per_client": {},
        }

        if ground_truth is not None:
            for cid in ground_truth.client_ids():
                if cid >= G_hat.shape[0]:
                    continue
                entry: dict = {}
                post = ground_truth.mean_vector(cid, kind="post", min_round=self.start_round)
                pre = ground_truth.mean_vector(cid, kind="pre", min_round=self.start_round)
                if post is not None:
                    m = recovery_metrics(G_hat[cid], post)
                    entry["rel_l2_post"] = m["rel_l2"]
                    entry["cosine_post"] = m["cosine"]
                if pre is not None:
                    m = recovery_metrics(G_hat[cid], pre)
                    entry["rel_l2_pre"] = m["rel_l2"]
                    entry["cosine_pre"] = m["cosine"]
                entry["contribution_rel_std"] = self._contribution_stability(
                    ground_truth, cid, self.start_round
                )
                results["per_client"][str(cid)] = entry

            stds = [
                e["contribution_rel_std"]
                for e in results["per_client"].values()
                if e.get("contribution_rel_std") is not None
            ]
            if stds:
                results["mean_contribution_rel_std"] = float(np.mean(stds))
            posts = [e["rel_l2_post"] for e in results["per_client"].values() if "rel_l2_post" in e]
            if posts:
                results["mean_rel_l2_post"] = float(np.mean(posts))
            if self.target_client is not None and str(self.target_client) in results["per_client"]:
                results["target_metrics"] = results["per_client"][str(self.target_client)]

        return results

    @staticmethod
    def _contribution_stability(
        ground_truth: GroundTruth, client_id: int, min_round: int = 0
    ) -> float | None:
        """Variação relativa da contribuição entre rodadas (0.0 = perfeitamente constante)."""
        vecs = [
            r.vectors_post_defense[client_id]
            for r in ground_truth.rounds
            if r.round_idx >= min_round and client_id in r.vectors_post_defense
        ]
        if len(vecs) < 2:
            return None
        stacked = np.stack(vecs)
        mean = stacked.mean(axis=0)
        norm = float(np.linalg.norm(mean))
        if norm == 0:
            return None
        deviations = np.linalg.norm(stacked - mean, axis=1)
        return float(np.mean(deviations) / norm)
