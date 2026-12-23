"""Peças comuns aos ataques: coleta das atualizações, isolamento e contagem de rótulos.

Coleta (UpdateCollector), usada por ataques que precisam da atualização (delta) de um cliente específico:
  - regime "individual": o servidor vê cada delta (FedAvg clássico); guarda-se o delta
    de cada cliente na última rodada em que participou, com o estado global daquela rodada;
  - regime "aggregate": o servidor vê só agregados; o delta de cada cliente é estimado
    pelo isolamento multi-rodada (G_hat = pinv(P) A), que exige modelo global fixo.
O número de amostras de cada cliente (n_i) é conhecido do servidor: entra nos pesos FedAvg.

O isolamento não faz parte deste módulo: quem o oferece é a extensão registrada com
provides=("isolate_updates",) (plugins/contribution_isolation). Sem ela, o regime agregado fica
indisponível e o resto continua igual. O objeto oferecido precisa de observe(obs), rounds
(lista de (rodada, pesos, agregado)), solve() -> (G_hat, P) e propose_participants.
"""

from __future__ import annotations

import math

import numpy as np

from federated.state import state_to_vector
from federated.types import GroundTruth, RoundObservation

# limite (rodadas x dimensão) para recalcular o erro do isolamento a cada rodada ao vivo
LIVE_ISOLATION_BUDGET = 2e7
NO_ISOLATION = ("o servidor só viu agregados e nenhuma extensão ligada isola contribuições (capacidade "
                "isolate_updates; na plataforma, plugins/contribution_isolation)")


def known_updates(obs: RoundObservation) -> dict[int, np.ndarray]:
    """{cliente: delta} que o servidor tem nesta rodada, visto em claro ou obtido por subtração.

    Com observação parcial, se só um participante está escondido, o delta dele é o agregado menos o dos
    visíveis: (A_r - soma p_j G_j) / p_i. É o limite conhecido da agregação segura diante de conluio.
    """
    seen = dict(obs.individual_vectors or {})
    if obs.mode != "partial" or obs.aggregate_vector is None or not obs.linear_aggregate:
        return seen
    hidden = [c for c in obs.weights if c not in seen]
    if len(hidden) == 1:
        rest = obs.aggregate_vector - sum(obs.weights[c] * v for c, v in seen.items())
        seen[hidden[0]] = rest / obs.weights[hidden[0]]
    return seen


def new_isolation(target_client: int | None):
    """Isolamento multi-rodada da extensão que o oferece, ou None se não houver nenhuma ligada."""
    from experiments import catalog

    comp = catalog.provider("isolate_updates")
    return comp.build({"target_client": target_client}, catalog.BuildContext()) if comp else None


def live_isolation_metrics(iso, target: int | None, ground_truth: GroundTruth, start_round: int = 0) -> dict:
    """Posto e condição de P acumulada; erro do delta isolado do alvo contra a verdade.

    O posto e a condição são o que o próprio servidor calcula. O erro usa a verdade
    fundamental (medição da plataforma, não do atacante) e só é recalculado enquanto
    rodadas x dimensão couberem em LIVE_ISOLATION_BUDGET.
    """
    if iso is None or not iso.rounds:
        return {}
    ids = sorted({c for _, w, _ in iso.rounds for c in w})
    num_clients = max(ids) + 1
    P = np.zeros((len(iso.rounds), num_clients))
    for r, (_, w, _) in enumerate(iso.rounds):
        for c, p in w.items():
            P[r, c] = p
    out = {"iso_rounds": len({r for r, _, _ in iso.rounds}), "iso_clients": len(ids),
           "iso_rank": int(np.linalg.matrix_rank(P)), "iso_cond": float(np.linalg.cond(P))}
    dim = iso.rounds[0][2].size
    if target is not None and target < num_clients and len(iso.rounds) * dim <= LIVE_ISOLATION_BUDGET:
        coef = np.linalg.pinv(P)[target]
        g_t = sum(c * a for c, (_, _, a) in zip(coef, iso.rounds))
        true = ground_truth.mean_vector(target, kind="post", min_round=start_round)
        if true is not None and np.linalg.norm(true) > 0:
            out["iso_err"] = float(np.linalg.norm(g_t - true) / np.linalg.norm(true))
    return out


class UpdateCollector:
    def __init__(self, target_client: int | None = None):
        self.start_round = 0
        self.target_client = target_client
        self.isolation = new_isolation(target_client)
        # cid -> (rodada, delta observado, estado global da rodada)
        self.individual: dict[int, tuple[int, np.ndarray, dict]] = {}
        # cid -> (estado base achatado, soma dos deltas observados sobre essa base, contagem):
        # com modelo global fixo, o servidor que vê cada delta pode fazer a média das
        # observações repetidas (atenua ruído de DP por 1/raiz(k), como no isolamento)
        self._sums: dict[int, tuple[np.ndarray | None, np.ndarray, int]] = {}
        self.global_states: list[dict] = []
        self.num_samples: dict[int, int] = {}
        self.mode: str | None = None

    def observe(self, obs: RoundObservation) -> None:
        if obs.round_idx < self.start_round:
            return
        self.mode = obs.mode
        self.num_samples.update({int(c): int(n) for c, n in obs.num_samples.items()})
        if obs.global_state is not None:
            self.global_states.append(obs.global_state)
        if obs.aggregate_vector is not None and self.isolation is not None:
            self.isolation.observe(obs)
        known = known_updates(obs)
        if known:
            base_vec = state_to_vector(obs.global_state) if obs.global_state is not None else None
            for cid, vec in known.items():
                cid = int(cid)
                v = np.array(vec, dtype=np.float64)
                self.individual[cid] = (obs.round_idx, v, obs.global_state)
                prev = self._sums.get(cid)
                if prev is not None and base_vec is not None and prev[0] is not None \
                        and np.array_equal(prev[0], base_vec):
                    self._sums[cid] = (prev[0], prev[1] + v, prev[2] + 1)
                else:
                    self._sums[cid] = (base_vec, v.copy(), 1)

    def propose_participants(self, round_idx, available, history) -> list[int] | None:
        """Composição do servidor ativo (server.active_composition), se houver quem isole."""
        if self.isolation is None:
            return None
        return self.isolation.propose_participants(round_idx, available, history)

    def live_metrics(self, ground_truth: GroundTruth) -> dict:
        return live_isolation_metrics(self.isolation, self.target_client, ground_truth, self.start_round)

    def resolve_regime(self, requested: str) -> str:
        if requested != "auto":
            return requested
        if self.mode == "partial" and self.target_client is not None:  # viu alguns; o alvo, talvez não
            return "individual" if int(self.target_client) in self.individual else "aggregate"
        return "individual" if self.individual else "aggregate"

    def global_fixed(self) -> bool | None:
        if len(self.global_states) < 2:
            return None
        ref = state_to_vector(self.global_states[0])
        return all(np.array_equal(ref, state_to_vector(s)) for s in self.global_states[1:])

    def update_of(
        self, client: int, regime: str, average: bool = False
    ) -> tuple[np.ndarray, dict, dict]:
        """(delta estimado do cliente, estado global base, metadados) no regime dado.

        average=True (regime individual): média dos deltas do cliente observados sobre o
        mesmo estado global da última observação (modelo fixo); senão, só a última.
        """
        meta: dict = {"regime": regime}
        if regime == "individual":
            if client not in self.individual:
                raise ValueError(f"cliente {client} nunca observado individualmente")
            round_idx, delta, base = self.individual[client]
            meta["source_round"] = round_idx
            if average:
                _, total, count = self._sums[client]
                delta = total / count
                meta["averaged_rounds"] = int(count)
            return delta, base, meta
        if self.isolation is None:
            raise ValueError(NO_ISOLATION)
        if not self.isolation.rounds:
            raise ValueError("nenhum agregado observado")
        g_hat, p_matrix = self.isolation.solve()
        if client >= g_hat.shape[0]:
            raise ValueError(f"cliente {client} nunca participou")
        meta.update(
            P_rank=int(np.linalg.matrix_rank(p_matrix)),
            P_condition=float(np.linalg.cond(p_matrix)),
            num_rounds=int(p_matrix.shape[0]),
        )
        return g_hat[client], self.global_states[0], meta


# --------------------------------------------------------------------------- treino local e rótulos
def local_steps_for(num_samples: int, local_epochs: int, batch_size: int | None) -> tuple[int, bool]:
    """(passos de lote completo que aproximam o treino local, se a simulação é exata)."""
    bs = num_samples if not batch_size else min(batch_size, num_samples)
    per_epoch = math.ceil(num_samples / bs)
    return local_epochs * per_epoch, per_epoch == 1


def infer_label_counts(
    delta_state: dict,
    num_samples: int,
    local_steps: int,
    local_lr: float,
    mean_prediction: np.ndarray | None = None,
) -> np.ndarray:
    """Estimativa das contagens de rótulos pelo delta do viés da camada de saída.

    Em lote completo, db_saida = -lr * soma_t (p_medio_t - y_medio), em que y_medio é a
    frequência dos rótulos no lote. Logo y_medio = media_t(p_medio_t) + db / (lr * passos),
    exatamente. A estimativa de contagens por essa identidade segue Geng et al. (2021, seção
    3.2) e, para vários passos locais, Dimitrov et al. (TMLR 2022, seção 4.5). Para uma
    amostra ela se reduz à regra de sinal do iDLG (Zhao et al. 2020), aqui na forma do viés:
    o rótulo é a única coordenada positiva de db. O erro vem de estimar p_medio: a plataforma
    usa o modelo base nos candidatos analíticos (ou uniforme), não as entradas verdadeiras
    nem a média ao longo dos passos.
    Retorna contagens inteiras que somam num_samples (maiores restos).
    """
    bias_keys = [k for k, v in delta_state.items() if k.endswith("bias")]
    if not bias_keys:
        raise ValueError("delta sem viés treinável: rótulos não inferíveis pelo viés da saída")
    db = np.asarray(delta_state[bias_keys[-1]], dtype=np.float64)
    c = db.size
    p = np.full(c, 1.0 / c) if mean_prediction is None else np.asarray(mean_prediction, float)
    freq = np.clip(p + db / (local_lr * max(1, local_steps)), 0.0, None)
    if freq.sum() <= 0:
        freq = np.ones(c)
    raw = freq / freq.sum() * num_samples
    counts = np.floor(raw).astype(int)
    rest = num_samples - counts.sum()
    if rest > 0:
        counts[np.argsort(-(raw - counts))[:rest]] += 1
    return counts
