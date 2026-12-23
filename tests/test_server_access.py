"""Acesso do servidor: observação parcial, rodada do ataque e a prévia, que deve coincidir com a execução."""

import numpy as np
import pytest

from apoio_testes import tiny
from attacks.common import UpdateCollector, known_updates
from experiments import catalog
from experiments.runner import attack_round_of, run_experiment
from federated.types import RoundObservation
from ui import preview
from ui import services as svc

FAST = {"loss_params.iterations": 20, "naive_params.max_iterations": 20, "target_classes": [0, 1]}


def _obs(vectors, visible, mode="partial", r=0, **kw):
    n = {c: 10 * (c + 1) for c in vectors}
    total = sum(n.values())
    w = {c: n[c] / total for c in vectors}
    return RoundObservation(round_idx=r, participants=list(vectors), weights=w, num_samples=n, mode=mode,
                            aggregate_vector=sum(w[c] * v for c, v in vectors.items()),
                            individual_vectors={c: vectors[c] for c in visible} if visible is not None else None, **kw)


def test_known_updates_subtracts_only_when_one_client_is_hidden():
    rng = np.random.default_rng(0)
    G = {c: rng.normal(size=50) for c in range(4)}
    seen = known_updates(_obs(G, [1, 2, 3]))
    assert set(seen) == {0, 1, 2, 3} and np.allclose(seen[0], G[0], atol=1e-12)
    assert set(known_updates(_obs(G, [2, 3]))) == {2, 3}  # dois escondidos: só a soma deles
    assert set(known_updates(_obs(G, None, mode="aggregate"))) == set()
    assert set(known_updates(_obs(G, list(G), mode="individual"))) == set(G)
    # com outro agregador a conta não vale, e o cliente escondido continua escondido
    assert set(known_updates(_obs(G, [1, 2, 3], linear_aggregate=False))) == {1, 2, 3}


def test_collector_resolves_the_target_in_partial_mode():
    G = {c: np.full(5, float(c + 1)) for c in range(3)}
    col = UpdateCollector(target_client=0)
    col.observe(_obs(G, [2]))
    assert col.resolve_regime("auto") == "aggregate"  # viu o cliente 2, não o alvo
    col = UpdateCollector(target_client=2)
    col.observe(_obs(G, [2]))
    assert col.resolve_regime("auto") == "individual"


def _run(tmp_path, preset="paper_replication", server=None, **form):
    cfg = tiny(preset, **form)
    cfg["server"].update(server or {})
    cfg["experiment"]["output_root"] = str(tmp_path)
    errors, _ = svc.validate_config(cfg)
    assert errors == []
    return cfg, run_experiment(cfg)


@pytest.mark.parametrize("defense", ["none", "secure_agg", "he_ckks"])
def test_colluding_clients_expose_the_only_hidden_one(tmp_path, defense):
    """Servidor em conluio com todos menos o alvo: a soma protegida entrega o modelo dele."""
    base = dict(num_clients=3, rounds=2, attack="model_inversion", attack_params={**FAST, "regime": "auto"})
    _, clear = _run(tmp_path / "a", observation="individual", defense="none", **base)
    cfg, partial = _run(tmp_path / "b", observation="partial", visible_clients=[1, 2], defense=defense, **base)
    a, b = clear["attack"], partial["attack"]
    assert a["regime"] == b["regime"] == "individual" and b["source_round"] == 1
    assert b["mean_ssim_loss"] == pytest.approx(a["mean_ssim_loss"], abs=1e-3)
    text = preview.access_text(cfg, preview.schedule(cfg), preview.client_histogram(cfg).sum(axis=1))
    assert "por subtração" in text["alvo"] and "rodada 2" in text["alvo"]


def test_attack_round_limits_what_the_attack_sees(tmp_path):
    base = dict(num_clients=3, rounds=4, observation="individual", attack="model_inversion", attack_params=FAST)
    _, short = _run(tmp_path / "a", **{**base, "rounds": 2})
    _, late = _run(tmp_path / "b", **base)
    _, early = _run(tmp_path / "c", attack_round=2, **base)
    assert early["attack"]["attack_round"] == 2 and early["attack"]["source_round"] == 1
    # atacar na rodada 2 de 4 é o mesmo que treinar só 2 rodadas; o treino seguiu até o fim
    assert early["attack"]["mean_ssim_loss"] == short["attack"]["mean_ssim_loss"]
    assert early["final"] == late["final"] and late["attack"]["source_round"] == 3
    assert "attack_round" not in late["attack"]


def test_attack_round_validation():
    cfg = tiny("paper_replication", rounds=5, attack_round=5)
    assert attack_round_of(cfg) == 5 and svc.validate_config(cfg)[0] == []
    assert any("attack_round" in e for e in svc.validate_config(tiny("paper_replication", rounds=5, attack_round=6))[0])
    frozen = tiny("paper_replication", rounds=5, attack_round=2, freeze_after_round=3)
    assert any("congelamento" in e for e in svc.validate_config(frozen)[0])
    assert "attack_round" not in svc.apply_form(cfg, {"attack_round": 0})["attack"]


def test_partial_observation_is_validated():
    assert any("diga quais" in e for e in svc.validate_config(tiny("paper_replication", observation="partial"))[0])
    out = tiny("paper_replication", observation="partial", visible_clients=[99])
    assert any("visible_clients" in e for e in svc.validate_config(out)[0])
    ok = tiny("paper_replication", observation="partial", visible_clients=[1])
    errors, warnings = svc.validate_config(ok)
    assert errors == [] and any("não está entre" in w for w in warnings)  # paper_replication ataca o cliente 0
    back = svc.apply_form(ok, {"observation": "individual"})
    assert "visible_clients" not in back["server"]


@pytest.mark.parametrize("form", [
    {"participation": "random", "subset_size": 2}, {"participation": "rotation", "subset_size": 3},
    {"participation": "batch_partition", "group_size": 2}, {"participation": "pairs"},
    {"participation": "random", "subset_size": 2, "freeze_after_round": 2},
    {"participation": "random", "subset_size": 3, "observation": "partial", "visible_clients": [1, 2]}])
def test_preview_matches_the_run(tmp_path, form):
    """Participantes, dados de cada cliente e clientes expostos da prévia são os da execução."""
    seen = []

    class Spy:
        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def observe(self, obs):
            seen.append((obs.round_idx, list(obs.participants), set(known_updates(obs))))
            self.inner.observe(obs)

    cfg = tiny("paper_replication", num_clients=5, rounds=6, attack="model_inversion",
               attack_params={**FAST, "regime": "auto"}, **form)
    cfg["experiment"]["output_root"] = str(tmp_path)
    comp = catalog.get("attack", "model_inversion")
    build = comp.build
    try:
        comp.build = lambda block, ctx: Spy(build(block, ctx))
        run_experiment(cfg)
    finally:
        comp.build = build
    rounds = preview.schedule(cfg)
    assert [(r.index, r.participants, r.known) for r in rounds if r.observed or not form.get("freeze_after_round")] \
        == [s for s in seen if s[0] >= form.get("freeze_after_round", 0) or not form.get("freeze_after_round")]
    assert preview.client_histogram(cfg).sum(axis=1).tolist() == [4] * 5


def test_preview_predicts_when_the_target_is_isolated():
    cfg = tiny("paper_replication", num_clients=4, rounds=12, observation="aggregate", participation="random",
               subset_size=2, attack="model_inversion", attack_params={"regime": "aggregate"}, freeze_after_round=2)
    rounds, sizes = preview.schedule(cfg), preview.client_histogram(cfg).sum(axis=1)
    k = preview.isolation_round(rounds, sizes, 0)
    P = np.zeros((len(rounds), 4))
    for r in rounds:
        P[r.index, r.participants] = 1 / len(r.participants)
    ranks = [np.linalg.matrix_rank(P[2:i + 1]) for i in range(2, len(rounds))]
    if k is not None:
        assert 2 <= k < 12 and f"rodada {k + 1}" in preview.access_text(cfg, rounds, sizes)["alvo"]
    if ranks[-1] == 4:
        assert k is not None and k <= 2 + ranks.index(4)
    full = svc.apply_form(cfg, {"participation": "full"})
    assert preview.isolation_round(preview.schedule(full), sizes, 0) is None  # todos sempre juntos
    assert "não bastam" in preview.access_text(full, preview.schedule(full), sizes)["alvo"]


def test_drawings_reflect_the_configuration():
    import xml.etree.ElementTree as ET

    cfg = tiny("paper_replication", num_clients=30, observation="partial", visible_clients=[1])
    svg = preview.scene_svg(cfg, preview.schedule(cfg)[0])
    ET.fromstring(svg)
    assert "modelo de: 1" in svg and "não desenhados" in svg and "currentColor" not in preview.standalone_svg(svg)
    # a interface mostra <img>: o st.html do Streamlit remove o elemento <svg>
    assert preview.image_html(svg).startswith('<img src="data:image/svg+xml;base64,') and "<svg" not in preview.image_html(svg)
    he = tiny("controlled_baseline", defense="he_ckks", observation="aggregate")
    assert "nenhum modelo local" in preview.scene_svg(he, preview.schedule(he)[0])
    for form, text in (({"model_name": "mlp", "hidden_dims": [256, 128]}, "oculta 256"),
                       ({"model_name": "cnn", "channels": [8, 16]}, "filtros 16 (7x7)"),
                       ({"model_name": "lora_mlp", "hidden_dims": [100], "rank": 4, "lora_layers": "first"}, "congelada")):
        net = svc.apply_form(cfg, form)
        svg = preview.network_svg(net)
        ET.fromstring(svg)
        assert text in svg and preview._br(svc.model_summary(net["model"])["params"]) in svg
