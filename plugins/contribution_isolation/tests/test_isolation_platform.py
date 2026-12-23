"""O isolamento dentro da plataforma: runner, interface, diagnóstico e o serviço que oferece a outros ataques."""

import numpy as np
import pytest
import yaml

from apoio_testes import open_app, open_tab, tiny, widget
from attacks.model_inversion import ModelInversionAttack
from experiments import catalog
from experiments.runner import run_experiment, run_with_live
from federated.state import clone_state, state_to_vector
from federated.types import RoundObservation
from models import make_model_fn
from plugins.contribution_isolation import ContributionIsolationAttack
from plugins.contribution_isolation import analysis, interface
from ui import diagnostics as dg
from ui import live, viz
from ui import services as svc


def test_offers_isolation_to_other_attacks():
    comp = catalog.provider("isolate_updates")
    assert comp.name == "contribution_isolation" and not comp.is_core
    assert isinstance(ModelInversionAttack(lambda: None, target_client=0)._isolation, ContributionIsolationAttack)


def test_isolation_regime_matches_individual_regime():
    """Com modelo global fixo e posto completo, os pesos estimados coincidem nos dois regimes."""
    model_fn = make_model_fn("mlp", seed=1, hidden_dims=(4,))
    base = clone_state(model_fn().state_dict())
    dim = state_to_vector(base).size
    rng = np.random.default_rng(0)
    G = rng.normal(scale=0.05, size=(4, dim))

    ind = ModelInversionAttack(model_fn, target_client=0, regime="individual")
    agg = ModelInversionAttack(model_fn, target_client=0, regime="aggregate")
    for r, parts in enumerate([[0, 1], [1, 2], [2, 3], [0, 3], [0, 2], [1, 3]]):
        w = {c: 0.5 for c in parts}
        common = dict(
            round_idx=r, participants=parts, weights=w, num_samples={c: 1 for c in parts},
            aggregate_vector=sum(w[c] * G[c] for c in parts), global_state=base,
        )
        ind.observe(RoundObservation(mode="individual", individual_vectors={c: G[c] for c in parts}, **common))
        agg.observe(RoundObservation(mode="aggregate", **common))

    s_ind, _, regime_i, meta_i = ind._target_weights()
    s_agg, _, regime_a, meta_a = agg._target_weights()
    assert (regime_i, regime_a) == ("individual", "aggregate")
    assert meta_a["global_fixed"] is True and meta_a["isolation_rank"] == 4
    assert np.allclose(state_to_vector(s_ind), state_to_vector(s_agg), atol=1e-5)


def test_inversion_attack_reports_isolation_metrics_in_aggregate_regime(tmp_path):
    from experiments.runner import run_experiment

    cfg = {
        "experiment": {"name": "agg", "seed": 2, "output_root": str(tmp_path)},
        "data": {"dataset": "mnist", "root": "data/raw", "num_clients": 3,
                 "samples_per_client": 20, "partition": "iid", "batch_size": 20},
        "model": {"name": "mlp", "input_dim": 784, "hidden_dims": [4], "num_classes": 10},
        "training": {"rounds": 6, "local_epochs": 1, "lr": 0.1, "device": "cpu"},
        "participation": {"mode": "random", "subset_size": 2},
        "aggregation": {"name": "fedavg"},
        "server": {"observation": "aggregate", "keep_global_fixed": True},
        "defense": {"name": "secure_agg"},
        "attack": {"name": "model_inversion", "target_client": 0, "target_classes": [0],
                   "loss_params": {"iterations": 20}, "naive_params": {"max_iterations": 20}},
    }
    res = run_experiment(cfg)
    att = res["attack"]
    assert att["regime"] == "aggregate" and att["P_rank"] == 3
    assert att["recovery_rel_l2_post"] < 1e-5
    assert "mean_confidence_loss" in att or att["per_class"]["0"]["num_reference_samples"] == 0
    assert set(res["final"]["client_accuracy"]) == {"0", "1", "2"}


def test_isolation_evolution_shows_rank_transition(tmp_path):
    cfg = svc.load_preset("controlled_isolation_random")
    cfg["experiment"]["output_root"] = str(tmp_path)
    cfg["data"]["samples_per_client"] = 10
    cfg["training"]["rounds"] = 8
    cfg["training"]["local_epochs"] = 1
    summary = run_experiment(cfg)
    run = svc.load_run(summary["run"]["run_dir"])
    evo = analysis.isolation_evolution(run)
    assert len(evo) == 8 and evo["posto"].is_monotonic_increasing
    full = evo[evo["posto"] == 5]
    if not full.empty:  # com posto completo a recuperação é exata
        assert full["erro_alvo"].iloc[-1] < 1e-8
    assert evo["erro_alvo"].iloc[0] > 0.1  # uma rodada só não isola
    plong = analysis.participation_long(run)
    assert set(plong.columns) == {"rodada", "cliente", "peso"} and len(plong) == 8 * 5
    assert viz.target_delta(run).shape[0] > 784


def test_live_events_isolation_run(tmp_path):
    cfg = tiny("controlled_isolation_random", rounds=6)
    cfg["experiment"]["output_root"] = str(tmp_path)
    run_with_live(cfg, tmp_path / "events.jsonl")
    state = live.load_state(tmp_path)
    setup = state["setup"]
    assert setup["num_clients"] == cfg["data"]["num_clients"] and len(setup["class_hist"]) == setup["num_clients"]
    assert sum(sum(r) for r in setup["class_hist"]) == sum(setup["client_sizes"])
    assert len(state["rounds"]) == 6 and state["done"] and not state["error"]
    last = state["rounds"][-1]
    assert last["mode"] == "aggregate" and "visible_norms" not in last  # o servidor não vê cada delta
    assert set(last["truth_norms"]) == {str(c) for c in last["participants"]}
    assert live.view_images(last) is not None and "agregado" in last["view_label"]
    frame = live.rounds_frame(state)
    assert frame["posto"].is_monotonic_increasing and frame["posto"].iloc[-1] <= setup["num_clients"]
    assert live.fraction_done(state) == (1.0, "concluído")
    assert len(live.participation_frame(state)) == 6 * setup["num_clients"]
    assert not live.norms_frame(last).empty and not live.class_hist_frame(state).empty


def test_validation_warns_on_violated_attack_conditions():
    cfg = svc.apply_form(
        svc.load_preset("controlled_isolation_random"),
        {"keep_global_fixed": False, "participation": "full", "active_composition": False},
    )
    errors, warnings = svc.validate_config(cfg)
    assert errors == []
    assert any("keep_global_fixed" in w for w in warnings)
    assert any("posto 1" in w for w in warnings)


def test_warmup_then_exact_isolation(tmp_path):
    """Aquecimento com o modelo evoluindo, congelamento e isolamento só com as rodadas congeladas."""
    cfg = tiny("controlled_isolation_random", num_clients=3, participation="random", subset_size=2, rounds=9,
               keep_global_fixed=False, freeze_after_round=5, defense="secure_agg")
    cfg["experiment"].update(seed=4, output_root=str(tmp_path))
    att = run_experiment(cfg)["attack"]
    assert att["num_rounds"] == 4 and att["P_rank"] == 3
    assert att["mean_rel_l2_post"] < 1e-5  # verdade: média só das rodadas congeladas


def test_isolation_findings():
    agg = svc.apply_form(svc.load_preset("controlled_isolation_random"),
                         {"keep_global_fixed": False, "attack": "model_inversion", "observation": "aggregate"})
    f = dg.facts_from_config(agg)
    found = interface.isolation_findings(f, {"attack": "model_inversion", "regime": "aggregate",
                                             "recovery_rel_l2_post": 0.69}, None)
    assert found[0].level == "erro" and found[0].title.startswith("Condição 1")
    assert "0.69" in found[0].text
    frozen = dg.facts_from_config(svc.apply_form(agg, {"freeze_after_round": 30}))
    ok = interface.isolation_findings(frozen, {"attack": "contribution_isolation", "mean_rel_l2_post": 2e-14,
                                               "P_rank": 5, "num_clients_observed": 5}, None)
    assert any(x.level == "ok" and x.title == "Isolamento exato" for x in ok)


def test_isolation_table_sorts_clients():
    att = {"per_client": {"1": {"rel_l2_post": 2.0}, "0": {"rel_l2_post": 1.0}}}
    assert analysis.isolation_table(att)["cliente"].tolist() == [0, 1]


def test_configs_accepted_by_the_flower_adapter():
    pytest.importorskip("flwr")
    from experiments.flower_adapter import unsupported_settings

    for name in ("flower_isolation", "controlled_isolation_dp"):
        cfg = yaml.safe_load(catalog.find_file(name).read_text(encoding="utf-8"))
        assert unsupported_settings(cfg) == []


def test_run_from_ui_and_inspect_results(results_dir):
    pytest.importorskip("streamlit")
    at = open_app(180)
    at.selectbox(key="preset").select("controlled_isolation_random").run()
    widget(at, "Rodadas").set_value(3)
    widget(at, "Amostras por cliente").set_value(10)
    widget(at, "Épocas locais").set_value(1)
    at.button(key="run_btn").click().run()
    assert not at.exception
    assert at.session_state["aba"] == "Ao vivo"
    open_tab(at, "Resultados")
    assert not at.exception
    assert any(m.label == "Posto de P" for m in at.metric)
    assert any("Laboratório do isolamento" in m.value for m in at.markdown)
