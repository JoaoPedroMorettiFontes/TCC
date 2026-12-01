"""Serviços da interface: presets, formulário, validação, listagem e carga de execuções."""

import json

import numpy as np
import pytest

from ui import services as svc


def test_all_presets_load_and_validate():
    presets = svc.list_presets()
    assert {"controlled_isolation_random", "paper_replication",
            "controlled_inversion_individual"} <= set(presets)
    for name in presets:
        cfg = svc.load_preset(name)
        errors, _ = svc.validate_config(cfg)
        assert errors == [], (name, errors)


def test_apply_form_overrides_and_keeps_rest():
    base = svc.load_preset("controlled_isolation_random")
    cfg = svc.apply_form(base, {"rounds": 7, "num_clients": 4, "participation": "random",
                                "subset_size": 2, "defense": "dp_local", "noise_scale": 0.03,
                                "dp_convention": "absolute"})
    assert cfg["training"]["rounds"] == 7 and cfg["data"]["num_clients"] == 4
    assert cfg["participation"] == {"mode": "random", "subset_size": 2}
    assert cfg["defense"] == {"name": "dp_local",
                              "dp": {"noise_scale": 0.03, "convention": "absolute"}}
    assert cfg["data"]["samples_per_client"] == base["data"]["samples_per_client"]
    assert base["training"]["rounds"] != 7  # entrada original não é mutada


def test_apply_form_inversion_fields():
    base = svc.load_preset("paper_replication")
    cfg = svc.apply_form(base, {"attack": "model_inversion", "target_client": 2,
                                "methods": ["loss"], "target_classes": [1, 3],
                                "inversion_iterations": 50})
    atk = cfg["attack"]
    assert atk["target_client"] == 2 and atk["methods"] == ["loss"]
    assert atk["target_classes"] == [1, 3]
    assert atk["loss_params"]["iterations"] == 50 and atk["naive_params"]["max_iterations"] == 50
    assert svc.apply_form(base, {"attack": "none"})["attack"] == {"name": "none"}


@pytest.mark.parametrize(
    "form, expect_error",
    [
        ({"num_clients": 1}, "ao menos 2"),
        ({"participation": "random", "subset_size": 9, "num_clients": 5}, "subset_size"),
        ({"defense": "he_ckks", "observation": "individual"}, "he_ckks"),
        ({"attack": "contribution_isolation", "target_client": 9}, "target_client"),
        ({"attack": "model_inversion", "observation": "aggregate", "methods": []}, "método"),
    ],
)
def test_validation_errors(form, expect_error):
    cfg = svc.apply_form(svc.load_preset("controlled_isolation_random"), form)
    errors, _ = svc.validate_config(cfg)
    assert any(expect_error in e for e in errors), errors


def test_validation_warns_on_violated_attack_conditions():
    cfg = svc.apply_form(
        svc.load_preset("controlled_isolation_random"),
        {"keep_global_fixed": False, "participation": "full", "active_composition": False},
    )
    errors, warnings = svc.validate_config(cfg)
    assert errors == []
    assert any("keep_global_fixed" in w for w in warnings)
    assert any("posto 1" in w for w in warnings)


def test_validation_warns_fixed_model_does_not_learn():
    cfg = svc.load_preset("controlled_isolation_random")  # keep_global_fixed: true
    _, warnings = svc.validate_config(cfg)
    assert any("não aprende" in w for w in warnings)
    cfg = svc.apply_form(cfg, {"keep_global_fixed": False, "freeze_after_round": 30,
                               "defense": "secure_agg", "observation": "individual"})
    _, warnings = svc.validate_config(cfg)
    assert not any("não aprende" in w for w in warnings)
    assert any("não tem efeito" in w for w in warnings)


def _fake_run(root, name, attack=None, with_artifacts=False):
    d = root / f"20260101_000000__{name}__seed1"
    d.mkdir(parents=True)
    summary = {"run": {"name": name, "seed": 1, "rounds": 3, "wall_time_s": 1.0, "run_dir": str(d)},
               "final": {"accuracy": 0.8}, "defense": {"name": "none"}, "attack": attack or {}}
    (d / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (d / "attack_results.json").write_text(json.dumps(attack or {}), encoding="utf-8")
    (d / "config.yaml").write_text("experiment: {name: x}\n", encoding="utf-8")
    (d / "rounds.csv").write_text("round,test_accuracy\n0,0.5\n1,0.8\n", encoding="utf-8")
    if with_artifacts:
        np.savez(d / "attack_artifacts.npz", **{
            "recon__loss__3": np.zeros(784, np.float32), "match__loss__3": np.ones(784, np.float32),
            "recon__naive__3": np.full(784, .5, np.float32)})
    return d


def test_list_and_load_runs(tmp_path):
    assert svc.list_runs(tmp_path).empty
    iso = {"attack": "contribution_isolation", "P_rank": 5, "mean_rel_l2_post": 1e-14,
           "per_client": {"1": {"rel_l2_post": 2.0}, "0": {"rel_l2_post": 1.0}}}
    d = _fake_run(tmp_path, "a", iso)
    _fake_run(tmp_path, "b", {"attack": "model_inversion", "mean_ssim_loss": 0.2,
                              "per_class": {"3": {"loss": {"ssim": 0.2, "match_index": 4}}}},
              with_artifacts=True)
    runs = svc.list_runs(tmp_path)
    assert len(runs) == 2 and set(runs["attack"]) == {"contribution_isolation", "model_inversion"}
    run = svc.load_run(d)
    assert run["summary"]["final"]["accuracy"] == 0.8 and len(run["rounds"]) == 2
    assert svc.isolation_table(run["attack"])["cliente"].tolist() == [0, 1]


def test_versioned_copy_is_listed_and_results_win(tmp_path, monkeypatch):
    results, frozen = tmp_path / "results", tmp_path / "resultados_vitrine"
    _fake_run(results, "a")
    _fake_run(frozen, "a")  # mesma execução nas duas pastas: vale a de results/
    _fake_run(frozen, "vitrine_x")
    monkeypatch.setattr(svc, "RESULTS_DIR", results)
    monkeypatch.setattr(svc, "FROZEN_RUNS_DIR", frozen)
    runs = svc.list_runs()
    assert sorted(runs["name"]) == ["a", "vitrine_x"]
    assert svc.run_path("20260101_000000__a__seed1").parent == results
    assert svc.run_path("20260101_000000__vitrine_x__seed1").parent == frozen
    assert svc.load_run(svc.run_path("20260101_000000__vitrine_x__seed1"))["summary"]["final"]["accuracy"] == 0.8
    assert len(svc.list_runs(results)) == 1  # com pasta explícita, só ela


def test_inversion_helpers(tmp_path):
    d = _fake_run(tmp_path, "inv", {"attack": "model_inversion",
                                    "per_class": {"3": {"loss": {"ssim": 0.2, "match_index": 4},
                                                        "naive": {"ssim": 0.1, "match_index": 4}}}},
                  with_artifacts=True)
    run = svc.load_run(d)
    table = svc.inversion_table(run["attack"])
    assert sorted(table["método"]) == ["loss", "naive"] and "match_index" not in table
    imgs = svc.inversion_images(run["artifacts"], 3)
    assert imgs["real"].shape == (28, 28) and imgs["real"].min() == 1.0
    assert svc.inversion_images(run["artifacts"], 7)["loss"] is None


def test_load_sweep_missing_and_present(tmp_path):
    data, stats = svc.load_sweep(tmp_path)
    assert data.empty and stats.empty
    (tmp_path / "inversion_sweep.csv").write_text("seed,noise_scale\n1,0.0\n", encoding="utf-8")
    assert len(svc.load_sweep(tmp_path)[0]) == 1


def test_freeze_after_round_form_and_validation():
    base = svc.load_preset("controlled_isolation_random")
    cfg = svc.apply_form(base, {"freeze_after_round": 30, "keep_global_fixed": False})
    assert cfg["server"]["freeze_after_round"] == 30
    errors, warnings = svc.validate_config(cfg)
    assert errors == [] and not any("keep_global_fixed" in w for w in warnings)
    assert "freeze_after_round" not in svc.apply_form(cfg, {"freeze_after_round": 0})["server"]
    cfg2 = svc.apply_form(svc.load_preset("paper_replication"),
                          {"attack": "model_inversion", "observation": "aggregate"})
    cfg2["attack"]["controls"] = False
    cfg2["attack"]["regime"] = "auto"
    _, warns = svc.validate_config(cfg2)
    assert any("controles" in w for w in warns)
