"""Suites de experimentos: sobrescritas, extração de métricas, estatística e execução."""

import json

import numpy as np
import pandas as pd
import yaml

from evaluation.suite import (
    apply_overrides,
    compare_to_reference,
    extract_row,
    summarize,
)


def test_apply_overrides_dotted_and_block_replace():
    base = {"training": {"rounds": 5, "lr": 0.1}, "defense": {"name": "dp_local", "dp": {"x": 1}}}
    out = apply_overrides(base, {"training.rounds": 9, "defense": {"name": "none"}, "a.b.c": 3})
    assert out["training"] == {"rounds": 9, "lr": 0.1}
    assert out["defense"] == {"name": "none"}
    assert out["a"]["b"]["c"] == 3
    assert base["training"]["rounds"] == 5 and base["defense"]["dp"] == {"x": 1}


def test_extract_row_flattens_summary_and_rounds(tmp_path):
    summary = {
        "run": {"wall_time_s": 2.5},
        "final": {"accuracy": 0.8, "client_accuracy": {"0": 0.6, "1": 0.7}},
        "attack": {
            "target_client": 1,
            "P_rank": 5,
            "full_rank": True,
            "mean_ssim_loss": 0.2,
            "bad": float("nan"),
            "per_client": {"0": {"x": 1}},
            "target_metrics": {"rel_l2_post": 1e-9, "label": "texto"},
        },
    }
    pd.DataFrame({"round": [0, 1], "decrypt_time_s": [0.1, 0.3], "other": [1, 2]}).to_csv(
        tmp_path / "rounds.csv", index=False
    )
    row = extract_row(summary, tmp_path)
    assert row["final_accuracy"] == 0.8 and row["target_client_accuracy"] == 0.7
    assert row["P_rank"] == 5 and row["full_rank"] is True
    assert row["target_rel_l2_post"] == 1e-9
    assert "bad" not in row and "per_client" not in row and "target_label" not in row
    assert abs(row["eff_decrypt_time_s"] - 0.2) < 1e-12 and "eff_other" not in row


def test_summarize_and_compare():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "condition": ["ref"] * 30 + ["shift"] * 30 + ["const"] * 30,
            "m": np.concatenate([rng.normal(0, 1, 30), rng.normal(3, 1, 30), np.zeros(30)]),
        }
    )
    summ = summarize(df, ["m"]).set_index("condition")
    assert summ.loc["ref", "n"] == 30 and summ.loc["shift", "m_median"] > 2
    stats = compare_to_reference(df, "ref", ["m", "ausente"]).set_index("condition")
    assert stats.loc["shift", "p_value"] < 1e-6
    assert stats.loc["shift", "metric"] == "m" and len(stats) == 2  # ref é excluída


def test_condition_can_have_its_own_reference():
    from evaluation.suite import compare_suite, references

    rng = np.random.default_rng(1)
    base = {"a": 0.0, "a2": 1.0, "b": 5.0, "b2": 5.0}
    df = pd.DataFrame([{"condition": c, "seed": s, "m": v + rng.normal(0, 0.1)}
                       for c, v in base.items() for s in range(1, 13)])
    suite = {"reference": "a", "conditions": [{"name": "a"}, {"name": "a2"}, {"name": "b"},
                                              {"name": "b2", "reference": "b"}]}
    assert references(suite) == {"a": "a", "a2": "a", "b": "a", "b2": "b"}
    out = compare_suite(df, suite, ["m"]).set_index("condition")
    assert dict(out["reference"]) == {"a2": "a", "b": "a", "b2": "b"}
    assert out.loc["a2", "p_holm"] < 0.01 and out.loc["b2", "p_holm"] > 0.01  # b2 é igual à referência dela
    from evaluation.stats import holm

    assert np.allclose(out["p_holm"], holm(out["p_value"].values))  # Holm sobre a suíte toda
    # com uma referência só, é a comparação de sempre
    single = {"reference": "a", "conditions": [{"name": c} for c in base]}
    pd.testing.assert_frame_equal(compare_suite(df, single, ["m"]), compare_to_reference(df, "a", ["m"]))


def test_holm_adjustment():
    from evaluation.stats import holm

    adj = holm([0.01, 0.04, 0.03, 0.5])
    # ordem: 0.01*4=0.04, 0.03*3=0.09, 0.04*2=0.08 -> monotonia 0.09, 0.5*1 -> 0.5
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.5])
    assert holm([]).size == 0 and holm([0.9, 0.9])[0] == 1.0


def test_bootstrap_median_ci():
    from evaluation.stats import bootstrap_median_ci

    lo, hi = bootstrap_median_ci(np.arange(1, 31))
    assert lo <= 15.5 <= hi and lo >= 1 and hi <= 30
    assert bootstrap_median_ci(np.arange(1, 31)) == (lo, hi)  # semente fixa
    assert np.isnan(bootstrap_median_ci([1.0])[0])
    s = summarize(pd.DataFrame({"condition": ["a"] * 5, "m": [1, 2, 3, 4, 5]}), ["m"])
    assert s.loc[0, "m_ci95_low"] <= 3 <= s.loc[0, "m_ci95_high"]


def test_gain_tests_paired_wilcoxon():
    from evaluation.stats import wilcoxon_gain
    from evaluation.suite import gain_tests

    df = pd.DataFrame({"condition": ["a"] * 8 + ["b"] * 8,
                       "gain_x": [0.2, 0.3, 0.25, 0.1, 0.4, 0.2, 0.3, 0.15] + [0.0] * 8})
    g = gain_tests(df)
    a, b = g[g.condition == "a"].iloc[0], g[g.condition == "b"].iloc[0]
    assert a.frac_positive == 1.0 and a.p_value < 0.01 and a.p_holm >= a.p_value
    assert b.p_value == 1.0 and b.median_gain == 0.0
    assert wilcoxon_gain([np.nan, 0.0])["p_value"] == 1.0


def test_compare_skips_constant_identical_samples():
    df = pd.DataFrame({"condition": ["a"] * 5 + ["b"] * 5, "m": [1.0] * 10})
    assert compare_to_reference(df, "a", ["m"]).empty


def test_client_reseed_changes_delta_only_when_enabled():
    import torch

    from federated.client import FederatedClient
    from federated.state import clone_state
    from models import make_model_fn

    model_fn = make_model_fn("mlp", seed=0, hidden_dims=(4,))
    state = clone_state(model_fn().state_dict())
    g = torch.Generator().manual_seed(0)
    x, y = torch.rand(40, 784, generator=g), torch.randint(0, 10, (40,), generator=g)

    def delta(reseed, rnd):
        client = FederatedClient(0, x, y, model_fn, seed=7, local_epochs=2, batch_size=8,
                                 reseed_each_round=reseed)
        return client.local_train(state, rnd).vector

    assert np.array_equal(delta(False, 0), delta(False, 5))
    assert not np.allclose(delta(True, 0), delta(True, 5))


def test_run_suite_end_to_end_and_resume(tmp_path):
    import importlib.util
    from pathlib import Path

    # carrega por caminho: um pacote "scripts" de terceiros no site-packages mascara a pasta
    spec = importlib.util.spec_from_file_location(
        "run_suite", Path(__file__).resolve().parents[1] / "scripts" / "run_suite.py"
    )
    run_suite = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_suite)

    base = {
        "experiment": {"name": "x", "seed": 1, "output_root": str(tmp_path)},
        "data": {"dataset": "mnist", "root": "data/raw", "num_clients": 3,
                 "samples_per_client": 10, "partition": "iid", "batch_size": 5},
        "model": {"name": "mlp", "input_dim": 784, "hidden_dims": [4], "num_classes": 10},
        "training": {"rounds": 4, "local_epochs": 1, "lr": 0.1, "device": "cpu"},
        "participation": {"mode": "random", "subset_size": 2},
        "aggregation": {"name": "fedavg"},
        "server": {"observation": "aggregate", "keep_global_fixed": True},
        "defense": {"name": "secure_agg"},
        "attack": {"name": "model_inversion", "target_client": 0, "target_classes": [0], "regime": "global",
                   "loss_params": {"iterations": 20}, "naive_params": {"max_iterations": 20}},
    }
    suite = {
        "name": "mini", "base": str(tmp_path / "base.yaml"), "seeds": 2, "reference": "r4",
        "metrics": ["mean_confidence_loss", "final_accuracy"],
        "conditions": [{"name": "r4", "set": {}}, {"name": "r8", "set": {"training.rounds": 8}}],
    }
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base), encoding="utf-8")
    (tmp_path / "suite.yaml").write_text(yaml.safe_dump(suite), encoding="utf-8")
    out = tmp_path / "out"

    assert run_suite.main([str(tmp_path / "suite.yaml"), "--out", str(out), "--workers", "1"]) == 0
    rows = pd.read_csv(out / "rows.csv")
    assert len(rows) == 4 and set(rows["condition"]) == {"r4", "r8"}
    assert (out / "summary.csv").exists()
    assert not (out / "runs").exists()  # diretórios de execução removidos

    before = (out / "rows.jsonl").read_text(encoding="utf-8")
    run_suite.main([str(tmp_path / "suite.yaml"), "--out", str(out), "--workers", "1"])
    assert (out / "rows.jsonl").read_text(encoding="utf-8") == before  # retomada: nada reexecutado
    assert json.loads(before.splitlines()[0])["condition"] == "r4"

    # escrita concorrente antiga: dois objetos colados numa linha, linha truncada e linha vazia
    lines = before.splitlines()
    glued = lines[0] + lines[1] + "\n" + lines[2][:15] + "\n\n" + lines[3] + "\n"
    (out / "rows.jsonl").write_text(glued, encoding="utf-8")
    rows = run_suite.read_rows(out / "rows.jsonl")
    assert len(rows) == 3  # a truncada é descartada e será refeita
    run_suite.main([str(tmp_path / "suite.yaml"), "--out", str(out), "--workers", "1"])
    assert len(run_suite.read_rows(out / "rows.jsonl")) == 4


def test_comparacao_pareada_por_semente():
    """Com as mesmas sementes nas duas condições, o teste principal é o Wilcoxon pareado:
    detecta um deslocamento pequeno e constante que o Mann-Whitney (não pareado) não vê."""
    rng = np.random.default_rng(1)
    base = rng.normal(0, 1, 30)
    df = pd.DataFrame({
        "condition": ["ref"] * 30 + ["desloc"] * 30,
        "seed": list(range(30)) * 2,
        "m": np.concatenate([base, base + 0.1 + rng.normal(0, 0.01, 30)]),
    })
    r = compare_to_reference(df, "ref", ["m"]).iloc[0]
    assert r["test"] == "wilcoxon_pareado" and r["n_pairs"] == 30
    assert r["p_value"] < 1e-5 and r["mw_p_value"] > 0.3
    sem_semente = compare_to_reference(df.drop(columns="seed"), "ref", ["m"]).iloc[0]
    assert sem_semente["test"] == "mann_whitney"
    assert sem_semente["p_value"] == sem_semente["mw_p_value"]


def test_extract_row_keeps_peak_memory_and_cost_columns(tmp_path):
    import pandas as pd
    from evaluation.suite import extract_row

    pd.DataFrame({"round": [1, 2], "upload_bytes_per_client": [100.0, 100.0],
                  "secure_agg_time_s": [0.1, 0.3], "process_rss_mb": [10.0, 20.0]}).to_csv(
        tmp_path / "rounds.csv", index=False)
    row = extract_row({"run": {"wall_time_s": 1.0, "peak_rss_mb": 42.0}, "final": {}}, tmp_path)
    assert row["peak_rss_mb"] == 42.0
    assert row["eff_upload_bytes_per_client"] == 100.0
    assert abs(row["eff_secure_agg_time_s"] - 0.2) < 1e-12
    assert row["eff_process_rss_mb"] == 15.0
