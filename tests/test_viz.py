"""Visualizações da interface (ui/viz.py): imagens, isolamento, suites e guia."""

import numpy as np
import pandas as pd

from experiments.runner import run_experiment
from ui import services as svc
from ui import viz


def test_mosaic_and_signed_images():
    m = viz.mosaic(np.random.rand(5, 784), ncols=3, pad=2)
    assert m.shape == (2 * 30 + 2, 3 * 30 + 2) and m.min() >= 0 and m.max() <= 1
    assert viz.mosaic(None).shape == (1, 1)
    rgb = viz.signed_rgb(np.array([[-1.0, 0.0, 1.0]]))
    assert rgb.shape == (1, 3, 3) and rgb.dtype == np.uint8
    assert rgb[0, 0, 2] > rgb[0, 0, 0] and rgb[0, 2, 0] > rgb[0, 2, 2]  # azul negativo, vermelho positivo
    assert viz.signed_mosaic(np.random.randn(4, 784), ncols=2).shape[2] == 3
    w, b = viz.first_layer_rows(np.arange(784 * 3 + 3 + 30 + 10, dtype=float), 3)
    assert w.shape == (3, 784) and b.tolist() == [2352.0, 2353.0, 2354.0]
    assert viz.upscale(np.ones((2, 2)), 3).shape == (6, 6)


def test_isolation_evolution_shows_rank_transition(tmp_path):
    cfg = svc.load_preset("controlled_isolation_random")
    cfg["experiment"]["output_root"] = str(tmp_path)
    cfg["data"]["samples_per_client"] = 10
    cfg["training"]["rounds"] = 8
    cfg["training"]["local_epochs"] = 1
    summary = run_experiment(cfg)
    run = svc.load_run(summary["run"]["run_dir"])
    evo = viz.isolation_evolution(run)
    assert len(evo) == 8 and evo["posto"].is_monotonic_increasing
    full = evo[evo["posto"] == 5]
    if not full.empty:  # com posto completo a recuperação é exata
        assert full["erro_alvo"].iloc[-1] < 1e-8
    assert evo["erro_alvo"].iloc[0] > 0.1  # uma rodada só não isola
    plong = viz.participation_long(run)
    assert set(plong.columns) == {"rodada", "cliente", "peso"} and len(plong) == 8 * 5
    assert viz.target_delta(run).shape[0] > 784


def test_suite_helpers(tmp_path):
    d = tmp_path / "gi_dp"
    d.mkdir()
    rows = pd.DataFrame([{"condition": f"{f}_dp{s}", "seed": k, "analytic_ssim": s * k}
                         for f in ("ind_last", "agg_pairs20") for s in (0.0001, 0.01) for k in (1, 2)])
    rows.to_csv(d / "rows.csv", index=False)
    (tmp_path / "_arquivo").mkdir()
    assert viz.list_suites(tmp_path) == ["gi_dp"]
    data = viz.load_suite("gi_dp", tmp_path)
    assert "DP local" in data["description"] and not data["rows"].empty
    curves = viz.dp_curves(data["rows"], "analytic_ssim")
    assert set(curves["forma"]) == {"ind_last", "agg_pairs20"} and len(curves) == 4
    grid = viz.capacity_grid(pd.DataFrame([{"condition": "h10_n50", "m": 1.0}, {"condition": "h100_n1", "m": 2.0}]), "m")
    assert grid.to_dict("records") == [{"h": 10, "n": 50, "m": 1.0}, {"h": 100, "n": 1, "m": 2.0}]
    assert viz.capacity_grid(rows, "inexistente").empty


def test_survival_matrix(tmp_path):
    assert viz.survival_matrix(tmp_path).empty
    (tmp_path / "gi_regimes").mkdir()
    pd.DataFrame([
        {"condition": "ind_frozen", "seed": 1, "recovery_rel_l2_post": np.nan, "analytic_recovered_frac": 0.5},
        {"condition": "agg_full_negative", "seed": 1, "recovery_rel_l2_post": 0.9, "analytic_recovered_frac": 0.0},
    ]).to_csv(tmp_path / "gi_regimes" / "rows.csv", index=False)
    (tmp_path / "mia_regimes").mkdir()
    pd.DataFrame([
        {"condition": "ind_frozen", "seed": 1, "mia_auc": 0.75, "mia_auc_control": 0.45},
        {"condition": "agg_full_negative", "seed": 1, "mia_auc": 0.57, "mia_auc_control": 0.57},
    ]).to_csv(tmp_path / "mia_regimes" / "rows.csv", index=False)
    m = viz.survival_matrix(tmp_path)
    ref = m[m["regime"] == viz.SURVIVAL_LABELS["ind_frozen"]].set_index("medida")["valor"]
    assert ref["delta do alvo obtido"] == 1.0 and ref["amostras recuperadas"] == 0.5
    assert np.isclose(ref["pertencimento (AUC)"], 0.5)  # controle abaixo do acaso: piso 0,5
    neg = m[m["regime"] == viz.SURVIVAL_LABELS["agg_full_negative"]].set_index("medida")
    assert np.isclose(neg.loc["delta do alvo obtido", "valor"], 0.1)
    # acima do acaso, mas igual ao controle: nada atribuível ao cliente
    assert neg.loc["pertencimento (AUC)", "valor"] == 0.0
    assert "controle 0.57" in neg.loc["pertencimento (AUC)", "texto"]


def test_threat_model_dot_reflects_configuration():
    cfg = svc.load_preset("controlled_isolation_he")
    dot = viz.threat_model_dot(cfg)
    assert dot.startswith("digraph") and "cifra CKKS" in dot and "só o agregado" in dot
    ind = svc.apply_form(svc.load_preset("paper_replication"), {"defense": "none"})
    assert "cada delta G_i" in viz.threat_model_dot(ind)


def test_guide_sections(tmp_path):
    p = tmp_path / "g.md"
    p.write_text("# T\nintro\n## A\ntexto a\n```\n## não é seção\n```\n## B\ntexto b\n", encoding="utf-8")
    secs = viz.guide_sections(p)
    assert [t for t, _ in secs] == ["Abertura", "A", "B"]
    assert "não é seção" in secs[1][1]
