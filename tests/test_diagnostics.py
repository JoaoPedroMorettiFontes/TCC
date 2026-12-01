"""Diagnóstico automático, codificação de quadros com sinal e progresso da fila de suites."""

import base64
import math

import numpy as np
import pandas as pd

from experiments import progress
from ui import diagnostics as dg
from ui import live, services as svc, viz


def _rounds(acc, loss):
    return pd.DataFrame({"round": range(len(acc)), "test_accuracy": acc, "test_loss": loss})


def _titles(found):
    return [f.title for f in found]


def test_facts_steps_and_divergence_risk():
    cfg = svc.load_preset("controlled_isolation_random")
    cfg = svc.apply_form(cfg, {"batch_size": 1, "lr": 0.25, "local_epochs": 10, "samples_per_client": 50})
    f = dg.facts_from_config(cfg)
    assert dg.steps_per_round(f) == 500
    assert "lote 1" in dg.divergence_risk(f)
    _, warnings = svc.validate_config(cfg)
    assert any("divergir" in w for w in warnings)
    f16 = dict(f, batch_size=16)
    assert dg.steps_per_round(f16) == 40 and dg.divergence_risk(f16) is None
    assert "500 passos" in svc.config_summary(cfg)


def test_network_did_not_learn_is_flagged_with_the_cause():
    f = dg.facts_from_config(svc.apply_form(svc.load_preset("controlled_isolation_random"),
                                            {"keep_global_fixed": False, "batch_size": 1, "lr": 0.25}))
    n = 100
    rng = np.random.default_rng(0)
    found = dg.training_findings(f, _rounds(0.1 + 0.005 * rng.standard_normal(n), np.full(n, math.log(10))))
    top = found[0]
    assert top.level == "erro" and top.title == "A rede não aprendeu"
    assert "ln(10)" in top.text and "lote 1" in top.text
    # ao vivo, nas primeiras rodadas, não há veredito prematuro
    assert not dg.training_findings(f, _rounds([0.1] * 6, [2.3] * 6), live=True)


def test_fixed_model_nan_loss_and_healthy_training():
    base = svc.load_preset("controlled_isolation_random")  # keep_global_fixed: true
    f = dg.facts_from_config(base)
    found = dg.training_findings(f, _rounds([0.11] * 12, [2.31] * 12))
    assert found[0].level == "info" and "fixo" in found[0].title
    g = dg.facts_from_config(svc.apply_form(base, {"keep_global_fixed": False}))
    nan = dg.training_findings(g, _rounds([0.5, 0.1, 0.1], [1.0, float("nan"), float("inf")]))
    assert nan[0].level == "erro" and "divergiu" in nan[0].title
    ok = dg.training_findings(g, _rounds(np.linspace(0.2, 0.85, 20), np.linspace(2.2, 0.5, 20)))
    assert ok[0].level == "ok" and ok[0].title == "A rede aprendeu"


def test_isolation_condition_and_outcome():
    agg = svc.apply_form(svc.load_preset("controlled_isolation_random"),
                         {"keep_global_fixed": False, "attack": "model_inversion", "observation": "aggregate"})
    f = dg.facts_from_config(agg)
    found = dg.condition_findings(f, {"attack": "model_inversion", "regime": "aggregate",
                                      "recovery_rel_l2_post": 0.69})
    assert found[0].level == "erro" and found[0].title.startswith("Condição 1")
    assert "0.69" in found[0].text
    frozen = dg.facts_from_config(svc.apply_form(agg, {"freeze_after_round": 30}))
    ok = dg.condition_findings(frozen, {"attack": "contribution_isolation", "mean_rel_l2_post": 2e-14,
                                        "P_rank": 5, "num_clients_observed": 5})
    assert any(x.level == "ok" and x.title == "Isolamento exato" for x in ok)
    blank = dg.outcome_findings(f, {"attack": "model_inversion", "mean_ssim_loss": 0.3114,
                                    "mean_ssim_blank": 0.3114, "gain_ssim_loss": 0.0})
    assert "imagem em branco" in blank[0].title
    gi = dg.outcome_findings(f, {"attack": "gradient_inversion", "matching_ssim": 0.24, "blank_ssim": 0.247,
                                 "gain_matching_ssim": 0.01})
    assert any("não supera a imagem em branco" in t for t in _titles(gi))


def test_per_sample_quality_counts_distinct_samples():
    truth = np.zeros((4, 784))
    truth[1, 0] = 1.0
    truth[3, 5] = 1.0
    # candidatos 0 e 2 apontam para a mesma amostra (zeros); vale o melhor
    mean, recovered, distinct = dg.per_sample_quality(np.array([0.4, 0.9, 0.95, 0.2]), truth)
    assert distinct == 3 and recovered == 2
    assert abs(mean - (0.95 + 0.9 + 0.2) / 3) < 1e-9
    assert dg.per_sample_quality(np.zeros(0), np.zeros((0, 784))) is None


def test_signed_encoding_keeps_zero_and_marks_null_views():
    rows = np.zeros((3, 784))
    rows[1, :10] = np.linspace(-2, 3, 10)
    rows[2, 0] = np.nan  # não finito vira zero
    enc = progress.encode_images(rows, signed=True, shape=(28, 28))
    dec = progress.decode_images(enc)
    assert np.all(dec[0] == 0.0) and np.all(dec[2] == 0.0)
    assert abs(dec[1].max() - 1.0) < 1e-9 and enc["scale"][0] == 0.0
    assert live.null_views({"view": enc}) == [0, 2]
    # evento antigo: zero gravado como 128 (decodifica +1/255) também é reconhecido como nulo
    old = {"shape": [28, 28], "k": 1, "signed": True, "scale": [1.0],
           "b64": base64.b64encode(np.full(784, 128, np.uint8).tobytes()).decode("ascii")}
    assert live.null_views({"view": old}) == [0]
    assert np.all(live.view_images({"view": old}) == 0.0)
    # quadro nulo fica branco no mapa divergente
    assert np.all(viz.signed_rgb(np.zeros((28, 28))) == viz.signed_rgb(np.zeros((28, 28)))[0, 0])


def test_queue_status_reads_progress(tmp_path):
    d = tmp_path / "gi_regimes"
    d.mkdir()
    (d / "rows.jsonl").write_text('{"a": 1}\n{"a": 2}\n\n', encoding="utf-8")
    (tmp_path / "_queue.log").write_text("2026-11-22 14:32:50 início gi_regimes (tentativa 1)\n", encoding="utf-8")
    st = viz.queue_status(tmp_path)
    assert st == [{"suite": "gi_regimes", "feitas": 2, "previstas": viz.suite_expected_runs("gi_regimes")}]
    assert st[0]["previstas"] == 250
    assert viz.queue_log_tail(tmp_path)[-1].endswith("(tentativa 1)")
