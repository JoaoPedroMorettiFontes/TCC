"""A inversão de gradientes dentro da plataforma: leituras, ao vivo, vitrine e formulário."""

import inspect

import numpy as np
import pandas as pd
import pytest
import torch

from apoio_testes import check_showcases, fake_vitrine_run, open_app, open_tab, tiny, widget
from experiments import catalog
from experiments.runner import run_with_live
from federated.state import clone_state, state_to_vector, vector_to_state
from models import make_model_fn
from plugins.gradient_inversion import analysis, interface
from plugins.gradient_inversion.update_matching import analytic_candidates, candidates_vs_truth, invert_update
from ui import diagnostics as dg
from ui import live
from ui import services as svc

# pré-treino pequeno (1 época, 16 neurônios), como em tests/test_lora.py
KW = {"hidden_dims": [16], "rank": 2, "pretrain_dataset": "fashion_mnist", "pretrain_epochs": 1}


def test_survival_matrix(tmp_path):
    assert analysis.survival_matrix(tmp_path).empty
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
    m = analysis.survival_matrix(tmp_path)
    ref = m[m["regime"] == analysis.SURVIVAL_LABELS["ind_frozen"]].set_index("medida")["valor"]
    assert ref["delta do alvo obtido"] == 1.0 and ref["amostras recuperadas"] == 0.5
    assert np.isclose(ref["pertencimento (AUC)"], 0.5)  # controle abaixo do acaso: piso 0,5
    neg = m[m["regime"] == analysis.SURVIVAL_LABELS["agg_full_negative"]].set_index("medida")
    assert np.isclose(neg.loc["delta do alvo obtido", "valor"], 0.1)
    # acima do acaso, mas igual ao controle: nada atribuível ao cliente
    assert neg.loc["pertencimento (AUC)", "valor"] == 0.0
    assert "controle 0.57" in neg.loc["pertencimento (AUC)", "texto"]


def test_per_sample_quality_counts_distinct_samples():
    truth = np.zeros((4, 784))
    truth[1, 0] = 1.0
    truth[3, 5] = 1.0
    # candidatos 0 e 2 apontam para a mesma amostra (zeros); vale o melhor
    mean, recovered, distinct = analysis.per_sample_quality(np.array([0.4, 0.9, 0.95, 0.2]), truth)
    assert distinct == 3 and recovered == 2
    assert abs(mean - (0.95 + 0.9 + 0.2) / 3) < 1e-9
    assert analysis.per_sample_quality(np.zeros(0), np.zeros((0, 784))) is None


def test_lora_analytic_recovers_single_sample(mnist_small):
    x, y = mnist_small
    f = make_model_fn("lora_mlp", seed=2, **KW)
    m = f()
    base = clone_state(m.state_dict())
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    for _ in range(5):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(m(x[3:4]), y[3:4]).backward()
        opt.step()
    delta = state_to_vector(m.state_dict()) - state_to_vector(base)
    cands, units, _ = analytic_candidates(vector_to_state(delta, base))
    assert len(units) == 2  # uma linha de dA por posto
    assert candidates_vs_truth(cands, x[3:4].numpy())["ssim"] > 0.99
    assert np.isclose(cands.max(), 1.0)


def test_gradient_inversion_on_cnn_live(tmp_path):
    cfg = tiny("gradient_inversion", rounds=2, freeze_after_round=1, samples_per_client=2, batch_size=2,
                model_name="cnn", channels=[4], attack="gradient_inversion",
                attack_params={"matching_params.iterations": 15})
    cfg["experiment"]["output_root"] = str(tmp_path)
    errors, warnings = svc.validate_config(cfg)
    assert errors == [] and any("analítico" in w for w in warnings)
    summary = run_with_live(cfg, tmp_path / "events.jsonl")
    att = summary["attack"]
    assert att["analytic_num_candidates"] == 0  # entrada convolucional: o método não se aplica
    assert np.isfinite(att["matching_ssim"]) and "mia_auc" in att
    state = live.load_state(tmp_path)
    assert state["analytic"]["alvo"]["count"] == 0
    assert state["matching"]["alvo"]["last"]["it"] == 15  # o último passo sempre é registrado
    assert {"alvo", "controle"} <= set(state["matching"]) and state["membership"]["control_auc"] is not None
    assert "filtros" in state["rounds"][-1]["view_desc"]


def test_reconstruction_no_better_than_blank_is_flagged():
    f = dg.facts_from_config(svc.load_preset("gradient_inversion"))
    found = interface.findings(f, {"attack": "gradient_inversion", "matching_ssim": 0.24, "blank_ssim": 0.247,
                                   "gain_matching_ssim": 0.01}, None, None)
    assert any("não supera a imagem em branco" in x.title for x in found)


def test_declared_matching_defaults_match_the_function():
    sig = inspect.signature(invert_update).parameters
    for p in catalog.attacks()["gradient_inversion"].params:
        if p.key.startswith("matching_params."):
            assert sig[p.key.split(".", 1)[1]].default == p.default, p.key


def test_form_fields_reach_the_config():
    base = svc.load_preset("gradient_inversion")
    gi = svc.apply_form(base, {"attack": "gradient_inversion", "attack_params": {
        "matching_params.opt_lr": 0.05, "matching_params.objective": "l2", "controls": False}})
    assert gi["attack"]["matching_params"]["opt_lr"] == 0.05 and gi["attack"]["matching_params"]["objective"] == "l2"
    assert gi["attack"]["controls"] is False


def test_showcases_render(results_dir):
    """Os cenários da extensão renderizam sem exceção e o botão leva à execução."""
    pytest.importorskip("streamlit")
    rng = np.random.default_rng(0)
    truth = rng.random((4, 784))
    gi = {"gi__truth": truth, "gi__analytic__cands": truth, "gi__analytic__best_truth": truth,
          "gi__analytic__cand_ssim": np.array([1.0, 0.9, 0.8, 0.3]),
          "gi__matching__recon": truth[::-1], "gi__matching__truth": truth[::-1],
          "gi__matching__pair_ssim": np.array([0.9, 0.7, 0.4, 0.2])}
    base_att = {"attack": "gradient_inversion", "num_samples": 4, "analytic_recovered_frac": 0.75,
                "analytic_ssim": 0.6, "matching_recovered_frac": 0.5, "matching_ssim": 0.5, "blank_ssim": 0.3}
    fake_vitrine_run(results_dir, "vitrine_gi_individual", base_att, gi)
    fake_vitrine_run(results_dir, "vitrine_gi_secure_agg", dict(base_att, recovery_rel_l2_post=1e-15), gi)
    fake_vitrine_run(results_dir, "vitrine_gi_dp", dict(base_att, analytic_recovered_frac=0.0), gi)
    imp = dict(gi, **{"gi__imprint__cands": truth, "gi__imprint__best_truth": truth,
                      "gi__imprint__cand_ssim": np.array([1.0, 1.0, 1.0, 0.5])})
    imprint = ["vitrine_gi_imprint", "vitrine_gi_imprint_fashion", "vitrine_gi_imprint_kmnist"]
    for name in imprint:
        fake_vitrine_run(results_dir, name,
                         dict(base_att, imprint_recovered_frac=1.0, imprint_ssim=0.9, model_manipulated="imprint",
                              imprint_bins=16), imp)
        fake_vitrine_run(results_dir, f"{name}_passivo", dict(base_att, analytic_recovered_frac=0.25), gi)
    fake_vitrine_run(results_dir, "vitrine_mia", dict(base_att, mia_auc=0.7, mia_auc_control=0.5, mia_advantage=0.4),
                      dict(gi, **{"mia__member_scores": rng.random(4) + 0.5, "mia__nonmember_scores": rng.random(4),
                                  "mia_control__member_scores": rng.random(4),
                                  "mia_control__nonmember_scores": rng.random(4)}))
    at = open_app(120)
    assert not at.exception, at.exception
    names = ["vitrine_gi_individual", "vitrine_gi_secure_agg", "vitrine_gi_dp", "vitrine_mia", *imprint]
    check_showcases(at, "vit_ext", names, {
        "vitrine_gi_individual": {"**Foto original do cliente**", "**Refeita pelo servidor**"},
        **{name: {"**Foto original do cliente**", "**Refeita pelo servidor desonesto**",
                  "**Refeita por um servidor honesto**"} for name in imprint}})
    # o botão do cenário seleciona a execução e muda para a aba Resultados
    at.radio(key="vit_ext").set_value("vitrine_gi_individual").run()
    at.button(key="vit::vitrine_gi_individual").click().run()
    assert not at.exception
    assert at.session_state["aba"] == "Resultados"
    assert at.selectbox(key="res_run").value.endswith("__vitrine_gi_individual__seed1")


def test_gradient_inversion_run_renders(results_dir):
    at = open_app(300)
    at.selectbox(key="preset").select("gradient_inversion").run()
    widget(at, "Rodadas").set_value(4)
    widget(at, "Congelar modelo global após a rodada (0 = não congela)").set_value(3)
    widget(at, "Amostras por cliente").set_value(2)
    widget(at, "Tamanho do lote").set_value(2)
    widget(at, "Iterações do casamento").set_value(20)
    at.button(key="run_btn").click().run()
    assert not at.exception
    # painel ao vivo do ataque (aberto pelo botão): casamento do alvo e do controle, pertencimento
    assert any(m.value.startswith("**Alvo**") for m in at.markdown)
    assert any(m.value.startswith("**Controle**") for m in at.markdown)
    assert any(m.label == "Pertencimento: AUC" for m in at.metric)
    assert any("Diagnóstico" in m.value for m in at.markdown)
    # aba Resultados: métricas por amostra, diagnóstico e trajetória do casamento
    open_tab(at, "Resultados")
    assert not at.exception
    labels = {m.label for m in at.metric}
    assert {"Analítico: amostras recuperadas", "Analítico: SSIM por amostra",
            "Analítico: SSIM médio dos candidatos"} <= labels
    assert any("Diagnóstico" in m.value for m in at.markdown)
    at.select_slider(key="gi_traj").set_value(0).run()
    assert not at.exception
