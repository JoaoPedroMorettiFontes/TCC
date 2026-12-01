"""Interface Streamlit de ponta a ponta com o harness AppTest (sem navegador)."""

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from pathlib import Path  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "ui" / "app.py")


@pytest.fixture
def results_dir(tmp_path, monkeypatch):
    from ui import services as svc
    from ui import viz

    monkeypatch.setenv("TCC_RESULTS_DIR", str(tmp_path))
    monkeypatch.setenv("TCC_UI_INLINE", "1")  # executa no próprio processo (sem subprocesso)
    monkeypatch.setattr(svc, "RESULTS_DIR", tmp_path)  # constante já avaliada no import
    monkeypatch.setattr(svc, "FROZEN_RUNS_DIR", tmp_path / "sem_copia_versionada")
    suites = tmp_path / "suites"
    suites.mkdir()
    monkeypatch.setattr(viz, "SUITES_DIR", suites)
    return tmp_path


def _widget(at, label):
    for kind in ("number_input", "selectbox", "text_input", "checkbox", "multiselect"):
        for w in getattr(at, kind):
            if w.label == label:
                return w
    raise AssertionError(f"widget não encontrado: {label}")


TABS = ["Início", "Configurar e executar", "Ao vivo", "Resultados", "Explorar suites",
        "Comparar execuções", "Guia", "Referências"]


def _open_tab(at, label):
    """Só a aba aberta é desenhada: escolhe a aba (como um clique) e reexecuta."""
    at.session_state["aba"] = label
    return at.run()


def test_app_renders_without_exceptions(results_dir):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert len(at.tabs) == 8
    # a aba de configuração é sempre desenhada (o formulário não perde estado ao trocar de aba)
    assert at.button(key="run_btn").label == "Executar experimento" and not at.button(key="run_btn").disabled
    seen_info, seen_md = [], []
    for label in TABS:
        _open_tab(at, label)
        assert not at.exception, label
        assert at.button(key="run_btn")  # sempre presente
        seen_info += [i.value for i in at.info]
        seen_md += [m.value for m in at.markdown]
    assert any("Nenhuma execução registrada" in v for v in seen_info)
    assert any("Nenhuma execução acompanhada" in v for v in seen_info)
    assert any("Nenhuma suite" in v for v in seen_info)
    # as abas Guia e Referências leem os documentos de docs/ (caminhos em ASCII)
    assert any("# Referências do TCC" in v for v in seen_md)
    assert not any("ainda não existe" in v for v in seen_md)


def test_closed_tabs_keep_their_selection(results_dir):
    """Uma aba fechada não é desenhada, mas o que foi escolhido nela continua escolhido."""
    at = _open_tab(AppTest.from_file(APP, default_timeout=60).run(), "Guia")
    second = at.selectbox(key="guide_sec").options[1]
    at.selectbox(key="guide_sec").select(second).run()
    _open_tab(at, "Início")  # a aba Guia deixa de ser desenhada nesta execução
    assert not at.exception
    assert not any(s.key == "guide_sec" for s in at.selectbox)
    _open_tab(at, "Guia")
    assert at.selectbox(key="guide_sec").value == second


def _fake_vitrine_run(root, name, attack, artifacts, accuracy=0.8, config_extra=None):
    """Execução mínima no formato do RunRegistry, com os artefatos que a vitrine lê."""
    import json

    import numpy as np
    import yaml

    d = root / f"20261122_000000__{name}__seed1"
    d.mkdir(parents=True)
    cfg = {"experiment": {"name": name}, "data": {"num_clients": 5, "samples_per_client": 4},
           "model": {"name": "mlp", "hidden_dims": [16]}, **(config_extra or {})}
    summary = {"run": {"name": name, "seed": 1, "rounds": 2, "wall_time_s": 1.0, "run_dir": str(d)},
               "final": {"accuracy": accuracy}, "defense": {"name": "none"}, "attack": attack}
    (d / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (d / "attack_results.json").write_text(json.dumps(attack), encoding="utf-8")
    (d / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (d / "rounds.csv").write_text("round,test_accuracy,test_loss\n0,0.5,1.0\n1,0.8,0.6\n", encoding="utf-8")
    np.savez(d / "attack_artifacts.npz", **{k: np.asarray(v, np.float32) for k, v in artifacts.items()})


def test_vitrine_cards_render(results_dir):
    """Os sete cartões da vitrine (com a referência passiva do imprint) renderizam sem exceção."""
    import numpy as np

    rng = np.random.default_rng(0)
    truth = rng.random((4, 784))
    gi = {"gi__truth": truth, "gi__analytic__cands": truth, "gi__analytic__best_truth": truth,
          "gi__analytic__cand_ssim": np.array([1.0, 0.9, 0.8, 0.3]),
          "gi__matching__recon": truth[::-1], "gi__matching__truth": truth[::-1],
          "gi__matching__pair_ssim": np.array([0.9, 0.7, 0.4, 0.2])}
    base_att = {"attack": "gradient_inversion", "num_samples": 4, "analytic_recovered_frac": 0.75,
                "analytic_ssim": 0.6, "matching_recovered_frac": 0.5, "matching_ssim": 0.5, "blank_ssim": 0.3}
    _fake_vitrine_run(results_dir, "vitrine_gi_individual", base_att, gi)
    _fake_vitrine_run(results_dir, "vitrine_gi_secure_agg", dict(base_att, recovery_rel_l2_post=1e-15), gi)
    _fake_vitrine_run(results_dir, "vitrine_gi_dp", dict(base_att, analytic_recovered_frac=0.0), gi)
    imp = dict(gi, **{"gi__imprint__cands": truth, "gi__imprint__best_truth": truth,
                      "gi__imprint__cand_ssim": np.array([1.0, 1.0, 1.0, 0.5])})
    _fake_vitrine_run(results_dir, "vitrine_gi_imprint",
                      dict(base_att, imprint_recovered_frac=1.0, imprint_ssim=0.9, model_manipulated="imprint",
                           imprint_bins=16), imp)
    _fake_vitrine_run(results_dir, "vitrine_gi_imprint_passivo", dict(base_att, analytic_recovered_frac=0.25), gi)
    _fake_vitrine_run(results_dir, "vitrine_mia", dict(base_att, mia_auc=0.7, mia_auc_control=0.5, mia_advantage=0.4),
                      dict(gi, **{"mia__member_scores": rng.random(4) + 0.5, "mia__nonmember_scores": rng.random(4),
                                  "mia_control__member_scores": rng.random(4),
                                  "mia_control__nonmember_scores": rng.random(4)}))
    _fake_vitrine_run(results_dir, "vitrine_isolation", {"attack": "contribution_isolation", "P_rank": 5,
                                                          "num_clients_observed": 5, "mean_rel_l2_post": 2e-14}, {})
    mi_art = {f"{k}__{c}": rng.random(784) for c in (0, 1) for k in
              ("recon__loss", "match__loss", "control__recon__loss", "recon__naive", "control__recon__naive")}
    _fake_vitrine_run(results_dir, "vitrine_model_inversion",
                      {"attack": "model_inversion", "mean_ssim_loss": 0.3, "mean_ssim_loss_control": 0.3,
                       "gain_ssim_loss": 0.0, "per_class": {"0": {}, "1": {}}}, mi_art)
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, at.exception
    # um cenário por vez, escolhido no seletor; cada um tem título, resultado e linhas nomeadas
    options = at.radio(key="vit_sel").options
    assert len(options) == 7
    row_names = {
        "vitrine_gi_individual": {"**Foto original do cliente**", "**Refeita pelo servidor**"},
        "vitrine_gi_imprint": {"**Foto original do cliente**", "**Refeita pelo servidor desonesto**",
                               "**Refeita por um servidor honesto**"},
        "vitrine_model_inversion": {"**Foto do cliente mais parecida**",
                                    "**Loss-based: desenhada pelo modelo do cliente**",
                                    "**Loss-based: desenhada pelo modelo global**",
                                    "**Naive: desenhada pelo modelo do cliente**",
                                    "**Naive: desenhada pelo modelo global**"},
    }
    for name in [n for n in ("vitrine_gi_individual", "vitrine_gi_secure_agg", "vitrine_gi_dp",
                             "vitrine_isolation", "vitrine_mia", "vitrine_gi_imprint",
                             "vitrine_model_inversion")]:
        at.radio(key="vit_sel").set_value(name).run()
        assert not at.exception, name
        texts = {m.value for m in at.markdown}
        assert any(t.startswith("**Resultado:**") for t in texts), name
        assert row_names.get(name, set()) <= texts, (name, texts)
    # o cenário escolhido sobrevive a uma ida a outra aba
    _open_tab(at, "Guia")
    _open_tab(at, "Início")
    assert at.radio(key="vit_sel").value == "vitrine_model_inversion"
    # o botão do cenário seleciona a execução e muda para a aba Resultados
    at.radio(key="vit_sel").set_value("vitrine_gi_individual").run()
    at.button(key="vit::vitrine_gi_individual").click().run()
    assert not at.exception
    assert at.session_state["aba"] == "Resultados"
    assert at.selectbox(key="res_run").value.endswith("__vitrine_gi_individual__seed1")


def test_suite_explorer_with_fake_suite(results_dir):
    import pandas as pd

    d = results_dir / "suites" / "gi_capacity"
    d.mkdir()
    rows = [{"condition": f"h{h}_n{n}", "seed": s, "analytic_ssim": 0.1 * s + h / 1000 + n / 100}
            for h in (10, 100) for n in (1, 50) for s in (1, 2, 3)]
    pd.DataFrame(rows).to_csv(d / "rows.csv", index=False)
    at = _open_tab(AppTest.from_file(APP, default_timeout=60).run(), "Explorar suites")
    assert not at.exception
    assert at.selectbox(key="suite_name").value == "gi_capacity"
    assert any("Mapa de capacidade" in m.value for m in at.markdown)


def test_invalid_configuration_disables_run(results_dir):
    at = AppTest.from_file(APP, default_timeout=60).run()
    _widget(at, "Seleção de participantes").set_value("random")
    _widget(at, "Tamanho do subconjunto (random/rotation)").set_value(40)
    at.run()
    assert any("subset_size" in e.value for e in at.error)
    assert at.button(key="run_btn").disabled


def test_model_choice_changes_fields_and_validates(results_dir):
    at = AppTest.from_file(APP, default_timeout=60).run()
    _widget(at, "Arquitetura").set_value("cnn").run()
    assert not at.exception
    assert _widget(at, "Canais das convoluções").value == "8, 16"
    assert any("11.274 parâmetros" in c.value for c in at.caption)
    _widget(at, "Canais das convoluções").set_value("8, x").run()
    assert any("Canais das convoluções" in e.value for e in at.error)
    assert at.button(key="run_btn").disabled
    _widget(at, "Arquitetura").set_value("mlp").run()
    _widget(at, "Camadas ocultas (neurônios por camada)").set_value("256, 128").run()
    assert any("MLP 784-256-128-10" in c.value for c in at.caption)


def test_every_preset_renders(results_dir):
    from ui import services as svc

    for name in svc.list_presets():
        at = AppTest.from_file(APP, default_timeout=60)
        at.run()
        at.selectbox(key="preset").select(name).run()
        assert not at.exception, name


def test_run_experiment_from_ui_and_inspect_results(results_dir):
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.selectbox(key="preset").select("controlled_isolation_random").run()
    _widget(at, "Rodadas").set_value(3)
    _widget(at, "Amostras por cliente").set_value(10)
    _widget(at, "Épocas locais").set_value(1)
    at.button(key="run_btn").click().run()
    assert not at.exception
    assert any("Concluído" in s.value for s in at.success)
    assert at.session_state["aba"] == "Ao vivo"  # o botão leva direto ao acompanhamento
    assert len(list(results_dir.glob("*__seed*/summary.json"))) == 1
    # a aba Ao vivo (aberta pelo botão) reabre a execução a partir dos eventos gravados
    assert len(list((results_dir / "_live").glob("*/events.jsonl"))) == 1
    assert any("Treinamento federado" in m.value for m in at.markdown)
    assert any("Concluída" in s.value for s in at.success)
    assert any(m.label == "Acurácia do modelo global" for m in at.metric)
    # a aba Resultados passa a listar a execução e mostra métricas do isolamento
    _open_tab(at, "Resultados")
    assert not at.exception
    assert any(m.label == "Posto de P" for m in at.metric)
    assert any("Laboratório do isolamento" in m.value for m in at.markdown)
    # comparar execuções com uma escolhida: a curva usa a coluna "execução"
    _open_tab(at, "Comparar execuções")
    at.multiselect(key="cmp_runs").select(at.multiselect(key="cmp_runs").options[0]).run()
    assert not at.exception


def test_gradient_inversion_run_renders(results_dir):
    at = AppTest.from_file(APP, default_timeout=300).run()
    at.selectbox(key="preset").select("gradient_inversion").run()
    _widget(at, "Rodadas").set_value(4)
    _widget(at, "Congelar modelo global após a rodada (0 = não congela)").set_value(3)
    _widget(at, "Amostras por cliente").set_value(2)
    _widget(at, "Tamanho do lote").set_value(2)
    _widget(at, "Iterações do casamento").set_value(20)
    at.button(key="run_btn").click().run()
    assert not at.exception
    # painel ao vivo do ataque (aberto pelo botão): casamento do alvo e do controle, pertencimento
    assert any(m.value.startswith("**Alvo**") for m in at.markdown)
    assert any(m.value.startswith("**Controle**") for m in at.markdown)
    assert any(m.label == "Pertencimento: AUC" for m in at.metric)
    assert any("Diagnóstico" in m.value for m in at.markdown)
    # aba Resultados: métricas por amostra, diagnóstico e trajetória do casamento
    _open_tab(at, "Resultados")
    assert not at.exception
    labels = {m.label for m in at.metric}
    assert {"Analítico: amostras recuperadas", "Analítico: SSIM por amostra",
            "Analítico: SSIM médio dos candidatos"} <= labels
    assert any("Diagnóstico" in m.value for m in at.markdown)
    at.select_slider(key="gi_traj").set_value(0).run()
    assert not at.exception
