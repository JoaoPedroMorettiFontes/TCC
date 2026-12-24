"""Interface Streamlit de ponta a ponta com o harness AppTest (sem navegador)."""

import pytest

pytest.importorskip("streamlit")
from apoio_testes import check_showcases, fake_vitrine_run, open_app, open_tab, widget  # noqa: E402


TABS = ["Início", "Configurar e executar", "Ao vivo", "Resultados", "Explorar suites",
        "Comparar execuções", "Guia", "Referências"]


def test_app_renders_without_exceptions(results_dir):
    at = open_app()
    assert not at.exception
    assert len(at.tabs) == 8
    # a aba de configuração é sempre desenhada (o formulário não perde estado ao trocar de aba)
    assert at.button(key="run_btn").label == "Executar experimento" and not at.button(key="run_btn").disabled
    seen_info, seen_md = [], []
    for label in TABS:
        open_tab(at, label)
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
    at = open_tab(open_app(), "Guia")
    second = at.selectbox(key="guide_sec").options[1]
    at.selectbox(key="guide_sec").select(second).run()
    open_tab(at, "Início")  # a aba Guia deixa de ser desenhada nesta execução
    assert not at.exception
    assert not any(s.key == "guide_sec" for s in at.selectbox)
    open_tab(at, "Guia")
    assert at.selectbox(key="guide_sec").value == second


def test_core_showcases_render(results_dir):
    """A página inicial abre com o loss-based e o naive, cada um com os cenários e o gráfico dele: três no MNIST e
    um em cada outro conjunto, com as classes chamadas pelo nome."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    art = {f"{k}__{c}": rng.random(784) for c in (0, 1) for k in
           (f"{p}__{m}" for p in ("recon", "match", "control__recon") for m in ("loss", "naive"))}
    loss, naive = {"ssim": 0.3, "corr_class": 0.7}, {"ssim": 0.1, "corr_class": 0.3}
    entry = {"loss": loss, "naive": naive, "control": {"loss": loss, "naive": naive}}
    names = {a: [f"vitrine_{a}{s}" for s in ("", "_dp", "_secure_agg")] for a in ("loss_based", "naive")}
    for (attack, runs), key, corr in zip(names.items(), ("loss", "naive"), (0.7, 0.3)):
        only = {k: v for k, v in entry.items() if k == key} | {"control": {key: entry[key]}}
        att = {"attack": attack, f"mean_ssim_{key}": 0.3, f"mean_ssim_{key}_control": 0.3, f"gain_ssim_{key}": 0.0,
               "mean_ssim_blank": 0.3, "per_class": {"0": only, "1": only}}
        att |= {f"mean_{k}_{key}{tag}": v for tag in ("", "_control") for k, v in (("corr_class", corr), ("class_hit", 1.0))}
        for name, regime in zip(runs, ("individual", "individual", "global")):
            fake_vitrine_run(results_dir, name, dict(att, regime=regime), {k: v for k, v in art.items() if f"__{key}__" in k})
        for tag, dataset in (("fashion", "fashion_mnist"), ("kmnist", "kmnist")):
            runs.append(f"vitrine_{attack}_{tag}")
            fake_vitrine_run(results_dir, runs[-1], dict(att, regime="individual"),
                             {k: v for k, v in art.items() if f"__{key}__" in k},
                             config_extra={"data": {"dataset": dataset, "num_clients": 5, "samples_per_client": 4}})
    d = results_dir / "suites" / "replication_check"
    d.mkdir()
    pd.DataFrame([{"condition": f"dp{s:.2f}", "seed": k, "mean_ssim_loss": 0.3 - s, "mean_ssim_naive": 0.1,
                   "mean_corr_class_loss": 0.7 - s, "mean_corr_class_naive": 0.3,
                   "target_client_accuracy": 0.9, "final_accuracy": 0.8, "mean_ssim_blank": 0.32}
                  for s in (0.0, 0.02, 0.05) for k in (1, 2)]).to_csv(d / "rows.csv", index=False)
    at = open_app(120)
    assert not at.exception, at.exception
    heads = [s.value for s in at.subheader if s.value.startswith("Inversão de modelo")]
    assert at.subheader[0].value == heads[0] and heads == ["Inversão de modelo loss-based", "Inversão de modelo naive"]
    for attack in ("loss-based", "naive"):
        assert any(f"Quanto ruído protege do {attack}" in m.value for m in at.markdown)
    for attack, runs in names.items():
        check_showcases(at, f"vit_{attack}", runs, {
            runs[0]: {"**Foto do cliente mais parecida**", "**Desenhada pelo modelo do cliente**",
                      "**Desenhada pelo modelo global**"},
            runs[1]: {"**Sem ruído**", "**Com ruído**"}, runs[2]: {"**Modelo global treinado**", "**Modelo inicial**"},
            **{r: {"**Desenhada pelo modelo do cliente**", "**Desenhada pelo modelo global**"} for r in runs[3:]}})
    for reading in ("0.70 (2 de 2 classes certas)", "0.30 (2 de 2 classes certas)"):  # cada seção com os números dela
        assert sum(reading in m.value for m in at.markdown) == 1
    for attack in names:  # nos cenários do MNIST, o texto fala em dígitos
        at.radio(key=f"vit_{attack}").set_value(f"vitrine_{attack}_secure_agg").run()
    for reading in ("0.70 (2 de 2 dígitos certos)", "0.30 (2 de 2 dígitos certos)"):
        assert sum(reading in m.value for m in at.markdown) == 1
    # o cenário escolhido sobrevive a uma ida a outra aba
    open_tab(at, "Guia")
    open_tab(at, "Início")
    assert at.radio(key="vit_naive").value == "vitrine_naive_secure_agg"
    at.button(key="vit::vitrine_naive_secure_agg").click().run()
    assert at.session_state["aba"] == "Resultados" and not at.exception
    assert at.selectbox(key="res_run").value.endswith("__vitrine_naive_secure_agg__seed1")
    assert [s.value for s in at.subheader if s.value.startswith("Inversão")] == ["Inversão de modelo naive"]


def test_run_with_both_attacks_shows_one_section_each(results_dir):
    """Execução das suítes (os dois ataques no mesmo modelo): uma seção por ataque, sem misturar medidas."""
    import numpy as np

    rng = np.random.default_rng(0)
    art = {f"{p}__{m}__{c}": rng.random(784) for c in (0, 1) for p in ("recon", "match", "control__recon")
           for m in ("loss", "naive")}
    vals = {"loss": {"ssim": 0.3, "corr_class": 0.7}, "naive": {"ssim": 0.1, "corr_class": 0.2}}
    att = {"attack": "model_inversion", "regime": "individual", "mean_ssim_blank": 0.3,
           "per_class": {c: {**vals, "control": vals} for c in ("0", "1")}}
    att |= {f"mean_{k}_{m}{tag}": v for m in vals for k, v in vals[m].items() for tag in ("", "_control")}
    att |= {f"gain_ssim_{m}": 0.0 for m in vals}
    fake_vitrine_run(results_dir, "par", att, art)
    at = open_tab(open_app(), "Resultados")
    assert not at.exception, at.exception
    assert [s.value for s in at.subheader if s.value.startswith("Inversão")] == \
        ["Inversão de modelo loss-based", "Inversão de modelo naive"]
    assert [m.value for m in at.metric if m.label == "Correlação com a classe"] == ["0.70", "0.20"]


def test_component_can_be_turned_off_and_on(results_dir, tmp_path, monkeypatch):
    """Desligar um ataque na tela o tira dos seletores e tira os cenários que o usam."""
    from experiments import catalog

    monkeypatch.setenv("TCC_DESATIVADOS", str(tmp_path / "off.yaml"))
    at = open_app()
    assert "vitrine_naive" in at.selectbox(key="preset").options
    at.checkbox(key="on::attack::naive").uncheck().run()
    assert not at.exception and "naive" not in catalog.attacks() and "loss_based" in catalog.attacks()
    assert "vitrine_naive" not in at.selectbox(key="preset").options
    assert {"controlled_baseline", "vitrine_loss_based"} <= set(at.selectbox(key="preset").options)
    at.checkbox(key="on::attack::naive").check().run()
    assert not at.exception and "vitrine_naive" in at.selectbox(key="preset").options


def test_suite_explorer_with_fake_suite(results_dir):
    import pandas as pd

    d = results_dir / "suites" / "gi_capacity"
    d.mkdir()
    rows = [{"condition": f"h{h}_n{n}", "seed": s, "analytic_ssim": 0.1 * s + h / 1000 + n / 100}
            for h in (10, 100) for n in (1, 50) for s in (1, 2, 3)]
    pd.DataFrame(rows).to_csv(d / "rows.csv", index=False)
    at = open_tab(open_app(), "Explorar suites")
    assert not at.exception
    assert at.selectbox(key="suite_name").value == "gi_capacity"
    assert any("Mapa de capacidade" in m.value for m in at.markdown)


def test_invalid_configuration_disables_run(results_dir):
    at = open_app()
    widget(at, "Seleção de participantes").set_value("random")
    at.run()
    widget(at, "Clientes por rodada").set_value(40)
    at.run()
    assert any("subset_size" in e.value for e in at.error)
    assert at.button(key="run_btn").disabled


def test_model_choice_changes_fields_and_validates(results_dir):
    at = open_app()
    widget(at, "Arquitetura").set_value("cnn").run()
    assert not at.exception
    assert widget(at, "Canais das convoluções").value == "8, 16"
    assert any("11.274 parâmetros" in c.value for c in at.caption)
    widget(at, "Canais das convoluções").set_value("8, x").run()
    assert any("Canais das convoluções" in e.value for e in at.error)
    assert at.button(key="run_btn").disabled
    widget(at, "Arquitetura").set_value("mlp").run()
    widget(at, "Camadas ocultas (neurônios por camada)").set_value("256, 128").run()
    assert any("MLP 784-256-128-10" in c.value for c in at.caption)


def test_every_preset_renders(results_dir):
    from ui import services as svc

    for name in svc.list_presets():
        at = open_app()
        at.selectbox(key="preset").select(name).run()
        assert not at.exception, name


def test_run_experiment_from_ui_and_inspect_results(results_dir):
    at = open_app(180)
    at.selectbox(key="preset").select("vitrine_loss_based").run()
    widget(at, "Rodadas").set_value(3)
    widget(at, "Amostras por cliente").set_value(10)
    widget(at, "Épocas locais").set_value(1)
    widget(at, "Classes-alvo (vazio = todas)").set_value([0, 1])
    widget(at, "Iterações").set_value(20)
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
    # a aba Resultados passa a listar a execução e mostra as medidas da inversão
    open_tab(at, "Resultados")
    assert not at.exception
    assert any(m.label == "SSIM, controle" for m in at.metric)
    assert any("Diagnóstico" in m.value for m in at.markdown)
    # comparar execuções com uma escolhida: a curva usa a coluna "execução"
    open_tab(at, "Comparar execuções")
    at.multiselect(key="cmp_runs").select(at.multiselect(key="cmp_runs").options[0]).run()
    assert not at.exception


