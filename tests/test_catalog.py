"""Catálogo de componentes: registro, extensões em plugins/ e no YAML, padrões declarados."""

import inspect
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import yaml

from experiments import catalog
from experiments.runner import run_experiment
from ui import services as svc

PLUGIN = textwrap.dedent('''
    import numpy as np
    from attacks.base import Attack
    from defenses.base import ClientDefense
    from experiments.catalog import Param, register_attack, register_defense


    class Contador(Attack):
        name = "teste_contador"

        def __init__(self, escala):
            self.escala = escala
            self.rodadas = 0

        def prepare(self, run):
            self.n_reais = len(run.client_data[0][1])

        def observe(self, obs):
            self.rodadas += 1

        def finalize(self, gt):
            self.artifacts = {"vetor": np.arange(3, dtype=np.int64)}
            return {"attack": self.name, "rodadas": self.rodadas * self.escala, "n_reais": self.n_reais}


    class Dobra(ClientDefense):
        name = "teste_dobra"

        def transform(self, vector, client_id, round_idx):
            return np.asarray(vector) * 2.0, {}


    @register_attack("teste_contador", label="Contador", description="conta rodadas",
                     params=(Param("escala", "Escala", "int", 1, min=1),), uses_target=False)
    def _a(cfg, ctx):
        return Contador(cfg.get("escala", 1))


    @register_defense("teste_dobra", label="Dobra", description="dobra o delta")
    def _d(cfg, ctx):
        return Dobra()
''')


@pytest.fixture
def plugin_file(tmp_path):
    path = tmp_path / "meu_plugin.py"
    path.write_text(PLUGIN, encoding="utf-8")
    yield path
    catalog.unregister("attack", "teste_contador")
    catalog.unregister("defense", "teste_dobra")
    catalog._LOADED_PLUGINS[:] = [r for r in catalog._LOADED_PLUGINS if r != str(path)]


def test_core_and_extensions_are_told_apart():
    """Núcleo: loss-based, naive e as três defesas. Todo o resto vem de plugins/, e vem depois."""
    assert not catalog.PLUGIN_ERRORS, catalog.PLUGIN_ERRORS
    assert [n for n, c in catalog.attacks().items() if c.is_core] == ["loss_based", "naive"]
    assert [n for n, c in catalog.defenses().items() if c.is_core] == ["dp_local", "secure_agg", "he_ckks"]
    for comps in (catalog.attacks(), catalog.defenses()):
        flags = [c.is_core for c in comps.values()]
        assert flags == sorted(flags, reverse=True)
        assert all(c.origin.startswith("extensão (plugins/") for c in comps.values() if not c.is_core)


def test_plugin_from_yaml_runs_end_to_end(plugin_file, tmp_path):
    cfg = yaml.safe_load(catalog.find_file("controlled_baseline").read_text(encoding="utf-8"))
    cfg["experiment"]["output_root"] = str(tmp_path / "res")
    cfg["training"]["rounds"] = 3
    cfg["plugins"] = [str(plugin_file)]
    cfg["attack"] = {"name": "teste_contador", "escala": 10}
    cfg["defense"] = {"name": "teste_dobra"}
    summary = run_experiment(cfg)
    assert summary["attack"] == {"attack": "teste_contador", "rodadas": 30,
                                 "n_reais": cfg["data"]["samples_per_client"]}
    # aparece na interface como qualquer outro componente
    assert "teste_contador" in svc.attack_names() and "teste_dobra" in svc.defense_names()
    errors, _ = svc.validate_config(cfg)
    assert errors == []
    out = svc.apply_form(cfg, {"attack": "teste_contador", "attack_params": {"escala": 3}})
    assert out["attack"] == {"name": "teste_contador", "escala": 3}


def test_name_collision_needs_replace(plugin_file):
    catalog.load_plugin(str(plugin_file))
    with pytest.raises(ValueError, match="já existe"):
        catalog.register_attack("teste_contador", label="x", description="x")(lambda c, ctx: None)
    catalog.register_attack("teste_contador", label="novo", description="x", replace=True)(lambda c, ctx: None)
    assert catalog.attacks()["teste_contador"].label == "novo"


def test_unknown_component_is_reported():
    with pytest.raises(ValueError, match="registrados"):
        catalog.get("attack", "nao_existe")
    errors, _ = catalog.validate({"data": {"num_clients": 3}, "attack": {"name": "nao_existe"}})
    assert errors and "desconhecido" in errors[0]


def test_declared_defaults_match_the_code():
    """O padrão de cada parâmetro declarado é o valor que o código usa quando a chave falta.

    Vale para todos os ataques e defesas instalados: monta cada um com o bloco vazio e com os
    padrões declarados e compara os atributos simples dos dois objetos."""
    ctx = catalog.BuildContext(seed=0, model_fn=lambda: None)
    simple = (int, float, str, bool, tuple, list, dict, type(None))

    def attrs(obj):
        obj = getattr(obj, "client", None) or obj
        return {k: v for k, v in vars(obj).items() if isinstance(v, simple)}

    for comps in (catalog.attacks(), catalog.defenses()):
        for name, comp in comps.items():
            empty, declared = attrs(comp.build({"name": name}, ctx)), attrs(comp.build({"name": name, **comp.defaults()}, ctx))
            nested = {k for k in empty if isinstance(empty[k], dict)}  # opções repassadas a uma função interna
            assert {k: v for k, v in empty.items() if k not in nested} == \
                {k: v for k, v in declared.items() if k not in nested}, name


def test_declared_inversion_defaults_match_the_functions():
    """Opções de cada ataque de inversão contra a assinatura da função que as recebe."""
    from attacks.model_inversion import invert_loss_based, invert_naive

    fns = {"loss_params": inspect.signature(invert_loss_based).parameters,
           "naive_params": inspect.signature(invert_naive).parameters}
    alone = {"loss_based": "loss_params", "naive": "naive_params"}
    common = {"target_client", "target_classes", "regime", "controls", "methods"}
    checked = 0
    for name in (*alone, "model_inversion"):
        for p in catalog.find("attack", name).params:
            if p.key not in common:
                group, _, key = p.key.partition(".") if name == "model_inversion" else (alone[name], "", p.key)
                assert fns[group][key].default == p.default, (name, p.key)
                checked += 1
    assert checked == 3 + 5 + 3


def test_component_block_keeps_hidden_keys_and_resets_on_switch():
    he = {"name": "he_ckks", "he": {"poly_modulus_degree": 8192, "coeff_mod_bit_sizes": [60, 40, 40, 60]}}
    out = svc.component_block("defense", "he_ckks", he, {"he.poly_modulus_degree": 16384})
    assert out["he"] == {"poly_modulus_degree": 16384, "coeff_mod_bit_sizes": [60, 40, 40, 60]}
    assert svc.component_block("defense", "secure_agg", he, {}) == {"name": "secure_agg"}
    assert svc.component_block("attack", "none", {"name": "x"}, {}) == {"name": "none"}


@pytest.mark.skipif(not (catalog.PLUGINS_DIR / "poda_delta.py").exists(), reason="extensão removida")
def test_bundled_pruning_defense():
    comp = catalog.defenses()["poda_delta"]
    d = catalog.build_defense({"name": "poda_delta", "prune_ratio": 0.75}, catalog.BuildContext()).client
    v = np.array([0.1, -5.0, 0.2, 3.0, -0.01, 0.5, 4.0, 0.0])
    out, meta = d.transform(v, 0, 0)
    assert np.count_nonzero(out) == 2 and set(out[out != 0]) == {-5.0, 4.0}
    assert meta["pruned_frac"] == 0.75 and comp.sends
    errors, _ = comp.validate({"defense": {"name": "poda_delta", "prune_ratio": 1.0}})
    assert errors


def test_file_extension_can_be_imported_by_name():
    """Um arquivo de plugins/ é o módulo plugins.<nome>: importá-lo não registra o componente de novo."""
    import importlib

    for kind, name in (("defense", "poda_delta"), ("attack", "inferencia_rotulos")):
        comp = catalog.get(kind, name)
        module = importlib.import_module(f"plugins.{name}")
        assert sys.modules[comp.build.__module__] is module
        assert catalog.get(kind, name) is comp and comp.origin == f"extensão (plugins/{name}.py)"
    assert not catalog.PLUGIN_ERRORS


def test_flower_accepts_client_side_plugin_defenses(plugin_file):
    pytest.importorskip("flwr")
    from experiments.flower_adapter import unsupported_settings

    base = {"server": {}, "training": {}}
    catalog.load_plugin(str(plugin_file))
    assert unsupported_settings({**base, "defense": {"name": "teste_dobra"}}) == []
    assert unsupported_settings({**base, "defense": {"name": "secure_agg"}}) == ["defense.name=secure_agg"]


# --------------------------------------------------------------------------- acrescentar, desligar e remover
@pytest.fixture
def switches(tmp_path, monkeypatch):
    """Arquivo de componentes desligados só deste teste."""
    path = tmp_path / "desativados.yaml"
    monkeypatch.setenv("TCC_DESATIVADOS", str(path))
    return path


def test_any_component_can_be_turned_off(switches):
    """Todo ataque e toda defesa, do núcleo ou de extensão, desliga e religa sem deixar rastro."""
    every = [("attack", n) for n in catalog.attacks()] + [("defense", n) for n in catalog.defenses()]
    for kind, name in every:
        catalog.set_enabled(kind, name, False)
        listed = catalog.attacks() if kind == "attack" else catalog.defenses()
        assert name not in listed
        with pytest.raises(ValueError, match="desligado"):
            catalog.get(kind, name)
        assert name not in (svc.attack_names() if kind == "attack" else svc.defense_names())
        errors, _ = catalog.validate({"data": {"num_clients": 3}, kind: {"name": name}})
        assert any("desligado" in e for e in errors)
        catalog.set_enabled(kind, name, True)
        assert catalog.get(kind, name).name == name
    assert not switches.exists()  # nada desligado: o arquivo some
    with pytest.raises(ValueError, match="desconhecido"):
        catalog.set_enabled("attack", "nao_existe", False)


def test_turned_off_component_hides_its_presets_and_refuses_to_run(switches, tmp_path):
    cfg = svc.load_preset("vitrine_loss_based")
    catalog.set_enabled("attack", "loss_based", False)
    presets = svc.list_presets()
    assert "vitrine_loss_based" not in presets and {"controlled_baseline", "vitrine_naive"} <= set(presets)
    cfg["experiment"]["output_root"] = str(tmp_path / "res")
    with pytest.raises(ValueError, match="desligado"):
        run_experiment(cfg)


def test_combination_is_not_listed_and_follows_its_attacks(switches):
    """O registro que mede loss-based e naive juntos serve às suítes: roda pelo nome, mas não é um ataque
    a mais nas listas, e só funciona com os dois ligados."""
    assert catalog.get("attack", "model_inversion").combines == ("loss_based", "naive")
    assert "model_inversion" not in catalog.attacks(include_disabled=True)
    assert "model_inversion" not in svc.attack_names() and "paper_replication" not in svc.list_presets()
    assert not any(row["nome"] == "model_inversion" for row in catalog.describe())
    assert svc.validate_config(svc.load_preset("paper_replication"))[0] == []  # as suítes a usam
    catalog.set_enabled("attack", "naive", False)
    with pytest.raises(ValueError, match="naive está desligado"):
        catalog.get("attack", "model_inversion")
    assert catalog.get("attack", "loss_based")


def test_folder_extension_brings_configs_suites_and_capability(tmp_path, monkeypatch):
    """Uma pasta em plugins/ entra sozinha, traz configurações e suítes, e some quando é apagada."""
    folder = tmp_path / "plugins"
    ext = folder / "minha_extensao"
    (ext / "configs").mkdir(parents=True)
    (ext / "suites").mkdir()
    (ext / "__init__.py").write_text(PLUGIN.replace("uses_target=False)", "uses_target=False, provides=('teste_servico',))")
                                     + "\nfrom .extra import VALOR\n", encoding="utf-8")
    (ext / "extra.py").write_text("VALOR = 3\n", encoding="utf-8")
    (ext / "configs" / "minha_config.yaml").write_text("experiment: {name: x}\nattack: {name: teste_contador}\n",
                                                       encoding="utf-8")
    (ext / "suites" / "minha_suite.yaml").write_text("name: minha_suite\n", encoding="utf-8")
    loaded = list(catalog._LOADED_PLUGINS)
    monkeypatch.setattr(catalog, "PLUGINS_DIR", folder)
    try:
        assert catalog.rescan_plugins() == [str(ext)]
        assert catalog.attacks()["teste_contador"].origin.startswith("extensão (")
        assert catalog.provider("teste_servico").name == "teste_contador"
        assert catalog.find_file("minha_config") == ext / "configs" / "minha_config.yaml"
        assert catalog.find_file("experiments/configs/minha_config.yaml").parent == ext / "configs"
        assert catalog.find_file("minha_suite", "suite").parent == ext / "suites"
        assert "minha_config" in svc.list_presets()
        assert catalog.rescan_plugins() == []  # já carregada
    finally:
        catalog.unregister("attack", "teste_contador")
        catalog.unregister("defense", "teste_dobra")
        catalog._LOADED_PLUGINS[:] = loaded
    with pytest.raises(FileNotFoundError):
        catalog.find_file("minha_config")


def test_broken_extension_does_not_stop_the_platform(tmp_path, monkeypatch):
    folder = tmp_path / "plugins"
    folder.mkdir()
    (folder / "quebrada.py").write_text("import modulo_que_nao_existe\n", encoding="utf-8")
    monkeypatch.setattr(catalog, "PLUGINS_DIR", folder)
    monkeypatch.setattr(catalog, "PLUGIN_ERRORS", {})
    assert catalog.rescan_plugins() == []
    assert "modulo_que_nao_existe" in catalog.PLUGIN_ERRORS[str(folder / "quebrada.py")]
    assert "loss_based" in catalog.attacks()


CORE_ONLY = textwrap.dedent("""
    import sys
    sys.modules["plugins"] = None  # qualquer import de plugins.* falha, como se a pasta não existisse
    from pathlib import Path
    from experiments import catalog
    catalog.PLUGINS_DIR = Path("pasta_que_nao_existe")
    import yaml
    from experiments.runner import run_experiment
    from ui import services as svc

    assert list(catalog.attacks()) == ["loss_based", "naive"], list(catalog.attacks())
    assert list(catalog.defenses()) == ["dp_local", "secure_agg", "he_ckks"]
    assert set(catalog.suite_files()) and all(p.parent == catalog.CORE_SUITES for p in catalog.suite_files().values())
    for name in catalog.config_files():
        cfg = svc.load_preset(name)
        assert svc.validate_config(cfg)[0] == [], name
        cfg["experiment"]["output_root"] = sys.argv[1]
        cfg["training"].update(rounds=2, local_epochs=1)
        cfg["data"].update(samples_per_client=6, batch_size=6)
        if cfg["attack"]["name"] != "none":
            few = {"loss_based": {"iterations": 5}, "naive": {"max_iterations": 5}}
            both = {"loss_params": few["loss_based"], "naive_params": few["naive"]}
            cfg["attack"].update(target_classes=[0], **few.get(cfg["attack"]["name"], both))
        run_experiment(cfg)

    import os
    os.environ["TCC_RESULTS_DIR"] = sys.argv[1]
    svc.RESULTS_DIR = svc.FROZEN_RUNS_DIR = Path(sys.argv[1])
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("ui/app.py", default_timeout=120).run()
    for tab in ("Início", "Configurar e executar", "Resultados", "Explorar suites"):
        at.session_state["aba"] = tab
        at.run()
        assert not at.exception, (tab, at.exception)
    assert not any(s.value == "Extensões" for s in at.subheader)
    print("NUCLEO_OK")
""")


def test_core_runs_with_no_extension_at_all(tmp_path):
    """Prova de que o núcleo não depende de plugins/: outro processo, com a pasta fora de alcance."""
    pytest.importorskip("streamlit")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONPATH=str(catalog.ROOT), PYTHONIOENCODING="utf-8")
    out = subprocess.run([sys.executable, "-c", CORE_ONLY, str(tmp_path)], cwd=catalog.ROOT, env=env,
                         capture_output=True, text=True, encoding="utf-8", timeout=600)
    assert "NUCLEO_OK" in out.stdout, out.stderr[-3000:]


# --------------------------------------------------------------------------- modelos, dados e defesas no servidor
def _readme_example(title: str) -> str:
    """Primeiro bloco ```python da seção `title` de plugins/README.md: o exemplo documentado é o testado."""
    text = (catalog.ROOT / "plugins" / "README.md").read_text(encoding="utf-8")
    section = text.split(f"\n## {title}\n", 1)[1].split("\n## ", 1)[0]
    return section.split("```python\n", 1)[1].split("```", 1)[0]


@pytest.mark.parametrize("title, kind, name, block", [
    ("Defesa mínima", "defense", "quantizacao", {"defense": {"name": "quantizacao", "niveis": 4}}),
    ("Defesa no servidor", "defense", "ruido_no_modelo", {"defense": {"name": "ruido_no_modelo", "sigma": 0.01}}),
    ("Ataque mínimo", "attack", "norma_agregado", {"attack": {"name": "norma_agregado"}}),
    ("Ataque com imagens", "attack", "media_do_delta", {"attack": {"name": "media_do_delta"}}),
    ("Modelo mínimo", "model", "mlp_gelu", {"model": {"name": "mlp_gelu", "largura": 12}}),
    ("Conjunto de dados mínimo", "dataset", "formas", {"data": {"dataset": "formas", "dataset_params": {"ruido": 0.1}}}),
])
def test_readme_examples_run(tmp_path, title, kind, name, block):
    """Cada exemplo de plugins/README.md carrega, passa na validação, aparece na prévia e roda."""
    from ui import preview

    path = tmp_path / f"exemplo_{name}.py"
    path.write_text(_readme_example(title), encoding="utf-8")
    try:
        catalog.load_plugin(str(path))
        comp = svc.component(kind, name)
        assert comp is not None and not comp.is_core
        cfg = yaml.safe_load(catalog.find_file("controlled_baseline").read_text(encoding="utf-8"))
        cfg["experiment"]["output_root"] = str(tmp_path / "res")
        cfg["training"].update(rounds=2, local_epochs=1)
        cfg["data"].update(num_clients=3, samples_per_client=8, batch_size=8)
        cfg["participation"] = {"mode": "full"}
        for key, value in block.items():
            cfg[key] = {**cfg[key], **value} if key == "data" else value
        assert svc.validate_config(cfg)[0] == []
        assert preview.network_svg(cfg) and preview.scene_svg(cfg, preview.schedule(cfg)[0])
        summary = run_experiment(cfg)
        assert summary["attack"].get("error") is None and 0 <= summary["final"]["accuracy"] <= 1
    finally:
        catalog.unregister(kind, name)
        catalog._LOADED_PLUGINS[:] = [r for r in catalog._LOADED_PLUGINS if r != str(path)]


@pytest.fixture
def temp_components():
    """Registra componentes só neste teste."""
    added = []
    yield added
    for kind, name in added:
        catalog.unregister(kind, name)


def test_server_defense_changes_the_model_but_not_what_the_server_saw(tmp_path, temp_components):
    from attacks.base import Attack
    from defenses.base import ServerDefense

    class Zera(ServerDefense):
        def transform_aggregate(self, vector, round_idx):
            return np.zeros_like(vector), {"zerado": 1}

    class Espia(Attack):
        def __init__(self):
            self.normas, self.estados = [], []

        def observe(self, obs):
            self.normas.append(float(np.linalg.norm(obs.aggregate_vector)))
            self.estados.append(sum(float(v.abs().sum()) for v in obs.global_state.values()))

        def finalize(self, gt):
            return {"attack": "t_espia", "normas": self.normas, "estados": self.estados}

    catalog.register_defense("t_zera", label="Zera", description="x")(lambda c, ctx: catalog.DefenseParts(server=Zera()))
    catalog.register_attack("t_espia", label="Espia", description="x", uses_target=False)(lambda c, ctx: Espia())
    temp_components += [("defense", "t_zera"), ("attack", "t_espia")]
    cfg = yaml.safe_load(catalog.find_file("controlled_baseline").read_text(encoding="utf-8"))
    cfg["experiment"]["output_root"] = str(tmp_path)
    cfg["training"]["rounds"] = 3
    cfg.update(defense={"name": "t_zera"}, attack={"name": "t_espia"})
    att = run_experiment(cfg)["attack"]
    assert min(att["normas"]) > 0 and len(set(att["estados"])) == 1  # viu as atualizações; o modelo não andou


def test_other_aggregator_needs_the_individual_updates(temp_components):
    from federated.aggregation import FedAvg

    class Mediana(FedAvg):
        def aggregate(self, vectors, weights):
            return np.median(np.stack(vectors), axis=0)

    catalog.register_defense("t_mediana", label="Mediana", description="x")(
        lambda c, ctx: catalog.DefenseParts(aggregator=Mediana()))
    catalog.register_defense("t_errada", label="Errada", description="x")(
        lambda c, ctx: catalog.DefenseParts(aggregator=Mediana(), secure_agg=object()))
    temp_components += [("defense", "t_mediana"), ("defense", "t_errada")]
    assert catalog.build_defense({"name": "t_mediana"}, catalog.BuildContext()).aggregator is not None
    with pytest.raises(ValueError, match="agregador"):
        catalog.build_defense({"name": "t_errada"}, catalog.BuildContext())


def test_bad_models_and_datasets_are_refused(temp_components):
    import torch
    from torch import nn

    from data.datasets import load_dataset_flat
    from models import make_model_fn

    catalog.register_model("t_bn", label="BN", description="x")(
        lambda c, ctx: nn.Sequential(nn.Linear(784, 4), nn.BatchNorm1d(4), nn.Linear(4, 10)))
    catalog.register_model("t_saida", label="Saída", description="x")(lambda c, ctx: nn.Linear(784, 3))
    catalog.register_dataset("t_cor", label="Cor", description="x")(
        lambda c, ctx: (torch.rand(5, 3072), torch.zeros(5), torch.rand(5, 3072), torch.zeros(5)))
    temp_components += [("model", "t_bn"), ("model", "t_saida"), ("dataset", "t_cor")]
    with pytest.raises(ValueError, match="parâmetros treináveis"):
        make_model_fn("t_bn")
    with pytest.raises(ValueError, match="esperada saída"):
        make_model_fn("t_saida")
    with pytest.raises(ValueError, match="784"):
        load_dataset_flat("t_cor")
    base = svc.load_preset("controlled_baseline")
    errors, _ = svc.validate_config({**base, "model": {"name": "t_bn"}})
    assert any("treináveis" in e for e in errors)


def test_class_names_come_from_the_dataset_registry(temp_components):
    """Um conjunto pode dar nome às classes; sem nomes (ou com menos que o necessário), vale o número."""
    from attacks.model_inversion.analysis import class_labels

    assert all(len(c.extra["classes"]) == 10 for c in catalog.datasets().values() if c.extra.get("classes"))
    assert class_labels({"data": {"dataset": "fashion_mnist"}}, [0, 3, 9]) == ["camiseta", "vestido", "bota"]
    assert class_labels({"data": {"dataset": "mnist"}}, [3], "dígito") == ["dígito 3"]
    assert class_labels({}, [3]) == ["classe 3"]
    catalog.register_dataset("t_nomes", label="Nomes", description="x", classes=("faixa",))(lambda c, ctx: None)
    temp_components.append(("dataset", "t_nomes"))
    assert class_labels({"data": {"dataset": "t_nomes"}}, [0, 1]) == ["faixa", "classe 1"]
