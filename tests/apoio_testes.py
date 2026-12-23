"""Peças comuns aos testes do núcleo e das extensões (a pasta tests/ está no sys.path, ver conftest.py)."""

import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "ui" / "app.py")


def tiny(preset: str, **form) -> dict:
    """Configuração do preset reduzida a 4 amostras por cliente e 1 época, com os campos dados."""
    from ui import services as svc

    return svc.apply_form(svc.load_preset(preset), {"samples_per_client": 4, "batch_size": 4,
                                                    "local_epochs": 1, **form})


def fake_vitrine_run(root, name, attack, artifacts, accuracy=0.8, config_extra=None):
    """Execução mínima no formato do RunRegistry, com os artefatos que a vitrine lê."""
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
    return d


# --------------------------------------------------------------------------- interface (AppTest)
def open_app(timeout=60):
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(APP, default_timeout=timeout).run()


def widget(at, label):
    for kind in ("number_input", "selectbox", "text_input", "checkbox", "multiselect"):
        for w in getattr(at, kind):
            if w.label == label:
                return w
    raise AssertionError(f"widget não encontrado: {label}")


def open_tab(at, label):
    """Só a aba aberta é desenhada: escolhe a aba (como um clique) e reexecuta."""
    at.session_state["aba"] = label
    return at.run()


def check_showcases(at, key, names, row_names=None):
    """Abre cada cenário do seletor `key`: sem exceção, com resultado e com as linhas nomeadas esperadas."""
    assert len(at.radio(key=key).options) == len(names), at.radio(key=key).options
    for name in names:
        at.radio(key=key).set_value(name).run()
        assert not at.exception, name
        texts = {m.value for m in at.markdown}
        assert any(t.startswith("**Resultado:**") for t in texts), name
        assert (row_names or {}).get(name, set()) <= texts, (name, texts)
