"""Acompanhamento ao vivo: eventos de progresso, estado reconstruido e execuções disparadas."""

import json

import numpy as np
import pytest
import torch

from experiments import progress
from experiments.runner import ATTACKS, DEFENSES, run_experiment, run_with_live
from models import MODELS, count_parameters, make_model_fn
from ui import live
from ui import services as svc


def test_image_codec_roundtrip():
    a = np.random.default_rng(0).random((3, 784))
    enc = progress.encode_images(a, shape=(28, 28))
    dec = progress.decode_images(enc)
    assert dec.shape == (3, 28, 28) and np.abs(dec.reshape(3, -1) - a).max() <= 0.5 / 255 + 1e-12
    s = np.array([[[-2.0, 0.0], [1.0, 2.0]]])
    sd = progress.decode_images(progress.encode_images(s, signed=True))
    assert sd.shape == (1, 2, 2) and np.isclose(sd[0, 0, 0], -1.0) and np.isclose(sd[0, 1, 1], 1.0)
    assert progress.decode_images(None) is None
    json.dumps(enc)  # serializável


def test_emit_without_sink_is_noop_and_sink_throttles(tmp_path):
    assert not progress.active()
    progress.emit("round", round=0)  # sem destino: nada acontece
    path = tmp_path / "ev.jsonl"
    sink = progress.JsonlSink(path, min_interval=60)
    with progress.use_sink(sink):
        assert progress.active()
        for i in range(5):
            progress.emit("matching", it=i, force=i == 4)  # só o primeiro e o forçado passam
        progress.emit("round", round=0, value=np.float32(0.5), arr=np.arange(2))
    sink.close()
    assert not progress.active()
    events, offset = progress.read_events(path)
    assert [e["kind"] for e in events] == ["matching", "matching", "round"]
    assert [e["it"] for e in events[:2]] == [0, 4] and "force" not in events[1]
    assert events[2]["value"] == 0.5 and events[2]["arr"] == [0, 1]
    # linha final incompleta fica para a próxima leitura
    with open(path, "a", encoding="utf-8") as fh:
        fh.write('{"kind": "phase", "name": "x"')
    more, offset2 = progress.read_events(path, offset)
    assert more == [] and offset2 == offset
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(', "t": 1}\n')
    more, _ = progress.read_events(path, offset)
    assert more[0]["name"] == "x"


def test_first_layer_view_by_architecture():
    for name, kwargs, desc in (("mlp", {"hidden_dims": [12]}, "W1"), ("cnn", {}, "convolução")):
        model = make_model_fn(name, **kwargs)()
        state = model.state_dict()
        vec = np.random.default_rng(1).standard_normal(sum(v.numel() for v in state.values()))
        imgs, text = progress.first_layer_view(vec, state)
        assert imgs is not None and desc in text
        assert imgs.shape[1:] == ((28, 28) if name == "mlp" else (5, 5))
    # a linha escolhida é a de maior |db_j|
    model = make_model_fn("mlp", hidden_dims=[3])()
    state = model.state_dict()
    vec = np.zeros(sum(v.numel() for v in state.values()))
    vec[784:2 * 784] = 1.0  # linha 1 de W1
    vec[3 * 784 + 1] = 5.0  # db_1
    imgs, _ = progress.first_layer_view(vec, state, k=1)
    assert np.allclose(imgs[0], 1.0)


def test_cnn_model_and_parameter_count_match_summary():
    for cfg in ({"name": "cnn"}, {"name": "cnn", "channels": [4, 8, 8], "kernel_size": 3, "hidden_dims": [32]},
                {"name": "mlp", "hidden_dims": [10]}, {"name": "mlp", "hidden_dims": [64, 32]}):
        model = make_model_fn(cfg["name"], **{k: v for k, v in cfg.items() if k != "name"})()
        assert model(torch.zeros(2, 784)).shape == (2, 10)
        assert count_parameters(model) == svc.model_summary(cfg)["params"]
    m = make_model_fn("mlp", hidden_dims=[5], activation="sigmoid")()
    assert isinstance(m.net[1], torch.nn.Sigmoid)
    with pytest.raises(ValueError):
        make_model_fn("cnn", activation="gelu")()


def test_registries_match_interface_lists():
    assert list(ATTACKS) == svc.ATTACKS and list(DEFENSES) == svc.DEFENSES
    assert list(MODELS) == svc.MODELS


def _tiny(preset: str, **form) -> dict:
    cfg = svc.apply_form(svc.load_preset(preset), {"samples_per_client": 4, "batch_size": 4,
                                                   "local_epochs": 1, **form})
    return cfg


def test_live_events_isolation_run(tmp_path):
    cfg = _tiny("controlled_isolation_random", rounds=6)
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


def test_live_events_do_not_change_results(tmp_path):
    cfg = _tiny("controlled_isolation_random", rounds=4)
    cfg["experiment"]["output_root"] = str(tmp_path / "a")
    plain = run_experiment(cfg)
    cfg["experiment"]["output_root"] = str(tmp_path / "b")
    watched = run_with_live(cfg, tmp_path / "events.jsonl")
    assert plain["final"]["accuracy"] == watched["final"]["accuracy"]
    assert plain["attack"]["mean_rel_l2_post"] == watched["attack"]["mean_rel_l2_post"]


def test_gradient_inversion_on_cnn_live(tmp_path):
    cfg = _tiny("gradient_inversion", rounds=2, freeze_after_round=1, samples_per_client=2, batch_size=2,
                model_name="cnn", channels=[4], attack="gradient_inversion", matching_iterations=15)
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


def test_model_inversion_live(tmp_path):
    cfg = _tiny("paper_replication", rounds=1, attack="model_inversion", inversion_iterations=20,
                target_classes=[0, 1])
    cfg["experiment"]["output_root"] = str(tmp_path)
    run_with_live(cfg, tmp_path / "events.jsonl")
    state = live.load_state(tmp_path)
    keys = set(state["inversion"])
    assert {("alvo", 0, "loss"), ("alvo", 1, "loss"), ("controle", 0, "loss")} <= keys
    assert state["inversion"][("alvo", 0, "loss")]["last"]["it"] == 20


def test_start_job_inline_and_listing(tmp_path, monkeypatch):
    monkeypatch.setattr(svc, "RESULTS_DIR", tmp_path)
    assert live.list_jobs() == []
    d = live.start_job(_tiny("controlled_isolation_random", rounds=2), inline=True)
    assert (d / "config.yaml").exists() and (d / "events.jsonl").exists()
    jobs = live.list_jobs()
    assert [j["status"] for j in jobs] == ["done"] and jobs[0]["dir"] == d
    assert live.load_state(d)["done"]["run_dir"].startswith(str(tmp_path))
    bad = svc.apply_form(svc.load_preset("controlled_isolation_random"), {"defense": "he_ckks",
                                                                          "observation": "individual"})
    d2 = live.start_job(bad, inline=True)
    assert live.job_status(d2) == "error" and "he_ckks" in live.load_state(d2)["error"]["message"]
    assert not live.stop_job(d2)


def test_start_job_in_background_process(tmp_path, monkeypatch):
    """Disparo real em subprocesso (o caminho da interface): termina com evento done."""
    import time

    monkeypatch.setattr(svc, "RESULTS_DIR", tmp_path)
    d = live.start_job(_tiny("controlled_isolation_random", rounds=2), inline=False)
    deadline = time.time() + 240
    while live.job_status(d) == "running" and time.time() < deadline:
        time.sleep(0.5)
    assert live.job_status(d) == "done", live.read_log_tail(d)
    assert len(live.load_state(d)["rounds"]) == 2


def test_apply_form_model_and_defense_fields():
    base = svc.load_preset("gradient_inversion")
    cnn = svc.apply_form(base, {"model_name": "cnn", "channels": "4, 8", "kernel_size": 3,
                                "hidden_dims": "", "activation": "tanh"})
    assert cnn["model"] == {"name": "cnn", "hidden_dims": [], "activation": "tanh", "channels": [4, 8],
                            "kernel_size": 3}
    back = svc.apply_form(cnn, {"model_name": "mlp", "hidden_dims": "64, 32", "activation": "relu",
                                "init": "paper"})
    assert back["model"] == {"name": "mlp", "hidden_dims": [64, 32], "init": "paper"}
    lora = svc.apply_form(svc.load_preset("lora_gradient_inversion"), {"rank": 2, "pretrain_dataset": "kmnist"})
    assert lora["model"]["rank"] == 2 and lora["model"]["pretrain_dataset"] == "kmnist"
    with pytest.raises(ValueError):
        svc.parse_dims("10, -1")
    dp = svc.apply_form(base, {"defense": "dp_local", "noise_scale": 0.01, "dp_convention": "absolute",
                               "clip_norm": 2.5})
    assert dp["defense"]["dp"]["clip_norm"] == 2.5
    assert "clip_norm" not in svc.apply_form(dp, {"defense": "dp_local", "clip_norm": 0})["defense"]["dp"]
    he = svc.apply_form(base, {"defense": "he_ckks", "poly_modulus_degree": 16384})
    assert he["defense"]["he"]["poly_modulus_degree"] == 16384
    gi = svc.apply_form(base, {"attack": "gradient_inversion", "matching_lr": 0.05, "matching_objective": "l2",
                               "controls": False})
    assert gi["attack"]["matching_params"]["opt_lr"] == 0.05 and gi["attack"]["matching_params"]["objective"] == "l2"
    assert gi["attack"]["controls"] is False
    di = svc.apply_form(base, {"partition": "dirichlet", "dirichlet_alpha": 0.1})
    assert di["data"]["dirichlet_alpha"] == 0.1
    assert "dirichlet_alpha" not in svc.apply_form(di, {"partition": "iid"})["data"]
