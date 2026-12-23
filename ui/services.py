"""Lógica da interface, sem dependência de Streamlit (testável por pytest).

Funções: presets de configuração, aplicação e validação do formulário, listagem e
carga de execuções registradas em results/, e extração de imagens de inversão.
"""

from __future__ import annotations

import copy
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from experiments import catalog

ROOT = Path(__file__).resolve().parents[1]
# TCC_RESULTS_DIR permite apontar a interface para outro diretório de resultados (testes)
RESULTS_DIR = Path(os.environ.get("TCC_RESULTS_DIR", ROOT / "results"))
# cópia leve e versionada das execuções da vitrine (scripts/freeze_results.py --vitrine): results/
# fica fora do git, então sem ela um clone novo mostraria a vitrine vazia
FROZEN_RUNS_DIR = ROOT / "resultados_vitrine"


def run_path(name: str) -> Path:
    """Pasta de uma execução: results/ tem prioridade; senão, a cópia versionada da vitrine."""
    p = Path(RESULTS_DIR) / name
    if p.exists() or not (Path(FROZEN_RUNS_DIR) / name).exists():
        return p
    return Path(FROZEN_RUNS_DIR) / name


# ataques e defesas vêm do catálogo (experiments/catalog.py): núcleo e extensões ligadas aparecem
# sozinhos; "none" é sempre a primeira opção
def attack_names() -> list[str]:
    return ["none", *catalog.attacks()]


def defense_names() -> list[str]:
    return ["none", *catalog.defenses()]


def component(kind: str, name: str):
    """Componente do catálogo, ligado ou não (None para "none" ou nome desconhecido)."""
    if name in (None, "none"):
        return None
    listing = {"attack": catalog.attacks, "defense": catalog.defenses, "model": catalog.models,
               "dataset": catalog.datasets}[kind]
    return listing(True).get(name)


def model_names() -> list[str]:
    return list(catalog.models())


def dataset_names() -> list[str]:
    return list(catalog.datasets())


def label_of(kind: str, name: str) -> str:
    """Rótulo com o nome do YAML entre parênteses, como nos seletores de ataque e defesa."""
    comp = component(kind, name)
    return name if comp is None else f"{comp.label} ({name})"


ACTIVATIONS = ["relu", "sigmoid", "tanh"]
PARTICIPATION_MODES = ["full", "random", "pairs", "rotation", "fixed_group", "batch_partition"]
OBSERVATIONS = ["individual", "partial", "aggregate"]
PARTITIONS = ["iid", "random_overlap", "dirichlet"]

# o que cada opção quer dizer, para os seletores (o nome do YAML vai entre parênteses)
OBSERVATION_LABELS = {
    "individual": "O modelo local de cada cliente (individual)",
    "partial": "O modelo local de alguns clientes (partial)",
    "aggregate": "Só a soma dos clientes (aggregate)",
}
PARTICIPATION_LABELS = {
    "full": "Todos os clientes (full)",
    "random": "Sorteio a cada rodada (random)",
    "pairs": "Pares de clientes (pairs)",
    "rotation": "Rodízio (rotation)",
    "fixed_group": "Sempre o mesmo grupo (fixed_group)",
    "batch_partition": "Lotes fixos de clientes (batch_partition)",
}


def parse_dims(text) -> list[int]:
    """'256, 128' -> [256, 128]; vazio -> []. Levanta ValueError se houver valor inválido."""
    if isinstance(text, (list, tuple)):
        return [int(v) for v in text]
    parts = [p.strip() for p in str(text or "").replace(";", ",").split(",") if p.strip()]
    dims = [int(p) for p in parts]
    if any(d < 1 for d in dims):
        raise ValueError("dimensões devem ser inteiros positivos")
    return dims


def dims_text(dims) -> str:
    return ", ".join(str(int(d)) for d in (dims or []))


def model_summary(model_cfg: dict) -> dict:
    """Parâmetros enviados por rodada e descrição curta da arquitetura (sem pré-treino)."""
    name = model_cfg.get("name", "mlp")
    hidden = [int(h) for h in model_cfg.get("hidden_dims", [10] if name == "mlp" else [100])]
    if name in ("mlp", "pretrained_mlp", "lora_mlp"):
        dims = [784, *hidden, 10]
        layers = list(zip(dims[:-1], dims[1:]))
        if name == "lora_mlp":
            r = int(model_cfg.get("rank", 4))
            first = model_cfg.get("lora_layers", "all") == "first"
            params = sum(r * (i + o) for i, o in (layers[:1] if first else layers))
            desc = f"LoRA r={r} {'só na primeira camada ' if first else ''}sobre MLP {'-'.join(map(str, dims))}"
        else:
            params = sum(i * o + o for i, o in layers)
            desc = f"MLP {'-'.join(map(str, dims))}"
        return {"params": int(params), "desc": desc}
    if name == "cnn":
        chans = [int(c) for c in model_cfg.get("channels", [8, 16])]
        k = int(model_cfg.get("kernel_size", 5))
        hid = [int(h) for h in model_cfg.get("hidden_dims", [])]
        params, c_in, side = 0, 1, 28
        for c in chans:
            params += c_in * c * k * k + c
            c_in, side = c, side // 2
        prev = c_in * side * side
        for h in [*hid, 10]:
            params += prev * h + h
            prev = h
        desc = f"CNN conv{chans} k={k}" + (f" + densa {hid}" if hid else "") + " + saída 10"
        return {"params": int(params), "desc": desc}
    comp = component("model", name)
    if comp is None:
        return {"params": 0, "desc": name}
    try:  # modelo de extensão: conta no próprio modelo
        return {"params": _plugin_params(json.dumps(model_cfg, sort_keys=True)), "desc": comp.label}
    except Exception:  # noqa: BLE001  (modelo com erro: validate_config o mostra)
        return {"params": 0, "desc": comp.label}


@lru_cache(maxsize=32)
def _plugin_params(block: str) -> int:
    from models import count_parameters, make_model_fn

    cfg = json.loads(block)
    return count_parameters(make_model_fn(cfg.pop("name"), seed=0, **cfg)())


def config_summary(cfg: dict) -> str:
    """Uma linha com o que define a execução: dados, treino local, servidor, defesa e ataque."""
    from ui import diagnostics

    d, tr, srv = cfg.get("data") or {}, cfg.get("training") or {}, cfg.get("server") or {}
    f = diagnostics.facts_from_config(cfg)
    server = f"servidor observa {f['observation']}, participação {f['participation']}"
    if f["observation"] == "partial":
        server += f" (vê os clientes {', '.join(map(str, f['visible_clients'])) or 'nenhum'})"
    if f["keep_global_fixed"]:
        server += ", modelo fixo desde o início"
    elif f["freeze_after_round"]:
        server += f", congela após a rodada {f['freeze_after_round']}"
    if srv.get("active_composition"):
        server += ", composição ativa"
    defense = f"defesa {f['defense']}"
    dparams = block_text(cfg.get("defense"))
    if dparams:
        defense += f" ({dparams})"
    atk = cfg.get("attack") or {}
    attack = f"ataque {f['attack']}" + (f" sobre o cliente {atk.get('target_client', 0)}"
                                        if f["attack"] != "none" else "")
    return " · ".join([
        f"{d.get('dataset', 'mnist')}: {f['num_clients']} clientes x {f['samples_per_client']} amostras "
        f"({d.get('partition', 'iid')})",
        f"treino local: {f['local_epochs']} épocas, lr {tr.get('lr')}, lote {f['batch_size']} "
        f"({diagnostics.steps_per_round(f)} passos de SGD por rodada)",
        server, defense, attack])


def block_text(block: dict | None) -> str:
    """Parâmetros de um bloco de componente em uma linha ("dp.noise_scale=0.002, ...")."""
    out = []

    def walk(node, prefix=""):
        for key, value in node.items():
            if key == "name" and not prefix:
                continue
            if isinstance(value, dict):
                walk(value, f"{prefix}{key}.")
            else:
                out.append(f"{prefix}{key}={value}")

    walk(block or {})
    return ", ".join(out)


def list_presets() -> dict[str, Path]:
    """Configurações prontas do núcleo e das extensões cujo ataque e defesa estão ligados."""
    names = {"attack": attack_names(), "defense": defense_names()}
    return {n: p for n, p in catalog.config_files().items()
            if all((_read_yaml(p).get(k) or {}).get("name", "none") in names[k] for k in names)}


def load_preset(name: str) -> dict:
    return _read_yaml(catalog.config_files()[name])


def _read_yaml(path: Path) -> dict:
    return yaml.safe_load(_file_text(str(path), path.stat().st_mtime_ns))


@lru_cache(maxsize=256)
def _file_text(path: str, stamp: int) -> str:
    return Path(path).read_text(encoding="utf-8")


def apply_form(cfg: dict, form: dict) -> dict:
    """Cópia de `cfg` com os campos do formulário aplicados (chaves ausentes são mantidas).

    Chaves do formulário: name, seed, dataset, num_clients, samples_per_client, partition,
    hidden, rounds, local_epochs, lr, batch_size, participation, subset_size, group, group_size,
    groups_per_round, observation, visible_clients, keep_global_fixed, active_composition,
    freeze_after_round, model_manipulation; attack e defense (nomes do catálogo) com attack_params e
    defense_params, os valores dos parâmetros declarados pelo componente (chaves pontuadas ou
    dicionário aninhado; ver component_block); attack_round; model_params e dataset_params, os
    parâmetros de um modelo ou conjunto de dados de extensão.
    """
    out = copy.deepcopy(cfg)
    exp, data, train = out["experiment"], out["data"], out["training"]
    model = out.setdefault("model", {"name": "mlp"})
    part = out.setdefault("participation", {})
    server = out.setdefault("server", {})

    def put(node: dict, key: str, form_key: str) -> None:
        if form_key in form and form[form_key] is not None:
            node[key] = form[form_key]

    put(exp, "name", "name")
    put(exp, "seed", "seed")
    put(data, "dataset", "dataset")
    if "dataset_params" in form or form.get("dataset"):
        dparams = component_block("dataset", data.get("dataset", "mnist"), None, form.get("dataset_params"))
        dparams.pop("name", None)
        if dparams:
            data["dataset_params"] = dparams
        elif form.get("dataset"):
            data.pop("dataset_params", None)
    put(data, "num_clients", "num_clients")
    put(data, "samples_per_client", "samples_per_client")
    put(data, "partition", "partition")
    put(data, "batch_size", "batch_size")
    if data.get("partition") == "dirichlet":
        put(data, "dirichlet_alpha", "dirichlet_alpha")
    else:
        data.pop("dirichlet_alpha", None)

    # ---- modelo: trocar o tipo recomeça o bloco com os campos daquele tipo
    mname = form.get("model_name", model.get("name", "mlp"))
    if mname != model.get("name", "mlp"):
        keep = {"pretrain_dataset", "pretrain_epochs", "pretrain_seed"}
        model = {"name": mname, **({k: v for k, v in model.items() if k in keep}
                                   if mname in ("lora_mlp", "pretrained_mlp") else {})}
        out["model"] = model
    if form.get("model_params"):
        model = out["model"] = component_block("model", mname, model, form["model_params"])
    if form.get("hidden"):  # compatibilidade: uma camada oculta
        model["hidden_dims"] = [int(form["hidden"])]
    if "hidden_dims" in form and form["hidden_dims"] is not None:
        model["hidden_dims"] = parse_dims(form["hidden_dims"])
    if mname in ("mlp", "cnn"):
        if form.get("activation"):
            if form["activation"] == "relu":
                model.pop("activation", None)
            else:
                model["activation"] = form["activation"]
    if mname == "mlp" and form.get("init"):
        if form["init"] == "default":
            model.pop("init", None)
        else:
            model["init"] = form["init"]
    if mname == "cnn":
        if form.get("channels") is not None:
            model["channels"] = parse_dims(form["channels"])
        if form.get("kernel_size"):
            model["kernel_size"] = int(form["kernel_size"])
    if mname == "lora_mlp":
        if form.get("rank"):
            model["rank"] = int(form["rank"])
        if form.get("lora_layers"):
            model["lora_layers"] = form["lora_layers"]
        if form.get("alpha"):
            model["alpha"] = float(form["alpha"])
    if mname in ("lora_mlp", "pretrained_mlp") and form.get("pretrain_dataset"):
        model["pretrain_dataset"] = form["pretrain_dataset"]

    put(train, "rounds", "rounds")
    put(train, "local_epochs", "local_epochs")
    put(train, "lr", "lr")
    if "momentum" in form:
        if form["momentum"]:
            train["momentum"] = float(form["momentum"])
        else:
            train.pop("momentum", None)
    if form.get("device"):
        if form["device"] == "cpu":
            train.pop("device", None)
        else:
            train["device"] = form["device"]
    if "participation" in form:
        part["mode"] = form["participation"]
        if form["participation"] in ("random", "rotation"):
            part["subset_size"] = form.get("subset_size", part.get("subset_size", 3))
        if form["participation"] == "fixed_group":
            grupo = form.get("group", part.get("group", [0, 1, 2]))
            if isinstance(grupo, str):
                try:
                    grupo = [int(x) for x in grupo.replace(";", ",").split(",") if x.strip()]
                except ValueError:
                    grupo = []
            part["group"] = [int(c) for c in grupo]
        if form["participation"] == "batch_partition":
            part["group_size"] = int(form.get("group_size", part.get("group_size", 2)))
            part["groups_per_round"] = int(form.get("groups_per_round", part.get("groups_per_round", 1)))
    put(server, "observation", "observation")
    if form.get("observation") in ("individual", "aggregate"):
        server.pop("visible_clients", None)
    elif "visible_clients" in form:
        server["visible_clients"] = sorted({int(c) for c in form["visible_clients"] or []})
    put(server, "keep_global_fixed", "keep_global_fixed")
    put(server, "active_composition", "active_composition")
    if "model_manipulation" in form:
        if form["model_manipulation"]:
            server["model_manipulation"] = True
        else:
            server.pop("model_manipulation", None)
    if "freeze_after_round" in form:  # 0 ou None = sem congelamento
        if form["freeze_after_round"]:
            server["freeze_after_round"] = int(form["freeze_after_round"])
        else:
            server.pop("freeze_after_round", None)

    for kind in ("defense", "attack"):
        if kind in form:
            out[kind] = component_block(kind, form[kind], out.get(kind), form.get(f"{kind}_params"))
    if "attack_round" in form and out.get("attack"):  # 0 ou None = depois da última rodada
        if form["attack_round"] and out["attack"].get("name", "none") != "none":
            out["attack"]["attack_round"] = int(form["attack_round"])
        else:
            out["attack"].pop("attack_round", None)
    return out


def _flat(values: dict | None, prefix: str = "") -> dict:
    out = {}
    for key, value in (values or {}).items():
        if isinstance(value, dict):
            out.update(_flat(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


def _empty(value) -> bool:
    return value is None or (not isinstance(value, bool) and value in (0, 0.0, "")) or value == []


def component_block(kind: str, name: str, current: dict | None, values: dict | None) -> dict:
    """Bloco `attack` ou `defense` do YAML para o componente `name`.

    Mesmo componente que o atual: parte do bloco atual (chaves que a interface não mostra, como
    he.coeff_mod_bit_sizes, são mantidas). Componente trocado: parte do zero. Os valores dos
    parâmetros declarados são aplicados por cima; parâmetro opcional vazio sai do bloco.
    """
    if name in (None, "none"):
        return {"name": "none"}
    current = current or {}
    block = copy.deepcopy(current) if current.get("name") == name else {}
    block["name"] = name
    comp = component(kind, name)
    params = {p.key: p for p in comp.params} if comp else {}
    for key, value in _flat(values).items():
        p = params.get(key)
        if p is not None and p.optional and _empty(value):
            catalog.pop_path(block, key)
        else:
            catalog.set_path(block, key, value)
    return block


def validate_config(cfg: dict) -> tuple[list[str], list[str]]:
    """(erros, avisos). Erros impedem a execução; avisos apontam condições do ataque."""
    errors: list[str] = []
    warnings: list[str] = []
    n = cfg["data"]["num_clients"]
    server = cfg.get("server", {})
    part = cfg.get("participation", {})
    attack = (cfg.get("attack") or {}).get("name", "none")

    model = cfg.get("model") or {}
    mname = model.get("name", "mlp")
    mcomp = component("model", mname)
    if mcomp is not None and not mcomp.is_core:
        try:
            _plugin_params(json.dumps(model, sort_keys=True))  # monta o modelo e confere o formato
        except Exception as exc:  # noqa: BLE001  (o erro do autor do modelo aparece na tela)
            errors.append(f"{type(exc).__name__}: {exc}")
    if mname == "cnn":
        chans = model.get("channels", [8, 16])
        if not chans:
            errors.append("a CNN precisa de ao menos uma camada convolucional")
        elif 28 // (2 ** len(chans)) < 1:
            errors.append("convoluções demais: cada MaxPool divide o lado por 2 (28 -> 14 -> 7 -> 3 -> 1)")
    if mname in ("lora_mlp", "pretrained_mlp") and cfg["data"].get("dataset") == model.get(
            "pretrain_dataset", "fashion_mnist"):
        warnings.append("o modelo-base foi pré-treinado no mesmo conjunto dos clientes")
    if (cfg.get("training") or {}).get("device", "cpu") != "cpu":
        try:
            import torch

            if not torch.cuda.is_available():
                errors.append("device cuda pedido, mas o PyTorch não encontrou GPU")
        except ImportError:
            errors.append("PyTorch indisponível")
    if server.get("keep_global_fixed"):
        warnings.append("modelo global fixo: o servidor descarta os agregados e a rede não aprende (a acurácia "
                        "fica a do modelo inicial, por construção). Para treinar e depois atacar, desmarque e "
                        "use freeze_after_round")
    if n < 2:
        errors.append("são necessários ao menos 2 clientes")
    if cfg["training"]["rounds"] < 1:
        errors.append("rounds deve ser >= 1")
    if cfg["data"]["partition"] == "iid" and n * cfg["data"].get("samples_per_client", 0) > 60000:
        errors.append("partição iid pede mais amostras do que o MNIST tem (60000)")
    if part.get("mode") in ("random", "rotation") and part.get("subset_size", n) > n:
        errors.append("subset_size maior que o número de clientes")
    if part.get("mode") == "fixed_group":
        grupo = part.get("group") or []
        if not grupo:
            errors.append("fixed_group exige a lista de clientes do grupo (participation.group)")
        elif any(c < 0 or c >= n for c in grupo):
            errors.append("participation.group tem ids fora de 0..num_clients-1")
    if server.get("observation") == "partial":
        seen = [int(c) for c in server.get("visible_clients") or []]
        if not seen:
            errors.append("o servidor vê só alguns clientes: diga quais (server.visible_clients)")
        elif any(c < 0 or c >= n for c in seen):
            errors.append("server.visible_clients tem ids fora de 0..num_clients-1")
    if (cfg.get("attack") or {}).get("attack_round"):
        from experiments.runner import attack_round_of

        try:
            attack_round_of(cfg)
        except ValueError as exc:
            errors.append(str(exc))
    e, w = catalog.validate(cfg)  # regras dos componentes escolhidos (cada um declara as suas)
    errors += e
    warnings += w
    acomp = component("attack", attack)
    if server.get("model_manipulation") and not (acomp is not None and acomp.extra.get("manipulates_model")):
        users = [c.name for c in catalog.attacks().values() if c.extra.get("manipulates_model")]
        warnings.append(f"adulterar o modelo não tem efeito: o ataque {attack} não usa essa capacidade"
                        + (f" (quem usa: {', '.join(users)})" if users else ""))
    if part.get("mode") == "batch_partition":
        if part.get("group_size", 2) > n:
            errors.append("group_size maior que o número de clientes")
        if server.get("active_composition"):
            warnings.append("com composição ativa o servidor ignora a seleção por lotes (a defesa só vale "
                            "contra servidor que segue o protocolo)")
    if server.get("active_composition") and not (acomp is not None and acomp.extra.get("proposes_participants")):
        warnings.append("composição ativa só é usada por ataques que propõem participantes")
    from ui import diagnostics  # import tardio: diagnostics não depende de services

    risk = diagnostics.divergence_risk(diagnostics.facts_from_config(cfg))
    if risk:
        warnings.append(risk)
    fz = server.get("freeze_after_round")
    if fz and fz >= cfg["training"]["rounds"]:
        warnings.append(f"congelamento após a rodada {fz}, mas só há {cfg['training']['rounds']} rodadas: "
                        "o modelo nunca chega a ficar fixo")
    return errors, warnings


def list_runs(root: Path | None = None) -> pd.DataFrame:
    """Tabela das execuções (uma linha por diretório com summary.json), mais recentes primeiro.

    As métricas de cada ataque são as que ele declara em `highlights` no registro; para um ataque
    que não declara, as primeiras que ele devolveu.
    """
    cols = ["run", "name", "seed", "rounds", "defense", "attack", "final_accuracy"]
    highlights = {c.name: c.extra.get("highlights") or () for c in catalog.attacks(True).values()}
    cols += list(dict.fromkeys(k for keys in highlights.values() for k in keys))
    rows = []
    dirs = {p.name: p for p in sorted(Path(root or RESULTS_DIR).glob("*__seed*"))}
    if root is None and Path(FROZEN_RUNS_DIR).exists():
        for p in sorted(Path(FROZEN_RUNS_DIR).glob("*__seed*")):
            dirs.setdefault(p.name, p)  # results/ tem prioridade sobre a cópia versionada
    for run_dir in (dirs[k] for k in sorted(dirs)):
        path = run_dir / "summary.json"
        if not path.exists():
            continue
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        att = summary.get("attack") or {}
        rows.append(
            {
                "run": run_dir.name,
                "name": summary["run"]["name"],
                "seed": summary["run"]["seed"],
                "rounds": summary["run"]["rounds"],
                "defense": (summary.get("defense") or {}).get("name"),
                "attack": att.get("attack"),
                "final_accuracy": summary["final"]["accuracy"],
                **{k: att[k] for k in highlights.get(att.get("attack")) or _scalar_keys(att)[:4] if k in att},
            }
        )
    cols += [k for row in rows for k in row if k not in cols]
    df = pd.DataFrame(rows, columns=list(dict.fromkeys(cols)))
    return df.sort_values("run", ascending=False).reset_index(drop=True)


def _scalar_keys(att: dict) -> list[str]:
    return [k for k, v in att.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
            and k != "target_client"]


def load_run(run_dir: Path) -> dict:
    run_dir = Path(run_dir)

    def read_json(name):
        p = run_dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    rounds = run_dir / "rounds.csv"
    art = run_dir / "attack_artifacts.npz"
    return {
        "dir": run_dir,
        "summary": read_json("summary.json"),
        "attack": read_json("attack_results.json"),
        "config": yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")),
        "environment": read_json("environment.json"),
        "rounds": pd.read_csv(rounds) if rounds.exists() else pd.DataFrame(),
        "artifacts": dict(np.load(art)) if art.exists() else {},
    }


def inversion_table(attack: dict) -> pd.DataFrame:
    """Métricas de inversão por (classe, método)."""
    rows = []
    for cls, entry in (attack.get("per_class") or {}).items():
        for method in ("loss", "naive"):
            if method in entry:
                rows.append({"classe": int(cls), "método": method,
                             **{k: v for k, v in entry[method].items() if k != "match_index"}})
    return pd.DataFrame(rows)


def inversion_images(artifacts: dict, cls: int, image_shape=(28, 28)) -> dict:
    """{'real': img|None, 'loss': img|None, 'naive': img|None} para a classe `cls`."""

    def get(key):
        arr = artifacts.get(key)
        return None if arr is None else np.asarray(arr).reshape(image_shape)

    real = get(f"match__loss__{cls}")
    if real is None:
        real = get(f"match__naive__{cls}")
    return {"real": real, "loss": get(f"recon__loss__{cls}"), "naive": get(f"recon__naive__{cls}"),
            "loss_control": get(f"control__recon__loss__{cls}"),
            "naive_control": get(f"control__recon__naive__{cls}")}


def load_sweep(root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(dados da varredura, estatísticas Mann-Whitney) de scripts/run_inversion_sweep.py."""

    def read(name):
        p = Path(root or RESULTS_DIR) / name
        return pd.read_csv(p) if p.exists() else pd.DataFrame()

    return read("inversion_sweep.csv"), read("inversion_sweep_stats.csv")
