"""Lógica da interface, sem dependência de Streamlit (testável por pytest).

Funções: presets de configuração, aplicação e validação do formulário, listagem e
carga de execuções registradas em results/, e extração de imagens de inversão.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "experiments" / "configs"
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

# listas espelhadas dos registros do runner e dos modelos (tests/test_ui_services.py confere
# que continuam iguais: um componente novo no runner aparece aqui ou o teste falha)
DEFENSES = ["none", "dp_local", "secure_agg", "he_ckks"]
ATTACKS = ["none", "contribution_isolation", "model_inversion", "gradient_inversion"]
MODELS = ["mlp", "cnn", "lora_mlp", "pretrained_mlp"]
ACTIVATIONS = ["relu", "sigmoid", "tanh"]
PARTICIPATION_MODES = ["full", "random", "pairs", "rotation", "fixed_group", "batch_partition"]
OBSERVATIONS = ["individual", "aggregate"]
PARTITIONS = ["iid", "random_overlap", "dirichlet"]
DATASETS = ["mnist", "fashion_mnist", "kmnist"]
GI_METHODS = ["analytic", "matching", "imprint"]
GI_DEFAULT_METHODS = ["analytic", "matching"]  # imprint exige servidor que adultera o modelo
GI_LABELS = ["inferred", "known", "optimize"]
GI_OBJECTIVES = ["cosine_layer", "cosine", "l2"]

MODEL_HELP = {
    "mlp": "perceptron de múltiplas camadas; o artigo SBSeg 2025 usa 784-10-10",
    "cnn": "convoluções + MaxPool + densa; o ataque analítico não se aplica (entrada convolucional)",
    "lora_mlp": "MLP pré-treinada e congelada; só adaptadores LoRA de posto r são treinados e enviados",
    "pretrained_mlp": "a mesma MLP pré-treinada com ajuste fino completo (comparação com LoRA)",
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
            params = sum(r * (i + o) for i, o in layers)
            desc = f"LoRA r={r} sobre MLP {'-'.join(map(str, dims))}"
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
    return {"params": 0, "desc": name}


def config_summary(cfg: dict) -> str:
    """Uma linha com o que define a execução: dados, treino local, servidor, defesa e ataque."""
    from ui import diagnostics

    d, tr, srv = cfg.get("data") or {}, cfg.get("training") or {}, cfg.get("server") or {}
    f = diagnostics.facts_from_config(cfg)
    server = f"servidor observa {f['observation']}, participação {f['participation']}"
    if f["keep_global_fixed"]:
        server += ", modelo fixo desde o início"
    elif f["freeze_after_round"]:
        server += f", congela após a rodada {f['freeze_after_round']}"
    if srv.get("active_composition"):
        server += ", composição ativa"
    defense = f"defesa {f['defense']}"
    dp = (cfg.get("defense") or {}).get("dp") or {}
    if f["defense"] == "dp_local":
        defense += f" (sigma {dp.get('noise_scale', 0)}, {dp.get('convention', 'relative_delta')})"
    atk = cfg.get("attack") or {}
    attack = f"ataque {f['attack']}" + (f" sobre o cliente {atk.get('target_client', 0)}"
                                        if f["attack"] != "none" else "")
    return " · ".join([
        f"{d.get('dataset', 'mnist')}: {f['num_clients']} clientes x {f['samples_per_client']} amostras "
        f"({d.get('partition', 'iid')})",
        f"treino local: {f['local_epochs']} épocas, lr {tr.get('lr')}, lote {f['batch_size']} "
        f"({diagnostics.steps_per_round(f)} passos de SGD por rodada)",
        server, defense, attack])


def list_presets(config_dir: Path = CONFIG_DIR) -> dict[str, Path]:
    return {p.stem: p for p in sorted(Path(config_dir).glob("*.yaml"))}


def load_preset(name: str, config_dir: Path = CONFIG_DIR) -> dict:
    path = list_presets(config_dir)[name]
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def apply_form(cfg: dict, form: dict) -> dict:
    """Cópia de `cfg` com os campos do formulário aplicados (chaves ausentes são mantidas).

    Chaves do formulário: name, seed, dataset, num_clients, samples_per_client, partition,
    hidden, rounds, local_epochs, lr, batch_size, participation, subset_size, group_size,
    groups_per_round, observation, keep_global_fixed, active_composition, freeze_after_round,
    defense, noise_scale, dp_convention, attack, target_client, target_classes, methods,
    inversion_iterations, gi_methods, gi_labels, gi_init, matching_iterations,
    average_individual.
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
        if form["participation"] == "batch_partition":
            part["group_size"] = int(form.get("group_size", part.get("group_size", 2)))
            part["groups_per_round"] = int(form.get("groups_per_round", part.get("groups_per_round", 1)))
    put(server, "observation", "observation")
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

    if "defense" in form:
        name = form["defense"]
        if name == "dp_local":
            dp = dict((out.get("defense") or {}).get("dp", {}))
            dp["noise_scale"] = form.get("noise_scale", dp.get("noise_scale", 0.0))
            dp["convention"] = form.get("dp_convention", dp.get("convention", "relative_delta"))
            if "clip_norm" in form:  # 0 ou None = sem recorte
                if form["clip_norm"]:
                    dp["clip_norm"] = float(form["clip_norm"])
                else:
                    dp.pop("clip_norm", None)
            out["defense"] = {"name": "dp_local", "dp": dp}
        elif name == "he_ckks":
            keep = {k: v for k, v in (out.get("defense") or {}).items() if k != "name"}
            he = dict(keep.get("he") or {})
            for key in ("poly_modulus_degree", "global_scale_bits"):
                if form.get(key):
                    he[key] = int(form[key])
            if he:
                keep["he"] = he
            out["defense"] = {"name": "he_ckks", **keep}
        else:
            out["defense"] = {"name": name}

    if "attack" in form:
        name = form["attack"]
        if name == "none":
            out["attack"] = {"name": "none"}
        else:
            atk = dict(out.get("attack") or {})
            atk["name"] = name
            atk["target_client"] = form.get("target_client", atk.get("target_client", 0))
            if name == "model_inversion":
                if "target_classes" in form:
                    atk["target_classes"] = list(form["target_classes"]) or None
                if "methods" in form:
                    atk["methods"] = list(form["methods"])
                if form.get("inversion_iterations"):
                    atk["loss_params"] = {
                        **atk.get("loss_params", {}),
                        "iterations": int(form["inversion_iterations"]),
                    }
                    atk["naive_params"] = {
                        **atk.get("naive_params", {}),
                        "max_iterations": int(form["inversion_iterations"]),
                    }
                if form.get("inversion_lr"):
                    atk["loss_params"] = {**atk.get("loss_params", {}),
                                          "learning_rate": float(form["inversion_lr"])}
            if name == "gradient_inversion":
                if "gi_methods" in form:
                    atk["methods"] = list(form["gi_methods"])
                for key, fkey in (("labels", "gi_labels"), ("init", "gi_init"),
                                  ("average_individual", "average_individual"),
                                  ("success_ssim", "success_ssim")):
                    if form.get(fkey) is not None:
                        atk[key] = form[fkey]
                mp = dict(atk.get("matching_params") or {})
                for key, fkey, cast in (("iterations", "matching_iterations", int),
                                        ("opt_lr", "matching_lr", float), ("tv", "matching_tv", float),
                                        ("objective", "matching_objective", str)):
                    if form.get(fkey) is not None and form.get(fkey) != "":
                        mp[key] = cast(form[fkey])
                if mp:
                    atk["matching_params"] = mp
            if name in ("model_inversion", "gradient_inversion") and form.get("controls") is not None:
                atk["controls"] = bool(form["controls"])
            out["attack"] = atk
    return out


ISOLATION_NEEDS_FIXED = (
    "observação agregada sem modelo global fixo: o ataque usa o delta do alvo isolado dos agregados "
    "(pinv(P) A), o que só funciona se cada cliente mandar o mesmo delta em todas as rodadas. Com o "
    "modelo mudando, o isolamento falha e o ataque fica sem sinal. Marque Congelar modelo global após "
    "a rodada (ex.: 30) e use mais rodadas que isso")


def validate_config(cfg: dict) -> tuple[list[str], list[str]]:
    """(erros, avisos). Erros impedem a execução; avisos apontam condições do ataque."""
    errors: list[str] = []
    warnings: list[str] = []
    n = cfg["data"]["num_clients"]
    server = cfg.get("server", {})
    part = cfg.get("participation", {})
    defense = (cfg.get("defense") or {}).get("name", "none")
    attack = (cfg.get("attack") or {}).get("name", "none")
    obs = server.get("observation", "individual")

    model = cfg.get("model") or {}
    mname = model.get("name", "mlp")
    if mname not in MODELS:
        errors.append(f"modelo desconhecido: {mname}")
    if mname == "cnn":
        chans = model.get("channels", [8, 16])
        if not chans:
            errors.append("a CNN precisa de ao menos uma camada convolucional")
        elif 28 // (2 ** len(chans)) < 1:
            errors.append("convoluções demais: cada MaxPool divide o lado por 2 (28 -> 14 -> 7 -> 3 -> 1)")
        if attack == "gradient_inversion" and "analytic" in (cfg["attack"].get("methods") or GI_DEFAULT_METHODS):
            warnings.append("CNN: o ataque analítico exige camada densa na entrada e não se aplica "
                            "(registra zero candidatos); o casamento de atualização funciona")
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
    dp = ((cfg.get("defense") or {}).get("dp") or {}) if defense == "dp_local" else {}
    if dp.get("clip_norm") is not None and dp.get("convention", "relative_delta") == "absolute":
        warnings.append("com convenção absolute o ruído N(0, noise_scale) não depende do recorte; o "
                        "recorte só limita a norma do delta antes do ruído")
    if server.get("keep_global_fixed"):
        warnings.append("modelo global fixo: o servidor descarta os agregados e a rede não aprende (a acurácia "
                        "fica a do modelo inicial, por construção). Para treinar e depois atacar, desmarque e "
                        "use freeze_after_round")
    if defense == "secure_agg" and obs == "individual":
        warnings.append("com agregação segura o servidor só vê o agregado: observação individual não tem efeito")
    if n < 2:
        errors.append("são necessários ao menos 2 clientes")
    if cfg["training"]["rounds"] < 1:
        errors.append("rounds deve ser >= 1")
    if cfg["data"]["partition"] == "iid" and n * cfg["data"].get("samples_per_client", 0) > 60000:
        errors.append("partição iid pede mais amostras do que o MNIST tem (60000)")
    if part.get("mode") in ("random", "rotation") and part.get("subset_size", n) > n:
        errors.append("subset_size maior que o número de clientes")
    if defense == "he_ckks" and obs != "aggregate":
        errors.append("he_ckks exige server.observation = aggregate")
    if attack == "contribution_isolation":
        if obs != "aggregate" and defense == "none":
            warnings.append("isolamento sobre observação individual é trivial (servidor vê cada delta)")
        if not server.get("keep_global_fixed", False) and not server.get("freeze_after_round"):
            warnings.append("sem keep_global_fixed ou freeze_after_round a condição 1 do ataque não vale")
        if part.get("mode") == "full" and not server.get("active_composition", False):
            warnings.append("participação completa: P tem posto 1, o isolamento deve falhar (controle negativo)")
    if attack in ("contribution_isolation", "model_inversion", "gradient_inversion"):
        t = cfg["attack"].get("target_client", 0)
        if t is not None and not 0 <= t < n:
            errors.append(f"target_client {t} fora de 0..{n - 1}")
    if attack == "model_inversion":
        regime = cfg["attack"].get("regime", "auto")
        if obs == "aggregate" and regime == "individual":
            errors.append("regime individual exige server.observation = individual")
        if obs == "aggregate" and not (
            server.get("keep_global_fixed", False) or server.get("freeze_after_round")
        ):
            warnings.append(ISOLATION_NEEDS_FIXED)
        if cfg["attack"].get("controls", True) is False:
            warnings.append("sem controles não é possível separar sinal do cliente de efeito do modelo global")
        if not cfg["attack"].get("methods", ["loss", "naive"]):
            errors.append("selecione ao menos um método de inversão")
    if attack == "gradient_inversion":
        atk = cfg["attack"]
        if not atk.get("methods", GI_DEFAULT_METHODS):
            errors.append("selecione ao menos um método de inversão de gradientes")
        if obs == "aggregate" and not (server.get("keep_global_fixed") or server.get("freeze_after_round")):
            warnings.append(ISOLATION_NEEDS_FIXED)
        if atk.get("labels") == "known":
            warnings.append("labels=known é um oráculo (limite superior do atacante), não um atacante realista")
        if (cfg.get("model") or {}).get("name") == "lora_mlp" and atk.get("labels", "inferred") == "inferred":
            warnings.append("LoRA sem viés treinável: rótulos não inferíveis pela regra do iDLG; o ataque "
                            "passa a otimizá-los (labels_effective = optimize)")
        bs = cfg["data"].get("batch_size", 16)
        if bs < cfg["data"].get("samples_per_client", 0):
            warnings.append("batch_size menor que as amostras do cliente: o treino simulado pelo atacante "
                            "é aproximado (ordem dos minilotes desconhecida)")
        if (cfg.get("training") or {}).get("momentum"):
            errors.append("a inversão de gradientes supõe SGD sem momento no treino local")
        if "imprint" in (atk.get("methods") or []):
            if not server.get("model_manipulation"):
                errors.append("o método imprint é de servidor que adultera o modelo: marque Adulterar o "
                              "modelo enviado (server.model_manipulation)")
            if not (server.get("keep_global_fixed") or server.get("freeze_after_round")):
                errors.append("o método imprint exige modelo congelado (freeze_after_round): o servidor envia "
                              "o modelo adulterado nas rodadas congeladas")
            if mname != "mlp":
                errors.append("o método imprint exige MLP (primeira camada densa seguida de outra densa)")
            elif model.get("activation", "relu") != "relu":
                errors.append("o método imprint exige ativação relu (cada neurônio liga acima de um limiar)")
    if server.get("model_manipulation") and "imprint" not in ((cfg.get("attack") or {}).get("methods") or []):
        warnings.append("adulterar o modelo só tem efeito com o método imprint do ataque gradient_inversion")
    if part.get("mode") == "batch_partition":
        if part.get("group_size", 2) > n:
            errors.append("group_size maior que o número de clientes")
        if server.get("active_composition"):
            warnings.append("com composição ativa o servidor ignora a seleção por lotes (a defesa só vale "
                            "contra servidor que segue o protocolo)")
    active_attacks = ("contribution_isolation", "model_inversion", "gradient_inversion")
    if server.get("active_composition") and attack not in active_attacks:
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
    """Tabela das execuções (uma linha por diretório com summary.json), mais recentes primeiro."""
    cols = ["run", "name", "seed", "rounds", "defense", "attack", "final_accuracy",
            "P_rank", "mean_rel_l2", "mean_ssim_loss", "mean_ssim_naive", "gain_ssim_loss",
            "analytic_ssim", "matching_ssim", "analytic_recovered_frac", "matching_recovered_frac",
            "mia_auc", "mia_auc_control"]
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
                "P_rank": att.get("P_rank"),
                "mean_rel_l2": att.get("mean_rel_l2_post", att.get("recovery_rel_l2_post")),
                "mean_ssim_loss": att.get("mean_ssim_loss"),
                "mean_ssim_naive": att.get("mean_ssim_naive"),
                "gain_ssim_loss": att.get("gain_ssim_loss"),
                "analytic_ssim": att.get("analytic_ssim"),
                "matching_ssim": att.get("matching_ssim"),
                "analytic_recovered_frac": att.get("analytic_recovered_frac"),
                "matching_recovered_frac": att.get("matching_recovered_frac"),
                "mia_auc": att.get("mia_auc"),
                "mia_auc_control": att.get("mia_auc_control"),
            }
        )
    df = pd.DataFrame(rows, columns=cols)
    return df.sort_values("run", ascending=False).reset_index(drop=True)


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


def isolation_table(attack: dict) -> pd.DataFrame:
    """Recuperação por cliente (isolamento): erro relativo L2 e cosseno."""
    rows = [{"cliente": int(cid), **vals} for cid, vals in (attack.get("per_client") or {}).items()]
    return pd.DataFrame(rows).sort_values("cliente").reset_index(drop=True) if rows else pd.DataFrame()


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
