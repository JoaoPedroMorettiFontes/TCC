"""Varredura: configurações em que a inversão de gradientes fica mais visível.

Roda execuções curtas (aquecimento + congelamento, regime individual) variando capacidade,
amostras por cliente, épocas locais, ativação e o casamento. Grava uma linha JSON por execução.
uso: python scripts/sweep_vitrine.py ETAPA SAIDA.jsonl [processos]
Etapas: A analítico (h x n x épocas), B casamento, C pertencimento, D imprint por lote,
E referência passiva da D. Resultados resumidos no guia (seções 6.10 e 6.11); os dados versionados
ficam em notes/varreduras/ (um arquivo por etapa) e scripts/fig_imprint_lote.py gera a figura
do imprint a partir das etapas D e E.
"""
import itertools
import json
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

KEYS = ("analytic_ssim", "analytic_recovered_frac", "analytic_exact_frac", "analytic_num_candidates",
        "analytic_recovered_frac_control", "matching_ssim", "matching_recovered_frac",
        "matching_recovered_frac_control", "matching_psnr", "imprint_recovered_frac",
        "imprint_exact_frac", "imprint_ssim", "gain_imprint_ssim", "gain_analytic_ssim",
        "gain_matching_ssim", "mia_auc", "mia_auc_control", "label_errors", "blank_ssim",
        "blank_best_ssim", "blank_recovered_frac")


def job(spec):
    import torch
    torch.set_num_threads(1)
    import yaml
    from evaluation.suite import apply_overrides
    from experiments.runner import run_experiment
    from experiments import catalog
    base = yaml.safe_load(catalog.find_file("gradient_inversion").read_text(encoding="utf-8"))
    cfg = apply_overrides(base, spec["set"])
    tmp = tempfile.mkdtemp(prefix="sweep_")
    cfg["experiment"].update(name="sweep", output_root=tmp, seed=spec["seed"])
    t = time.time()
    try:
        s = run_experiment(cfg)
        att = s["attack"]
        row = {k: (float(att[k]) if isinstance(att.get(k), (int, float)) else att.get(k)) for k in KEYS if k in att}
        row["acc"] = s["final"].get("accuracy")
    except Exception as e:  # noqa: BLE001
        row = {"error": repr(e)[:300]}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    row.update(name=spec["name"], seed=spec["seed"], t=round(time.time() - t, 1), set=spec["set"])
    return row


def stage_a():
    """Analítico: capacidade x amostras x épocas locais."""
    for h, n, ep in itertools.product([100, 256, 512, 1024], [4, 8, 16, 32], [1, 5]):
        yield {"name": f"A_h{h}_n{n}_ep{ep}", "set": {
            "model.hidden_dims": [h], "data.samples_per_client": n, "data.batch_size": n,
            "training.local_epochs": ep, "attack.methods": ["analytic"]}}


def stage_b():
    """Casamento: inicialização x iterações x amostras x ativação (h fixo)."""
    for n, init, it, act in itertools.product([4, 8, 16], ["random", "analytic"], [500, 2000],
                                              ["relu", "sigmoid"]):
        yield {"name": f"B_n{n}_{init}_it{it}_{act}", "set": {
            "model.hidden_dims": [256], "model.activation": act, "data.samples_per_client": n,
            "data.batch_size": n, "attack.init": init, "attack.matching_params.iterations": it}}


def stage_c():
    """Pertencimento: sobreajuste local (épocas e lr) com poucas amostras."""
    for n, ep, lr in itertools.product([16, 32, 64], [5, 20, 50], [0.1, 0.3]):
        yield {"name": f"C_n{n}_ep{ep}_lr{lr}", "set": {
            "model.hidden_dims": [256], "data.samples_per_client": n, "data.batch_size": n,
            "training.local_epochs": ep, "training.lr": lr, "attack.methods": ["analytic"]}}


def stage_d():
    """Servidor passivo (analítico) x que adultera o modelo (imprint) conforme o lote cresce."""
    for n, ep in itertools.product([16, 64, 128, 256], [1, 5]):
        yield {"name": f"D_n{n}_ep{ep}", "set": {
            "data.num_clients": 20, "data.samples_per_client": n, "data.batch_size": n,
            "data.partition": "iid", "model.hidden_dims": [512], "training.rounds": 41,
            "training.local_epochs": ep, "server.freeze_after_round": 40,
            "server.model_manipulation": True, "attack.methods": ["analytic", "imprint"]}}


def stage_e():
    """Referência passiva honesta para a D: mesmo cenário, modelo NÃO adulterado, analítico."""
    for n, ep in itertools.product([16, 64, 128, 256], [1, 5]):
        yield {"name": f"E_n{n}_ep{ep}", "set": {
            "data.num_clients": 20, "data.samples_per_client": n, "data.batch_size": n,
            "data.partition": "iid", "model.hidden_dims": [512], "training.rounds": 41,
            "training.local_epochs": ep, "server.freeze_after_round": 40,
            "attack.methods": ["analytic"]}}


def main():
    stage, out = sys.argv[1], Path(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    seeds = [1, 2]
    specs = [dict(s, seed=sd) for s in {"A": stage_a, "B": stage_b, "C": stage_c, "D": stage_d, "E": stage_e}[stage]() for sd in seeds]
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # linha truncada por uma interrupção: refaz
                continue
            if "error" not in r:
                done.add((r["name"], r["seed"]))
    specs = [s for s in specs if (s["name"], s["seed"]) not in done]
    print(len(specs), "execuções", flush=True)
    with ProcessPoolExecutor(workers) as ex, open(out, "a", encoding="utf-8") as fh:
        futs = [ex.submit(job, s) for s in specs]
        for f in as_completed(futs):
            r = f.result()
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            print(r["name"], r["seed"], r.get("t"), {k: round(v, 3) for k, v in r.items()
                                                     if isinstance(v, float) and k != "t"}, flush=True)


if __name__ == "__main__":
    main()
