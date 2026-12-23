"""Extensão: inversão de gradientes e inferência de pertencimento sobre o delta de um cliente.

Usa o delta visto em claro ou, se houver extensão que isole contribuições, o delta isolado dos
agregados (attacks/common.py, UpdateCollector).

Conteúdo: attack.py (o ataque), update_matching.py (analítico, casamento e avaliação),
imprint.py (servidor que adultera o modelo), membership.py (pertencimento), interface.py (painéis
de tela), configs/, suites/ e tests/.
"""

from __future__ import annotations

from attacks.catalogo import CONTROLS, REGIME, TARGET, access_warnings, fixed_model
from experiments.catalog import Param, register_attack

from .attack import GradientInversionAttack
from .update_matching import SSIM_WINDOWS

__all__ = ["GradientInversionAttack"]

GI_DEFAULT_METHODS = ["analytic", "matching"]  # imprint exige servidor que adultera o modelo


def _validate_gradient_inversion(cfg: dict):
    errors, warnings = [], []
    atk, server = cfg["attack"], cfg.get("server") or {}
    model = cfg.get("model") or {}
    mname = model.get("name", "mlp")
    methods = atk.get("methods", GI_DEFAULT_METHODS)
    if not methods:
        errors.append("selecione ao menos um método de inversão de gradientes")
    if mname == "cnn" and "analytic" in (methods or []):
        warnings.append("CNN: o ataque analítico exige camada densa na entrada e não se aplica "
                        "(registra zero candidatos); o casamento de atualização funciona")
    warnings += access_warnings(cfg)
    if atk.get("labels") == "known":
        warnings.append("labels=known é um oráculo (limite superior do atacante), não um atacante realista")
    if mname == "lora_mlp" and atk.get("labels", "inferred") == "inferred":
        warnings.append("LoRA sem viés treinável: rótulos não inferíveis pelo viés da saída; o ataque "
                        "passa a otimizá-los (labels_effective = optimize)")
    data = cfg.get("data") or {}
    if data.get("batch_size", 16) < data.get("samples_per_client", 0):
        warnings.append("batch_size menor que as amostras do cliente: o treino simulado pelo atacante "
                        "é aproximado (ordem dos minilotes desconhecida)")
    if (cfg.get("training") or {}).get("momentum"):
        errors.append("a inversão de gradientes supõe SGD sem momento no treino local")
    if "imprint" in (methods or []):
        if not server.get("model_manipulation"):
            errors.append("o método imprint é de servidor que adultera o modelo: marque Adulterar o "
                          "modelo enviado (server.model_manipulation)")
        if not fixed_model(server):
            errors.append("o método imprint exige modelo congelado (freeze_after_round): o servidor envia "
                          "o modelo adulterado nas rodadas congeladas")
        if mname != "mlp":
            errors.append("o método imprint exige MLP (primeira camada densa seguida de outra densa)")
        elif model.get("activation", "relu") != "relu":
            errors.append("o método imprint exige ativação relu (cada neurônio liga acima de um limiar)")
    elif server.get("model_manipulation"):
        warnings.append("adulterar o modelo só tem efeito com o método imprint do ataque gradient_inversion")
    return errors, warnings


def _summary_gradient_inversion(att: dict) -> str:
    parts = [f"regime={att.get('regime')}"]
    for method in ("analytic", "matching", "imprint"):
        frac = att.get(f"{method}_recovered_frac")
        if frac is not None:
            ctrl = att.get(f"{method}_recovered_frac_control")
            parts.append(f"{method}: recuperadas={frac:.2f}" + (f" (controle {ctrl:.2f})" if ctrl is not None else ""))
    if att.get("mia_auc") is not None:
        ctrl = att.get("mia_auc_control")
        parts.append(f"AUC pertencimento={att['mia_auc']:.3f}" + (f" (controle {ctrl:.3f})" if ctrl is not None else ""))
    return " ".join(parts)


@register_attack(
    "gradient_inversion",
    label="Inversão de gradientes (analítico, casamento, imprint)",
    description="Reconstrói as amostras de treino do cliente-alvo a partir do delta dele (visto em "
                "claro ou isolado dos agregados). Analítico: razão dW/db da primeira camada densa. "
                "Casamento: otimiza um lote fictício cujo treino local simulado reproduz o delta. "
                "Imprint: servidor que adultera a primeira camada para separar as amostras por "
                "brilho. Mede também a inferência de pertencimento pela perda.",
    references="Phong et al. [7]; Zhu et al. (DLG) [4]; Geiping et al. [5]; Fowl et al. [18]; "
               "rótulos: Geng et al. [44], Dimitrov et al. [45]; pertencimento: Yeom et al. [23]",
    params=(
        TARGET,
        Param("methods", "Métodos", "multichoice", GI_DEFAULT_METHODS, choices=("analytic", "matching", "imprint"),
              help="imprint exige Adulterar o modelo enviado e congelamento"),
        Param("labels", "Rótulos do atacante", "choice", "inferred", choices=("inferred", "known", "optimize"),
              help="inferred: contagens pelo viés da saída; known: oráculo (limite superior); "
                   "optimize: rótulos suaves (DLG)"),
        Param("init", "Início do casamento", "choice", "random", choices=("random", "analytic"),
              help="analytic: começa nos candidatos do ataque analítico"),
        Param("matching_params.iterations", "Iterações do casamento", "int", 1000, min=10, max=50000),
        Param("average_individual", "Média das observações repetidas (modelo fixo)", "bool", False),
        CONTROLS,
        REGIME,
        Param("matching_params.restarts", "Inícios independentes do casamento", "int", 1, min=1, max=64,
              advanced=True, help="fica o de menor perda de casamento (o servidor a calcula)"),
        Param("matching_params.opt_lr", "Taxa do Adam", "float", 0.1, min=1e-4, max=1.0, advanced=True),
        Param("matching_params.tv", "Peso da variação total", "float", 1e-3, min=0.0, max=1.0, advanced=True,
              help="prior de imagem suave"),
        Param("matching_params.objective", "Objetivo do casamento", "choice", "cosine_layer",
              choices=("cosine_layer", "cosine", "l2"), advanced=True,
              help="cosine_layer: 1 - cosseno por tensor (padrão); cosine: um cosseno sobre o delta "
                   "inteiro, como em [5]; l2: como no DLG"),
        Param("matching_params.signed", "Gradiente com sinal (como em [5])", "bool", False, advanced=True),
        Param("success_ssim", "SSIM mínimo para contar como recuperada", "float", 0.5, min=0.05, max=1.0,
              advanced=True),
        Param("ssim_window", "Janela da SSIM", "choice", "uniform7", choices=SSIM_WINDOWS, advanced=True,
              help="uniform7: janela uniforme 7x7 (scikit-image); gaussian11: gaussiana 11x11 de Wang et al. [39]"),
        Param("imprint_row_noise", "Ruído nas linhas do modelo adulterado", "float", 0.0, min=0.0, max=100.0,
              advanced=True, help="só com o método imprint: disfarça a primeira camada fabricada"),
    ),
    validate=_validate_gradient_inversion,
    summarize=_summary_gradient_inversion,
    interface=f"{__name__}.interface",
    analysis=f"{__name__}.analysis",
    short="inversão de gradientes",
    highlights=("recovery_rel_l2_post", "analytic_ssim", "analytic_recovered_frac", "matching_ssim",
                "matching_recovered_frac", "imprint_recovered_frac", "mia_auc", "mia_auc_control"),
    proposes_participants=True,
    manipulates_model=True,
)
def _build_gradient_inversion(cfg: dict, ctx):
    return GradientInversionAttack(
        model_fn=ctx.model_fn,
        target_client=cfg.get("target_client", 0),
        methods=tuple(cfg.get("methods", GI_DEFAULT_METHODS)),
        regime=cfg.get("regime", "auto"),
        seed=ctx.seed,
        control_client=cfg.get("control_client"),
        controls=cfg.get("controls", True),
        matching_params=cfg.get("matching_params"),
        labels=cfg.get("labels", "inferred"),
        init=cfg.get("init", "random"),
        success_ssim=cfg.get("success_ssim", 0.5),
        average_individual=cfg.get("average_individual", False),
        imprint_row_noise=cfg.get("imprint_row_noise", 0.0),
        ssim_window=cfg.get("ssim_window", "uniform7"),
    )
