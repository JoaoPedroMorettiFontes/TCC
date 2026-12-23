"""Ataque do núcleo no catálogo (experiments/catalog.py) e peças que as extensões reaproveitam.

O núcleo tem um ataque, a inversão de modelo; os demais ficam em plugins/, cada um registrado pela
própria extensão. TARGET, CONTROLS, REGIME, fixed_model e ISOLATION_NEEDS_FIXED são os campos e
textos comuns a ataques sobre a atualização de um cliente.

Os padrões declarados em cada Param são os que o código usa quando a chave falta no YAML.
"""

from __future__ import annotations

from attacks.common import NO_ISOLATION
from attacks.model_inversion import ModelInversionAttack
from experiments import catalog
from experiments.catalog import Param, register_attack

ISOLATION_NEEDS_FIXED = (
    "observação agregada sem modelo global fixo: o ataque usa o delta do alvo isolado dos agregados "
    "(pinv(P) A), o que só funciona se cada cliente mandar o mesmo delta em todas as rodadas. Com o "
    "modelo mudando, o isolamento falha e o ataque fica sem sinal. Marque Congelar modelo global após "
    "a rodada (ex.: 30) e use mais rodadas que isso")

TARGET = Param("target_client", "Cliente-alvo", "int", 0, min=0, max=999,
               help="cliente cuja contribuição o servidor tenta recuperar")
CONTROLS = Param("controls", "Rodar controles (outro cliente, imagem em branco)", "bool", True,
                 help="sem controles não se separa o sinal do cliente do efeito do modelo global")
REGIME = Param("regime", "Regime de observação", "choice", "auto", choices=("auto", "individual", "aggregate"),
               advanced=True, help="auto: individual se o servidor vê cada delta, senão o delta isolado "
                                   "dos agregados")


PARTIAL_TARGET_HIDDEN = (
    "o cliente-alvo não está entre os clientes que o servidor vê: o delta dele só aparece se ele for o único "
    "escondido em alguma rodada (agregado menos os visíveis)")


def fixed_model(server: dict) -> bool:
    return bool(server.get("keep_global_fixed") or server.get("freeze_after_round"))


def update_access(cfg: dict) -> str:
    """Como o servidor chega ao delta do alvo: "individual" (em claro), "partial" (parcial, alvo
    escondido) ou "aggregate" (só a soma)."""
    server = cfg.get("server") or {}
    obs = server.get("observation", "individual")
    if obs == "partial":
        target = int((cfg.get("attack") or {}).get("target_client") or 0)
        return "individual" if target in [int(c) for c in server.get("visible_clients") or []] else "partial"
    comp = (catalog.defenses(True) if obs == "individual" else {}).get((cfg.get("defense") or {}).get("name"))
    return "aggregate" if comp is not None and comp.hides_individual else obs


def access_warnings(cfg: dict, isolates: bool = True) -> list[str]:
    """Avisos comuns a ataques sobre o delta de um cliente quando o servidor não o vê em claro."""
    access = update_access(cfg)
    if access == "individual" or fixed_model(cfg.get("server") or {}):
        return []
    if access == "partial":
        return [PARTIAL_TARGET_HIDDEN + (". Com mais de um escondido, congele o modelo para isolá-lo entre rodadas"
                                         if isolates else "")]
    return [ISOLATION_NEEDS_FIXED]


def _validate_model_inversion(cfg: dict):
    errors, warnings = [], []
    atk, server = cfg["attack"], cfg.get("server") or {}
    obs = update_access(cfg)
    regime = atk.get("regime", "auto")
    if obs == "aggregate" and regime == "individual":
        errors.append("regime individual exige server.observation = individual")
    isolates = catalog.provider("isolate_updates") is not None
    if regime == "aggregate" and not isolates:
        errors.append(f"regime aggregate indisponível: {NO_ISOLATION}")
    if obs == "aggregate" and regime == "auto" and not isolates:
        warnings.append("servidor só vê agregados e nenhuma extensão ligada os separa: o ataque inverte o "
                        "modelo global (regime global)")
    elif obs == "aggregate" and regime != "global" and not fixed_model(server):
        warnings.append(ISOLATION_NEEDS_FIXED + ", ou use o regime global, que inverte o próprio modelo global")
    elif obs == "partial" and regime != "global":
        warnings += access_warnings(cfg, isolates)
    if atk.get("controls", True) is False:
        warnings.append("sem controles não é possível separar sinal do cliente de efeito do modelo global")
    if not atk.get("methods", ["loss", "naive"]):
        errors.append("selecione ao menos um método de inversão")
    return errors, warnings


def _summary_model_inversion(att: dict) -> str:
    parts = [f"regime={att.get('regime')}"]
    for method in ("loss", "naive"):
        if att.get(f"mean_ssim_{method}") is not None:
            parts.append(f"SSIM {method}={att[f'mean_ssim_{method}']:.3f}")
        if att.get(f"mean_corr_class_{method}") is not None:
            parts.append(f"correlação com a classe {method}={att[f'mean_corr_class_{method}']:.2f}")
    return " ".join(parts)


@register_attack(
    "model_inversion",
    label="Inversão de modelo (loss-based e naive)",
    description="Gera, para cada classe, a imagem que o modelo mais associa a ela, partindo do modelo do "
                "cliente-alvo (modelo global mais o delta dele) ou do próprio modelo global. Mostra o que "
                "o modelo aprendeu sobre a classe, não amostras de treino; o controle inverte o modelo "
                "sem a contribuição do cliente.",
    references="Fredrikson et al. [11]; variantes loss-based e naive avaliadas em [12]",
    params=(
        TARGET,
        Param("methods", "Métodos de inversão", "multichoice", ["loss", "naive"], choices=("loss", "naive")),
        Param("target_classes", "Classes-alvo (vazio = todas)", "multichoice", [], choices=tuple(range(10)),
              optional=True),
        Param("loss_params.iterations", "Iterações do loss-based", "int", 3000, min=10, max=20000),
        Param("loss_params.learning_rate", "Taxa do loss-based", "float", 0.01, min=1e-5, max=1.0,
              advanced=True),
        Param("naive_params.max_iterations", "Iterações máximas do naive", "int", 3000, min=10, max=20000,
              advanced=True),
        Param("regime", "O que é invertido", "choice", "auto",
              choices=("auto", "individual", "aggregate", "global"),
              help="individual: o modelo do cliente (global + delta visto em claro); aggregate: o mesmo, com "
                   "o delta isolado dos agregados (exige extensão de isolamento); global: o modelo global, "
                   "que o servidor sempre tem; auto: o primeiro disponível, nessa ordem"),
        CONTROLS,
    ),
    validate=_validate_model_inversion,
    summarize=_summary_model_inversion,
    interface="attacks.model_inversion.interface",
    analysis="attacks.model_inversion.analysis",
    short="inversão de modelo",
    highlights=("mean_ssim_loss", "mean_ssim_loss_control", "gain_ssim_loss", "mean_ssim_naive",
                "mean_ssim_blank", "mean_corr_class_loss", "mean_corr_class_naive"),
    proposes_participants=True,
)
def _build_model_inversion(cfg: dict, ctx):
    return ModelInversionAttack(
        model_fn=ctx.model_fn,
        target_client=cfg.get("target_client", 0),
        target_classes=cfg.get("target_classes"),
        methods=tuple(cfg.get("methods", ("loss", "naive"))),
        regime=cfg.get("regime", "auto"),
        seed=ctx.seed,
        loss_params=cfg.get("loss_params"),
        naive_params=cfg.get("naive_params"),
        controls=cfg.get("controls", True),
    )
