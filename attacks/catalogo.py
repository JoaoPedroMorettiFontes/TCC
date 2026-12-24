"""Ataques do núcleo no catálogo (experiments/catalog.py) e peças que as extensões reaproveitam.

O núcleo tem dois ataques de inversão de modelo, o loss-based e o naive; os demais ficam em plugins/,
cada um registrado pela própria extensão. TARGET, CONTROLS, REGIME, fixed_model e ISOLATION_NEEDS_FIXED são os campos e
textos comuns a ataques sobre a atualização de um cliente.

Os padrões declarados em cada Param são os que o código usa quando a chave falta no YAML.
"""

from __future__ import annotations

from attacks.common import NO_ISOLATION
from attacks.model_inversion import LossBasedAttack, NaiveAttack, PairedInversions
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


# --------------------------------------------------------------------------- inversão de modelo
# campos, regras e resumo comuns aos dois ataques; o que é de cada um está no registro dele
CLASSES = Param("target_classes", "Classes-alvo (vazio = todas)", "multichoice", [], choices=tuple(range(10)),
                optional=True)
INVERTED = Param("regime", "O que é invertido", "choice", "auto", choices=("auto", "individual", "aggregate", "global"),
                 help="individual: o modelo do cliente (global + delta visto em claro); aggregate: o mesmo, com "
                      "o delta isolado dos agregados (exige extensão de isolamento); global: o modelo global, "
                      "que o servidor sempre tem; auto: o primeiro disponível, nessa ordem")
WITHOUT_CLIENT = Param("controls", "Rodar controles (modelo sem o cliente, imagem em branco)", "bool", True,
                       help="repete o ataque no modelo global sem a contribuição do cliente; sem isso não se separa o "
                            "que vem do cliente do que o modelo já sabia")
WHAT_IT_SHOWS = ("Mostra o que o modelo aprendeu sobre a classe, não amostras de treino; o controle inverte o modelo "
                 "sem a contribuição do cliente.")


def _validate_inversion(cfg: dict):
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
    return errors, warnings


def _summary_inversion(att: dict) -> str:
    parts = [f"regime={att.get('regime')}"]
    for key, label in (("loss", "loss-based"), ("naive", "naive")):
        if att.get(f"mean_ssim_{key}") is not None:
            parts.append(f"{label}: SSIM={att[f'mean_ssim_{key}']:.3f}")
        if att.get(f"mean_corr_class_{key}") is not None:
            parts.append(f"correlação com a classe={att[f'mean_corr_class_{key}']:.2f}")
    return " ".join(parts)


def _common(cfg: dict, ctx) -> dict:
    """Argumentos de ModelInversionBase a partir do bloco attack do YAML."""
    return dict(model_fn=ctx.model_fn, target_client=cfg.get("target_client", 0),
                target_classes=cfg.get("target_classes"), regime=cfg.get("regime", "auto"), seed=ctx.seed,
                controls=cfg.get("controls", True))


def _options(cfg: dict, component: str) -> dict:
    """Opções do algoritmo presentes no bloco: os parâmetros do registro que não são comuns aos dois."""
    shared = {p.key for p in (TARGET, CLASSES, INVERTED, WITHOUT_CLIENT)}
    return {p.key: cfg[p.key] for p in catalog.find("attack", component).params
            if p.key not in shared and p.key in cfg}


def _highlights(key: str) -> tuple:
    return (f"mean_corr_class_{key}", f"mean_corr_class_{key}_control", f"mean_ssim_{key}", f"mean_ssim_{key}_control",
            f"gain_ssim_{key}", "mean_ssim_blank")


@register_attack(
    "loss_based",
    label="Inversão de modelo loss-based",
    description="Gera a imagem que o modelo mais associa a cada classe, partindo de uma imagem vazia e ajustando os "
                "pixels pelo gradiente da perda (usa os pesos do modelo). " + WHAT_IT_SHOWS,
    references="Fredrikson et al. [11, seção 5.2]; variante avaliada em [12]",
    params=(
        TARGET,
        CLASSES,
        Param("iterations", "Iterações", "int", 3000, min=10, max=100000),
        Param("learning_rate", "Taxa de aprendizado do ataque", "float", 0.01, min=1e-5, max=1.0),
        Param("momentum", "Momento", "float", 0.0, min=0.0, max=0.999, advanced=True,
              help="0 reproduz o código de [12], que declara momento 0,9 mas não o aplica"),
        INVERTED,
        WITHOUT_CLIENT,
    ),
    validate=_validate_inversion,
    summarize=_summary_inversion,
    interface="attacks.model_inversion.interface:LOSS_BASED",
    analysis="attacks.model_inversion.analysis",
    short="loss-based",
    highlights=_highlights("loss"),
    proposes_participants=True,
)
def _build_loss_based(cfg: dict, ctx):
    return LossBasedAttack(params=_options(cfg, "loss_based"), **_common(cfg, ctx))


@register_attack(
    "naive",
    label="Inversão de modelo naive",
    description="Gera a imagem que o modelo mais associa a cada classe mudando pixels ao acaso e ficando com as "
                "mudanças que não diminuem a confiança do modelo (só consulta a saída, sem gradiente). " + WHAT_IT_SHOWS,
    references="avaliado em [12]",
    params=(
        TARGET,
        CLASSES,
        Param("max_iterations", "Iterações máximas", "int", 3000, min=10, max=100000,
              help="3000 é o valor de [12]; com 10000 o desenho costuma sair bem mais nítido"),
        Param("perturbation_pixels", "Pixels perturbados por passo", "int", 30, min=1, max=784),
        Param("sigma", "Desvio da perturbação", "float", 0.02, min=1e-4, max=1.0),
        Param("init_pixels", "Pixels acesos no início", "int", 50, min=0, max=784, advanced=True),
        Param("target_certainty", "Confiança em que a busca para", "float", 0.999, min=0.1, max=1.0, advanced=True),
        INVERTED,
        WITHOUT_CLIENT,
    ),
    validate=_validate_inversion,
    summarize=_summary_inversion,
    interface="attacks.model_inversion.interface:NAIVE",
    analysis="attacks.model_inversion.analysis",
    short="naive",
    highlights=_highlights("naive"),
    proposes_participants=True,
)
def _build_naive(cfg: dict, ctx):
    return NaiveAttack(params=_options(cfg, "naive"), **_common(cfg, ctx))


def _validate_paired(cfg: dict):
    errors, warnings = _validate_inversion(cfg)
    if not cfg["attack"].get("methods", ["loss", "naive"]):
        errors.append("selecione ao menos um ataque em attack.methods")
    return errors, warnings


@register_attack(
    "model_inversion",
    label="Loss-based e naive sobre o mesmo modelo",
    description="Não é um ataque a mais: roda o loss-based e o naive, separados, sobre o mesmo modelo treinado. As "
                "suítes usam para comparar os dois sem treinar duas vezes.",
    references="[11, seção 5.2] e [12]",
    params=(
        TARGET,
        Param("methods", "Ataques", "multichoice", ["loss", "naive"], choices=("loss", "naive")),
        CLASSES,
        Param("loss_params.iterations", "Iterações do loss-based", "int", 3000, min=10, max=100000),
        Param("loss_params.learning_rate", "Taxa do loss-based", "float", 0.01, min=1e-5, max=1.0),
        Param("naive_params.max_iterations", "Iterações máximas do naive", "int", 3000, min=10, max=100000),
        INVERTED,
        WITHOUT_CLIENT,
    ),
    validate=_validate_paired,
    summarize=_summary_inversion,
    interface="attacks.model_inversion.interface:PAIRED",
    highlights=tuple(dict.fromkeys(_highlights("loss") + _highlights("naive"))),
    proposes_participants=True,
    combines=("loss_based", "naive"),
)
def _build_paired(cfg: dict, ctx):
    return PairedInversions(methods=tuple(cfg.get("methods", ("loss", "naive"))), loss_params=cfg.get("loss_params"),
                            naive_params=cfg.get("naive_params"), **_common(cfg, ctx))
