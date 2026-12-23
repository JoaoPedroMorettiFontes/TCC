"""Extensão: isolamento de contribuições individuais por observações de várias rodadas.

Além do ataque, oferece ao resto da plataforma a capacidade "isolate_updates": com ela, qualquer
ataque sobre o delta de um cliente passa a funcionar quando o servidor só vê agregados (regime
aggregate). Sem esta pasta, esses ataques continuam valendo para o servidor que vê cada delta.

Conteúdo: attack.py (o ataque), interface.py (painéis de tela), configs/, suites/ e tests/.
"""

from __future__ import annotations

from attacks.catalogo import TARGET, fixed_model
from experiments.catalog import register_attack

from .attack import ContributionIsolationAttack

__all__ = ["ContributionIsolationAttack"]


def _validate_isolation(cfg: dict):
    warnings = []
    server, part = cfg.get("server") or {}, cfg.get("participation") or {}
    defense = (cfg.get("defense") or {}).get("name", "none")
    if server.get("observation", "individual") == "individual" and defense == "none":
        warnings.append("isolamento sobre observação individual é trivial (servidor vê cada delta)")
    if not fixed_model(server):
        warnings.append("sem keep_global_fixed ou freeze_after_round a condição 1 do ataque não vale")
    if part.get("mode", "full") == "full" and not server.get("active_composition", False):
        warnings.append("participação completa: P tem posto 1, o isolamento deve falhar (controle negativo)")
    return [], warnings


def _summary_isolation(att: dict) -> str:
    line = f"posto(P)={att.get('P_rank')} cond(P)={att.get('P_condition')}"
    if att.get("mean_rel_l2_post") is not None:
        line += f" rel_l2 médio={att['mean_rel_l2_post']:.4f}"
    return line


@register_attack(
    "contribution_isolation",
    label="Isolamento multi-rodada",
    description="Recupera o delta de cada cliente a partir dos agregados de várias rodadas, "
                "G_hat = pinv(P) A, quando o modelo global fica fixo e a matriz de participação P "
                "tem posto completo. Funciona sob agregação segura e cifra homomórfica, que só "
                "escondem cada envio isolado.",
    references="So et al. [14] (P conhecida); Lam et al. [13] (P desconhecida)",
    params=(TARGET,),
    validate=_validate_isolation,
    summarize=_summary_isolation,
    provides=("isolate_updates",),
    interface=f"{__name__}.interface",
    analysis=f"{__name__}.analysis",
    short="isolamento multi-rodada\\nG_hat = pinv(P) A",
    highlights=("P_rank", "P_condition", "mean_rel_l2_post"),
    proposes_participants=True,
)
def _build_isolation(cfg: dict, ctx):
    # start_round: o runner define pelo congelamento (o servidor sabe quando congelou)
    return ContributionIsolationAttack(target_client=cfg.get("target_client", 0))
