"""Defesas do núcleo no catálogo (experiments/catalog.py): parâmetros e validação.

Os padrões declarados em cada Param são os que o código usa quando a chave falta no YAML.
"""

from __future__ import annotations

from defenses.dp.local_dp import LocalDPDefense
from defenses.he import build_he_defense
from defenses.secure_agg import SimulatedSecureAggregation
from experiments.catalog import DefenseParts, Param, register_defense


def _validate_dp(cfg: dict):
    dp = (cfg.get("defense") or {}).get("dp") or {}
    warnings = []
    if dp.get("clip_norm") is not None and dp.get("convention", "relative_delta") == "absolute":
        warnings.append("com convenção absolute o ruído N(0, noise_scale) não depende do recorte; o "
                        "recorte só limita a norma do delta antes do ruído")
    return [], warnings


@register_defense(
    "dp_local",
    label="Ruído gaussiano no delta (DP local)",
    description="Cada cliente soma ruído gaussiano ao delta antes de enviar, com recorte L2 opcional. "
                "É uma linha de base de ruído, sem contabilidade de privacidade (sem epsilon "
                "calculado). Convenção absolute: N(0, noise_scale) nos pesos, como em [12].",
    references="Dwork e Roth [36]; Abadi et al. (DP-SGD) [37]; convenção absolute de [12]",
    params=(
        Param("dp.noise_scale", "noise_scale (sigma)", "float", 0.0, min=0.0, max=5.0),
        Param("dp.convention", "Convenção do ruído", "choice", "relative_delta",
              choices=("relative_delta", "absolute"),
              help="absolute: ruído N(0, noise_scale) nos pesos; relative_delta: sigma proporcional à "
                   "norma do delta"),
        Param("dp.clip_norm", "Recorte L2 do delta (0 = sem recorte)", "float", None, min=0.0, max=1000.0,
              optional=True, help="limita a norma do delta antes do ruído (base do DP-SGD)"),
    ),
    validate=_validate_dp,
    sends="G_i + ruído",
)
def _build_dp(cfg: dict, ctx):
    dp = cfg.get("dp", {})
    return LocalDPDefense(
        noise_scale=dp.get("noise_scale", 0.0),
        clip_norm=dp.get("clip_norm"),
        convention=dp.get("convention", "relative_delta"),
        seed=ctx.seed,
    )


@register_defense(
    "secure_agg",
    label="Agregação segura (máscaras pareadas)",
    description="Cada par de clientes soma e subtrai uma máscara comum; as máscaras se cancelam na "
                "soma e o servidor só obtém o agregado de cada rodada. A troca de chaves do protocolo "
                "não é modelada (simulação).",
    references="Bonawitz et al. [15]",
    hides_individual=True,
    sends="G_i + máscara pareada",
    short="soma mascarada",
)
def _build_secure_agg(cfg: dict, ctx):
    return DefenseParts(secure_agg=SimulatedSecureAggregation(seed=ctx.seed))


@register_defense(
    "he_ckks",
    label="Cifra homomórfica (CKKS)",
    description="Cada cliente cifra o delta com CKKS (TenSEAL); o servidor soma as cifras e a "
                "decifração colaborativa é simulada (não é FHE multichave). O servidor só obtém o "
                "agregado decifrado.",
    references="Cheon et al. (CKKS) [30]; parâmetros pelo HE Standard [46]",
    params=(
        Param("he.poly_modulus_degree", "Grau do polinômio (N)", "choice", 8192, choices=(4096, 8192, 16384),
              help="N/2 valores por bloco cifrado; N maior = mais segurança e cifras maiores"),
        Param("he.global_scale_bits", "Bits da escala", "int", 40, min=20, max=60),
    ),
    hides_individual=True,
    requires_aggregate=True,
    sends="cifra CKKS de G_i",
    short="soma cifrada",
)
def _build_he(cfg: dict, ctx):
    backend, defense = build_he_defense(cfg)
    return DefenseParts(client=defense, he_backend=backend)
