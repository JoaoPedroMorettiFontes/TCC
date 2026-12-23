"""Modelos do núcleo no catálogo (experiments/catalog.py).

A construção continua em models/__init__.py (make_model_fn); aqui ficam o rótulo e a descrição que a
interface mostra. Um modelo novo entra por plugins/ com register_model.
"""

from __future__ import annotations

from experiments.catalog import register_model

CORE_MODELS = {
    "mlp": ("Rede densa (MLP)", "perceptron de múltiplas camadas; 784-10-10 em [12]"),
    "cnn": ("Rede convolucional (CNN)", "convoluções + MaxPool + densa; o ataque analítico não se aplica "
                                        "(entrada convolucional)"),
    "lora_mlp": ("MLP pré-treinada com LoRA", "MLP pré-treinada e congelada; só adaptadores LoRA de posto r são "
                                              "treinados e enviados"),
    "pretrained_mlp": ("MLP pré-treinada, ajuste completo", "a mesma MLP pré-treinada com ajuste fino completo "
                                                            "(comparação com LoRA)"),
}


def _build(block: dict, ctx):
    from models import make_model_fn

    return make_model_fn(block["name"], seed=ctx.seed, **{k: v for k, v in block.items() if k != "name"})()


for _name, (_label, _description) in CORE_MODELS.items():
    register_model(_name, label=_label, description=_description)(_build)
