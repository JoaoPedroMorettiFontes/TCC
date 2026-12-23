"""Modelos do cenário controlado (MLP, CNN) e de adaptação eficiente (MLP pré-treinada + LoRA)."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

from models.cnn import CNN
from models.lora import LoRAMLP, pretrained_base
from models.mlp import MLP

# modelos do núcleo; os de extensões vêm do catálogo (register_model)
MODELS = ("mlp", "cnn", "lora_mlp", "pretrained_mlp")


def make_model_fn(name: str = "mlp", seed: int = 0, **kwargs) -> Callable[[], nn.Module]:
    """Fábrica de modelos com inicialização determinística.

    name="mlp": MLP(**kwargs) (ver models/mlp.py).
    name="cnn": CNN(**kwargs) (ver models/cnn.py): convoluções + densa de saída.
    name="lora_mlp": MLP pré-treinada em `pretrain_dataset` e congelada, com adaptadores LoRA de
    posto `rank` (e escala `alpha`) em todas as camadas, ou só na primeira com
    `lora_layers: first`; o pré-treino usa a semente
    `pretrain_seed` (fixa entre execuções, como um modelo público) e fica em cache.
    name="pretrained_mlp": o mesmo modelo-base, com ajuste fino completo (comparação).
    Outro nome: modelo registrado por uma extensão (experiments/catalog.py, register_model).
    """
    if name == "mlp":
        def _fn() -> nn.Module:
            torch.manual_seed(seed)
            return MLP(**kwargs)
        return _fn
    if name == "cnn":
        def _cnn() -> nn.Module:
            torch.manual_seed(seed)
            return CNN(**{k: tuple(v) if isinstance(v, list) else v for k, v in kwargs.items()})
        return _cnn
    if name in ("lora_mlp", "pretrained_mlp"):
        hidden = tuple(kwargs.get("hidden_dims", (100,)))
        base = pretrained_base(
            dataset=kwargs.get("pretrain_dataset", "fashion_mnist"), hidden_dims=hidden,
            epochs=int(kwargs.get("pretrain_epochs", 3)), seed=int(kwargs.get("pretrain_seed", 0)),
        )
        if name == "pretrained_mlp":  # ajuste fino completo do mesmo modelo-base (comparação)
            def _full() -> nn.Module:
                model = MLP(hidden_dims=hidden, input_dim=kwargs.get("input_dim", 784),
                            num_classes=kwargs.get("num_classes", 10))
                model.load_state_dict(base)
                return model
            return _full

        def _fn() -> nn.Module:
            torch.manual_seed(seed)
            return LoRAMLP(base, hidden_dims=hidden, input_dim=kwargs.get("input_dim", 784),
                           num_classes=kwargs.get("num_classes", 10), rank=int(kwargs.get("rank", 4)),
                           alpha=kwargs.get("alpha"), layers=kwargs.get("lora_layers", "all"))
        return _fn
    return _plugin_model_fn(name, seed, kwargs)


def _plugin_model_fn(name: str, seed: int, kwargs: dict) -> Callable[[], nn.Module]:
    """Fábrica de um modelo de extensão, com a mesma inicialização determinística e o formato conferido."""
    from experiments import catalog

    if name not in catalog.models(True):
        raise ValueError(f"modelo desconhecido: {name} (opções: {', '.join(catalog.models())})")
    comp = catalog.get("model", name)

    def _fn() -> nn.Module:
        torch.manual_seed(seed)
        return comp.build({**kwargs, "name": name}, catalog.BuildContext(seed=seed))

    model = _fn()
    trainable = {k for k, p in model.named_parameters() if p.requires_grad}
    if set(model.state_dict()) != trainable:
        extra = sorted(set(model.state_dict()) ^ trainable)
        raise ValueError(f"modelo {name}: o state_dict deve ter só parâmetros treináveis, porque é ele que o "
                         f"cliente envia (sobrando: {', '.join(extra)}). BatchNorm e parâmetros congelados precisam "
                         "ficar fora dele, como em models/lora.py")
    with torch.no_grad():
        shape = tuple(model.eval()(torch.zeros(2, 784)).shape)
    if shape != (2, 10):
        raise ValueError(f"modelo {name}: esperada saída [n, 10] para entrada [n, 784]; veio {list(shape)}")
    return _fn


def count_parameters(model: nn.Module) -> int:
    """Parâmetros treináveis (os que entram no delta enviado ao servidor)."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


__all__ = ["CNN", "MLP", "LoRAMLP", "MODELS", "count_parameters", "make_model_fn", "pretrained_base"]
