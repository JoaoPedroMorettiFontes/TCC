"""Conjuntos de dados do núcleo no catálogo (experiments/catalog.py).

O carregamento continua em data/datasets.py; aqui ficam o rótulo e a descrição que a interface mostra.
Um conjunto novo entra por plugins/ com register_dataset.
"""

from __future__ import annotations

from experiments.catalog import register_dataset

# rótulo, descrição e o nome de cada classe (opcional: sem nomes, a interface mostra "classe 3")
CORE_DATASETS = {
    "mnist": ("MNIST", "dígitos manuscritos, o conjunto de [12]", None),
    "fashion_mnist": ("Fashion-MNIST", "peças de roupa", (
        "camiseta", "calça", "suéter", "vestido", "casaco", "sandália", "camisa", "tênis", "bolsa", "bota")),
    "kmnist": ("KMNIST", "caracteres japoneses cursivos", (
        "お (o)", "き (ki)", "す (su)", "つ (tsu)", "な (na)", "は (ha)", "ま (ma)", "や (ya)", "れ (re)", "を (wo)")),
}


def _loader(name: str):
    def build(params: dict, ctx):
        from data.datasets import load_dataset_flat

        return load_dataset_flat(name)

    build.__module__ = __name__
    return build


for _name, (_label, _description, _classes) in CORE_DATASETS.items():
    register_dataset(_name, label=_label, description=_description, classes=_classes)(_loader(_name))
