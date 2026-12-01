"""Ponto de entrada da plataforma (atalho para o runner de experimentos).

Uso:
    python main.py --config experiments/configs/controlled_baseline.yaml
    python main.py --config ... --set experiment.seed=7
"""

from experiments.runner import main

if __name__ == "__main__":
    raise SystemExit(main())
