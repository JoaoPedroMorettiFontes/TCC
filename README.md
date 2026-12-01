# Plataforma de ataques e defesas de privacidade em aprendizado federado

Implementação do projeto de TCC de João Pedro Moretti Fontes Ferreira (UFRJ, Engenharia de
Computação), orientado pelo Prof. Miguel Elias Mitre Campista (GTA/UFRJ).

A plataforma organiza experimentos de privacidade em aprendizado federado (FL) em três
dimensões configuráveis: ambiente federado (clientes, servidor, agregação, seleção de
participantes, rodadas), ataques (isolamento de contribuições individuais a partir de
observações acumuladas ao longo de múltiplas rodadas; inversão de gradientes como extensão)
e defesas (privacidade diferencial local, agregação segura, criptografia homomórfica como
extensão experimental).

Documentos de referência:

- `docs/guia_completo.md`: **guia vivo** que explica tudo (proposta, conceitos, código,
  configuração, resultados, referências explicadas, lacunas e roteiro). Comece por ele.
- `docs/especificacao.md`: arquitetura, modelos de ameaça e schema de registro.
- `docs/referencias.md`: registro bibliográfico com estado de verificação.
- `Proposta_TCC_Joao_Pedro_Moretti_Ferreira_envio.odt`: proposta final aprovada (não alterar).

Ataques: isolamento de contribuições multi-rodada, inversão de modelo (artigo SBSeg 2025),
inversão de gradientes (analítica da primeira camada e casamento de atualização) e inferência de
pertencimento. Defesas: DP local, agregação segura, CKKS (TenSEAL) e seleção estruturada por
lotes de clientes. Dados: MNIST, Fashion-MNIST e KMNIST.

## Estrutura do repositório

```
federated/    núcleo federado (cliente, servidor, agregação, seleção de participantes)
attacks/      ataques plugáveis (isolamento de contribuições; inversão de gradientes)
defenses/     defesas plugáveis (dp/, secure_agg/, he/)
models/       modelos do cenário controlado e de adaptação eficiente
data/         carregamento de dados e partições federais (IID/Non-IID)
experiments/  runner de experimentos e configurações YAML
evaluation/   métricas de privacidade, utilidade e eficiência; registro de resultados
docs/         especificação, documentação técnica e referências candidatas
ui/           interface local (Streamlit) para configurar, executar e inspecionar experimentos
scripts/      scripts de reprodução
tests/        testes automatizados (pytest)
results/      diretório de saída dos experimentos (não versionado)
```

## Ambiente

Python >= 3.11. Instalação:

```
pip install -r requirements.txt
```

O treinamento local funciona em CPU; há caminho opcional para GPU (CUDA) via configuração
`training.device`. Para determinismo bit a bit dos experimentos controlados, use CPU.

## Como rodar

```
python -m experiments.runner --config experiments/configs/controlled_isolation_random.yaml
```

Cada execução cria `results/<timestamp>__<nome>__seed<N>/` com: `config.yaml` (cópia efetiva),
`environment.json` (versões), `rounds.csv` (métricas por rodada), `observations.npz` (o que o
servidor observou), `ground_truth.npz` (apenas para avaliação dos ataques), `attack_results.json`
e `summary.json`.

Testes:

```
python -m pytest tests/ -q
```

Baterias completas e consolidação dos resultados:

```
powershell -ExecutionPolicy Bypass -File scripts/run_controlled.ps1
powershell -ExecutionPolicy Bypass -File scripts/run_sensitivity.ps1
python scripts/collect_results.py
```

Integração Flower: `experiments/flower_adapter.py` reproduz o cenário sobre a
simulação do Flower e compara com o núcleo próprio. A simulação depende do Ray, que
não inicializa no Windows; ela roda no Linux ou no WSL:

```
# dentro do WSL (Ubuntu), uma vez:
python3 -m venv ~/.venvs/tcc_fl && source ~/.venvs/tcc_fl/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
pip install "flwr[simulation]==1.40.0" tenseal==0.3.18 numpy scipy pandas matplotlib scikit-image PyYAML psutil
# a cada validação, na pasta do projeto (/mnt/c/.../TCC):
PYTHONPATH=$PWD python -m experiments.flower_adapter --config experiments/configs/flower_isolation.yaml
```

O adaptador grava `results/flower_comparison__<nome>/comparison.json` com participantes,
diferença relativa dos agregados, acurácia final e o resultado do ataque nos dois caminhos.
Detalhes em `docs/especificacao.md` (seção 9.1) e no guia.

## Reprodutibilidade

Todas as execuções são determinísticas: sementes derivadas de uma única `seed`, treinamento
local com semente fixa por cliente, DataLoader sem trabalhadores assíncronos e ordem de
agregação determinística. Configurações, versões de pacotes e artefatos são registrados por
execução.

Inversão de modelo (ataques do artigo SBSeg 2025) e varredura estatística:

```
python -m experiments.runner --config experiments/configs/controlled_inversion_individual.yaml
python -m experiments.runner --config experiments/configs/controlled_inversion_isolated.yaml
python scripts/run_inversion_sweep.py --seeds 30 --noise 0 0.01 0.05 0.1
```

Suítes de experimentos (condições x sementes, paralelas e retomáveis), fila e relatório:

```
python scripts/run_suite.py experiments/suites/gi_regimes.yaml --out D:/tcc_results/gi_regimes --workers 5
python scripts/run_queue.py gi_regimes gi_capacity gi_dp --root D:/tcc_results --workers 5
python scripts/make_report.py --results D:/tcc_results --out notes/figuras
python scripts/demo_runs.py
```

Tudo de uma vez (testes, todas as suítes, relatório, demonstrações), com modo rápido de
conferência:

```
python scripts/reproduzir_tudo.py --root D:/tcc_results --workers 5
python scripts/reproduzir_tudo.py --root D:/tcc_teste --workers 4 --rapido
```

A fila impede a suspensão do Windows enquanto roda e retoma suítes interrompidas. O relatório
recalcula o Mann-Whitney com correção de Holm. `demo_runs.py` grava cinco execuções curadas em
`results/` (para a interface) e a galeria `notes/figuras/gi_galeria.png`. `vitrine_runs.py` roda
os sete cenários da vitrine (cada ataque no melhor caso e a defesa que o desfaz) e grava
`notes/figuras/vitrine.png`. `freeze_results.py` copia os CSVs das suítes para
`resultados_suites/` e, com `--vitrine`, uma cópia leve das execuções da vitrine para
`resultados_vitrine/` (ambos versionados, com hashes), que a interface usa quando não há outra
fonte.

Interface gráfica local: vitrine na página inicial; diagrama do modelo de ameaça; configuração
completa com validação e resumo (conjunto de dados, arquitetura MLP/CNN/LoRA e tamanho, treino,
servidor, defesa, ataque, inclusive o servidor que adultera o modelo); **acompanhamento ao
vivo** (a execução roda em segundo plano e a aba Ao vivo mostra o treino, o que o servidor vê,
o posto de P e as reconstruções se formando); **diagnóstico automático** (a rede aprendeu? as
condições do ataque valeram? o ataque funcionou contra os controles?); laboratório do
isolamento, raio X da atualização, galerias das inversões, distribuições do pertencimento,
explorador de suítes e o guia:

```
streamlit run ui/app.py
```

Réplica do cenário do artigo SBSeg 2025 (lote completo, init N(0, 0.01), DP absoluta):
`experiments/configs/paper_replication.yaml`.
