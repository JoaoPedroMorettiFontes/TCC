# Plataforma de ataques e defesas de privacidade em aprendizado federado

Implementação do projeto de TCC de João Pedro Moretti Fontes Ferreira (UFRJ, Engenharia de
Computação e Informação), orientado pelo Prof. Miguel Elias Mitre Campista (GTA/UFRJ).

A plataforma organiza experimentos de privacidade em aprendizado federado (FL) em três
dimensões configuráveis: ambiente federado (clientes, servidor, agregação, seleção de
participantes, rodadas), ataques e defesas. Ela parte do trabalho de iniciação científica
publicado no SBSeg 2025 [12] (inversão de modelo contra privacidade diferencial em aprendizado
federado) e o estende com controles experimentais, agregação segura, criptografia homomórfica
(CKKS), ajuste fino com LoRA e um mecanismo de extensões para novos ataques e defesas. Nenhum
cenário quebra a criptografia: os ataques exploram saídas legítimas do protocolo.

Documentos de referência:

- `docs/guia_completo.md`: **guia vivo** que explica tudo (proposta, conceitos, código,
  configuração, resultados, referências explicadas, lacunas e roteiro). Comece por ele.
- `docs/especificacao.md`: arquitetura, modelos de ameaça e schema de registro.
- `docs/referencias.md`: registro bibliográfico com estado de verificação.
- `Proposta_TCC_Joao_Pedro_Moretti_Ferreira_envio.odt`: proposta final aprovada (não alterar).

## Núcleo e extensões

| | O que traz |
| --- | --- |
| **Núcleo** | os dois ataques de inversão de modelo avaliados em [12], *loss-based* (usa os pesos) e *naive* (só consulta a confiança), cada um um componente, com controles; ruído gaussiano local, agregação segura simulada, CKKS (TenSEAL) e seleção por lotes de clientes; MLP, CNN e MLP pré-treinada com LoRA; MNIST, Fashion-MNIST e KMNIST; acesso do servidor configurável (cada cliente, só alguns ou só a soma) |
| **Extensões que acompanham** (`plugins/`) | isolamento de contribuições por observações de várias rodadas; inversão de gradientes (analítica, casamento e módulo de impressão) com inferência de pertencimento; poda do delta; inferência de rótulos |

Cada ataque, defesa, modelo ou conjunto de dados é um componente de um catálogo
(`experiments/catalog.py`): declara nome, descrição e parâmetros, e o runner, as suítes e a
interface o usam pelo nome.

- **Acrescentar:** um arquivo `.py` (ou uma pasta) em `plugins/`, sem mudar a plataforma. O passo
  a passo está em `plugins/README.md`.
- **Desligar:** na interface, painel "Ataques e defesas disponíveis". Vale também para o núcleo.
- **Remover:** apagar o arquivo ou a pasta da extensão. O núcleo funciona sem nenhuma.

## Estrutura do repositório

```
federated/    núcleo federado (cliente, servidor, agregação, seleção de participantes)
attacks/      ataques do núcleo (model_inversion/: loss_based.py e naive.py) e a interface comum
defenses/     defesas do núcleo (dp/, secure_agg/, he/)
plugins/      extensões: os demais ataques e o que o usuário acrescentar, carregados sozinhos;
              cada pasta traz as próprias configurações, suítes e testes
models/       modelos do cenário controlado e de adaptação eficiente
data/         carregamento de dados e partições federadas (IID e Dirichlet)
experiments/  runner de experimentos, catálogo de componentes e configurações YAML
evaluation/   métricas de privacidade, utilidade e eficiência; registro de resultados
docs/         guia, especificação e referências
ui/           interface local (Streamlit) para configurar, executar e inspecionar experimentos
scripts/      scripts de reprodução
tests/        testes automatizados do núcleo (pytest); os das extensões ficam com elas
notes/        figuras e tabelas geradas pelo relatório; notas de etapas anteriores
resultados_suites/   cópia congelada dos CSVs das suítes, com hashes (versionada)
resultados_vitrine/  cópia leve das execuções da vitrine, com hashes (versionada)
results/      diretório de saída dos experimentos (não versionado)
```

## Ambiente

Python >= 3.11 (os resultados foram gerados com Python 3.14.3, torch 2.14.1 em CPU e
TenSEAL 0.3.18, no Windows 11). Instalação:

```
pip install -r requirements.txt
```

O treinamento local funciona em CPU; há caminho opcional para GPU (CUDA) via configuração
`training.device`. Para determinismo bit a bit dos experimentos controlados, use CPU.

## Como rodar

```
python -m experiments.runner --config vitrine_loss_based             # ataque loss-based
python -m experiments.runner --config vitrine_naive                  # ataque naive
python -m experiments.runner --config controlled_isolation_random    # o nome basta, inclusive nas extensões
python -m experiments.runner --config paper_replication --set defense.dp.noise_scale=0.05
```

Cada execução cria `results/<timestamp>__<nome>__seed<N>/` com: `config.yaml` (cópia efetiva),
`environment.json` (versões), `rounds.csv` (métricas por rodada), `observations.npz` (o que o
servidor observou), `ground_truth.npz` (apenas para avaliação dos ataques), `attack_results.json`,
`attack_artifacts.npz` (reconstruções) e `summary.json`.

Testes:

```
python -m pytest -q                 # núcleo e extensões
python -m pytest tests -q           # só o núcleo
```

Baterias da Etapa 4 (anteriores às suítes; mantidas para conferência) e consolidação:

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
PYTHONPATH=$PWD python -m experiments.flower_adapter --config flower_isolation
```

O adaptador grava `results/flower_comparison__<nome>/comparison.json` com participantes,
diferença relativa dos agregados, acurácia final e o resultado do ataque nos dois caminhos.
Detalhes em `docs/especificacao.md` (seção 9.1) e no guia.

## Reprodutibilidade

As execuções em CPU são determinísticas bit a bit com o mesmo número de threads do PyTorch
(as suítes usam 1 thread por processo): sementes derivadas de uma única `seed`, treinamento
local com semente fixa por cliente, DataLoader sem trabalhadores assíncronos e ordem de
agregação determinística. A exceção é o CKKS: a cifragem do TenSEAL não é semeada, e os
resultados variam na ordem de 1e-7. Configurações, versões de pacotes, número de threads e
artefatos são registrados por execução.

Réplica do cenário de [12] (lote completo, pesos iniciais normais com desvio padrão 0,01, ruído
absoluto sobre os pesos): `experiments/configs/paper_replication.yaml`; com 50 sementes por nível
de ruído, a suíte `replication_check`.

Suítes de experimentos (condições x sementes, paralelas e retomáveis), fila e relatório:

```
python scripts/run_suite.py replication_check --out results/suites/replication_check --workers 5
python scripts/run_queue.py defesas_inversao lora_inversao gi_regimes --root results/suites --workers 5
python scripts/make_report.py --results results/suites --out notes/figuras
python scripts/demo_runs.py
```

| Suítes | Pergunta |
| --- | --- |
| `replication_check` | os resultados de [12] se repetem, e o que os controles dizem deles? |
| `defesas_inversao` | qual defesa impede o loss-based e o naive, e a que custo? |
| `lora_inversao` | o que sobra de cada um dos dois quando só os adaptadores LoRA são treinados? |
| `conjuntos_inversao` | os resultados dos dois valem para Fashion-MNIST, KMNIST e redes maiores? |
| `rodadas_inversao` | e com o treino convergido, em 100 e 200 rodadas? |
| `iteracoes_inversao` | e se cada ataque tiver 10000 ou 30000 iterações, em vez das 3000 de [12]? |
| `inversion_signal` | quando o loss-based e o naive revelam algo específico do cliente? |
| `custos_defesas`, `sens_*`, `def_batch_partition`, `inversion_regimes` | extensão de isolamento: condições, defesas e custos |
| `gi_*`, `lora_rank`, `lora_camadas`, `lora_he`, `mia_regimes` | extensão de inversão de gradientes e pertencimento |

As sete primeiras e `inversion_regimes` usam `attack.name: model_inversion`, um registro que treina uma vez e roda os dois
ataques, separados, sobre o mesmo modelo. Cada um tem as próprias colunas nos resultados.

Tudo de uma vez (testes, todas as suítes, relatório, demonstrações), com modo rápido de
conferência:

```
python scripts/reproduzir_tudo.py --root results/suites --workers 5
python scripts/reproduzir_tudo.py --root results/teste_rapido --workers 4 --rapido
```

A fila impede a suspensão do Windows enquanto roda e retoma suítes interrompidas. O relatório
compara cada condição com a referência por Wilcoxon pareado por semente, com correção de Holm
(o Mann-Whitney usado em [12] fica em colunas `mw_*`). Sem `--results`, o relatório lê a cópia
congelada `resultados_suites/` sem regravá-la. `demo_runs.py` grava execuções curadas em
`results/`, para a interface; `vitrine_runs.py` roda as configurações `vitrine_*.yaml` do núcleo e
das extensões; com `--figures <pasta>`, os dois geram também as figuras de `notes/figuras/`.
`freeze_results.py` copia os CSVs das suítes para `resultados_suites/` e, com `--vitrine`, uma
cópia leve das execuções da vitrine para `resultados_vitrine/` (ambos versionados, com hashes),
que a interface usa quando não há outra fonte.

Interface gráfica local:

```
streamlit run ui/app.py
```

- **Início:** uma seção para o loss-based e uma para o naive, cada uma com os cenários (sem defesa, com
  ruído, com agregação segura) e os números da réplica; em seguida, as das extensões ligadas.
- **Configurar e executar:** todas as opções, com validação, o painel para ligar e desligar ataques
  e defesas e uma prévia que muda a cada campo: a rede, os dados de cada cliente, quem participa e
  o que o servidor vê. Os campos vêm do catálogo.
- **Ao vivo:** o treino, o que o servidor vê e as reconstruções se formando.
- **Resultados:** diagnóstico automático (a rede aprendeu? as condições do ataque valeram? ele
  superou os controles?), ataque lado a lado (imagem real, reconstrução e controle, com as etapas
  num controle deslizante), métricas ao lado dos controles e o painel próprio de cada ataque.
- **Explorar suites** e o **guia**.

Referência [12]: MANHÃES, B. V.; FERREIRA, J. P. M. F.; THOMAZ, G. A.; CAMPISTA, M. E. M.
Avaliação da Privacidade Diferencial Aplicada ao Aprendizado Federado Através de Ataques de
Inversão de Modelo. SBSeg 2025, p. 211-225. As demais estão em `docs/referencias.md`.
