# Especificação da plataforma e dos modelos de ameaça (Etapa 1)

Documento de trabalho da Etapa 1 da metodologia. Define a arquitetura modular, as interfaces
de ataques e defesas, o esquema de registro de experimentos e os modelos de ameaça
formalizados. As referências [N] usam a numeração de `docs/guia_completo.md`, seção 10, onde
cada uma é explicada; a lista ao final traz só as citadas aqui. Documento vivo: atualizar a
cada mudança de decisão arquitetural (última revisão: 2026-12-22).

## 1. Objetivo e princípios de projeto

A plataforma organiza experimentos de privacidade em aprendizado federado (FL) em torno de
três dimensões configuráveis: ambiente federado, ataques e defesas. Princípios:

1. **Observação explícita.** O servidor da plataforma recebe apenas aquilo que o modelo de
   ameaça lhe concede. O que o servidor observa em cada rodada é registrado em uma estrutura
   própria (`RoundObservation`), separada dos vetores de referência usados apenas para
   avaliação (verdade fundamental).
2. **Determinismo controlado.** Sementes únicas por execução; treinamento local com semente
   fixa por cliente; contribuições idênticas entre rodadas quando a condição experimental
   exige (modelo global fixo, mesma ordem de dados, mesmos hiperparâmetros).
3. **Plugabilidade.** Ataques e defesas implementam interfaces mínimas comuns e são
   selecionados por configuração YAML. O núcleo traz a inversão de modelo e as defesas; os
   demais ataques são extensões em `plugins/`, que podem ser desligadas ou apagadas sem afetar
   o resto.
4. **Reprodutibilidade.** Cada execução registra configuração efetiva, versões de pacotes,
   número de threads do PyTorch, sementes, métricas por rodada e artefatos numéricos.
5. **Separação de escopos.** Confidencialidade criptográfica (quebrar a criptografia) é
   distinta de privacidade contra inferência (explorar o que o protocolo legitima revelar).
   Servidor passivo é distinto de servidor ativo.

## 2. Arquitetura modular

```
federated/
  client.py              cliente federado (treino local determinístico; aplica defesas de cliente)
  server.py              laço de rodadas; compõe a observação do servidor; avaliação por rodada
  aggregation.py         agregadores (FedAvg ponderado por amostras; o servidor delega a média a ele)
  participant_selection.py  políticas de seleção (completa, grupo fixo, aleatória, pares, rotação, lotes)
  state.py               utilitários de estado (achatar, reconstruir, aplicar delta)
  types.py               ClientUpdate, RoundObservation, GroundTruth
models/                  MLP e CNN do cenário controlado; LoRA implementado diretamente (lora.py)
data/                    MNIST, Fashion-MNIST, KMNIST; partições IID e Dirichlet
attacks/                 núcleo
  base.py                interface Attack
  common.py              UpdateCollector: delta de um cliente, visto em claro ou isolado
  catalogo.py            registro dos dois ataques no catálogo
  model_inversion/       os dois ataques de inversão de modelo de [12]
    loss_based.py, naive.py  um ataque em cada arquivo
    base.py, metrics.py      o que têm em comum: modelo invertido, controles e métricas
    paired.py                os dois, separados, sobre o mesmo modelo treinado (usado nas suítes)
    interface.py, analysis.py  painéis e figuras, um conjunto por ataque
defenses/                núcleo
  dp/local_dp.py         ruído gaussiano local sobre o vetor de atualização (linha de base de DP)
  secure_agg/masking.py  simulação da agregação segura (máscaras aditivas pareadas) [15]
  he/ckks.py             protótipo CKKS (TenSEAL): cifra, soma sobre cifras, decifração simulada
  catalogo.py            registro das defesas no catálogo
plugins/                 extensões (cada uma pode ser desligada ou apagada)
  contribution_isolation/  isolamento de contribuições por observações de várias rodadas
  gradient_inversion/      inversão de gradientes, módulo de impressão, pertencimento
  poda_delta.py            exemplo de defesa em um arquivo
  inferencia_rotulos.py    exemplo de ataque em um arquivo
evaluation/              métricas, registro de execuções, estatística das suítes
experiments/             runner, catálogo, configurações (configs/) e suítes (suites/) do núcleo,
                         adaptador do Flower
ui/                      interface Streamlit (app.py), serviços (services.py), visualizações (viz.py)
scripts/                 suítes, fila, relatório, cópia congelada dos resultados, reprodução total
```

Explicação didática de todos os módulos, conceitos e resultados: `docs/guia_completo.md`.

### 2.1 Representação canônica de atualização

O vetor de contribuição de um cliente é o **delta** entre o estado local após o treino e o
estado global recebido, achatado em `float64` numa ordem determinística (a ordem de inserção
do `state_dict`). Como a agregação FedAvg é linear, o servidor atualiza o modelo global por
`w_global <- w_global + media_ponderada(deltas)`; isso é algebricamente idêntico à média
ponderada dos estados locais [1]. A representação em delta é a unidade de troca de todos os
módulos (agregação, defesas, ataques, HE), o que unifica os caminhos em texto claro e cifrado.

### 2.2 Laço federado

Para cada rodada `r`:

1. O servidor seleciona os participantes (política configurada ou, com
   `server.active_composition`, sugestão do ataque).
2. Cada cliente recebe o estado global atual (ou o estado fixo, se `keep_global_fixed` ou
   `freeze_after_round`; ou o estado adulterado pelo ataque, se `model_manipulation`), treina
   localmente com semente fixa e produz o delta `G_i`.
3. Defesas de cliente transformam `G_i` antes do envio (o ruído é somado; o HE cifra). O que
   o servidor recebe é exatamente o resultado dessa transformação.
4. O servidor compõe a `RoundObservation` conforme o modo de observação:
   - `individual`: o servidor vê cada `G_i` (FedAvg clássico, sem proteção);
   - `aggregate`: o servidor vê apenas a média ponderada `A_r = sum_i p_ri G_i` com
     `p_ri = n_i / N_r` (o que a agregação segura ou a decifração do agregado entregam);
   - `partial`: o servidor vê `A_r` e, dos clientes em `server.visible_clients`, também o
     `G_i` (já transformado pela DP local, se houver; antes de mascarar ou cifrar);
   - HE (`he_ckks`, exige `aggregate` ou `partial`): as cifras dos participantes são somadas
     homomorficamente com os pesos `p_ri`; o servidor obtém o agregado por uma decifração
     simulada (o ambiente detém a chave no lugar dos clientes) e nunca decifra cifras
     individuais.
5. O ataque registra a observação, até a rodada `attack.attack_round` se ela foi definida. O
   servidor aplica `A_r` ao modelo global (ou o resultado da defesa de servidor, seção 3.2),
   salvo quando o modelo está fixo ou congelado (condição de contribuição constante,
   seção 6.2.2).

## 3. Interfaces plugáveis

### 3.1 Ataques

```python
class Attack:
    def prepare(self, run: RunContext) -> None: ...   # opcional, antes do treino
    def observe(self, obs: RoundObservation) -> None: ...
    def finalize(self, ground_truth: GroundTruth | None) -> dict: ...
    # opcionais (servidor ativo, cada um exige a capacidade correspondente na configuração):
    def propose_participants(self, round_idx, available, history) -> list[int] | None: ...
    def manipulate_state(self, round_idx, state) -> dict | None: ...
```

`RunContext` traz o que o servidor conhece (hiperparâmetros de treino local, que ele
prescreve; número de clientes; rodada de congelamento; dados de teste e uma amostra pública da
mesma distribuição, disjunta do treino) e, separadamente, os dados reais dos clientes, que só
podem ser usados para medição em `finalize`. A verdade fundamental (vetores individuais reais)
só é entregue em `finalize`; nenhum ataque a acessa durante a execução.

Um ataque que reconstrói imagens as entrega com
`self.compare(grupo, reconstrução, real=..., control=..., frames=..., steps=...)`
(`attacks/visual.py`): os vetores vão para `attack_artifacts.npz` com as chaves
`cmp__<grupo>__<parte>`, e a interface desenha a comparação sem código próprio do ataque.

### 3.2 Defesas

- Defesa de cliente: `transform(vector, client_id, round_idx) -> (vector | None, meta)`.
  Devolve `None` no lugar do vetor quando o envio é apenas cifra (HE), impedindo uso
  acidental do texto claro pelo servidor.
- Protocolo de agregação: soma de cifras (HE) ou combinação de máscaras (agregação segura).
- Defesa de servidor: `transform_aggregate(vector, round_idx) -> (vector, meta)`, aplicada à soma
  antes de atualizar o modelo global, ou um agregador que substitui o FedAvg. O agregador precisa
  de cada envio e por isso é recusado junto com agregação segura ou HE. O ataque observa a soma
  original: o servidor é o adversário.

### 3.3 Catálogo de componentes e extensões

Ataques, defesas, modelos e conjuntos de dados são registrados num catálogo
(`experiments/catalog.py`) com nome, rótulo,
descrição, referências, parâmetros declarados (chave no YAML, tipo, padrão, limites),
validação própria e, nas defesas, o que o cliente envia e se o servidor passa a ver só o
agregado. O runner, as suítes, o adaptador do Flower e a interface consultam o catálogo pelo
nome; não há lista fixa de componentes.

**Núcleo e extensões.** O núcleo registra a inversão de modelo (`attacks/catalogo.py`), as
defesas (`defenses/catalogo.py`), os modelos (`models/catalogo.py`) e os conjuntos de dados
(`data/catalogo.py`). Um modelo de extensão recebe [n, 784], devolve 10 saídas e só pode ter
estado treinável; um conjunto de extensão entrega imagens 28x28 em [0, 1] e rótulos de 0 a 9. Tudo o mais vem de `plugins/`, onde uma extensão é um arquivo
`.py` ou uma pasta com `__init__.py`; a pasta pode trazer as próprias configurações
(`configs/`), suítes (`suites/`), testes (`tests/`), painéis de interface e figuras. Também se
carregam extensões pelos módulos listados na chave `plugins` do YAML ou na variável
`TCC_PLUGINS`.

**Ligar, desligar, remover.** Todo componente, do núcleo ou não, pode ser desligado
(`plugins/desativados.yaml`, editado pela interface): some dos seletores e o runner recusa uma
configuração que o use. Uma extensão é removida apagando o arquivo ou a pasta. O teste
`test_core_runs_with_no_extension_at_all` executa o núcleo e abre a interface num processo em
que `plugins/` não pode ser importada.

**Capacidades entre componentes.** Uma extensão pode oferecer uma capacidade a outras pelo
campo `provides`. Hoje há uma, `isolate_updates` (estimar o delta de um cliente a partir dos
agregados), oferecida pelo isolamento. Quem precisa dela pergunta ao catálogo
(`catalog.provider`); sem a extensão, o regime `aggregate` é recusado na validação, com o
motivo.

Uma defesa de extensão que só transforma o delta no cliente também roda no adaptador do
Flower; as que mudam o servidor (agregação segura, cifra, defesa de servidor) não. O adaptador
também recusa `partial` e `attack.attack_round`.

### 3.4 Seleção de participantes

Interface `select(round_idx, num_clients) -> list[int]`. Modos implementados: `full`,
`fixed_group`, `random(k)`, `pairs` (enumeração de pares), `rotation`, `batch_partition`
(lotes fixos de clientes, defesa da seção 7.4) e, com `server.active_composition`, a
delegação ao ataque. Todas as políticas são determinísticas dada a semente.

## 4. Esquema de registro de resultados

Diretório por execução: `results/<data_hora>__<nome>__seed<N>/`. Identificadores: o próprio
nome do diretório (data e hora, nome da configuração, semente) e `config.yaml`.

| Artefato | Conteúdo |
| --- | --- |
| `config.yaml` | configuração efetiva (após sobrescritas) |
| `environment.json` | versões de Python e pacotes, plataforma, número de threads do PyTorch, commit git (se houver) |
| `rounds.csv` | uma linha por rodada: participantes, acurácia, perda, norma do agregado, custos |
| `observations.npz` | matriz `A` (rodadas x dimensão) e matriz `P` (rodadas x clientes) observadas |
| `ground_truth.npz` | vetores individuais por rodada (somente avaliação) |
| `attack_results.json` | métricas do ataque (recuperação por cliente, posto e condição de `P`, reconstruções, controles) |
| `attack_artifacts.npz` | imagens reconstruídas, candidatos analíticos, trajetória da otimização |
| `summary.json` | consolidado: utilidade final, custos agregados, métricas do ataque |

A verdade fundamental é gravada só a partir de `server.freeze_after_round` (as rodadas de
aquecimento não são usadas por nenhum ataque), e o histórico do servidor não retém os vetores
individuais nem o estado distribuído depois que o ataque os recebe (economia de memória em
modelos largos).

Métricas por rodada (`rounds.csv`), conforme as defesas ativas: `round`, `participants`,
`num_participants`, `test_accuracy`, `test_loss`, `aggregate_norm`, `local_train_time_s` e
`defense_time_s` (somas sobre os clientes), `process_rss_mb` (memória residente do processo
inteiro; medida grosseira do custo de memória pedido na proposta), `upload_bytes_per_client`
(o que cada cliente envia na rodada: o vetor do modelo em float32 em texto claro ou mascarado,
sem a troca de chaves da agregação segura; com HE, o tamanho da cifra); sem agregação segura
nem HE, `aggregate_time_s` da média em texto claro; com agregação segura,
`secure_agg_time_s` e `secure_agg_comm_bytes` (volume das máscaras se fossem transmitidas, não
o custo do protocolo de [15]); com HE, `encrypt_time_s`, `ciphertext_bytes`,
`aggregate_time_s`, `aggregate_ciphertext_bytes`, `decrypt_time_s` e `ckks_numeric_error_rel`
(erro relativo da decifração; calculado com a verdade fundamental, entra no registro depois de
o ataque observar a rodada). Em `summary.json`, `run.wall_time_s` é a duração das rodadas
(treino local, defesas e agregação), sem a etapa final do ataque (`finalize`), e
`run.peak_rss_mb` é o pico de memória do processo; só mede uma execução isolada quando ela roda num processo novo (suítes com
`fresh_process: true`).

## 5. Modelos de ameaça formalizados

### 5.0 O que o servidor observa

Independe de ele ser passivo ou ativo: `individual` (cada `G_i`), `partial` (a soma e o `G_i` dos
clientes visíveis, por exemplo em conluio com ele) ou `aggregate` (só a soma). Em `partial`, se
um único participante `i` de uma rodada está escondido, `G_i = (A_r - sum_j p_rj G_j) / p_ri`
para `j` visível: aritmética sobre saídas legítimas, sem quebra de proteção. Com dois ou mais
escondidos, o isolamento (seção 6.2) usa cada cliente visível como uma linha a mais de `P`.

### 5.1 Servidor passivo (honesto-mas-curioso)

- **Capacidades:** executa o protocolo corretamente; observa tudo que o protocolo
  legitimamente revela: composição dos grupos (que ele mesmo define), agregados por rodada,
  modelo global ao longo das rodadas, e conhece `n_i` e os hiperparâmetros do treino local
  (ele os prescreve).
- **Não pode:** alterar contribuições, forjar entradas, obter chaves secretas de clientes,
  violar a confidencialidade criptográfica da extensão HE.
- **Ataques no escopo:** inversão de modelo sobre o modelo do cliente ou sobre o modelo global
  (seção 6.1); pelas extensões, isolamento de contribuições a partir de observações acumuladas
  multi-rodada (seção 6.2), inversão de gradientes sobre o que for observado ou isolado
  (seção 6.3) e inferência de pertencimento (seção 6.4).

### 5.2 Servidor ativo (extensão do modelo de ameaça)

- **Capacidades adicionais (explicitamente concedidas pela plataforma, cada uma um campo de
  configuração rastreável):**
  - `server.active_composition`: escolher a composição dos grupos de cada rodada;
  - `server.keep_global_fixed`: manter o modelo global fixo desde o início;
  - `server.freeze_after_round`: deixar o modelo evoluir por W rodadas e depois congelá-lo
    (também é ação ativa: um servidor honesto aplicaria os agregados);
  - `server.model_manipulation`: distribuir um modelo adulterado (módulo de impressão de
    Fowl et al. [18], seção 6.3).
- **Enquadramento:** os protocolos de referência assumem servidor semi-honesto. Ataques ativos
  são extensões do modelo de ameaça, não vulnerabilidades dos protocolos originais.

### 5.3 Fronteira metodológica

Não se reivindica quebra de criptografia em nenhum cenário. Sob HE, o servidor não decifra
cifras individuais e não deriva a chave; o ataque explora os **agregados decifrados
legitimamente ao longo das rodadas** (necessários para o treinamento) combinados com a
**matriz de participação que o servidor controla ou observa**. A pergunta investigada: o que
permanece exposto sob proteção criptográfica por rodada quando o processo é multi-rodada.

Relação com o FedAvg-FHEMK [33]: nesse esquema todos os clientes participam de toda rodada (não
há tolerância a desistências) e o servidor decifra só a soma de todos; a matriz `P` tem posto 1
e o isolamento não se aplica. Os cenários da plataforma com subconjuntos por rodada modelam um
CKKS de chave única ou de limiar com decifração do agregado de cada subconjunto, situação que
[33, seção 8] aponta como trabalho futuro (limiar e tolerância a desistências).

## 6. Ataques

Os dois ataques de inversão de modelo, *loss-based* e *naive* (6.1), são os do núcleo. Os demais são extensões: o isolamento (6.2) e a
inversão de gradientes (6.3), nomeados no objetivo 3 da proposta, e a inferência de
pertencimento (6.4), acréscimo. Nenhum ataque é proposto aqui; todos vêm da literatura citada.

### 6.1 Loss-based e naive (`attacks/model_inversion`, núcleo)

Porte para PyTorch dos dois ataques avaliados em [12], conferidos contra o código original
(MIT), que seguem a ideia de Fredrikson et al. [11]. São ataques diferentes, e cada um é um
componente do catálogo, com nome, parâmetros, cenários e painéis próprios:

| | `loss_based` | `naive` |
| --- | --- | --- |
| Acesso que usa | os pesos (gradiente em relação aos pixels) | só a confiança da classe-alvo |
| Imagem inicial | nula | 50 pixels sorteados entre 0,5 e 1 |
| Passo | descida de gradiente na entropia cruzada, taxa 0,01, corte em [0, 1] | soma ruído normal (desvio 0,02) a 30 pixels sorteados; aceita se a confiança não diminui |
| Parada | 3000 iterações | confiança de 0,999 ou 3000 iterações |

O que os dois têm em comum (modelo invertido, controles e métricas, abaixo) fica em `base.py`. As
suítes usam `model_inversion`, que treina uma vez e roda os dois, separados, sobre o mesmo modelo;
não aparece na interface, e um teste confere que dá os mesmos números de cada um sozinho.
Observação de fidelidade: o código original do loss-based declara `momentum=0.9` mas não o aplica; o
padrão aqui é `momentum=0.0`, com o parâmetro exposto.

O que é invertido (`attack.regime`):

| Regime | Modelo invertido | Quando existe | Controle |
| --- | --- | --- | --- |
| `individual` | estado global + delta do cliente, visto em claro ou obtido por subtração | `server.observation: individual`, ou `partial` com o alvo visível ou único escondido | estado global sem o delta |
| `aggregate` | estado global + delta isolado dos agregados | extensão que ofereça `isolate_updates` | estado global sem o delta |
| `global` | o próprio modelo global | sempre | modelo global inicial, sem treino |
| `auto` | o primeiro disponível, nessa ordem | | |

O regime `global` mede o que nenhuma proteção da atualização esconde: agregação segura e CKKS
entregam ao servidor o mesmo modelo global que o FedAvg em claro.

As imagens reais só são entregues ao ataque para medição em `finalize`. Convenção do ruído: a
padrão (`relative_delta`) perturba o delta com desvio proporcional à norma dele; a convenção
`absolute` soma desvio fixo, o que equivale a perturbar os pesos como em [12] (seção 7.1).

**Métricas.** (i) MSE, PSNR e SSIM [39] na escala 0-255 contra a amostra real da classe-alvo de
maior SSIM, como em [12]. (ii) `corr_class`: correlação de Pearson entre a imagem invertida e a
imagem média da classe-alvo nos dados do cliente. (iii) `class_hit`: 1 se nenhuma outra classe se
correlaciona tanto com a imagem. A correlação não depende de brilho nem de contraste, e uma
imagem constante ou em branco recebe 0 nas duas; a SSIM, ao contrário, premia o fundo preto.

**Controles obrigatórios.** O SSIM de melhor correspondência é maior para uma imagem em
branco do que para a reconstrução do ataque, e sozinho não indica vazamento. A plataforma
registra, em toda execução: (i) `*_control`: a mesma inversão aplicada ao modelo de controle da
tabela acima; (ii) `*_blank`: a imagem em branco; (iii) `gain_*`: ganho pareado por classe
(ataque menos controle). Nos regimes sobre o cliente, só um ganho positivo indica informação
específica dele; no regime `global`, o ganho mede o que o treino pôs no modelo.

**Suítes (`experiments/suites/*.yaml` e `plugins/*/suites/*.yaml`, `scripts/run_suite.py`).** Conjunto de condições x
sementes, execução paralela retomável (1 thread do PyTorch por processo), extração de métricas
(`evaluation/suite.py`) e comparação com uma condição de referência por Wilcoxon pareado por
semente com correção de Holm (Mann-Whitney [40] mantido em colunas `mw_*` para comparar com
[12]); uma condição pode declarar a própria referência (`reference`); `scripts/make_report.py` gera tabelas e figuras; `scripts/run_queue.py` encadeia suítes
com retomada automática. Só o processo principal escreve em `rows.jsonl`.

### 6.2 Isolamento de contribuições (extensão `plugins/contribution_isolation`)

#### 6.2.1 Modelo

Seja `G_i` a contribuição do cliente `i` e `p_ri` o peso de `i` na rodada `r`. O servidor
observa `A_r = sum_i p_ri G_i` (média ponderada) e conhece a matriz `P` de participação
(linhas `r`, colunas `i`). Se a contribuição de cada cliente for **constante entre rodadas**,
vale `A = P G` e a recuperação `G_hat = pinv(P) A` isola as contribuições individuais quando
`P` tem posto completo. É o ataque com `P` conhecida descrito por So et al. [14, apêndice H.2],
que motiva a defesa deles; Lam et al. [13] tratam o caso mais difícil, em que `P` é desconhecida
e reconstruída por otimização inteira, e chamam o caso com `P` conhecida de regressão linear
simples.

#### 6.2.2 Condições explícitas (hipóteses, não suposições)

O ataque é formulado como hipótese com condições verificáveis; juntas, elas dão recuperação
**exata**:

1. **Modelo global fixo entre rodadas** (`keep_global_fixed` ou `freeze_after_round`), de modo
   que o ponto de partida do treino local não muda;
2. **Treinamento local determinístico** com semente fixa por cliente, produzindo o mesmo
   delta a cada rodada enquanto (1) valer;
3. **Conhecimento ou controle da composição** (servidor passivo conhece `P`; ativo escolhe
   `P`);
4. **Posto de `P`**: a recuperação é exata com posto completo, parcial caso contrário (o
   posto e o número de condição são registrados).

Com o modelo evoluindo, a recuperação é apenas aproximada ([13, 14] discutem esse regime). A
plataforma verifica as condições 1 e 2 (estabilidade das contribuições medida na verdade
fundamental) e mede o efeito de violações: ruído, erro numérico do CKKS, modelo evoluindo,
semente nova por rodada (`training.reseed_each_round`) e participação completa (posto 1,
controle negativo).

#### 6.2.3 Métricas do ataque

Por cliente: erro relativo L2 e similaridade de cosseno entre `G_hat_i` e a contribuição real,
pós-defesa (o que o cliente enviou) e pré-defesa (o sinal original; com ruído, o erro
pré-defesa é o que importa para a privacidade). Agregadas: média, mediana e métricas de `P`
(posto, condição). Os ataques de reconstrução recebem `G_hat` como entrada; a métrica final é
a qualidade da reconstrução de dados.

**Aquecimento e congelamento (`server.freeze_after_round`).** O servidor deixa o modelo global
evoluir com participação completa por W rodadas e depois o congela; a seleção de participantes
só vale após o congelamento. O isolamento usa apenas as rodadas pós-congelamento, cumprindo a
condição 1 (seção 6.2.2) com um modelo já treinado. Congelar na inicialização foi descartado (a
inversão não sai do lugar, confiança 0,10).

### 6.3 Inversão de gradientes sobre a atualização (extensão `plugins/gradient_inversion`)

Alvo: as amostras de treino do cliente, a partir do delta que o servidor obtém (regime
individual ou isolado pela seção 6.2). O servidor conhece n_i (pesos do FedAvg) e os
hiperparâmetros do treino local. Métodos (`update_matching.py`):

- **analítico da primeira camada** [7, 5]: x = dW_j / db_j para cada neurônio j com db_j != 0;
  exato para uma amostra, mesmo com vários passos locais; com várias amostras, cada razão é uma
  combinação delas, exata quando o neurônio é ativado por uma única amostra (argumento de
  [17, seção 5.2]);
- **casamento de atualização** [4, 5]: otimiza n_i imagens fictícias para que o treino local
  desenrolado (passos de lote completo, grafo diferenciável) reproduza o delta observado;
  objetivo padrão `cosine_layer` (média por tensor de 1 - cosseno; `cosine` é o cosseno único
  de [5]) com variação total. O orçamento das suítes (500 iterações, 1 início) é bem menor que o de
  [5]; resultados negativos do casamento são limites inferiores (suíte `gi_orcamento`);
- **imprint** [18] (servidor ativo, `model_manipulation`): a primeira camada é trocada por
  faixas de brilho e a diferença entre neurônios vizinhos isola uma amostra.

Hipóteses registradas em toda execução: rótulos `known` (oráculo), `inferred` (contagens pelo
delta do viés da saída, método de [44, 45]) ou `optimize`; início `random` ou `analytic` (com os
rótulos inferidos alinhados aos candidatos); `simulation_exact` (falso quando o minilote é menor
que n_i e a ordem dos minilotes é desconhecida). Avaliação: atribuição um a um (húngara) por
SSIM entre reconstruções e amostras reais, SSIM, PSNR e MSE na escala 0-255, fração recuperada
(SSIM >= 0,5) e fração exata (erro máximo abaixo de 1/255). Controles: o mesmo ataque sobre o
delta de **outro cliente**, avaliado contra as amostras do alvo (`*_control`; ausente, com
motivo registrado, quando os outros clientes têm o mesmo delta estimado), imagem nula nas duas
escalas (`blank_*`) e ganho (`gain_*`).

### 6.4 Inferência de pertencimento (`plugins/gradient_inversion/membership.py`, acréscimo)

Não prevista na proposta. Inspirada no limiar sobre a perda de Yeom et al. [23]: o escore é a
queda da perda de cada amostra entre o modelo global e o modelo global mais o delta do cliente;
as métricas são a AUC e a vantagem do melhor limiar escolhido depois de ver os escores
(oráculo, não o adversário de limiar fixo da definição 4 de [23]), sempre ao lado do controle
(o mesmo escore com o delta de outro cliente).

## 7. Defesas

### 7.1 Ruído gaussiano local (linha de base de DP)

Ruído gaussiano somado ao delta do cliente, com corte L2 opcional (`clip_norm`). Duas
convenções: `relative_delta` (padrão), `sigma = noise_scale * ||v||_2 / sqrt(d)`, que depende
dos dados; e `absolute`, `sigma = noise_scale`, que equivale a somar ruído aos pesos locais como
no artigo [12]. Sem corte, a sensibilidade não é limitada e nenhuma das duas dá garantia formal
de privacidade diferencial [36, 37]; o mecanismo é uma linha de base, e os níveis de ruído não
são comparáveis entre convenções. `noise_scale = 0` é operação nula determinística. A semente do
ruído varia por (cliente, rodada). Ponto de investigação: o ruído por rodada é atenuado pela
acumulação multi-rodada (média implícita nos mínimos quadrados), efeito esperado pela
composição e que a plataforma mede.

### 7.2 Agregação segura simulada [15]

Simula a funcionalidade e o mascaramento básico: cada par de clientes deriva uma máscara
aditiva gaussiana comum a partir de uma semente; um soma `+m`, o outro `-m`, de modo que a soma
observada coincide com a soma real (a menos do arredondamento em ponto flutuante), mas vetores
individuais nunca existem em claro no servidor. Não implementa aritmética modular, máscara
dupla, compartilhamento de segredo nem tolerância a desistências. A plataforma usa esse
mecanismo para materializar o cenário "servidor vê apenas agregados", alvo do isolamento
multi-rodada [13, 14] (seção 6.2).

### 7.3 Criptografia homomórfica (extensão experimental)

Protótipo CKKS [30] sobre TenSEAL [35]: contexto com grau do polinômio e cadeia de módulos
configuráveis (padrão N = 8192 com 200 bits de módulo, dentro do limite de 218 bits clássico e
202 bits quântico do padrão [46] para 128 bits de segurança); clientes cifram o delta; o
servidor pondera por `p_ri` e soma sobre cifras; a decifração é **simulada** (o ambiente
detém a chave secreta no lugar dos clientes). O servidor nunca decifra cifras individuais. A
cifragem do TenSEAL não é semeada, então execuções com CKKS variam na ordem de 1e-7.

Escopo explícito: **não** é FHE multi-chave nem reprodução do FedAvg-FHEMK [33] (seção 5.3).
Não são implementados: arranjo multi-chave ou de limiar, tolerância a desistências, fase de
configuração. Limitação registrada: o CKKS sem ruído extra na decifração não tem segurança
IND-CPA-D, e uma única decifração de cifra conhecida pode revelar a chave [31, seção 4.1]; a
correção (ruído calibrado para o pior caso e limite de decifrações [32]) não está implementada.

### 7.4 Seleção estruturada por lotes (`participation.mode: batch_partition`)

Defesa de protocolo contra o vazamento multi-rodada, inspirada na seleção por lotes de So et
al. [14]: os clientes são particionados uma vez em lotes fixos de tamanho `group_size` (um
resto menor é fundido ao último lote) e cada rodada sorteia `groups_per_round` lotes inteiros.
Colunas de `P` de um mesmo lote são idênticas, logo posto(P) <= número de lotes e o isolamento
só obtém a média de cada lote. Protege contra o servidor que segue a seleção; com
`server.active_composition` o servidor a ignora (medido em `def_batch_partition` e
`gi_regimes`). Não reproduz as garantias formais nem o critério de justiça de [14].

## 8. Cenário controlado e cenário de adaptação eficiente

- **Cenário controlado (validação):** MNIST [41] (também Fashion-MNIST [42] e KMNIST [43],
  mesmo formato 28x28, via `data.dataset`), MLP ou CNN pequenas, 5 clientes, partições IID com
  número fixo de amostras por cliente, CPU, determinismo bit a bit (exceto com CKKS, seção
  7.3). É onde as condições matemáticas do isolamento são verificadas e as comparações sem
  defesa, com ruído e sob HE acontecem.
- **Cenário de adaptação eficiente (secundário):** LoRA [24]; a inversão de gradientes em
  adaptadores é estado da arte recente [25, 26, 27, 28, 29] e não é reivindicada como novidade;
  o interesse é reutilizar a plataforma para medir o que sobrevive às proteções nesse regime.
  Implementado em `models/lora.py` (`model.name: lora_mlp`), sem a biblioteca PEFT: MLP
  pré-treinada no Fashion-MNIST e congelada (fora do `state_dict`), adaptadores de posto
  `rank` em todas as camadas, ajuste federado no MNIST; o delta federado contém só os
  adaptadores. `pretrained_mlp` faz o ajuste completo do mesmo modelo-base. O ataque analítico
  usa as linhas de dA da primeira camada (múltiplos da entrada; escala e sinal normalizados).
  Suítes `lora_rank` (posto x vazamento x utilidade) e `lora_he` (posto x custo do CKKS).

## 9. Métricas

- **Privacidade:** erro relativo L2 e cosseno da recuperação de contribuições; (imagens)
  MSE, PSNR e SSIM [39] (implementação do scikit-image com os parâmetros padrão, janela
  uniforme 7x7, a mesma do código de [12]); na inversão de modelo, correlação com a imagem média
  da classe e acerto da classe (seção 6.1); na inversão de gradientes, fração recuperada e fração
  exata; sempre com controles; AUC e vantagem da inferência de pertencimento.
- **Utilidade:** acurácia e perda de teste do modelo global por rodada.
- **Eficiência:** tempo de treino local, de cifragem, de agregação e de decifração; tamanho das
  cifras; erro numérico da agregação cifrada; memória residente do processo.

## 9.1 Integração com o Flower

O núcleo próprio é a referência de controle experimental. Para validar que ele não introduz
artefatos de orquestração, o adaptador `experiments/flower_adapter.py` reproduz o mesmo laço
sobre o Flower [3]: `PlatformNumPyClient` reutiliza o `FederatedClient` (mesmas partições,
sementes e defesas de cliente) e `RecordingFedAvg` (Strategy) define a composição, registra as
observações com a mesma semântica (`RoundObservation`) e alimenta o ataque de isolamento. O
adaptador recusa o que não implementa (composição ativa, congelamento, adulteração do modelo,
momento, semente nova por rodada, defesas além do ruído local). A equivalência da média do
servidor com a função de agregação do Flower é testada à parte (`tests/test_aggregation.py`).

A simulação do Flower depende do Ray, que não inicializa no Windows. Ela roda no WSL (Ubuntu
26.04, Python 3.14, torch 2.14.1 CPU, flwr 1.40.0, Ray 2.55.1; instruções no README) e foi
validada em 2026-11-15 em três cenários: isolamento com grupos aleatórios (12 rodadas), modelo
evoluindo sem defesa (20 rodadas) e isolamento com ruído local (24 rodadas). Em todos, os
participantes coincidem rodada a rodada, a diferença relativa máxima dos agregados é de 2e-8 a
2,4e-6 (transporte em float32 no Flower), a acurácia final é idêntica e o isolamento dá o
mesmo posto e o mesmo erro (2,5e-15 sem defesa; 0,005947 com ruído) nos dois caminhos. Isso
valida o laço, o despacho e o transporte; não valida o cenário com servidor ativo.
`tests/test_flower_e2e.py` repete a verificação (pulado no Windows).

## 10. Reprodutibilidade e determinismo

- `seed_everything(seed)`: `random`, `numpy`, `torch` (CPU e CUDA), com derivação de sementes
  por escopo (cliente `i` usa `f(seed, i)`; ruído usa `(seed, i, rodada)`).
- Treino local: `torch.manual_seed(seed_cliente)` fixo entre rodadas; `DataLoader` com
  `num_workers=0` e `Generator` semeado.
- No CPU, com o mesmo número de threads do PyTorch, a reprodução é bit a bit (teste
  automatizado), exceto com CKKS (seção 7.3). As suítes usam 1 thread por processo. Na GPU, o
  determinismo é aproximado; resultados controlados rodam em CPU.
- Versões fixadas em `requirements.txt`; `environment.json` por execução.

## 11. Limitações conhecidas (a documentar na monografia)

1. A decifração do HE é simulada; não há CKKS multi-chave ou de limiar real [33].
2. A agregação segura simulada não trata desistência nem corrupção de clientes [15].
3. O isolamento exato pressupõe contribuição constante; violações são medidas, não
   ignoradas.
4. Modelos pequenos e execução num único processo: o cenário é cross-silo controlado, não uma
   implantação real; o objetivo é controlabilidade experimental.
5. O ruído gaussiano local não é um mecanismo de DP com garantia formal (seção 7.1).
6. Nenhum resultado sob HE constitui quebra criptográfica (seção 5.3).

## Referências citadas (numeração do guia)

[1] McMAHAN, B. et al. Communication-Efficient Learning of Deep Networks from Decentralized
Data. AISTATS 2017.
[3] BEUTEL, D. J. et al. Flower: A Friendly Federated Learning Research Framework.
arXiv:2007.14390.
[4] ZHU, L.; LIU, Z.; HAN, S. Deep Leakage from Gradients. NeurIPS 2019.
[5] GEIPING, J. et al. Inverting Gradients - How easy is it to break privacy in federated
learning? NeurIPS 2020.
[7] PHONG, L. T. et al. Privacy-Preserving Deep Learning via Additively Homomorphic
Encryption. IEEE TIFS, v. 13, n. 5, 2018.
[11] FREDRIKSON, M.; JHA, S.; RISTENPART, T. Model Inversion Attacks that Exploit Confidence
Information and Basic Countermeasures. ACM CCS 2015.
[12] MANHÃES, B. V.; FERREIRA, J. P. M. F.; THOMAZ, G. A.; CAMPISTA, M. E. M. Avaliação da
Privacidade Diferencial Aplicada ao Aprendizado Federado Através de Ataques de Inversão de
Modelo. SBSeg 2025, p. 211-225.
[13] LAM, M. et al. Gradient Disaggregation: Breaking Privacy in Federated Learning by
Reconstructing the User Participant Matrix. ICML 2021.
[14] SO, J. et al. Securing Secure Aggregation: Mitigating Multi-Round Privacy Leakage in
Federated Learning. AAAI 2023.
[15] BONAWITZ, K. et al. Practical Secure Aggregation for Privacy-Preserving Machine
Learning. ACM CCS 2017.
[17] BOENISCH, F. et al. When the Curious Abandon Honesty: Federated Learning Is Not Private.
IEEE EuroS&P 2023.
[18] FOWL, L. et al. Robbing the Fed: Directly Obtaining Private Data in Federated Learning with
Modified Models. ICLR 2022.
[23] YEOM, S. et al. Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting.
IEEE CSF 2018.
[24] HU, E. J. et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.
[25] SAMI, H. U. et al. Gradient Inversion Attacks on Parameter-Efficient Fine-Tuning. CVPR
2025.
[26] SAMI, H. U.; SEN, S.; GULER, B. MineGrad: Gradient Inversion Attacks on LoRA Fine-Tuning.
AISTATS 2026.
[27] XIE, J. et al. ReCIT: Reconstructing Full Private Data from Gradient in
Parameter-Efficient Fine-Tuning. arXiv:2504.20570.
[28] CHEN, S. et al. Reconstructing Training Data from Adapter-based Federated LLMs. WWW 2026.
[29] SHI, S. et al. From Efficiency to Leakage: Privacy Backdoor in PEFT. arXiv:2606.20553.
[30] CHEON, J. H. et al. Homomorphic Encryption for Arithmetic of Approximate Numbers.
ASIACRYPT 2017.
[31] LI, B.; MICCIANCIO, D. On the Security of Homomorphic Encryption on Approximate Numbers.
EUROCRYPT 2021.
[32] LI, B. et al. Securing Approximate Homomorphic Encryption using Differential Privacy.
CRYPTO 2022.
[33] ROSA, G. S.; PEREIRA, H. V. L. FedAvg-FHEMK: Aprendizado Federado Seguro com
Criptografia Homomórfica Multi-Chave Eficiente. SBRC 2026, p. 786-799.
[35] BENAISSA, A. et al. TenSEAL: A Library for Encrypted Tensor Operations Using Homomorphic
Encryption. arXiv:2104.03152.
[36] DWORK, C.; ROTH, A. The Algorithmic Foundations of Differential Privacy. 2014.
[37] ABADI, M. et al. Deep Learning with Differential Privacy. ACM CCS 2016.
[39] WANG, Z. et al. Image Quality Assessment: From Error Visibility to Structural Similarity.
IEEE TIP, 2004.
[40] MANN, H. B.; WHITNEY, D. R. On a Test of Whether One of Two Random Variables Is
Stochastically Larger than the Other. 1947.
[41] LECUN, Y. et al. Gradient-Based Learning Applied to Document Recognition. Proc. IEEE, 1998.
[42] XIAO, H.; RASUL, K.; VOLLGRAF, R. Fashion-MNIST. arXiv:1708.07747, 2017.
[43] CLANUWAT, T. et al. Deep Learning for Classical Japanese Literature. arXiv:1812.01718.
[44] GENG, J. et al. Towards General Deep Leakage in Federated Learning. arXiv:2110.09074.
[45] DIMITROV, D. I. et al. Data Leakage in Federated Averaging. TMLR 2022.
[46] ALBRECHT, M. et al. Homomorphic Encryption Standard. 2018.
