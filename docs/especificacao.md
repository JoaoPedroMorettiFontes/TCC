# Especificação da plataforma e dos modelos de ameaça (Etapa 1)

Documento de trabalho da Etapa 1 da metodologia. Define a arquitetura modular, as interfaces
de ataques e defesas, o schema de registro de experimentos e os modelos de ameaça
formalizados. Referências numeradas ao final [N]. Documento vivo: atualizar a cada mudança de
decisão arquitetural.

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
   selecionados por configuração YAML.
4. **Reprodutibilidade.** Cada execução registra configuração efetiva, versões de pacotes,
   sementes, métricas por rodada e artefatos numéricos.
5. **Separação de escopos.** Confidencialidade criptográfica (quebrar a criptografia) é
   distinta de privacidade contra inferência (explorar o que o protocolo legitima revelar).
   Servidor passivo é distinto de servidor ativo.

## 2. Arquitetura modular

```
federated/
  client.py              cliente federado (treino local determinístico; aplica defesas de cliente)
  server.py              laço de rodadas; compõe a observação do servidor; avaliação por rodada
  aggregation.py         agregadores (FedAvg ponderado por amostras)
  participant_selection.py  políticas de seleção (completa, grupos fixos, aleatória, ativas)
  state.py               utilitários de estado/parametrização (achatar, reconstruir, aplicar delta)
  types.py               ClientUpdate, RoundObservation
models/                  MLP do cenário controlado; adaptação eficiente (PEFT/LoRA) como extensão
data/                    MNIST; partições IID e Non-IID
defenses/
  dp/local_dp.py         privacidade diferencial local (ruído gaussiano sobre o vetor de atualização)
  secure_agg/masking.py  simulação de agregação segura (máscaras aditivas pareadas) [3]
  he/ckks.py             protótipo CKKS (TenSEAL): cifra, soma sobre cifras, decifração colaborativa simulada
attacks/
  base.py                interface Attack
  common.py              UpdateCollector: delta de um cliente por regime (individual ou isolado)
  isolation/             isolamento de contribuições via observações acumuladas multi-rodada
  gradient_inversion/    inversão de modelo (SBSeg 2025) e inversão de gradientes (seção 6.5)
evaluation/              métricas de privacidade/utilidade/eficiência; registro de execuções
experiments/             runner, configurações YAML (configs/) e suítes (suites/)
ui/                      interface Streamlit (app.py), serviços (services.py), visualizações (viz.py)
```

Explicação didática de todos os módulos, conceitos e resultados: `docs/guia_completo.md`.

### 2.1 Representação canônica de atualização

O vetor de contribuição de um cliente é o **delta** entre o estado local após treino e o
estado global recebido, achatado em `float64` numa ordem determinística (a ordem de inserção
do `state_dict`). Como a agregação FedAvg é linear, o servidor atualiza o modelo global por
`w_global <- w_global + media_ponderada(deltas)`; isso é algebricamente idêntico à média
ponderada dos estados locais. A representação em delta é a unidade de troca de todos os
módulos (agregação, defesas, ataques, HE), o que unifica os caminhos em texto claro e cifrado.

### 2.2 Laço federado

Para cada rodada `r`:

1. O servidor seleciona os participantes (política configurada ou, no modo ativo, sugestão
   do ataque).
2. Cada cliente recebe o estado global atual (ou o estado fixo, se `keep_global_fixed`),
   treina localmente com semente fixa e produz o delta `G_i`.
3. Defesas de cliente transformam `G_i` antes do envio (DP adiciona ruído; HE cifra). O que o
   servidor recebe é exatamente o resultado dessa transformação.
4. O servidor compõe a `RoundObservation` conforme o modo de observação:
   - `individual`: o servidor vê cada `G_i` (FedAvg clássico);
   - `aggregate`: o servidor vê apenas a média ponderada `A_r = sum_i p_ri G_i` com
     `p_ri = n_i / N_r` (simula agregação segura ou agregado decifrado);
   - HE (`he_ckks`): as cifras individuais são visíveis mas opacas; o servidor soma sobre
     cifras e obtém o agregado por decifração colaborativa simulada.
5. O ataque registra a observação. O servidor aplica `A_r` ao modelo global, salvo quando
   `keep_global_fixed` estiver ativo (condição de contribuição constante, ver seção 6.2).

## 3. Interfaces plugáveis

### 3.1 Ataques

```python
class Attack:
    def observe(self, obs: RoundObservation) -> None: ...
    def finalize(self, ground_truth: GroundTruth | None) -> dict: ...
    # opcional (servidor ativo):
    def propose_participants(self, round_idx, available, history) -> list[int] | None: ...
```

A verdade fundamental (vetores individuais reais por rodada) só é entregue em `finalize`,
para medição; nenhum ataque a acessa durante a execução.

### 3.2 Defesas

- Defesa de cliente: `transform(vector, client_id, round_idx) -> (vector | None, meta)`.
  Devolve `None` no lugar do vetor quando o envio é apenas cifra (HE), impedindo uso
  acidental do texto claro pelo servidor.
- Defesa de servidor: função de agregação sobre o que o servidor recebe (soma de cifras,
  combinação de máscaras de agregação segura).

### 3.3 Seleção de participantes

Interface `select(round_idx, num_clients) -> list[int]`. Modos implementados: `full`,
`fixed_group`, `random(k)`, `pairs` (enumeração de pares para servidor ativo), `rotation`,
`batch_partition` (lotes fixos de clientes, defesa da seção 7.4) e, com
`server.active_composition`, a delegação ao ataque. Todas as políticas são determinísticas dada
a semente.

## 4. Schema de registro de resultados

Diretório por execução: `results/<timestamp>__<nome>__seed<N>/`

| Artefato | Conteúdo |
| --- | --- |
| `config.yaml` | configuração efetiva (após overrides) |
| `environment.json` | versões de Python/pacotes, plataforma, commit git (se houver) |
| `rounds.csv` | uma linha por rodada: participantes, acurácia, custos, agregado observado |
| `observations.npz` | matriz `A` (rodadas x dimensão) e matriz `P` (rodadas x clientes) observadas |
| `ground_truth.npz` | vetores individuais por rodada (somente avaliação) |
| `attack_results.json` | métricas do ataque (recuperação por cliente, posto/condição de `P`) |
| `attack_artifacts.npz` | imagens reconstruídas, candidatos analíticos, trajetória da otimização |
| `summary.json` | consolidado: utilidade final, custos agregados, métricas do ataque |

A verdade fundamental é gravada só a partir de `server.freeze_after_round` (as rodadas de
aquecimento não são usadas por nenhum ataque), e o histórico do servidor não retém os vetores
individuais nem o estado distribuído depois que o ataque os recebe (economia de memória em
modelos largos).

Campos identificadores por execução: `run_id` (timestamp), `name`, `seed`, `config_hash`.
Métricas por rodada (CSV): `round`, `participants`, `test_accuracy`, `test_loss`,
`local_train_time_s` (soma), `defense_time_s` (soma), `aggregate_bytes`, `aggregate_time_s`,
`decrypt_time_s`, `ckks_numeric_error_rel`, `process_rss_mb` (memória residente do processo,
custo de memória pedido na proposta; medida grosseira, inclui o processo inteiro).

## 5. Modelos de ameaça formalizados

### 5.1 Servidor passivo (honesto-mas-curioso)

- **Capacidades:** executa o protocolo corretamente; observa tudo que o protocolo
  legitimamente revela: composição dos grupos (que ele mesmo define), agregados por rodada
  (e, sob HE, as cifras individuais, sem chave secreta efetiva), modelo global ao longo das
  rodadas.
- **Não pode:** alterar contribuições, forjar entradas, obter chaves secretas de clientes,
  violar a confidencialidade criptográfica da extensão HE (a decifração colaborativa exige a
  cooperação dos clientes; na simulação, o ambiente controlado detém a chave no lugar deles).
- **Ataques no escopo:** isolamento de contribuições a partir de observações acumuladas
  multi-rodada (seção 6), inferência de pertencimento e inversão de gradientes (extensão).

### 5.2 Servidor ativo (extensão do modelo de ameaça original)

- **Capacidades adicionais (explicitamente concedidas pela plataforma):** escolher a
  composição dos grupos de cada rodada; manter o modelo global fixo entre rodadas; manipular
  o estado global distribuído.
- **Enquadramento:** o protocolo de referência do lado criptográfico (FedAvg-FHEMK [12])
  assume servidor semi-honesto. Ataques ativos são extensões do modelo de ameaça, não
  vulnerabilidades do protocolo original. Toda capacidade ativa é um campo de configuração
  rastreável (`server.active_composition`, `server.keep_global_fixed`).

### 5.3 Fronteira metodológica

Não se reivindica quebra de criptografia em nenhum cenário. Sob HE, o servidor não decifra
cifras individuais e não deriva a chave; o ataque explora os **agregados decifrados
legitimamente ao longo das rodadas** (necessários para o treinamento) combinados com a
**matriz de participação que o servidor controla/observa**. Essa é a lacuna investigada: o
que permanece exposto sob proteção criptográfica por rodada quando o processo é multi-rodada.

## 6. Ataque de isolamento de contribuições (núcleo da hipótese central)

### 6.1 Modelo

Seja `G_i` a contribuição do cliente `i` e `p_ri` o peso de `i` na rodada `r`. O servidor
observa `A_r = sum_i p_ri G_i` (média ponderada do agregado) e conhece a matriz
`P` de participação (linhas `r`, colunas `i`). Se a contribuição de cada cliente for
**constante entre rodadas**, vale `A = P G` e a recuperação `G_hat = pinv(P) A` isola as
contribuições individuais quando `P` tem posto completo. Esse é o ataque de desagregação de
gradientes [1], na forma multi-rodada que também fundamenta a análise de vazamento acumulado
de agregação segura [2].

### 6.2 Condições explícitas (hipóteses, não suposições)

O ataque é formulado como hipótese com condições verificáveis:

1. **Modelo global fixo entre rodadas** (`keep_global_fixed`), de modo que o ponto de partida
   do treino local não muda;
2. **Treinamento local determinístico** com semente fixa por cliente, produzindo o mesmo
   delta a cada rodada enquanto (1) valer;
3. **Conhecimento/controle da composição** (servidor passivo conhece `P`; ativo escolhe `P`);
4. **Posto de `P`**: a recuperação é exata com posto completo, parcial caso contrário (o
   posto e o número de condição são registrados e analisados).

A plataforma verifica empiricamente as condições 1 e 2 (estabilidade das contribuições
medida na verdade fundamental) e mede o efeito de violações: ruído de DP, erro numérico de
CKKS, participação completa (posto 1, negativo de controle).

### 6.3 Métricas do ataque

Por cliente: erro relativo L2 e similaridade de cosseno entre `G_hat_i` e a contribuição real
(pós-defesa, que é o que o cliente enviou; e pré-defesa, para medir quanto do sinal original
sobrevive à defesa). Agregadas: média, mediana, e métricas de `P` (posto, condição). Ataques
posteriores (inversão de gradientes) recebem `G_hat` como entrada; a métrica final é a
qualidade da reconstrução de dados.

### 6.4 Inversão de modelo sobre contribuições (`attacks/gradient_inversion`)

Porte para PyTorch dos dois ataques do artigo SBSeg 2025 [14], conferidos contra o código
original (MIT). Ambos reconstroem uma imagem da classe-alvo a partir dos pesos do cliente
(`estado global + delta`): *loss-based* (descida de gradiente na entropia cruzada da
classe-alvo, imagem inicial nula, 3000 iterações, taxa 0.01, clip em [0, 1]) e *naive*
(escalada por perturbação localizada, aceita se a confiança da classe-alvo não diminui).
Observação de fidelidade: o código original declara `momentum=0.9` mas não o aplica; o
padrão aqui é `momentum=0.0`, com o parâmetro exposto. A avaliação usa MSE/PSNR/SSIM na
escala 0-255 contra a amostra real da classe-alvo de maior SSIM, e o teste de Mann-Whitney
entre condições (`evaluation/stats.py`, `scripts/run_inversion_sweep.py`).

Entrada, conforme o modelo de observação: **regime individual** (delta do cliente na última
rodada em que participou) ou **regime agregado** (`G_hat` do isolamento da seção 6, que exige
modelo global fixo; a plataforma registra `global_fixed` e o posto de `P`). As imagens reais
só são entregues ao ataque para medição em `finalize`. O servidor passa a registrar o estado
global distribuído em `RoundObservation.global_state`. Diferença de convenção de DP: o artigo
perturba os pesos, a plataforma perturba o delta (seção 7.1); os valores de `noise_scale` não
são diretamente comparáveis.

**Controles obrigatórios da inversão.** O SSIM do artigo (melhor correspondência, escala
0-255) é maior para uma imagem em branco do que para a reconstrução do ataque, e sozinho
não indica vazamento. A plataforma registra, em toda execução: (i) `*_control`: a mesma
inversão aplicada ao estado global sem a contribuição do cliente; (ii) `*_blank`: a imagem
em branco; (iii) `gain_*`: ganho pareado por classe (ataque menos controle). Só um ganho
positivo indica informação específica do cliente. MSE/PSNR são reportados junto com o SSIM.

**Aquecimento e congelamento (`server.freeze_after_round`).** O servidor ativo pode deixar
o modelo global evoluir com participação completa por W rodadas e depois congelá-lo; a
seleção de participantes só vale após o congelamento. O isolamento usa apenas as rodadas
pós-congelamento (`start_round`), cumprindo a condição 1 com um modelo já treinado. Congelar
na inicialização foi descartado (a inversão não sai do lugar, confiança 0.10). A opção
`training.reseed_each_round` viola a condição 2 (treino local determinístico) de propósito,
para o estudo de sensibilidade.

**Suítes (`experiments/suites/*.yaml`, `scripts/run_suite.py`).** Conjunto de condições x
sementes, execução paralela retomável, extração de métricas (`evaluation/suite.py`) e
Mann-Whitney contra uma condição de referência; `scripts/make_report.py` gera tabelas e
figuras; `scripts/run_queue.py` encadeia suítes com retomada automática. Só o processo principal
escreve em `rows.jsonl` (no Windows, anexar a partir de vários processos não é atômico).

### 6.5 Inversão de gradientes sobre a atualização (`GradientInversionAttack`)

Alvo: as amostras de treino do cliente, a partir do delta que o servidor obtém (regime
individual ou isolado pela seção 6). O servidor conhece n_i (pesos FedAvg) e os hiperparâmetros
do treino local (ele os prescreve). Métodos (`attacks/gradient_inversion/update_matching.py`):

- **analítico da primeira camada** [27]: x = dW_j / db_j para cada neurônio j com db_j != 0;
  exato para uma amostra, mesmo com vários passos locais; com várias amostras, cada razão é uma
  combinação delas, exata quando o neurônio é ativado por uma única amostra;
- **casamento de atualização** [5, 6]: otimiza n_i imagens fictícias para que o treino local
  desenrolado (passos de lote completo, grafo diferenciável) reproduza o delta observado;
  objetivo padrão `cosine_layer` (média por tensor de 1 - cosseno) com variação total.

Hipóteses registradas em toda execução: rótulos `known` (oráculo), `inferred` (pelo delta do
viés da saída, regra do iDLG [28] generalizada para contagens) ou `optimize`; início `random` ou
`analytic`; `simulation_exact` (falso quando o minilote é menor que n_i e a ordem dos minilotes
é desconhecida). Avaliação: pareamento húngaro por SSIM entre reconstruções e amostras reais,
SSIM/PSNR/MSE na escala 0-255 e fração de amostras com SSIM >= 0,5. Controles: o mesmo ataque
sobre o delta de **outro cliente**, avaliado contra as amostras do alvo (`*_control`), imagem
nula (`blank_*`) e ganho (`gain_*`). Opção `average_individual`: com o modelo fixo, o servidor
que vê cada delta faz a média das observações repetidas do alvo (atenua ruído de DP).

## 7. Defesas

### 7.1 Privacidade diferencial local (referência) [26]

Ruído gaussiano somado ao delta do cliente: `sigma = noise_scale * ||v||_2 / sqrt(d)`, com
clipping L2 opcional (`clip_norm`). Convenção documentada e fixada para todos os
experimentos; `noise_scale = 0` é no-op determinístico. A semente do ruído varia por
(cliente, rodada), como requer o mecanismo. Ponto de investigação: o ruído de DP por rodada
é atenuado pela acumulação multi-rodada (média implícita nos mínimos quadrados), efeito que
a plataforma mede.

### 7.2 Agregação segura simulada [3]

Simulação fiel no essencial: cada par de clientes deriva uma máscara aditiva comum; um soma
`+m`, o outro `-m`, de modo que a soma observada coincide com a soma real, mas vetores
individuais nunca existem em claro no servidor. Sem abandono de clientes (tolerância a
dropouts fica como extensão). Custos de máscaras e bytes são medidos. A plataforma usa esse
mecanismo para materializar o cenário "servidor vê apenas agregados", que é o alvo do ataque
de isolamento multi-rodada [1, 2].

### 7.3 Criptografia homomorômica (extensão experimental)

Protótipo CKKS [11] sobre TenSEAL: contexto com grau de polinômio e cadeia de módulos
configuráveis; clientes cifram o delta; o servidor pondera por `p_ri` e soma sobre cifras; a
decifração é **colaborativa simulada** (o ambiente controlado detém a chave secreta no lugar
da coalizão de clientes). O servidor nunca decifra cifras individuais.

Escopo explícito: **não** é implementação de FHE multi-chave; o protocolo de referência é o
FedAvg-FHEMK [12], cuja reprodução completa não é requisito desta plataforma (análise de
viabilidade de menor prioridade). Não são implementados: arranjo multi-chave, resistência a
dropouts, fase de setup. Limitações registradas: ataques de decifração repetida (IND-CPA-D)
em CKKS [9, 10], com o número de decifrações do agregado limitado por rodada (uma), e o
registro do erro numérico da agregação cifrada.

### 7.4 Seleção estruturada por lotes (`participation.mode: batch_partition`)

Defesa de protocolo contra o vazamento multi-rodada, inspirada no Multi-RoundSecAgg [2]: os
clientes são particionados uma vez em lotes fixos de tamanho `group_size` (um resto menor é
fundido ao último lote, para ninguém ficar sozinho) e cada rodada sorteia `groups_per_round`
lotes inteiros. Colunas de P de um mesmo lote são idênticas, logo posto(P) <= número de lotes e
o isolamento só obtém a média de cada lote. Protege contra o servidor que segue a seleção; com
`server.active_composition` o servidor a ignora (condição medida em `def_batch_partition` e
`gi_regimes`). Não reproduz as garantias formais nem o critério de justiça de [2].

## 8. Cenário controlado e cenário moderno

- **Cenário controlado (validação):** MNIST [29] (também Fashion-MNIST [30] e KMNIST, mesmo
  formato 28x28, via `data.dataset`), MLP pequena, 5 clientes, partições IID com
  número fixo de amostras por cliente, CPU, determinismo bit a bit. É onde as condições
  matemáticas do ataque de isolamento são verificadas e as comparações
  sem/com DP/sob HE acontecem.
- **Cenário de adaptação eficiente (secundário):** família PEFT (LoRA [25]); a inversão de
  gradientes em adaptadores é estado da arte recente [7, 8, 21, 22, 23] e não é reivindicada
  como novidade; o interesse é reutilizar a plataforma para medir o que sobrevive às
  proteções nesse regime. Implementado em `models/lora.py` (`model.name: lora_mlp`): MLP
  pré-treinada no Fashion-MNIST e congelada (buffers fora do `state_dict`), adaptadores de posto
  `rank` em todas as camadas, ajuste federado no MNIST; o delta federado contém só os
  adaptadores. `pretrained_mlp` faz o ajuste completo do mesmo modelo-base. O ataque analítico
  usa as linhas de dA da primeira camada (múltiplos da entrada; escala e sinal normalizados).
  Suítes `lora_rank` (posto x vazamento x utilidade) e `lora_he` (posto x custo do CKKS).

## 9. Métricas

- **Privacidade:** erro relativo L2 e cosseno da recuperação de contribuições; (imagens)
  MSE/PSNR/SSIM [14]; (texto) exatidão de tokens, correspondência exata, distância de edição,
  taxa de recuperação, BLEU/ROUGE como secundárias; acurácia de inferência de pertencimento
  quando aplicável.
- **Utilidade:** acurácia/F1/perplexidade conforme a tarefa, avaliada sobre o modelo global.
- **Eficiência:** tempo de treino local, de cifragem, de agregação, de decifração; tamanho de
  cifra e de comunicação; erro numérico da agregação cifrada.

## 9.1 Integração com o Flower (estado e limitação)

O núcleo próprio é a referência de controle experimental. Para validar realismo
(o núcleo não introduz artefatos), o adapter `experiments/flower_adapter.py` reproduz o
mesmo laço sobre o Flower: `PlatformNumPyClient` reutiliza o `FederatedClient` (mesmas
partições, sementes e defesas de cliente) e `RecordingFedAvg` (Strategy) define a
composição, registra as observações com a mesma semântica (`RoundObservation`) e alimenta o
ataque de isolamento em tempo real. A comparação roda o mesmo cenário nos dois caminhos e
confere participantes, vetores agregados e acurácia final.

A simulação do Flower depende do Ray, que não inicializa no Windows (o raylet encerra durante
o startup). Ela roda no WSL (Ubuntu 26.04, Python 3.14, torch 2.14.1 CPU, flwr 1.40.0, Ray
2.55.1; instruções no README) e foi validada em 2026-11-15 em três cenários: isolamento com
grupos aleatórios (12 rodadas), modelo evoluindo sem defesa (20 rodadas) e isolamento com DP
local (24 rodadas). Em todos, os participantes coincidem rodada a rodada, a diferença relativa
máxima dos agregados é de 2e-8 a 2,4e-6 (transporte em float32 no Flower), a acurácia final é
idêntica e o ataque de isolamento dá o mesmo posto e o mesmo erro (2,5e-15 sem defesa;
0,005947 com DP) nos dois caminhos. `tests/test_flower_e2e.py` repete a verificação (pulado
no Windows).

## 10. Reprodutibilidade e determinismo

- `seed_everything(seed)`: `random`, `numpy`, `torch` (CPU e CUDA), com derivação de sementes
  por escopo (cliente `i` usa `f(seed, i)`; ruído de DP usa `(seed, i, rodada)`).
- Treino local: `torch.manual_seed(seed_cliente)` fixo entre rodadas; `DataLoader` com
  `num_workers=0` e `Generator` semeado; sem operações não determinísticas na MLP.
- No CPU, a reprodução é bit a bit (teste automatizado). Na GPU, o determinismo é
  aproximado; resultados controlados rodam em CPU.
- Grafo de dependências fixado em `requirements.txt`; `environment.json` por execução.

## 11. Limitações conhecidas (a documentar na monografia)

1. A decifração colaborativa de HE é simulada; não há CKKS multi-chave real [12].
2. A agregação segura simulada não trata abandono nem corrupção de clientes [3].
3. O ataque de isolamento pressupõe contribuição constante; violações são medidas, não
   ignoradas (a plataforma quantifica a sensibilidade).
4. Modelos pequenos e módulo único em memória: não representam implantações cross-device
   reais; o objetivo é controlabilidade experimental.
5. Nenhum resultado sob HE constitui quebra criptográfica (seção 5.3).

## Referências

[1] LAM, M. et al. Gradient Disaggregation: Breaking Privacy in Federated Learning by
Reconstructing the User Participant Matrix. ICML 2021 (PMLR v139).
[2] SO, J. et al. Securing Secure Aggregation: Mitigating Multi-Round Privacy Leakage in
Federated Learning. AAAI 2023 (IACR eprint 2021/771).
[3] BONAWITZ, K. et al. Practical Secure Aggregation for Privacy-Preserving Machine
Learning. ACM CCS 2017.
[4] McMAHAN, B. et al. Communication-Efficient Learning of Deep Networks from Decentralized
Data. AISTATS 2017.
[5] ZHU, L. et al. Deep Leakage from Gradients. NeurIPS 2019.
[6] GEIPING, J. et al. Inverting Gradients: How easy is it to break privacy in federated
learning? NeurIPS 2020.
[7] SAMI, H. U. et al. Gradient Inversion Attacks on Parameter-Efficient Fine-Tuning.
CVPR 2025.
[8] SAMI, H. U.; SEN, S.; GULER, B. MineGrad: Gradient Inversion Attacks on LoRA
Fine-Tuning. AISTATS 2026 (arXiv:2608.01521).
[9] LI, B.; MICCIANCIO, D. On the Security of Homomorphic Encryption on Approximate
Numbers. EUROCRYPT 2021 (eprint 2020/1533).
[10] LI, B. et al. Securing Approximate Homomorphic Encryption using Differential Privacy.
CRYPTO 2022 (eprint 2022/816).
[11] CHEON, J. H. et al. Homomorphic Encryption for Arithmetic of Approximate Numbers.
ASIACRYPT 2017.
[12] ROSA, G. S.; PEREIRA, H. V. L. FedAvg-FHEMK: Aprendizado Federado Seguro com
Criptografia Homomórfica Multi-Chave Eficiente. SBRC 2026, p. 786-799.
DOI: 10.5753/sbrc.2026.19794.
[13] KAIRouz, P. et al. Advances and Open Problems in Federated Learning. 2021.
[14] MANHÃES, B. V.; FERREIRA, J. P. M. F.; THOMAZ, G. A.; CAMPISTA, M. E. M. Avaliação da
Privacidade Diferencial Aplicada ao Aprendizado Federado Através de Ataques de Inversão de
Modelo. SBSeg 2025, p. 211-225.
[15] BAGLIN, I.; ZHU, X.; HADFIELD, S. FEDLAD: Federated Evaluation of Deep Leakage Attacks
and Defenses. arXiv:2411.03019, 2025.
[16] LIU, J. et al. SHE-LoRA: Selective Homomorphic Encryption for Federated Tuning with
Heterogeneous LoRA. ICLR 2026 (arXiv:2505.21051).
[17] OASIS: Defending against active reconstruction attacks. arXiv:2311.13739.
[18] BOENISCH, F.; DZIEDZIC, A.; SCHUSTER, R. et al. When the Curious Abandon Honesty:
Federated Learning Is Not Private. IEEE EuroS&P 2023, p. 175-199. (Corrigida em 2026-11-15: a
versão anterior atribuía a Boenisch o "Attack of the Tails", que é de Wang et al. e trata de
backdoor.)
[19] MONTAÑA-FERNÁNDEZ, P.; ORTEGA-FERNÁNDEZ, I. An Efficient Gradient-Based Inference
Attack for Federated Learning. arXiv:2512.15143.
[20] AGIC: Approximate Gradient Inversion Attack on Federated Learning. arXiv:2204.13784.
[21] CHEN, S. et al. Reconstructing Training Data from Adapter-based Federated LLMs.
WWW 2026 (arXiv:2601.17533).
[22] XIE, J. et al. ReCIT: Reconstructing Full Private Data from Gradient in Parameter-
Efficient Fine-Tuning. arXiv:2504.20570.
[23] SHI, S. et al. From Efficiency to Leakage: Privacy backdoors in PEFT.
arXiv:2606.20553.
[24] NGUYEN, T. et al. Active Membership Inference under Local Differential Privacy.
AISTATS 2023 (arXiv:2302.12685).
[25] HU, E. J. et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.
[26] HUANG, Y. et al. Evaluating Gradient Inversion Attacks and Defenses in Federated
Learning. NeurIPS 2021.
[27] PHONG, L. T.; AONO, Y.; HAYASHI, T.; WANG, L.; MORIAI, S. Privacy-Preserving Deep
Learning via Additively Homomorphic Encryption. IEEE TIFS, v. 13, n. 5, p. 1333-1345, 2018.
[28] ZHAO, B.; MOPURI, K. R.; BILEN, H. iDLG: Improved Deep Leakage from Gradients.
arXiv:2001.02610, 2020.
[29] LECUN, Y. et al. Gradient-Based Learning Applied to Document Recognition. Proceedings of
the IEEE, v. 86, n. 11, 1998.
[30] XIAO, H.; RASUL, K.; VOLLGRAF, R. Fashion-MNIST. arXiv:1708.07747, 2017.

A numeração [N] desta especificação é anterior ao guia; o guia (`docs/guia_completo.md`, seção
10) e `docs/referencias.md` usam uma numeração unificada e explicam cada referência.
