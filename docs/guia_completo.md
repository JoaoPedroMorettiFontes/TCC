# Guia completo do TCC

**Plataforma modular para testes de ataques e defesas de privacidade em aprendizado federado**
(extensão do artigo SBSeg 2025 [12])

Documento vivo. Ele existe para que você entenda 100% do que está no repositório: o que a
proposta promete, cada conceito usado, como o código funciona, o que cada experimento mostrou,
por que cada referência é citada e o que ainda falta. Ele é atualizado a cada mudança
relevante; o histórico fica na seção 12. A interface mostra este mesmo texto na aba **Guia**.

Convenções: citações numéricas [N] remetem à seção 10, onde cada referência é explicada.
Nomes de arquivos e chaves de configuração aparecem em `fonte fixa`. "Feito", "Parcial" e
"Pendente" indicam o estado de cada item. Última atualização: 2026-11-15.

---

## 1. Em uma página

**O que é o trabalho.** Uma plataforma em Python (PyTorch, TenSEAL, Streamlit) que simula
aprendizado federado (FL) de forma determinística e permite ligar e desligar, por arquivo de
configuração, *ataques* à privacidade e *defesas*. O servidor do FL registra explicitamente o que
observa em cada rodada, e os ataques só têm acesso a isso. A verdade (os dados e atualizações
reais) só é usada depois, para medir o quanto o ataque acertou.

**De onde vem.** O artigo SBSeg 2025 [12] avaliou se a privacidade diferencial (DP) protege um
cliente contra dois ataques de inversão de modelo, num FL de 5 clientes no MNIST. O TCC
generaliza esse estudo: mais ataques, mais defesas (incluindo criptografia), servidores
passivos e ativos, muito mais condições e sementes, controles experimentais e uma interface.

**A pergunta central.** Quando o servidor só vê *agregados* (agregação segura [15] ou
criptografia homomórfica [30]), o que ainda vaza de um cliente se o processo dura várias
rodadas e o servidor controla, ou apenas observa, quem participa de cada rodada?

**O que já se sabe (com números, seção 6):**

1. **O isolamento multi-rodada é exato.** Com a matriz de participação P de posto completo e
   o modelo global fixo, o servidor recupera a atualização individual de cada cliente com erro
   relativo de 1e-13 a 1e-16 sob agregação segura, e de 1e-7 sob CKKS. Isso ocorre sem quebrar
   criptografia alguma: o servidor usa só os agregados que o protocolo revela legitimamente
   [13, 14].
2. **As condições do isolamento são necessárias.** Ele falha com participação completa (posto
   1) e quando o modelo evolui ou o treino local não é determinístico (erro 0,36 a 0,74).
3. **O ruído de DP por rodada é atenuado pela repetição.** O erro do isolamento cai como
   1/raiz(k) com o número de rodadas k (quadruplicar as rodadas divide o erro por ~2), e a
   reconstrução de amostras volta: com sigma = 0,002, a média de 20 observações recupera 19% das
   amostras, contra 0% numa rodada só. E o pertencimento quase não sente a DP: AUC de 0,66 a
   0,69 mesmo com o ruído que anula toda reconstrução (seção 6.4, `gi_dp`). Com o modelo
   evoluindo e uma única observação, há uma janela sem custo: sigma de 0,0005 a 0,02 zera a
   reconstrução sem mudar a acurácia (0,72). O pertencimento, porém, continua significativo
   até o ruído que já custa 10 pontos de acurácia (`gi_utility`).
4. **A réplica reproduz o artigo [12], e os controles mudam a leitura dele.** Com lote
   completo, a plataforma chega aos valores das figuras do artigo: SSIM 0,281 contra ≈0,271,
   acurácia 0,94 contra ≈0,941, e a primeira queda de acurácia em sigma = 0,07. Mas inverter o
   modelo global sem a atualização do cliente dá o mesmo SSIM (ganho nulo, p = 0,50), e uma
   imagem em branco dá mais (0,325). A inversão de modelo sintetiza um representante da classe,
   não dados do cliente. Mesmo com o modelo congelado, o ganho é de só 0,003 de SSIM (seção
   6.3). É um resultado negativo importante, e a métrica é explicada na seção 3.6.
5. **A inversão de gradientes sobre a atualização isolada reconstrói amostras reais do
   cliente** (seção 6.4, 30 sementes). O ataque analítico da primeira camada [7] recupera, na
   mediana, 56% das 16 amostras do cliente-alvo com SSIM >= 0,5 quando o servidor vê o delta, e
   **exatamente o mesmo** quando ele só vê agregados (agregação segura com grupos aleatórios ou
   escolhidos), porque o isolamento é exato. O controle (mesmo ataque sobre o delta de outro
   cliente) fica no nível da imagem em branco. Participação completa anula o vazamento; lotes
   fixos de clientes [14] o reduzem para 19%, mas não o zeram. No modelo e tamanho exatos do
   artigo (10 neurônios, 50 amostras) a reconstrução por amostra quase não ocorre (2%), mas o
   pertencimento vaza (AUC 0,69 contra 0,47 do controle); camadas mais largas vazam mais por
   amostra (29% com 256 neurônios). O pertencimento segue o mesmo padrão por regime: AUC 0,68
   sob agregação segura e CKKS, igual à do servidor que vê o delta. Com participação completa,
   a AUC (0,57) é idêntica à do controle: vaza que a amostra estava na federação, não em qual
   cliente (`mia_regimes`).
6. **LoRA é um gargalo para a reconstrução, não para o pertencimento** (seção 6.6, 20
   sementes). Com posto 1 ou 2 nenhuma amostra é recuperada (81% no ajuste fino completo), mas
   a AUC de pertencimento fica entre 0,72 e 0,76, igual ou acima do ajuste completo (0,66). Até
   o posto 4, o delta cabe num bloco CKKS: 331 KB por cliente contra 6,6 MB, e o isolamento
   continua exato. Neste modelo pequeno, o posto que protege as amostras custa acurácia (0,30
   com r = 2 contra 0,64).
7. **Servidor que adultera o modelo: lote grande não protege** (seção 6.7). Com 64 imagens por
   cliente, o servidor passivo reconstrói 20; enviando uma primeira camada fabricada (Fowl et
   al. [18]), 58, com SSIM 0,97 por amostra, sem mudar o modelo global avaliado. É extensão
   explícita do modelo de ameaça. Com valores escolhidos a favor do atacante, a inversão de
   gradientes devolve as imagens literalmente (8 de 8, SSIM 0,98 por amostra; seção 6.8).
8. **Correção importante.** Até 2026-11-15 o runner ignorava `data.batch_size` e
   usava minilote 16 em todas as execuções. As suítes de isolamento declaravam 16 e continuam
   válidas. As três suítes do cenário do artigo (que declaravam lote completo de 50) foram
   refeitas: os números mudaram (e passaram a bater com o artigo), as conclusões não (seções
   6.3 e 9).

---

## 2. A proposta aprovada, explicada

O arquivo `Proposta_TCC_Joao_Pedro_Moretti_Ferreira_envio.odt` é a versão final e **não deve
ser alterada**. Abaixo, cada seção em linguagem direta e o compromisso que ela cria.

| Seção | O que diz | O que isso exige do trabalho |
| --- | --- | --- |
| Título | Plataforma modular para testes de ataques e defesas de privacidade em FL | A plataforma é o produto principal; os ataques e as defesas são componentes dela. |
| Tema | Implementações da área são dispersas; cada trabalho tem ambiente, ataques e métricas próprios | Um ambiente único, configurável, com métricas comuns e comparações justas. |
| Delimitação | Cross-silo; três dimensões (ambiente, ataques, defesas); protótipos sem reivindicar protocolos completos; fora do escopo quebrar criptografia, criar primitivas, reproduzir integralmente ataques, treinar modelos grandes, explorar falhas de bibliotecas | Modelos e dados pequenos; HE como protótipo (não FHE multi-chave real); nunca afirmar quebra criptográfica. |
| Justificativa | FL não centraliza dados, mas atualizações vazam [2, 3 da proposta]; o artigo anterior [4] mostrou DP mitigando inversão; ataques novos em LoRA [5-7] e servidores maliciosos | Partir do artigo SBSeg 2025, incluir LoRA como cenário moderno e servidor ativo. |
| Objetivo geral | Plataforma modular reprodutível onde defesas podem ser adicionadas e comparadas | Interfaces plugáveis, sementes, registro de tudo. |
| Objetivos específicos | (1) especificar arquitetura e ameaças; (2) núcleo determinístico; (3) inversão de gradientes e isolamento multi-rodada numa interface comum; (4) DP e HE com custos (cifragem, agregação, decifração, comunicação, memória); (5) passivo x ativo: o que depende da observação direta e o que sobrevive quando só saídas do protocolo estão disponíveis; (6) artefato reprodutível | Ver a tabela de estado na seção 7. |
| Metodologia | Seis etapas: especificação; ambiente; ataques e defesas; avaliação; sensibilidade e custos; consolidação | O trabalho segue essa ordem; a contingência é concluir 1 a 4 no cenário controlado. |
| Materiais | 16 GB de RAM, GPU, Python >= 3.11, Flower, PyTorch, biblioteca PEFT, biblioteca HE, scikit-image, SciPy, pandas, Matplotlib, Git, Linux (Kali opcional), Docker opcional; dados pequenos com objeto de reconstrução conhecido | MNIST e similares; GPU disponível mas experimentos controlados em CPU (determinismo). |
| Cronograma | Fase 1 out/2026 até fase 6 fev/2027 | Estamos adiantados: etapas 1 a 5 têm resultados no cenário controlado. |

Regras de conduta herdadas do planejamento (valem para todo texto do TCC): não alterar a
proposta; textos em português sem travessão e sem a sigla em inglês para "produto mínimo"
(dizer "escopo mínimo" ou "contingência"); não superafirmar novidade
(ataques a LoRA e HE com LoRA já existem [26, 29, 34]); ataques são hipóteses com condições
explícitas e resultados negativos valem; manter três distinções: quebrar a criptografia versus
explorar saídas legítimas do protocolo, servidor passivo versus ativo, confidencialidade
criptográfica versus privacidade contra inferência.

---

## 3. Conceitos fundamentais

### 3.1 Aprendizado federado e FedAvg [1, 2]

Há N clientes, cada um com dados próprios que nunca saem dele, e um servidor. Em cada rodada r:

1. O servidor escolhe os participantes da rodada e envia a eles o modelo global w.
2. Cada participante i treina localmente (algumas épocas de gradiente descendente sobre seus
   n_i exemplos) e obtém w_i. A **atualização** (ou delta) é G_i = w_i - w.
3. O servidor combina as atualizações pela média ponderada **FedAvg**:
   w <- w + soma_i p_ri G_i, com p_ri = n_i / (soma dos n_j dos participantes da rodada).

Na plataforma, a unidade de troca é sempre o delta achatado num vetor (`federated/state.py`).
Como a média é linear, somar a média dos deltas é o mesmo que fazer a média dos modelos locais.

**O que o servidor vê** depende do protocolo. No FedAvg clássico ele recebe cada G_i
(observação **individual**). Com agregação segura ou HE ele só obtém a soma ponderada
A_r = soma_i p_ri G_i (observação **agregada**). A plataforma registra isso em
`RoundObservation` (`federated/types.py`).

### 3.2 Modelos de ameaça

- **Servidor passivo (honesto, mas curioso).** Segue o protocolo e só usa o que ele revela:
  quem participou (ele mesmo escolhe), os agregados por rodada, o modelo global, os pesos p_ri
  (que dependem de n_i). Não altera nada.
- **Servidor ativo.** Além disso, usa capacidades **explicitamente concedidas** na
  configuração: escolher a composição dos grupos (`server.active_composition`), manter o modelo
  global fixo (`server.keep_global_fixed`) ou congelá-lo após um aquecimento
  (`server.freeze_after_round`). Isso é uma **extensão** do modelo de ameaça: o protocolo de
  referência do lado criptográfico, FedAvg-FHEMK [33], assume servidor semi-honesto, então um
  ataque ativo não é uma falha desse protocolo.

Em nenhum cenário a plataforma quebra criptografia. Sob HE, o servidor nunca decifra cifras
individuais; o ataque usa os agregados que a decifração colaborativa revela por desenho.

### 3.3 Ataque 1: isolamento de contribuições multi-rodada [13, 14]

**Ideia.** Se a contribuição G_i de cada cliente é a mesma em todas as rodadas, cada agregado é
uma equação linear: A_r = soma_i p_ri G_i. Empilhando as rodadas, A = P G, em que P (rodadas x
clientes) é a **matriz de participação**. Se P tem **posto completo** (colunas linearmente
independentes), o servidor resolve G = pinv(P) A por mínimos quadrados e obtém a contribuição
de cada cliente, sem nunca ter visto nenhuma isoladamente.

**Exemplo com 3 clientes** (G1 = 4, G2 = 2, G3 = 6, todos com o mesmo n_i):

| rodada | participantes | agregado observado |
| --- | --- | --- |
| 1 | {1, 2} | (4 + 2) / 2 = 3 |
| 2 | {2, 3} | (2 + 6) / 2 = 4 |
| 3 | {1, 3} | (4 + 6) / 2 = 5 |

Então G1 = A1 - A2 + A3 = 3 - 4 + 5 = 4. O servidor recuperou o valor exato do cliente 1 só a
partir de médias. Se todos participassem sempre, todo agregado seria (4 + 2 + 6) / 3 = 4 e P
teria posto 1: nada se separa.

**Condições (hipóteses verificadas, não assumidas):** (1) modelo global fixo entre rodadas;
(2) treino local determinístico (mesma semente, mesma ordem dos dados); (3) P conhecida (o
servidor sempre a conhece: ele escolhe ou observa quem participa); (4) posto completo. O **número
de condição** de P mede quanto erros nos agregados se amplificam na solução.

**O preço da condição 1: com o modelo fixo a rede não aprende.** `keep_global_fixed` faz o
servidor descartar os agregados desde a rodada 0. O modelo global continua o inicial, e a
acurácia fica no acaso, por construção. Medido em 2026-11-22 na configuração do
`controlled_isolation_random` (5 clientes, 50 amostras, MLP 784-10-10, agregação segura,
100 rodadas, semente 42):

| servidor | acurácia (rodada 0, 10, final) | erro do isolamento do alvo |
| --- | --- | --- |
| modelo fixo desde o início | 0,112; 0,112; 0,112 | 6e-15 (exato) |
| modelo livre | 0,343; 0,789; 0,825 | 0,48 (falha: o delta muda a cada rodada) |
| aquece 60 rodadas e congela | 0,280; 0,792; 0,827 | 1e-13 (exato) |

O aquecimento seguido de congelamento (`freeze_after_round`) dá as duas coisas, e é o desenho
usado nas suítes de inversão. As suítes de isolamento (seção 6.1) usam o modelo fixo de
propósito, porque medem só a separabilidade. Um modelo global que deixa de mudar é observável
pelos clientes. Se isso serve para detectar o servidor ativo é uma hipótese ainda não avaliada.

### 3.4 Ataque 2: inversão de modelo (artigo SBSeg 2025) [11, 12]

Recebe os **pesos** de um modelo (no artigo, os pesos locais do cliente-alvo) e procura uma
imagem que o modelo classifique como uma classe-alvo:

- **loss-based**: parte de uma imagem nula e faz descida de gradiente na entropia cruzada da
  classe-alvo em relação aos pixels (taxa 0,01; 3000 iterações; pixels cortados em [0, 1]);
- **naive**: parte de uma imagem com 50 pixels aleatórios e perturba 30 pixels por vez,
  aceitando a mudança se a confiança da classe não cair (até 0,999 ou 3000 iterações).

A reconstrução é comparada com a imagem real da classe-alvo, no cliente, de maior SSIM. A ideia
vem de Fredrikson et al. [11]: modelos que expõem confiança permitem sintetizar entradas
representativas de uma classe. Observação de fidelidade: o código do artigo declara momento 0,9
no loss-based mas não o aplica; a plataforma usa 0 por padrão e expõe o parâmetro.

### 3.5 Ataque 3: inversão de gradientes [4, 5, 6, 7]

Diferente da inversão de modelo, aqui o alvo são **as próprias amostras de treino** do cliente,
e o insumo é a **atualização** G_i. Dois métodos estão implementados
(`attacks/gradient_inversion/update_matching.py`).

**Analítico da primeira camada [7, 5].** Numa camada densa z = W x + b, a derivada da perda em
relação à linha j de W é (dL/dz_j) vezes x, e em relação a b_j é dL/dz_j. Logo, para uma única
amostra, **x = dW_j / db_j**: a linha j do gradiente dividida pelo viés j é a própria imagem.
Vale também para vários passos de treino sobre a mesma amostra, porque o mesmo fator escalar se
acumula nos dois. Com várias amostras, cada razão vira uma combinação das amostras com pesos
que dependem do neurônio j. Se um neurônio é ativado por uma única amostra (ReLU), aquela razão
é a amostra exata. Quanto mais neurônios na primeira camada, mais chances de "neurônios de uma
amostra só": por isso camadas largas vazam mais por amostra (suíte `gi_capacity`). O custo do
ataque é desprezível (uma divisão).

**Casamento de atualização [4, 5].** Otimiza um lote fictício (x', y') de n_i imagens para que
o treino local **simulado** a partir do modelo global produza um delta parecido com o observado.
O servidor conhece n_i (está nos pesos FedAvg) e os hiperparâmetros (ele os prescreve). O treino
local é desenrolado: os passos de gradiente são feitos com grafo diferenciável e a perda de
casamento é retropropagada até os pixels, como no cenário FedAvg de vários passos de Geiping et
al. [5]. Objetivo padrão: média, por camada, de (1 - cosseno) entre delta simulado e observado,
mais variação total (prior de suavidade da imagem). O cosseno por camada foi necessário: com a
inicialização do artigo, o delta do viés da saída domina a norma e não depende da imagem, e o
cosseno global não convergia (1 amostra: SSIM 0,05 com cosseno global, 1,00 por camada).

**Rótulos.** Três hipóteses, sempre registradas (`labels_assumption`): `known` (oráculo,
limite superior do atacante), `inferred` (pelo delta do viés da saída: em lote completo,
db_saída = -lr soma_t (p_médio - y_médio), de onde se estima a frequência dos rótulos; para uma
amostra é a regra do iDLG [6]) e `optimize` (rótulos suaves otimizados, como no DLG [4]).
`init: analytic` começa o casamento pelos candidatos analíticos (ataque híbrido).

**Aproximação explícita.** Se o minilote é menor que n_i, a ordem dos minilotes é desconhecida
pelo atacante e o treino é simulado por passos de lote completo (registrado em
`simulation_exact`). Os cenários de inversão de gradientes usam lote completo, onde a simulação é
exata.

**Avaliação.** Cada reconstrução é pareada a uma amostra real por atribuição ótima (algoritmo
húngaro maximizando o SSIM total). Reportam-se SSIM, PSNR e MSE médios dos pares (escala 0-255,
como no artigo) e a **fração de amostras recuperadas** (SSIM >= 0,5). No analítico, cada
candidato é comparado à amostra real mais parecida.

### 3.5.1 Inferência de pertencimento [22, 23]

Pergunta mais fraca que a reconstrução: "esta amostra x estava nos dados do cliente?". A
plataforma usa o ataque por perda de Yeom et al. [23] na forma que só depende do que o servidor
tem: escore(x) = perda(modelo global, x) - perda(modelo global + delta do cliente, x). O treino
local reduz a perda das amostras do próprio cliente, então membros tendem a ter escore maior. A
avaliação compara as 16 amostras do alvo (membros) com 16 amostras do conjunto de teste que ele
nunca viu (não membros) e reporta a **AUC** (probabilidade de um membro ter escore maior que um
não membro; 0,5 = acaso) e a **vantagem** (maior TPR - FPR entre os limiares). Controle: o
mesmo escore com o delta de outro cliente. Implementação: `attacks/membership.py`, calculada
dentro da inversão de gradientes (`mia_auc`, `mia_auc_control`, `gain_mia_auc`). É a métrica de
pertencimento prevista na proposta ("quando aplicável").

### 3.5.2 Cenário de adaptação eficiente (LoRA) [24]

**O que é o LoRA.** Em vez de ajustar todos os pesos W de uma camada, congela-se o modelo
pré-treinado (W0) e treina-se uma correção de baixo posto: W = W0 + (alfa / r) B A, com A de
tamanho r x entrada e B de tamanho saída x r. Com r pequeno, o número de parâmetros treinados e
enviados cai muito (na MLP 784-100-10: 3976 com r = 4 contra 79 510 no ajuste completo).
Inicialização padrão: A aleatória e B = 0, de modo que o modelo começa idêntico ao pré-treinado.

**Como está na plataforma** (`models/lora.py`, `experiments/configs/lora_gradient_inversion.yaml`).
Uma MLP 784-100-10 é pré-treinada centralmente no Fashion-MNIST (conjunto público, em cache em
`data/processed/`), congelada, e ajustada de forma federada no MNIST (dados privados) treinando
só A e B em todas as camadas. Os pesos congelados são buffers fora do `state_dict`, então o
delta federado é só o dos adaptadores e todo o resto (isolamento, DP, agregação segura, CKKS,
ataques) funciona sem mudança. `model.name: pretrained_mlp` faz o ajuste fino completo do mesmo
modelo-base, para comparação.

**Por onde vaza.** Na primeira camada, o gradiente em relação a A é (alfa / r) B^T (dL/dz) x^T:
cada uma das r linhas de dA é um múltiplo da imagem. Para uma amostra, a imagem sai exata (o
sinal é escolhido pela massa positiva e a escala normaliza o máximo em 1, pois não há viés para
fixá-la como no caso denso). Com n amostras, há só r linhas misturando-as: o posto é um gargalo
para a reconstrução. Sem viés treinável, a regra do iDLG não se aplica, e o ataque passa a
otimizar os rótulos (`labels_effective`), ou usa o oráculo (`known`) como limite superior.

**Quantos parâmetros.** Com adaptadores nas duas camadas, o delta tem r x (784 + 100) + r x
(100 + 10) = 994 r valores: 994 com r = 1, 3976 com r = 4 e 63 616 com r = 64, contra 79 510 no
ajuste completo. Numa MLP tão pequena, o posto alto já não economiza quase nada.

Resultados das suítes `lora_rank` (20 sementes) e `lora_he` (10 sementes): seção 6.6.

### 3.5.3 Servidor que adultera o modelo: módulo de impressão [18]

**Por que existe.** O ataque analítico da seção 3.5 depende da sorte: ele só devolve uma amostra
exata quando algum neurônio da primeira camada foi ativado por ela e por nenhuma outra. Com
muitas amostras por cliente isso fica raro (64 amostras: 20 recuperadas, seção 6.7). Um servidor
que **não segue o protocolo** pode eliminar a sorte: em vez de mandar o modelo global, ele manda
um modelo fabricado para separar as amostras. É a extensão do modelo de ameaça prevista na
proposta (objetivo 5, servidor ativo), tratada aqui como capacidade explícita
(`server.model_manipulation`), nunca como comportamento padrão.

**A construção de Fowl et al. [18].** Na primeira camada densa (h neurônios):
- todas as linhas de W1 valem m = (1/784, ..., 1/784), então cada neurônio mede o **brilho
  médio** b(x) da imagem;
- o viés do neurônio i é -c_i, com c_1 < ... < c_h nos quantis de b(x) numa **amostra pública**
  da mesma distribuição (aqui, 2000 imagens do conjunto de teste, disjunto do treino). O
  atacante conhece a distribuição do brilho, não as amostras do cliente. O neurônio i liga
  quando b(x) > c_i;
- a camada seguinte recebe colunas iguais, de modo que a derivada da perda em relação à saída
  de cada neurônio, g(x), é a mesma para todos.

Num passo de SGD, com os neurônios ordenados pelo limiar, os neurônios i e i+1 diferem só pelas
amostras com brilho entre c_i e c_{i+1}:

(dW_i - dW_{i+1}) / (db_i - db_{i+1}) = soma g(x) x / soma g(x) = x, se houver uma única
amostra na faixa.

Com h faixas e n amostras, duas amostras caem na mesma faixa com probabilidade pequena enquanto
n for bem menor que h (paradoxo do aniversário: cerca de n^2 / 2h pares). Com vários passos
locais, os pesos mudam entre os passos e a reconstrução vira aproximação, mas continua boa
(seção 6.7).

**O que a plataforma faz e o que não faz.** O servidor manda o modelo adulterado só nas rodadas
congeladas, depois de um aquecimento honesto. O modelo global avaliado (o da acurácia) não
muda; `rounds.csv` registra em `model_manipulated` as rodadas em que os clientes receberam o
modelo fabricado. A implementação cobre MLP com ReLU. Não há defesa contra esse servidor na
plataforma; a defesa natural é o cliente verificar o modelo que recebe (por exemplo, rejeitar
linhas idênticas na primeira camada), o que não foi implementado. O mesmo artigo [18] e outros
[17, 19] têm variantes que a plataforma não cobre: pesos-armadilha aleatórios [17] e modelos
diferentes para clientes diferentes, que anulam a agregação segura numa rodada só [19].

Código: `attacks/gradient_inversion/imprint.py` (construção e decodificação),
`GradientInversionAttack.manipulate_state` e `federated/server.py` (capacidade
`model_manipulation`). Testes: `tests/test_imprint.py`, inclusive a recuperação exata num passo.

### 3.6 Métricas e por que os controles são obrigatórios

- **MSE** (erro quadrático médio por pixel) e **PSNR** = 10 log10(255^2 / MSE), em dB.
- **SSIM** [39]: compara média (luminância), desvio (contraste) e covariância (estrutura) em
  janelas 7x7 e tira a média: SSIM = [(2 mu_x mu_y + C1)(2 sigma_xy + C2)] /
  [(mu_x^2 + mu_y^2 + C1)(sigma_x^2 + sigma_y^2 + C2)].
- **Erro relativo L2** ||G_hat - G|| / ||G|| e **cosseno** para a recuperação de atualizações.

**Por que uma imagem em branco tira SSIM alto.** Cerca de 80% de um dígito do MNIST é fundo
preto. Numa janela de fundo, imagem real e imagem em branco são idênticas (média 0, desvio 0):
SSIM local = 1. Assim, uma imagem vazia ganha SSIM ~0,32 contra a melhor correspondência,
mais do que a reconstrução do loss-based (~0,28 no cenário do artigo), que suja o fundo. Conclusão metodológica: um
SSIM isolado não mede vazamento. Toda execução registra três controles:

1. `*_control`: o mesmo ataque aplicado a algo que **não** contém o cliente (na inversão de
   modelo, o modelo global sobre o qual o cliente treinou, sem a atualização local dele; na
   inversão de gradientes, o delta de **outro cliente**, comparado às amostras do alvo);
2. `*_blank`: a imagem em branco;
3. `gain_*` = ataque menos controle. Só ganho positivo indica informação específica do cliente.

**Estatística.** Cada condição roda com 10 a 50 sementes. Reportam-se mediana e quartis (Q1,
Q3) e dois testes não paramétricos (não supõem normalidade):

- **Mann-Whitney U** [40] entre uma condição e a referência (amostras independentes). O "efeito
  de linguagem comum" U / (n_a n_b) é a probabilidade de um valor de uma condição superar um da
  outra (0,5 = sem diferença).
- **Wilcoxon de postos sinalizados** para o **ganho sobre o controle**, que é pareado (mesma
  semente, mesmas amostras do alvo): testa se a mediana do ganho é zero e reporta a fração de
  sementes com ganho positivo.

Como cada suíte compara várias condições, os p-valores são ajustados pelo método de
**Holm-Bonferroni** (ordena os m p-valores e multiplica o k-ésimo menor por m - k + 1,
mantendo a ordem): controla a chance de pelo menos um falso positivo na família de comparações.
`scripts/make_report.py` recalcula tudo a partir de `rows.csv` (`stats.csv` e `gains.csv`).
O `summary.csv` traz também o **intervalo de confiança de 95% da mediana por bootstrap**
(`*_ci95_low`, `*_ci95_high`): reamostra as sementes com reposição 2000 vezes (semente fixa,
reprodutível) e toma os quantis 2,5% e 97,5% das medianas reamostradas.

### 3.7 Defesas

**Privacidade diferencial local [36, 37]** (`defenses/dp/local_dp.py`). O cliente soma ruído
gaussiano ao delta antes de enviar. Duas convenções: `absolute` (sigma = `noise_scale`; é
somar N(0, sigma^2) a cada peso, como no artigo [12]) e `relative_delta` (sigma proporcional à
norma do delta). Recorte L2 opcional (`clip_norm`). A plataforma não calcula epsilon: o ruído é
tratado como parâmetro experimental, como no artigo. **Efeito multi-rodada:** se o servidor
observa a mesma contribuição k vezes com ruído novo, a média tem desvio sigma / raiz(k). O
isolamento faz essa média implicitamente.

**Agregação segura simulada [15]** (`defenses/secure_agg/masking.py`). Cada par de clientes
deriva a mesma máscara aleatória; um soma, o outro subtrai. Na soma as máscaras se cancelam: o
servidor obtém o agregado exato e nunca vê vetores individuais. Não há tratamento de abandono de
clientes.

**Criptografia homomórfica CKKS [30, 35]** (`defenses/he/ckks.py`). Cada cliente cifra o delta
(em blocos de N/2 valores, os "slots"); o servidor multiplica cada cifra pelo peso p_ri e soma
**sobre as cifras**, com um contexto sem chave secreta; o agregado é obtido por **decifração
colaborativa simulada** (o ambiente detém a chave no lugar da coalizão de clientes). Parâmetros:
grau do polinômio N (8192 padrão), cadeia de módulos [60, 40, 40, 60] bits, escala 2^40. CKKS é
aproximado: o agregado decifrado tem erro numérico, medido em toda rodada. Não é FHE multi-chave
[33]. Ressalva de segurança: decifrações repetidas de CKKS podem vazar a chave (IND-CPA-D [31]);
a defesa conhecida é somar ruído na decifração [32]. A plataforma limita a uma decifração por
rodada e registra isso como limitação.

**Seleção estruturada por lotes de clientes [14]** (`participation.mode: batch_partition`).
Os clientes são divididos uma vez em grupos fixos; cada rodada sorteia grupos inteiros. Clientes
do mesmo grupo têm colunas idênticas em P, então nenhuma combinação dos agregados os separa:
posto(P) <= número de grupos. É o mecanismo central do Multi-RoundSecAgg de So et al. [14], sem
reproduzir o protocolo completo. Só protege contra o servidor que **segue** a seleção; um
servidor ativo que escolhe a composição a ignora (condição de teste `*_active`).

---

## 4. A plataforma por dentro

### 4.1 Mapa do repositório

```
federated/   núcleo federado
  client.py                cliente: treino local determinístico, aplica defesas de cliente
  server.py                laço de rodadas, compõe a observação, congela o modelo, registra verdade
  aggregation.py           FedAvg
  participant_selection.py full, fixed_group, random, pairs, rotation, batch_partition
  state.py                 achatar/reconstruir estados, aplicar delta
  types.py                 ClientUpdate, RoundObservation, GroundTruth
attacks/
  base.py                  interface Attack (observe, finalize, propose_participants)
  common.py                UpdateCollector: delta de um cliente por regime (individual ou isolado)
  membership.py            inferência de pertencimento por queda de perda (AUC, vantagem)
  isolation/               isolamento multi-rodada (pinv(P) A)
  gradient_inversion/      inversão de modelo (attack.py, model_inversion.py) e de gradientes
                           (gradient_attack.py, update_matching.py); imprint.py (servidor que
                           adultera o modelo, Fowl et al. [18])
defenses/    dp/ (DP local), secure_agg/ (máscaras pareadas), he/ (CKKS TenSEAL)
models/      mlp.py (camadas e ativação configuráveis; inicialização padrão ou a do artigo);
             cnn.py (convoluções + MaxPool + densa); lora.py (base pré-treinada + LoRA)
data/        MNIST, Fashion-MNIST, KMNIST; partições iid, random_overlap, dirichlet
evaluation/  métricas, registro de execuções, estatística (Mann-Whitney), suítes
experiments/ runner, progress.py (eventos de progresso para o acompanhamento ao vivo),
             adaptador Flower, configs/ (cenários), suites/ (condições x sementes)
scripts/     run_suite.py, run_queue.py (fila; impede a suspensão do Windows enquanto roda),
             keep_awake.py, make_report.py, demo_runs.py (demonstrações + galeria),
             vitrine_runs.py (cenários da vitrine + figura), freeze_results.py (cópia versionada
             dos CSVs das suítes, com hashes), antigos
ui/          app.py (Streamlit), services.py (formulário, validação, execuções), viz.py (visualizações),
             live.py (disparo em segundo plano e leitura dos eventos ao vivo), diagnostics.py
             (diagnóstico automático: a rede aprendeu? as condições valeram? o ataque funcionou?)
resultados_suites/  CSVs leves de cada suíte concluída + MANIFEST.sha256 (versão congelada)
resultados_vitrine/ cópia leve das execuções da vitrine (sem os .npz pesados) + MANIFEST.sha256
tests/       pytest (seção 4.7)
docs/        especificacao.md, referencias.md, este guia
notes/       notas de resultados e figuras
```

### 4.2 O que acontece numa rodada

1. `FederatedServer._select_participants`: durante o aquecimento todos participam; depois vale
   a política de seleção, ou a proposta do ataque se a composição ativa estiver ligada.
2. Cada participante roda `FederatedClient.local_train` a partir de uma cópia do estado global:
   semente fixa por cliente (`seed + 1000 (i + 1)`), `DataLoader` semeado, SGD; devolve o delta
   já transformado pela defesa de cliente (DP soma ruído; HE devolve só a cifra).
3. `_compose_observation` monta a `RoundObservation`: individual, agregado em claro, agregado
   mascarado (agregação segura) ou agregado decifrado de cifras (HE), mais custos.
4. O modelo global é atualizado, a menos que esteja fixo ou congelado.
5. A verdade fundamental é registrada à parte (`GroundTruthRecorder`), o ataque recebe a
   observação, e o runner avalia o modelo no conjunto de teste e grava a linha da rodada.
6. Ao final, `attack.finalize(ground_truth)` roda o ataque e o mede contra a verdade.

### 4.3 Configuração (YAML): todas as chaves

| Chave | Valores | Significado |
| --- | --- | --- |
| `experiment.name`, `seed`, `output_root` | texto, inteiro, pasta | identificação, semente única, pasta de saída |
| `data.dataset` | mnist, fashion_mnist, kmnist | conjunto 28x28 |
| `data.num_clients`, `samples_per_client` | inteiros | clientes e amostras por cliente |
| `data.partition` | iid, random_overlap, dirichlet | iid disjunta; sorteio independente por cliente (como no artigo); Non-IID por rótulos |
| `data.dirichlet_alpha` | real | concentração (menor = mais desigual) |
| `data.batch_size` | inteiro | minilote do treino local (igual a n_i = lote completo) |
| `model.name` | mlp, cnn, lora_mlp, pretrained_mlp | MLP do zero; CNN do zero; base pré-treinada congelada + LoRA; base pré-treinada com ajuste completo |
| `model.hidden_dims`, `init`, `activation` | lista, default ou paper, relu/sigmoid/tanh | camadas ocultas (uma por valor; na CNN, densas antes da saída); paper = N(0; 0,01) e viés nulo; sigmoid é a ativação do DLG original |
| `model.channels`, `kernel_size` | lista, 3/5/7 | CNN: canais de cada convolução (cada uma seguida de MaxPool 2x2) e lado do filtro |
| `model.rank`, `alpha`, `pretrain_dataset`, `pretrain_epochs`, `pretrain_seed` | | posto e escala do LoRA (alfa padrão = r); pré-treino do modelo-base |
| `training.rounds`, `local_epochs`, `lr`, `momentum`, `device` | | rodadas, épocas locais, taxa, momento, cpu ou cuda |
| `training.reseed_each_round` | bool | viola de propósito a condição 2 do isolamento |
| `participation.mode` | full, fixed_group, random, pairs, rotation, batch_partition | política de seleção |
| `participation.subset_size`, `group_size`, `groups_per_round` | inteiros | tamanho do subconjunto; lotes fixos |
| `server.observation` | individual, aggregate | o que o servidor vê |
| `server.keep_global_fixed`, `freeze_after_round`, `active_composition` | bool, inteiro, bool | capacidades do servidor ativo |
| `server.model_manipulation` | bool | servidor que adultera o modelo enviado nas rodadas congeladas (método `imprint`, seção 3.5.3); o modelo global avaliado não muda |
| `defense.name` | none, dp_local, secure_agg, he_ckks | defesa |
| `defense.dp.noise_scale`, `clip_norm`, `convention` | real, real, absolute ou relative_delta | DP local |
| `defense.he.poly_modulus_degree`, `coeff_mod_bit_sizes`, `global_scale_bits` | | parâmetros CKKS |
| `attack.name` | none, contribution_isolation, model_inversion, gradient_inversion | ataque |
| `attack.target_client`, `regime`, `controls` | inteiro, auto/individual/aggregate, bool | alvo, origem do delta, controles |
| `attack.methods` | loss/naive ou analytic/matching/imprint | métodos (imprint exige `server.model_manipulation`, congelamento e MLP com ReLU) |
| `attack.labels`, `init`, `average_individual` | inferred/known/optimize, random/analytic, bool | hipóteses da inversão de gradientes |
| `attack.matching_params` | iterations, opt_lr, tv, objective | otimização do casamento |

### 4.4 O que cada execução grava

Pasta `results/<data_hora>__<nome>__seed<N>/`: `config.yaml` (configuração efetiva),
`environment.json` (versões, commit), `rounds.csv` (por rodada: participantes, acurácia, perda,
tempos, bytes, erro do CKKS, memória do processo), `observations.npz` (A e P observados),
`ground_truth.npz` (deltas reais, só avaliação), `attack_results.json`, `attack_artifacts.npz`
(imagens reconstruídas, candidatos, trajetória) e `summary.json`.

### 4.5 Suítes, fila e relatório

Uma suíte (`experiments/suites/*.yaml`) define uma configuração base, condições (sobrescritas
em notação pontuada) e o número de sementes. `scripts/run_suite.py` roda tudo em paralelo,
grava uma linha por execução em `rows.jsonl` (só o processo principal escreve), apaga a pasta da
execução depois de extrair as métricas e retoma de onde parou. Saídas: `rows.csv`,
`summary.csv` (mediana, média, desvio, quartis) e `stats.csv` (Mann-Whitney contra a
referência). `scripts/run_queue.py` encadeia várias suítes e as reinicia se um processo cair.
`scripts/make_report.py` gera tabelas e figuras.

### 4.6 A interface (streamlit run ui/app.py)

- **Navegação**: só a aba aberta é desenhada (cada troca de aba reexecuta o script, então isso
  mantém a troca rápida); os seletores das abas fechadas guardam o que foi escolhido, e a aba
  Configurar e executar é sempre desenhada para o formulário nunca perder o que foi preenchido.
  Botões podem levar a outra aba: "Executar experimento" abre a aba Ao vivo, e "Abrir na aba
  Resultados" (vitrine) seleciona a execução e muda para Resultados. Leituras pesadas (execuções
  e os `.npz` do isolamento) ficam em cache até os arquivos mudarem.
- **Início**: a **vitrine** (seção 6.8), em linguagem para quem não conhece o assunto. Um cenário
  por vez (sete botões: servidor vê a atualização, agregação segura, defesa com ruído, separar um
  cliente da soma, quem estava no treino, servidor desonesto, ataque do artigo). Cada um tem um
  título que diz o resultado, duas frases explicando o que acontece e uma grade de fotos: cada
  coluna é uma foto do cliente; a linha de cima é a **foto original** (fica no aparelho do
  cliente; o servidor nunca a recebe) e as de baixo são as **fotos refeitas pelo servidor**, com
  o método escrito ao lado e, embaixo de cada foto, o veredito ("igual", "parecida", "não
  recuperada") e o SSIM. No ataque do artigo, as colunas são os dígitos de 0 a 9 e as linhas
  são a foto mais parecida, o desenho feito pelo modelo do cliente e o feito pelo modelo global.
  No pertencimento, um ponto por foto, separando fotos do treino e fotos nunca vistas.
  Uma linha de resultado fecha o cenário; precisão, configuração e nome da execução ficam em
  "Detalhes técnicos". No ataque do artigo aparecem os dois métodos (loss-based e naive), cada um
  com o desenho do modelo do cliente (o modelo depois do treino local da última rodada) e o do
  modelo global (o mesmo modelo antes desse treino, que é o controle da seção 6.3). O modelo
  global não é "um modelo que nunca viu o cliente": nas 49 rodadas anteriores o cliente também
  treinou, diluído na média dos 5. A comparação mede, portanto, o que a atualização observada
  acrescenta, não tudo o que o cliente contribuiu. As execuções da vitrine estão
  versionadas numa cópia leve em
  `resultados_vitrine/` (`scripts/freeze_results.py --vitrine`), que a interface usa quando
  `results/` não tem a execução: um clone novo do repositório já mostra a vitrine. Depois, o
  diagrama do modelo de ameaça de qualquer cenário (o que circula, o que é protegido, o que o
  servidor vê e quais capacidades ativas ele usa, inclusive a de adulterar o modelo) e a
  **matriz "o que sobrevive a cada proteção"**: para cada regime/defesa, se o servidor obtém o
  delta do alvo, quantas amostras são reconstruídas e a AUC de pertencimento (medianas das
  suítes `gi_regimes` e `mia_regimes`). É a resposta visual à pergunta central da proposta. Se
  as suítes estiverem sendo produzidas, a página mostra o progresso da fila (feitas x previstas).
- **Diagnóstico automático** (Ao vivo e Resultados; `ui/diagnostics.py`): uma caixa responde, em
  texto, três perguntas: a rede aprendeu (acurácia contra o acaso, perda presa em ln 10, perda
  NaN, queda de acurácia; com a causa provável, por exemplo lote 1 com taxa 0,25 = 500 passos
  de SGD por rodada), as condições do ataque valeram (modelo fixo para o isolamento, posto de P,
  simulação exata) e o ataque funcionou (sempre contra o controle e a imagem em branco). Ao
  vivo, o veredito sobre o aprendizado só sai depois de 10 rodadas.
- **Configurar e executar**: um cenário base (preset YAML) como ponto de partida e todos os
  campos editáveis, em duas linhas: (1) **dados** (conjunto, clientes, amostras, partição,
  alfa de Dirichlet, lote), **modelo** (MLP com qualquer número de camadas e ativação, CNN com
  canais e filtro escolhidos, LoRA com posto e conjunto de pré-treino; a contagem de parâmetros
  enviados por rodada aparece na hora) e **treino local** (rodadas, épocas, taxa, momento,
  dispositivo); (2) **servidor** (seleção, observação, congelamento, composição ativa),
  **defesa** (DP com sigma, convenção e recorte L2; parâmetros do CKKS) e **ataque** (métodos,
  rótulos, iterações, parâmetros avançados do casamento, controles). Erros bloqueiam; avisos
  explicam condições do ataque (por exemplo, que o analítico não se aplica à CNN, que a
  observação agregada sem modelo fixo deixa o ataque sem sinal, ou que lote pequeno com taxa
  alta tende a divergir). Uma linha de **resumo** mostra a configuração inteira, inclusive os
  passos de SGD por cliente por rodada. O diagrama do modelo de ameaça acompanha o formulário,
  e o YAML efetivo pode ser baixado para rodar igual pela linha de comando. Os presets
  `vitrine_*` são os cenários da vitrine, prontos para variar.
- **Ao vivo** (novo): a execução roda num processo separado, então cliques na interface não a
  interrompem, várias podem rodar juntas e qualquer uma pode ser revista depois. O painel se
  atualiza a cada 1,5 s com: barra de progresso (rodada e cliente em treino, depois a etapa do
  ataque), tempo decorrido e restante, acurácia; **dados** (amostras por classe em cada cliente,
  amostras reais do alvo marcadas como verdade); **treino** (acurácia e perda por rodada com a
  linha do congelamento, matriz P crescendo); **o que o servidor vê** em cada rodada (as linhas
  da primeira camada do delta do alvo, se a observação for individual, ou do agregado), com
  as normas dos deltas que ele recebe ao lado da verdade oculta; **isolamento** (posto de P e
  erro do delta isolado do alvo a cada rodada: dá para ver o erro despencar quando o posto
  fica completo); **ataque** (candidatos analíticos, a reconstrução do casamento se formando
  iteração a iteração ao lado das amostras reais, a curva de perda, o mesmo para o controle,
  pertencimento; na inversão de modelo, uma grade classe x método que se preenche). Um
  controle deslizante revê qualquer rodada já registrada, e o botão Encerrar mata o processo.
- **Resultados**: resumo da configuração e diagnóstico no topo; métricas por rodada e memória;
  **laboratório do isolamento** (mapa de calor de P, posto e erro a cada rodada acumulada,
  mostrando a transição abrupta, ou explicando por que o erro não caiu); **raio X da
  atualização** (linhas da primeira camada do delta vistas como imagens 28x28: é literalmente o
  que o ataque analítico lê); inversão de modelo numa grade só (classes nas colunas; amostra
  real, inversão do alvo e inversão do controle nas linhas); inversão de gradientes (amostras
  recuperadas como "x de n", SSIM do melhor candidato por amostra, que é o que a galeria mostra,
  ao lado da média sobre todos os candidatos, que é a métrica das suítes; amostras reais
  pareadas às reconstruções, SSIM por par, trajetória da otimização, candidatos analíticos e do
  imprint, controle com outro cliente); **distribuições do pertencimento** (queda de perda de
  membros x não membros, para o delta do alvo e do controle).
- **Explorar suítes**: distribuição por condição (caixa + pontos por semente, referência em
  destaque), mapa de capacidade (largura x amostras) e curvas de DP por forma de observação,
  tabelas de resumo e Mann-Whitney.
- **Comparar execuções** (tabela só com as colunas que alguma execução usa, inclusive amostras
  recuperadas e AUC do pertencimento, e curvas de acurácia), **Guia** (este documento) e
  **Referências**.
- **Escalas robustas a valores extremos.** Acurácia sempre no eixo de 0 a 1 com a linha do
  acaso (antes, uma rede parada no acaso virava uma "serra" de 0,09 a 0,105); perda a partir do
  zero com ln(classes) marcado, passando sozinha para escala log quando há valores muito acima
  da mediana; NaN e infinito são omitidos com aviso; séries constantes ganham folga no eixo;
  barras em escala log viram haste e ponto (barras em log não eram desenhadas); tabelas com
  números minúsculos em notação científica; quadros nulos do delta aparecem em branco, com
  aviso de neurônios mortos, em vez de saturados.

### 4.7 Testes automatizados

`python -m pytest -q -p no:warnings`. O que cada arquivo garante:

| Arquivo | Garante |
| --- | --- |
| test_determinism | mesma semente, mesmos vetores bit a bit |
| test_aggregation | FedAvg e equivalência delta x média de modelos |
| test_crypto | máscaras se cancelam; soma CKKS correta dentro da tolerância |
| test_participation | políticas de seleção; partição Dirichlet válida |
| test_isolation_attack | recuperação exata com posto completo; falha com posto 1 |
| test_model_inversion | porte fiel dos ataques do artigo (comparado a uma cópia NumPy do original) |
| test_freeze_controls | aquecimento/congelamento e controles da inversão |
| test_gradient_inversion | SSIM vetorizado idêntico ao scikit-image; analítico exato para 1 amostra; regra do iDLG; casamento recupera 1 amostra; lote fixo forma partição e limita o posto; leitura de `data.batch_size`; execução ponta a ponta (individual e sob agregação segura) |
| test_suite | sobrescritas, extração, Mann-Whitney, Holm, Wilcoxon pareado, retomada e reparo de `rows.jsonl` |
| test_lora | estado federado só com os adaptadores; modelo-base congelado; LoRA começa igual à base; analítico pelo adaptador recupera 1 amostra |
| test_runner_smoke, test_flower_adapter | execução mínima; lógica do adaptador Flower |
| test_ui_services, test_viz, test_ui_app | formulário e validação; visualizações; interface ponta a ponta sem navegador |
| test_live | eventos de progresso (codificação das imagens, limite de frequência, leitura incremental com linha incompleta); acompanhar não muda os resultados; CNN (contagem de parâmetros, analítico registrado como não aplicável, casamento funciona); disparo real em subprocesso termina com evento final; listas da interface iguais aos registros do runner |
| test_diagnostics | diagnóstico: rede que não aprendeu (com a causa), modelo fixo, perda NaN, treino saudável, sem veredito prematuro ao vivo; condição 1 violada e isolamento exato; inversão igual à imagem em branco; qualidade por amostra; o zero dos quadros com sinal sai exato e quadros nulos são reconhecidos, inclusive em eventos antigos; progresso da fila |
| test_imprint | construção da camada adulterada; recuperação exata num passo de amostras em faixas distintas; o servidor só adultera nas rodadas congeladas e a acurácia relatada é a do modelo honesto; validação (capacidade, congelamento, MLP com ReLU) |

### 4.8 Como rodar

```
pip install -r requirements.txt
python -m pytest -q -p no:warnings
streamlit run ui/app.py
python -m experiments.runner --config experiments/configs/gradient_inversion.yaml
python scripts/run_suite.py experiments/suites/gi_regimes.yaml --out D:/tcc_results/gi_regimes --workers 5
python scripts/run_queue.py gi_regimes gi_capacity --root D:/tcc_results --workers 5
python scripts/make_report.py --results D:/tcc_results --out notes/figuras
python scripts/demo_runs.py          # 5 execuções curadas em results/ + notes/figuras/gi_galeria.png
python scripts/vitrine_runs.py       # 7 cenários da vitrine (~20 min) + notes/figuras/vitrine.png
python scripts/sweep_vitrine.py D sweep_D.jsonl 3   # varreduras exploratórias A a E (seções 6.7 e 6.8)
python scripts/freeze_results.py     # copia os CSVs das suítes para resultados_suites/ (+ hashes)
python scripts/freeze_results.py --vitrine   # cópia leve das execuções vitrine_* (resultados_vitrine/)
python scripts/run_queue.py --all --root results/suites --workers 5   # suítes no C: (a interface lê daqui sem D:)
python scripts/reproduzir_tudo.py --root D:/tcc_results --workers 5           # tudo (~20 h)
python scripts/reproduzir_tudo.py --root D:/tcc_teste --workers 4 --rapido    # conferência (2 sementes)
```

A fila pede ao Windows que não suspenda enquanto roda (sem mudar as configurações de energia).
Se o computador desligar mesmo assim, basta rodar o mesmo comando: as suítes retomam.

Qualquer execução da linha de comando também pode ser acompanhada na aba Ao vivo: basta
gravar os eventos numa pasta de `results/_live/`, por exemplo
`python -m experiments.runner --config arquivo.yaml --live results/_live/minha/events.jsonl`
(o runner grava o próprio pid em `job.json`, e a aba passa a mostrá-la como em andamento).

### 4.9 Como acrescentar um componente (modularidade)

Cada peça entra por um único ponto e aparece sozinha na interface:

- **Ataque**: uma classe com `observe(obs)` (recebe só a `RoundObservation`, o que o servidor
  vê) e `finalize(ground_truth)` (ataca e se mede contra a verdade); opcional
  `propose_participants` (servidor ativo). Registro: `build_attack` e `ATTACKS` em
  `experiments/runner.py`. Para o painel ao vivo, `progress.emit("phase", name=...)` e eventos
  próprios; sem destino ativo, `emit` não faz nada.
- **Defesa de cliente**: `transform(vetor, cliente, rodada) -> (vetor, metadados)`
  (`defenses/base.py`); registro em `build_defenses` e `DEFENSES`.
- **Modelo**: uma classe `nn.Module` que recebe a imagem achatada [n, 784]; registro em
  `make_model_fn` e `MODELS` (`models/__init__.py`). O ataque analítico se desliga sozinho se a
  primeira camada não for densa; isolamento, casamento, pertencimento, DP e CKKS funcionam com
  qualquer modelo.
- **Interface**: as listas de `ui/services.py` precisam espelhar os registros; um teste
  (`test_registries_match_interface_lists`) falha se um componente novo não aparecer lá.

Convenção de texto: tudo o que se lê (rótulos e avisos da interface, mensagens, docstrings,
comentários, títulos de figuras e tabelas) vai em português com acento. Nomes de variáveis e
funções, chaves de configuração (YAML), opções de linha de comando (`--rapido`) e chaves
internas de dados (`kind="pre"`) ficam em ASCII. Os scripts `.ps1` são gravados em UTF-8 com
BOM, porque o Windows PowerShell 5.1 lê UTF-8 sem BOM como ANSI.

---

## 5. Relação com o artigo SBSeg 2025 [12]

**O que o artigo fez** (conferido no código público e no PDF): MLP 784-10-10 em NumPy, pesos
N(0; 0,01) e vieses nulos; 5 clientes com 50 amostras sorteadas cada (podem se repetir entre
clientes); 50 rodadas; treino local de 5 passos de gradiente em lote completo com taxa 0,1; média
simples dos pesos; ruído gaussiano N(0, sigma^2) somado aos pesos de todos os clientes; ataques
loss-based e naive sobre os pesos do cliente atacado na **rodada 50**; métricas contra a amostra
real da classe de maior SSIM; acurácia do modelo global **nos dados do cliente atacado**; 30
simulações; Mann-Whitney entre níveis de ruído.

**O artigo não tem tabela numérica**: os resultados estão só em figuras. Valores lidos das
figuras (aproximados, não citar como reportados): SSIM do loss-based 0,271 sem ruído caindo para
0,051 em sigma = 0,05; naive 0,142 para 0,047; acurácia 0,941 sem ruído e 0,825 em 0,10, com a
primeira diferença significativa em 0,07. O texto tem pequenas inconsistências (épocas versus
iterações locais; comparação com imagem aleatória na seção 5.2 versus melhor correspondência na
6.1; o resumo fala em "modelo global" enquanto a seção 5.2 usa o modelo local).

**O que a plataforma replica**: o cenário inteiro em `experiments/configs/paper_replication.yaml`
(partição `random_overlap`, `init: paper`, lote completo, DP absoluta, regime individual,
cliente 0). Diferenças conhecidas: float32 (PyTorch) contra float64 (NumPy) e geradores
aleatórios distintos: a réplica é estatística, não bit a bit. Com 50 sementes por nível de
ruído, ela chega aos valores lidos das figuras: SSIM 0,281 (≈0,271), naive 0,146 (≈0,142),
acurácia 0,94 (≈0,941) sem ruído e 0,84 (≈0,825) em sigma = 0,10 (seção 6.3).

**O que o TCC acrescenta ao artigo:**

1. Controles (seção 3.6), que mudam a leitura do resultado: o artigo conclui que ruído baixo
   mitiga a inversão; a plataforma mostra que o ruído altera igualmente a inversão do modelo
   global sem a atualização do cliente, ou seja, a inversão de modelo não media vazamento do
   cliente.
2. A pergunta do servidor que só vê agregados (isolamento, agregação segura, HE).
3. Inversão de gradientes, que mede vazamento das **amostras** e passa nos controles.
4. Defesas criptográficas e de protocolo, custos e sensibilidade.
5. Três conjuntos de dados, larguras de modelo, tamanhos de lote, centenas de execuções por
   suíte e uma interface.

---

## 6. Experimentos e resultados

Valores são medianas entre sementes; dados brutos em `D:\tcc_results\<suíte>\rows.csv` e, a
partir de 2026-11-22, na cópia versionada `resultados_suites/<suíte>/rows.csv` (com hashes em
`MANIFEST.sha256`). Figuras em `notes/figuras/`. Ambiente: Windows 11, Python 3.14.3, CPU, torch
2.14.1, TenSEAL 0.3.18.

**Reprodução independente (2026-11-22).** Sem acesso ao disco D:, as 19 suítes foram refeitas do
zero em outra pasta a partir das mesmas configurações e sementes (cerca de 5,5 h com 5
processos; nenhuma falha). As medianas conferidas coincidem com as publicadas: `gi_regimes`
condição por condição (referência com SSIM 0,5058 e 56% recuperadas; lotes fixos com 0,3195, 19%
e erro 0,7934; participação completa com erro 0,9275), `replication_check` (SSIM 0,281 e 0,146,
acurácia nos dados do alvo 0,94), `gi_capacity` (h = 10, n = 50: 2% e AUC 0,69; h = 256, n = 50:
29%), `lora_rank` (r = 1: 0%, AUC 0,72, acurácia 0,18) e `gi_dp` (média de 20 observações com
sigma = 0,002: analítico 6%). Os CSVs estão em `resultados_suites/`. Três diferenças esperadas, nenhuma de conclusão: (1) tempos de relógio dependem da carga da máquina (esta execução rodou junto com outras tarefas; nas tabelas desta seção ficam os tempos da execução original, numa máquina sem outras cargas); (2) nas condições com CKKS, o ruído da cifragem não é controlado pela semente e muda o erro numérico na terceira casa (2,82e-6 para 2,83e-6) e o SSIM do casamento em cerca de 0,002; (3) a `gi_regimes` original usava o controle antigo dos lotes fixos; a refeita já usa o corrigido (ressalva na seção 6.4).

### 6.1 Isolamento multi-rodada (válidas; minilote 16 declarado e usado)

**Número de clientes** (`sens_clients`, 20 sementes, rodadas = 4N): erro 7,6e-16 (N = 3),
1,5e-14 (5), 5,4e-14 (10), 2,5e-13 (20), sempre com posto completo. Aumentar N não protege se as
rodadas cobrem P.

**Sobreposição dos grupos** (`sens_overlap`, 30 sementes, N = 5, 20 rodadas): grupos de 1 a 4
clientes dão erro de 1,9e-16 a 4,4e-14; grupo de 5 (todos) dá erro 0,73 e posto 1.

**Rodadas** (`sens_rounds`): com N = 5 e grupos de 3, o erro fica em 0,35 a 0,55 até o posto
completar (cerca de 8 rodadas) e então cai para ~1e-14. A transição é abrupta.

**Violação das condições** (`sens_violation`): modelo evoluindo 0,65; semente por rodada 0,36;
as duas 0,74; modelo evoluindo com 60 rodadas 0,52. O isolamento depende de o servidor ativo
fixar o modelo.

**DP x rodadas** (`sens_dp_rounds`): quadruplicar as rodadas divide o erro por 1,96 a 1,99,
como prevê 1/raiz(k); o erro é proporcional ao ruído.

**CKKS** (`sens_he`): escala 2^20 dá erro numérico de 12,6% e quebra a recuperação; a partir
de 2^40 o erro é desprezível (2,7e-7). Cifra por cliente de ~663 KB com N = 8192 (dois blocos
de 4096 slots para 7960 parâmetros), agregação de 16 a 35 ms crescendo com o número de clientes,
decifração ~6 ms.

### 6.2 Defesa por seleção estruturada (`def_batch_partition`, 30 sementes, 6 clientes)

Pergunta: lotes fixos de clientes [14] impedem o isolamento pelo servidor passivo? E pelo
servidor ativo que ignora a seleção? Agregação segura, modelo fixo, 24 rodadas.

| condição | erro do isolamento no alvo (mediana [Q1, Q3]) | posto de P |
| --- | --- | --- |
| grupos aleatórios de 3 (referência) | 1,5e-14 [1,3e-14; 1,6e-14] | 6 |
| lotes de 1, 3 por rodada (caso degenerado) | 1,5e-14 | 6 |
| lotes de 2, 1 por rodada | 0,57 [0,53; 0,64] (p = 3e-11) | 3 |
| lotes de 2, 2 por rodada | 0,57 (p = 3e-11) | 3 |
| lotes de 3, 1 por rodada | 0,67 [0,62; 0,71] (p = 3e-11) | 2 |
| lotes de 2, servidor ativo escolhe os grupos | 8,7e-16 | 6 |

Leitura: com lotes fixos, o posto de P fica igual ao número de lotes e o isolamento falha, como
a teoria prevê. Lote de tamanho 1 não protege nada (sanidade). O servidor ativo, que escolhe a
composição, ignora a seleção e recupera tudo: a defesa só vale contra quem segue o protocolo.

Nuance importante: o erro de 0,57 não significa "nada vazou". A melhor estimativa do servidor
passa a ser a **média do lote** (G_a + G_b) / 2, que ainda carrega metade do sinal do alvo. A
defesa esconde **quem** contribuiu, não **o quê**: as amostras do lote continuam presentes no
agregado isolado. A condição `agg_batch_partition` da suíte `gi_regimes` mede se elas ainda
podem ser reconstruídas.

### 6.3 Inversão de modelo do artigo (refeita com lote completo)

Três suítes no cenário do artigo (`paper_replication.yaml`: 5 clientes, 50 amostras cada, MLP
784-10-10, 5 passos de gradiente em lote completo por rodada, taxa 0,1, DP absoluta sobre os
pesos). A versão com o minilote 16 do defeito da seção 9 está em `D:\tcc_results\_v2_lote16\`.

O controle aqui é inverter o **modelo global sobre o qual o alvo treinou**, isto é, o mesmo
estado sem a atualização local da rodada atacada. O ganho mede, portanto, o que a atualização
observada pelo servidor acrescenta. O modelo global já contém as rodadas anteriores do próprio
alvo, então o ganho não mede tudo o que o cliente contribuiu ao longo do processo.

**`replication_check` (6 níveis de ruído, 50 sementes cada; ataque na rodada 50, modelo
evoluindo).** Entre parênteses, os valores lidos das figuras do artigo (seção 5); "% > 0" é a
fração de sementes com ganho positivo.

| sigma | acurácia nos dados do alvo | SSIM loss-based | SSIM do controle | ganho do loss-based (% > 0; p) | SSIM naive |
| --- | --- | --- | --- | --- | --- |
| 0 | 0,94 (≈0,941) | 0,281 (≈0,271) | 0,282 | -0,0004 (34%; p = 0,50) | 0,146 (≈0,142) |
| 0,02 | 0,96 | 0,128 | 0,133 | -0,006 (2%; p < 1e-4) | 0,096 |
| 0,05 | 0,94 | 0,046 (≈0,051) | 0,048 | -0,002 (12%; p < 1e-4) | 0,047 (≈0,047) |
| 0,07 | **0,90** (p < 1e-4) | 0,037 | 0,037 | -0,0009 (40%; p = 0,32) | 0,035 |
| 0,10 | 0,84 (≈0,825) | 0,041 | 0,044 | -0,001 (40%; p = 0,14) | 0,028 |
| 0,15 | 0,71 | 0,065 | 0,069 | +0,005 (58%; p = 0,50) | 0,025 |

A imagem em branco dá SSIM 0,325 em todos os níveis, porque não depende do modelo. Figura:
`notes/figuras/replication_check.png`.

Leitura:

1. **A réplica reproduz o artigo.** Com lote completo, os números caem sobre os valores lidos
   das figuras: SSIM 0,281 contra ≈0,271, naive 0,146 contra ≈0,142, acurácia 0,94 contra
   ≈0,941, e 0,84 contra ≈0,825 em sigma = 0,10. A primeira queda significativa de acurácia
   ocorre em sigma = 0,07, como no artigo. Com o minilote 16 do defeito, o SSIM sem ruído era
   0,211 e a acurácia 1,00: o tamanho do lote mudava os números, não a conclusão.
2. **A reconstrução não depende do cliente.** O modelo global sem a atualização do alvo gera
   reconstruções com o mesmo SSIM (0,282), e o ganho pareado é nulo (p = 0,50). A queda do SSIM
   com o ruído acontece igualmente no controle: a DP degrada a inversão de qualquer modelo
   ruidoso, não a extração de dados do cliente.
3. **O ganho levemente negativo sob DP é um efeito de ruído, não proteção extra.** O modelo
   atacado (global mais o delta local) carrega o ruído inteiro do cliente. O controle é uma
   média de 5 clientes ruidosos e tem menos ruído. Por isso inverte um pouco melhor.
4. **A imagem em branco supera o ataque** (0,325 contra 0,281), porque o SSIM de melhor
   correspondência premia o fundo preto (seção 3.6). Pelo PSNR o ataque fica acima do branco
   (12,5 contra 10,8 dB), mas o controle fica no mesmo nível do ataque.
5. **Consequência para o TCC.** O artigo mediu corretamente que a DP degrada a inversão de
   modelo. Essa inversão, porém, sintetiza um representante da classe que todos os clientes
   ensinam ao modelo; ela não mede vazamento do cliente-alvo. A extensão usa por isso a inversão
   de gradientes (seção 6.4), que passa nos mesmos controles.

**`inversion_regimes` (8 condições, 30 sementes; CKKS com 10).** É a mesma inversão de modelo,
agora com aquecimento de 30 rodadas e modelo congelado depois, para que o isolamento valha.

| condição | SSIM loss-based (controle) | ganho (% > 0; p) | erro do isolamento | posto |
| --- | --- | --- | --- | --- |
| servidor vê o delta, modelo evoluindo (artigo) | 0,281 (0,282) | -0,0005 (30%; p = 0,47) | | |
| servidor vê o delta, modelo congelado (referência) | 0,318 (0,311) | **+0,003 (80%; p < 1e-4)** | | |
| agregação segura, grupos aleatórios de 3 | 0,318 (0,311) | +0,003 (80%; p < 1e-4) | 9,3e-14 | 5 |
| agregação segura, pares escolhidos (ativo) | 0,318 (0,311) | +0,003 (80%; p < 1e-4) | 7,8e-16 | 5 |
| participação completa | 0,311 (0,311) | -0,0004 (37%; p = 0,54) | 0,83 | 1 |
| DP sigma = 0,0005 + pares ativos | 0,317 (0,311) | +0,003 (80%; p < 1e-4) | 0,10 | 5 |
| DP sigma = 0,002 + pares ativos | 0,310 (0,306) | +0,002 (80%; p < 0,001) | 0,38 | 5 |
| CKKS, pares escolhidos (ativo) | 0,312 (0,309) | +0,002 (90%; p = 0,06) | 7,6e-7 | 5 |

Leitura: com o modelo congelado aparece um ganho **estatisticamente consistente, mas
minúsculo** (0,003 de SSIM, cerca de 1% do valor). O isolamento o transmite exatamente sob
agregação segura e CKKS, e a participação completa o anula, como na inversão de gradientes. Na
prática, porém, 0,003 de SSIM não reconstrói nada reconhecível. É a mesma cadeia da seção 6.4
com um ataque fraco no fim. Com minilote 16 esse ganho não aparecia (-0,0002); com lote
completo o modelo congelado é menos treinado (confiança 0,72 contra 0,99), e a atualização
local pesa mais.

**`inversion_signal` (6 condições, 30 sementes; cenário do artigo sem DP).** A pergunta é se
algum fator que aumenta o peso do treino local faz a inversão de modelo carregar informação do
cliente.

| condição | SSIM loss-based | ganho loss-based (% > 0; p) | ganho naive (% > 0; p) |
| --- | --- | --- | --- |
| cenário do artigo | 0,281 | -0,0005 (30%; p = 0,47) | +0,0003 (63%; p = 0,49) |
| 50 épocas locais | 0,202 | +0,0001 (53%; p = 0,49) | -0,0005 (37%; p = 0,37) |
| taxa 1,0 | 0,221 | +0,0003 (57%; p = 0,38) | -0,0006 (37%; p = 0,44) |
| rótulos Dirichlet 0,1 | 0,284 | -0,007 (23%; p = 0,005) | +0,006 (63%; p = 0,12) |
| 50 épocas + Dirichlet 0,1 | 0,219 | -0,004 (30%; p = 0,38) | -0,002 (33%; p = 0,49) |
| 10 amostras + 50 épocas | 0,264 | +0,0004 (77%; p = 0,007) | **+0,0025 (90%; p < 1e-4)** |

Leitura: só o caso extremo (cliente com 10 amostras treinando 50 épocas) produz um ganho
consistente, e ele continua na terceira casa decimal. Com rótulos muito desbalanceados o ganho
do loss-based fica negativo. Uma hipótese é que a atualização desloque o modelo para as poucas
classes do cliente e piore a síntese das demais; isso não foi testado. A inversão de modelo
neste cenário é, portanto, um instrumento pouco sensível ao cliente, qualquer que seja o
regime de treino.

### 6.4 Inversão de gradientes (novas)

- `gi_regimes`: regimes de observação e defesas (referência: servidor que vê o delta).
- `gi_capacity`: largura da camada (10, 32, 100, 256) x amostras por cliente (1 a 50); h = 10 e
  n = 50 é exatamente o artigo.
- `gi_dp`: ruído de DP x forma de observação (última rodada, média de 20 rodadas, isolamento em
  20 rodadas).
- `gi_labels`: rótulos conhecidos, inferidos, otimizados; início aleatório ou analítico.
- `gi_datasets`: MNIST, Fashion-MNIST, KMNIST.
- `gi_utility`: fronteira privacidade x utilidade da DP com o modelo evoluindo.

**`gi_regimes` (completa: 9 condições, 30 sementes; CKKS com 10; h = 100, n = 16).** Medianas;
"p" é o Mann-Whitney contra a referência com correção de Holm; "% ganho > 0" é a fração de
sementes em que o ataque superou o controle no SSIM do analítico (Wilcoxon pareado, Holm).

| condição | analítico: SSIM (controle) | recuperadas | p | % ganho > 0 | casamento: SSIM (controle) | erro do isolamento | posto |
| --- | --- | --- | --- | --- | --- | --- | --- |
| servidor vê o delta, modelo congelado (referência) | 0,51 (0,30) | 56% | | 100% (p < 1e-4) | 0,34 (0,18) | | |
| servidor vê o delta, modelo evoluindo (artigo) | 0,52 (0,31) | 50% | 1,0 | 100% | 0,32 (0,19) | | |
| agregação segura, grupos aleatórios de 3 | 0,51 (0,30) | 56% | 1,0 | 100% | 0,34 (0,18) | 3,4e-13 | 5 |
| agregação segura, pares escolhidos (ativo) | 0,51 (0,30) | 56% | 1,0 | 100% | 0,34 (0,18) | 1,3e-15 | 5 |
| CKKS, pares escolhidos (ativo) | 0,51 (0,29) | 56% | 1,0 | 100% (p = 0,004) | 0,32 (0,17) | 2,8e-6 | 5 |
| participação completa | 0,25 (0,25) | 6% | < 1e-4 | 0% | 0,20 (0,20) | 0,93 | 1 |
| lotes fixos de 2, servidor passivo | 0,32 (0,26) | 19% | < 1e-4 | 93% (p < 1e-4; ver ressalva) | 0,24 (0,17) | 0,79 | 2 |
| lotes fixos de 2, servidor ativo | 0,51 (0,30) | 56% | 1,0 | 100% | 0,34 (0,18) | 1,3e-15 | 5 |
| DP sigma = 0,002 + pares ativos | 0,12 (0,07) | 0% | < 1e-4 | 100%, ganho 0,04 | 0,19 (0,11) | 0,92 | 5 |

Imagem em branco: SSIM 0,25. Figura: `notes/figuras/gi_regimes_analytic.png`. Leitura:

1. **O que sobrevive à agregação segura é tudo.** Com P de posto completo e modelo fixo, o
   delta isolado é o delta verdadeiro até a precisão de máquina, e a reconstrução das amostras é
   idêntica à do servidor que vê o delta. A proteção por rodada não protege o processo.
2. **O controle confirma que é vazamento.** O mesmo ataque sobre o delta de outro cliente fica
   no nível da imagem em branco: a semelhança não vem do fato de serem dígitos.
3. **Participação completa anula** (posto 1, nada se separa).
4. **Lotes fixos reduzem, não anulam**: o servidor obtém a média do lote, que ainda contém
   amostras do alvo (19% recuperadas). A defesa protege a atribuição, não o conteúdo.
5. O casamento de atualização é mais fraco que o analítico neste modelo (rótulos inferidos com
   4 a 5 erros em 16; ver `gi_labels`).
6. **CKKS não muda nada**: o erro numérico (~1e-6) é desprezível diante do sinal; a
   criptografia protege cada rodada, não o processo.
7. **O servidor ativo anula a seleção por lotes**: escolhendo os grupos, ele volta ao posto
   completo e ao vazamento total.
8. **DP com sigma = 0,002 anula a reconstrução** (SSIM abaixo da imagem em branco, 0% de
   amostras), mesmo com o isolamento acumulando 10 rodadas. Com o modelo evoluindo, esse ruído
   não custa acurácia (`gi_utility`, abaixo), mas o pertencimento continua (`mia_regimes`).

Ressalva sobre o controle nos lotes fixos: na primeira execução desta suíte o controle usava o
cliente 1, que em parte das sementes cai no mesmo lote do alvo; nesse caso os dois recebem a mesma
média do lote e o ganho é exatamente zero (por isso só 53% das sementes tinham ganho positivo,
com controle 0,29). A tabela acima é da execução refeita em 2026-11-22, já com o controle
corrigido (0,26 no analítico, 0,17 no casamento; 93% das sementes com ganho). Corrigido em 2026-11-15:
o controle passou a ser o primeiro cliente cujo delta difere do delta do alvo
(`control_skipped` registra quantos foram pulados). A `mia_regimes` repete o ataque analítico
com o controle corrigido. Nos lotes fixos com servidor passivo, o ataque supera o controle em
0,056 de SSIM (93% das sementes, p < 1e-4) e em 12 pontos de amostras recuperadas (80%, p <
0,001). A redução para 19% é real, mas o que sobra é vazamento do lote do alvo.

**`gi_capacity` (completa: 18 condições, 20 sementes; servidor vê o delta, modelo congelado).**
Fração de amostras recuperadas (SSIM >= 0,5), mediana; figura `notes/figuras/gi_capacity.png`.

| neurônios (h) \ amostras (n) | 1 | 2 | 4 | 8 | 16 | 32 | 50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 (artigo), analítico | 100% | 100% | 75% | 50% | 12% | 5% | **2%** |
| 10 (artigo), casamento | 100% | 50% | 75% | 38% | 6% | 0% | **0%** |
| 100, analítico | 100% | 100% | 100% | 75% | 56% | 25% | 14% |
| 100, casamento | 100% | 100% | 75% | 62% | 25% | 6% | 2% |
| 32, analítico | | | | | 31% | | 7% |
| 256, analítico | | | | | 75% | | 29% |

Pertencimento (AUC, mediana) com n >= 8: 0,67 a 0,72 contra 0,44 a 0,50 do controle, em todas
as larguras. Leitura:

1. **No modelo e tamanho exatos do artigo (h = 10, n = 50) quase não há reconstrução por
   amostra** (2% analítico, 0% casamento; SSIM 0,35 contra 0,28 do controle), **mas o
   pertencimento vaza** (AUC 0,69 contra 0,47). O resultado do artigo sobre inversão de modelo
   e o resultado negativo da seção 6.3 são coerentes com isso: com 10 neurônios e 50 amostras,
   o delta tem pouca capacidade para guardar amostras individuais.
2. **A largura da primeira camada controla o vazamento por amostra**: com n = 50, 2% (h = 10),
   7% (32), 14% (100) e 29% (256). Cada neurônio a mais é mais uma razão dW_j / db_j que pode
   isolar uma amostra.
3. **Misturar amostras protege, mas devagar**: com h = 100, 100% até n = 4 e ainda 14% com n =
   50. Uma amostra sozinha é sempre recuperada exatamente (SSIM 1,0), como prevê a teoria.
4. A acurácia sobe com a largura (0,70 para 0,81 com n = 50): o modelo mais útil é também o que
   mais vaza por amostra.

**`gi_dp` (completa: 13 condições, 20 sementes; h = 100, n = 16, modelo congelado).** DP
absoluta (sigma sobre os pesos) contra três formas de observação: o delta da última rodada, a
média das 20 observações do alvo (servidor que vê cada delta) e o isolamento em 20 rodadas de
pares (servidor que só vê agregados). Medianas; figura `notes/figuras/gi_dp.png`.

| sigma | forma | analítico: recuperadas | casamento: recuperadas | pertencimento (AUC; controle ~0,49) | erro do isolamento |
| --- | --- | --- | --- | --- | --- |
| 0 | última rodada | 56% | 25% | 0,69 | |
| 0,0001 | última / média / isolamento | 19% / 38% / 25% | 25% / 25% / 22% | 0,69 / 0,69 / 0,69 | 0,06 |
| 0,0005 | última / média / isolamento | 6% / 19% / 12% | 16% / 25% / 19% | 0,68 / 0,69 / 0,69 | 0,27 |
| 0,002 | última / média / isolamento | 0% / 6% / 0% | 0% / 19% / 0% | 0,67 / 0,68 / 0,69 | 0,80 |
| 0,01 | última / média / isolamento | 0% / 0% / 0% | 0% / 0% / 0% | 0,66 / 0,67 / 0,68 | 1,13 |

Leitura:

1. **O ataque analítico é frágil ao ruído** (divide dW_j por db_j, e o ruído no viés se
   amplifica): sigma = 0,0001 já derruba de 56% para 19%. O **casamento é robusto**: com sigma
   = 0,0005 ainda recupera 16% na última rodada.
2. **A repetição devolve o vazamento**: com o modelo fixo, a média de 20 observações recupera,
   com sigma = 0,0005, o mesmo que sem ruído (casamento 25%), e com sigma = 0,002 ainda 19%
   (contra 0% na última rodada). É a lei 1/raiz(k) da seção 6.1, agora no nível das amostras.
   O isolamento por pares acumula menos (o alvo aparece em 8 das 20 rodadas e cada agregado traz
   o ruído de outro cliente).
3. **O pertencimento quase não sente a DP nesses níveis**: AUC de 0,66 a 0,69 até sigma =
   0,01, um ruído que já anula qualquer reconstrução. Ruído que protege as imagens não protege
   a pergunta "esta amostra estava no cliente?". Com o modelo evoluindo, esses níveis não
   custam acurácia (`gi_utility`, abaixo).

**`gi_labels` (completa: 5 condições, 30 sementes; servidor vê o delta, modelo congelado).** O
casamento de atualização precisa saber os rótulos das 16 amostras. São três hipóteses do
atacante:

- **conhecidos**: oráculo, que dá o limite superior;
- **inferidos**: contagem por classe a partir do viés da saída, ao estilo do iDLG [6];
- **otimizados**: rótulos suaves otimizados junto com as imagens, como no DLG original [4].

O casamento parte de ruído aleatório ou dos candidatos da primeira camada (início
**analítico**, um ataque híbrido). Figura: `notes/figuras/gi_labels_matching.png`.

| rótulos | início | casamento: SSIM | recuperadas | erros de rótulo (em 16) | cosseno do delta | % ganho > 0 |
| --- | --- | --- | --- | --- | --- | --- |
| conhecidos (referência) | aleatório | 0,45 | 44% | 0 | 0,988 | 97% |
| inferidos | aleatório | 0,34 (p < 1e-4) | 25% (p = 0,002) | 4 | 0,978 | 100% |
| otimizados | aleatório | 0,26 (p < 1e-4) | 12% (p < 1e-4) | | 0,961 | 93% |
| conhecidos | analítico | 0,49 (p = 0,012) | 53% (p = 0,027) | 0 | 0,992 | 100% |
| inferidos | analítico | 0,37 (p < 1e-4) | 38% (p = 0,14) | 4 | 0,983 | 97% |

Leitura:

1. **Os rótulos são o gargalo do casamento.** Sabendo os rótulos, ele recupera 44%; inferindo,
   25%; otimizando, 12%. A inferência pelo viés erra 4 de 16 rótulos na mediana, porque com
   vários passos locais a contagem deixa de ser exata.
2. **O início analítico compensa parte do erro.** Com rótulos inferidos e início analítico, a
   recuperação (38%) não difere significativamente do caso com rótulos conhecidos e início
   aleatório (p = 0,14). Os dois ataques se complementam.
3. **O cosseno do delta não é critério de sucesso.** Todas as condições casam o delta acima de
   0,96, mas recuperam de 12% a 53%: várias imagens diferentes produzem quase o mesmo delta.
4. Em todas as hipóteses o ataque supera o controle em 93% a 100% das sementes.

**`gi_datasets` (completa: 3 conjuntos, 30 sementes; mesmo cenário).** A pergunta é se o
vazamento é artefato de dígitos sobre fundo preto. Figuras:
`notes/figuras/gi_datasets_analytic.png` e `notes/figuras/gi_datasets_matching.png`.

| conjunto | analítico: SSIM (controle; branco) | recuperadas | ganho de SSIM (% > 0) | casamento: recuperadas | pertencimento: AUC (ganho; % > 0) | acurácia |
| --- | --- | --- | --- | --- | --- | --- |
| MNIST [41] (referência) | 0,51 (0,30; 0,25) | 56% | 0,21 (100%) | 25% | 0,68 (0,18; 90%) | 0,70 |
| Fashion-MNIST [42] | 0,42 (0,20; 0,12) | 44% (p = 0,005) | 0,22 (100%) | 34% (p = 0,52) | 0,66 (0,24; 97%) | 0,63 |
| KMNIST [43] | 0,44 (0,15; 0,16) | 44% (p = 0,001) | 0,29 (100%) | 25% (p = 0,51) | 0,66 (0,13; 67%) | 0,44 |

Leitura: o vazamento **não é artefato do MNIST**. Em roupas e caracteres cursivos o SSIM
absoluto é menor e a fração acima do limiar de 0,5 cai de 56% para 44%, mas o ganho sobre o
controle é igual ou maior (0,29 no KMNIST). Imagem em branco e controle também ficam mais
baixos, porque esses conjuntos têm menos fundo uniforme. O casamento e o pertencimento não
mudam de forma significativa entre os conjuntos. O limiar fixo de SSIM 0,5 é uma convenção e
depende do conjunto; o ganho pareado é a medida comparável entre eles.

**`mia_regimes` (completa: 9 condições, 30 sementes; CKKS com 10).** São as condições da
`gi_regimes`, agora com a inferência de pertencimento (seção 3.5.1), que não existia quando
aquela suíte rodou. A AUC compara as 16 amostras do alvo com 16 não membros (0,5 = acaso). A
vantagem é o maior TPR - FPR. Figura: `notes/figuras/mia_regimes.png`.

| condição | AUC (controle) | ganho (% > 0; p) | vantagem | analítico: recuperadas | erro do isolamento |
| --- | --- | --- | --- | --- | --- |
| servidor vê o delta, modelo congelado (referência) | 0,68 (0,47) | 0,18 (90%; p < 1e-4) | 0,50 | 56% | |
| servidor vê o delta, modelo evoluindo (artigo) | 0,62 (0,47) | 0,13 (80%; p = 0,001) | 0,44 | 50% | |
| agregação segura, grupos aleatórios de 3 | 0,68 (0,47) | 0,18 (90%; p < 1e-4) | 0,50 | 56% | 3,4e-13 |
| agregação segura, pares escolhidos (ativo) | 0,68 (0,47) | 0,18 (90%; p < 1e-4) | 0,50 | 56% | 1,3e-15 |
| CKKS, pares escolhidos (ativo) | 0,69 (0,50) | 0,15 (90%; p = 0,008) | 0,50 | 56% | 2,8e-6 |
| participação completa | 0,57 (0,57) | 0 (0%) | 0,28 | 6% | 0,93 |
| lotes fixos de 2, servidor passivo | 0,61 (0,43) | 0,20 (77%; p = 0,001) | 0,38 | 19% | 0,79 |
| lotes fixos de 2, servidor ativo | 0,68 (0,47) | 0,18 (90%; p < 1e-4) | 0,50 | 56% | 1,3e-15 |
| DP sigma = 0,002 + pares ativos | 0,68 (0,46) | 0,16 (90%; p < 1e-4) | 0,50 | 0% | 0,92 |

Leitura:

1. **O pertencimento sobrevive à agregação segura e ao CKKS exatamente como a reconstrução**,
   pela mesma razão: o isolamento devolve o delta verdadeiro.
2. **Participação completa esconde o cliente, não a federação.** A AUC de 0,57 fica acima do
   acaso, mas é idêntica à do controle (ganho exatamente zero). Com posto 1, todos os clientes
   recebem a mesma estimativa (a média), que reduz a perda de todas as amostras usadas na
   federação. O servidor descobre que a amostra estava em algum cliente, não em qual.
3. **Lotes fixos com servidor passivo não reduzem o pertencimento de forma significativa** (0,61
   contra 0,68, p = 0,22). O ganho sobre o controle continua significativo, porque a média do
   lote ainda contém as amostras do alvo.
4. **DP com sigma = 0,002 zera a reconstrução, mas não o pertencimento** (AUC 0,68, igual à
   referência), mesmo com erro do isolamento de 0,92. Uma interpretação, não testada à parte: o
   ruído gaussiano tem norma comparável ao sinal, mas está espalhado em 79 510 direções e quase
   não muda a perda das amostras; a componente do delta que reduz a perda dos membros continua
   presente.

**`gi_utility` (completa: 7 níveis de ruído, 20 sementes).** É a fronteira privacidade x
utilidade com o modelo **evoluindo** (sem congelamento, como no artigo). São 50 rodadas com
todos os clientes, e o ataque usa o delta do alvo na última rodada. Figura:
`notes/figuras/gi_utility.png`.

| sigma | acurácia no teste (p) | analítico: recuperadas | casamento: SSIM (ganho; % > 0) | pertencimento: AUC (ganho; % > 0) |
| --- | --- | --- | --- | --- |
| 0 (referência) | 0,72 | 53% | 0,32 (0,11; 95%) | 0,62 (0,13; 85%) |
| 0,0005 | 0,72 (p = 1,0) | 0% | 0,22 (0,10; 100%) | 0,62 (0,13; 85%) |
| 0,002 | 0,72 (p = 1,0) | 0% | 0,10 (0,02; 85%) | 0,62 (0,13; 80%) |
| 0,005 | 0,72 (p = 1,0) | 0% | 0,06 (-0,006; 45%) | 0,63 (0,12; 85%) |
| 0,01 | 0,72 (p = 1,0) | 0% | 0,06 (0,002; 55%) | 0,59 (0,15; 80%) |
| 0,02 | 0,71 (p = 0,30) | 0% | 0,05 (-0,0005; 50%) | 0,60 (0,13; 85%) |
| 0,05 | **0,62** (p < 1e-4) | 0% | 0,05 (0,001; 50%) | 0,59 (0,13; 80%) |

A acurácia nos dados do próprio alvo é 1,00 em todos os níveis: o modelo memoriza as poucas
amostras da federação (5 clientes com 16 cada). Todos os ganhos de pertencimento são significativos (p < 0,01 com Holm).

Leitura:

1. **Contra quem observa uma rodada, existe uma janela sem custo.** De sigma = 0,0005 a 0,02,
   nenhuma amostra passa do limiar de reconstrução e a acurácia não muda (0,72). Só sigma =
   0,05 custa utilidade (10 pontos). Com 0,0005 o casamento ainda supera o controle (ganho de
   0,10 em todas as sementes): as reconstruções lembram as amostras, mas nenhuma chega a SSIM
   0,5. A partir de 0,005 o ganho some.
2. **O pertencimento não fecha em nenhum nível testado.** A AUC fica perto de 0,6, com ganho
   significativo sobre o controle até sigma = 0,05, que já custa utilidade. No que foi medido
   aqui, ruído aplicado aos pesos, sem recorte, não protege a pergunta "esta amostra estava no
   cliente?" a um custo aceitável.
3. **A janela vale para uma observação, não para o servidor ativo.** Quem congela o modelo e
   acumula k observações reduz o ruído para sigma / raiz(k) (seção 6.1). Na `gi_dp`, sigma =
   0,002 com 20 observações devolveu 19% das amostras. Já sigma = 0,01 zerou a reconstrução
   mesmo com 20 observações e, aqui, não custou acurácia. Pela lei 1/raiz(k), seriam
   necessárias cerca de 400 observações com o modelo congelado para trazer sigma = 0,01 ao
   nível efetivo de 0,0005, em que o casamento recuperava 16% numa rodada (estimativa, não
   medida).
4. A plataforma não calcula epsilon (seção 3.7). Os níveis de sigma são parâmetros
   experimentais, como no artigo, e não garantias formais.

**Galeria** (`notes/figuras/gi_galeria.png`, gerada por `scripts/demo_runs.py`): no cenário de
referência, os quatro melhores candidatos analíticos são cópias quase exatas das amostras do
cliente (SSIM 0,92 a 1,00), e a linha "agregação segura + isolamento" é idêntica. No modelo e
tamanho do artigo (h = 10, n = 50), os candidatos viram borrões (demonstração: 4% recuperadas,
ganho de SSIM 0,04 sobre o controle).

### 6.5 Validação do núcleo contra o Flower [3]

Pergunta: o núcleo próprio (que dá o controle experimental) introduz algum artefato em relação
a um framework de FL de mercado? O mesmo YAML roda nos dois caminhos
(`experiments/flower_adapter.py`): no Flower, o cliente é o mesmo `FederatedClient` embrulhado
num `NumPyClient`, e a estratégia `RecordingFedAvg` escolhe os participantes com a mesma
política e registra só o agregado. Rodado no WSL (o Ray não inicializa no Windows).

| cenário | rodadas | participantes iguais | diferença máx. dos agregados | acurácia final (núcleo / Flower) | erro do isolamento (núcleo / Flower) |
| --- | --- | --- | --- | --- | --- |
| isolamento, grupos aleatórios (`flower_isolation`) | 12 | sim | 2,0e-8 | 0,1123 / 0,1123 | 2,46e-15 / 2,46e-15 |
| modelo evoluindo, sem defesa (`controlled_baseline`) | 20 | sim | 2,4e-6 | 0,8178 / 0,8178 | |
| isolamento com DP local (`controlled_isolation_dp`) | 24 | sim | 2,1e-8 | 0,1123 / 0,1123 | 0,005947 / 0,005947 |

Leitura: as trajetórias coincidem. A pequena diferença nos agregados vem do Flower transportar
os arrays em float32 (o núcleo agrega em float64); ela não altera a acurácia nem o ataque. No
isolamento o modelo fica fixo de propósito, por isso a acurácia é a do modelo inicial. Os
resultados obtidos no núcleo próprio valem, portanto, também para uma implantação no Flower.
`tests/test_flower_e2e.py` repete a verificação automaticamente no Linux/WSL.

### 6.6 Adaptação eficiente (LoRA) [24]

Cenário da seção 3.5.2: MLP 784-100-10 pré-treinada no Fashion-MNIST e congelada, com ajuste
fino federado no MNIST só dos adaptadores de posto r. São 5 clientes com 16 amostras, servidor
que vê o delta, modelo congelado após 30 rodadas e rótulos conhecidos (limite superior do
casamento; sem viés treinável, a regra do iDLG não se aplica). A comparação é o ajuste fino
completo do mesmo modelo-base.

**`lora_rank` (8 condições, 20 sementes).** "p" compara com o ajuste completo (Mann-Whitney
com Holm). Figura: `notes/figuras/lora_rank.png`.

| posto r | valores enviados | analítico: SSIM (controle) | recuperadas | casamento: recuperadas | pertencimento: AUC (controle) | acurácia |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 994 | 0,37 (0,24) | 0% | 0% | 0,72 (0,43) | 0,18 |
| 2 | 1 988 | 0,38 (0,27) | 0% | 0% | 0,76 (0,46), p = 0,03 | 0,30 |
| 4 | 3 976 | 0,37 (0,25) | 3% | 0% | 0,75 (0,47), p = 0,04 | 0,48 |
| 8 | 7 952 | 0,40 (0,25) | 6% | 0% | 0,76 (0,49) | 0,54 |
| 16 | 15 904 | 0,40 (0,25) | 9% | 0% | 0,75 (0,51) | 0,57 |
| 32 | 31 808 | 0,43 (0,26) | 19% | 0% | 0,74 (0,50) | 0,59 |
| 64 | 63 616 | 0,45 (0,27) | 25% | 0% | 0,74 (0,51) | 0,62 |
| ajuste completo (referência) | 79 510 | 0,64 (0,35) | 81% | 38% | 0,66 (0,48) | 0,64 |

Todos os postos superam o controle no SSIM do analítico (90% a 100% das sementes) e no
pertencimento (85% a 100%), com p < 0,002 após Holm.

**`lora_he` (5 condições, 10 sementes; CKKS com pares escolhidos pelo servidor ativo e
isolamento).** Figura: `notes/figuras/lora_he.png`.

| posto r | blocos de 4096 slots | cifra por cliente | cifragem por rodada | agregação por rodada | decifração | erro do isolamento |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 331 KB | 0,040 s | 0,010 s | 0,002 s | 2,4e-7 |
| 4 | 1 | 331 KB | 0,041 s | 0,010 s | 0,002 s | 3,8e-7 |
| 16 | 4 | 1,33 MB | 0,17 s | 0,040 s | 0,009 s | 9,8e-7 |
| 64 | 16 | 5,30 MB | 0,69 s | 0,16 s | 0,034 s | 2,4e-6 |
| ajuste completo | 20 | 6,63 MB | 0,88 s | 0,20 s | 0,043 s | 6,1e-6 |

Leitura:

1. **O posto baixo é um gargalo para a reconstrução.** Com r = 1 ou 2, nenhuma amostra passa do
   limiar, contra 81% no ajuste completo, e o casamento não recupera nada em nenhum posto. Isso
   confirma a análise da seção 3.5.2: r linhas de dA misturam as 16 amostras. Os candidatos
   ainda se parecem mais com as amostras do alvo do que os do controle (SSIM 0,37 contra 0,24),
   ou seja, alguma informação passa, mas não a amostra reconhecível.
2. **O pertencimento não diminui; fica igual ou maior** (AUC 0,72 a 0,76 contra 0,66 no ajuste
   completo, significativo em r = 2 e 4). Uma hipótese, não testada: com poucos parâmetros, o
   ajuste local concentra a mudança em reduzir a perda das 16 amostras do cliente, que é
   justamente o sinal que o ataque por perda usa. O LoRA protege a imagem, não a pergunta "esta
   amostra estava no cliente?".
3. **Aqui, a proteção custa utilidade.** O posto que zera a reconstrução (r <= 2) deixa a
   acurácia em 0,18 a 0,30, contra 0,64 no ajuste completo, e r = 64 chega a 0,62 já
   recuperando 25%. O artigo do LoRA [24] mostra desempenho próximo do ajuste completo com posto
   baixo em modelos de linguagem grandes. Este modelo é minúsculo e treinado por 31 rodadas,
   então o custo medido não se transfere para aquele cenário.
4. **O LoRA barateia a criptografia, não o que o servidor ativo obtém.** O custo do CKKS segue o
   número de blocos de 4096 slots: até r = 4 o delta cabe num bloco, com cifra 20 vezes menor e
   cifragem 21 vezes mais rápida que no ajuste completo. O isolamento continua exato (erro de
   2e-7 a 6e-6, que cresce com o número de blocos), e com ele vazam o pertencimento e as
   amostras que o posto deixar passar. A combinação de LoRA com HE seletiva já foi proposta
   [34]; a contribuição aqui é medir o que ela deixa vazar para o servidor que escolhe os
   grupos.

### 6.7 Servidor que adultera o modelo (imprint) [18]

Construção na seção 3.5.3. Cenário: 20 clientes, MLP 784-512-10 (512 faixas de brilho), 40
rodadas de aquecimento honesto e congelamento; depois o servidor envia o modelo adulterado. A
**referência passiva** é o mesmo cenário com o modelo honesto e o ataque analítico. Atenção: o
analítico calculado *dentro* da execução do imprint não serve de referência, porque no modelo
adulterado as linhas da primeira camada são iguais e cada razão dW_j / db_j mistura todas as
amostras acima de um limiar (a primeira versão desta análise cometeu esse erro e foi corrigida
no mesmo dia). Varredura exploratória, 2 sementes por célula (`scripts/sweep_vitrine.py`, etapas
D e E; dados em `notes/figuras/imprint_lote.csv`; figura `notes/figuras/imprint_lote.png`):

| amostras por cliente | imprint (1 ou 5 épocas) | passivo, 1 época | passivo, 5 épocas | acurácia (1 / 5 épocas) |
| --- | --- | --- | --- | --- |
| 16 | 97% | 100% | 72% | 0,50 / 0,82 |
| 64 | 92% | 62% | 30% | 0,66 / 0,88 |
| 128 | 84% | 38% | 17% | 0,68 / 0,88 |
| 256 | 73% | 23% | 9% | 0,70 / 0,88 |

Leitura:

1. **Contra o servidor passivo, mais amostras e mais passos locais protegem**: de 100% para 9%.
   Mais amostras põem mais imagens em cada neurônio; mais passos misturam os passos entre si.
2. **Contra o servidor que adultera o modelo, não**: 73% das 256 amostras saem exatas (SSIM do
   melhor candidato por amostra ~0,97 com 64 amostras). O que ele perde são colisões (duas
   amostras na mesma faixa de brilho), que dependem só dos dados e do número de faixas, por isso
   o resultado é idêntico com 1 e com 5 épocas locais.
3. **Com poucas amostras e um passo local, o passivo já basta** (100% com 16 amostras). A
   vantagem do ataque ativo aparece justamente onde a configuração parecia segura.
4. **O custo para o servidor é zero em utilidade**: o modelo global avaliado não muda. O custo é
   a detectabilidade: um cliente que inspecione o modelo recebido vê 512 linhas idênticas na
   primeira camada. Essa defesa não foi medida (seção 8).

Ressalva: 2 sementes por célula. A suíte com sementes suficientes para teste estatístico está
no roteiro (seção 8).

### 6.8 Vitrine: configurações que tornam cada ataque visível

**Por que.** A interface e o texto precisam mostrar cada ataque no melhor caso para o atacante,
com imagens que qualquer pessoa reconhece, e a defesa que o desfaz. As suítes medem condições
fixadas pela proposta; aqui a pergunta é outra: quais valores tornam o efeito mais visível sem
trapaça (mesmo modelo de ameaça, mesmos controles, utilidade relatada).

**Varreduras exploratórias** (2 sementes cada, base `gradient_inversion.yaml`: 5 clientes, 30
rodadas de aquecimento e congelamento, servidor que vê o delta). São indicativas, não
substituem as suítes.

*Analítico* (amostras do alvo com candidato de SSIM >= 0,5; entre parênteses, a acurácia):

| neurônios h | n = 4 | n = 8 | n = 16 | n = 32 |
| --- | --- | --- | --- | --- |
| 100 | 100% (0,46) | 88% (0,53) | 53% (0,73) | 30% (0,76) |
| 256 | 100% (0,46) | 94% (0,54) | 59% (0,73) | 45% (0,77) |
| 512 | 100% (0,46) | 100% (0,54) | 78% (0,73) | 61% (0,78) |
| 1024 | 100% (0,46) | 100% (0,55) | 91% (0,73) | 80% (0,78) |

A recuperação cresce com a largura e cai com as amostras por cliente, como a suíte `gi_capacity`
já mostrava. Com 1 época local (1 passo de SGD por rodada) recupera mais (512 neurônios e 16
amostras: 100%), porque não há mistura entre passos, mas o modelo quase não aprende (0,41).

*Casamento de atualização* (h = 256): só fica bom com pouquíssimas amostras. Com n = 4, SSIM 0,77
com sigmoid e 0,68 com ReLU (2000 iterações); com n = 8, 0,61 (ReLU, partindo dos candidatos
analíticos); com n = 16, 0,45. A sigmoid só ajuda com n = 4 e piora a partir de 8; começar pelos
candidatos analíticos compensa poucas iterações.

*Pertencimento* (h = 256, taxa 0,1): AUC 0,74 com n = 16, 0,72 com n = 32 e 0,62 com n = 64 (5
épocas). Com n = 16 o controle sai abaixo do acaso (0,29): poucas amostras tornam a estimativa
ruidosa. Mais épocas locais (20 ou 50) não aumentaram o sinal. O pertencimento é bem mais fraco
que a reconstrução neste modelo.

**O impasse e a saída.** Com 5 clientes, poucas amostras por cliente deixam o modelo global
fraco (n = 4: acurácia 0,46). A saída é separar os dois: **muitos clientes com poucas amostras
cada**. Com 20 clientes de 8 imagens, o modelo aprende com 160 imagens (0,73) e o delta de cada
cliente continua cobrindo só 8. É também o cenário realista do FL entre dispositivos. Mais
rodadas de aquecimento (60 em vez de 40) subiram a acurácia só para 0,75 e pioraram o
casamento (de 0,59 para 0,39), então ficaram 40.

**Os cenários** (`experiments/configs/vitrine_*.yaml`, `python scripts/vitrine_runs.py`; uma
semente cada; figura `notes/figuras/vitrine.png`; cartões na página inicial da interface):

| cenário | acurácia | resultado |
| --- | --- | --- |
| 1. servidor vê o delta (20 x 8, MLP 784-512-10) | 0,728 | analítico: 8 de 8 amostras, SSIM do melhor candidato 0,98 por amostra (6 com 1,00); casamento: 7 de 8 (SSIM médio 0,58) |
| 2. agregação segura, pares escolhidos | 0,728 | isolamento exato (posto 20, erro 1,9e-15) e as mesmas reconstruções do cenário 1 |
| 3. DP absoluta sigma = 0,01 no delta | 0,727 | nenhuma amostra (SSIM por amostra 0,08); pertencimento ainda 0,72 contra 0,66 do controle |
| 4. isolamento com aquecimento (5 x 50, grupos de 3) | 0,847 | posto 5 e erro 5,2e-13: a rede aprende e o isolamento é exato (com o modelo fixo desde o início, 0,112) |
| 5. pertencimento (5 x 32) | 0,768 | AUC 0,644 contra 0,513 do controle |
| 6. servidor que adultera o modelo (20 x 64, seção 6.7) | 0,874 | imprint: 58 de 64 (SSIM 0,97 por amostra); o mesmo cenário sem adulterar: 20 de 64 |
| 7. inversão de modelo do artigo | 0,796 | SSIM 0,308 sobre o modelo do alvo e 0,309 sobre o global sem o alvo: ganho -0,001 |

Leitura: com valores escolhidos a favor do atacante, a inversão de gradientes devolve as
imagens do cliente literalmente, e a agregação segura não muda nada quando o servidor escolhe
os grupos. A DP desfaz a reconstrução sem custo de acurácia nesta configuração, mas não o
pertencimento. A inversão de modelo do artigo continua sem sinal do cliente mesmo no melhor
caso: o contraste entre os cartões 1 e 7 é o argumento visual da extensão.

---

## 7. Análise crítica: proposta x estado atual

| Item da proposta | Estado | Evidência | O que falta |
| --- | --- | --- | --- |
| Obj. 1: arquitetura e modelos de ameaça | Feito | `docs/especificacao.md` | atualizar com os módulos novos (feito nesta sessão) |
| Obj. 2: núcleo determinístico e reprodutível | Feito | teste bit a bit; registro por execução; **validado contra o Flower** (seção 6.5) | |
| Obj. 3: isolamento multi-rodada | Feito | seção 6.1 | |
| Obj. 3: inversão de gradientes | Feito (novo) | `gradient_attack.py`; seis suítes na seção 6.4 | |
| Ataque de pertencimento ("quando aplicável") | Feito (novo) | `attacks/membership.py`, seção 3.5.1; `mia_regimes`, `gi_utility` e as demais suítes na seção 6.4 | defesa específica (DP com recorte e epsilon calculado) |
| Obj. 4: DP, agregação segura, HE | Feito | seções 3.7 e 6.1 | ruído na decifração [32] como defesa IND-CPA-D |
| Obj. 4: custos (tempo, comunicação, memória) | Parcial | tempos, bytes, erro numérico; memória do processo por rodada (novo) | pico de memória específico do HE; comunicação total por rodada |
| Obj. 5: passivo x ativo, direto x só saídas | Quase feito | `gi_regimes` responde diretamente; servidor que **adultera o modelo** (imprint [18], seções 3.5.3 e 6.7) | suíte com sementes do imprint; variantes [17, 19]; defesa do lado do cliente (verificar o modelo recebido) |
| Interface com visualização do processo | Feito | Ao vivo, Resultados, vitrine, diagnóstico automático (seção 4.6) | |
| Etapa 5: parâmetros das adaptações (LoRA) | Feito (novo) | `models/lora.py`, seções 3.5.2 e 6.6 | LoRA só na primeira camada; posto x DP |
| Etapa 5: parâmetros criptográficos | Feito | `sens_he` | mais graus/escalas, custo por cliente |
| Obj. 6: artefato reprodutível | Quase feito (suítes refeitas do zero com medianas idênticas em 2026-11-22) | YAML, sementes, fila com retomada, `scripts/reproduzir_tudo.py` (testes, suítes, relatório, demonstrações), Flower validado no WSL | Dockerfile opcional |
| Materiais: Flower, Linux | Feito | simulação do Flower no WSL (Ubuntu) validada contra o núcleo | |
| Dados com objeto de reconstrução conhecido | Feito | MNIST, Fashion-MNIST, KMNIST | |

**Melhorias recomendadas, em ordem de impacto:**

1. **Contar a história como uma cadeia** (os dados já existem). O isolamento exato sob
   agregação segura e HE (6.1) leva à inversão de gradientes, que reconstrói amostras (6.4), e
   ao pertencimento (`mia_regimes`). Para cada elo, o efeito de cada defesa:
   - **participação completa**: quebra a atribuição ao cliente;
   - **seleção estruturada**: reduz o isolamento passivo, mas deixa o lote vazar;
   - **DP**: quebra a reconstrução sem custo de utilidade numa rodada (`gi_utility`), mas é
     desfeita pela repetição até certo nível (`gi_dp`) e não fecha o pertencimento;
   - **LoRA de posto baixo**: quebra a reconstrução, não o pertencimento, e custa utilidade
     neste modelo;
   - **servidor ativo**: escolhendo os grupos, anula a seleção estruturada.

   Esse é o núcleo científico da extensão do artigo.
2. **Defesa do pertencimento**: DP com recorte (`clip_norm`) e epsilon calculado [37], para
   saber se existe ponto que feche a AUC com custo aceitável. É a lacuna mais clara dos
   resultados atuais.
3. **Servidor ativo que manipula o modelo** [17, 18, 19]: o imprint [18] foi implementado em
   2026-11-22 como extensão explícita, com os mesmos controles (seção 6.7). Falta transformá-lo
   em suíte com sementes e medir a defesa óbvia (o cliente recusar um modelo com linhas
   idênticas na primeira camada), para não deixar o ataque sem contraponto.
4. **LoRA x DP e LoRA só na primeira camada**: o posto baixo e o ruído se somam?
5. **Reprodutibilidade final**: Dockerfile e versão congelada dos resultados com hashes (o
   comando único `scripts/reproduzir_tudo.py` já existe).

Já feitos a partir desta lista: fronteira privacidade x utilidade (`gi_utility`), pertencimento
[22, 23], LoRA [24] e rigor estatístico (Holm, Wilcoxon pareado e intervalos por bootstrap).

---

## 8. Roteiro

| Prioridade | Tarefa | Esforço |
| --- | --- | --- |
| 1 | DP com recorte e epsilon contra o pertencimento (suíte nova) | médio |
| 2 | Suíte do servidor que adultera o modelo: imprint x amostras por cliente x épocas locais, 20 sementes, e com agregação segura (via isolamento); defesa do lado do cliente | médio |
| 3 | LoRA só na primeira camada x em todas; posto x DP | baixo |
| 4 | Levar os intervalos por bootstrap (já em `notes/figuras/tabelas.md`) para as tabelas do texto | baixo |
| 5 | Dockerfile (script de reprodução total e Flower no WSL já feitos) | baixo |
| 6 | Reler as referências `citada` (as marcadas `a verificar` foram todas conferidas em 2026-11-15) | baixo |

Concluído em 2026-11-22: versão congelada dos resultados no repositório (`resultados_suites/`, as 19 suítes refeitas e conferidas, com hashes; `resultados_vitrine/`).

Concluído em 2026-11-15: as duas filas de suítes (13 suítes novas ou refeitas, seções 6.2,
6.3, 6.4 e 6.6) e o controle corrigido dos lotes fixos (via `mia_regimes`).

---

## 9. Problemas encontrados e correções (transparência)

| Data | Problema | Efeito | Correção |
| --- | --- | --- | --- |
| 2026-11-10 | Congelar o modelo na inicialização deixava a inversão sem sinal (confiança 0,10) | resultados v1 sem valor | aquecimento de 30 rodadas e congelamento (`freeze_after_round`); v1 arquivada |
| 2026-11-10 | SSIM de melhor correspondência favorece imagem em branco | leitura enganosa do artigo | controles obrigatórios (seção 3.6) |
| 2026-11-10 | Partição Dirichlet podia dar cliente com poucas amostras | erro em algumas sementes | re-sorteio até todos terem o mínimo |
| 2026-11-17 | O mesmo `PYTHONPATH` do gstreamer quebrou o processo que a interface dispara para o acompanhamento ao vivo | a execução morria ao importar | `ui/live.py` lança o processo sem esse `PYTHONPATH` (mesma proteção da fila) e um teste dispara um processo de verdade |
| 2026-11-17 | O Streamlit achata a área de um gráfico Altair quando o título do eixo y é mais longo que a altura ou quando a legenda fica em cima/embaixo | gráficos vazios no painel ao vivo | títulos de eixo curtos (o detalhe vai no título do gráfico) e legenda na posição padrão |
| 2026-11-22 | "Abrir na aba Resultados" selecionava a execução, mas o Streamlit não troca de aba sozinho | o clique não dava sinal nenhum; parecia não funcionar | abas com chave (`st.tabs(..., key="aba")`): o botão muda para Resultados e "Executar" para Ao vivo; para a troca não ficar lenta (cada troca reexecuta o script, ~5 s), só a aba aberta é desenhada, com cache das leituras pesadas (~1 s) |
| 2026-11-22 | `results/` fica fora do git | a vitrine só existia nesta máquina | cópia leve e versionada em `resultados_vitrine/` (6 MB, sem caminhos absolutos, com hashes) |
| 2026-11-22 | Na acentuação, `.assign(execucao=...)` (nome de argumento, ficou em ASCII) passou a não casar com o campo `"execução"` do gráfico | a curva da aba Comparar execuções quebrava com execuções escolhidas | coluna criada pelo nome acentuado; teste novo seleciona uma execução na aba |
| 2026-11-22 | Quadros com sinal gravavam o zero no nível 128 de 255, que decodificava como +1/255; a normalização por quadro pintava esse resíduo de vermelho saturado | numa rede com neurônios mortos (delta exatamente zero) "o que o servidor vê" saía todo vermelho | zero exato no nível 127, escala real gravada (0 = quadro nulo), eventos antigos reconhecidos; quadros nulos em branco com aviso |
| 2026-11-22 | Eixos que se ajustam aos dados ampliavam ruído (acurácia de 0,090 a 0,105 parecia uma serra); barras em escala log não eram desenhadas; legendas afirmavam "o erro despenca" e "pós-congelamento" mesmo quando não houve congelamento | gráficos enganosos ou vazios nas execuções que falharam | escalas fixas e robustas (seção 4.6), legendas condicionadas ao resultado, diagnóstico automático |
| 2026-11-22 | `analytic_ssim` é a média sobre todos os candidatos (inclusive misturas de amostras), não sobre as amostras reais | "100% recuperadas" convivia com "SSIM 0,6" e subestimava o que a galeria mostra | a interface passa a mostrar também o SSIM do melhor candidato por amostra; a métrica das suítes não mudou |
| 2026-11-22 | O disco D: (resultados das suítes) não estava montado | aba Explorar suítes e matriz da página inicial vazias | suítes refeitas em `results/suites` (mesmas sementes, resultados determinísticos); a página mostra o progresso da fila |
| 2026-11-22 | Textos do código (interface, avisos, docstrings, comentários, YAML) estavam sem acento | interface com "nao", "execucao", "acuracia" | acentuação revisada em todo o código (seção 4.9, convenção de texto); o processo disparado pela interface grava a saída em UTF-8 (`PYTHONIOENCODING`), senão `run.log` perderia os acentos |
| 2026-11-15 | **Runner lia `training.batch_size` (inexistente) em vez de `data.batch_size`** | todas as execuções usaram minilote 16; a réplica do artigo fez 20 passos de minilote em vez de 5 de lote completo | `client_batch_size()` lê `data.batch_size`; teste de regressão; suítes do cenário do artigo refeitas; antigas em `_v2_lote16` |
| 2026-11-15 | Escrita concorrente em `rows.jsonl` corrompeu uma linha | suíte não consolidava | só o processo principal escreve; leitor tolerante; reparo automático |
| 2026-11-15 | `gstreamer_bundle.pth` define `PYTHONPATH` com o site-packages na frente; um `pathlib.py` obsoleto (pacote PyPI 1.0.1) mascara a biblioteca padrão em processos filhos | a fila falhava ao iniciar | a fila lança os filhos sem esse `PYTHONPATH`. Recomendado: `pip uninstall pathlib` (decisão sua) |
| 2026-11-15 | Fusão do resto na seleção por lotes avaliava o alvo depois do `pop()` | grupos sobrepostos; o cliente 0 ficava isolável | correção e teste de partição |
| 2026-11-15 | Cosseno global no casamento não convergia | reconstrução ruim | cosseno por camada (seção 3.5) |
| 2026-11-15 | O Windows suspendeu de madrugada (01:41 a 13:35) | a fila ficou parada ~12 h (sem perda de dados) | a fila pede ao sistema para não suspender enquanto roda (`scripts/keep_awake.py`) |

---

## 10. Referências explicadas

Formato: referência; o que é; por que é citada; onde é usada; estado de verificação
(`verificada` = conferida em fonte primária ou base bibliográfica; `a verificar` = só apontada).
Entre parênteses, a numeração correspondente na proposta (P) e na especificação (E).

**Fundamentos de FL**

[1] McMAHAN, B.; MOORE, E.; RAMAGE, D. et al. Communication-Efficient Learning of Deep Networks
from Decentralized Data. AISTATS 2017, PMLR 54:1273-1282. (P1, E4) `verificada`.
O que é: o artigo que cunhou "aprendizado federado" e propôs o FedAvg. Por que: é o algoritmo
de agregação da plataforma. Onde: `federated/aggregation.py`, seção 3.1.

[2] KAIROUZ, P.; McMAHAN, H. B.; AVENT, B. et al. Advances and Open Problems in Federated
Learning. Foundations and Trends in Machine Learning, v. 14, n. 1-2, p. 1-210, 2021.
DOI 10.1561/2200000083. (E13) `verificada`.
O que é: revisão de referência da área. Por que: define cross-silo x cross-device e lista
privacidade como problema aberto. Onde: introdução e delimitação.

[3] BEUTEL, D. J.; TOPAL, T.; MATHUR, A. et al. Flower: A Friendly Federated Learning Research
Framework. arXiv:2007.14390, 2020. `verificada`.
O que é: o framework de FL citado nos materiais da proposta. Onde: `experiments/flower_adapter.py`.

**Vazamento por gradientes e inversão**

[4] ZHU, L.; LIU, Z.; HAN, S. Deep Leakage from Gradients. NeurIPS 2019. (P2, E5) `verificada`
(páginas não confirmadas no site oficial).
O que é: o ataque DLG: otimiza dados fictícios até seus gradientes coincidirem com os reais e
recupera imagens pixel a pixel. Por que: origem do casamento de atualização. Onde:
`update_matching.invert_update`, rótulos `optimize`.

[5] GEIPING, J.; BAUERMEISTER, H.; DRÖGE, H.; MOELLER, M. Inverting Gradients - How easy is it
to break privacy in federated learning? NeurIPS 2020. (P3, E6) `verificada`.
O que é: perda por cosseno (invariante à escala), variação total, ataque sobre vários passos
locais do FedAvg e a prova de que a entrada de uma camada densa é recuperável analiticamente.
Onde: objetivo de cosseno, treino desenrolado, método analítico.

[6] ZHAO, B.; MOPURI, K. R.; BILEN, H. iDLG: Improved Deep Leakage from Gradients.
arXiv:2001.02610, 2020. `verificada` (preprint).
O que é: mostra que o rótulo de uma amostra sai com certeza do gradiente da última camada.
Onde: `infer_label_counts` (generalizado para contagens em lote).

[7] PHONG, L. T.; AONO, Y.; HAYASHI, T.; WANG, L.; MORIAI, S. Privacy-Preserving Deep Learning
via Additively Homomorphic Encryption. IEEE TIFS, v. 13, n. 5, p. 1333-1345, 2018.
DOI 10.1109/TIFS.2017.2787987. `verificada`.
O que é: mostrou que gradientes de camadas densas revelam a entrada (x = dW/db) a um servidor
curioso e propôs agregação com HE aditiva. Por que: é ao mesmo tempo a origem do ataque analítico
e um precursor de HE em FL, os dois lados do TCC. Onde: `analytic_first_layer`.

[8] HUANG, Y.; GUPTA, S.; SONG, Z. et al. Evaluating Gradient Inversion Attacks and Defenses in
Federated Learning. NeurIPS 2021. (E26) `verificada`.
O que é: mostra que ataques dependem de hipóteses fortes (rótulos conhecidos, lote pequeno) e
avalia defesas. Por que: justifica registrar as hipóteses (`labels_assumption`) e variar o lote.

[9] CARLETTI, V.; FOGGIA, P.; MAZZOCCA, C. et al. SoK: Gradient Inversion Attacks in Federated
Learning. USENIX Security 2025, p. 6439-6459. `verificada`.
O que é: sistematização (ameaças, taxonomia, defesas, métricas). Por que: enquadramento da
revisão e da terminologia.

[10] XU, J.; HONG, C.; HUANG, J. et al. AGIC: Approximate Gradient Inversion Attack on
Federated Learning. SRDS 2022, p. 12-22. DOI 10.1109/SRDS55811.2022.00012. (E20) `verificada`.
O que é: inversão sobre atualizações de vários minilotes e épocas, aproximando sem simular todo
o treino. Por que: relaciona-se à aproximação usada quando o lote é menor que n_i.

[11] FREDRIKSON, M.; JHA, S.; RISTENPART, T. Model Inversion Attacks that Exploit Confidence
Information and Basic Countermeasures. ACM CCS 2015, p. 1322-1333. `verificada`.
O que é: o trabalho que definiu inversão de modelo por confiança. Por que: origem conceitual
dos ataques do artigo SBSeg 2025.

[12] MANHÃES, B. V.; FERREIRA, J. P. M. F.; THOMAZ, G. A.; CAMPISTA, M. E. M. Avaliação da
Privacidade Diferencial Aplicada ao Aprendizado Federado Através de Ataques de Inversão de
Modelo. SBSeg 2025, p. 211-225. DOI 10.5753/sbseg.2025.11428. (P4, E14) `verificada`
(código MIT em github.com/GTA-UFRJ/Model-Inversion-DP-Module).
O que é: o artigo que este TCC estende. Onde: seção 5; `paper_replication.yaml`.

**Vazamento multi-rodada e agregação segura**

[13] LAM, M.; WEI, G.-Y.; BROOKS, D. et al. Gradient Disaggregation: Breaking Privacy in
Federated Learning by Reconstructing the User Participant Matrix. ICML 2021, PMLR 139:5959-5968.
(E1) `verificada`.
O que é: um servidor recupera atualizações individuais de somas protegidas observando várias
rodadas e a matriz de participação. Por que: é exatamente o ataque de isolamento (A = P G).

[14] SO, J.; ALI, R. E.; GÜLER, B.; JIAO, J.; AVESTIMEHR, A. S. Securing Secure Aggregation:
Mitigating Multi-Round Privacy Leakage in Federated Learning. AAAI 2023, v. 37, n. 8,
p. 9864-9873. DOI 10.1609/aaai.v37i8.26177. (E2) `verificada`.
O que é: mostra que a agregação segura por rodada vaza modelos individuais em número de rodadas
linear em N com seleção parcial, e propõe seleção estruturada (lotes). Por que: fundamenta o
vazamento e a defesa `batch_partition`.

[15] BONAWITZ, K.; IVANOV, V.; KREUTER, B. et al. Practical Secure Aggregation for
Privacy-Preserving Machine Learning. ACM CCS 2017, p. 1175-1191. (E3) `verificada`.
O que é: o protocolo de agregação segura com máscaras pareadas e tolerância a abandono. Onde:
`defenses/secure_agg/masking.py` (sem abandono).

[16] MONTAÑA-FERNÁNDEZ, P.; ORTEGA-FERNANDEZ, I. An Efficient Gradient-Based Inference Attack
for Federated Learning. arXiv:2512.15143, 2025. (E19) `verificada` (preprint).
O que é: inferência de pertencimento pela evolução temporal dos gradientes ao longo de rodadas.
Por que: outro exemplo de que o processo multi-rodada aumenta o vazamento.

**Servidor ativo**

[17] BOENISCH, F.; DZIEDZIC, A.; SCHUSTER, R. et al. When the Curious Abandon Honesty:
Federated Learning Is Not Private. IEEE EuroS&P 2023, p. 175-199. `verificada`.
O que é: servidor desonesto altera pesos do modelo ("trap weights") para extrair dados dos
gradientes. Observação: a especificação citava "Attack of the Tails" com autoria de Boenisch;
esse título é de Wang et al. (NeurIPS 2020) e trata de backdoor, não de privacidade. A citação
correta para trap weights é esta.

[18] FOWL, L.; GEIPING, J.; CZAJA, W. et al. Robbing the Fed: Directly Obtaining Private Data in
Federated Learning with Modified Models. ICLR 2022. `verificada`.
O que é: modificação mínima da arquitetura que faz os gradientes conterem cópias exatas dos
dados, mesmo com lotes grandes. Por que: referência para o servidor ativo que manipula o modelo.

[19] PASQUINI, D.; FRANCATI, D.; ATENIESE, G. Eluding Secure Aggregation in Federated Learning
via Model Inconsistency. ACM CCS 2022, p. 2429-2443. `verificada`.
O que é: servidor envia modelos diferentes a clientes diferentes e anula a agregação segura.
Por que: outro caminho ativo para o mesmo efeito do isolamento.

[20] NGUYEN, T.; LAI, P.; TRAN, K. et al. Active Membership Inference Attack under Local
Differential Privacy in Federated Learning. AISTATS 2023, PMLR 206:5714-5730. (E24) `verificada`.
O que é: servidor desonesto infere pertencimento mesmo sob DP local forte.

[21] JETER, T. R.; NGUYEN, T.; ALHARBI, R.; THAI, M. T. OASIS: Offsetting Active
Reconstruction Attacks in Federated Learning. IEEE ICDCS 2024, p. 1004-1015. (E17) `verificada`.
O que é: defesa por aumento de dados contra ataques ativos de reconstrução.

**Inferência de pertencimento**

[22] SHOKRI, R.; STRONATI, M.; SONG, C.; SHMATIKOV, V. Membership Inference Attacks Against
Machine Learning Models. IEEE S&P 2017, p. 3-18. `verificada`.
O que é: o ataque clássico de pertencimento com modelos sombra.

[23] YEOM, S.; GIACOMELLI, I.; FREDRIKSON, M.; JHA, S. Privacy Risk in Machine Learning:
Analyzing the Connection to Overfitting. IEEE CSF 2018, p. 268-282. `verificada`.
O que é: liga pertencimento a sobreajuste e dá o ataque por limiar de perda. Por que: candidato
mais simples para a métrica de pertencimento prevista na proposta.

**Adaptação eficiente (PEFT/LoRA)**

[24] HU, E. J.; SHEN, Y.; WALLIS, P. et al. LoRA: Low-Rank Adaptation of Large Language Models.
ICLR 2022. (P5, E25) `verificada`.
O que é: congela o modelo e treina matrizes de baixo posto. Por que: cenário moderno da proposta.

[25] SAMI, H. U.; SEN, S.; ROY-CHOWDHURY, A. K. et al. Gradient Inversion Attacks on
Parameter-Efficient Fine-Tuning. CVPR 2025, p. 10224-10234. (E7) `verificada`.
O que é: inversão sobre gradientes de módulos **adaptadores** (não LoRA) com modelo pré-treinado
malicioso.

[26] SAMI, H. U.; SEN, S.; GULER, B. MineGrad: Gradient Inversion Attacks on LoRA Fine-Tuning.
AISTATS 2026, PMLR 300:3817-3825. (P6, E8) `verificada`.
O que é: ataque analítico sobre LoRA com modelo envenenado.

[27] XIE, J. et al. ReCIT: Reconstructing Full Private Data from Gradient in Parameter-Efficient
Fine-Tuning. arXiv:2504.20570, 2025. (E22) `verificada` em sessão anterior.

[28] CHEN, S. et al. Reconstructing Training Data from Adapter-based Federated LLMs. WWW 2026
(arXiv:2601.17533). (E21) `verificada` em sessão anterior.

[29] SHI, S.; ZHANG, C.; JIN, H. et al. From Efficiency to Leakage -- Privacy Backdoor in
Federated Language Model Fine-Tuning. arXiv:2606.20553, 2026. (P7, E23) `verificada` (preprint;
título com "--").
O que é: servidor transforma o adaptador num backdoor de privacidade (NeuroImprint).

**Criptografia homomórfica**

[30] CHEON, J. H.; KIM, A.; KIM, M.; SONG, Y. Homomorphic Encryption for Arithmetic of
Approximate Numbers. ASIACRYPT 2017, p. 409-437. DOI 10.1007/978-3-319-70694-8_15. (E11)
`verificada`.
O que é: o esquema CKKS (aritmética aproximada, reescalonamento). Onde: `defenses/he/ckks.py`.

[31] LI, B.; MICCIANCIO, D. On the Security of Homomorphic Encryption on Approximate Numbers.
EUROCRYPT 2021, p. 648-677. (E9) `verificada`.
O que é: ataques passivos que recuperam a chave do CKKS a partir de decifrações; noção IND-CPA-D.
Por que: limitação explícita do protótipo (decifração do agregado a cada rodada).

[32] LI, B.; MICCIANCIO, D.; SCHULTZ(-WU), M.; SORRELL, J. Securing Approximate Homomorphic
Encryption Using Differential Privacy. CRYPTO 2022, p. 560-589. (E10) `verificada`.
O que é: ruído gaussiano na decifração torna o CKKS IND-CPA-D. Por que: defesa a implementar.

[33] ROSA, G. S.; PEREIRA, H. V. L. FedAvg-FHEMK: Aprendizado Federado Seguro com Criptografia
Homomórfica Multi-Chave Eficiente. SBRC 2026, p. 786-799. DOI 10.5753/sbrc.2026.19794. (E12)
`verificada`.
O que é: FL seguro com FHE multi-chave contra servidor semi-honesto (até P-2 clientes em
conluio). Por que: protocolo de referência do lado criptográfico; os ataques ativos do TCC
estendem o seu modelo de ameaça.

[34] LIU, J.; YAN, L.; LI, B. et al. SHE-LoRA: Selective Homomorphic Encryption for Federated
Tuning with Heterogeneous LoRA. ICLR 2026. (E16) `verificada`.
O que é: HE seletiva em LoRA federado (TenSEAL + Flower). Atenção: o resumo atual fala em
redução de até 94,9% na comunicação e 99,8% no tempo de cifragem; o briefing antigo citava
99,71% e 99,87%. Conferir no PDF final antes de citar números.

[35] BENAISSA, A.; RETIAT, B.; CEBERE, B.; BELFEDHAL, A. E. TenSEAL: A Library for Encrypted
Tensor Operations Using Homomorphic Encryption. arXiv:2104.03152, 2021 (ICLR 2021 Workshop DPML).
`verificada`. Onde: biblioteca do protótipo CKKS.

**Privacidade diferencial**

[36] DWORK, C.; ROTH, A. The Algorithmic Foundations of Differential Privacy. Foundations and
Trends in Theoretical Computer Science, v. 9, n. 3-4, p. 211-407, 2014. `verificada`.
Por que: definição de DP e mecanismo gaussiano.

[37] ABADI, M.; CHU, A.; GOODFELLOW, I. et al. Deep Learning with Differential Privacy. ACM CCS
2016, p. 308-318. `verificada`.
Por que: DP-SGD (recorte + ruído), contraponto à DP "por ruído nos pesos" do artigo.

**Plataformas comparáveis**

[38] BAGLIN, I.; ZHU, X.; HADFIELD, S. FEDLAD: Federated Evaluation of Deep Leakage Attacks and
Defenses. arXiv:2411.03019, 2025. (E15, autoria e título corrigidos) `verificada`.
O que é: benchmark de ataques de vazamento e defesas sobre o Flower, sem HE. Por que: o
comparável mais próximo; a diferença do TCC é o servidor que só vê agregados e o eixo
criptográfico.

**Métricas, estatística e dados**

[39] WANG, Z.; BOVIK, A. C.; SHEIKH, H. R.; SIMONCELLI, E. P. Image Quality Assessment: From
Error Visibility to Structural Similarity. IEEE TIP, v. 13, n. 4, p. 600-612, 2004.
DOI 10.1109/TIP.2003.819861. `verificada`. Onde: SSIM.

[40] MANN, H. B.; WHITNEY, D. R. On a Test of Whether One of Two Random Variables Is
Stochastically Larger than the Other. Annals of Mathematical Statistics, v. 18, n. 1, p. 50-60,
1947. `verificada`. Onde: `evaluation/stats.py`.

[41] LECUN, Y.; BOTTOU, L.; BENGIO, Y.; HAFFNER, P. Gradient-Based Learning Applied to Document
Recognition. Proceedings of the IEEE, v. 86, n. 11, p. 2278-2324, 1998. `verificada`. MNIST.

[42] XIAO, H.; RASUL, K.; VOLLGRAF, R. Fashion-MNIST: a Novel Image Dataset for Benchmarking
Machine Learning Algorithms. arXiv:1708.07747, 2017. `verificada`.

[43] CLANUWAT, T.; BOBER-IRIZAR, M.; KITAMOTO, A.; LAMB, A.; YAMAMOTO, K.; HA, D. Deep
Learning for Classical Japanese Literature. NeurIPS 2018 Workshop on Machine Learning for
Creativity and Design. arXiv:1812.01718, 2018. `verificada`. O que é: o artigo que publica o
KMNIST (Kuzushiji-MNIST), 70 mil caracteres cursivos japoneses em 10 classes, no mesmo formato
28x28 do MNIST. Por que: terceiro conjunto da `gi_datasets`, com traços finos e pouco fundo
uniforme, que testa se o vazamento é artefato dos dígitos.

---

## 11. Glossário

- **Delta / atualização (G_i)**: modelo local menos modelo global, achatado num vetor.
- **Agregado (A_r)**: média ponderada dos deltas dos participantes da rodada r.
- **Matriz de participação (P)**: linha r, coluna i, valor p_ri (zero se i não participou).
- **Posto**: número de colunas linearmente independentes; posto completo = igual ao número de
  clientes.
- **Número de condição**: razão entre o maior e o menor valor singular de P; mede a
  amplificação de erros.
- **Pseudoinversa (pinv)**: solução de mínimos quadrados de menor norma de A = P G.
- **Aquecimento / congelamento**: rodadas iniciais com todos os clientes; depois o modelo é
  mantido fixo pelo servidor ativo.
- **Regime individual / agregado**: de onde vem o delta atacado (visto diretamente ou isolado).
- **Imprint (módulo de impressão)**: primeira camada fabricada pelo servidor que adultera o
  modelo [18]; cada neurônio liga acima de uma faixa de brilho, e a diferença entre vizinhos
  isola uma amostra (seção 3.5.3).
- **Vitrine**: cenários escolhidos para mostrar cada ataque no melhor caso para o atacante e a
  defesa que o desfaz (seção 6.8; página inicial da interface).
- **SSIM por amostra x SSIM dos candidatos**: no analítico, o primeiro é a média, sobre as
  amostras reais, do melhor candidato de cada uma (o que a galeria mostra); o segundo é a média
  sobre todos os candidatos, inclusive misturas (a métrica das suítes).
- **Controle**: o mesmo ataque sobre algo sem o cliente; o ganho sobre ele mede vazamento.
- **Slots (CKKS)**: posições de um texto cifrado (N/2 valores reais).
- **Escala (CKKS)**: fator 2^bits que fixa a precisão; escala pequena = erro numérico grande.
- **IND-CPA-D**: segurança sob ataques que veem decifrações; CKKS puro não a tem [31].
- **Cross-silo**: poucos clientes estáveis (hospitais, empresas), o cenário da proposta.

---

## 12. Registro de mudanças deste guia

- **2026-11-22 (noite, 5)**: corrigido o rótulo do controle no "ataque do artigo" da vitrine.
  A tela dizia "desenhada por um modelo sem o cliente" e "nunca viu as fotos do cliente", o que
  é falso: o controle é o modelo global que o cliente recebeu na última rodada, sem a
  atualização local dele, e esse modelo já tem as rodadas anteriores do cliente (seção 6.3). As
  linhas agora se chamam "desenhada pelo modelo global" e explicam que é o mesmo modelo antes
  do treino do cliente; legendas da aba Resultados e do Ao vivo seguem a mesma redação.
- **2026-11-22 (noite, 4)**: as 19 suítes refeitas terminaram sem falhas e reproduzem as medianas
  publicadas (seção 6); a cópia versionada `resultados_suites/` agora tem todas (2,2 MB).
- **2026-11-22 (noite, 3)**: o cenário "ataque do artigo" da vitrine passou a mostrar também o
  segundo ataque do artigo (naive), com o mesmo par alvo x modelo sem o cliente: SSIM médio 0,15
  nos dois (ganho 0,0002), contra 0,31 do loss-based. Tinha ficado de fora só para reduzir
  linhas; o artigo avalia os dois.
- **2026-11-22 (noite, 2)**: vitrine reescrita para quem não conhece o assunto: um cenário por
  vez, grade de fotos com "foto original" e "refeita pelo servidor" em cada linha, veredito e SSIM
  embaixo de cada foto, uma frase de resultado; detalhes técnicos recolhidos; pertencimento como
  um ponto por foto (seção 4.6). O texto da página inicial foi encurtado e o diagrama foi para uma
  seção recolhida.
- **2026-11-22 (noite)**: o botão "Abrir na aba Resultados" agora muda de aba (e "Executar"
  abre Ao vivo); só a aba aberta é desenhada, com cache, para a troca continuar rápida; cada
  linha de imagens da vitrine tem nome, explicação e SSIM por coluna; cópia versionada das
  execuções da vitrine em `resultados_vitrine/` (seções 4.6 e 9).
- **2026-11-22 (tarde)**: análise das telas e das execuções do usuário, vitrine e servidor que
  adultera o modelo.
  - Duas execuções do usuário mostraram os pontos fracos: uma divergiu (lote 1 e taxa 0,25 = 500
    passos de SGD por rodada; acurácia 0,10 e "o que o servidor vê" todo vermelho, por um
    defeito de quantização), a outra treinou bem, mas atacou no regime agregado sem congelar o
    modelo (isolamento com erro 0,69). A interface não explicava nenhuma das duas.
  - Novo diagnóstico automático (seção 4.6), escalas robustas a valores extremos, resumo da
    configuração com passos de SGD por rodada, avisos de divergência e de condição 1 reescritos,
    métrica por amostra da inversão de gradientes, grade da inversão de modelo com o controle,
    distribuições do pertencimento, colunas novas na comparação (seções 4.6 e 9).
  - Vitrine com sete cenários (seção 6.8) escolhidos por varreduras, na página inicial e em
    `notes/figuras/vitrine.png`.
  - Servidor que adultera o modelo, método `imprint` (Fowl et al. [18]; seções 3.5.3 e 6.7):
    64 amostras por cliente, 58 recuperadas contra 20 do servidor passivo no mesmo cenário.
  - O disco D: com as suítes não estava acessível: a fila refez as suítes em `results/suites`,
    e as duas primeiras (`gi_regimes`, `mia_regimes`) reproduziram exatamente as medianas
    publicadas na seção 6.4. Nova cópia versionada dos CSVs em `resultados_suites/` com hashes
    (`scripts/freeze_results.py`), usada pela interface quando não há outra fonte.
- **2026-11-22**: análise de três execuções do `controlled_isolation_random` em que a rede "não
  aprendeu". A causa é o modelo global fixo (`keep_global_fixed`): o servidor descarta os
  agregados por desenho do ataque, não por defeito. A seção 3.3 ganhou a medição fixo x livre x
  aquecimento + congelamento. O formulário, a validação e o painel ao vivo passaram a avisar.
  A validação também avisa que, com agregação segura, a observação individual não tem efeito.
- **2026-11-22**: acentuação de todos os textos do código (seções 4.9 e 9). Interface,
  avisos, mensagens, docstrings, comentários e YAML passaram a ter acento. Nomes de código e
  chaves de configuração continuam em ASCII. Os casos ambíguos (e/é, esta/está, a/à, cópia/copia,
  válida/valida) foram revistos um a um. `notes/figuras/tabelas.md` foi corrigido à mão; as
  figuras PNG ganham os títulos acentuados na próxima execução de `scripts/make_report.py`
  (os resultados das suítes ficam em `D:/tcc_results`, fora do alcance nesta sessão).
- **2026-11-17**: **acompanhamento ao vivo** e formulário completo (seções 4.1, 4.3, 4.6, 4.8,
  4.9, 4.7 e 9).
  - A interface dispara cada execução num processo separado (`ui/live.py`), que grava eventos de
    progresso (`experiments/progress.py`). A nova aba **Ao vivo** mostra, enquanto roda: o
    treino rodada a rodada, quem participa, o que o servidor vê no delta, o posto de P e o erro
    do isolamento, e as reconstruções se formando iteração a iteração com o controle ao lado.
  - Acompanhar não muda nenhum número (teste dedicado).
  - Arquitetura escolhível: **CNN** (`models/cnn.py`), MLP com várias camadas e ativação
    sigmoid ou tanh. O ataque analítico passa a exigir camada densa na entrada; na CNN ele
    registra zero candidatos em vez de ler a primeira densa após as convoluções.
  - Formulário com recorte L2 da DP, parâmetros do CKKS, alfa de Dirichlet, momento,
    dispositivo, parâmetros avançados do casamento, liga/desliga dos controles e download do YAML.
  - Gráficos revistos: um eixo y por gráfico (o laboratório do isolamento tinha posto e erro
    no mesmo gráfico com dois eixos), dica ao passar o mouse e cores categóricas em ordem fixa.
- **2026-11-15 (noite, fim das filas)**: entraram `mia_regimes` e `gi_utility` na seção 6.4 e
  a nova seção 6.6 com o LoRA (`lora_rank`, `lora_he`). Principais resultados:
  - o pertencimento sobrevive à agregação segura, ao CKKS e à DP que zera a reconstrução;
  - a participação completa esconde o cliente, mas não a federação;
  - há uma janela de ruído sem custo de utilidade contra quem observa uma rodada;
  - o LoRA de posto baixo zera a reconstrução, mas não o pertencimento.

  O controle corrigido dos lotes fixos confirma o vazamento residual. Resumo (seção 1),
  análise crítica (seção 7) e roteiro (seção 8) foram atualizados. Figuras: legenda da
  `gi_utility` fora do eixo, linha do acaso no pertencimento por regime e escala log no erro
  do isolamento do LoRA.
- **2026-11-15 (fim da tarde)**: réplica do artigo refeita com lote completo (seção 6.3:
  `replication_check`, `inversion_regimes`, `inversion_signal`). Os números agora batem com as
  figuras do artigo, o ganho sobre o controle continua nulo e, com o modelo congelado, há um
  ganho consistente mas minúsculo (0,003 de SSIM). Entram também `gi_labels` e `gi_datasets`
  (seção 6.4). Resumo (seção 1), seção 5 e descrição do controle (seção 3.6) foram
  atualizados. As referências que estavam `a verificar` (KMNIST [43] e as sete citadas como
  contexto em `docs/referencias.md`) foram conferidas nas fontes primárias. Correções: o
  POSEIDON é do NDSS 2021, e os nomes FAS e FLPoison não aparecem nos títulos dos artigos.
- **2026-11-15 (noite)**: `gi_capacity` completa (seção 6.4: no modelo e tamanho do artigo, 2%
  de amostras recuperadas e AUC de pertencimento 0,69); Flower de ponta a ponta no WSL validando
  o núcleo em três cenários (seção 6.5) e `tests/test_flower_e2e.py`; Ray enxuto no adaptador;
  células não medidas do mapa de capacidade marcadas como "n/d".
- **2026-11-15 (tarde)**: inferência de pertencimento (seção 3.5.1); `gi_regimes` completa com
  Mann-Whitney ajustado por Holm e Wilcoxon pareado para o ganho sobre o controle (seções 3.6 e
  6.4); cenário LoRA com modelo-base pré-treinado, ataque analítico pelo adaptador e suítes
  `lora_rank`/`lora_he` (seção 3.5.2); suítes `mia_regimes` e `gi_utility`; galeria pareada;
  fila à prova de suspensão; métrica de pertencimento e raio X do LoRA na interface; figuras
  antigas (lote 16) movidas para `notes/figuras/antigas_lote16/`.
- **2026-11-15**: criação. Análise da proposta x estado; conceitos; mapa do código; resultados
  de isolamento; inversão de gradientes (analítico + casamento) com controles; seleção
  estruturada por lotes; conjuntos Fashion-MNIST e KMNIST; memória por rodada; correção do
  tamanho de lote; escrita robusta das suítes; fila de suítes; interface com sete abas e
  visualizações novas; referências verificadas (34 de 40 conferem; 3 corrigidas) e explicadas.
