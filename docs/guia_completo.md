# Guia completo do TCC

**Plataforma modular para testes de ataques e defesas de privacidade em aprendizado federado**
(extensão do artigo SBSeg 2025 [12])

Documento vivo. Ele descreve tudo o que está no repositório: o que a proposta promete, cada conceito usado, como o código funciona, o que cada experimento mostrou,
por que cada referência é citada e o que ainda falta. Ele é atualizado a cada mudança
relevante; o histórico fica na seção 12. A interface mostra este mesmo texto na aba **Guia**.

Convenções: citações numéricas [N] remetem à seção 10, onde cada referência é explicada.
Nomes de arquivos e chaves de configuração aparecem em `fonte fixa`. "Feito", "Parcial" e
"Pendente" indicam o estado de cada item. Última atualização: 2026-12-23.

---

## 1. Em uma página

**O que é o trabalho.** Uma plataforma em Python (PyTorch, TenSEAL, Streamlit) que simula
aprendizado federado (FL) de forma determinística e permite ligar e desligar, por arquivo de
configuração, *ataques* à privacidade e *defesas*. O servidor do FL registra explicitamente o que
observa em cada rodada, e os ataques só têm acesso a isso. A verdade (os dados e atualizações
reais) só é usada depois, para medir o quanto o ataque acertou.

**De onde vem.** O artigo SBSeg 2025 [12] avaliou se a privacidade diferencial (DP) protege um
cliente contra dois ataques de inversão de modelo (loss-based e naive), num FL de 5 clientes no
MNIST. O TCC transforma aquele experimento em plataforma, repete-o com controles e o estende com
as defesas da proposta (agregação segura e criptografia homomórfica) e com LoRA.

**Núcleo e extensões.** O **núcleo** é o que vem de [12] e da proposta: o FL determinístico, os
dois ataques de inversão de modelo do artigo (o loss-based e o naive, cada um um componente
próprio), as três defesas, os custos e o LoRA. Os outros ataques, todos da literatura,
são **extensões** em `plugins/`: o isolamento de contribuições e a inversão de gradientes, que a
proposta nomeia, e dois exemplos curtos. Qualquer ataque ou defesa pode ser acrescentado,
desligado ou removido sem alterar a plataforma (seção 4.9).

**A pergunta central.** O que um servidor curioso descobre a partir do que o FL entrega a ele, e o
que cada defesa muda nisso, a que custo?

**O que já se sabe, no núcleo (com números, seções 6.1 a 6.5):**

1. **A réplica reproduz o artigo [12].** Com lote completo e 50 sementes por nível de ruído, a
   plataforma chega aos valores das figuras: SSIM 0,281 contra ≈0,271, acurácia 0,94 contra
   ≈0,941, e, entre os níveis testados, a primeira queda significativa de acurácia em sigma = 0,07
   (seção 6.1).
2. **Os dois ataques revelam a classe, não o cliente.** O loss-based desenha a forma do dígito
   pedido: a correlação com a média das fotos do cliente é 0,72, com 10 de 10 dígitos certos.
   O naive, que não usa gradiente, chega à mesma classe com menos nitidez: 0,30, também com
   10 de 10. Parte dessa diferença é o corte em 3000 iterações: com 10000 o naive chega a 0,51, e o
   loss-based não muda (`iteracoes_inversao`, seção 6.1.3). Nos dois, o mesmo ataque no modelo global, antes de o cliente treinar, dá quase o
   mesmo valor. O que a última atualização do cliente acrescenta existe e é consistente, mas é
   menos de 1% do valor (loss-based: ganho mediano de 0,007, positivo em 96% das sementes; naive:
   0,002, em 84%). Quando os dados do cliente são muito desbalanceados, chega a cerca de 4% no
   loss-based e 7% no naive (seção 6.1). Vale também no Fashion-MNIST, no KMNIST e em redes maiores,
   com um ganho um pouco maior no KMNIST, de 2% a 3% (`conjuntos_inversao`, seção 6.1.1). Quando o
   treino converge (200 rodadas em vez de 50), o ganho cai a 0,2% ou menos no loss-based e some no naive,
   nos três conjuntos (`rodadas_inversao`, seção 6.1.2).
3. **A SSIM sozinha engana.** Uma imagem toda preta tem SSIM maior (0,325) que a reconstrução,
   porque o fundo dos dígitos é preto. Por isso toda execução tem controles, e a inversão de
   modelo ganhou uma medida da forma, que dá 0 para uma imagem vazia (seção 3.6).
4. **Agregação segura e CKKS não impedem nenhum dos dois; o ruído enfraquece ambos.** O servidor
   sempre tem o modelo global, e ele basta. Sem defesa, com agregação segura e com CKKS, a
   correlação é 0,72 no loss-based e 0,28 a 0,29 no naive. O ruído de sigma = 0,05 as leva a 0,24
   e 0,08 e custa 4 pontos de acurácia (`defesas_inversao`, seção 6.2). O ruído usado não tem
   garantia formal de DP (seção 3.7).
5. **Com LoRA, posto menor revela menos no loss-based e também aprende menos.** Do ajuste completo
   ao posto 4, a correlação dele cai de 0,25 para 0,09 e a acurácia, de 0,82 para 0,67, com 20
   vezes menos dados enviados. O naive não segue a ordem dos postos. A suíte não separa proteção de
   aprendizado pior (`lora_inversao`, seção 6.3).
6. **Custos das defesas** (seção 6.4). O CKKS envia cerca de 20 vezes o vetor em claro, multiplica
   o tempo das rodadas por 2 a 7 conforme o modelo e acrescenta de 44 a 62 MB de memória; ruído e
   máscaras custam milissegundos.

**O que as extensões mostram (seções 6.6 a 6.10):**

7. **O isolamento multi-rodada é exato.** Com a matriz de participação P de posto completo e
   o modelo global fixo, o servidor recupera a atualização individual de cada cliente com erro
   relativo de 1e-13 a 1e-16 sob agregação segura, e de 2e-7 a 6e-6 sob CKKS (cresce com o
   tamanho do modelo). Isso ocorre sem quebrar criptografia alguma: o servidor usa só os
   agregados que o protocolo revela legitimamente. É o ataque com P conhecida descrito por So et
   al. [14]; a plataforma mede quando ele vale.
8. **As condições do isolamento são necessárias.** Ele falha com participação completa (posto
   1) e quando o modelo evolui ou o treino local não é determinístico (erro 0,36 a 0,74).
9. **O ruído de DP por rodada é atenuado pela repetição.** O erro do isolamento cai como
   1/raiz(k) com o número de rodadas k (quadruplicar as rodadas divide o erro por ~2), e a
   reconstrução de amostras volta: com sigma = 0,002, a média de 20 observações recupera 19% das
   amostras, contra 0% numa rodada só. E o pertencimento quase não sente a DP: AUC de 0,66 a
   0,69 mesmo com o ruído que anula toda reconstrução (seção 6.8, `gi_dp`). Com o modelo
   evoluindo e uma única observação, sigma de 0,002 a 0,01 praticamente zera a reconstrução (no
   máximo 1 de 20 sementes com alguma amostra) sem custo mensurável de acurácia (0,72); com
   0,0005 o casamento ainda recupera alguma amostra em 8 de 20 sementes, e 0,02 já custa 1 ponto
   de acurácia. O pertencimento continua significativo em todos os níveis, inclusive no que custa
   10 pontos (`gi_utility`). O ruído usado não tem garantia formal de DP (seção 3.7).
10. **A inversão de gradientes sobre a atualização isolada reconstrói amostras reais do
   cliente** (seção 6.8, 30 sementes). O ataque analítico da primeira camada [7, 5] recupera,
   na mediana, 56% das 16 amostras do cliente-alvo com SSIM >= 0,5 quando o servidor vê o delta
   (1 das 16 sai como cópia exata; uma imagem em branco também passa do limiar para 1 das 16), e
   **exatamente o mesmo** quando ele só vê agregados (agregação segura com grupos aleatórios ou
   escolhidos), porque o isolamento é exato. O controle (mesmo ataque sobre o delta de outro
   cliente) não recupera nenhuma amostra do alvo. Participação completa anula o vazamento; lotes
   fixos de clientes [14] o reduzem para 19%, mas não o zeram. No modelo e tamanho exatos do
   artigo (10 neurônios, 50 amostras) a reconstrução por amostra não se distingue do acaso (2%,
   o mesmo que a imagem em branco), mas o pertencimento vaza (AUC 0,69 contra 0,47 do
   controle); camadas mais largas vazam mais por amostra (29% com 256 neurônios, 24 pontos acima
   do controle). O pertencimento segue o mesmo padrão por regime: AUC 0,68 sob agregação segura
   (0,69 sob CKKS, 10 sementes), sem diferença do servidor que vê o delta. Com participação
   completa, todos os clientes recebem a mesma estimativa: a AUC de 0,57 vale para qualquer um,
   e vaza que a amostra estava na federação, não em qual cliente (`mia_regimes`). Medir a SSIM
   com a janela gaussiana 11x11 de [39] em vez da uniforme 7x7 muda os níveis em cerca de uma
   amostra em 16 e nenhuma conclusão (`gi_janela_ssim`). Com o orçamento de iterações de [5]
   (4800 iterações, 4 inícios), o casamento mais que dobra o que recupera onde já funcionava
   (19% para 44%, 10 sementes) e continua sem recuperar nada onde falhava (`gi_orcamento`). No cenário mais
   favorável (camada de 512 neurônios), o vazamento é igual em roupas e caracteres japoneses: com 8 fotos por
   cliente, 56% a 62% saem como cópias exatas; com 64 e um servidor que adultera o modelo, 81% a 85%
   (`gi_conjuntos_favoravel`, 10 sementes).
11. **LoRA é um gargalo para a reconstrução, não para o pertencimento** (seção 6.9, 20
   sementes). Com posto até 4, a mediana de amostras recuperadas é zero e o ganho sobre o
   controle não é significativo (81% no ajuste fino completo), mas a AUC de pertencimento fica
   entre 0,72 e 0,77, acima do ajuste completo (0,65). Até o posto 4, o delta cabe num bloco
   CKKS: 331 KB por cliente contra 6,6 MB, e o isolamento continua praticamente exato. Neste
   modelo pequeno, o posto que protege as amostras custa acurácia (0,31 com r = 2 contra
   0,64). Pôr o adaptador só na primeira camada não muda a reconstrução nem o pertencimento e
   custa de 2 a 4 pontos de acurácia (`lora_camadas`).
12. **Servidor que adultera o modelo: lote grande não protege** (seção 6.10). Com 64 imagens por
   cliente, o servidor passivo reconstrói 20 (3 cópias exatas); enviando uma primeira camada
   fabricada (Fowl et al. [18]), 58 (52 cópias exatas), sem mudar o modelo global avaliado. É
   extensão explícita do modelo de ameaça. Na suíte com 20 sementes (`gi_imprint`), as cópias
   exatas sobem de 6% (passivo) para 84% com 64 imagens e de 0% para 54% com 256; a agregação
   segura não muda nada; uma verificação do cliente (linhas quase iguais na primeira camada)
   detecta o imprint, e o ruído que a contorna tira a vantagem dele sobre o servidor passivo,
   desde que o limiar seja calibrado para o treino em uso. Com valores escolhidos a favor do
   atacante, a inversão de gradientes devolve as imagens (8 de 8 acima do limiar, 5 cópias
   exatas; seção 6.11).

**Correção importante.** Até 2026-11-15 o runner ignorava `data.batch_size` e
usava minilote 16 em todas as execuções. As suítes de isolamento declaravam 16 e continuam
válidas. As três suítes do cenário do artigo (que declaravam lote completo de 50) foram
refeitas: os números mudaram (e passaram a bater com o artigo), as conclusões não (seções
6.1 e 9).

---

## 2. A proposta aprovada, explicada

O arquivo `Proposta_TCC_Joao_Pedro_Moretti_Ferreira_envio.odt` é a versão final e **não deve
ser alterada**. Abaixo, cada seção em linguagem direta e o compromisso que ela cria.

| Seção | O que diz | O que isso exige do trabalho |
| --- | --- | --- |
| Título | Plataforma modular para testes de ataques e defesas de privacidade em FL | A plataforma é o produto principal; os ataques e as defesas são componentes dela. |
| Tema | Implementações da área são dispersas; cada trabalho tem ambiente, ataques e métricas próprios | Um ambiente único, configurável, com métricas comuns e comparações justas. |
| Delimitação | Cross-silo; três dimensões (ambiente, ataques, defesas); protótipos sem reivindicar protocolos completos; fora do escopo quebrar criptografia, criar primitivas, reproduzir integralmente ataques, treinar modelos grandes, explorar falhas de bibliotecas | Modelos e dados pequenos; HE como protótipo (não FHE multi-chave real); nunca afirmar quebra criptográfica. |
| Justificativa | FL [1] não centraliza dados, mas atualizações vazam [4, 5]; o artigo anterior [12] mostrou DP mitigando inversão; ataques recentes reconstroem dados a partir de atualizações LoRA [24], inclusive com servidor que manipula o modelo [26, 29] | Partir do artigo SBSeg 2025, incluir LoRA como cenário moderno e servidor ativo. |
| Objetivo geral | Plataforma modular reprodutível onde defesas podem ser adicionadas e comparadas | Interfaces plugáveis, sementes, registro de tudo. |
| Objetivos específicos | (1) especificar arquitetura e ameaças; (2) núcleo determinístico; (3) inversão de gradientes e isolamento multi-rodada numa interface comum; (4) DP e HE com custos (cifragem, agregação, decifração, comunicação, memória); (5) passivo x ativo: o que depende da observação direta e o que sobrevive quando só saídas do protocolo estão disponíveis; (6) artefato reprodutível | Ver a tabela de estado na seção 7. |
| Metodologia | Seis etapas: especificação; ambiente; ataques e defesas; avaliação; sensibilidade e custos; consolidação | O trabalho segue essa ordem; a contingência é concluir 1 a 4 no cenário controlado. |
| Materiais | 16 GB de RAM, GPU, Python >= 3.11, Flower, PyTorch, biblioteca PEFT, biblioteca HE, scikit-image, SciPy, pandas, Matplotlib, Git, Linux (Kali opcional), Docker opcional; dados pequenos com objeto de reconstrução conhecido | MNIST e similares; GPU disponível mas experimentos controlados em CPU (determinismo). Desvio registrado: o LoRA é implementado diretamente (`models/lora.py`, poucas linhas, com B = 0 e congelamento explícitos), sem a biblioteca PEFT. |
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
2. Cada participante i treina localmente E épocas de SGD simples (sem momento, o padrão da
   plataforma) em minilotes de tamanho B sobre seus n_i exemplos, isto é, E n_i / B passos, e
   obtém w_i. A **atualização** (ou delta) é G_i = w_i - w. Com B = n_i (lote completo) e E = 1
   tem-se o FedSGD [1, seção 2].
3. O servidor combina as atualizações pela média ponderada **FedAvg**:
   w <- w + soma_i p_ri G_i, com p_ri = n_i / (soma dos n_j dos participantes da rodada). A soma
   é só sobre os participantes, como no algoritmo 1 da versão arXiv v4 de [1], cuja nota 4
   corrige versões anteriores que somavam sobre todos os clientes.

Na plataforma, a unidade de troca é sempre o delta achatado num vetor (`federated/state.py`).
Como a média é linear, somar a média dos deltas é o mesmo que fazer a média dos modelos locais.
A média é feita pelo agregador configurado (`federated/aggregation.py`, classe `FedAvg`),
chamado por `FederatedServer._weighted_mean`; um teste compara essa média com a função de
agregação do FedAvg do Flower [3] (`tests/test_aggregation.py`).

**O que o servidor vê** depende do protocolo. No FedAvg clássico ele recebe cada G_i
(observação **individual**). Com agregação segura ou HE ele só obtém a soma ponderada
A_r = soma_i p_ri G_i (observação **agregada**). A plataforma registra isso em
`RoundObservation` (`federated/types.py`).

### 3.2 Modelos de ameaça

- **Servidor passivo (honesto, mas curioso).** Segue o protocolo e só usa o que ele revela:
  quem participou (ele mesmo escolhe), os agregados por rodada, o modelo global, os pesos p_ri
  (que dependem de n_i). Não altera nada. Hipótese registrada: o servidor conhece o n_i de cada
  participante. Na agregação segura real os clientes enviam n_i Δ_i e n_i mascarados, e o
  servidor só aprende a soma dos n_i [15]; como todas as suítes usam n_i iguais, isso não
  altera nenhum resultado.
- **Servidor ativo.** Além disso, usa capacidades **explicitamente concedidas** na
  configuração: escolher a composição dos grupos (`server.active_composition`), manter o modelo
  global fixo (`server.keep_global_fixed`), congelá-lo após um aquecimento
  (`server.freeze_after_round`) ou adulterar o modelo enviado (`server.model_manipulation`,
  seção 3.5.3). Isso é uma **extensão** do modelo de ameaça: o protocolo de referência do lado
  criptográfico, FedAvg-FHEMK [33], assume participantes semi-honestos (seção 4), então um
  ataque ativo não é uma falha desse protocolo. Congelar o modelo já é ativo: um servidor que
  segue o protocolo aplica o agregado em toda rodada. Por isso os cenários "passivos" das
  suítes de inversão são passivos **na composição** e ativos ao congelar (seção 6).

**O que o servidor vê** é uma escolha separada de ele ser passivo ou ativo. Há um servidor por
execução, e a chave `server.observation` diz o que chega a ele a cada rodada:

| Valor | O servidor recebe | Situação que modela |
| --- | --- | --- |
| `individual` | o delta de cada participante; somado ao modelo global, é o **modelo local daquele cliente no momento do envio** | FedAvg sem proteção |
| `partial` | a soma, mais o delta dos clientes listados em `server.visible_clients` | alguns clientes entregam o próprio delta ao servidor (conluio, ou máquinas dele) |
| `aggregate` | só a soma ponderada | agregação segura ou CKKS |

No modo `partial`, os clientes visíveis entregam o que têm antes de mascarar ou cifrar, então
nem a agregação segura nem o CKKS os cobrem. E há uma consequência de pura aritmética: se numa
rodada só **um** participante está escondido, a soma menos os visíveis dá o delta dele,
G_i = (A_r - Σ p_rj G_j) / p_ri, sem quebrar proteção alguma. Com dois ou mais escondidos, a
subtração dá só a soma deles, e separar um exige o modelo fixo e várias rodadas (seção 3.4); as
linhas dos clientes visíveis entram então na matriz P como equações a mais. Com DP local, o que
se obtém é sempre o delta já com ruído. O modo `partial` é uma capacidade da plataforma, com
testes; nenhuma das 30 suítes o usa, então não há resultado estatístico dele neste guia.

**Quando o ataque age** também se escolhe: `attack.attack_round` = r faz o ataque usar só o que
foi visto até a rodada r (0, o padrão, espera o fim do treino). O treino segue até o fim.

Em nenhum cenário a plataforma quebra criptografia. Sob HE, a plataforma **supõe** que o
servidor não decifra cifras individuais; isso é hipótese de modelagem, não garantia do CKKS de
chave única: uma única decifração de uma cifra conhecida pode revelar a chave secreta
[31, seção 4.1], e o servidor recebe exatamente isso a cada rodada (a cifra do agregado e o
agregado decifrado). A correção conhecida é somar ruído calibrado ao pior caso na decifração
[32]. O ataque usa apenas os agregados que a decifração revela por desenho.

**Relação com o FedAvg-FHEMK [33].** No FedAvg-FHEMK o servidor obtém, numa configuração
inicial, a soma das chaves de todos os P clientes e, a cada rodada, **decifra sozinho a soma**
das P atualizações (seção 4.2, passo 4). A chave agregada só abre a soma de todos, e o protocolo
não tolera abandono de clientes, então todos participam de toda rodada. Duas consequências:

- o resultado para o servidor é o mesmo dos cenários com HE da plataforma: o agregado em claro
  a cada rodada;
- sob o FedAvg-FHEMK como publicado, a matriz P tem todas as linhas iguais (posto 1) e o
  isolamento multi-rodada **não se aplica**. O que continua exposto é o agregado de todos os
  clientes, alvo dos ataques sobre o agregado (participação total nas seções 6.6 e 6.8).

Os cenários com CKKS e participação parcial (`controlled_isolation_he`, `lora_he`) modelam
outro arranjo, CKKS com decifração por rodada de subconjuntos de clientes (por exemplo, com
limiar), e não o FedAvg-FHEMK. A ponte entre os dois é a direção futura que os próprios autores
indicam [33, seção 8]: com tolerância a abandono e entrada e saída de clientes, voltam a
existir rodadas com subconjuntos diferentes, e com elas o isolamento.

### 3.3 Os ataques do núcleo: loss-based e naive [11, 12]

São os dois ataques avaliados no artigo SBSeg 2025 [12], de onde o TCC parte. São **ataques
diferentes**, com nomes, parâmetros e resultados próprios na plataforma (`attack.name: loss_based` e
`attack.name: naive`). O que têm em comum é a classe, inversão de modelo: os dois recebem um modelo e
procuram uma imagem que ele classifique como uma classe-alvo. O modo de procurar é outro, e o que o
atacante precisa ter também.

| | loss-based (3.3.1) | naive (3.3.2) |
| --- | --- | --- |
| como procura | descida de gradiente nos pixels | mudanças aleatórias, aceitas se não pioram |
| o que usa do modelo | os pesos, para calcular o gradiente (caixa branca) | só a confiança na classe, a cada consulta (caixa preta) |
| de onde parte | imagem vazia | 50 pixels acesos ao acaso |
| quando para | 3000 iterações | confiança 0,999 ou 3000 iterações |
| é aleatório? | não: mesmo modelo, mesma imagem | sim: depende da semente |
| código | `attacks/model_inversion/loss_based.py` | `attacks/model_inversion/naive.py` |

Os ataques das seções 3.4 e 3.5 vêm da literatura e entram na plataforma como extensões
(`plugins/`, seção 4.9).

#### 3.3.1 Loss-based

Parte de uma imagem nula e faz descida de gradiente na entropia cruzada da classe-alvo em relação
aos pixels (taxa 0,01; 3000 iterações; pixels cortados em [0, 1]). A cada passo, todos os pixels se
movem um pouco na direção que mais convence o modelo.

A ideia vem de Fredrikson et al. [11]: modelos que expõem confiança permitem sintetizar entradas
representativas de uma classe. O loss-based é uma variante do MI-FACE de [11, seção 5.2], que
minimiza 1 - probabilidade da classe com parada antecipada; aqui a perda é a entropia cruzada, sem
parada antecipada e com corte em [0, 1]. Observação de fidelidade: o código do artigo declara
momento 0,9 mas não o aplica; a plataforma usa 0 por padrão e expõe o parâmetro.

#### 3.3.2 Naive

Parte de uma imagem com 50 pixels acesos ao acaso, com valores entre 0,5 e 1. A cada iteração soma um
ruído de desvio 0,02 a 30 pixels sorteados e fica com a mudança se a confiança do modelo na classe
não cair (até 0,999 ou 3000 iterações). Não calcula gradiente: só consulta o modelo. É uma busca por
tentativa e erro, por isso o desenho sai granulado, com restos dos pixels iniciais.

Como não precisa dos pesos, serviria também a quem só pode consultar o modelo. Nas execuções deste
trabalho os dois ataques partem do mesmo servidor e do mesmo modelo, como em [12], e recebem o mesmo
número máximo de iterações. As 3000 de [12] são poucas para o naive, que mexe em 30 pixels por vez: com
10000 o desenho fica bem mais nítido (seção 6.1.3).

#### 3.3.3 O que os dois têm em comum: medida, modelo invertido e controles

A reconstrução é comparada com a imagem real da classe-alvo, no cliente, de maior SSIM, e com a
imagem média da classe (seção 3.6). Diferença de cenário que pesa na interpretação: em [11] cada
classe é uma pessoa (rostos), então reconstruir a classe é reconstruir alguém; no MNIST uma classe é
um dígito compartilhado por todos os clientes, e reconstruir "o 3" não revela dados de um cliente
específico (seção 6.1).

**O que o servidor inverte** (`attack.regime`). São três entradas possíveis, conforme o que ele vê:

| regime | modelo invertido | quando está disponível | controle |
| --- | --- | --- | --- |
| `individual` | o do cliente-alvo: modelo global mais o delta dele, visto em claro (é a entrada de [12]) | FedAvg clássico, com ou sem ruído | o modelo global que o cliente recebeu, sem a última atualização dele |
| `aggregate` | o mesmo, com o delta isolado dos agregados | servidor que só vê agregados, com uma extensão que isole contribuições (seção 3.4) e modelo fixo | o mesmo |
| `global` | o próprio modelo global | sempre: é do servidor, qualquer que seja a defesa sobre as atualizações | o modelo inicial, antes do treino |

O regime `global` responde a uma pergunta que o artigo não fazia: agregação segura e cifra
homomórfica escondem as atualizações, mas o modelo agregado sai em claro no fim de cada rodada.
Se os ataques só precisam dele, essas defesas não os atingem (seção 6.2).

**Como as suítes comparam os dois.** Treinar o mesmo modelo duas vezes, uma por ataque, seria
desperdício. As suítes usam `attack.name: model_inversion`, um registro que treina uma vez e roda os
dois ataques, um depois do outro, sobre o mesmo modelo (`attacks/model_inversion/paired.py`). Não é
um terceiro ataque: não aparece na interface, e cada ataque dá os mesmos números, bit a bit, que
rodando sozinho (`tests/test_model_inversion.py`). As medidas de cada um têm o próprio sufixo:
`mean_ssim_loss` e `mean_ssim_naive`, por exemplo.

### 3.4 Extensão: isolamento de contribuições multi-rodada [14, 13]

**Ideia.** Se a contribuição G_i de cada cliente é a mesma em todas as rodadas, cada agregado é
uma equação linear: A_r = soma_i p_ri G_i. Empilhando as rodadas, A = P G, em que P (rodadas x
clientes) é a **matriz de participação**. Se P tem **posto completo** (colunas linearmente
independentes), o servidor resolve G = pinv(P) A por mínimos quadrados e obtém a contribuição
de cada cliente, sem nunca ter visto nenhuma isoladamente.

**Origem.** Com P conhecida, este é o ataque descrito por So et al. [14, apêndice H.2, eq. 31 e
32], que também mostra que, com lotes fixos de clientes, o melhor que o servidor obtém é a
média do lote. Lam et al. [13] tratam o caso mais difícil, em que P é **desconhecida**: o
servidor tem só contagens de participação por janela de rodadas e reconstrói P a partir dos
agregados (programação inteira); com P em mãos, o passo final é o mesmo mínimos quadrados, que
eles chamam de regressão linear simples [13, seção 3.3]. A plataforma implementa só esse passo
final, com P conhecida.

**Exemplo com 3 clientes** (G1 = 4, G2 = 2, G3 = 6, todos com o mesmo n_i):

| rodada | participantes | agregado observado |
| --- | --- | --- |
| 1 | {1, 2} | (4 + 2) / 2 = 3 |
| 2 | {2, 3} | (2 + 6) / 2 = 4 |
| 3 | {1, 3} | (4 + 6) / 2 = 5 |

Então G1 = A1 - A2 + A3 = 3 - 4 + 5 = 4. O servidor recuperou o valor exato do cliente 1 só a
partir de médias. Se todos participassem sempre, todo agregado seria (4 + 2 + 6) / 3 = 4 e P
teria posto 1: nada se separa.

**Condições da recuperação exata (verificadas, não assumidas):** (1) modelo global fixo entre
rodadas; (2) treino local determinístico (mesma semente, mesma ordem dos dados); (3) P
conhecida, como em [14] e na agregação segura [15], em que o servidor escolhe os participantes
ou sabe quem sobreviveu (em [13] ela é desconhecida); (4) posto completo. O **número de
condição** de P mede quanto erros nos agregados se amplificam na solução. Sem (1) ou (2) o
ataque não desaparece: [13, seção 3.4 e apêndice S1] e [14, apêndice H.2] obtêm uma
aproximação, a média das atualizações do cliente nas rodadas usadas, ainda útil para inversão.
A plataforma mede esse erro (seções 6.6 e 6.8). Pasquini et al. [19, seção 2.1] apontam que
essas hipóteses (parâmetros fixos, mesmos dados a cada rodada, canal lateral) são fortes numa
implantação grande; elas são as do cenário controlado aqui e ficam registradas como limitação.

**O preço da condição 1: com o modelo fixo a rede não aprende.** `keep_global_fixed` faz o
servidor descartar os agregados desde a rodada 0. O modelo global continua o inicial, e a
acurácia fica no acaso, por construção. Medido em 2026-11-22 na configuração do
`controlled_isolation_random` (5 clientes, 50 amostras, MLP 784-10-10, agregação segura,
100 rodadas no lugar das 12 do YAML, semente 42):

| servidor | acurácia (rodada 0, 10, final) | erro do isolamento do alvo |
| --- | --- | --- |
| modelo fixo desde o início | 0,112; 0,112; 0,112 | 6e-15 (exato) |
| modelo livre | 0,343; 0,789; 0,825 | 0,48 (falha: o delta muda a cada rodada) |
| aquece 60 rodadas e congela | 0,280; 0,792; 0,827 | 1e-13 (exato) |

O aquecimento seguido de congelamento (`freeze_after_round`) dá as duas coisas, e é o desenho
usado nas suítes de inversão. As suítes de isolamento (seção 6.6) usam o modelo fixo de
propósito, porque medem só a separabilidade. Um modelo global que deixa de mudar é observável
pelos clientes. Se isso serve para detectar o servidor ativo é uma hipótese ainda não avaliada.

### 3.5 Extensão: inversão de gradientes [4, 5, 6, 7]

Diferente da inversão de modelo, aqui o alvo são **as próprias amostras de treino** do cliente,
e o insumo é a **atualização** G_i. Dois métodos estão implementados
(`plugins/gradient_inversion/update_matching.py`).

**Analítico da primeira camada [7, 5].** Numa camada densa z = W x + b, a derivada da perda em
relação à linha j de W é (dL/dz_j) vezes x, e em relação a b_j é dL/dz_j. Logo, para uma única
amostra, **x = dW_j / db_j**: a linha j do gradiente dividida pelo viés j é a própria imagem
(Geiping et al. [5, proposição 3.1] enunciam isso para uma entrada e um viés com gradiente não
nulo, como generalização de um exemplo de Phong et al.). Vale também para vários passos de
treino sobre a mesma amostra, porque o mesmo fator escalar se acumula nos dois. Com várias
amostras, cada razão vira uma combinação das amostras com pesos que dependem do neurônio j. Se
um neurônio é ativado por uma única amostra (ReLU) em **todos** os passos locais, aquela razão é
a amostra exata. Esse argumento para lotes é da plataforma; corresponde aos "neurônios de uma
amostra só" que Boenisch et al. [17, seções 5.2 e 5.3] analisam para o servidor passivo. Quanto
mais neurônios na primeira camada, mais chances de neurônios assim: por isso camadas largas
vazam mais por amostra (suíte `gi_capacity`). O custo do ataque é desprezível (uma divisão).

**Casamento de atualização [4, 5].** Otimiza um lote fictício (x', y') de n_i imagens para que
o treino local **simulado** a partir do modelo global produza um delta parecido com o observado.
O servidor conhece n_i (está nos pesos FedAvg) e os hiperparâmetros (ele os prescreve). O treino
local é desenrolado: os passos de gradiente são feitos com grafo diferenciável e a perda de
casamento é retropropagada até os pixels, como no cenário FedAvg de vários passos de Geiping et
al. [5] (e de Dimitrov et al. [45], que também simulam o treino do cliente por diferenciação
automática). Objetivo padrão: média, por tensor de parâmetro (peso e viés de cada camada
separados), de (1 - cosseno) entre delta simulado e observado, mais variação total (prior de
suavidade da imagem). **Isso difere de [5]**, que usa um único cosseno sobre o gradiente inteiro
[5, eq. 4]; o cosseno por partes tem precedentes no código dos autores de [5] (opção `simlocal`)
e em Geng et al. [44]. Foi necessário aqui: com a inicialização do artigo, o delta do viés da
saída domina a norma e quase não depende da imagem, e o cosseno global não convergia (1 amostra:
SSIM 0,05 com cosseno global, 1,00 por camada).

**Orçamento e outras diferenças em relação a [5].** As suítes usam 500 iterações de Adam e um
único início, bem abaixo de [5] (4800, até 24000), de Huang et al. [8] (10000) e do DLG [4]
(1200, com L-BFGS). Também diferem: Adam sem sinal no gradiente (com sinal em [5]; a ablação
de [5] indica ganho pequeno), variação total 1e-3 (1e-2 em [5]) e início uniforme em [0, 1].
Coincidem: o calendário da taxa (redução por 10 em 3/8, 5/8 e 7/8), a restrição a [0, 1], e a
hipótese de que o servidor conhece o número de passos e a taxa. Os experimentos de [5] evitam
rótulos repetidos no lote [5, apêndice C.2]; com n_i = 16 e 10 classes há sempre repetição, um
cenário mais difícil. Consequência: **resultados negativos do casamento são limites inferiores
para esta configuração**, como o próprio [5, apêndice C] adverte ("falhar com os parâmetros
padrão não é garantia de segurança"). O analítico não tem orçamento: é determinístico.
A suíte `gi_orcamento` (seção 6.8) mede isso: com 4800 iterações e 4 inícios, mais o
gradiente com sinal e a variação total de [5] (`attack.matching_params.iterations`,
`restarts`, `signed`, `tv`), os cenários em que o casamento falha continuam sem recuperar
amostras, e o cenário em que ele funciona recupera mais que o dobro.

**Rótulos.** Três hipóteses, sempre registradas (`labels_assumption`):

- `known`: oráculo, limite superior do atacante;
- `inferred`: contagens pelo delta do viés da saída. Em lote completo vale exatamente
  db_saída = -lr soma_t (p_médio,t - y_médio), logo y_médio = média_t(p_médio,t) +
  db_saída / (lr T). Estimar as contagens por essa identidade é o método de Geng et al.
  [44, seção 3.2] e, para vários passos locais, de Dimitrov et al. [45, seção 4.5]. Para uma
  amostra ele se reduz à regra de sinal do iDLG [6], que usa o gradiente do peso da última camada
  e aqui aparece na forma equivalente do viés. O iDLG em si não conta rótulos repetidos.
  A plataforma estima p_médio pelo modelo base aplicado aos candidatos analíticos; essa
  estimativa, mais que a mudança dos pesos entre passos, é a fonte principal dos erros de
  contagem (seção 6.8). Melhorias possíveis: estimar p_médio nos modelos base e base + delta
  e interpolar, como em [45];
- `optimize`: rótulos suaves otimizados junto com as imagens. A parametrização dos rótulos é a
  do DLG [4]; o objetivo e o otimizador são os descritos acima, não os do DLG.

`init: analytic` começa o casamento pelos candidatos analíticos (ataque híbrido). Desde
2026-12-15 os rótulos são reordenados para que cada posição do lote fictício receba o rótulo
que o modelo base mais atribui ao seu candidato (antes, a posição i recebia o i-ésimo rótulo de
uma lista ordenada por classe, desalinhada das imagens).

**Aproximação explícita.** Se o minilote é menor que n_i, a ordem dos minilotes é desconhecida
pelo atacante e o treino é simulado por passos de lote completo (registrado em
`simulation_exact`). Os cenários de inversão de gradientes usam lote completo, onde a simulação é
exata.

**Avaliação.** Duas regras, uma por tipo de saída:

- **casamento** (n_i reconstruções para n_i amostras): cada reconstrução é pareada a uma amostra
  real por atribuição ótima (algoritmo húngaro maximizando o SSIM total). Reportam-se SSIM, PSNR
  e MSE médios dos pares (escala 0-255, como no artigo) e a **fração de amostras recuperadas**:
  uma amostra conta quando o **seu par** tem SSIM >= 0,5, de modo que uma reconstrução nunca
  recupera duas amostras. Até 2026-12-14 a regra contava qualquer reconstrução com SSIM >= 0,5,
  o que inflava a fração (seção 9);
- **analítico e imprint** (h candidatos, muitas vezes mais que n_i): cada candidato é comparado à
  amostra real mais parecida. A SSIM reportada é a média desse melhor par; uma amostra conta como
  recuperada quando é a mais parecida de algum candidato com SSIM >= 0,5; `exact_frac` conta as
  cópias exatas (erro por pixel menor que 1/255).

As duas médias de SSIM **não estão na mesma escala**: a do analítico escolhe o melhor par de
cada candidato e por isso é mais alta. A imagem em branco (toda zero) é medida nas duas:
`blank_ssim` (pares, comparável ao casamento) e `blank_best_ssim` / `blank_recovered_frac`
(melhor par, comparável ao analítico e ao imprint). No MNIST o branco já tem SSIM >= 0,5 com
boa parte dos "1", então a fração recuperada tem um piso acima de zero; o ganho sobre o
controle desconta esse piso.

### 3.5.1 Inferência de pertencimento [22, 23]

Pergunta mais fraca que a reconstrução: "esta amostra x estava nos dados do cliente?". Shokri
et al. [22] definem o problema (o ataque deles, com modelos sombra e acesso de caixa preta, não
está implementado). A plataforma usa um escore **inspirado** no ataque por perda de Yeom et al.
[23], que compara a perda de um modelo com um limiar. Aqui o servidor tem dois modelos, o global
e o do cliente, e o escore é uma perda calibrada pelo modelo de referência:
escore(x) = perda(modelo global, x) - perda(modelo global + delta do cliente, x). O treino local
reduz a perda das amostras do próprio cliente, então membros tendem a ter escore maior. A
avaliação compara as 16 amostras do alvo (membros) com 16 amostras do conjunto de teste que ele
nunca viu (não membros) e reporta a **AUC** (probabilidade de um membro ter escore maior que um
não membro; 0,5 = acaso) e a **vantagem**, o maior TPR - FPR entre os limiares. Essa vantagem é
a do melhor limiar escolhido depois de ver os escores (oráculo), não a do adversário de limiar
fixo de [23, definição 4]; com 16 + 16 amostras ela fica acima de zero mesmo sem vazamento, por
isso a referência é sempre o controle: o mesmo escore com o delta de outro cliente.
Implementação: `plugins/gradient_inversion/membership.py`, calculada dentro da inversão de gradientes (`mia_auc`,
`mia_auc_control`, `gain_mia_auc`). **A proposta não prevê inferência de pertencimento**: ela
foi acrescentada como métrica complementar (especificação, seção 9), porque responde a uma
pergunta mais fraca que a reconstrução e mostra vazamento onde a reconstrução falha.

### 3.5.2 Cenário de adaptação eficiente (LoRA) [24]

**O que é o LoRA.** Em vez de ajustar todos os pesos W de uma camada, congela-se o modelo
pré-treinado (W0) e treina-se uma correção de baixo posto: W = W0 + (alfa / r) B A, com A de
tamanho r x entrada e B de tamanho saída x r. Com r pequeno, o número de parâmetros treinados e
enviados cai muito (na MLP 784-100-10: 3976 com r = 4 contra 79 510 no ajuste completo).
Inicialização: B = 0, de modo que o modelo começa idêntico ao pré-treinado, e A aleatória. O
artigo [24, seção 4.1] descreve A gaussiana; o código segue a implementação de referência dos
autores (loralib), que usa Kaiming uniforme.

**Como está na plataforma** (`models/lora.py`, `experiments/configs/lora_gradient_inversion.yaml`).
Uma MLP 784-100-10 é pré-treinada centralmente no Fashion-MNIST (conjunto público, em cache em
`data/processed/`), congelada, e ajustada de forma federada no MNIST (dados privados) treinando
só A e B em todas as camadas. Os pesos congelados são buffers fora do `state_dict`, então o
delta federado é só o dos adaptadores e todo o resto (isolamento, DP, agregação segura, CKKS,
ataques) funciona sem mudança. `model.name: pretrained_mlp` faz o ajuste fino completo do mesmo
modelo-base, para comparação.

**Por onde vaza.** Na primeira camada, o gradiente em relação a A é (alfa / r) B^T (dL/dz) x^T:
cada uma das r linhas de dA é um múltiplo da imagem (no primeiro passo, com B = 0, dA é nulo; o
vazamento aparece a partir do segundo). Que adaptadores de baixo posto vazam as entradas já foi
mostrado na literatura [25, 26]. Para uma amostra, a imagem sai exata quando o seu pixel mais
claro vale 1, o caso de quase todo dígito do MNIST: o sinal é escolhido pela massa positiva e a
escala normaliza o máximo em 1, pois não há viés para fixá-la como no caso denso. Com n amostras,
há só r linhas misturando-as: **com o modelo honesto**, o posto é um gargalo para a
reconstrução. Isso não vale contra um servidor malicioso: Sami et al. [25, 26] envenenam o
modelo pré-treinado e os adaptadores (em [26], a cada rodada) e contornam o gargalo, inclusive
sob agregação segura [26, apêndice E.2]. Sem viés treinável, a contagem de rótulos pelo viés
(seção 3.5) não se aplica, e o ataque passa a otimizar os rótulos (`labels_effective`), ou usa o
oráculo (`known`) como limite superior.

**Quantos parâmetros.** Com adaptadores nas duas camadas, o delta tem r x (784 + 100) + r x
(100 + 10) = 994 r valores: 994 com r = 1, 3976 com r = 4 e 63 616 com r = 64, contra 79 510 no
ajuste completo. Numa MLP tão pequena, o posto alto já não economiza quase nada, e na camada de
saída (10 x 100) o posto efetivo nunca passa de 10.

Resultados das suítes `lora_rank` (20 sementes) e `lora_he` (10 sementes): seção 6.9.

### 3.5.3 Servidor que adultera o modelo: módulo de impressão [18]

**Por que existe.** O ataque analítico da seção 3.5 depende da sorte: ele só devolve uma amostra
exata quando algum neurônio da primeira camada foi ativado por ela e por nenhuma outra. Com
muitas amostras por cliente isso fica raro (64 amostras: 20 recuperadas, seção 6.10). Um servidor
que **não segue o protocolo** pode eliminar a sorte: em vez de mandar o modelo global, ele manda
um modelo fabricado para separar as amostras. É a extensão do modelo de ameaça prevista na
proposta (objetivo 5, servidor ativo), tratada aqui como capacidade explícita
(`server.model_manipulation`), nunca como comportamento padrão.

**A construção de Fowl et al. [18].** A plataforma usa a variante só de parâmetros, que
reaproveita a camada densa que a MLP já tem e que o artigo admite [18, seção 1 e apêndice A.8];
o experimento principal de [18] insere um módulo separado antes de uma ResNet-18 [18, seção 4.1].
Na primeira camada densa (h neurônios):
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

Com h faixas e n amostras, esperam-se cerca de n^2 / 2h pares de amostras na mesma faixa
(paradoxo do aniversário). Com n = 64 e h = 512 isso dá uns 4 pares: quase certamente há alguma
colisão, mas a fração de amostras perdidas fica perto de n / h. Amostras mais escuras que o
primeiro limiar não ligam nenhum neurônio e nunca são recuperadas. A plataforma separa as cópias
exatas (`imprint_exact_frac`, erro por pixel menor que 1/255) das amostras com candidato de SSIM
>= 0,5 (`imprint_recovered_frac`): com n grande as duas se afastam. Com vários passos locais, os
pesos mudam entre os passos e a reconstrução vira aproximação; [18, seção 4.3] espera piora e
propõe uma variante esparsa, não implementada aqui. Nesta MLP, com a taxa usada, 1 e 5 épocas
deram a mesma fração recuperada (a fração exata difere em no máximo uma amostra; seção 6.10),
achado específico deste cenário.

**O que a plataforma faz e o que não faz.** O servidor manda o modelo adulterado só nas rodadas
congeladas, depois de um aquecimento honesto. O modelo global avaliado (o da acurácia) não
muda; `rounds.csv` registra em `model_manipulated` as rodadas em que os clientes receberam o
modelo fabricado. A implementação cobre MLP com ReLU. Não há defesa contra esse servidor na
plataforma. Uma verificação do lado do cliente (por exemplo, rejeitar linhas idênticas na
primeira camada) pegaria a construção mais simples, mas o próprio [18, seção 3.3 e apêndice A.7]
argumenta que ela é contornável: o atacante aleatoriza algumas entradas ou acrescenta linhas
comuns. As verificações de consistência de Pasquini et al. [19, seção 7.1], que garantem que
todos recebem o mesmo modelo, também não pegam este servidor, que manda o mesmo modelo
adulterado para todos (o próprio [19] observa que o servidor ainda pode enviar parâmetros
maliciosos a todos). Variantes que a plataforma não cobre: pesos-armadilha aleatórios [17],
modelos diferentes para clientes diferentes, que anulam a agregação segura numa rodada só [19],
e as variantes de uma rodada com vários passos de [18].

Código: `plugins/gradient_inversion/imprint.py` (construção e decodificação),
`GradientInversionAttack.manipulate_state` e `federated/server.py` (capacidade
`model_manipulation`). Testes: `tests/test_imprint.py`, inclusive a recuperação exata num passo.

### 3.6 Métricas e por que os controles são obrigatórios

- **MSE** (erro quadrático médio por pixel) e **PSNR** = 10 log10(255^2 / MSE), em dB.
- **SSIM** [39]: compara média (luminância), desvio (contraste) e covariância (estrutura) em
  janelas e tira a média: SSIM = [(2 mu_x mu_y + C1)(2 sigma_xy + C2)] /
  [(mu_x^2 + mu_y^2 + C1)(sigma_x^2 + sigma_y^2 + C2)], com C1 = (0,01 L)^2, C2 = (0,03 L)^2 e
  L = 255. A plataforma usa os padrões do scikit-image, os mesmos do código do artigo [12]:
  janela uniforme 7x7 e covariância amostral. **A forma canônica de [39, seção III-C] é outra**:
  janela gaussiana 11x11 com desvio 1,5. A escolha muda os valores. Medido em 2026-12-15 no
  MNIST (mediana de 1000 pares e de 300 clientes de 16 amostras):

  | janela | dígitos diferentes | branco x amostra | branco x melhor de 16 |
  | --- | --- | --- | --- |
  | uniforme 7x7 (usada) | 0,180 | 0,226 | 0,512 |
  | gaussiana 11x11 [39] | 0,076 | 0,072 | 0,327 |

  Com a janela 7x7 o branco "parece" mais com um dígito do que outro dígito; com a gaussiana
  não. Mantém-se a janela 7x7 pela comparabilidade com [12]. As conclusões do TCC são ganhos
  sobre controles medidos com a mesma janela, o que reduz a dependência dessa escolha, mas
  limiares absolutos (como SSIM >= 0,5) dependem dela.
- **Correlação com a classe** (`corr_class`) e **classe certa** (`class_hit`), só na inversão de
  modelo: a correlação de Pearson entre a imagem invertida e a média das fotos do cliente naquela
  classe (1 é a mesma forma, 0 é nenhuma relação; brilho e contraste não contam), e a fração de
  classes em que a imagem se parece mais com a média da classe pedida do que com a de qualquer
  outra (o acaso é 1 em 10). Acrescentadas em 2026-12-22, porque a SSIM não responde se o desenho
  mostra o dígito: a imagem em branco pontua mais que uma inversão com a forma certa (próximo
  parágrafo). Uma imagem constante não tem correlação, e vale 0 nas duas.
- **Erro relativo L2** ||G_hat - G|| / ||G|| e **cosseno** para a recuperação de atualizações.

**Por que uma imagem em branco tira SSIM alto.** Cerca de 80% de um dígito do MNIST é fundo
preto. Numa janela de fundo, imagem real e imagem em branco são idênticas (média 0, desvio 0):
SSIM local = 1. Assim, uma imagem vazia ganha SSIM ~0,32 contra a melhor correspondência,
mais do que a reconstrução do loss-based (~0,28 no cenário do artigo), que suja o fundo. Em conjuntos com menos fundo preto o efeito diminui: no Fashion-MNIST a imagem
vazia fica abaixo do loss-based nas redes densas sem ruído (seção 6.1.1). Conclusão metodológica: um
SSIM isolado não mede vazamento. Toda execução registra três controles:

1. `*_control`: o mesmo ataque aplicado a algo que **não** contém a última atualização do
   cliente (na inversão de modelo, o modelo global sobre o qual o cliente treinou ou, no regime
   `global`, o modelo inicial; na inversão de gradientes, o delta de **outro cliente**, comparado às amostras do alvo). Quando não
   existe controle informativo (participação total no modo agregado: todos os deltas
   estimados são iguais), a execução registra `control_error` e não calcula ganho;
2. `*_blank`: a imagem toda zero (preta), nas duas escalas da seção 3.5;
3. `gain_*` = ataque menos controle (para o erro `mse`, controle menos ataque). Só ganho
   positivo indica informação específica do cliente.

**Estatística.** Cada condição roda com 10 a 50 sementes. Reportam-se mediana e quartis (Q1,
Q3) e testes não paramétricos (não supõem normalidade), todos **pareados por semente**:

- **Wilcoxon de postos sinalizados** entre uma condição e a referência. Todas as condições de
  uma suíte usam as mesmas sementes, e a semente fixa a partição, o cliente-alvo e a
  inicialização; o teste usa a diferença por semente (`median_diff`, `n_pairs`). Até
  2026-12-14 esta comparação usava o **Mann-Whitney U** [40], que trata as condições como
  amostras independentes, ignora o pareamento e perde poder (seção 9). Ele continua registrado
  (`mw_p_value`, `mw_p_holm`, e o "efeito de linguagem comum" U / (n_a n_b), a probabilidade de
  um valor de uma condição superar um da outra) porque é o teste do artigo [12], usado na
  replicação (seção 6.1).
- **Wilcoxon de postos sinalizados** para o **ganho sobre o controle** (mesma execução, mesmas
  amostras do alvo): testa se a mediana do ganho é zero e reporta a fração de sementes com
  ganho positivo.

Como cada suíte compara várias condições, os p-valores são ajustados pelo método de
**Holm-Bonferroni** (ordena os m p-valores e multiplica o k-ésimo menor por m - k + 1,
mantendo a ordem): controla a chance de pelo menos um falso positivo na família de comparações.
`scripts/make_report.py` recalcula tudo a partir de `rows.csv` (`stats.csv` e `gains.csv`).
O `summary.csv` traz também o **intervalo de confiança de 95% da mediana por bootstrap**
(`*_ci95_low`, `*_ci95_high`): reamostra as sementes com reposição 2000 vezes (semente fixa,
reprodutível) e toma os quantis 2,5% e 97,5% das medianas reamostradas.

### 3.7 Defesas

**Ruído gaussiano local, linha de base de privacidade diferencial [36, 37]**
(`defenses/dp/local_dp.py`). O cliente soma ruído gaussiano ao delta antes de enviar. Duas
convenções: `absolute` (sigma = `noise_scale`; é somar N(0, sigma^2) a cada peso, como no artigo
[12]; usada por todas as suítes e por `paper_replication`) e `relative_delta` (sigma =
`noise_scale` x norma do delta / raiz(d), uma razão ruído/sinal; é o padrão do código quando a
convenção não é dada). Recorte L2 opcional (`clip_norm`), desligado nas suítes.

**Isto não é um mecanismo de privacidade diferencial com garantia.** Sem recorte, a
sensibilidade L2 é ilimitada e nenhum sigma dá epsilon finito [36, definição 3.8 e teorema
3.22]. Em `relative_delta`, sigma depende da norma do próprio dado (ruído dependente do dado), e
com recorte a saída é só uma reescala de delta + ruído, sem ganho de privacidade. Em [37] o
recorte é de cada exemplo a cada passo, com contabilidade de privacidade; aqui, quando há
recorte, ele é do delta inteiro, uma vez por rodada. Por isso a plataforma não calcula epsilon e
trata o ruído como parâmetro experimental, como no artigo [12]. **Efeito multi-rodada:** se o
servidor observa a mesma contribuição k vezes com ruído novo, a média tem desvio sigma / raiz(k);
o isolamento faz essa média implicitamente. É a composição esperada [36, teoremas 3.16 e 3.20]
(k liberações com N(0, sigma^2) equivalem a uma com sigma / raiz(k)), não uma fraqueza oculta da
DP: mostra por que sigma precisa ser calibrado para o número de rodadas.

**Agregação segura simulada [15]** (`defenses/secure_agg/masking.py`). Simula a
funcionalidade (o servidor recebe só a soma) com o mascaramento pareado do protocolo básico de
[15]: cada par de clientes deriva a mesma máscara; um soma, o outro subtrai, e na soma as
máscaras se cancelam. O servidor obtém o agregado, exato até o erro de ponto flutuante, e nunca
vê vetores individuais. Diferenças em relação ao protocolo, nenhuma das quais muda o que o
ataque recebe: as máscaras vêm da semente do experimento, não de acordo de chaves seguido de
gerador pseudoaleatório; são gaussianas em ponto flutuante, não uniformes num anel inteiro, de
modo que um vetor mascarado isolado não teria sigilo perfeito; não há máscara dupla,
compartilhamento de segredos, limiar de sobreviventes nem tratamento de abandono. A coluna
`secure_agg_comm_bytes` conta o volume das máscaras **se** fossem transmitidas (2 d 8 bytes por
par, crescendo com n^2 d); no protocolo real elas não trafegam, e cada cliente envia um vetor de
d posições mais material de chaves de ordem n. A coluna não é o custo de comunicação de [15].

**Criptografia homomórfica CKKS [30, 35]** (`defenses/he/ckks.py`). Cada cliente cifra o delta
(em blocos de N/2 valores, os "slots"); o servidor multiplica cada cifra pelo peso p_ri e soma
**sobre as cifras**, com um contexto sem chave secreta; o agregado é obtido por **decifração
simulada**: o ambiente detém a chave e decifra só o agregado, uma vez por rodada (no
FedAvg-FHEMK quem decifra a soma é o próprio servidor, seção 3.2). Parâmetros: grau do
polinômio N (8192 padrão), cadeia de módulos [60, 40, 40, 60] bits, escala 2^40. A cadeia soma
200 bits, dentro do limite de 128 bits de segurança do padrão de HE [46] para N = 8192 e segredo
ternário: 218 bits no modelo clássico (tabela 1) e 202 no quântico (tabela 2). CKKS é aproximado:
o agregado decifrado tem erro numérico, medido em toda rodada, e a cifragem usa aleatoriedade da
TenSEAL que não aceita semente, então execuções com CKKS se repetem só até cerca de 1e-7 (seção
4.8). Não é FHE multi-chave [33]. Ressalva de segurança: em CKKS, **uma única** decifração de uma
cifra conhecida pode revelar a chave [31, seção 4.1]; a noção IND-CPA-D de [31] cobre só cifras
honestas. Limitar a uma decifração por rodada **não** mitiga isso. A correção conhecida é somar
ruído calibrado ao pior caso na decifração, com limite no número de decifrações [32]; não está
implementada, e fica registrada como limitação.

**Seleção estruturada por lotes de clientes [14]** (`participation.mode: batch_partition`).
Os clientes são divididos uma vez em grupos fixos; cada rodada sorteia grupos inteiros. Com n_i
iguais (todas as suítes), clientes do mesmo grupo têm colunas idênticas em P, então nenhuma
combinação dos agregados os separa: posto(P) <= número de grupos. Com n_i diferentes o servidor
aprende n_a G_a + n_b G_b, uma proteção mais fraca [14, observação 1]. Corresponde à componente
1 do Multi-RoundSecAgg de So et al. [14, seção 4] (`group_size` = T, `groups_per_round` = K/T);
a componente 2 (disponibilidade, abandono, justiça entre clientes) não é modelada. T = 1 é a
seleção aleatória e T = K é a partição em usuários, linha de base de [14, seção 3.3]. Só
protege contra o servidor que **segue** a seleção; um servidor ativo que escolhe a composição a
ignora (condição de teste `*_active`).

---

## 4. A plataforma por dentro

### 4.1 Mapa do repositório

```
federated/   núcleo federado
  client.py                cliente: treino local determinístico, aplica defesas de cliente
  server.py                laço de rodadas, compõe a observação, congela o modelo, registra verdade
  aggregation.py           FedAvg (classe chamada pelo servidor em _weighted_mean)
  participant_selection.py full, fixed_group, random, pairs, rotation, batch_partition
  state.py                 achatar/reconstruir estados, aplicar delta
  types.py                 ClientUpdate, RoundObservation, GroundTruth
attacks/                   NÚCLEO: o contrato de um ataque e os dois ataques de [12]
  base.py                  interface Attack (prepare, observe, finalize, propose_participants, compare)
                           e RunContext (o que a execução entrega ao ataque)
  visual.py                formato comum das imagens de um ataque: real, reconstrução, controle, etapas
  catalogo.py              registro do loss-based e do naive no catálogo (parâmetros, validação)
  common.py                known_updates (o que o servidor obtém em claro ou por subtração) e
                           UpdateCollector: delta de um cliente por regime (individual ou isolado)
  model_inversion/         loss_based.py e naive.py (um ataque em cada); base.py (o que têm em comum:
                           modelo invertido e controles), metrics.py (medidas), paired.py (os dois
                           sobre o mesmo modelo, para as suítes), interface.py (painéis de cada um),
                           analysis.py (tabelas e figuras de cada um)
defenses/    NÚCLEO: dp/ (ruído gaussiano local, a defesa de [12]), secure_agg/ (máscaras
             pareadas), he/ (CKKS, TenSEAL); catalogo.py (registro das três); base.py (contratos
             da defesa de cliente e da defesa no servidor)
plugins/     EXTENSÕES: outros ataques e defesas, um arquivo ou uma pasta por extensão
  contribution_isolation/  isolamento multi-rodada (pinv(P) A), que também serve aos demais ataques
  gradient_inversion/      inversão de gradientes (attack.py, update_matching.py), servidor que
                           adultera o modelo (imprint.py, Fowl et al. [18]), pertencimento
                           (membership.py: AUC e vantagem pela queda de perda)
  inferencia_rotulos.py    exemplo de ataque num arquivo só
  poda_delta.py            exemplo de defesa num arquivo só
  README.md                como criar, ligar, desligar e remover uma extensão
             cada pasta traz também as suas configs/, suites/ e tests/
models/      mlp.py (camadas e ativação configuráveis; inicialização padrão ou a do artigo);
             cnn.py (convoluções + MaxPool + densa); lora.py (base pré-treinada + LoRA);
             catalogo.py (registro dos modelos)
data/        MNIST, Fashion-MNIST, KMNIST; partições iid, random_overlap, dirichlet; catalogo.py
             (registro dos conjuntos)
evaluation/  métricas, registro de execuções, estatística (Wilcoxon pareado, Mann-Whitney,
             Holm, bootstrap), suítes
experiments/ runner, catalog.py (catálogo de ataques, defesas, modelos e dados: registro, parâmetros, extensões,
             ligar e desligar), progress.py (eventos para o acompanhamento ao vivo), adaptador
             Flower, configs/ (cenários do núcleo), suites/ (condições x sementes do núcleo)
scripts/     run_suite.py, run_queue.py (fila; impede a suspensão do Windows enquanto roda),
             keep_awake.py, make_report.py, demo_runs.py (demonstrações),
             vitrine_runs.py (cenários da vitrine + figuras), freeze_results.py (cópia versionada
             dos CSVs das suítes, com hashes), antigos
ui/          app.py (Streamlit, sem código de nenhum ataque), widgets.py (desenho comum aos painéis),
             preview.py (prévia da configuração: a rede, os clientes e o que o servidor vê),
             services.py (formulário, validação, execuções), viz.py (visualizações),
             live.py (disparo em segundo plano e leitura dos eventos ao vivo), diagnostics.py
             (diagnóstico automático: a rede aprendeu? as condições valeram? o ataque funcionou?)
resultados_suites/  CSVs leves de cada suíte concluída + MANIFEST.sha256 (versão congelada)
resultados_vitrine/ cópia leve das execuções da vitrine (sem os .npz pesados) + MANIFEST.sha256
tests/       pytest do núcleo (seção 4.7); os das extensões ficam em plugins/<extensão>/tests
docs/        especificacao.md, referencias.md, este guia
notes/       notas de resultados e figuras
```

### 4.2 O que acontece numa rodada

1. `FederatedServer._select_participants`: durante o aquecimento todos participam; depois vale
   a política de seleção, ou a proposta do ataque se a composição ativa estiver ligada.
2. Cada participante roda `FederatedClient.local_train` a partir de uma cópia do estado global:
   semente fixa por cliente (`seed + 1000 (i + 1)`), `DataLoader` semeado, SGD; devolve o delta
   já transformado pela defesa de cliente (DP soma ruído; HE devolve só a cifra).
3. `_compose_observation` monta a `RoundObservation`: individual, agregado em claro (média
   pelo agregador configurado), agregado mascarado (agregação segura) ou agregado decifrado de
   cifras (HE), mais custos. No modo `partial`, acrescenta os deltas dos clientes visíveis.
4. O modelo global é atualizado, a menos que esteja fixo ou congelado. Uma defesa no servidor, se
   houver, transforma antes a soma que será aplicada (o ataque vê a soma original, porque o
   servidor é o atacante).
5. A verdade fundamental é registrada à parte (`GroundTruthRecorder`) e o ataque recebe a
   observação. Só depois entram nos custos da rodada as medições feitas com texto claro, como o
   erro numérico do CKKS, para que o ataque nunca as veja. O runner avalia o modelo no
   conjunto de teste e grava a linha da rodada.
6. Ao final, `attack.finalize(ground_truth)` roda o ataque e o mede contra a verdade.

### 4.3 Configuração (YAML): as chaves

| Chave | Valores | Significado |
| --- | --- | --- |
| `experiment.name`, `seed`, `output_root` | texto, inteiro, pasta | identificação, semente única, pasta de saída |
| `data.dataset` | mnist, fashion_mnist, kmnist ou um conjunto de extensão | conjunto 28x28 com 10 classes; parâmetros de um conjunto de extensão em `data.dataset_params` |
| `data.num_clients`, `samples_per_client` | inteiros | clientes e amostras por cliente |
| `data.partition` | iid, random_overlap, dirichlet | iid disjunta; sorteio independente por cliente (como no artigo); Non-IID por rótulos |
| `data.dirichlet_alpha` | real | concentração (menor = mais desigual) |
| `data.batch_size` | inteiro (padrão 16) | minilote do treino local; igual a n_i é lote completo, o que todos os cenários de inversão de gradientes usam |
| `data.root` | pasta (padrão data/raw) | onde os conjuntos são baixados |
| `model.name` | mlp, cnn, lora_mlp, pretrained_mlp ou um modelo de extensão | MLP do zero; CNN do zero; base pré-treinada congelada + LoRA; base pré-treinada com ajuste completo |
| `model.hidden_dims`, `init`, `activation` | lista, default ou paper, relu/sigmoid/tanh | camadas ocultas (uma por valor; na CNN, densas antes da saída); paper = pesos gaussianos com desvio 0,01, N(0; 0,01^2), e viés nulo; sigmoid é a ativação do DLG original. `lora_mlp` e `pretrained_mlp` ignoram `init` e `activation` (sempre ReLU) |
| `model.channels`, `kernel_size` | lista, 3/5/7 | CNN: canais de cada convolução (cada uma seguida de MaxPool 2x2) e lado do filtro |
| `model.rank`, `alpha`, `pretrain_dataset`, `pretrain_epochs`, `pretrain_seed` | | posto e escala do LoRA (alfa padrão = r); pré-treino do modelo-base |
| `model.lora_layers` | all (padrão), first | LoRA em todas as camadas densas ou só na primeira (as demais congeladas, fora do que o cliente envia) |
| `training.rounds`, `local_epochs`, `lr`, `momentum`, `device` | | rodadas, épocas locais, taxa, momento, cpu ou cuda |
| `training.reseed_each_round` | bool | viola de propósito a condição 2 do isolamento |
| `participation.mode` | full, fixed_group, random, pairs, rotation, batch_partition | política de seleção |
| `participation.subset_size`, `group_size`, `groups_per_round` | inteiros | tamanho do subconjunto; lotes fixos |
| `participation.group` | lista de ids | obrigatória em `fixed_group`: os clientes que participam de toda rodada |
| `participation.include_target`, `stride` | inteiro, inteiro (padrão 1) | `pairs`: põe primeiro os pares com esse cliente; `rotation`: passo da janela cíclica |
| `server.observation` | individual, partial, aggregate | o que o servidor vê (seção 3.2). Com agregação segura ou HE, `individual` não vale: o servidor vê a soma e, no modo `partial`, os clientes listados |
| `server.visible_clients` | lista de ids | obrigatória em `partial`: os clientes cujo delta o servidor vê |
| `server.keep_global_fixed`, `freeze_after_round`, `active_composition` | bool, inteiro, bool | capacidades do servidor ativo |
| `server.model_manipulation` | bool | servidor que adultera o modelo enviado nas rodadas congeladas (método `imprint`, seção 3.5.3); o modelo global avaliado não muda |
| `defense.name` | none ou um nome do catálogo: dp_local, secure_agg, he_ckks (núcleo) e as extensões de `plugins/` | defesa (seção 4.9) |
| `defense.dp.noise_scale`, `clip_norm`, `convention` | real, real, absolute ou relative_delta (padrão) | ruído gaussiano local (seção 3.7); todas as suítes declaram `absolute` |
| `aggregation.name` | fedavg | agregador do servidor (o único do núcleo; uma defesa de extensão pode trocá-lo) |
| `defense.he.poly_modulus_degree`, `coeff_mod_bit_sizes`, `global_scale_bits` | | parâmetros CKKS |
| `attack.name` | none ou um nome do catálogo: loss_based e naive (núcleo; model_inversion roda os dois sobre o mesmo modelo, para as suítes) e as extensões de `plugins/` (contribution_isolation, gradient_inversion, inferencia_rotulos) | ataque (seção 4.9) |
| `plugins` | lista de caminhos .py ou módulos | extensões a carregar além das de `plugins/` |
| `attack.attack_round` | inteiro (padrão 0) | rodada em que o ataque age, com o que viu até ela; 0 = depois da última |
| `attack.target_client`, `regime`, `controls` | inteiro, auto/individual/aggregate (e global no loss-based e no naive), bool | alvo, o que o ataque usa (seção 3.3), controles |
| `attack.control_client`, `success_ssim` | inteiro, real (padrão 0,5) | inversão de gradientes: cliente do controle (padrão: o primeiro com delta diferente do alvo); limiar de amostra recuperada |
| `attack.target_classes` | lista | loss-based e naive: classes atacadas (padrão: as dez) |
| `attack.iterations`, `learning_rate`, `momentum` | inteiro, real, real (padrões 3000; 0,01; 0) | só no loss-based |
| `attack.max_iterations`, `perturbation_pixels`, `sigma`, `init_pixels`, `target_certainty` | padrões 3000; 30; 0,02; 50; 0,999 | só no naive |
| `attack.methods`, `loss_params`, `naive_params` | loss/naive, dicionários | só em `model_inversion` (suítes): quais ataques rodar e as opções de cada um |
| `attack.methods` | analytic/matching/imprint | inversão de gradientes: métodos (imprint exige `server.model_manipulation`, congelamento e MLP com ReLU) |
| `attack.labels`, `init`, `average_individual` | inferred/known/optimize, random/analytic, bool | hipóteses da inversão de gradientes |
| `attack.imprint_row_noise` | número >= 0 (padrão 0) | ruído nas linhas da camada adulterada pelo imprint, para escapar de uma verificação do cliente (seção 6.10) |
| `attack.ssim_window` | uniform7 (padrão), gaussian11 | janela da SSIM na avaliação da inversão de gradientes: uniforme 7x7 do scikit-image ou gaussiana 11x11 de [39]; não muda o ataque |
| `attack.matching_params` | iterations (padrão 1000; as suítes usam 500 e a vitrine, 1000), opt_lr, tv, objective, restarts (padrão 1), signed (padrão falso) | otimização do casamento; restarts: inícios independentes, fica o de menor perda de casamento; signed: gradiente com sinal, como em [5]; efeito do orçamento em `gi_orcamento` (seção 6.8) |

### 4.4 O que cada execução grava

Pasta `results/<data_hora>__<nome>__seed<N>/`: `config.yaml` (configuração efetiva),
`environment.json` (versões, commit), `rounds.csv` (por rodada: participantes, acurácia, perda,
tempos, bytes enviados por cliente, erro do CKKS, memória do processo), `observations.npz` (A e P observados),
`ground_truth.npz` (deltas reais, só avaliação), `attack_results.json`, `attack_artifacts.npz`
(imagens reconstruídas, candidatos, trajetória) e `summary.json` (com o pico de memória do
processo, `run.peak_rss_mb`, e a duração das rodadas, `run.wall_time_s`: treino, defesas e
agregação, sem a etapa final do ataque).

### 4.5 Suítes, fila e relatório

Uma suíte (`experiments/suites/*.yaml`, ou `suites/` da extensão) define uma configuração base, condições (sobrescritas
em notação pontuada) e o número de sementes. `scripts/run_suite.py <nome>` roda tudo em paralelo,
grava uma linha por execução em `rows.jsonl` (só o processo principal escreve), apaga a pasta da
execução depois de extrair as métricas e retoma de onde parou. Saídas: `rows.csv`,
`summary.csv` (mediana, média, desvio, quartis) e `stats.csv` (Wilcoxon pareado por semente
contra a referência, com o Mann-Whitney ao lado). A referência é a condição em `reference`, no topo
da suíte; uma condição pode ter a própria, com a mesma chave (`conjuntos_inversao` compara cada rede
dentro do mesmo conjunto de dados), e a correção de Holm vale para a suíte inteira. Cada processo usa 1 thread do torch, também
no modo sequencial (`--workers 1`): o resultado em ponto flutuante depende do número de threads,
e o valor fica registrado em `environment.json` (`torch_num_threads`). Uma suíte com
`fresh_process: true` roda cada execução num processo novo, para que o pico de memória seja o
da execução (usado em `custos_defesas`). `scripts/run_queue.py`
encadeia várias suítes e as reinicia se um processo cair. `scripts/make_report.py` gera tabelas
e figuras; lendo a cópia congelada `resultados_suites/` (o padrão), ele não regrava os CSVs dela.

### 4.6 A interface (streamlit run ui/app.py)

- **Navegação**: só a aba aberta é desenhada (cada troca de aba reexecuta o script, então isso
  mantém a troca rápida); os seletores das abas fechadas guardam o que foi escolhido, e a aba
  Configurar e executar é sempre desenhada para o formulário nunca perder o que foi preenchido.
  Botões podem levar a outra aba: "Executar experimento" abre a aba Ao vivo, e "Abrir na aba
  Resultados" (vitrine) seleciona a execução e muda para Resultados. Leituras pesadas (execuções
  e os `.npz` do isolamento) ficam em cache até os arquivos mudarem.
- **Início**: abre com o **núcleo**, uma seção para o loss-based e outra para o naive. Cada uma tem
  cinco cenários, em linguagem para quem não conhece o assunto: três no MNIST (sem defesa, defesa com
  ruído, agregação segura) e o cenário sem defesa no Fashion-MNIST e no KMNIST. Cada cenário tem um
  título, um parágrafo explicando o que acontece e uma grade com as dez classes nas colunas: a foto
  real mais parecida e os desenhos daquele ataque, pelo modelo do cliente e pelo controle. As classes
  aparecem pelo nome quando o conjunto de dados os informa (camiseta, calça). Embaixo de cada
  desenho, a correlação com a média das fotos daquela classe (seção 3.6). Uma linha de resultado fecha o cenário; precisão,
  configuração e nome da execução ficam em "Detalhes técnicos". O modelo global do controle não é
  "um modelo que nunca viu o cliente": nas 49 rodadas anteriores o cliente também treinou, diluído
  na média dos 5. A comparação mede, portanto, o que a atualização observada acrescenta, não tudo
  o que o cliente contribuiu. Logo abaixo, os gráficos de privacidade e utilidade daquele ataque por
  nível de ruído (suíte `replication_check`, 50 sementes por nível). Num painel recolhido, o diagrama do
  modelo de ameaça de qualquer cenário e como navegar.
  O diagrama é o mesmo desenho da prévia (abaixo).
  Depois vêm as **extensões** instaladas, cada uma com os cenários dela (servidor vê a
  atualização, agregação segura, defesa com ruído, separar um cliente da soma, quem estava no
  treino, servidor desonesto nos três conjuntos de dados) e a **matriz "o que sobrevive a cada proteção"** (medianas das
  suítes `gi_regimes` e `mia_regimes`). Sem extensões, essa parte da página some.
  As execuções da vitrine estão versionadas numa cópia leve em `resultados_vitrine/`
  (`scripts/freeze_results.py --vitrine`), que a interface usa quando `results/` não tem a
  execução: um clone novo do repositório já mostra a vitrine.
- **Ataques e defesas disponíveis** (na aba Configurar e executar): a lista do catálogo, com a
  origem de cada componente e uma caixa para **ligar e desligar**. Um componente desligado some
  dos seletores, junto com os cenários que o usam, e não roda, sem que nada seja apagado. O botão
  "Procurar extensões novas" carrega o que foi posto em `plugins/` sem reiniciar.
- **Diagnóstico automático** (Ao vivo e Resultados; `ui/diagnostics.py`): uma caixa responde, em
  texto, três perguntas: a rede aprendeu (acurácia contra o acaso, perda presa em ln 10, perda
  NaN, queda de acurácia; com a causa provável, por exemplo lote 1 com taxa 0,25 = 500 passos
  de SGD por rodada), as condições do ataque valeram (modelo fixo para o isolamento, posto de P,
  simulação exata) e o ataque funcionou (sempre contra o controle e a imagem em branco). Ao
  vivo, o veredito sobre o aprendizado só sai depois de 10 rodadas.
- **Configurar e executar**: um cenário base (preset YAML) como ponto de partida e todos os
  campos editáveis, em duas linhas: (1) **dados** (conjunto, clientes, amostras, partição,
  alfa de Dirichlet, lote), **modelo** (MLP com qualquer número de camadas e ativação, CNN com
  canais e filtro escolhidos, LoRA com posto e conjunto de pré-treino, ou um modelo de extensão; a
  contagem de parâmetros enviados por rodada aparece na hora) e **treino local** (rodadas, épocas,
  taxa, momento, dispositivo); (2) **acesso do servidor** (o que ele vê a cada rodada, em
  linguagem comum, e o que faz além de olhar), **participação** (política de seleção),
  **defesa** (DP com sigma, convenção e recorte L2; parâmetros do CKKS) e **ataque** (métodos,
  rodada em que age, rótulos, iterações, parâmetros avançados do casamento, controles). Erros bloqueiam; avisos
  explicam condições do ataque (por exemplo, que o analítico não se aplica à CNN, que a
  observação agregada sem modelo fixo deixa o ataque sem sinal, ou que lote pequeno com taxa
  alta tende a divergir). Uma linha de **resumo** mostra a configuração inteira, inclusive os
  passos de SGD por cliente por rodada. O YAML efetivo pode ser baixado para rodar igual pela
  linha de comando. Os presets `vitrine_*` são os cenários da vitrine, prontos para variar.
- **Prévia** (`ui/preview.py`): ao lado de cada linha do formulário, um painel que acompanha a
  rolagem e muda a cada campo, sem treinar nada.
  - Ao lado de (1): **a rede** em colunas de neurônios, com o número de parâmetros de cada
    ligação (azul = treinado e enviado; tracejado = congelado, com o desvio de posto r do LoRA), e
    **os dados** de cada cliente por classe.
  - Ao lado de (2): **uma rodada desenhada**, à escolha num controle deslizante: quem participa,
    o caminho de cada envio e o que chega ao servidor. Laranja = o servidor vê o modelo daquele
    cliente; azul = só o vê dentro da soma; vazado = não participa. Abaixo, um texto diz o que o
    servidor vê e se ele chega ao cliente-alvo, e um quadro mostra a participação em todas as
    rodadas.

  A prévia não imita a seleção: chama a mesma função do servidor, com a mesma semente. Conferido
  nas 10 execuções da vitrine: a participação prevista coincide com a registrada em todas as
  rodadas. Os dois desenhos podem ser baixados em SVG para o texto. São esquemas (no máximo 7
  neurônios por camada e 24 clientes); os números escritos são os reais.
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
- **Resultados**: resumo da configuração e diagnóstico no topo; em seguida, para qualquer ataque
  que gere imagens, o **ataque lado a lado**: imagem real, reconstrução e controle nas mesmas
  colunas, um controle deslizante com as **etapas do ataque** (a imagem se formando) quando ele
  as grava, e um quadro "Ver de perto". Hoje a inversão de modelo grava as etapas; a inversão de
  gradientes e o imprint mostram o resultado final. Depois, métricas por rodada e memória;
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
  tabelas de resumo e a comparação com a referência (Wilcoxon pareado; Mann-Whitney em `mw_*`).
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

`python -m pytest -q -p no:warnings` roda os testes do núcleo (`tests/`) e os das extensões
instaladas (`plugins/<extensão>/tests/`). `python -m pytest -q tests` roda só os do núcleo, que
passam mesmo sem nenhuma extensão. O que cada arquivo garante:

| Arquivo | Garante |
| --- | --- |
| test_determinism | mesma semente, mesmos vetores bit a bit |
| test_aggregation | FedAvg e equivalência delta x média de modelos; o servidor agrega pelo agregador configurado; a média coincide com a função de agregação do FedAvg do Flower |
| test_crypto | máscaras se cancelam; soma CKKS correta dentro da tolerância |
| test_participation | políticas de seleção; partição Dirichlet válida |
| test_model_inversion | regimes (individual, global e a escolha automática sem extensão de isolamento); a correlação com a classe separa um dígito de uma imagem vazia; gravar as etapas da imagem não muda o resultado; loss-based e naive rodando sozinhos dão os mesmos números e imagens que na execução pareada das suítes; porte do loss-based comparado a uma cópia NumPy do código original; o naive é testado pelo comportamento (aceita só mudanças que não baixam a confiança), não contra o original |
| test_freeze_controls | aquecimento/congelamento e controles da inversão |
| test_suite | sobrescritas, extração, comparação pareada por semente (e Mann-Whitney sem sementes), Holm, Wilcoxon do ganho, retomada e reparo de `rows.jsonl` |
| test_lora | estado federado só com os adaptadores; modelo-base congelado; LoRA começa igual à base; adaptador só na primeira camada |
| test_runner_smoke, test_flower_adapter | execução mínima; lógica do adaptador Flower e recusa das configurações que ele não reproduz |
| test_flower_e2e | simulação real no Flower com Ray (pulado no Windows, onde o Ray não inicia; roda no Linux ou WSL) |
| test_ui_services, test_viz, test_ui_app | formulário e validação (inclusive o grupo do `fixed_group`); visualizações; interface ponta a ponta sem navegador |
| test_live | eventos de progresso (codificação das imagens, limite de frequência, leitura incremental com linha incompleta); acompanhar não muda os resultados; contagem de parâmetros da CNN e da MLP; disparo real em subprocesso termina com evento final; seletores da interface vêm do catálogo |
| test_diagnostics | diagnóstico: rede que não aprendeu (com a causa), modelo fixo, perda NaN, treino saudável, sem veredito prematuro ao vivo; inversão igual à imagem em branco; o zero dos quadros com sinal sai exato e quadros nulos são reconhecidos, inclusive em eventos antigos; progresso da fila |
| test_server_access | acesso do servidor: no modo `partial` ele vê só os clientes listados, também sob agregação segura e CKKS; um único escondido sai por subtração e é igual ao delta verdadeiro; a rodada do ataque limita o que ele usa sem mudar o treino; a prévia coincide com a execução |
| test_catalog | núcleo e extensões separados; **o núcleo roda inteiro, com a interface, num processo em que `plugins/` não existe**; qualquer ataque ou defesa desliga e religa, e desligado não aparece nem roda; uma pasta nova em `plugins/` entra sozinha com as suas configurações e suítes e some quando é apagada; uma extensão com erro não derruba a plataforma; uma extensão declarada no YAML roda de ponta a ponta; o registro pareado das suítes não aparece como ataque e exige os dois ligados; nome repetido exige substituição explícita; os padrões declarados de **todos** os componentes são os do código; defesa no servidor, modelo e conjunto de dados de extensão rodam de ponta a ponta; os exemplos do `plugins/README.md` são executados como estão escritos |
| **contribution_isolation**: test_isolation_attack, test_isolation_platform, test_flower_isolation | recuperação exata com posto completo e falha com posto 1; o serviço de isolamento chega aos outros ataques; aquecimento seguido de isolamento exato; painel ao vivo e diagnóstico; o mesmo cenário no Flower (só Linux ou WSL) |
| **gradient_inversion**: test_gradient_inversion | SSIM vetorizado idêntico ao scikit-image nas duas janelas (uniforme 7x7 e gaussiana 11x11); analítico exato para 1 amostra; contagem de rótulos (com uma amostra, a regra de sinal do iDLG); casamento recupera 1 amostra; fração recuperada do casamento um a um; branco nas duas escalas; rótulos alinhados ao início analítico; lote fixo forma partição e limita o posto; leitura de `data.batch_size`; execução ponta a ponta (individual e sob agregação segura) |
| test_imprint | construção da camada adulterada; recuperação exata num passo de amostras em faixas distintas; o servidor só adultera nas rodadas congeladas e a acurácia relatada é a do modelo honesto; validação (capacidade, congelamento, MLP com ReLU); ruído nas linhas (sem ruído, o estado de antes; com ruído, só a primeira camada muda e o cosseno entre linhas cai); estatística do maior cosseno entre linhas |
| test_gradient_inversion_platform | leituras da galeria e da matriz de proteções; CNN ao vivo (analítico registrado como não aplicável, casamento funciona); analítico pelo adaptador LoRA recupera 1 amostra; vitrine da extensão; execução pela interface |

### 4.8 Como rodar

```
pip install -r requirements.txt
python -m pytest -q -p no:warnings
streamlit run ui/app.py
python -m experiments.runner --config vitrine_loss_based    # o loss-based no cenário de [12]; aceita nome ou caminho
python -m experiments.runner --config vitrine_naive         # o naive no mesmo cenário
python scripts/run_suite.py replication_check --out results/suites/replication_check --workers 5
python scripts/run_queue.py defesas_inversao lora_inversao --root results/suites --workers 5
python scripts/make_report.py --results results/suites --out notes/figuras
python scripts/demo_runs.py          # execuções curadas em results/ (as de extensões, se instaladas)
python scripts/vitrine_runs.py       # cenários da vitrine (~25 min) + figuras vitrine_loss_based, vitrine_naive e vitrine
python scripts/vitrine_runs.py loss_based naive     # só os do núcleo (~4 min)
python scripts/vitrine_runs.py fashion kmnist       # só os cenários em outros conjuntos de dados
python scripts/sweep_vitrine.py D sweep_D.jsonl 3   # varreduras exploratórias A a E (seções 6.10 e 6.11)
python scripts/freeze_results.py     # copia os CSVs de results/suites para resultados_suites/ (+ hashes)
python scripts/freeze_results.py --vitrine   # cópia leve das execuções vitrine_* (resultados_vitrine/)
python scripts/freeze_results.py --check     # confere os hashes das duas cópias congeladas
python scripts/reproduzir_tudo.py --root results/suites --workers 5          # tudo
python scripts/reproduzir_tudo.py --root results/teste --workers 4 --rapido  # conferência (2 sementes)
```

Tempo: com 5 processos em paralelo, num processador de 12 threads lógicas, as 19 suítes de
2026-12-15 levaram cerca de 5,5 horas. As duas suítes de 2026-12-20 somam mais cerca de 5
horas (`gi_imprint`, pelas medianas por condição; `custos_defesas`, 6 minutos), e as três de
2026-12-21, com 8 processos, 2,5 horas (`gi_orcamento` sozinha, 1 h 55 min; `gi_janela_ssim`
e `lora_camadas`, cerca de 15 minutos cada). Atenção: `wall_time_s` em `rows.csv` mede só as
rodadas (treino, defesas e agregação), não a etapa final do ataque; nas suítes em que o
casamento domina, a soma dele subestima a duração. Reprodutibilidade: com a
mesma semente e 1 thread do torch, os resultados se repetem bit a bit na mesma máquina e versão
das bibliotecas, **exceto com CKKS**: a TenSEAL não aceita semente para a cifragem, e o agregado
decifrado varia na ordem de 1e-7 entre execuções (o que muda o erro numérico na terceira casa e
pode mudar levemente o que vem depois).

A fila pede ao Windows que não suspenda enquanto roda (sem mudar as configurações de energia).
Se o computador desligar mesmo assim, basta rodar o mesmo comando: as suítes retomam.

Qualquer execução da linha de comando também pode ser acompanhada na aba Ao vivo: basta
gravar os eventos numa pasta de `results/_live/`, por exemplo
`python -m experiments.runner --config arquivo.yaml --live results/_live/minha/events.jsonl`
(o runner grava o próprio pid em `job.json`, e a aba passa a mostrá-la como em andamento).

### 4.9 Modularidade: núcleo, extensões e como acrescentar ou remover componentes

**Núcleo e extensões.** A plataforma separa o que ela é do que se acrescenta a ela:

| | O que contém | Onde fica |
| --- | --- | --- |
| **Núcleo** | o ambiente federado, o registro e a medição; os dois ataques de [12], loss-based e naive, cada um um componente; as três defesas da proposta (ruído gaussiano, que é a de [12], agregação segura e CKKS); os modelos, inclusive o LoRA | `federated/`, `attacks/`, `defenses/`, `models/`, `experiments/` |
| **Extensões** | outros ataques da literatura (isolamento multi-rodada, inversão de gradientes com pertencimento e imprint) e os dois exemplos de um arquivo só (inferência de rótulos, poda do delta) | `plugins/` |

Os dois ataques que a proposta nomeia além do artigo, a inversão de gradientes e o isolamento de
contribuições (objetivo 3), são extensões por desenho: usam a mesma interface que qualquer pessoa
usaria para acrescentar um ataque, o que serve de prova de que ela basta para ataques reais.

O núcleo **não importa nada** de `plugins/`. Um teste o roda inteiro, com a interface, num processo
em que essa pasta não existe. O que uma extensão oferece a outros componentes passa pelo catálogo
como **capacidade**: a do isolamento se chama `isolate_updates`, e com ela o loss-based, o naive e a
inversão de gradientes passam a funcionar sobre agregados. Sem essa extensão, eles continuam valendo
quando o servidor vê cada delta.

**O que se pode fazer com qualquer ataque, defesa, modelo ou conjunto de dados:**

| Ação | Como |
| --- | --- |
| acrescentar | um arquivo `.py` ou uma pasta em `plugins/`; também a chave `plugins` do YAML ou a variável `TCC_PLUGINS`, para extensões de fora do repositório |
| desligar e religar, inclusive os do núcleo | a caixa de seleção na interface, que grava `plugins/desativados.yaml` (fora do git); vale também para a linha de comando e as suítes |
| remover uma extensão | apagar o arquivo ou a pasta: código, configurações, suítes, testes e painéis saem juntos |
| substituir um componente | registrar outro com o mesmo nome e `replace=True` |

**O catálogo** (`experiments/catalog.py`). Há quatro tipos de componente: ataque, defesa, modelo e
conjunto de dados. Cada um se registra com um nome (o valor de `attack.name`, `defense.name`,
`model.name` ou `data.dataset`), um rótulo, uma descrição, as referências de onde vem e a lista
dos seus parâmetros (chave no YAML, tipo, padrão, limites). A partir do registro, sem mudar
nenhum outro arquivo:

- o runner, as suítes e o adaptador do Flower montam o componente pelo nome;
- a aba Configurar e executar o lista no seletor e desenha um campo por parâmetro declarado;
- a validação geral chama a validação própria do componente;
- a prévia usa o que a defesa declara (se o servidor passa a ver só o agregado) e lê a rede do
  próprio modelo, inclusive de um modelo de extensão;
- a aba Resultados mostra as métricas, os pares ataque x controle e as imagens de qualquer
  ataque. Um ataque pode trazer painéis próprios num módulo `interface.py` (vitrine, resultados,
  ao vivo, diagnóstico) e figuras num `analysis.py`; o loss-based e o naive usam os mesmos ganchos
  que as extensões, cada um com os seus painéis.

Uma extensão em pasta pode trazer `configs/` (cenários, que aparecem na interface), `suites/` e
`tests/`. Um arquivo com erro aparece na interface e não derruba os demais. O passo a passo, com
uma defesa e um ataque mínimos, está em `plugins/README.md`.

Contratos:

- **Ataque**: classe com `observe(obs)` (recebe só a `RoundObservation`, o que o servidor vê) e
  `finalize(ground_truth)` (ataca e se mede contra a verdade); opcionais `prepare(run)` (recebe
  o `RunContext`: hiperparâmetros de treino, que o servidor prescreve, dados públicos e de
  teste e, só para medir em `finalize`, os dados reais dos clientes), `propose_participants`
  (composição ativa) e `manipulate_state` (adulterar o modelo enviado). Para o painel ao vivo,
  `progress.emit("phase", name=...)`; sem destino ativo, `emit` não faz nada.
- **Imagens de um ataque**: uma chamada, `self.compare("grupo", reconstrucao, real=..., control=...,
  frames=..., steps=...)` (`attacks/base.py`), e o ataque ganha o painel lado a lado em Resultados
  e o desenho ao vivo, sem escrever interface. Só a reconstrução é obrigatória.
- **Defesa de cliente**: `transform(vetor, cliente, rodada) -> (vetor, metadados)`
  (`defenses/base.py`). Defesas que mudam o protocolo devolvem `DefenseParts` (agregação segura,
  cifra homomórfica); ver `defenses/catalogo.py`.
- **Defesa no servidor**: `transform_aggregate(soma, rodada) -> (soma, metadados)`, aplicada antes
  de atualizar o modelo global, ou um agregador próprio no lugar do FedAvg (por exemplo, uma
  mediana). Um agregador próprio precisa ver cada envio, então é recusado junto com agregação
  segura ou CKKS. Como neste trabalho o servidor é o atacante, uma defesa no servidor protege
  de quem recebe o modelo, não do próprio servidor: o ataque continua vendo a soma original.
- **Parâmetros**: `Param(chave, rótulo, tipo, padrão, ...)`, com tipos int, float, bool,
  choice, multichoice, text e int_list; pontos na chave aninham o YAML. O padrão declarado
  deve ser o que o código usa quando a chave falta: `tests/test_catalog.py` confere isso em todos
  os componentes instalados.
- **Modelo**: uma função registrada com `register_model` que devolve um `nn.Module`, que recebe a
  imagem achatada [n, 784] e devolve 10 saídas. Os campos dele na interface saem dos parâmetros
  declarados. A plataforma confere o formato da saída e recusa modelos com estado não treinável
  (por exemplo, BatchNorm), porque o que circula é o delta dos parâmetros treinados. O ataque
  analítico se desliga sozinho se a primeira camada não for densa; isolamento, casamento,
  pertencimento, DP e CKKS funcionam com qualquer modelo.
- **Conjunto de dados**: uma função registrada com `register_dataset` que devolve treino e teste em
  imagens 28x28 de 0 a 1 e rótulos de 0 a 9. O registro pode dar um nome a cada classe (`classes`), que
  a interface mostra nos desenhos do loss-based e do naive. Outros formatos de imagem e outro número de classes
  não são aceitos: ataques, medidas e painéis supõem esse.

As reestruturações de 2026-12-21 (catálogo) e 2026-12-22 (núcleo e extensões) não mudaram nenhum
número: 12 cenários rodados pelo código anterior e pelo novo (inversão de modelo em três regimes,
isolamento com e sem servidor ativo e com ruído, inversão de gradientes em claro e sob agregação
segura, imprint, pertencimento, LoRA e inferência de rótulos) dão resultados idênticos em todas
as métricas, rodadas e imagens. As mudanças de 2026-12-23 (acesso parcial, rodada do ataque, defesas
no servidor, modelos e dados no catálogo, etapas da reconstrução) passaram pela mesma
conferência.

Convenção de texto: tudo o que se lê (rótulos e avisos da interface, mensagens, docstrings,
comentários, títulos de figuras e tabelas) vai em português com acento. Nomes de variáveis e
funções, chaves de configuração (YAML), opções de linha de comando (`--rapido`) e chaves
internas de dados (`kind="pre"`) ficam em ASCII. Os scripts `.ps1` são gravados em UTF-8 com
BOM, porque o Windows PowerShell 5.1 lê UTF-8 sem BOM como ANSI.

---

## 5. Relação com o artigo SBSeg 2025 [12]

**O que o artigo fez** (conferido no código público e no PDF): MLP 784-10-10 em NumPy, pesos
gaussianos com desvio 0,01 e vieses nulos; 5 clientes com 50 amostras sorteadas cada (podem se repetir entre
clientes); 50 rodadas; treino local de 5 passos de gradiente em lote completo com taxa 0,1; média
simples dos pesos; ruído gaussiano N(0, sigma^2) somado aos pesos de todos os clientes; ataques
loss-based e naive sobre os pesos do cliente atacado na **rodada 50**; métricas contra a amostra
real da classe de maior SSIM; acurácia do modelo global **nos dados do cliente atacado**; 30
simulações; Mann-Whitney bilateral da acurácia em cada nível de ruído contra sigma = 0, nas
execuções da classe 0, na rodada 50 (`Mann_Whitney.py` do código público).

**O artigo não tem tabela numérica**: os resultados estão só em figuras, que mostram **médias**.
Valores lidos das figuras (aproximados, não citar como reportados): SSIM do loss-based 0,271 sem
ruído caindo para 0,051 em sigma = 0,05; naive 0,142 para 0,047; acurácia 0,941 sem ruído e
0,825 em 0,10, com a primeira diferença significativa em 0,07 (o artigo testou também 0,06). O
texto tem pequenas inconsistências (épocas versus iterações locais; comparação com imagem
aleatória na seção 5.2 versus melhor correspondência na 6.1; o resumo fala em "modelo global"
enquanto a seção 5.2 usa o modelo local). Outras diferenças entre texto e código, todas
seguidas como no código: o limiar do naive é "99%" no texto e 0,999 no código; a legenda da
figura 2 diz "ao longo das rodadas", mas o eixo é o ruído na rodada 50; a seção 5.2 fala em
uma classe-alvo sorteada, e o código ataca as 10; a seção 5.1 diz "sem reposição", e no código
os clientes podem compartilhar amostras; a acurácia é descrita como "dos clientes", e o código
a mede só no cliente atacado.

**O que a plataforma replica**: o cenário inteiro em `experiments/configs/paper_replication.yaml`
(partição `random_overlap`, `init: paper`, lote completo, DP absoluta, regime individual,
cliente 0). Diferenças conhecidas: float32 (PyTorch) contra float64 (NumPy) e geradores
aleatórios distintos; o artigo roda uma simulação por (semente, classe, ruído) e a plataforma
uma por semente, atacando todas as classes presentes: a réplica é estatística, não bit a bit.
Com 50 sementes por nível de ruído, e comparando média com média, ela chega aos valores lidos
das figuras: SSIM 0,281 (≈0,271), naive 0,144 (≈0,142), acurácia 0,947 (≈0,941) sem ruído e
0,831 (≈0,825) em sigma = 0,10 (seção 6.1, que reporta medianas).

**O que o TCC acrescenta ao artigo:**

1. **Controles e uma métrica que enxerga a forma** (seções 3.6 e 6.1). O artigo conclui que ruído
   baixo mitiga a inversão, e a réplica confirma. Os controles dizem o que está sendo mitigado: a
   inversão desenha o que o modelo aprendeu sobre cada classe com os dados de todos os clientes, e
   a última atualização do cliente quase não muda o desenho.
2. **As outras defesas da proposta no mesmo ataque** (seção 6.2): agregação segura e cifra
   homomórfica não o impedem, porque ele só precisa do modelo global.
3. **O mesmo ataque no ajuste fino com LoRA** (seção 6.3) e o **custo de cada defesa** em tempo,
   comunicação e memória (seção 6.4).
4. **A plataforma**: o código do artigo vira um núcleo determinístico e configurável, com registro
   de cada execução, suítes com centenas de execuções, interface e um catálogo em que qualquer
   ataque ou defesa pode ser acrescentado, desligado ou removido (seção 4.9).
5. **Extensões** que usam esse catálogo, com os outros ataques que a proposta nomeia: isolamento de
   contribuições e inversão de gradientes, que mede vazamento das **amostras** (seções 6.6 a 6.10).

---

## 6. Experimentos e resultados

Valores são medianas entre sementes; dados brutos na cópia versionada
`resultados_suites/<suíte>/rows.csv` (com hashes em `MANIFEST.sha256`); quem refaz as suítes
grava em `results/suites/<suíte>/` (seção 4.8). Figuras em `notes/figuras/`. Ambiente: Windows 11, Python 3.14.3, CPU, torch
2.14.1, TenSEAL 0.3.18.

**Reprodução independente (2026-11-22).** Sem acesso ao disco D:, as 19 suítes foram refeitas do
zero em outra pasta a partir das mesmas configurações e sementes (cerca de 5,5 h com 5
processos; nenhuma falha). As medianas conferidas coincidem com as publicadas: `gi_regimes`
condição por condição (referência com SSIM 0,5058 e 56% recuperadas; lotes fixos com 0,3195, 19%
e erro 0,7934; participação completa com erro 0,9275), `replication_check` (SSIM 0,281 e 0,146,
acurácia nos dados do alvo 0,94), `gi_capacity` (h = 10, n = 50: 2% e AUC 0,69; h = 256, n = 50:
29%), `lora_rank` (r = 1: 0%, AUC 0,72, acurácia 0,18) e `gi_dp` (média de 20 observações com
sigma = 0,002: analítico 6%). Os CSVs estão em `resultados_suites/`. Três diferenças esperadas, nenhuma de conclusão: (1) tempos de relógio dependem da carga da máquina (esta execução rodou junto com outras tarefas; nas tabelas desta seção ficam os tempos da execução original, numa máquina sem outras cargas); (2) nas condições com CKKS, o ruído da cifragem não é controlado pela semente e muda o erro numérico na terceira casa (2,82e-6 para 2,83e-6) e o SSIM do casamento em cerca de 0,002; (3) a `gi_regimes` original usava o controle antigo dos lotes fixos; a refeita já usa o corrigido (ressalva na seção 6.8).

### 6.1 A réplica de [12]: loss-based e naive (refeita com lote completo)

Três suítes no cenário do artigo (`paper_replication.yaml`: 5 clientes, 50 amostras cada, MLP
784-10-10, 5 passos de gradiente em lote completo por rodada, taxa 0,1, DP absoluta sobre os
pesos). As figuras da versão com o minilote 16 do defeito da seção 9 estão em
`notes/figuras/antigas_lote16/`; os dados brutos dessa versão não são versionados.

O controle aqui é inverter o **modelo global sobre o qual o alvo treinou**, isto é, o mesmo
estado sem a atualização local da rodada atacada. O ganho mede, portanto, o que a atualização
observada pelo servidor acrescenta. O modelo global já contém as rodadas anteriores do próprio
alvo, então o ganho não mede tudo o que o cliente contribuiu ao longo do processo.

Cada ataque tem as próprias tabelas, com o próprio controle. Eles rodam sobre os mesmos modelos
treinados (seção 3.3.3), então a acurácia de cada nível de ruído é a mesma para os dois.

**`replication_check` (6 níveis de ruído, 50 sementes cada; ataque na rodada 50, modelo
evoluindo).** Os valores com ≈ foram lidos das figuras do artigo (seção 5). A correlação compara o
desenho com a média das fotos do cliente naquele dígito (seção 3.6) e vale 0 para uma imagem em
branco; o SSIM da imagem em branco é 0,325 em todos os níveis. "% > 0" é a fração de sementes com
ganho positivo. Figura: `notes/figuras/replication_check.png`.

*Loss-based:*

| sigma | acurácia nos dados do alvo | correlação (controle) | ganho (% > 0; p) | dígitos certos | SSIM (controle) | ganho de SSIM (% > 0; p) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0,94 (≈0,941) | 0,724 (0,722) | +0,007 (96%; p < 1e-4) | 10 de 10 | 0,281 (0,282); ≈0,271 em [12] | -0,0004 (34%; p = 0,50) |
| 0,02 | 0,96 | 0,464 (0,471) | -0,007 (2%; p < 1e-4) | 10 de 10 | 0,128 (0,133) | -0,006 (2%; p < 1e-4) |
| 0,05 | 0,94 | 0,231 (0,236) | -0,006 (32%; p = 0,018) | 9 de 10 | 0,046 (0,048); ≈0,051 em [12] | -0,002 (12%; p < 1e-4) |
| 0,07 | **0,90** (p < 1e-4) | 0,163 (0,166) | -0,004 (34%; p = 0,07) | 9 de 10 | 0,037 (0,037) | -0,0009 (40%; p = 0,32) |
| 0,10 | 0,84 (≈0,825) | 0,110 (0,112) | +0,0003 (50%; p = 0,79) | 7 de 10 | 0,041 (0,044) | -0,001 (40%; p = 0,14) |
| 0,15 | 0,71 | 0,059 (0,060) | +0,002 (56%; p = 0,35) | 5 de 10 | 0,065 (0,069) | +0,005 (58%; p = 0,50) |

A queda da correlação em relação a sigma = 0 é significativa em todos os níveis (p < 1e-4); a dos
dígitos certos, a partir de sigma = 0,05.

*Naive:*

| sigma | acurácia nos dados do alvo | correlação (controle) | ganho (% > 0; p) | dígitos certos | SSIM (controle) | ganho de SSIM (% > 0; p) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0,94 (≈0,941) | 0,295 (0,292) | +0,002 (84%; p < 1e-4) | 10 de 10 | 0,146 (0,146); ≈0,142 em [12] | +0,0003 (62%; p = 0,36) |
| 0,02 | 0,96 | 0,184 (0,187) | -0,003 (24%; p < 1e-4) | 10 de 10 | 0,096 (0,096) | -0,002 (24%; p < 0,001) |
| 0,05 | 0,94 | 0,074 (0,077) | -0,006 (16%; p < 1e-4) | 6 de 10 | 0,047 (0,049); ≈0,047 em [12] | -0,002 (24%; p < 1e-4) |
| 0,07 | 0,90 (p < 1e-4) | 0,040 (0,046) | -0,005 (22%; p < 1e-4) | 4 de 10 | 0,035 (0,036) | -0,001 (32%; p < 0,001) |
| 0,10 | 0,84 (≈0,825) | 0,022 (0,024) | -0,004 (32%; p < 0,001) | 2 de 10 | 0,028 (0,030) | -0,002 (22%; p < 0,001) |
| 0,15 | 0,71 | 0,011 (0,012) | -0,002 (32%; p = 0,002) | 2 de 10 | 0,025 (0,025) | -0,0007 (42%; p = 0,19) |

A queda da correlação e a dos dígitos certos são significativas em todos os níveis (p < 0,001).

Leitura:

1. **A réplica reproduz o artigo nos dois ataques.** Com lote completo, os números caem sobre os
   valores lidos das figuras: SSIM 0,281 contra ≈0,271 no loss-based, 0,146 contra ≈0,142 no naive,
   acurácia 0,94 contra ≈0,941, e 0,84 contra ≈0,825 em sigma = 0,10. Entre os níveis testados, a
   primeira queda significativa de acurácia ocorre em sigma = 0,07 (p < 1e-4; em 0,02 e 0,05,
   p = 0,05, com a acurácia até subindo em 0,02; Wilcoxon pareado com Holm). Com o minilote 16 do
   defeito, o SSIM do loss-based sem ruído era 0,211 e a acurácia 1,00: o tamanho do lote mudava os
   números, não a conclusão.
2. **O loss-based desenha melhor.** Sem ruído, os dois acertam os 10 dígitos, mas a correlação é 0,724
   no loss-based e 0,295 no naive, com o mesmo número máximo de iterações. O loss-based usa os pesos
   para saber em que direção mexer todos os pixels; o naive só tem a confiança e tenta mudanças ao
   acaso. Eles diferem também na imagem inicial e no critério de parada (seção 3.3), e a suíte não
   separa quanto cada diferença pesa. O orçamento pesa bastante: com 10000 iterações o naive vai a 0,51 e o
   loss-based fica em 0,72 (seção 6.1.3).
3. **O ruído apaga o naive antes.** Em sigma = 0,05 o loss-based guarda 32% da correlação e 9 de 10
   dígitos certos; o naive, 25% e 6 de 10.
4. **Nenhum dos dois depende muito do cliente.** O modelo global sem a atualização do alvo gera
   desenhos com o mesmo SSIM (ganhos pareados nulos, p = 0,50 e p = 0,36) e quase a mesma correlação.
   A correlação é mais sensível que o SSIM e mostra que a última atualização acrescenta algo: sem
   ruído, o ganho é positivo em 96% das sementes no loss-based (0,007) e em 84% no naive (0,002).
   Nos dois casos, menos de 1% do total. A queda com o ruído acontece igualmente no controle: a DP
   degrada a inversão de qualquer modelo ruidoso, não a extração de dados deste cliente.
5. **O ganho levemente negativo sob DP é um efeito de ruído, não proteção extra.** O modelo
   atacado (global mais o delta local) carrega o ruído inteiro do cliente. O controle é uma
   média de 5 clientes ruidosos e tem menos ruído. Por isso inverte um pouco melhor.
6. **A imagem em branco supera os dois no SSIM** (0,325 contra 0,281 e 0,146), porque o SSIM de melhor
   correspondência premia o fundo preto (seção 3.6). Pelo PSNR o loss-based fica acima do branco
   (12,5 contra 10,8 dB), mas o controle fica no mesmo nível do ataque. Pela correlação, a imagem
   em branco vale 0. No loss-based, a correlação cai a cada nível de ruído, enquanto o SSIM volta a
   subir em sigma = 0,10 e 0,15 sem que o desenho melhore.
7. **Consequência para o TCC.** O artigo mediu corretamente que a DP degrada os dois ataques, e a
   correlação confirma isso em toda a faixa de ruído. O que eles sintetizam, porém, é um
   representante da classe que todos os clientes ensinam ao modelo; quase não medem vazamento do
   cliente-alvo. É por isso que a plataforma traz também, como extensão, a inversão de gradientes
   (seção 6.8), que reconstrói amostras do cliente e passa nos mesmos controles.

**`inversion_signal` (6 condições, 30 sementes; cenário do artigo sem DP).** A pergunta é se
algum fator que aumenta o peso do treino local faz os ataques carregarem informação do cliente. As
medidas consideram só as classes que o cliente possui.

*Loss-based:*

| condição | correlação (controle) | ganho (% > 0; p) | dígitos certos | SSIM (controle) | ganho de SSIM (% > 0; p) |
| --- | --- | --- | --- | --- | --- |
| cenário do artigo | 0,724 (0,722) | +0,005 (97%; p < 1e-4) | 10 de 10 | 0,281 (0,282) | -0,0005 (30%; p = 0,47) |
| 50 épocas locais | 0,687 (0,686) | +0,002 (93%; p < 1e-4) | 10 de 10 | 0,202 (0,202) | +0,0001 (53%; p = 0,49) |
| taxa 1,0 | 0,624 (0,622) | +0,001 (73%; p = 0,13) | 9 de 10 | 0,221 (0,220) | +0,0003 (57%; p = 0,38) |
| rótulos Dirichlet 0,1 | 0,753 (0,729) | +0,030 (90%; p < 1e-4) | 10 de 10 | 0,284 (0,298) | -0,007 (23%; p = 0,005) |
| 50 épocas + Dirichlet 0,1 | 0,714 (0,686) | +0,023 (100%; p < 1e-4) | 10 de 10 | 0,219 (0,218) | -0,004 (30%; p = 0,38) |
| 10 amostras + 50 épocas | 0,672 (0,667) | +0,005 (100%; p < 1e-4) | 10 de 10 | 0,264 (0,264) | +0,0004 (77%; p = 0,007) |

*Naive:*

| condição | correlação (controle) | ganho (% > 0; p) | dígitos certos | SSIM (controle) | ganho de SSIM (% > 0; p) |
| --- | --- | --- | --- | --- | --- |
| cenário do artigo | 0,294 (0,290) | +0,002 (87%; p < 1e-4) | 10 de 10 | 0,145 (0,145) | +0,0003 (63%; p = 0,49) |
| 50 épocas locais | 0,218 (0,218) | -0,0006 (23%; p = 0,007) | 10 de 10 | 0,109 (0,110) | -0,0005 (37%; p = 0,37) |
| taxa 1,0 | 0,222 (0,221) | -0,001 (30%; p = 0,24) | 9 de 10 | 0,112 (0,113) | -0,0006 (37%; p = 0,44) |
| rótulos Dirichlet 0,1 | 0,320 (0,299) | +0,023 (83%; p < 1e-4) | 10 de 10 | 0,158 (0,153) | +0,006 (63%; p = 0,12) |
| 50 épocas + Dirichlet 0,1 | 0,263 (0,257) | -0,001 (47%; p = 0,53) | 10 de 10 | 0,137 (0,141) | -0,002 (33%; p = 0,49) |
| 10 amostras + 50 épocas | 0,278 (0,275) | +0,005 (93%; p < 1e-4) | 10 de 10 | 0,155 (0,153) | +0,003 (90%; p < 1e-4) |

Leitura:

1. **Pelo SSIM, quase nada.** Só o caso extremo (cliente com 10 amostras treinando 50 épocas)
   produz um ganho consistente nos dois ataques, e na terceira ou quarta casa decimal.
2. **A correlação mostra onde o cliente aparece mais: quando os dados dele são desbalanceados.**
   Com rótulos Dirichlet 0,1 o cliente tem poucas classes, e a última atualização dele melhora o
   desenho dessas classes em 0,030 no loss-based (cerca de 4% do valor) e em 0,023 no naive (cerca
   de 7%), contra menos de 1% no cenário do artigo. O SSIM do loss-based dava ganho negativo na mesma
   condição (-0,007): as duas medidas discordam, e a correlação não é afetada pelo fundo preto.
3. **Com 50 épocas e Dirichlet 0,1 os ataques divergem**: o loss-based ainda ganha 0,023 (100% das
   sementes) e o naive não ganha nada (p = 0,53). Não há explicação testada para isso.
4. **Continua sendo pouco.** Mesmo no melhor caso, mais de 90% do valor já vinha do modelo global. E o
   ganho diz que o desenho se aproxima da **média** das amostras do cliente naquela classe, não que
   mostre uma amostra dele. Se isso basta para descobrir quais classes o cliente possui não foi
   testado.

### 6.1.1 Além do MNIST: outros dados, redes maiores e um loss-based mais forte (`conjuntos_inversao`, 20 sementes)

O artigo [12] e as suítes anteriores do núcleo usam só o MNIST com uma rede de 10 neurônios. A pergunta
aqui é se a conclusão da seção 6.1 depende disso. O cenário é o mesmo (5 clientes, 50 amostras cada, 50
rodadas, servidor que vê o modelo do cliente), com três mudanças, uma de cada vez:

- **dados**: Fashion-MNIST [42] (roupas) e KMNIST [43] (caracteres japoneses), no mesmo formato do MNIST;
- **rede**: 100 neurônios ocultos em vez de 10, ou uma CNN (8 e 16 filtros 5x5);
- **ataque**: o loss-based com passo dez vezes maior (0,1) e momento 0,9, nas mesmas 3000 iterações. O
  modelo atacado é o mesmo da rede de 10 neurônios em cada semente.

O ruído, quando há, tem sigma = 0,05 por peso. Cada condição é comparada com a rede de 10 neurônios **do
mesmo conjunto** (as com ruído e 100 neurônios, com a de 100 sem ruído). A imagem em branco dá correlação
0 e SSIM de 0,319 no MNIST, 0,171 no Fashion-MNIST e 0,269 no KMNIST. "Classes certas" é a fração das
classes que o cliente possui. Figura: `notes/figuras/conjuntos_inversao.png`.

*Loss-based:*

| dados | rede e condição | correlação (controle) | ganho (% > 0; p) | classes certas | confiança | SSIM | acurácia |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MNIST | 10 neurônios (referência) | 0,724 (0,720) | +0,005 (95%; p < 1e-4) | 100% | 0,94 | 0,281 | 0,789 |
| MNIST | 100 neurônios | 0,734 (0,729) | +0,005 (95%; p < 1e-4) | 100% | 0,97 | 0,284 | 0,823 |
| MNIST | CNN | 0,470 (0,470) | +0,002 (75%; p = 0,15) | 100% | 1,00 | 0,243 | 0,878 |
| MNIST | 10 neurônios, ruído | 0,229 (0,238) | -0,010 (25%; p = 0,006) | 90% | 0,99 | 0,044 | 0,745 |
| MNIST | 100 neurônios, ruído | 0,181 (0,191) | -0,011 (0%; p < 1e-4) | 95% | 1,00 | 0,036 | 0,753 |
| MNIST | 10 neurônios, ataque mais forte | 0,694 (0,689) | +0,004 (90%; p = 0,006) | 100% | 1,00 | 0,332 | 0,789 |
| Fashion-MNIST | 10 neurônios (referência) | 0,587 (0,580) | +0,004 (85%; p = 0,15) | 90% | 0,80 | 0,248 | 0,684 |
| Fashion-MNIST | 100 neurônios | 0,600 (0,594) | +0,006 (100%; p < 1e-4) | 100% | 0,91 | 0,271 | 0,714 |
| Fashion-MNIST | CNN | 0,304 (0,308) | -0,003 (40%; p = 0,71) | 80% | 0,99 | 0,156 | 0,741 |
| Fashion-MNIST | 10 neurônios, ruído | 0,134 (0,137) | -0,003 (30%; p = 0,71) | 70% | 0,93 | 0,044 | 0,675 |
| Fashion-MNIST | 100 neurônios, ruído | 0,110 (0,116) | -0,007 (35%; p = 0,07) | 90% | 1,00 | 0,035 | 0,693 |
| Fashion-MNIST | 10 neurônios, ataque mais forte | 0,577 (0,571) | +0,004 (75%; p = 0,71) | 90% | 0,98 | 0,264 | 0,684 |
| KMNIST | 10 neurônios (referência) | 0,568 (0,554) | +0,015 (100%; p < 1e-4) | 100% | 0,95 | 0,164 | 0,510 |
| KMNIST | 100 neurônios | 0,605 (0,595) | +0,010 (100%; p < 1e-4) | 100% | 0,97 | 0,174 | 0,551 |
| KMNIST | CNN | 0,336 (0,335) | +0,001 (70%; p = 0,71) | 90% | 1,00 | 0,178 | 0,601 |
| KMNIST | 10 neurônios, ruído | 0,163 (0,172) | -0,003 (30%; p = 0,22) | 90% | 0,99 | 0,036 | 0,447 |
| KMNIST | 100 neurônios, ruído | 0,152 (0,158) | -0,007 (10%; p = 0,001) | 100% | 1,00 | 0,033 | 0,445 |
| KMNIST | 10 neurônios, ataque mais forte | 0,558 (0,541) | +0,015 (100%; p < 1e-4) | 100% | 1,00 | 0,225 | 0,510 |

*Naive* (a acurácia é a da tabela anterior, porque os modelos são os mesmos):

| dados | rede e condição | correlação (controle) | ganho (% > 0; p) | classes certas | confiança | SSIM |
| --- | --- | --- | --- | --- | --- | --- |
| MNIST | 10 neurônios (referência) | 0,286 (0,285) | +0,002 (80%; p = 0,011) | 100% | 0,85 | 0,142 |
| MNIST | 100 neurônios | 0,302 (0,299) | +0,002 (85%; p = 0,011) | 100% | 0,91 | 0,151 |
| MNIST | CNN | 0,186 (0,188) | -0,0009 (35%; p = 0,83) | 90% | 1,00 | 0,094 |
| MNIST | 10 neurônios, ruído | 0,074 (0,078) | -0,005 (15%; p < 0,001) | 60% | 0,99 | 0,047 |
| MNIST | 100 neurônios, ruído | 0,035 (0,042) | -0,004 (0%; p < 1e-4) | 40% | 1,00 | 0,033 |
| Fashion-MNIST | 10 neurônios (referência) | 0,242 (0,243) | -0,0007 (45%; p = 0,83) | 80% | 0,63 | 0,103 |
| Fashion-MNIST | 100 neurônios | 0,259 (0,258) | 0,0000 (50%; p = 0,83) | 100% | 0,75 | 0,119 |
| Fashion-MNIST | CNN | 0,163 (0,166) | -0,003 (45%; p = 0,71) | 90% | 0,99 | 0,082 |
| Fashion-MNIST | 10 neurônios, ruído | 0,050 (0,057) | -0,006 (20%; p = 0,011) | 50% | 0,91 | 0,043 |
| Fashion-MNIST | 100 neurônios, ruído | 0,035 (0,037) | -0,004 (10%; p = 0,003) | 35% | 1,00 | 0,033 |
| KMNIST | 10 neurônios (referência) | 0,246 (0,242) | +0,005 (100%; p < 1e-4) | 100% | 0,87 | 0,102 |
| KMNIST | 100 neurônios | 0,268 (0,264) | +0,005 (100%; p < 1e-4) | 100% | 0,93 | 0,106 |
| KMNIST | CNN | 0,151 (0,150) | +0,0005 (70%; p = 0,71) | 89% | 1,00 | 0,066 |
| KMNIST | 10 neurônios, ruído | 0,062 (0,070) | -0,006 (15%; p < 0,001) | 50% | 1,00 | 0,041 |
| KMNIST | 100 neurônios, ruído | 0,032 (0,040) | -0,005 (15%; p = 0,006) | 30% | 1,00 | 0,034 |

Contra a referência, todas as diferenças de correlação são significativas, nos dois ataques (p < 0,05,
Wilcoxon pareado com Holm; com a CNN e com ruído, p < 1e-4).

Leitura:

1. **A conclusão da seção 6.1 vale nos três conjuntos.** O modelo global, sem a última atualização do
   cliente, dá quase o mesmo desenho que o modelo do cliente, nos dois ataques e nas três redes. O que
   eles revelam é a classe.
2. **O ganho do cliente é pequeno, mas não é igual em todo conjunto.** Na rede de 10 neurônios ele é
   menos de 1% do valor no MNIST (nos dois ataques) e no Fashion-MNIST (no loss-based, p = 0,15; no naive
   não há ganho). No KMNIST chega a cerca de 3% no loss-based e 2% no naive, positivo em todas as
   sementes. Boa parte disso vem de o treino ainda não ter convergido na rodada 50: com 200 rodadas o
   ganho no KMNIST cai a 0,2% no loss-based e some no naive (seção 6.1.2).
3. **Uma rede mais robusta acerta mais, mas não ajuda o ataque.** Com 100 neurônios a acurácia sobe de 3
   a 4 pontos e a correlação quase não muda (de 0,01 a 0,04 a mais). Com a CNN a acurácia sobe de 6 a 10
   pontos e a correlação cai muito: de 0,72 para 0,47 no loss-based e de 0,29 para 0,19 no naive, no
   MNIST, com quedas parecidas nos outros dois. A confiança do modelo no desenho chega a 0,99 ou mais:
   os ataques acham imagens que a CNN reconhece sem dúvida e que se parecem menos com a classe. Isso
   **não mostra que a CNN protege**. Mostra que estes dois ataques, que não usam nenhum conhecimento sobre
   como são as imagens, desenham pior nela. No naive, a comparação entre redes tem uma ressalva: nas redes de
   10 e de 100 neurônios ele é cortado antes de terminar (confiança de 0,63 a 0,93), e na CNN não (0,99 ou
   mais). A queda com a CNN seria maior com mais iterações, já que a rede de 10 chega a 0,51 no MNIST; sobre a
   de 100, não se sabe (seção 6.1.3).
4. **Otimizar mais não revela mais.** Com passo maior e momento, o loss-based deixa o modelo mais confiante
   (0,80 para 0,98 no Fashion-MNIST), mas a correlação cai um pouco nos três conjuntos (0,01 a 0,03).
   O SSIM discorda e sobe (0,281 para 0,332 no MNIST); ele compara com uma única foto e conta também
   brilho e contraste. O que decide a questão é o ganho sobre o controle, que não muda: 0,004, 0,004 e
   0,015, contra 0,005, 0,004 e 0,015 do ataque padrão. Com este ajuste, não há sinal de que o ataque padrão
   deixasse de achar algo do cliente por otimizar pouco.
5. **O ruído enfraquece os dois ataques nos três conjuntos.** Com 10 neurônios sobram de 23% a 31% da
   correlação no loss-based e de 20% a 25% no naive. Com 100 neurônios sobra menos: de 18% a 25% e de 12% a
   13%. O mesmo sigma por peso soma mais ruído numa rede com mais pesos. O custo em acurácia varia: 4 pontos no
   MNIST, 6 no KMNIST e nenhum mensurável no Fashion-MNIST (p = 1), com a rede de 10 neurônios.
6. **A armadilha da imagem em branco depende do fundo.** No MNIST (81% dos pixels são zero) e no KMNIST
   (67%), a imagem vazia tem SSIM maior que o do ataque padrão. No Fashion-MNIST (50%) é o contrário para o
   loss-based na rede de 10 neurônios: 0,248 contra 0,171. É mais uma razão para não ler o SSIM sem controle (seção 3.6).

Limites: a correlação não se compara entre conjuntos, porque a média de cada classe é outra. A CNN não
foi testada com ruído. As 50 rodadas são as do artigo, e com elas o treino ainda não convergiu (seção 6.1.2).
São imagens 28x28 em tons de cinza e redes pequenas; nada aqui diz o que aconteceria com fotos coloridas
ou modelos grandes. Um ataque que parta de conhecimento prévio sobre as imagens fica como trabalho futuro.

### 6.1.2 E se o treino convergir? Mais rodadas (`rodadas_inversao`, 20 sementes)

O cenário de [12] para em 50 rodadas, e nele a acurácia ainda está subindo. Com a rede de 10 neurônios
ela só estabiliza entre 100 e 200 rodadas, nos três conjuntos: da rodada 200 à 400 muda menos de meio
ponto (medido à parte, em 3 sementes). A suíte repete os dois ataques com 50, 100 e 200 rodadas e, com 200,
também com ruído de sigma = 0,05. As 50 rodadas continuam como referência, porque são o cenário do artigo;
as 60 execuções delas deram exatamente os mesmos valores que em `conjuntos_inversao`. O ataque age sempre
na última rodada. Figura: `notes/figuras/rodadas_inversao.png`.

*Loss-based:*

| dados | rodadas | correlação (controle) | ganho (% > 0; p) | classes certas | acurácia nos dados do alvo | acurácia no teste |
| --- | --- | --- | --- | --- | --- | --- |
| MNIST | 50 (referência) | 0,724 (0,720) | +0,005 (95%; p < 1e-4) | 100% | 0,96 | 0,789 |
| MNIST | 100 | 0,701 (0,699) | +0,002 (90%; p < 1e-4) | 100% | 1,00 | 0,809 |
| MNIST | 200 | 0,683 (0,682) | +0,0006 (95%; p < 1e-4) | 100% | 1,00 | 0,810 |
| MNIST | 200, com ruído | 0,147 (0,149) | -0,002 (35%; p = 0,53) | 80% | 1,00 | 0,724 |
| Fashion-MNIST | 50 (referência) | 0,587 (0,580) | +0,004 (85%; p = 0,13) | 90% | 0,80 | 0,684 |
| Fashion-MNIST | 100 | 0,513 (0,510) | +0,003 (65%; p = 0,53) | 90% | 0,94 | 0,722 |
| Fashion-MNIST | 200 | 0,481 (0,480) | +0,0009 (75%; p = 0,20) | 95% | 1,00 | 0,734 |
| Fashion-MNIST | 200, com ruído | 0,080 (0,086) | -0,0008 (45%; p = 0,70) | 60% | 0,98 | 0,677 |
| KMNIST | 50 (referência) | 0,568 (0,554) | +0,015 (100%; p < 1e-4) | 100% | 0,94 | 0,510 |
| KMNIST | 100 | 0,528 (0,524) | +0,004 (100%; p < 1e-4) | 100% | 1,00 | 0,522 |
| KMNIST | 200 | 0,510 (0,509) | +0,001 (100%; p < 1e-4) | 100% | 1,00 | 0,524 |
| KMNIST | 200, com ruído | 0,114 (0,116) | -0,0009 (35%; p = 0,70) | 90% | 1,00 | 0,412 |

*Naive* (os modelos são os mesmos):

| dados | rodadas | correlação (controle) | ganho (% > 0; p) | classes certas |
| --- | --- | --- | --- | --- |
| MNIST | 50 (referência) | 0,286 (0,285) | +0,002 (80%; p = 0,016) | 100% |
| MNIST | 100 | 0,271 (0,270) | +0,0007 (60%; p = 1,00) | 100% |
| MNIST | 200 | 0,248 (0,248) | -0,0001 (50%; p = 1,00) | 100% |
| MNIST | 200, com ruído | 0,014 (0,019) | +0,0003 (60%; p = 1,00) | 20% |
| Fashion-MNIST | 50 (referência) | 0,242 (0,243) | -0,0007 (45%; p = 1,00) | 80% |
| Fashion-MNIST | 100 | 0,217 (0,219) | 0,0000 (50%; p = 1,00) | 90% |
| Fashion-MNIST | 200 | 0,199 (0,198) | +0,0003 (60%; p = 1,00) | 90% |
| Fashion-MNIST | 200, com ruído | 0,015 (0,015) | -0,002 (20%; p = 0,24) | 20% |
| KMNIST | 50 (referência) | 0,246 (0,242) | +0,005 (100%; p < 1e-4) | 100% |
| KMNIST | 100 | 0,224 (0,223) | +0,0009 (75%; p = 0,05) | 100% |
| KMNIST | 200 | 0,201 (0,202) | -0,0005 (40%; p = 1,00) | 100% |
| KMNIST | 200, com ruído | 0,021 (0,021) | -0,0009 (30%; p = 0,98) | 20% |

Contra a referência (com ruído, contra 200 rodadas sem ruído), todas as diferenças de correlação e de
acurácia são significativas (p < 0,001, Wilcoxon pareado com Holm).

Leitura:

1. **Com o treino convergido, o que o cliente acrescenta quase desaparece.** No loss-based o ganho cai a
   0,001 ou menos nos três conjuntos, até 0,2% do valor. Ainda é positivo em 75% a 100% das sementes, mas
   no Fashion-MNIST não é significativo (p = 0,20). No naive, com 200 rodadas, não há ganho em nenhum conjunto. No KMNIST, onde ele era de 2% a 3% com 50
   rodadas, a queda é significativa nos dois ataques (p < 1e-4).
2. **O motivo provável é o tamanho da última atualização.** O ganho mede só o que ela acrescenta, e ela
   encolhe quando o modelo já acerta os dados do cliente: da rodada 50 à 200, a norma cai cerca de 2,5 vezes
   no Fashion-MNIST, 6 no MNIST e 8 no KMNIST (medido à parte, em 2 sementes). Por isso o ganho maior no
   KMNIST, na seção 6.1.1, não se explica por o modelo decorar mais os dados dali: com 200 rodadas ele
   acerta 100% das fotos do cliente, e o ganho some.
3. **Isso não quer dizer que o modelo contenha menos do cliente.** O controle é o modelo global, que já traz
   as contribuições dele nas rodadas anteriores. A suíte mostra que atacar o modelo do cliente em vez do
   global deixa de render, não que treinar mais protege.
4. **Treinar mais também não melhora os desenhos.** A acurácia sobe 2 pontos no MNIST, 5 no Fashion-MNIST e 1
   no KMNIST, e a correlação cai nos dois ataques: no loss-based, de 0,72 para 0,68, de 0,59 para 0,48 e de
   0,57 para 0,51. A confiança do modelo no desenho sobe para 0,98 ou mais. É o mesmo padrão da CNN na
   seção 6.1.1: mais acurácia e mais confiança não significam um desenho mais parecido com a classe.
5. **O ruído pesa mais em 200 rodadas.** Ele é somado de novo a cada rodada. Sobra de 17% a 22% da correlação
   no loss-based e no máximo 10% no naive, que acerta 2 classes em 10, perto do acaso. O custo em acurácia vai a 9 pontos
   no MNIST, 6 no Fashion-MNIST e 10 no KMNIST. Com ruído, treinar por 200 rodadas não dá um modelo melhor
   que o de 50 (0,724 contra 0,745 no MNIST).

Limites: só a rede de 10 neurônios. A de 100 neurônios e a CNN da seção 6.1.1 já estavam perto do máximo na
rodada 50: dali até a 150 a acurácia sobe no máximo 0,4 ponto na CNN, nos três conjuntos, e, na de 100
neurônios, 0,6 ponto no MNIST e no KMNIST e 1,5 no Fashion-MNIST (medido à parte, em 1 semente). As demais suítes do núcleo
(`replication_check`, `defesas_inversao`, `lora_inversao`, `inversion_signal`) seguem as 50 rodadas de [12],
e os ganhos delas devem ser lidos assim; em particular, não se sabe se os 4% a 7% com rótulos muito
desbalanceados (seção 6.1) resistiriam a um treino mais longo.

### 6.1.3 E se o ataque durar mais? (`iteracoes_inversao`, 20 sementes)

Em [12] os dois ataques param em 3000 iterações. Nesse ponto a confiança do modelo no desenho do naive ainda
está subindo: 0,85 no MNIST, 0,63 no Fashion-MNIST e 0,87 no KMNIST, para um alvo de 0,999. A suíte repete os
ataques com 10000 e 30000 iterações, sem mudar mais nada: cada semente ataca o mesmo modelo, treinado como
em [12]. A referência são as 3000 iterações do artigo; essas 60 execuções repetem os valores de
`conjuntos_inversao`. Com 30000, há também ruído de sigma = 0,05. Figura: `notes/figuras/iteracoes_inversao.png`.

*Loss-based* (30000 iterações só no MNIST):

| dados | iterações | correlação (controle) | ganho (% > 0; p) | classes certas | confiança | SSIM (controle) |
| --- | --- | --- | --- | --- | --- | --- |
| MNIST | 3000 (referência) | 0,724 (0,720) | +0,005 (95%; p < 1e-4) | 100% | 0,94 | 0,281 (0,283) |
| MNIST | 10000 | 0,723 (0,721) | +0,006 (85%; p < 0,001) | 100% | 0,98 | 0,308 (0,310) |
| MNIST | 30000 | 0,722 (0,719) | +0,006 (90%; p < 0,001) | 100% | 0,99 | 0,326 (0,327) |
| MNIST | 30000, com ruído | 0,229 (0,238) | -0,011 (25%; p = 0,002) | 90% | 0,999 | 0,055 (0,059) |
| Fashion-MNIST | 3000 (referência) | 0,587 (0,580) | +0,004 (85%; p = 0,04) | 90% | 0,80 | 0,248 (0,242) |
| Fashion-MNIST | 10000 | 0,587 (0,578) | +0,005 (80%; p = 0,05) | 90% | 0,90 | 0,266 (0,272) |
| KMNIST | 3000 (referência) | 0,568 (0,554) | +0,015 (100%; p < 1e-4) | 100% | 0,95 | 0,164 (0,161) |
| KMNIST | 10000 | 0,569 (0,555) | +0,015 (100%; p < 1e-4) | 100% | 0,98 | 0,192 (0,188) |

*Naive*:

| dados | iterações | correlação (controle) | ganho (% > 0; p) | classes certas | confiança | SSIM (controle) |
| --- | --- | --- | --- | --- | --- | --- |
| MNIST | 3000 (referência) | 0,286 (0,285) | +0,002 (80%; p = 0,009) | 100% | 0,85 | 0,142 (0,141) |
| MNIST | 10000 | 0,511 (0,512) | -0,0003 (50%; p = 1,00) | 100% | 0,99 | 0,253 (0,252) |
| MNIST | 30000 | 0,494 (0,493) | +0,001 (65%; p = 1,00) | 100% | 0,998 | 0,247 (0,245) |
| MNIST | 30000, com ruído | 0,079 (0,081) | -0,006 (5%; p < 1e-4) | 60% | 0,999 | 0,049 (0,051) |
| Fashion-MNIST | 3000 (referência) | 0,242 (0,243) | -0,0007 (45%; p = 1,00) | 80% | 0,63 | 0,103 (0,102) |
| Fashion-MNIST | 10000 | 0,477 (0,479) | -0,003 (45%; p = 1,00) | 84% | 0,94 | 0,219 (0,221) |
| Fashion-MNIST | 30000 | 0,503 (0,509) | -0,002 (40%; p = 1,00) | 84% | 0,97 | 0,231 (0,232) |
| Fashion-MNIST | 30000, com ruído | 0,063 (0,073) | -0,008 (20%; p = 0,003) | 50% | 0,999 | 0,047 (0,049) |
| KMNIST | 3000 (referência) | 0,246 (0,242) | +0,005 (100%; p < 1e-4) | 100% | 0,87 | 0,102 (0,098) |
| KMNIST | 10000 | 0,417 (0,413) | +0,008 (95%; p < 1e-4) | 100% | 0,997 | 0,177 (0,175) |
| KMNIST | 30000 | 0,418 (0,413) | +0,008 (80%; p = 0,002) | 100% | 0,999 | 0,177 (0,176) |
| KMNIST | 30000, com ruído | 0,066 (0,076) | -0,004 (15%; p = 0,005) | 50% | 0,999 | 0,043 (0,043) |

Leitura:

1. **O naive era interrompido cedo.** De 3000 para 10000 iterações a correlação sobe de 0,29 para 0,51 no
   MNIST, de 0,24 para 0,48 no Fashion-MNIST e de 0,25 para 0,42 no KMNIST (p < 1e-4 nos três). De 10000
   para 30000 quase não há mais o que ganhar: sobe 0,03 no Fashion-MNIST, fica igual no KMNIST e até cai
   0,01 no MNIST.
2. **O loss-based já tinha chegado ao limite.** A correlação não muda de forma significativa em nenhum
   conjunto (p de 0,08 a 0,60). A confiança e o SSIM sobem, porque a imagem fica mais clara e contrastada;
   a forma é a mesma.
3. **Boa parte da distância entre os dois era orçamento.** Com 3000 iterações, a correlação do loss-based
   supera a do naive em 0,44, 0,35 e 0,32 (MNIST, Fashion-MNIST e KMNIST). Com 10000, em 0,21, 0,11 e 0,15.
   O loss-based continua melhor, e chega lá com muito menos iterações, mas a diferença das 3000 não mede só o
   que os pesos do modelo valem para o atacante.
4. **Mais tempo não revela mais do cliente.** O modelo global melhora junto com o do cliente. O ganho do
   loss-based fica onde estava. O do naive some no MNIST, não existe no Fashion-MNIST e continua em 2% do
   valor no KMNIST. E como o controle é o próprio modelo global, a melhora do naive não depende de ver o
   modelo do cliente: a agregação segura não a impediria (seção 6.2).
5. **O ruído continua valendo contra um ataque dez vezes mais longo.** O naive para em 0,08, 0,06 e 0,07, os
   mesmos valores das 3000 iterações com ruído (0,07, 0,05 e 0,06, seção 6.1.1). O modelo ruidoso
   dá 0,999 de confiança a uma imagem sem forma, e o ataque para, satisfeito. No loss-based, medido no MNIST,
   0,23 nos dois casos.

**O que isso muda nas outras seções.** O naive de todas as outras suítes tem as 3000 iterações de [12]. As
comparações entre ataque e controle continuam valendo, porque os dois têm o mesmo orçamento. Já as
comparações do naive entre modelos diferentes misturam duas coisas: o que o modelo revela e quão longe o ataque
chegou antes do corte. Isso atinge a rede de 100 neurônios e a CNN (seção 6.1.1), o número de rodadas
(6.1.2) e os postos da LoRA (6.3). O loss-based não tem esse problema na rede de 10 neurônios.

Limites: só a rede de 10 neurônios, com 50 rodadas. As 30000 iterações do loss-based, e ele com ruído e mais
iterações, só foram medidos no MNIST. O critério de parada do naive (0,999) não foi variado, e com ruído é ele
que encerra o ataque.

### 6.2 Defesas contra o loss-based e o naive (`defesas_inversao`, 20 sementes)

O artigo [12] testou uma defesa, o ruído. A proposta acrescenta agregação segura e cifra
homomórfica. A pergunta aqui é se esconder a atualização de cada cliente impede os dois ataques de
inversão de modelo. O cenário é o de [12] (modelo evoluindo, 50 rodadas), com duas entradas para o servidor:
o modelo do cliente, quando ele vê o delta, e o modelo global, que ele sempre tem.

*Loss-based:*

| condição | o que o servidor inverte | correlação (controle) | dígitos certos | SSIM (controle) | acurácia | envio por cliente e rodada |
| --- | --- | --- | --- | --- | --- | --- |
| sem defesa (referência) | modelo do cliente | 0,724 (0,720) | 10 de 10 | 0,281 (0,283) | 0,789 | 31,8 KB |
| ruído, sigma = 0,05 | modelo do cliente | 0,229 (0,238) | 9 de 10 | 0,044 (0,047) | 0,745 | 31,8 KB |
| sem defesa | modelo global | 0,720 (0) | 10 de 10 | 0,283 (0,319) | 0,789 | 31,8 KB |
| ruído, sigma = 0,05 | modelo global | 0,238 (0) | 9 de 10 | 0,047 (0,319) | 0,745 | 31,8 KB |
| agregação segura | modelo global | 0,720 (0) | 10 de 10 | 0,283 (0,319) | 0,789 | 31,8 KB |
| CKKS | modelo global | 0,720 (0) | 10 de 10 | 0,283 (0,319) | 0,789 | 663 KB |

*Naive:*

| condição | o que o servidor inverte | correlação (controle) | dígitos certos | SSIM (controle) |
| --- | --- | --- | --- | --- |
| sem defesa (referência) | modelo do cliente | 0,286 (0,285) | 10 de 10 | 0,142 (0,141) |
| ruído, sigma = 0,05 | modelo do cliente | 0,074 (0,078) | 6 de 10 | 0,047 (0,049) |
| sem defesa | modelo global | 0,285 (-0,002) | 10 de 10 | 0,141 (0,021) |
| ruído, sigma = 0,05 | modelo global | 0,078 (-0,002) | 7 de 10 | 0,049 (0,021) |
| agregação segura | modelo global | 0,285 (-0,002) | 10 de 10 | 0,141 (0,021) |
| CKKS | modelo global | 0,284 (-0,002) | 10 de 10 | 0,141 (0,021) |

O controle é o modelo global sem a última atualização do cliente, nas duas primeiras linhas, e o
modelo inicial, sem treino, nas demais. A acurácia e o envio são os mesmos para os dois ataques. O
envio da agregação segura não inclui a troca de chaves (seção 3.7). Com ruído, a queda da correlação
de cada ataque e a da acurácia têm p < 1e-4 (Wilcoxon pareado com Holm). Figura:
`notes/figuras/defesas_inversao.png`.

Leitura:

1. **Esconder a atualização não impede nenhum dos dois ataques.** Agregação segura e CKKS entregam ao
   servidor o mesmo modelo global que o FedAvg em claro, com a mesma acurácia, e os desenhos são
   praticamente os mesmos. Semente a semente, a correlação do loss-based muda no máximo 0,00002. A do
   naive muda até 0,0012 (0,284 contra 0,285 na mediana com CKKS): a cada tentativa ele compara duas
   confianças quase iguais, e o erro numérico das máscaras ou da cifra às vezes troca a decisão. Não é falha dessas defesas: elas protegem a confidencialidade de
   cada envio, e os ataques não precisam dele.
2. **Só o ruído enfraquece os ataques**, porque entra no próprio modelo: a correlação cai a cerca
   de um terço no loss-based e de um quarto no naive. Custa 4 pontos de acurácia, e a forma do dígito
   não some por completo: no loss-based, em 9 de 10 classes o desenho ainda se parece mais com a
   classe pedida do que com qualquer outra; no naive, em 6 ou 7.
3. **O que vaza é a classe, não o cliente.** O modelo do cliente e o modelo global dão quase o
   mesmo desenho. A diferença existe e é consistente (na correlação, ganho mediano de 0,005 no
   loss-based, positivo em 95% das sementes, p < 1e-4; 0,002 no naive, 80%, p = 0,001), mas não chega
   a 1% do valor. Se cada classe fosse uma pessoa, como nos rostos de [11], revelar a classe já seria
   revelar alguém, e a conclusão sobre as defesas criptográficas pesaria mais.
4. **No loss-based, a SSIM não veria nada disso.** Por ela, o modelo sem treino algum (0,319, igual à
   imagem em branco) ganha do modelo treinado (0,283). A correlação separa os dois casos: 0 contra 0,720.

### 6.3 Loss-based e naive com LoRA (`lora_inversao`, 20 sementes)

A proposta pede cenários de adaptação eficiente. Aqui o modelo-base (MLP 784-100-10) é pré-treinado
no Fashion-MNIST e congelado, e os clientes treinam e enviam só os adaptadores LoRA [24] no MNIST, nas
condições de [12]. O servidor inverte o modelo do cliente (base mais adaptadores). A referência é o
ajuste fino de todos os pesos do mesmo modelo-base.

*Loss-based:*

| condição | correlação (controle) | ganho (% > 0; p) | dígitos certos | SSIM (controle) | acurácia | envio por cliente e rodada |
| --- | --- | --- | --- | --- | --- | --- |
| posto 1 | -0,073 (-0,074) | +0,003 (85%; p < 0,001) | 1 de 10 | 0,048 (0,048) | 0,237 | 4,0 KB |
| posto 4 | 0,093 (0,088) | +0,008 (85%; p < 0,001) | 4 de 10 | 0,080 (0,080) | 0,665 | 15,9 KB |
| posto 16 | 0,160 (0,151) | +0,006 (100%; p < 1e-4) | 6 de 10 | 0,085 (0,085) | 0,750 | 63,6 KB |
| posto 64 | 0,224 (0,215) | +0,005 (100%; p < 1e-4) | 7 de 10 | 0,096 (0,095) | 0,772 | 254 KB |
| ajuste completo (referência) | 0,253 (0,251) | +0,003 (100%; p < 1e-4) | 9 de 10 | 0,109 (0,108) | 0,815 | 318 KB |

Contra o ajuste completo, a correlação, os dígitos certos e a acurácia são menores em todos os postos
(p < 0,001, Wilcoxon pareado com Holm).

*Naive:*

| condição | correlação (controle) | ganho (% > 0; p) | dígitos certos | SSIM (controle) |
| --- | --- | --- | --- | --- |
| posto 1 | -0,038 (-0,042) | +0,002 (70%; p = 0,11) | 2 de 10 | 0,021 (0,019) |
| posto 4 | 0,095 (0,085) | +0,004 (75%; p = 0,11) | 6 de 10 | 0,061 (0,061) |
| posto 16 | 0,138 (0,131) | +0,003 (65%; p = 0,14) | 7 de 10 | 0,078 (0,077) |
| posto 64 | 0,148 (0,146) | +0,001 (65%; p = 0,62) | 8 de 10 | 0,080 (0,080) |
| ajuste completo (referência) | 0,125 (0,122) | +0,002 (85%; p = 0,02) | 9 de 10 | 0,075 (0,074) |

Contra o ajuste completo, a correlação é menor nos postos 1 e 4 (p < 0,001) e **maior** nos postos 16
(p = 0,006) e 64 (p < 1e-4); os dígitos certos são menos em todos os postos (p < 0,01).

A imagem em branco dá SSIM 0,319 e correlação 0. Figura: `notes/figuras/lora_inversao.png`.

Leitura:

1. **Quanto menor o posto, menos o loss-based revela, e menos o modelo aprende.** As duas quedas
   andam juntas. O posto 1 é o caso extremo: o desenho não tem relação com o dígito porque o modelo
   mal o reconhece (acurácia 0,24). A suíte **não separa** um efeito de proteção do posto de um
   modelo que aprendeu menos; para isso seria preciso comparar postos com a mesma acurácia.
2. **O naive não segue a ordem dos postos.** A correlação dele é maior nos postos 16 e 64 que no ajuste
   completo, embora acerte menos dígitos. As diferenças são pequenas (0,01 a 0,02), e não há
   explicação testada para elas. Nos postos 1 e 4 o corte em 3000 iterações ainda pesa (confiança de 0,84 e
   0,95), então o naive ali está subestimado (seção 6.1.3).
3. **A conclusão da seção 6.1 se mantém com LoRA.** O controle fica colado no ataque: o ganho do
   cliente no loss-based é de 0,003 a 0,008, positivo em 85% a 100% das sementes. No naive, de 0,001 a
   0,004, e só é significativo no ajuste completo (p = 0,02).
4. **Não se comparam estes valores com o 0,72 da seção 6.1.** A rede aqui é dez vezes mais larga e
   parte de pesos treinados em outro conjunto. As duas mudanças vêm juntas, e a suíte não diz qual
   delas torna os desenhos menos nítidos.

O vazamento de **amostras** sob LoRA, medido pela extensão de inversão de gradientes, está na seção
6.9.

### 6.4 Custos das defesas (`custos_defesas`, 10 sementes; objetivo 4 da proposta)

Mesmo cenário de `sens_he` (5 clientes, grupos aleatórios de 3, 12 rodadas, modelo global fixo,
servidor que vê o agregado), quatro defesas e dois tamanhos de modelo: MLP com 10 neurônios
ocultos (7.960 parâmetros) e com 128 (101.770). Cada execução roda num processo novo
(`fresh_process`), para que o pico de memória seja o dela; quatro execuções em paralelo, num
processador de 12 threads lógicas. Medianas entre sementes:

| condição | envio por cliente e rodada | defesa por rodada (3 clientes) | agregação | decifração | tempo das 12 rodadas | pico de memória | erro do isolamento |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sem defesa, h = 10 | 31,8 KB | 0 | 0,1 ms | | 1,6 s | 1.145 MB | 8e-16 |
| ruído (0,01), h = 10 | 31,8 KB | 2 ms | 0,1 ms | | 1,7 s | 1.144 MB | 0,010 |
| agregação segura, h = 10 | 31,8 KB (*) | | 1,2 ms (máscaras e soma) | | 1,3 s | 1.146 MB | 2e-14 |
| CKKS, h = 10 | 663 KB | 110 ms (cifragem) | 26 ms | 7 ms | 3,5 s | 1.189 MB | 4e-7 |
| sem defesa, h = 128 | 407 KB | 0 | 1 ms | | 2,8 s | 1.254 MB | 8e-16 |
| ruído (0,01), h = 128 | 407 KB | 13 ms | 1 ms | | 2,7 s | 1.255 MB | 0,010 |
| agregação segura, h = 128 | 407 KB (*) | | 11 ms | | 2,5 s | 1.255 MB | 7e-14 |
| CKKS, h = 128 | 8,3 MB | 1,11 s (cifragem) | 263 ms | 74 ms | 19,5 s | 1.316 MB | 1e-6 |

(*) Sem a troca de chaves nem o compartilhamento de segredos do protocolo de [15], que a
plataforma não modela (seção 3.7). O envio em texto claro é o vetor em float32, o que um
framework como o Flower serializa.

Leitura:

1. **Comunicação.** A cifra CKKS (N = 8192, 200 bits) ocupa cerca de 20 vezes o vetor em
   float32 nos dois tamanhos (21 e 20 vezes): o volume cresce linearmente com o número de
   parâmetros, o que motiva reduzir o que é cifrado (LoRA, seção 6.9).
2. **Tempo.** A cifragem domina o custo do CKKS: 0,37 s por cliente e rodada no modelo maior,
   contra 0,26 s de agregação no servidor e 0,07 s de decifração. O tempo das rodadas
   (`wall_time_s`: treino, defesa e agregação) sobe 2,1 vezes no modelo pequeno e 7 vezes no
   maior. Ruído e máscaras custam milissegundos. Os tempos
   absolutos dependem da máquina e da carga; a comparação vale entre condições da mesma suíte.
3. **Memória.** O pico é dominado pelo PyTorch e pelos dados (cerca de 1,15 GB sem defesa); o
   CKKS acrescenta cerca de 44 MB no modelo pequeno e 62 MB no maior. É a memória do processo
   inteiro, não da biblioteca isolada.
4. **Privacidade.** O isolamento continua exato (até o erro numérico) sob agregação segura e
   CKKS; só o ruído o move, para o nível do próprio ruído (0,010). Pagar 20 vezes em
   comunicação não compra proteção contra a inferência: o CKKS protege a confidencialidade de
   cada envio, não o agregado que o protocolo entrega de propósito (seção 3.2).

As diferenças de tempo e de memória do CKKS contra a referência (sem defesa, h = 10) têm
p = 0,014 no Wilcoxon pareado com Holm, o menor valor possível com 10 sementes e sete
comparações. O ruído não muda tempo nem memória de forma detectável no modelo pequeno
(p = 0,56 e 0,11).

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
isolamento o modelo fica fixo de propósito, por isso a acurácia é a do modelo inicial; só o
cenário `controlled_baseline` exercita o modelo evoluindo.

Alcance da validação: ela mostra que o laço de rodadas, o despacho aos clientes e o transporte
do Flower reproduzem os números do núcleo nesses cenários passivos (seleção pela política, sem
defesa ou com ruído local). Não cobre o servidor ativo (composição escolhida pelo ataque,
congelamento, modelo adulterado), o momento, a semente nova por rodada nem as defesas
criptográficas: o adaptador recusa essas configurações em vez de rodá-las de outro jeito
(`unsupported_settings`). A média ponderada do servidor é comparada à função de agregação do
próprio Flower num teste separado (`tests/test_aggregation.py`, diferença abaixo de 1e-12).
`tests/test_flower_e2e.py` repete a verificação de ponta a ponta no Linux/WSL.

### 6.6 Isolamento multi-rodada (válidas; minilote 16 declarado e usado)

**Número de clientes** (`sens_clients`, 20 sementes, rodadas = 4N): erro 7,5e-16 (N = 3),
1,5e-14 (5), 5,4e-14 (10), 2,5e-13 (20), com posto completo em todas as sementes exceto uma com
N = 3 (as 12 rodadas sorteadas deram posto 2, e o erro nessa semente foi 0,54). Aumentar N não
protege se as rodadas cobrem P.

**Sobreposição dos grupos** (`sens_overlap`, 30 sementes, N = 5, 20 rodadas): grupos de 1 a 4
clientes dão erro de 1,9e-16 a 4,4e-14 (em 3 das 120 sementes o sorteio não completou o
posto); grupo de 5 (todos) dá erro 0,73 e posto 1.

**Rodadas** (`sens_rounds`): com N = 5 e grupos de 3, o erro fica em 0,35 a 0,55 até o posto
completar (6 rodadas na mediana) e então cai para ~1e-14. A transição é abrupta.

**Violação das condições** (`sens_violation`): modelo evoluindo 0,65; semente por rodada 0,36;
as duas 0,74; modelo evoluindo com 60 rodadas 0,52. O isolamento depende de o servidor ativo
fixar o modelo.

**DP x rodadas** (`sens_dp_rounds`): quadruplicar as rodadas divide o erro por 1,96 a 1,99,
como prevê 1/raiz(k); o erro é proporcional ao ruído.

**CKKS** (`sens_he`): escala 2^20 dá erro numérico de 12,6% e quebra a recuperação; a partir
de 2^40 o erro é desprezível (2,7e-7 neste modelo de 7 960 parâmetros; cresce com o número de
blocos cifrados, até 6e-6 no modelo de 79 510 parâmetros da seção 6.9). Cifra por cliente de
~663 KB com N = 8192 (dois blocos de 4096 slots), agregação de 16, 22 e 33 ms com 3, 5 e 10
clientes, decifração ~6 ms. Tempos medidos com vários processos em paralelo; variam entre
máquinas e cargas.

**`inversion_regimes` (8 condições, 30 sementes; CKKS com 10).** O loss-based e o naive da seção
6.1 sobre a contribuição isolada: mesmo cenário, com aquecimento de 30 rodadas e modelo congelado depois, para que o isolamento valha.

| condição | loss-based: SSIM (controle) | loss-based: ganho (% > 0; p) | erro do isolamento | posto |
| --- | --- | --- | --- | --- |
| servidor vê o delta, modelo evoluindo (cenário de [12]) | 0,281 (0,282) | -0,0005 (30%; p = 0,47) | | |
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
prática, porém, 0,003 de SSIM não reconstrói nada reconhecível. É a mesma cadeia da seção 6.8
com um ataque fraco no fim. Com minilote 16 esse ganho não aparecia (-0,0002); com lote
completo o modelo congelado é menos treinado (confiança 0,72 contra 0,99), e a atualização
local pesa mais.

O **naive** não mostra esse ganho com o modelo congelado: SSIM 0,151 contra 0,150 do controle, ganho
de 0,0007, positivo em 60% das sementes (p = 0,38), e o mesmo sob agregação segura. Só aparece com
ruído (0,001 e 0,002; p = 0,02), sem chegar a algo reconhecível. O sinal do cliente neste cenário é
fraco demais para a busca por tentativa e erro.

### 6.7 Defesa por seleção estruturada (`def_batch_partition`, 30 sementes, 6 clientes)

Pergunta: lotes fixos de clientes [14] impedem o isolamento pelo servidor passivo? E pelo
servidor ativo que ignora a seleção? Agregação segura, modelo fixo, 24 rodadas. "p" é o
Wilcoxon pareado por semente contra a referência, com Holm; nas três condições com lotes
maiores que 1, o erro foi maior que o da referência em todas as 30 sementes, e p = 6e-9 é o
menor valor possível do teste com 30 pares (depois de Holm).

| condição | erro do isolamento no alvo (mediana [Q1, Q3]) | posto de P |
| --- | --- | --- |
| grupos aleatórios de 3 (referência) | 1,5e-14 [1,3e-14; 1,6e-14] | 6 |
| lotes de 1, 3 por rodada (caso degenerado) | 1,5e-14 | 6 |
| lotes de 2, 1 por rodada | 0,57 [0,53; 0,64] (p = 6e-9) | 3 |
| lotes de 2, 2 por rodada | 0,57 (p = 6e-9) | 3 |
| lotes de 3, 1 por rodada | 0,67 [0,62; 0,71] (p = 6e-9) | 2 |
| lotes de 2, servidor ativo escolhe os grupos | 8,7e-16 | 6 |

Leitura: com lotes fixos, o posto de P fica igual ao número de lotes e o isolamento falha, como
a teoria prevê. Lote de tamanho 1 não protege nada (sanidade). O servidor ativo, que escolhe a
composição, ignora a seleção e recupera tudo: a defesa só vale contra quem segue o protocolo.

Nuance importante: o erro de 0,57 não significa "nada vazou". A melhor estimativa do servidor
passa a ser a **média do lote** (G_a + G_b) / 2, que ainda carrega metade do sinal do alvo. A
defesa esconde **quem** contribuiu, não **o quê**: as amostras do lote continuam presentes no
agregado isolado. A condição `agg_batch_partition` da suíte `gi_regimes` mede se elas ainda
podem ser reconstruídas.

### 6.8 Inversão de gradientes (novas)

- `gi_regimes`: regimes de observação e defesas (referência: servidor que vê o delta).
- `gi_capacity`: largura da camada (10, 32, 100, 256) x amostras por cliente (1 a 50); h = 10 e
  n = 50 é exatamente o artigo.
- `gi_dp`: ruído de DP x forma de observação (última rodada, média de 20 rodadas, isolamento em
  20 rodadas).
- `gi_labels`: rótulos conhecidos, inferidos, otimizados; início aleatório ou analítico.
- `gi_datasets`: MNIST, Fashion-MNIST, KMNIST.
- `gi_utility`: fronteira privacidade x utilidade da DP com o modelo evoluindo.

**`gi_regimes` (completa: 9 condições, 30 sementes; CKKS com 10; h = 100, n = 16).** Medianas;
"p" é o Wilcoxon pareado por semente contra a referência, na fração recuperada do analítico,
com Holm; "% ganho > 0" é a fração de sementes em que o ataque superou o controle no SSIM do
analítico (Wilcoxon sobre o ganho, Holm). "Recuperadas" conta amostras com SSIM >= 0,5
(atribuição um a um); entre parênteses, as cópias exatas (erro abaixo de 1/255 por pixel).
Erro do isolamento: em relação ao delta enviado e, entre parênteses, ao delta sem ruído.

| condição | analítico: SSIM (controle) | recuperadas (exatas) | p | % ganho > 0 | casamento: SSIM (controle) | casamento: recuperadas | erro do isolamento | posto |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| servidor vê o delta, modelo congelado (referência) | 0,51 (0,30) | 56% (6%) | | 100% (p < 1e-4) | 0,34 (0,18) | 25% | | |
| servidor vê o delta, modelo evoluindo (artigo) | 0,52 (0,30) | 50% (3%) | 1,0 | 100% | 0,32 (0,19) | 25% | | |
| agregação segura, grupos aleatórios de 3 | 0,51 (0,30) | 56% (6%) | 1,0 | 100% | 0,34 (0,18) | 28% | 3,4e-13 | 5 |
| agregação segura, pares escolhidos (ativo) | 0,51 (0,30) | 56% (6%) | 1,0 | 100% | 0,34 (0,18) | 25% | 1,3e-15 | 5 |
| CKKS, pares escolhidos (ativo) | 0,51 (0,29) | 56% (0%) | 1,0 | 100% (p = 0,002) | 0,31 (0,17) | 22% | 2,8e-6 | 5 |
| participação completa | 0,25 (sem controle) | 6% (0%) | < 1e-4 | sem controle | 0,20 (sem controle) | 0% | 0,93 | 1 |
| lotes fixos de 2, servidor passivo | 0,32 (0,26) | 19% (0%) | < 1e-4 | 93% (p < 1e-4) | 0,24 (0,17) | 0% | 0,79 | 2 |
| lotes fixos de 2, servidor ativo | 0,51 (0,30) | 56% (6%) | 1,0 | 100% | 0,34 (0,18) | 25% | 1,3e-15 | 5 |
| DP sigma = 0,002 + pares ativos | 0,12 (0,07) | 0% (0%) | < 1e-4 | 100%, ganho 0,04 | 0,19 (0,11) | 0% | 0,92 (2,00) | 5 |

Imagem em branco: SSIM 0,25 como média por candidato; como candidato único, ela atinge 0,52
contra a amostra mais parecida, o que basta para contar 1 das 16 amostras (6%) como recuperada.
Nesta suíte, 6% é portanto o nível do acaso para a fração recuperada, e a fração exata é a
medida mais dura. Figura: `notes/figuras/gi_regimes_analytic.png`. Leitura:

1. **O que sobrevive à agregação segura é tudo.** Com P de posto completo e modelo fixo, o
   delta isolado é o delta verdadeiro até a precisão de máquina, e o ataque analítico dá
   exatamente o mesmo resultado que no servidor que vê o delta. O casamento é uma otimização
   sensível a diferenças de 1e-13 no delta e varia um pouco (22% a 28%), sem diferença
   significativa. A proteção por rodada não protege o processo.
2. **O controle confirma que é vazamento.** O mesmo ataque sobre o delta de outro cliente não
   recupera nenhuma amostra do alvo (0%, abaixo do nível do branco) e tem SSIM 0,30 contra 0,51;
   o ganho é positivo em todas as sementes. A semelhança não vem do fato de serem dígitos.
3. **Participação completa anula** (posto 1): o isolamento devolve a média, igual para todos os
   clientes, e o analítico fica no nível do branco (6%). Não há controle possível, porque todos
   os outros clientes têm o mesmo delta estimado (registrado em `control_error`); a queda
   aparece na comparação com a referência.
4. **Lotes fixos reduzem, não anulam**: o servidor obtém a média do lote, que ainda contém
   amostras do alvo (19% recuperadas pelo analítico, nenhuma cópia exata; o casamento não passa
   do limiar). A defesa protege a atribuição, não o conteúdo.
5. O casamento de atualização é mais fraco que o analítico neste modelo (rótulos inferidos com
   4 a 5 erros em 16; ver `gi_labels`) e roda com orçamento menor que o de [5] (seção 3.5).
6. **CKKS não muda a conclusão**: o erro numérico (~3e-6 no delta isolado) é desprezível diante
   do sinal, e a fração recuperada é a mesma. Nas mesmas 10 sementes, as cópias exatas caem em
   2 delas: a divisão dW_j / db_j amplifica o erro numérico o bastante para tirar uma cópia da
   tolerância de 1/255 (interpretação, não testada à parte). A criptografia protege cada rodada,
   não o processo.
7. **O servidor ativo anula a seleção por lotes**: escolhendo os grupos, ele volta ao posto
   completo e ao vazamento total.
8. **DP com sigma = 0,002 anula a reconstrução** (0% pelos dois métodos; SSIM do analítico
   abaixo do da imagem em branco), mesmo com o isolamento acumulando 10 rodadas; o delta isolado
   fica a 2,00 (erro relativo) do delta sem ruído. Com o modelo evoluindo, esse ruído não custa
   acurácia (`gi_utility`, abaixo), mas o pertencimento continua (`mia_regimes`).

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
Fração de amostras recuperadas (SSIM >= 0,5, atribuição um a um), mediana; figura
`notes/figuras/gi_capacity.png`.

| neurônios (h) \ amostras (n) | 1 | 2 | 4 | 8 | 16 | 32 | 50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 (artigo), analítico | 100% | 100% | 75% | 50% | 12% | 5% | **2%** |
| 10 (artigo), casamento | 100% | 50% | 75% | 38% | 6% | 0% | **0%** |
| 100, analítico | 100% | 100% | 100% | 75% | 56% | 25% | 14% |
| 100, casamento | 100% | 100% | 75% | 62% | 25% | 6% | 2% |
| 32, analítico | | | | | 31% | | 7% |
| 256, analítico | | | | | 75% | | 29% |
| imagem em branco | 0% | 0% | 0% | 0% | 6% | 3% | 2% |

O controle do analítico fica em 0% com h = 10 e h = 32, mas sobe com a largura: com h = 100,
6%, 3% e 2% (n = 16, 32, 50); com h = 256, 12% e 6% (n = 16, 50). Cópias exatas (analítico):
100% com uma amostra; com duas, 50% (h = 10) e 100% (h = 100); com h = 100, de 25% (n = 4) a 2%
(n = 50); com h = 10 e n >= 4, nenhuma.
Pertencimento (AUC, mediana) com n >= 8: 0,67 a 0,72 contra 0,45 a 0,50 do controle, em todas
as larguras. Leitura:

1. **No modelo e tamanho exatos do artigo (h = 10, n = 50) não há reconstrução por amostra
   distinguível do acaso**: os 2% do analítico são 1 de 50 amostras, o mesmo que a imagem em
   branco atinge; o ganho sobre o controle é positivo em só metade das sementes, e o casamento
   não recupera nada (SSIM médio 0,35 contra 0,28 do controle). **Mas o pertencimento vaza**
   (AUC 0,69 contra 0,47). O resultado do artigo sobre inversão de modelo e o resultado negativo
   da seção 6.1 são coerentes com isso: com 10 neurônios e 50 amostras, o delta tem pouca
   capacidade para guardar amostras individuais.
2. **A largura da primeira camada controla o vazamento por amostra**: com n = 50, 2% (h = 10),
   7% (32), 14% (100) e 29% (256). Como o controle também sobe com a largura, a medida
   comparável é o ganho pareado: 1, 6, 12 e 24 pontos. Cada neurônio a mais é mais uma razão
   dW_j / db_j que pode isolar uma amostra.
3. **Misturar amostras protege, mas devagar**: com h = 100, 100% até n = 4 e ainda 14% com n =
   50. Uma amostra sozinha é sempre recuperada exatamente (SSIM 1,0), como prevê a teoria.
4. A acurácia sobe com a largura (0,70 para 0,81 com n = 50): o modelo mais útil é também o que
   mais vaza por amostra.

**`gi_dp` (completa: 13 condições, 20 sementes; h = 100, n = 16, modelo congelado).** DP
absoluta (sigma sobre os pesos) contra três formas de observação: o delta da última rodada, a
média das 20 observações do alvo (servidor que vê cada delta) e o isolamento em 20 rodadas de
pares (servidor que só vê agregados). Medianas; figura `notes/figuras/gi_dp.png`.

| sigma | forma | analítico: recuperadas | casamento: recuperadas | pertencimento (AUC; controle ~0,49) | erro do isolamento (delta enviado; delta sem ruído) |
| --- | --- | --- | --- | --- | --- |
| 0 | última rodada | 56% | 25% | 0,69 | |
| 0,0001 | última / média / isolamento | 19% / 38% / 25% | 25% / 25% / 19% | 0,69 / 0,69 / 0,69 | 0,06 (0,07) |
| 0,0005 | última / média / isolamento | 6% / 19% / 12% | 16% / 25% / 19% | 0,68 / 0,69 / 0,69 | 0,27 (0,37) |
| 0,002 | última / média / isolamento | 0% / 6% / 0% | 0% / 19% / 0% | 0,67 / 0,68 / 0,69 | 0,80 (1,48) |
| 0,01 | última / média / isolamento | 0% / 0% / 0% | 0% / 0% / 0% | 0,66 / 0,67 / 0,68 | 1,13 (7,77) |

Nesta configuração a imagem em branco também conta 1 de 16 amostras (6%); os valores de 6% do
analítico estão no nível do acaso. O erro em relação ao delta sem ruído é o que importa para a
privacidade: acima de 1, a estimativa está mais longe do delta verdadeiro do que o vetor nulo.

Leitura:

1. **O ataque analítico é frágil ao ruído** (divide dW_j por db_j, e o ruído no viés se
   amplifica): sigma = 0,0001 já derruba de 56% para 19%. O **casamento é robusto**: com sigma
   = 0,0005 ainda recupera 16% na última rodada (sem diferença significativa da referência).
2. **A repetição devolve o vazamento**: com o modelo fixo, a média de 20 observações recupera,
   com sigma = 0,0005, o mesmo que sem ruído (casamento 25%), e com sigma = 0,002 ainda 19%
   (contra 0% na última rodada). É a lei 1/raiz(k) da seção 6.6, agora no nível das amostras.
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
- **inferidos**: contagem por classe a partir do viés da saída, como em Geng et al. [44] e
  Dimitrov et al. [45] (seção 3.5);
- **otimizados**: rótulos suaves otimizados junto com as imagens, como no DLG original [4].

O casamento parte de ruído aleatório ou dos candidatos da primeira camada (início
**analítico**, um ataque híbrido). Figura: `notes/figuras/gi_labels_matching.png`.

| rótulos | início | casamento: SSIM | recuperadas | erros de rótulo (em 16) | cosseno do delta | % ganho > 0 |
| --- | --- | --- | --- | --- | --- | --- |
| conhecidos (referência) | aleatório | 0,45 | 38% | 0 | 0,988 | 97% |
| inferidos | aleatório | 0,34 (p < 1e-4) | 25% (p = 0,004) | 4 | 0,978 | 100% |
| otimizados | aleatório | 0,26 (p < 1e-4) | 12% (p < 1e-4) | | 0,961 | 93% |
| conhecidos | analítico | 0,50 (p = 0,003) | 50% (p = 0,028) | 0 | 0,991 | 100% |
| inferidos | analítico | 0,38 (p < 1e-4) | 38% (p = 0,14) | 4 | 0,985 | 97% |

"p": Wilcoxon pareado por semente contra a referência, com Holm. Com início analítico, os
rótulos inferidos são atribuídos aos candidatos pelo alinhamento da seção 3.5 (corrigido em
2026-12-15; antes a ordem era arbitrária).

Leitura:

1. **Os rótulos são o gargalo do casamento.** Sabendo os rótulos, ele recupera 38%; inferindo,
   25%; otimizando, 12%. A inferência pelo viés erra 4 de 16 rótulos na mediana. A identidade
   usada é exata; o erro vem de estimar a probabilidade média prevista durante o treino local
   a partir dos candidatos analíticos no modelo base (seção 3.5).
2. **O início analítico compensa parte do erro.** Com rótulos inferidos e início analítico, a
   recuperação (38%) é a mesma do caso com rótulos conhecidos e início aleatório (p = 0,14).
   Os dois ataques se complementam.
3. **O cosseno do delta não é critério de sucesso.** Todas as condições casam o delta acima de
   0,96, mas recuperam de 12% a 50%: várias imagens diferentes produzem quase o mesmo delta.
4. Em todas as hipóteses o ataque supera o controle em 93% a 100% das sementes.

**`gi_datasets` (completa: 3 conjuntos, 30 sementes; mesmo cenário).** A pergunta é se o
vazamento é artefato de dígitos sobre fundo preto. Figuras:
`notes/figuras/gi_datasets_analytic.png` e `notes/figuras/gi_datasets_matching.png`.

| conjunto | analítico: SSIM (controle; branco) | recuperadas (exatas) | ganho de SSIM (% > 0) | casamento: recuperadas | pertencimento: AUC (ganho; % > 0) | acurácia |
| --- | --- | --- | --- | --- | --- | --- |
| MNIST [41] (referência) | 0,51 (0,30; 0,25) | 56% (6%) | 0,21 (100%) | 25% | 0,68 (0,18; 90%) | 0,70 |
| Fashion-MNIST [42] | 0,42 (0,20; 0,12) | 44% (12%), p = 0,01 | 0,22 (100%) | 31% (p = 0,82) | 0,66 (0,24; 97%) | 0,63 |
| KMNIST [43] | 0,44 (0,15; 0,16) | 44% (0%), p = 0,002 | 0,29 (100%) | 25% (p = 0,64) | 0,66 (0,13; 67%) | 0,44 |

Leitura: o vazamento **não é artefato do MNIST**. Em roupas e caracteres cursivos o SSIM
absoluto é menor e a fração acima do limiar de 0,5 cai de 56% para 44%, mas o ganho sobre o
controle é igual ou maior (0,29 no KMNIST). Imagem em branco e controle também ficam mais
baixos, porque esses conjuntos têm menos fundo uniforme: o branco conta 1 de 16 amostras como
recuperada no MNIST e nenhuma nos outros dois. As cópias exatas variam de um conjunto para outro
(6%, 12% e 0%). O casamento e o pertencimento não mudam de forma significativa entre os
conjuntos. O limiar fixo de SSIM 0,5 é uma convenção e depende do conjunto; o ganho pareado é a
medida comparável entre eles.

**`gi_conjuntos_favoravel` (completa: 9 condições, 10 sementes; cenário das vitrines).** A mesma pergunta no
cenário mais favorável ao atacante: 20 clientes, camada oculta de 512 neurônios, 40 rodadas honestas e o modelo
congelado na 41a. Com 8 fotos por cliente rodam o analítico e o casamento (1000 iterações, a partir dos
candidatos analíticos). Com 64, o analítico contra um servidor honesto e o imprint, em que o servidor
adultera a primeira camada (seções 3.5.3 e 6.10). O modelo adulterado não muda a acurácia, medida no
modelo honesto. Cada condição é comparada com a mesma no MNIST. Figura:
`notes/figuras/gi_conjuntos_favoravel.png`.

| conjunto | fotos por cliente | ataque | SSIM (controle; branco) | recuperadas (controle) | cópias exatas | acurácia |
| --- | --- | --- | --- | --- | --- | --- |
| MNIST | 8 | analítico | 0,64 (0,29; 0,24) | 94% (12%) | 62% | 0,77 |
| MNIST | 8 | casamento | 0,55 (0,23; 0,24) | 62% (6%) | não medido | 0,77 |
| MNIST | 64 | analítico | 0,42 (0,27; 0,24) | 33% (9%) | 5% | 0,87 |
| MNIST | 64 | imprint | 0,73 (0,56; 0,24) | 93% (38%) | 85% | 0,87 |
| Fashion-MNIST | 8 | analítico | 0,56 (0,22; 0,10) | 100% (19%) | 56% | 0,69 |
| Fashion-MNIST | 8 | casamento | 0,43 (0,17; 0,10) | 44% (0%) | não medido | 0,69 |
| Fashion-MNIST | 64 | analítico | 0,34 (0,23; 0,11) | 33% (10%) | 13% | 0,75 |
| Fashion-MNIST | 64 | imprint | 0,77 (0,46; 0,11) | 91% (31%) | 82% | 0,75 |
| KMNIST | 8 | analítico | 0,58 (0,14; 0,14) | 100% (0%) | 56% | 0,50 |
| KMNIST | 8 | casamento | 0,54 (0,11; 0,14) | 62% (0%) | não medido | 0,50 |
| KMNIST | 64 | analítico | 0,33 (0,18; 0,16) | 21% (0%) | 0% | 0,62 |
| KMNIST | 64 | imprint | 0,79 (0,37; 0,16) | 91% (8%) | 81% | 0,62 |

O controle é o mesmo ataque sobre o delta de outro cliente. Ele não produz nenhuma cópia exata, em nenhuma
condição e em nenhuma semente. O ganho de SSIM sobre ele é positivo em todas as sementes, nas doze linhas.

Leitura:

1. **O que o loss-based e o naive não mostram, estes ataques mostram: as fotos do cliente.** Com 8 fotos e um
   servidor que só observa, mais da metade sai como cópia exata nos três conjuntos. Os dois ataques do núcleo
   dependem do que o modelo aprendeu sobre a classe; estes dependem da atualização de um cliente, que é
   calculada com as fotos dele. As cópias exatas com 8 fotos não diferem de forma significativa entre os
   conjuntos. Com 64 e um servidor honesto, diferem: 5% no MNIST, 13% no Fashion-MNIST e nenhuma no KMNIST.
2. **Um servidor desonesto recupera quase tudo, em qualquer dos três conjuntos.** Com 64 fotos, o imprint devolve
   81% a 85% como cópias exatas, sem diferença significativa entre os conjuntos (p = 0,08 e p = 0,53). Contra o
   servidor honesto, no mesmo cenário, são 0% a 13%.
3. **Use as cópias exatas, não a fração com SSIM acima de 0,5.** No imprint, o controle passa desse limiar em até
   38% das fotos: ele separa faixas de brilho, e a média de poucas fotos parecidas já se parece com uma foto do alvo.
4. **O casamento sente mais o conjunto.** No Fashion-MNIST recupera 44%, contra 62% no MNIST (p = 0,02); no KMNIST
   não há diferença (p = 0,67). A variação entre sementes no Fashion-MNIST é grande.

Limites: 10 sementes, e o cenário foi escolhido por ser vulnerável. O servidor vê o delta do alvo em claro ou o
isola (seção 6.6); com ruído, estes ataques falham antes dos do núcleo (`gi_dp`).

**`mia_regimes` (completa: 9 condições, 30 sementes; CKKS com 10).** São as condições da
`gi_regimes`, agora com a inferência de pertencimento (seção 3.5.1), que não existia quando
aquela suíte rodou. A AUC compara as 16 amostras do alvo com 16 não membros (0,5 = acaso). A
vantagem é o maior TPR - FPR. Figura: `notes/figuras/mia_regimes.png`.

| condição | AUC (controle) | ganho (% > 0; p) | vantagem | analítico: recuperadas | erro do isolamento |
| --- | --- | --- | --- | --- | --- |
| servidor vê o delta, modelo congelado (referência) | 0,68 (0,47) | 0,18 (90%; p < 1e-4) | 0,50 | 56% | |
| servidor vê o delta, modelo evoluindo (artigo) | 0,62 (0,47) | 0,13 (80%; p < 0,001) | 0,44 | 50% | |
| agregação segura, grupos aleatórios de 3 | 0,68 (0,47) | 0,18 (90%; p < 1e-4) | 0,50 | 56% | 3,4e-13 |
| agregação segura, pares escolhidos (ativo) | 0,68 (0,47) | 0,18 (90%; p < 1e-4) | 0,50 | 56% | 1,3e-15 |
| CKKS, pares escolhidos (ativo) | 0,69 (0,50) | 0,15 (90%; p = 0,004) | 0,50 | 56% | 2,8e-6 |
| participação completa | 0,57 (sem controle) | sem controle | 0,28 | 6% | 0,93 |
| lotes fixos de 2, servidor passivo | 0,61 (0,43) | 0,20 (77%; p < 0,001) | 0,38 | 19% | 0,79 |
| lotes fixos de 2, servidor ativo | 0,68 (0,47) | 0,18 (90%; p < 1e-4) | 0,50 | 56% | 1,3e-15 |
| DP sigma = 0,002 + pares ativos | 0,68 (0,46) | 0,16 (90%; p < 1e-4) | 0,50 | 0% | 0,92 (2,00 sem ruído) |

A vantagem é a do melhor limiar escolhido depois de ver os escores (oráculo; seção 3.5.1).
Comparações de AUC com a referência: Wilcoxon pareado por semente, com Holm.

Leitura:

1. **O pertencimento sobrevive à agregação segura e ao CKKS exatamente como a reconstrução**,
   pela mesma razão: o isolamento devolve o delta verdadeiro.
2. **Participação completa esconde o cliente, não a federação.** Com posto 1, todos os
   clientes recebem a mesma estimativa (a média), que reduz a perda de todas as amostras usadas
   na federação: a AUC de 0,57 vale igualmente para qualquer cliente, e não há controle possível
   (os outros clientes têm o mesmo delta estimado). O servidor descobre que a amostra estava em
   algum cliente, não em qual.
3. **Lotes fixos com servidor passivo reduzem o pertencimento só um pouco** (0,61 contra 0,68;
   p = 0,03 no teste pareado, p = 0,22 no Mann-Whitney usado antes). O ganho sobre o controle
   continua significativo, porque a média do lote ainda contém as amostras do alvo.
4. **DP com sigma = 0,002 zera a reconstrução, mas não o pertencimento** (AUC 0,68, sem
   diferença significativa da referência), mesmo com o delta isolado a 2,00 (erro relativo) do
   delta sem ruído. Uma interpretação, não testada à parte: o ruído gaussiano tem norma
   comparável ao sinal, mas está espalhado em 79 510 direções e quase não muda a perda das
   amostras; a componente do delta que reduz a perda dos membros continua presente.

**`gi_utility` (completa: 7 níveis de ruído, 20 sementes).** É a fronteira privacidade x
utilidade com o modelo **evoluindo** (sem congelamento, como no artigo). São 50 rodadas com
todos os clientes, e o ataque usa o delta do alvo na última rodada. Figura:
`notes/figuras/gi_utility.png`.

| sigma | acurácia no teste (p) | analítico: recuperadas | casamento: SSIM (ganho; % > 0) | casamento: sementes com alguma amostra | pertencimento: AUC (ganho; % > 0) |
| --- | --- | --- | --- | --- | --- |
| 0 (referência) | 0,719 | 53% | 0,32 (0,11; 95%) | 18 de 20 | 0,62 (0,13; 85%) |
| 0,0005 | 0,719 (p = 1,0) | 0% | 0,22 (0,10; 100%) | 8 de 20 | 0,62 (0,13; 85%) |
| 0,002 | 0,719 (p = 1,0) | 0% | 0,10 (0,02; 85%, p = 0,08) | 1 de 20 | 0,62 (0,13; 80%) |
| 0,005 | 0,719 (p = 1,0) | 0% | 0,06 (-0,006; 45%) | 0 de 20 | 0,63 (0,12; 85%) |
| 0,01 | 0,717 (p = 0,84) | 0% | 0,06 (0,002; 55%) | 0 de 20 | 0,59 (0,15; 80%) |
| 0,02 | **0,707** (p < 0,001) | 0% | 0,05 (-0,0005; 50%) | 0 de 20 | 0,60 (0,13; 85%) |
| 0,05 | **0,616** (p < 1e-4) | 0% | 0,05 (0,001; 50%) | 0 de 20 | 0,59 (0,13; 80%) |

"p" da acurácia: Wilcoxon pareado por semente com Holm (com o Mann-Whitney usado antes, a queda
em sigma = 0,02 não era significativa, p = 0,30). A acurácia nos dados do próprio alvo é 1,00 em
todos os níveis: o modelo memoriza as poucas amostras da federação (5 clientes com 16 cada).
Todos os ganhos de pertencimento são significativos (p < 0,01 com Holm).

Leitura:

1. **Contra quem observa uma rodada, existe uma janela de baixo custo, mais estreita do que
   parecia.** Com sigma = 0,002 a 0,01, o analítico não recupera nada, o casamento passa do
   limiar em no máximo 1 de 20 sementes, e a acurácia não muda de forma mensurável. Com sigma =
   0,0005 o casamento ainda recupera alguma amostra em 8 de 20 sementes (a mediana é zero, mas
   não é "nenhuma amostra") e supera o controle em todas. Com sigma = 0,02 já há custo pequeno e
   significativo (1 ponto de acurácia), e com 0,05, 10 pontos.
2. **O pertencimento não fecha em nenhum nível testado.** A AUC fica perto de 0,6, com ganho
   significativo sobre o controle até sigma = 0,05, que já custa utilidade. No que foi medido
   aqui, ruído aplicado aos pesos, sem recorte, não protege a pergunta "esta amostra estava no
   cliente?" a um custo aceitável.
3. **A janela vale para uma observação, não para o servidor ativo.** Quem congela o modelo e
   acumula k observações reduz o ruído para sigma / raiz(k) (seção 6.6). Na `gi_dp`, sigma =
   0,002 com 20 observações devolveu 19% das amostras. Já sigma = 0,01 zerou a reconstrução
   mesmo com 20 observações e, aqui, não custou acurácia mensurável. Pela lei 1/raiz(k), seriam
   necessárias cerca de 400 observações com o modelo congelado para trazer sigma = 0,01 ao
   nível efetivo de 0,0005, em que o casamento recuperava 16% numa rodada (estimativa, não
   medida).
4. A plataforma não calcula epsilon (seção 3.7). Os níveis de sigma são parâmetros
   experimentais, como no artigo, e não garantias formais.

**Galeria** (`notes/figuras/gi_galeria.png`, gerada por `scripts/demo_runs.py`): no cenário de
referência, os quatro melhores candidatos analíticos são cópias quase exatas das amostras do
cliente (SSIM 0,92 a 1,00), e a linha "agregação segura + isolamento" é idêntica. No modelo e
tamanho do artigo (h = 10, n = 50), os candidatos viram borrões (demonstração: 4% acima do
limiar, nenhuma cópia exata, contra 2% da imagem em branco; ganho de SSIM 0,04 sobre o
controle).

**`gi_janela_ssim` (sensibilidade à janela da SSIM: 5 cenários x 2 janelas, 20 sementes).**
A plataforma mede a SSIM com a janela uniforme 7x7 do scikit-image; Wang et al. [39] definem a
SSIM com janela gaussiana 11x11 (desvio 1,5). A janela só muda a avaliação: numa mesma semente
as reconstruções são as mesmas nas duas condições do par, e a diferença pareada mede só o efeito
da métrica. Cenários: a referência de `gi_regimes`, os lotes fixos de clientes e o ruído 0,002
(as defesas que zeram o casamento) e o modelo do artigo SBSeg 2025 com 8 e 50 amostras
(`gi_capacity`). Medianas, janela 7x7 / janela 11x11:

| cenário | analítico: recuperadas | casamento: recuperadas | imagem em branco: recuperadas | imagem em branco: SSIM |
| --- | --- | --- | --- | --- |
| referência (h = 100, n = 16) | 56% / 47% | 25% / 31% | 6% / 0% | 0,25 / 0,10 |
| lotes fixos, servidor passivo | 19% / 13% | 0% / 0% | 6% / 0% | 0,25 / 0,10 |
| ruído 0,002, pares ativos | 0% / 0% | 0% / 0% | 6% / 0% | 0,25 / 0,10 |
| h = 10, n = 8 | 50% / 50% | 38% / 38% | 0% / 0% | 0,24 / 0,09 |
| h = 10, n = 50 (artigo) | 2% / 1% | 0% / 0% | 2% / 0% | 0,24 / 0,10 |

Leitura:

1. **Nenhuma conclusão muda.** Em todos os cenários e métodos, o ganho sobre o controle (outro
   cliente) é significativo nas duas janelas ou em nenhuma (teste de Wilcoxon unilateral do
   ganho, por cenário, sem correção). O único sem ganho, além do analítico sob ruído, continua
   sendo o casamento no modelo do artigo (p = 0,28 na 7x7 e 0,10 na 11x11). A ordem dos
   cenários é a mesma.
2. **Os níveis absolutos mudam em cerca de uma amostra em 16.** Na referência, o analítico
   perde uma amostra (a que também coincidia com o controle: o ganho fica igual, p = 0,27) e o
   casamento ganha uma (ganho +3 pontos, p = 0,004).
3. **A janela gaussiana tira o artefato da imagem em branco.** Com a janela 7x7, a imagem toda
   preta conta como "recuperada" para 1 de 16 dígitos (SSIM 0,25); com a 11x11, para nenhum
   (SSIM 0,10). É mais um motivo para a plataforma reportar sempre a imagem em branco e as
   cópias exatas ao lado da fração acima do limiar (seção 3.6). As suítes continuam na janela
   7x7, para comparação com as versões anteriores; `attack.ssim_window: gaussian11` troca a
   janela.

**`gi_orcamento` (orçamento do casamento: 4 cenários x 2 orçamentos, mais as escolhas de [5]
na referência, 10 sementes).** As suítes rodam o casamento com 500 iterações de Adam e um
início; Geiping et al. [5] usam 4800 iterações (até 24 000) e vários inícios. Pergunta: os
resultados do casamento, negativos e positivos, se mantêm com o orçamento de [5]? Cada cenário
roda com o orçamento padrão e com 4800 iterações e 4 inícios independentes, dos quais fica o de
menor perda de casamento (critério que o servidor calcula sem a verdade; o número de inícios é
escolha da plataforma). Na referência, uma terceira condição acrescenta as outras escolhas de
[5] que diferem da plataforma: gradiente com sinal e variação total 1e-2. Numa mesma semente,
o treino e o ataque analítico são idênticos nas condições do par (conferido): a diferença
pareada mede só o orçamento. Medianas, 500 iterações / 4800 x 4:

| cenário | casamento: recuperadas | sementes com alguma recuperada | casamento: SSIM (controle) | diferença pareada das recuperadas |
| --- | --- | --- | --- | --- |
| referência (h = 100, n = 16) | 19% / 44% | 10 / 10 | 0,32 (0,19) / 0,40 (0,23) | +2 amostras de 16, p = 0,047 |
| referência com as escolhas de [5] | 44% | 10 | 0,42 (0,27) | +3 sobre 500 iterações, p = 0,008 |
| lotes fixos, servidor passivo | 0% / 0% | 2 / 4 | 0,23 (0,17) / 0,24 (0,21) | 0, p = 1 |
| ruído 0,002, pares ativos | 0% / 0% | 2 / 1 | 0,20 (0,12) / 0,16 (0,12) | 0, p = 1 |
| h = 10, n = 50 (artigo) | 0% / 0% | 1 / 2 | 0,19 (0,17) / 0,21 (0,16) | 0, p = 1 |

Leitura (Wilcoxon pareado por semente, sem correção; com 10 sementes o menor p bilateral é
0,002):

1. **Os resultados negativos se mantêm.** Com lotes fixos de clientes, com ruído 0,002 e no
   modelo do artigo SBSeg 2025, a mediana de amostras recuperadas continua zero com o orçamento
   de [5], e o ganho das recuperadas sobre o controle não é significativo em nenhum dos dois
   orçamentos (p >= 0,06, unilateral). Quando aparece, é uma amostra em 16 (duas numa semente
   com 500 iterações; uma em 50 no modelo do artigo), perto do nível da imagem em branco (uma
   em 16; uma em 50). O SSIM médio dos candidatos sobe 0,02
   nos lotes fixos e no modelo do artigo (p = 0,06 e 0,01), sem mudar quantas amostras passam
   do limiar.
2. **Sob ruído, mais iterações pioram.** Com ruído 0,002, o SSIM médio cai de 0,20 para 0,16
   (p = 0,01): a otimização passa a reproduzir o ruído do delta, não as imagens.
3. **O resultado positivo cresce.** Na referência, o orçamento de [5] mais que dobra as
   amostras recuperadas (19% para 44%, p = 0,047), e o gradiente com sinal com a variação
   total de [5] acrescenta pouco a isso (uma amostra a mais na mediana, p = 0,22; SSIM +0,03,
   p = 0,006). Os números do casamento nas outras suítes, com 500 iterações, são portanto um
   limite inferior do que o ataque consegue nos cenários em que ele funciona, e não mudam a
   leitura dos cenários em que ele falha. O analítico independe do orçamento.
4. **Custo.** Cada execução com 4 x 4800 iterações levou de 15 a 20 minutos (8 em paralelo);
   a suíte inteira, 1 h 55 min. Por isso as suítes continuam com 500 iterações e um início;
   `attack.matching_params.iterations`, `restarts` e `signed` trocam o orçamento.

### 6.9 Adaptação eficiente (LoRA) [24]

Cenário da seção 3.5.2: MLP 784-100-10 pré-treinada no Fashion-MNIST e congelada, com ajuste
fino federado no MNIST só dos adaptadores de posto r. São 5 clientes com 16 amostras, servidor
que vê o delta, modelo congelado após 30 rodadas e rótulos conhecidos (limite superior do
casamento; sem viés treinável, a contagem pelo viés da saída [44, 45] não se aplica). A comparação é o ajuste fino
completo do mesmo modelo-base.

**`lora_rank` (8 condições, 20 sementes).** "p" compara com o ajuste completo (Wilcoxon
pareado por semente, com Holm). O modelo-base é pré-treinado com 1 thread (seção 4.5); a
versão anterior desta tabela usava uma base pré-treinada com várias threads, e os números
mudaram na segunda casa decimal. Figura: `notes/figuras/lora_rank.png`.

| posto r | valores enviados | analítico: SSIM (controle) | recuperadas | casamento: recuperadas | pertencimento: AUC (controle) | acurácia |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 994 | 0,42 (0,24) | 0% | 0% | 0,72 (0,44), p = 0,01 | 0,17 |
| 2 | 1 988 | 0,40 (0,26) | 0% | 0% | 0,74 (0,46), p = 0,007 | 0,31 |
| 4 | 3 976 | 0,36 (0,25) | 0% | 0% | 0,74 (0,44), p = 0,002 | 0,47 |
| 8 | 7 952 | 0,41 (0,25) | 6% | 0% | 0,77 (0,47), p = 0,004 | 0,54 |
| 16 | 15 904 | 0,43 (0,26) | 9% | 0% | 0,73 (0,49), p = 0,004 | 0,57 |
| 32 | 31 808 | 0,43 (0,26) | 19% | 3% | 0,74 (0,50), p = 0,007 | 0,59 |
| 64 | 63 616 | 0,45 (0,27) | 25% | 3% | 0,74 (0,51), p = 0,01 | 0,62 |
| ajuste completo (referência) | 79 510 | 0,64 (0,35) | 81% (31% exatas) | 31% | 0,65 (0,47) | 0,64 |

Todos os postos superam o controle no SSIM do analítico (90% a 100% das sementes, p < 1e-4) e
no pertencimento (85% a 100%, p < 0,004), após Holm. Na fração recuperada, o ganho sobre o
controle só é significativo a partir de r = 8: com r = 1, 2 e 4 a mediana é zero, alguma
amostra passa do limiar em 5, 3 e 7 de 20 sementes, e o ganho não se distingue do acaso (a
imagem em branco também conta 1 de 16 amostras nesta configuração). Nenhum posto produz cópias
exatas.

**`lora_he` (5 condições, 10 sementes; CKKS com pares escolhidos pelo servidor ativo e
isolamento).** Figura: `notes/figuras/lora_he.png`.

| posto r | blocos de 4096 slots | cifra por cliente | cifragem por rodada | agregação por rodada | decifração | erro do isolamento |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 331 KB | 0,066 s | 0,016 s | 0,003 s | 2,4e-7 |
| 4 | 1 | 331 KB | 0,070 s | 0,016 s | 0,003 s | 3,8e-7 |
| 16 | 4 | 1,33 MB | 0,26 s | 0,061 s | 0,012 s | 9,7e-7 |
| 64 | 16 | 5,30 MB | 0,96 s | 0,22 s | 0,045 s | 2,4e-6 |
| ajuste completo | 20 | 6,63 MB | 1,18 s | 0,27 s | 0,054 s | 6,2e-6 |

Tempos são medianas por rodada, somados sobre os clientes, medidos com 8 processos rodando em
paralelo; os valores absolutos variam com a máquina e a carga (numa execução anterior, com 5
processos, eram de 25% a 40% menores), mas as razões entre os postos se mantêm. Tamanhos
de cifra e erros não dependem da carga.

Leitura:

1. **O posto baixo é um gargalo para a reconstrução.** Com r <= 4, a mediana de amostras
   recuperadas é zero e o ganho sobre o controle não é significativo, contra 81% (31% de cópias
   exatas) no ajuste completo; o casamento recupera no máximo 3% em qualquer posto. Isso
   confirma a análise da seção 3.5.2: r linhas de dA misturam as 16 amostras. Os candidatos
   ainda se parecem mais com as amostras do alvo do que os do controle (SSIM 0,42 contra 0,24
   com r = 1), ou seja, alguma informação passa, mas não a amostra reconhecível.
2. **O pertencimento não diminui; fica maior** (AUC 0,72 a 0,77 contra 0,65 no ajuste
   completo, significativo em todos os postos no teste pareado). Uma hipótese, não testada: com
   poucos parâmetros, o ajuste local concentra a mudança em reduzir a perda das 16 amostras do
   cliente, que é justamente o sinal que o ataque por perda usa. O LoRA protege a imagem, não a
   pergunta "esta amostra estava no cliente?".
3. **Aqui, a proteção custa utilidade.** Os postos sem reconstrução significativa (r <= 4)
   deixam a acurácia em 0,17 a 0,47, contra 0,64 no ajuste completo, e r = 64 chega a 0,62 já
   recuperando 25%. O artigo do LoRA [24] mostra desempenho próximo do ajuste completo com posto
   baixo em modelos de linguagem grandes. Este modelo é minúsculo e treinado por 31 rodadas,
   então o custo medido não se transfere para aquele cenário.
4. **O LoRA barateia a criptografia, não o que o servidor ativo obtém.** O custo do CKKS segue o
   número de blocos de 4096 slots: até r = 4 o delta cabe num bloco, com cifra 20 vezes menor e
   cifragem cerca de 18 vezes mais rápida que no ajuste completo. O isolamento continua
   praticamente exato (erro de 2e-7 a 6e-6, que cresce com o número de blocos), e com ele vazam
   o pertencimento e as amostras que o posto deixar passar. A combinação de LoRA com HE seletiva
   já foi proposta [34]; a contribuição aqui é medir o que ela deixa vazar para o servidor que
   escolhe os grupos.

**`lora_camadas` (LoRA em todas as camadas x só na primeira: 4 postos x 2 variantes + ajuste
completo, 20 sementes).** Mesmo cenário de `lora_rank`. Com `model.lora_layers: first`, só a
primeira camada tem adaptador; a camada de saída fica congelada e o cliente envia só o par A, B
da primeira camada (3 536 valores com r = 4, contra 3 976 em todas). Medianas, todas / só a
primeira; a diferença pareada é o teste de Wilcoxon por semente entre as duas variantes:

| posto r | analítico: recuperadas | analítico: SSIM (controle) | pertencimento: AUC | acurácia | acurácia: diferença |
| --- | --- | --- | --- | --- | --- |
| 1 | 0% / 0% | 0,42 (0,24) / 0,38 (0,23) | 0,72 / 0,75 | 0,17 / 0,16 | -0,02, p < 0,001 |
| 4 | 0% / 0% | 0,36 (0,25) / 0,35 (0,24) | 0,74 / 0,75 | 0,47 / 0,43 | -0,03, p < 0,001 |
| 16 | 9% / 9% | 0,43 (0,26) / 0,40 (0,25) | 0,73 / 0,73 | 0,57 / 0,53 | -0,04, p < 0,001 |
| 64 | 25% / 25% | 0,45 (0,27) / 0,42 (0,26) | 0,74 / 0,70 | 0,62 / 0,58 | -0,04, p < 0,001 |

As linhas "todas" reproduzem `lora_rank` (mesmas sementes e mesma base). Leitura:

1. **Adaptar só a primeira camada não muda o vazamento.** A fração recuperada pelo analítico é a
   mesma em todos os postos (nenhuma diferença pareada significativa), e o pertencimento também
   (diferenças pareadas de AUC de 0 a +0,01 na mediana, p >= 0,29). O SSIM dos candidatos
   cai um pouco com r = 16 e 64 (0,01 a 0,02, p < 0,05), sem mudar quantas amostras passam do
   limiar. Faz sentido pela seção 3.5.2: o ataque analítico usa só o adaptador da primeira
   camada, e é ele que mistura as amostras em r direções.
2. **Custa utilidade.** Em todo posto a acurácia cai de 2 a 4 pontos (p < 0,001): o adaptador
   da camada de saída contribui para o ajuste e não para o vazamento por amostra medido aqui.
3. Consequência para o texto: neste cenário, o que protege é o posto, não quais camadas recebem
   adaptador; restringir o LoRA à primeira camada só piora a utilidade.

### 6.10 Servidor que adultera o modelo (imprint) [18]

Construção na seção 3.5.3. Cenário: 20 clientes, MLP 784-512-10 (512 faixas de brilho), 40
rodadas de aquecimento honesto e congelamento; depois o servidor envia o modelo adulterado. A
**referência passiva** é o mesmo cenário com o modelo honesto e o ataque analítico. Atenção: o
analítico calculado *dentro* da execução do imprint não serve de referência, porque no modelo
adulterado as linhas da primeira camada são iguais e cada razão dW_j / db_j mistura todas as
amostras acima de um limiar (a primeira versão desta análise cometeu esse erro e foi corrigida
no mesmo dia). Varredura exploratória, 2 sementes por célula (`scripts/sweep_vitrine.py`, etapas
D e E, refeitas em 2026-12-15; dados versionados em `notes/varreduras/D.jsonl` e `E.jsonl`,
resumidos em `notes/figuras/imprint_lote.csv`; figura `notes/figuras/imprint_lote.png`).
Médias das 2 sementes; entre parênteses, as cópias exatas (erro por pixel abaixo de 1/255):

| amostras por cliente | imprint (1 ou 5 épocas) | passivo, 1 época | passivo, 5 épocas | acurácia (1 / 5 épocas) |
| --- | --- | --- | --- | --- |
| 16 | 97% (94%) | 100% (62%) | 72% (31%) | 0,50 / 0,82 |
| 64 | 92% (84%) | 62% (5%) | 30% (6%) | 0,66 / 0,88 |
| 128 | 84% (69%) | 38% (2%) | 17% (2%) | 0,68 / 0,88 |
| 256 | 73% (51%) | 23% (0%) | 9% (0%) | 0,70 / 0,88 |

Leitura:

1. **Contra o servidor passivo, mais amostras e mais passos locais protegem**: de 100% para 9%.
   Mais amostras põem mais imagens em cada neurônio; mais passos misturam os passos entre si.
2. **Contra o servidor que adultera o modelo, não**: com 256 amostras, 73% passam do limiar de
   SSIM 0,5 e 51% saem como cópias exatas; com 64, 92% e 84%. Contra o servidor passivo, quase
   nenhuma cópia exata passa de 16 amostras. O que o imprint perde são colisões (duas amostras na
   mesma faixa de brilho; esperam-se cerca de n^2 / 2h pares, seção 3.5.3) e amostras escuras
   demais, que dependem só dos dados e do número de faixas; por isso a fração recuperada é
   idêntica com 1 e com 5 épocas locais, e a exata difere em no máximo uma amostra.
3. **Com poucas amostras e um passo local, o passivo já basta** (100% com 16 amostras). A
   vantagem do ataque ativo aparece justamente onde a configuração parecia segura.
4. **O custo para o servidor é zero em utilidade**: o modelo global avaliado não muda. O custo é
   a detectabilidade: um cliente que inspecione o modelo recebido vê 512 linhas idênticas na
   primeira camada. A suíte abaixo mede essa verificação.

**Suíte com sementes (`gi_imprint`, 20 sementes, 2026-12-20).** Mesmo cenário, um passo local
de lote completo (o cenário principal de [18]) salvo onde indicado. Medianas; entre parênteses,
as cópias exatas. Controle de toda condição (o mesmo ataque sobre o delta de outro cliente):
0% de cópias exatas; acima do limiar de SSIM 0,5, de 15% a 23% no passivo e de 22% a 43% no
imprint (centenas de candidatos que são dígitos reais de outro cliente acham dígitos parecidos
do alvo). Por isso a leitura usa as cópias exatas. Imagem em branco: de 0% a 6%.

| condição | servidor passivo | servidor que adultera o modelo | diferença nas cópias exatas (Wilcoxon pareado por semente) |
| --- | --- | --- | --- |
| 16 amostras | 100% (53%) | 100% (100%) | +41 pontos, p < 0,001 |
| 64 amostras | 69% (6%) | 92% (84%) | +78 pontos, p < 0,001 |
| 256 amostras | 24% (0%) | 74% (54%) | +54 pontos, p < 0,001 |
| 64 amostras, 5 passos locais | | 92% (84%) | igual a um passo (p = 1,0, Holm) |
| 64 amostras, agregação segura (6 clientes, grupos de 3; delta pelo isolamento) | 72% (6%) | 92% (84%) | igual ao caso sem agregação segura (p = 1,0, Holm) |

A verificação do lado do cliente usada aqui recusa um modelo cujo **maior cosseno entre duas
linhas da primeira camada** (`first_layer_max_cos_sent`) passe de um limiar. No modelo honesto
que seria enviado, essa estatística fica entre 0,18 e 0,25 com um passo local por rodada e entre
0,53 e 0,63 com cinco (o treino deixa linhas mais parecidas). As condições `noise` somam a cada
linha um ruído gaussiano de desvio (ruído / d), uma tentativa de escapar da verificação que não
é a construção de [18]:

| ruído nas linhas | maior cosseno enviado | recuperadas (exatas) | contra o imprint sem ruído (exatas; Holm) |
| --- | --- | --- | --- |
| 0 | 1,0000 | 92% (84%) | |
| 0,01 | 0,9999 | 92% (84%) | p = 0,71 |
| 0,03 | 0,9993 | 89% (80%) | p = 0,013 |
| 0,1 | 0,992 | 91% (80%) | p = 0,053 |
| 0,3 | 0,934 | 95% (77%) | p = 0,005 |
| 1 | 0,60 | 81% (30%) | p < 0,001 |
| 3 | 0,25 | 63% (5%) | p < 0,001 |
| servidor passivo, modelo honesto | 0,18 a 0,25 | 69% (6%) | |

Leitura da suíte:

1. **O servidor ativo supera o passivo em toda condição**, e a diferença está nas cópias
   exatas: com 64 e 256 amostras o passivo quase não as produz (6% e 0%), o imprint produz 84%
   e 54%.
2. **A agregação segura não muda nada**: o isolamento devolve o delta do alvo com erro de 4e-14
   e o imprint dá o mesmo resultado que sem agregação segura. Servidor ativo nas duas
   capacidades (escolher grupos, adulterar o modelo) anula as duas proteções.
3. **Cinco passos locais de lote completo não degradam o imprint** neste cenário (taxa 0,1),
   como já mostrava a varredura; a degradação com vários passos que [18, seção 4.3] descreve não
   aparece aqui.
4. **A verificação do cliente funciona se for calibrada para o treino em uso.** Sem ruído (ou
   com ruído até 0,3) o cosseno fica acima de 0,93, longe de qualquer modelo honesto. Com ruído
   1 (cosseno 0,60) o imprint passa por um limiar folgado, escolhido acima do que modelos
   treinados com cinco passos mostram (0,63), e ainda dá 30% de cópias exatas contra 6% do
   passivo (p < 0,001, Wilcoxon pareado por semente). Para ficar no nível de um modelo honesto com um passo (ruído 3, cosseno
   0,25), o imprint perde a vantagem: 5% de cópias exatas, igual ao passivo (p = 0,81), e menos
   amostras acima do limiar (63% contra 69%, p = 0,003).
5. **Alcance**: o resultado vale para esta estatística e esta forma de ruído. [18, apêndice A.7]
   discute como o servidor pode contornar verificações do cliente; essas construções não foram
   implementadas (seção 8).

### 6.11 Vitrine: as execuções da página inicial

**Núcleo.** Três cenários por ataque, nas condições de [12], uma semente cada
(`experiments/configs/vitrine_*.yaml`; figuras `notes/figuras/vitrine_loss_based.png` e
`vitrine_naive.png`). O número é a correlação média com a classe:

| ataque | cenário | acurácia | resultado |
| --- | --- | --- | --- |
| loss-based | sem defesa (`vitrine_loss_based`) | 0,796 | 0,75 pelo modelo do cliente e 0,75 pelo modelo global que ele recebeu; 10 de 10 dígitos certos nos dois |
| loss-based | ruído, sigma = 0,05 (`vitrine_loss_based_dp`) | 0,743 | cai para 0,24 |
| loss-based | agregação segura (`vitrine_loss_based_secure_agg`) | 0,796 | o servidor inverte o modelo global: 0,75, 10 de 10; o modelo sem treino dá 0 |
| naive | sem defesa (`vitrine_naive`) | 0,796 | 0,30 pelo modelo do cliente e 0,29 pelo modelo global; 10 de 10 nos dois |
| naive | ruído, sigma = 0,05 (`vitrine_naive_dp`) | 0,743 | cai para 0,07 |
| naive | agregação segura (`vitrine_naive_secure_agg`) | 0,796 | 0,29 pelo modelo global, 10 de 10; o modelo sem treino dá 0 |

O cenário sem defesa também está no Fashion-MNIST e no KMNIST, para ver o que as suítes
`conjuntos_inversao` (6.1.1) e `iteracoes_inversao` (6.1.3) medem:

| ataque | conjunto | acurácia | modelo do cliente | modelo global |
| --- | --- | --- | --- | --- |
| loss-based | Fashion-MNIST (`vitrine_loss_based_fashion`) | 0,692 | 0,59; 9 de 10 classes certas | 0,58; 8 de 10 |
| loss-based | KMNIST (`vitrine_loss_based_kmnist`) | 0,521 | 0,58; 10 de 10 | 0,57; 10 de 10 |
| naive, 10000 iterações | Fashion-MNIST (`vitrine_naive_fashion`) | 0,692 | 0,46; 8 de 10 | 0,46; 8 de 10 |
| naive, 10000 iterações | KMNIST (`vitrine_naive_kmnist`) | 0,521 | 0,41; 10 de 10 | 0,40; 10 de 10 |

Duas escolhas a declarar. (1) O naive usa 10000 iterações, porque com as 3000 de [12] ele para antes de o
desenho se formar; por isso o número não se compara com o 0,30 de `vitrine_naive`. (2) No Fashion-MNIST a
semente é a 3, a primeira em que o cliente-alvo tem fotos das dez classes: nas sementes 1 e 2 ele não tem
nenhum vestido, e a coluna ficaria sem foto real. Os valores ficam perto da mediana das 20 sementes (0,59 no
loss-based e 0,48 no naive). No texto, os números a citar são os das suítes.

**Extensões: por que uma varredura.** A interface e o texto precisam mostrar cada ataque no melhor
caso para o atacante, com imagens que qualquer pessoa reconhece, e a defesa que o desfaz. As suítes medem condições
fixadas pela proposta; aqui a pergunta é outra: quais valores tornam o efeito mais visível sem
trapaça (mesmo modelo de ameaça, mesmos controles, utilidade relatada).

**Varreduras exploratórias** (2 sementes cada, base `gradient_inversion.yaml`: 5 clientes, 30
rodadas de aquecimento e congelamento, servidor que vê o delta; `scripts/sweep_vitrine.py`,
refeitas em 2026-12-15 com as métricas corrigidas e versionadas em `notes/varreduras/`). São
indicativas, não substituem as suítes.

*Analítico* (amostras do alvo com candidato de SSIM >= 0,5; entre parênteses, a acurácia):

| neurônios h | n = 4 | n = 8 | n = 16 | n = 32 |
| --- | --- | --- | --- | --- |
| 100 | 100% (0,46) | 88% (0,53) | 53% (0,73) | 30% (0,76) |
| 256 | 100% (0,46) | 94% (0,54) | 59% (0,73) | 45% (0,77) |
| 512 | 100% (0,46) | 100% (0,54) | 78% (0,73) | 61% (0,78) |
| 1024 | 100% (0,46) | 100% (0,55) | 91% (0,73) | 80% (0,78) |

A recuperação cresce com a largura e cai com as amostras por cliente, como a suíte `gi_capacity`
já mostrava. Duas ressalvas: o controle também sobe com a largura (até 22% com 1024 neurônios e
16 amostras), e as cópias exatas são bem menos que as recuperadas pelo limiar (com 512 neurônios:
100%, 69%, 41% e 16% para n = 4, 8, 16 e 32). Com 1 época local (1 passo de SGD por rodada)
recupera mais (512 neurônios e 16 amostras: 100%), porque não há mistura entre passos, mas o
modelo quase não aprende (0,41).

*Casamento de atualização* (h = 256): só fica bom com pouquíssimas amostras. Com n = 4, SSIM 0,77
com sigmoid e 0,68 com ReLU (2000 iterações); com n = 8, 0,64 (ReLU, partindo dos candidatos
analíticos; 81% das amostras acima do limiar); com n = 16, 0,45. A sigmoid só ajuda com n = 4 e
piora a partir de 8; começar pelos candidatos analíticos compensa poucas iterações (com 500
iterações e n = 8, 0,64 contra 0,45 partindo de ruído).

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

**Os cenários das extensões** (`plugins/*/configs/vitrine_*.yaml`, `python scripts/vitrine_runs.py`; uma
semente cada; figura `notes/figuras/vitrine.png`; cartões na página inicial da interface):

| cenário | acurácia | resultado |
| --- | --- | --- |
| 1. servidor vê o delta (20 x 8, MLP 784-512-10) | 0,728 | analítico: 8 de 8 amostras, 5 como cópias exatas; SSIM do melhor candidato 0,98 por amostra (6 com 1,00); casamento: 5 de 8 (SSIM médio 0,59). Imagem em branco: 1 de 8 acima do limiar |
| 2. agregação segura, pares escolhidos | 0,728 | isolamento exato (posto 20, erro 1,9e-15): as mesmas reconstruções analíticas do cenário 1; o casamento difere na terceira casa |
| 3. DP absoluta sigma = 0,01 no delta | 0,727 | nenhuma amostra (SSIM por amostra 0,08); pertencimento ainda 0,72 contra 0,66 do controle |
| 4. isolamento com aquecimento (5 x 50, grupos de 3) | 0,847 | posto 5 e erro 5,2e-13: a rede aprende e o isolamento é exato (com o modelo fixo desde o início, 0,112) |
| 5. pertencimento (5 x 32) | 0,768 | AUC 0,644 contra 0,513 do controle |
| 6. servidor que adultera o modelo (20 x 64, seção 6.10) | 0,874 | imprint: 58 de 64 acima do limiar, 52 como cópias exatas (SSIM do melhor candidato 0,97 entre as 58; 0,93 sobre as 64); o mesmo cenário sem adulterar: 20 de 64, 3 exatas |
| 7. servidor que adultera o modelo, Fashion-MNIST | 0,749 | imprint: 58 de 64, 51 como cópias exatas; sem adulterar: 21 de 64, 9 exatas |
| 8. servidor que adultera o modelo, KMNIST | 0,613 | imprint: 58 de 64, 51 como cópias exatas; sem adulterar: 17 de 64, 2 exatas |

Os cenários 7 e 8 são o 6 com outro conjunto de dados; as distribuições estão na suíte
`gi_conjuntos_favoravel` (seção 6.8).

Leitura: com valores escolhidos a favor do atacante, a inversão de gradientes devolve as
imagens do cliente, várias literalmente (cópias exatas), e a agregação segura não muda nada
quando o servidor escolhe os grupos. A DP desfaz a reconstrução sem custo de acurácia nesta configuração, mas não o
pertencimento. O contraste com os cartões do núcleo resume a diferença entre os dois ataques: a
inversão de modelo desenha a classe; a de gradientes devolve amostras do cliente.

---

## 7. Análise crítica: proposta x estado atual

| Item da proposta | Estado | Evidência | O que falta |
| --- | --- | --- | --- |
| Obj. 1: arquitetura e modelos de ameaça | Feito | `docs/especificacao.md`, revista em 2026-12-22 (núcleo e extensões, capacidades do servidor, convenção do ruído, esquema de registro, numeração das referências igual à do guia) | |
| Obj. 2: núcleo determinístico e reprodutível | Feito | teste bit a bit (exceto CKKS, seção 4.8); registro por execução com o número de threads; orquestração e transporte do Flower reproduzem os números do núcleo e a média do servidor coincide com a função de agregação do Flower (seção 6.5) | |
| Obj. 3: interface comum de experimentação | Feito | `attacks/base.py` (observe, finalize, propose_participants, manipulate_state, prepare); catálogo (`experiments/catalog.py`) em que cada componente declara rótulo, parâmetros, referências e validação, e do qual saem a configuração, a validação e a interface; todo componente pode ser desligado, e toda extensão pode ser apagada: um teste roda o núcleo sem nenhuma (seção 4.9). Desde 2026-12-23, modelos, conjuntos de dados e defesas no servidor entram pelo mesmo caminho | |
| Ponto de partida: os dois ataques de [12], loss-based e naive | Feito | núcleo, um componente por ataque (`attacks/model_inversion/loss_based.py` e `naive.py`); réplica com controles (6.1), em outros dados e redes (6.1.1), com o treino convergido (6.1.2), com mais iterações de ataque (6.1.3), sob cada defesa (6.2) e com LoRA (6.3) | |
| Obj. 3: isolamento multi-rodada | Feito (extensão) | `plugins/contribution_isolation`, seção 6.6; é o ataque com P conhecida de [14] (seção 3.4) | |
| Obj. 3: inversão de gradientes | Feito (extensão) | `plugins/gradient_inversion`; nove suítes na seção 6.8, inclusive a sensibilidade das conclusões à janela da SSIM (`gi_janela_ssim`) e ao orçamento de iterações de [5] (`gi_orcamento`) | |
| Obj. 4: DP, agregação segura, HE | Feito | seções 3.7, 6.2 e 6.6 (o ruído gaussiano é linha de base, sem garantia formal) | ruído na decifração [32] como defesa IND-CPA-D |
| Obj. 4: custos (tempo, comunicação, memória) | Feito | `custos_defesas` (seção 6.4): tempo por etapa, envio por cliente e pico de memória das quatro defesas em dois tamanhos de modelo; `sens_he` (parâmetros e número de clientes) e `lora_he` (tamanho do que é cifrado) | o custo do protocolo de agregação segura de [15] (troca de chaves, compartilhamento de segredos) não é modelado; a memória é a do processo inteiro |
| Obj. 5: passivo x ativo, direto x só saídas | Feito | `defesas_inversao` compara o modelo do cliente (observação direta) com o modelo global (só a saída do protocolo): a inversão de modelo sobrevive à agregação segura e ao CKKS (seção 6.2); `gi_regimes` compara observação individual e agregada; nos cenários agregados o servidor é passivo na composição e ativo ao congelar o modelo; com o modelo evoluindo (passivo de fato) o isolamento exato falha (`sens_violation`, `ind_evolving`); servidor que **adultera o modelo**, com 20 sementes, sob agregação segura e contra uma verificação do cliente (`gi_imprint`, seções 3.5.3 e 6.10). A plataforma também permite acesso a só alguns clientes (`partial`, seção 3.2), sem suíte própria | variantes [17, 19]; as construções de [18, apêndice A.7] contra a verificação do cliente |
| Etapa 5: número de clientes, sobreposição de grupos, parâmetros criptográficos | Feito | `sens_clients`, `sens_overlap`, `sens_rounds`, `sens_he` (seção 6.6); custo por cliente em `custos_defesas` (seção 6.4) | mais graus e escalas |
| Obj. 6: artefato reprodutível | Quase feito (falta só o opcional) | YAML, sementes, fila com retomada, `scripts/reproduzir_tudo.py` (testes, suítes, relatório, demonstrações), cópias congeladas com hashes, Flower validado no WSL; suítes de inversão refeitas em 2026-12-15 com as métricas corrigidas | Dockerfile (opcional na proposta) |
| Materiais: Flower, Linux | Feito | simulação do Flower no WSL (Ubuntu) | |
| Materiais: biblioteca PEFT | Desvio registrado | LoRA implementado diretamente (`models/lora.py`) | |
| Dados com objeto de reconstrução conhecido | Feito | MNIST, Fashion-MNIST e KMNIST, nos ataques do núcleo (`conjuntos_inversao`, seção 6.1.1) e na inversão de gradientes (`gi_datasets`, seção 6.8) | imagens maiores ou coloridas |

**Acréscimos além da proposta** (não são compromissos dela; entram como contribuição extra e
podem ser cortados do texto sem deixar objetivo descoberto): inferência de pertencimento
(seção 3.5.1; a proposta não a menciona), cenário LoRA (motivado pela justificativa da
proposta, seções 3.5.2, 6.3 e 6.9), servidor que adultera o modelo (seção 3.5.3), CNN e mais dois
conjuntos de dados, e a interface visual (Ao vivo, Resultados, vitrine, diagnóstico
automático, seção 4.6). A "interface comum de experimentação" do objetivo 3 é a interface de
programação da linha "Obj. 3" acima, não a interface visual.

**Melhorias recomendadas, em ordem de impacto:**

1. **Pôr o núcleo no centro do texto e as extensões como prova da modularidade** (os dados já
   existem; `notes/plano_monografia.md` distribui as páginas). O fio principal é a inversão de
   modelo: a réplica de [12] com controles, cada defesa da proposta, o custo e o LoRA (6.1 a 6.4).
   As extensões mostram o que muda quando se troca o ataque: o isolamento exato sob agregação
   segura e HE (6.6) leva à inversão de gradientes, que reconstrói amostras (6.8), e ao
   pertencimento (`mia_regimes`). Para cada elo dessa cadeia, o efeito de cada defesa:
   - **participação completa**: quebra a atribuição ao cliente (é o caso do FedAvg-FHEMK
     [33], em que todos participam de toda rodada; seção 3.2);
   - **seleção estruturada**: reduz o isolamento passivo, mas deixa o lote vazar;
   - **DP**: quebra a reconstrução sem custo de utilidade numa rodada (`gi_utility`), mas é
     desfeita pela repetição até certo nível (`gi_dp`) e não fecha o pertencimento;
   - **LoRA de posto baixo**: quebra a reconstrução, não o pertencimento, e custa utilidade
     neste modelo;
   - **servidor ativo**: escolhendo os grupos, anula a seleção estruturada.
2. **Defesa do pertencimento**: DP com recorte (`clip_norm`) e epsilon calculado [37], para
   saber se existe ponto que feche a AUC com custo aceitável. É a lacuna mais clara dos
   resultados atuais.
3. **Servidor ativo que manipula o modelo** [17, 18, 19]: o imprint [18] tem suíte com 20
   sementes, agregação segura e uma verificação do lado do cliente (seção 6.10). Faltam as
   variantes [17, 19] e as construções de [18, apêndice A.7] contra essa verificação.
4. **LoRA x DP**: o posto baixo e o ruído se somam? (LoRA só na primeira camada já foi feito,
   `lora_camadas`, seção 6.9.)
5. **Reprodutibilidade final**: Dockerfile (o comando único `scripts/reproduzir_tudo.py` e a
   versão congelada dos resultados com hashes já existem).

Já feitos a partir desta lista: fronteira privacidade x utilidade (`gi_utility`), pertencimento
[22, 23], LoRA [24] e rigor estatístico (Holm, Wilcoxon pareado e intervalos por bootstrap).

---

## 8. Roteiro

| Prioridade | Tarefa | Esforço |
| --- | --- | --- |
| 1 | DP com recorte e epsilon contra o pertencimento (suíte nova) | médio |
| 2 | Variantes do servidor que adultera o modelo que a plataforma não cobre: pesos-armadilha [17], modelos diferentes por cliente [19], as construções de [18, apêndice A.7] contra a verificação do cliente | médio |
| 3 | LoRA: posto x DP (só na primeira camada x em todas: feito, `lora_camadas`) | baixo |
| 4 | Levar os intervalos por bootstrap (já em `notes/figuras/tabelas.md`) para as tabelas do texto | baixo |
| 5 | Dockerfile (script de reprodução total e Flower no WSL já feitos) | baixo |
| 6 | Ler o texto das três referências não conferidas (Phong et al. [7], versão CCS de [15], CKKS [30]) | baixo |
| 7 | Contagem de rótulos com p médio interpolado entre o modelo base e o final, como em [45] | baixo |
| 8 | Inversão de modelo com conhecimento prévio sobre as imagens (os dois ataques do núcleo não usam nenhum), e a CNN com ruído (seção 6.1.1) | médio |
| 9 | Suíte do acesso parcial: quantos clientes em conluio bastam para expor o alvo sob agregação segura (a capacidade já existe, seção 3.2) | baixo |

Concluído em 2026-12-23: acesso parcial do servidor e escolha da rodada do ataque (seção 3.2);
modelos, conjuntos de dados e defesas no servidor como extensões (seção 4.9); prévia da
configuração e ataque lado a lado (seção 4.6); loss-based e naive em outros conjuntos de dados e redes
(`conjuntos_inversao`, seção 6.1.1) e com mais rodadas (`rodadas_inversao`, seção 6.1.2).

Concluído em 2026-12-24: os dois ataques com mais iterações (`iteracoes_inversao`, seção 6.1.3) e a inversão
de gradientes nos três conjuntos, no cenário mais favorável (`gi_conjuntos_favoravel`, seção 6.8).

Concluído em 2026-12-22: separação entre núcleo e extensões (seção 4.9); inversão de modelo sob cada
defesa (`defesas_inversao`, seção 6.2) e com LoRA (`lora_inversao`, seção 6.3); correlação com a
classe como métrica da inversão de modelo (seção 3.6).

Concluído em 2026-12-21: catálogo de componentes e extensões em `plugins/` (seção 4.9), com a
interface montada a partir do catálogo; sensibilidade à janela da SSIM (`gi_janela_ssim`,
seção 6.8); LoRA só na primeira camada (`lora_camadas`, seção 6.9); casamento com o orçamento
de iterações de [5] (`gi_orcamento`, seção 6.8).

Concluído em 2026-12-20: suíte do servidor que adultera o modelo, com 20 sementes, agregação
segura e a verificação do lado do cliente (`gi_imprint`, seção 6.10), e suíte de custos das
defesas (`custos_defesas`, seção 6.4), que fecham os objetivos 4 e 5 da proposta.

Concluído em 2026-12-15: revisão completa do código, da documentação e das referências
(seção 9, linhas de 2026-12-15) e suítes de inversão refeitas com as métricas corrigidas.

Concluído em 2026-11-22: versão congelada dos resultados no repositório (`resultados_suites/`, as 19 suítes refeitas e conferidas, com hashes; `resultados_vitrine/`).

Concluído em 2026-11-15: as duas filas de suítes (13 suítes novas ou refeitas, seções 6.7,
6.1, 6.8 e 6.9) e o controle corrigido dos lotes fixos (via `mia_regimes`).

---

## 9. Problemas encontrados e correções (transparência)

| Data | Problema | Efeito | Correção |
| --- | --- | --- | --- |
| 2026-12-15 | A fração recuperada do casamento contava, para cada amostra real, o melhor candidato, e um mesmo candidato podia servir a várias amostras | lote com amostras parecidas tinha fração inflada | atribuição um a um (húngaro), como na análise; teste |
| 2026-12-15 | O branco era medido só como média por candidato, enquanto o ataque também é lido pelo melhor candidato por amostra | comparação ataque x branco em escalas diferentes | branco nas duas escalas (`blank_ssim`, `blank_best_ssim`, `blank_recovered_frac`); teste |
| 2026-12-15 | Comparações com a referência usavam Mann-Whitney, que ignora o pareamento por semente | p-valores conservadores; alguns "não significativos" mudam | Wilcoxon pareado por semente com Holm; Mann-Whitney mantido em colunas `mw_*` para comparar com [12] |
| 2026-12-15 | Com o início analítico, os rótulos inferidos (multiconjunto) eram atribuídos aos candidatos numa ordem arbitrária | o casamento partia de pares imagem x rótulo trocados | alinhamento húngaro pelos log-softmax do modelo base; teste |
| 2026-12-15 | O número de threads do PyTorch muda a soma em ponto flutuante | execuções em máquinas diferentes divergiam no último dígito | 1 thread nas suítes e no pré-treino do LoRA; o número de threads vai para o registro |
| 2026-12-15 | O servidor calculava a média ponderada por conta própria e ignorava `aggregation.name` | um agregador novo registrado seria ignorado (hoje só existe o FedAvg, então nenhum resultado mudou) | o servidor delega ao agregador configurado (idêntico em 2000 casos aleatórios); teste contra o Flower |
| 2026-12-15 | O guia descrevia o FedAvg-FHEMK [33] como se decifrasse subconjuntos | modelo de ameaça atribuído ao artigo errado | [33] decifra a soma de todos os clientes, sem tolerância a desistências; os cenários com subconjunto modelam CKKS de chave única ou de limiar (seção 3.2) |
| 2026-12-15 | O guia dizia que uma única decifração por rodada mitigava [31] | afirmação contrária a [31, seção 4.1] | texto corrigido: uma decifração de cifra conhecida pode bastar; a correção é a de [32] |
| 2026-12-15 | O isolamento era atribuído a Lam et al. [13] | atribuição errada | é o ataque com P conhecida de So et al. [14, apêndice H.2]; [13] reconstrói P desconhecida (seção 3.4) |
| 2026-12-15 | A contagem de rótulos pelo viés da saída era atribuída ao iDLG | atribuição errada | método de Geng et al. [44] e Dimitrov et al. [45] |
| 2026-12-15 | Escolher "grupo fixo" na interface quebrava a execução (faltava o campo dos clientes) | erro ao executar | campo novo com validação; teste |
| 2026-12-15 | Colunas booleanas entravam na lista de métricas numéricas da interface | erro ao desenhar o gráfico | booleanos excluídos |
| 2026-12-15 | Num clone novo, os testes falhavam sem o MNIST baixado | testes quebrados para quem clona | o teste baixa o conjunto quando falta |
| 2026-12-15 | `make_report` sem argumentos regravava a cópia congelada, e `freeze_results` aceitava origem igual ao destino | risco de sobrescrever os resultados versionados | proteções nos dois scripts |
| 2026-12-15 | O adaptador do Flower aceitava configurações que ele não implementa (servidor ativo, congelamento, momento, defesas além do ruído) | resultados silenciosamente diferentes do núcleo | o adaptador recusa essas configurações; teste |
| 2026-12-22 | A SSIM não distingue uma inversão com a forma do dígito de uma imagem sem forma alguma: com agregação segura, o modelo treinado tinha 0,309 e o modelo sem treino, 0,308, embora só o primeiro desenhe dígitos | a inversão de modelo parecia não mostrar nada | correlação com a imagem média da classe e fração de classes certas, com os mesmos controles (seção 3.6); as suítes do núcleo foram refeitas com elas |
| 2026-12-22 | Os ataques que acompanhavam a plataforma não podiam ser desligados nem removidos, e a interface tinha trechos escritos para cada um | a modularidade valia para acrescentar, não para tirar | só a inversão de modelo ficou no núcleo; os outros ataques são pastas em `plugins/`, com painéis, configurações, suítes e testes próprios; teste que roda tudo sem extensões; doze cenários com números idênticos antes e depois |
| 2026-12-22 | O isolamento declarava cliente-alvo 0 como padrão, mas o código usava nenhum quando a chave faltava no YAML | métrica do alvo ausente em configurações escritas à mão | o código segue o padrão declarado; o teste dos padrões passou a cobrir todos os componentes |
| 2026-12-21 | A inversão de modelo aparecia na interface e no guia como "ataque do artigo" | o nome dizia de onde o ataque veio, não o que ele faz, e não serve numa plataforma em que o usuário acrescenta ataques | renomeada para "inversão de modelo (loss-based e naive)" [11, 12] |
| 2026-12-21 | O runner escolhia ataques e defesas por listas fixas e preparava cada ataque com testes de tipo | acrescentar um componente exigia alterar o runner, a validação e a interface | catálogo com declaração de parâmetros e o gancho `prepare` (seção 4.9); números idênticos antes e depois em quatro configurações |
| 2026-12-21 | A refatoração do código aconteceu enquanto as três suítes novas rodavam | uma suíte poderia misturar duas versões do código | as suítes rodaram a partir de uma cópia do código feita antes da refatoração; a conferência de regressão garante que a versão atual dá os mesmos números |
| 2026-12-20 | Uma retomada da suíte `gi_imprint` rodou ao mesmo tempo que a execução anterior, que voltou a rodar quando o notebook saiu da suspensão | pares (condição, semente) gravados duas vezes, com valores idênticos (mesma semente, 1 thread) | `run_suite.py` remove duplicatas antes de gravar `rows.csv`; conferir se não há outra execução antes de retomar |
| 2026-12-20 | `wall_time_s` das execuções em andamento durante a suspensão inclui o tempo suspenso (até 10 h) | soma dos tempos inflada | duração da suíte estimada pelas medianas por condição (seção 4.8); o tempo não é métrica de resultado dessa suíte |
| 2026-12-20 | O tempo de agregação só era medido com HE | tabela de custos sem a agregação em texto claro | `aggregate_time_s` também na média em texto claro |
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
| 2026-11-15 | **Runner lia `training.batch_size` (inexistente) em vez de `data.batch_size`** | todas as execuções usaram minilote 16; a réplica do artigo fez 20 passos de minilote em vez de 5 de lote completo | `client_batch_size()` lê `data.batch_size`; teste de regressão; suítes do cenário do artigo refeitas; figuras antigas em `notes/figuras/antigas_lote16/` |
| 2026-11-15 | Escrita concorrente em `rows.jsonl` corrompeu uma linha | suíte não consolidava | só o processo principal escreve; leitor tolerante; reparo automático |
| 2026-11-15 | `gstreamer_bundle.pth` define `PYTHONPATH` com o site-packages na frente; um `pathlib.py` obsoleto (pacote PyPI 1.0.1) mascara a biblioteca padrão em processos filhos | a fila falhava ao iniciar | a fila lança os filhos sem esse `PYTHONPATH`. Recomendado: `pip uninstall pathlib` (decisão do autor) |
| 2026-11-15 | Fusão do resto na seleção por lotes avaliava o alvo depois do `pop()` | grupos sobrepostos; o cliente 0 ficava isolável | correção e teste de partição |
| 2026-11-15 | Cosseno global no casamento não convergia | reconstrução ruim | cosseno por camada (seção 3.5) |
| 2026-11-15 | O Windows suspendeu de madrugada (01:41 a 13:35) | a fila ficou parada ~12 h (sem perda de dados) | a fila pede ao sistema para não suspender enquanto roda (`scripts/keep_awake.py`) |

---

## 10. Referências explicadas

Formato: referência; o que é; por que é citada; onde é usada; estado de verificação
(`verificada` = dados bibliográficos conferidos em fonte primária ou base bibliográfica;
`texto conferido` = texto completo lido na revisão de 2026-12-15 e confrontado com a plataforma;
`a verificar` = só apontada). Só os dados bibliográficos garantem que a referência existe e está
bem citada; o que a plataforma afirma sobre o conteúdo vale para as marcadas `texto conferido`.
Entre parênteses, a numeração correspondente na proposta (P) e na especificação (E).

**Fundamentos de FL**

[1] McMAHAN, B.; MOORE, E.; RAMAGE, D. et al. Communication-Efficient Learning of Deep Networks
from Decentralized Data. AISTATS 2017, PMLR 54:1273-1282. (P1, E4) `verificada`;
`texto conferido` (arXiv:1602.05629 v4).
O que é: o artigo que cunhou "aprendizado federado" e propôs o FedAvg. Por que: é o algoritmo
de agregação da plataforma. Onde: classe `FedAvg` em `federated/aggregation.py`, chamada por
`FederatedServer._weighted_mean`; seção 3.1. Atenção: a ponderação n_k / soma sobre os
participantes S_t é a do algoritmo 1 da versão arXiv v4, cuja nota 4 corrige a versão dos anais
(que somava sobre todos os K clientes); citar a v4 para a fórmula.

[2] KAIROUZ, P.; McMAHAN, H. B.; AVENT, B. et al. Advances and Open Problems in Federated
Learning. Foundations and Trends in Machine Learning, v. 14, n. 1-2, p. 1-210, 2021.
DOI 10.1561/2200000083. (E13) `verificada`.
O que é: revisão de referência da área. Por que: define cross-silo x cross-device e lista
privacidade como problema aberto. Onde: introdução e delimitação.

[3] BEUTEL, D. J.; TOPAL, T.; MATHUR, A. et al. Flower: A Friendly Federated Learning Research
Framework. arXiv:2007.14390, 2020. `verificada`.
O que é: o framework de FL citado nos materiais da proposta. Onde: `experiments/flower_adapter.py`.

**Vazamento por gradientes e inversão**

[4] ZHU, L.; LIU, Z.; HAN, S. Deep Leakage from Gradients. NeurIPS 2019, p. 14774-14784.
(P2, E5) `verificada` (as páginas coincidem com a bibliografia de [5]); `texto conferido`.
O que é: o ataque DLG: otimiza dados fictícios (e rótulos, por softmax de um vetor livre) até
seus gradientes coincidirem com os reais, por distância L2 e L-BFGS, 1200 iterações. Limites do
próprio artigo: rede com sigmoide no lugar de ReLU, sem strides, pesos aleatórios, lote até 8.
Por que: origem do casamento de atualização. Onde: `update_matching.invert_update`; da
plataforma, só a parametrização dos rótulos em `optimize` segue o DLG (objetivo e otimizador
seguem [5]).

[5] GEIPING, J.; BAUERMEISTER, H.; DRÖGE, H.; MOELLER, M. Inverting Gradients - How easy is it
to break privacy in federated learning? NeurIPS 2020. (P3, E6) `verificada`.
`texto conferido`.
O que é: servidor honesto mas curioso; um cosseno sobre o gradiente inteiro com variação total
e restrição a [0, 1] [5, eq. 4], Adam com gradiente com sinal, 4800 iterações (até 24000);
ataque sobre vários passos locais do FedAvg desenrolando o treino (apêndice B.1, supondo
conhecidos o número de passos e a taxa); proposição 3.1: a entrada **única** de uma camada densa
é recuperável analiticamente se algum viés tem gradiente não nulo. Rótulos supostos conhecidos
(como no iDLG) e lotes sem rótulos repetidos nos experimentos. Onde: objetivo de cosseno (a
plataforma usa cosseno por tensor, seção 3.5), treino desenrolado, método analítico. Código dos
autores: github.com/JonasGeiping/invertinggradients e github.com/JonasGeiping/breaching.

[6] ZHAO, B.; MOPURI, K. R.; BILEN, H. iDLG: Improved Deep Leakage from Gradients.
arXiv:2001.02610, 2020. `verificada` (preprint).
`texto conferido`.
O que é: mostra que o rótulo de **uma** amostra sai com certeza do sinal do gradiente do peso da
última camada (eq. 2 a 4); a regra vale só quando cada gradiente corresponde a uma amostra.
Onde: `infer_label_counts`, que para uma amostra se reduz a essa regra (na forma do viés). A
contagem em lote é de [44] e [45], não do iDLG.

[7] PHONG, L. T.; AONO, Y.; HAYASHI, T.; WANG, L.; MORIAI, S. Privacy-Preserving Deep Learning
via Additively Homomorphic Encryption. IEEE TIFS, v. 13, n. 5, p. 1333-1345, 2018.
DOI 10.1109/TIFS.2017.2787987. `verificada`.
**Texto não conferido**: o PDF do IACR ePrint 2017/715 não pôde ser baixado na revisão
(bloqueio de acesso automático); a atribuição se apoia em [5, seção 3] e [8, seção 2], que
creditam a Phong et al. a recuperação para um neurônio ou camada (Geiping cita a versão ATIS 2017
para o exemplo). A conferir: seção e página no TIFS, e se o texto trata de lotes ou vários passos.
O que é: mostrou que gradientes de camadas densas revelam a entrada (x = dW/db) a um servidor
curioso e propôs agregação com HE aditiva. Por que: é ao mesmo tempo a origem do ataque analítico
e um precursor de HE em FL, os dois lados do TCC. Onde: `analytic_candidates`.

[8] HUANG, Y.; GUPTA, S.; SONG, Z. et al. Evaluating Gradient Inversion Attacks and Defenses in
Federated Learning. NeurIPS 2021. (E26) `verificada`.
`texto conferido`.
O que é: mostra que os ataques de otimização dependem de duas hipóteses fortes, o atacante
conhecer as estatísticas de BatchNorm do lote privado e os rótulos privados (seção 3.2, tabela
1); relaxar qualquer uma enfraquece bastante o ataque. Também observa que o iDLG não conta
rótulos repetidos e conclui que lotes menores que 32 não são seguros (conclusão, não hipótese).
Usa 10000 iterações de Adam e LPIPS. A MLP da plataforma não tem BatchNorm, então a primeira
hipótese não se aplica. Por que: justifica registrar as hipóteses (`labels_assumption`) e
variar o lote.

[9] CARLETTI, V.; FOGGIA, P.; MAZZOCCA, C. et al. SoK: Gradient Inversion Attacks in Federated
Learning. USENIX Security 2025, p. 6439-6459. `verificada`.
O que é: sistematização (ameaças, taxonomia, defesas, métricas). Por que: enquadramento da
revisão e da terminologia.

[10] XU, J.; HONG, C.; HUANG, J. et al. AGIC: Approximate Gradient Inversion Attack on
Federated Learning. SRDS 2022, p. 12-22. DOI 10.1109/SRDS55811.2022.00012. (E20) `verificada`.
O que é: inversão sobre atualizações de vários minilotes e épocas, aproximando sem simular todo
o treino. Por que: relaciona-se à aproximação usada quando o lote é menor que n_i.

[11] FREDRIKSON, M.; JHA, S.; RISTENPART, T. Model Inversion Attacks that Exploit Confidence
Information and Basic Countermeasures. ACM CCS 2015, p. 1322-1333. `verificada`;
`texto conferido` (cópia dos autores).
O que é: o trabalho que definiu inversão de modelo por confiança. MI-FACE (seção 5.2, algoritmo
1) minimiza 1 - probabilidade da classe a partir de x0 = 0, com parada antecipada; o dano vem de
cada classe ser uma pessoa (rostos). Por que: origem conceitual dos ataques do artigo SBSeg
2025; o loss-based é uma variante (seção 3.3).

[12] MANHÃES, B. V.; FERREIRA, J. P. M. F.; THOMAZ, G. A.; CAMPISTA, M. E. M. Avaliação da
Privacidade Diferencial Aplicada ao Aprendizado Federado Através de Ataques de Inversão de
Modelo. SBSeg 2025, p. 211-225. DOI 10.5753/sbseg.2025.11428. (P4, E14) `verificada`;
`texto conferido` (código MIT em github.com/GTA-UFRJ/Model-Inversion-DP-Module, também
conferido: o porte da plataforma corresponde ao código linha a linha nos pontos verificados).
O que é: o artigo que este TCC estende. Onde: seção 5; `paper_replication.yaml`.

**Vazamento multi-rodada e agregação segura**

[13] LAM, M.; WEI, G.-Y.; BROOKS, D. et al. Gradient Disaggregation: Breaking Privacy in
Federated Learning by Reconstructing the User Participant Matrix. ICML 2021, PMLR 139:5959-5968.
(E1) `verificada`; `texto conferido`. Código: github.com/gdisag/gradient_disaggregation.
O que é: um servidor com controle limitado (pode fixar o modelo, mas não escolhe os
participantes) **reconstrói a matriz de participação P, desconhecida**, a partir dos agregados e
de contagens de participação por janela de rodadas (programação inteira), e então isola as
atualizações por mínimos quadrados. Com P conhecida, dizem, o problema é uma regressão linear
simples (seção 3.4). Com modelo evoluindo, a variante honesta mas curiosa ainda recupera P e a
média das atualizações (apêndice S1). Por que: precursor do isolamento multi-rodada; a
plataforma implementa só o passo final, com P conhecida (seção 3.4).

[14] SO, J.; ALI, R. E.; GÜLER, B.; JIAO, J.; AVESTIMEHR, A. S. Securing Secure Aggregation:
Mitigating Multi-Round Privacy Leakage in Federated Learning. AAAI 2023, v. 37, n. 8,
p. 9864-9873. DOI 10.1609/aaai.v37i8.26177. (E2) `verificada`.
`texto conferido`.
O que é: mostra que a agregação segura por rodada, com seleção **aleatória** de participantes,
vaza modelos individuais em número de rodadas da ordem de N, supondo modelos constantes (pior
caso, nota 1). O ataque com P conhecida está no apêndice H.2 (eq. 31 e 32); com lotes fixos o
servidor obtém só a média do lote. Propõe o Multi-RoundSecAgg (seção 4): lotes fixos de tamanho
T (componente 1) e seleção com disponibilidade e justiça (componente 2). Por que: é a fonte
direta do ataque de isolamento implementado e da defesa `batch_partition` (componente 1).
Atenção: o erro relativo de [14, eq. 33] é ao quadrado; não comparar diretamente com o erro
relativo L2 da plataforma.

[15] BONAWITZ, K.; IVANOV, V.; KREUTER, B. et al. Practical Secure Aggregation for
Privacy-Preserving Machine Learning. ACM CCS 2017, p. 1175-1191. (E3) `verificada`. Texto
da versão CCS **não conferido** (IACR ePrint 2017/281 bloqueou acesso automático); conferido o
precursor dos mesmos autores, arXiv:1611.04482.
O que é: o protocolo de agregação segura: entradas inteiras módulo R, máscaras pareadas a partir
de acordo de chaves e gerador pseudoaleatório, máscara dupla e compartilhamento de segredos para
tolerar abandono; o servidor aprende só a soma dos sobreviventes e sabe quem sobreviveu. Onde:
`defenses/secure_agg/masking.py`, que simula só a funcionalidade e o mascaramento básico (seção
3.7).

[16] MONTAÑA-FERNÁNDEZ, P.; ORTEGA-FERNANDEZ, I. An Efficient Gradient-Based Inference Attack
for Federated Learning. arXiv:2512.15143, 2025. (E19) `verificada` (preprint).
O que é: inferência de pertencimento pela evolução temporal dos gradientes ao longo de rodadas.
Por que: outro exemplo de que o processo multi-rodada aumenta o vazamento.

**Servidor ativo**

[17] BOENISCH, F.; DZIEDZIC, A.; SCHUSTER, R. et al. When the Curious Abandon Honesty:
Federated Learning Is Not Private. IEEE EuroS&P 2023, p. 175-199. `verificada`.
`texto conferido`.
O que é: servidor desonesto altera pesos do modelo ("trap weights", seção 6) para extrair dados
dos gradientes; exige uma camada densa com ReLU no início do modelo. As seções 5.2 e 5.3 tratam
do vazamento passivo por neurônios ativados por uma amostra só, também sob FedAvg, o argumento
usado na seção 3.5 para o analítico com lotes. Observação: a especificação citava "Attack of the Tails" com autoria de Boenisch;
esse título é de Wang et al. (NeurIPS 2020) e trata de backdoor, não de privacidade. A citação
correta para trap weights é esta.

[18] FOWL, L.; GEIPING, J.; CZAJA, W. et al. Robbing the Fed: Directly Obtaining Private Data in
Federated Learning with Modified Models. ICLR 2022. `verificada`.
`texto conferido`. Código: github.com/JonasGeiping/breaching.
O que é: módulo de impressão (camada densa com linhas iguais que medem o brilho e vieses nos
quantis) que faz os gradientes conterem cópias exatas dos dados, mesmo com lotes grandes
(seção 3.3, eq. 4). Admite a variante só de parâmetros sobre uma camada existente (seção 1,
apêndice A.8); com vários passos locais espera piora e propõe uma variante esparsa (seção 4.3);
argumenta que a verificação do modelo pelo cliente é contornável (apêndice A.7). Por que:
referência para o servidor ativo que manipula o modelo (seção 3.5.3).

[19] PASQUINI, D.; FRANCATI, D.; ATENIESE, G. Eluding Secure Aggregation in Federated Learning
via Model Inconsistency. ACM CCS 2022, p. 2429-2443. `verificada`.
`texto conferido`.
O que é: servidor malicioso envia modelos diferentes a clientes diferentes na mesma rodada; com
supressão de gradientes, o resultado da agregação segura é a atualização do alvo, numa rodada,
para qualquer número de clientes. Mitigação proposta: verificar que todos recebem os mesmos
parâmetros (seção 7.1), que não impede o servidor de mandar o mesmo modelo malicioso a todos.
Também critica as hipóteses de [13] (seção 2.1). Por que: outro caminho ativo para o mesmo
efeito do isolamento; limitação registrada na seção 3.4.

[20] NGUYEN, T.; LAI, P.; TRAN, K. et al. Active Membership Inference Attack under Local
Differential Privacy in Federated Learning. AISTATS 2023, PMLR 206:5714-5730. (E24) `verificada`.
O que é: servidor desonesto infere pertencimento mesmo sob DP local forte.

[21] JETER, T. R.; NGUYEN, T.; ALHARBI, R.; THAI, M. T. OASIS: Offsetting Active
Reconstruction Attacks in Federated Learning. IEEE ICDCS 2024, p. 1004-1015. (E17) `verificada`.
O que é: defesa por aumento de dados contra ataques ativos de reconstrução.

**Inferência de pertencimento**

[22] SHOKRI, R.; STRONATI, M.; SONG, C.; SHMATIKOV, V. Membership Inference Attacks Against
Machine Learning Models. IEEE S&P 2017, p. 3-18. `verificada`.
`texto conferido`.
O que é: o ataque clássico de pertencimento, de caixa preta, com modelos sombra e um
classificador por classe. Por que: define o problema; o ataque não está implementado.

[23] YEOM, S.; GIACOMELLI, I.; FREDRIKSON, M.; JHA, S. Privacy Risk in Machine Learning:
Analyzing the Connection to Overfitting. IEEE CSF 2018, p. 268-282. `verificada`.
`texto conferido` (versão completa no arXiv).
O que é: liga pertencimento a sobreajuste; define a vantagem de um adversário como TPR - FPR
(definição 4) e dá o ataque por limiar na perda de um modelo. Por que: inspira o escore de
pertencimento da plataforma, que difere (queda de perda entre dois modelos e vantagem do melhor
limiar, seção 3.5.1). Não é métrica prevista na proposta.

**Adaptação eficiente (PEFT/LoRA)**

[24] HU, E. J.; SHEN, Y.; WALLIS, P. et al. LoRA: Low-Rank Adaptation of Large Language Models.
ICLR 2022. (P5, E25) `verificada`.
`texto conferido`.
O que é: congela o modelo e treina matrizes de baixo posto, com B = 0 e A gaussiana (seção 4.1;
o código de referência loralib usa Kaiming uniforme, como a plataforma). Por que: cenário
moderno da proposta.

[25] SAMI, H. U.; SEN, S.; ROY-CHOWDHURY, A. K. et al. Gradient Inversion Attacks on
Parameter-Efficient Fine-Tuning. CVPR 2025, p. 10224-10234. (E7) `verificada`.
`texto conferido`.
O que é: inversão sobre gradientes de módulos **adaptadores** (não LoRA) num ViT, com modelo
pré-treinado e adaptadores maliciosos; recupera lotes de até 128 imagens.

[26] SAMI, H. U.; SEN, S.; GULER, B. MineGrad: Gradient Inversion Attacks on LoRA Fine-Tuning.
AISTATS 2026, PMLR 300. (P6, E8) `verificada` (as páginas 3817-3825 não foram confirmadas);
`texto conferido` (arXiv).
O que é: ataque analítico sobre LoRA com modelo e adaptadores envenenados a cada rodada; nota
que uma matriz LoRA rende no máximo r entradas e contorna o limite combinando vários
codificadores; também vence a agregação segura por inconsistência de modelo (apêndice E.2).

[27] XIE, J. et al. ReCIT: Reconstructing Full Private Data from Gradient in Parameter-Efficient
Fine-Tuning. arXiv:2504.20570, 2025. (E22) `verificada` antes de 2026-12-15.

[28] CHEN, S. et al. Reconstructing Training Data from Adapter-based Federated LLMs. WWW 2026
(arXiv:2601.17533). (E21) `verificada` antes de 2026-12-15.

[29] SHI, S.; ZHANG, C.; JIN, H. et al. From Efficiency to Leakage -- Privacy Backdoor in
Federated Language Model Fine-Tuning. arXiv:2606.20553, 2026. (P7, E23) `verificada` (preprint;
título com "--").
O que é: servidor transforma o adaptador num backdoor de privacidade (NeuroImprint).

**Criptografia homomórfica**

[30] CHEON, J. H.; KIM, A.; KIM, M.; SONG, Y. Homomorphic Encryption for Arithmetic of
Approximate Numbers. ASIACRYPT 2017, p. 409-437. DOI 10.1007/978-3-319-70694-8_15. (E11)
`verificada`. Texto **não conferido** (o IACR ePrint 2016/421 bloqueou acesso automático e a
versão dos anais é fechada); as afirmações do guia sobre ele são genéricas (aritmética
aproximada, reescalonamento).
O que é: o esquema CKKS (aritmética aproximada, reescalonamento). Onde: `defenses/he/ckks.py`.

[31] LI, B.; MICCIANCIO, D. On the Security of Homomorphic Encryption on Approximate Numbers.
EUROCRYPT 2021, LNCS 12696, p. 648-677. (E9) `verificada`; `texto conferido`.
O que é: ataques passivos que recuperam a chave do CKKS a partir de decifrações. Com módulo
primo, como na SEAL, **uma única** cifra conhecida e sua decifração bastam (seção 4.1,
s = a^-1 (b - Dec(ct))); a noção IND-CPA-D (definição 2) dá ao adversário decifrações só de
cifras honestas; ruído gaussiano simples na decifração pode ser removido por média (seção 6).
Por que: limitação explícita do protótipo (o servidor recebe a decifração do agregado a cada
rodada), seção 3.7.

[32] LI, B.; MICCIANCIO, D.; SCHULTZ(-WU), M.; SORRELL, J. Securing Approximate Homomorphic
Encryption Using Differential Privacy. CRYPTO 2022, p. 560-589. (E10) `verificada`.
`texto conferido`. LNCS 13507.
O que é: ruído gaussiano somado após a decifração torna o CKKS IND-CPA-D, desde que calibrado
ao erro do pior caso e a um limite no número de decifrações; ruído ajustado ao erro real de cada
cifra é atacável. Por que: correção a implementar (seção 3.7).

[33] ROSA, G. S.; PEREIRA, H. V. L. FedAvg-FHEMK: Aprendizado Federado Seguro com Criptografia
Homomórfica Multi-Chave Eficiente. SBRC 2026, p. 786-799. DOI 10.5753/sbrc.2026.19794. (E12)
`verificada`; `texto conferido`. Código: github.com/Sr-Souza-dev/FedAvg-FHEMK.
O que é: FL seguro com criptografia multi-chave (esquema aditivo sobre RLWE, N = 2^17 para a MLP
do MNIST, módulo primo de 61 bits) contra participantes semi-honestos, com conluio de até P - 2
clientes. Uma configuração inicial dá ao servidor a soma das chaves; a cada rodada o servidor
soma as cifras e **decifra ele mesmo a soma** de todos os P clientes (seção 4.2). Não há
decifração colaborativa por rodada nem tolerância a abandono; todos participam de toda rodada.
Experimentos com P = 10, 20 rodadas, 1 época local. Por que: protocolo de referência do lado
criptográfico. Sob ele, o isolamento multi-rodada não se aplica (P tem posto 1); os ataques
sobre o agregado se aplicam; os ataques ativos estendem o seu modelo de ameaça (seção 3.2).

[34] LIU, J.; YAN, L.; LI, B. et al. SHE-LoRA: Selective Homomorphic Encryption for Federated
Tuning with Heterogeneous LoRA. ICLR 2026. (E16) `verificada`.
`texto conferido` (arXiv v2).
O que é: HE seletiva em LoRA federado (TenSEAL com N = 8192, Flower); cifra a matriz A porque
ela "opera diretamente sobre os dados do usuário", coerente com o vazamento por dA da seção
3.5.2. Atenção: o resumo do PDF arXiv v2 fala em 99,71% e 99,87% de redução, e o resumo atual
da página em 94,901% e 99,829%. Conferir na versão final antes de citar números.

[35] BENAISSA, A.; RETIAT, B.; CEBERE, B.; BELFEDHAL, A. E. TenSEAL: A Library for Encrypted
Tensor Operations Using Homomorphic Encryption. arXiv:2104.03152, 2021 (ICLR 2021 Workshop DPML).
`verificada`; `texto conferido`. Onde: biblioteca do protótipo CKKS (exemplos com N = 8192 e
módulos de 200 a 206 bits a 128 bits de segurança).

**Privacidade diferencial**

[36] DWORK, C.; ROTH, A. The Algorithmic Foundations of Differential Privacy. Foundations and
Trends in Theoretical Computer Science, v. 9, n. 3-4, p. 211-407, 2014. `verificada`;
`texto conferido`.
Por que: definição de DP, sensibilidade L2 (definição 3.8), mecanismo gaussiano (teorema 3.22:
sigma >= c Delta_2 / epsilon com c^2 > 2 ln(1,25 / delta)) e composição (teoremas 3.16 e 3.20).
Base para afirmar que o ruído da plataforma, sem recorte, não dá garantia (seção 3.7).

[37] ABADI, M.; CHU, A.; GOODFELLOW, I. et al. Deep Learning with Differential Privacy. ACM CCS
2016, p. 308-318. `verificada`; `texto conferido`.
Por que: DP-SGD (seção 3.1, algoritmo 1): recorte de **cada exemplo** a C a cada passo, ruído
N(0, sigma^2 C^2) e contabilidade por momentos. Contraponto à DP "por ruído nos pesos" do
artigo [12] e da plataforma.

**Plataformas comparáveis**

[38] BAGLIN, I.; ZHU, X.; HADFIELD, S. FEDLAD: Federated Evaluation of Deep Leakage Attacks and
Defenses. arXiv:2411.03019, 2025. (E15, autoria e título corrigidos) `verificada`.
O que é: benchmark de ataques de vazamento e defesas sobre o Flower, sem HE. Por que: o
comparável mais próximo; a diferença do TCC é o servidor que só vê agregados e o eixo
criptográfico.

**Métricas, estatística e dados**

[39] WANG, Z.; BOVIK, A. C.; SHEIKH, H. R.; SIMONCELLI, E. P. Image Quality Assessment: From
Error Visibility to Structural Similarity. IEEE TIP, v. 13, n. 4, p. 600-612, 2004.
DOI 10.1109/TIP.2003.819861. `verificada`; `texto conferido`. Onde: SSIM. A forma canônica
(seção III-C) usa janela gaussiana 11x11 com desvio 1,5, K1 = 0,01, K2 = 0,03 e média das
janelas; a plataforma usa a janela uniforme 7x7 do scikit-image, como o código de [12] (seção
3.6).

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

**Acrescentadas na revisão de 2026-12-15**

[44] GENG, J.; MOU, Y.; LI, F.; LI, Q.; BEYAN, O.; DECKER, S.; RONG, C. Towards General Deep
Leakage in Federated Learning. arXiv:2110.09074 v2, 2022. `texto conferido` (preprint).
O que é: ataques de reconstrução para FedSGD e FedAvg; restauração das **contagens** de rótulos
de um lote, inclusive repetidos, pelo gradiente da última camada (seção 3.2); cosseno por
camada no cenário FedAvg. Por que: origem da contagem de rótulos usada em `inferred` (seção
3.5), antes atribuída por engano ao iDLG.

[45] DIMITROV, D. I.; BALUNOVIĆ, M.; KONSTANTINOV, N.; VECHEV, M. Data Leakage in Federated
Averaging. Transactions on Machine Learning Research, 2022. arXiv:2206.12395. `texto conferido`.
O que é: ataque a atualizações FedAvg simulando o treino do cliente por diferenciação
automática; estende a contagem de rótulos de [44] para vários passos locais, interpolando entre
os parâmetros inicial e final do cliente (seção 4.5). Por que: precedente da simulação
desenrolada e da contagem de rótulos com vários passos (seção 3.5).

[46] ALBRECHT, M.; CHASE, M.; CHEN, H. et al. Homomorphic Encryption Standard.
HomomorphicEncryption.org, 21 nov. 2018. `texto conferido`.
O que é: o padrão de parâmetros seguros para esquemas RLWE. Tabelas 1 (clássica) e 2 (quântica):
para N = 8192, segredo ternário e 128 bits de segurança, log q máximo de 218 e 202 bits. Por
que: justifica a segurança da cadeia de 200 bits usada no CKKS (seção 3.7).

[47] HAN, S.; BUYUKATES, B.; HU, Z. et al. FedSecurity: A Benchmark for Attacks and Defenses in
Federated Learning and Federated LLMs. In: KDD, 2024. p. 5070-5081. arXiv:2306.04959.
O que é: a plataforma publicada mais próxima desta. Injeta ataques e defesas no treino da
biblioteca FedML, por arquivo de configuração e por uma interface de programação. Tem ataques de
envenenamento, bizantinos e três de reconstrução (DLG [4], Inverting Gradients [5] e revelação de
rótulos). Em que difere: as dez avaliações do artigo são de envenenamento e bizantinas, medidas pela
acurácia ou pela perda; nenhuma mede quanto vaza. No modelo de ameaça dele, o servidor é um adversário
passivo, e os ativos são clientes maliciosos ou quem controla o sistema para envenená-lo. Este
trabalho mede vazamento, com controles, por capacidade do servidor (o que vê, o que congela, quem
escolhe, o que adultera), sob ruído, agregação segura e CKKS. Cuidado ao comparar: a biblioteca FedML
tem módulos próprios de DP, agregação segura e cifra homomórfica (`fedml/core/dp`, `mpc` e `fhe`,
conferidos no repositório em 2026-12-23); o artigo não os avalia. A diferença não é ter esses
mecanismos, e não se deve dizer que esta é a primeira plataforma do tipo. Onde: trabalhos relacionados.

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
  defesa que o desfaz (seção 6.11; página inicial da interface).
- **SSIM por amostra x SSIM dos candidatos**: no analítico, o primeiro é a média, sobre as
  amostras reais, do melhor candidato de cada uma (o que a galeria mostra); o segundo é a média
  sobre todos os candidatos, inclusive misturas (a métrica das suítes).
- **Controle**: o mesmo ataque sobre algo sem o cliente; o ganho sobre ele mede vazamento.
- **Slots (CKKS)**: posições de um texto cifrado (N/2 valores reais).
- **Escala (CKKS)**: fator 2^bits que fixa a precisão; escala pequena = erro numérico grande.
- **IND-CPA-D**: segurança sob ataques que, além de cifrar, veem decifrações de cifras
  calculadas honestamente; o CKKS sem ruído extra na decifração não a tem, e uma única
  decifração de cifra conhecida pode revelar a chave [31, seção 4.1]; a correção é somar ruído
  calibrado para o pior caso e limitar o número de decifrações [32].
- **FedAvg-FHEMK**: esquema de Ma et al. [33]; cada cliente cifra com a chave pública conjunta
  e o servidor decifra só a soma de todos os clientes; sem tolerância a desistências, todos
  participam de toda rodada (seção 3.2).
- **Wilcoxon pareado**: teste de postos sobre as diferenças entre duas condições na mesma
  semente; usa o pareamento que o Mann-Whitney ignora (seção 3.6).
- **Holm**: correção para comparações múltiplas; ordena os p-valores e multiplica o k-ésimo
  menor por (m - k + 1), mantendo a ordem.
- **Fração exata (`exact_frac`)** x **fração recuperada (`recovered_frac`)**: amostras copiadas
  com erro máximo abaixo de 1/255 por pixel x amostras com SSIM acima do limiar (0,5), com
  atribuição um a um entre candidatos e amostras.
- **Cross-silo**: poucos clientes estáveis (hospitais, empresas), o cenário da proposta.

---

## 12. Registro de mudanças deste guia

- **2026-12-24 (outros conjuntos na página inicial)**: oito configurações `vitrine_*` novas, com as execuções
  na cópia versionada `resultados_vitrine/` (de 13 para 21). As 13 anteriores ficaram idênticas.
  - Loss-based e naive: cenários Fashion-MNIST e KMNIST, cada um na seção do próprio ataque. Inversão de
    gradientes: o servidor que adultera o modelo nos mesmos dois conjuntos (seções 4.6 e 6.11).
  - Um conjunto de dados pode dar nome às classes no registro (`classes`, seção 4.9). O Fashion-MNIST e o
    KMNIST têm nomes; o MNIST continua com o número.
- **2026-12-24 (mais tempo de ataque e outros ataques nos três conjuntos)**: duas suítes novas, sem falhas.
  - `iteracoes_inversao` (núcleo, 12 condições, 20 sementes, 240 execuções; seção 6.1.3). As 3000 iterações de
    [12] interrompiam o naive antes da hora: com 10000 a correlação dele quase dobra (0,29 para 0,51 no
    MNIST). O loss-based já estava no limite. O que vem do cliente não aumenta, e o ruído continua valendo.
  - Correção: o guia comparava os dois ataques (0,72 contra 0,30) sem dizer que parte da diferença é o orçamento.
    Corrigido nas seções 1, 3.3.2, 6.1, 6.1.1 e 6.3.
  - `gi_conjuntos_favoravel` (extensão, 9 condições, 10 sementes, 90 execuções; seção 6.8): analítico,
    casamento e imprint no MNIST, no Fashion-MNIST e no KMNIST.
  - Na interface, o limite de iterações dos dois ataques passou de 20000 para 100000. O padrão continua 3000.
  - São 30 suítes e 5440 execuções na cópia congelada. As outras 28 ficaram idênticas.
- **2026-12-23 (mais rodadas)**: suíte nova do núcleo, `rodadas_inversao` (12 condições, 20 sementes, 240
  execuções, sem falhas), porque a acurácia ainda subia na rodada 50.
  - Seção 6.1.2: os dois ataques com 50, 100 e 200 rodadas nos três conjuntos. Com o treino convergido, o
    que o cliente acrescenta cai a 0,2% ou menos no loss-based e some no naive.
  - Correção na seção 6.1.1: o texto associava o ganho de 2% a 3% no KMNIST a o modelo decorar mais os
    dados do cliente. A suíte nova contradiz isso: com 200 rodadas ele decora mais, e o ganho some.
  - São 28 suítes e 5110 execuções na cópia congelada. As outras 27 ficaram idênticas.
- **2026-12-23 (outros dados e redes)**: suíte nova do núcleo, `conjuntos_inversao` (18 condições, 20
  sementes, 360 execuções, sem falhas). Até aqui o loss-based e o naive só tinham suítes no MNIST.
  - Seção 6.1.1: os dois ataques em MNIST, Fashion-MNIST e KMNIST, com 10 e 100 neurônios e CNN, com ruído,
    e um loss-based que otimiza mais. A conclusão da seção 6.1 se mantém; o ganho do cliente é maior no
    KMNIST (2% a 3%).
  - Suítes: uma condição pode declarar a própria referência (seção 4.5). As estatísticas das outras 26
    suítes, recalculadas, ficaram idênticas.
  - São 27 suítes e 4870 execuções na cópia congelada.
- **2026-12-23 (loss-based e naive separados)**: os dois ataques de [12] apareciam como um só, "inversão
  de modelo (loss-based e naive)". São ataques diferentes, e agora cada um é um componente.
  - No catálogo, `loss_based` e `naive`, cada um com descrição, parâmetros, cenários, painéis,
    diagnóstico e caixa de ligar e desligar próprios (seções 3.3, 4.3 e 4.6). O código de cada um está
    no próprio arquivo (`attacks/model_inversion/`).
  - `model_inversion` continua existindo só para as suítes: treina uma vez e roda os dois, separados,
    sobre o mesmo modelo. Não aparece na interface. As suítes não foram refeitas: em oito execuções
    de conferência e nos seis cenários da vitrine, cada ataque sozinho deu os mesmos valores e imagens
    que na execução conjunta.
  - A vitrine passou de três para seis cenários do núcleo, um conjunto por ataque.
  - Nas seções 6.1 a 6.3, cada ataque tem as próprias tabelas, com controle e ganho. Isso acrescenta o
    que antes não estava escrito sobre o naive: o ruído o apaga antes que ao loss-based, e o ganho
    pequeno que o loss-based mostra com o modelo congelado não aparece nele (seção 6.6).
  - As figuras `replication_check`, `defesas_inversao` e `lora_inversao` têm um painel por ataque.
- **2026-12-23 (acesso do servidor, prévia e imagens)**: três capacidades novas e três visualizações.
  Nenhum número das suítes mudou.
  - Acesso: `server.observation: partial` com `server.visible_clients`, e `attack.attack_round`
    (seções 3.2 e 4.3).
  - Extensões: modelos, conjuntos de dados e defesas no servidor passaram a entrar por `plugins/`
    (seção 4.9), com exemplos executáveis em `plugins/README.md`.
  - Interface (seção 4.6): prévia da rede, dos dados e do que o servidor vê ao lado dos campos;
    acesso do servidor em linguagem comum; ataque lado a lado, com as etapas da reconstrução. Um
    ataque novo ganha esse painel com uma chamada (`self.compare`).
  - Conferência: os 12 cenários de sempre e as 10 execuções da vitrine, refeitas, deram os mesmos
    números e as mesmas imagens. Os artefatos de seis execuções da vitrine foram trocados pelos
    refeitos, que são os antigos mais os dados usados pelo painel novo.
- **2026-12-23**: resultados finais do núcleo e uma correção no catálogo.
  - Referência [47] (FedSecurity), a plataforma mais próxima, lida e comparada (seção 10).
  - `replication_check` e `inversion_signal` lidas também pela correlação (seção 6.1). O ganho do
    cliente existe, mas é menor que 1% no cenário de [12] e chega a cerca de 4% quando os rótulos
    são muito desbalanceados. Pelo SSIM esse segundo caso parecia ganho negativo.
  - Seções 6.2 e 6.3 completas; 26 suítes congeladas; tabelas e figuras refeitas.
  - Catálogo: uma extensão de arquivo único em `plugins/` passou a ser carregada como
    `plugins.<nome>`. Antes, importá-la pelo nome em outro código a registrava duas vezes e dava
    erro. Doze cenários deram números idênticos antes e depois.

- **2026-12-22**: núcleo e extensões, com a inversão de modelo de [12] no centro.
  - Código: `attacks/` ficou só com a inversão de modelo (`attacks/model_inversion/`). O isolamento
    e a inversão de gradientes (com o módulo de impressão e o pertencimento) passaram a ser pastas
    em `plugins/`, cada uma com configurações, suítes, painéis, figuras e testes próprios. Todo
    componente pode ser ligado e desligado pela interface; toda extensão pode ser apagada. Um teste
    roda o núcleo inteiro num processo em que `plugins/` não existe. Doze cenários deram números
    idênticos antes e depois da mudança.
  - Inversão de modelo: regime `global` (o servidor inverte o próprio modelo global, seção 3.3) e
    duas métricas novas, a correlação com a imagem média da classe e a fração de classes certas
    (seção 3.6).
  - Suítes novas: `defesas_inversao` (seção 6.2) e `lora_inversao` (seção 6.3). `replication_check` e
    `inversion_signal` refeitas com as métricas novas; as métricas que já existiam deram
    os mesmos valores (diferença máxima de 2e-12 na primeira e zero na segunda). São 26 suítes na cópia congelada.
  - Interface: a página inicial abre com a inversão de modelo (sem defesa, com ruído, com agregação
    segura); as extensões vêm depois e somem se forem removidas.
  - **Numeração das seções.** As do núcleo vieram para a frente: a antiga 6.3 (inversão de modelo) é
    a 6.1; a 6.9 (custos) é a 6.4; a 6.1 (isolamento) é a 6.6; a 6.2 (lotes fixos) é a 6.7; a 6.4
    (inversão de gradientes) é a 6.8; a 6.6 (LoRA) é a 6.9; a 6.7 (imprint) é a 6.10; a 6.8
    (vitrine) é a 6.11; a 3.3 e a 3.4 trocaram de lugar; a 6.2 e a 6.3 são novas. As entradas
    abaixo já usam a numeração nova.
  - Atualizados: seções 1, 3.3, 3.6, 4, 5, 6.1 a 6.3, 6.6, 6.11, 7, 8 e 9; `docs/especificacao.md`,
    `README.md`, `plugins/README.md` e `notes/plano_monografia.md`.
- **2026-12-21**: plataforma modular e três sensibilidades.
  - Catálogo de componentes (`experiments/catalog.py`, seção 4.9): cada ataque e defesa declara
    rótulo, descrição, parâmetros (tipo, padrão, limites, ajuda), referências e validação; o
    runner, a validação da interface e os formulários saem dessa declaração. O gancho
    `Attack.prepare(RunContext)` substitui os blocos do runner que preparavam cada ataque pelo
    tipo. Extensões em `plugins/` (ou `TCC_PLUGINS`, ou a chave `plugins` do YAML) entram sem
    alterar a plataforma; dois exemplos: poda do delta (defesa) e inferência da contagem de
    rótulos (ataque). Conferência: as mesmas configurações dão números idênticos antes e
    depois da mudança.
  - Interface: as colunas Defesa e Ataque listam o catálogo e montam os campos a partir dos
    parâmetros declarados; o diagrama do modelo de ameaça usa o que cada defesa declara enviar;
    ataques sem painel próprio têm uma seção genérica. "Ataque do artigo" deixou de ser nome de
    componente: é a inversão de modelo (loss-based e naive) [11, 12].
  - Opções novas: `model.lora_layers` (adaptador em todas as camadas ou só na primeira),
    `attack.ssim_window` (janela uniforme 7x7 ou gaussiana 11x11 de [39]),
    `attack.matching_params.restarts` e `attack.matching_params.signed` (vários inícios e
    gradiente com sinal, como em [5]).
  - Suítes novas: `gi_janela_ssim` (seção 6.8), `lora_camadas` (seção 6.9) e `gi_orcamento`
    (seção 6.8). Resultados: a janela gaussiana da SSIM não muda nenhuma conclusão; o adaptador
    só na primeira camada não muda o vazamento e custa de 2 a 4 pontos de acurácia; com o
    orçamento de [5], o casamento continua sem recuperar amostras onde falhava e passa de 19%
    para 44% na referência. Atualizados a seção 1, as seções 3.5, 4.1, 4.3, 4.4, 4.7, 4.8 e
    4.9, a tabela da seção 7, o roteiro e a seção 9; `docs/especificacao.md` ganhou a seção 3.3
    (catálogo). Cópia congelada e relatório regenerados com as 24 suítes.
  - Texto corrigido: `wall_time_s` mede só as rodadas (treino, defesas e agregação), não a etapa
    final do ataque; a seção 4.8 deixou de somá-lo como duração das suítes, e a tabela da
    seção 6.4 passou a chamá-lo de tempo das 12 rodadas.
- **2026-12-20**: objetivos 4 e 5 da proposta fechados com duas suítes novas. `gi_imprint` (20
  sementes, seção 6.10): servidor que adultera o modelo contra o passivo por tamanho do lote,
  com cinco passos locais, sob agregação segura e contra uma verificação do cliente (maior
  cosseno entre linhas da primeira camada; opção `attack.imprint_row_noise` para tentar
  escapar dela). `custos_defesas` (10 sementes, seção 6.4 nova): tempo por etapa, envio por
  cliente (`upload_bytes_per_client`) e pico de memória (`run.peak_rss_mb`, com
  `fresh_process: true` na suíte) das quatro defesas em dois tamanhos de modelo. Atualizados os
  itens 7 e 8 da seção 1, as seções 4.3, 4.4, 4.5, 4.7 e 4.8, a tabela e as melhorias da
  seção 7, o roteiro (seção 8) e a seção 9. Novo `notes/plano_monografia.md`, que liga cada
  capítulo da monografia às seções deste guia, às suítes e às figuras. Na interface, a legenda
  da matriz da aba Início deixou de dizer que a participação completa tem controle.
- **2026-12-15**: revisão completa da plataforma para a leitura do orientador: código,
  documentação, referências e resultados, conferidos contra o texto dos artigos.
  - Código: fração recuperada do casamento passou a ser um a um; branco medido nas duas
    escalas; fração exata (`exact_frac`) ao lado da fração por SSIM; controle ausente
    registrado em vez de um controle idêntico ao alvo; rótulos inferidos alinhados ao início
    analítico; comparação com a referência por Wilcoxon pareado (Mann-Whitney mantido em
    `mw_*`); servidor delega a média ao agregador configurado; 1 thread do PyTorch nas suítes
    e no pré-treino do LoRA, registrada por execução; métrica de erro do CKKS fora da
    observação do atacante; adaptador do Flower recusa o que não implementa; proteções em
    `make_report` e `freeze_results`; campo do grupo fixo na interface; dependências sem PEFT
    nem transformers (seção 9).
  - Texto: atribuições corrigidas (isolamento com P conhecida é de So et al. [14]; contagem de
    rótulos de Geng et al. [44] e Dimitrov et al. [45]); FedAvg-FHEMK [33] descrito como ele é
    e separado dos cenários com subconjunto; afirmação sobre [31] corrigida; limites de
    parâmetros do CKKS pelo padrão [46]; ruído gaussiano tratado como linha de base sem
    garantia formal; agregação segura descrita como simulação do mascaramento; diferenças do
    casamento em relação a [5] e da SSIM em relação a [39]; análise crítica (seção 7) refeita
    contra o texto da proposta; referências marcadas com o que foi de fato conferido (seção 10).
  - Resultados: as nove suítes afetadas pelas correções foram refeitas (seção 6) e o
    relatório foi regenerado com os testes pareados; as execuções da vitrine, as demonstrações e
    as varreduras exploratórias também foram refeitas, e os dados das varreduras passaram a ser
    versionados (`notes/varreduras/`). Mudanças de leitura: a janela de ruído sem custo é mais
    estreita (sigma = 0,02 já custa acurácia no teste pareado); no modelo do artigo, a
    reconstrução por amostra fica no nível da imagem em branco; com LoRA de posto até 4 o ganho
    sobre o controle não é significativo; cópias exatas passam a ser relatadas ao lado da fração
    acima do limiar de SSIM.
- **2026-12-14**: `docs/referencias.md` passou a trazer o código público dos autores de [4]
  (DLG), [5] (Inverting Gradients e a biblioteca breaching), [13] (Gradient Disaggregation) e
  [18] (Robbing the Fed, na breaching), conferidos nesta data. Os ataques da plataforma não
  copiam esses repositórios: são implementação própria dos métodos publicados, ainda sem
  conferência detalhada com o texto de cada artigo. Os repositórios servem de ponto de
  comparação para essa conferência.
- **2026-12-01**: observação sobre o código. O servidor calcula a média FedAvg em
  `FederatedServer._weighted_mean`; a classe `FedAvg` de `federated/aggregation.py` existe, mas
  não entra no cálculo, e a chave `aggregation.name` só valida o nome (só `fedavg` é aceito).
  Não muda nenhum resultado.
- **2026-11-22 (noite, 5)**: corrigido o rótulo do controle no "ataque do artigo" da vitrine.
  A tela dizia "desenhada por um modelo sem o cliente" e "nunca viu as fotos do cliente", o que
  é falso: o controle é o modelo global que o cliente recebeu na última rodada, sem a
  atualização local dele, e esse modelo já tem as rodadas anteriores do cliente (seção 6.1). As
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
- **2026-11-22 (tarde)**: análise das telas e de execuções feitas pelo autor na interface, vitrine e servidor que
  adultera o modelo.
  - Duas dessas execuções mostraram os pontos fracos: uma divergiu (lote 1 e taxa 0,25 = 500
    passos de SGD por rodada; acurácia 0,10 e "o que o servidor vê" todo vermelho, por um
    defeito de quantização), a outra treinou bem, mas atacou no regime agregado sem congelar o
    modelo (isolamento com erro 0,69). A interface não explicava nenhuma das duas.
  - Novo diagnóstico automático (seção 4.6), escalas robustas a valores extremos, resumo da
    configuração com passos de SGD por rodada, avisos de divergência e de condição 1 reescritos,
    métrica por amostra da inversão de gradientes, grade da inversão de modelo com o controle,
    distribuições do pertencimento, colunas novas na comparação (seções 4.6 e 9).
  - Vitrine com sete cenários (seção 6.11) escolhidos por varreduras, na página inicial e em
    `notes/figuras/vitrine.png`.
  - Servidor que adultera o modelo, método `imprint` (Fowl et al. [18]; seções 3.5.3 e 6.10):
    64 amostras por cliente, 58 recuperadas contra 20 do servidor passivo no mesmo cenário.
  - O disco D: com as suítes não estava acessível: a fila refez as suítes em `results/suites`,
    e as duas primeiras (`gi_regimes`, `mia_regimes`) reproduziram exatamente as medianas
    publicadas na seção 6.8. Nova cópia versionada dos CSVs em `resultados_suites/` com hashes
    (`scripts/freeze_results.py`), usada pela interface quando não há outra fonte.
- **2026-11-22**: análise de três execuções do `controlled_isolation_random` em que a rede "não
  aprendeu". A causa é o modelo global fixo (`keep_global_fixed`): o servidor descarta os
  agregados por desenho do ataque, não por defeito. A seção 3.4 ganhou a medição fixo x livre x
  aquecimento + congelamento. O formulário, a validação e o painel ao vivo passaram a avisar.
  A validação também avisa que, com agregação segura, a observação individual não tem efeito.
- **2026-11-22**: acentuação de todos os textos do código (seções 4.9 e 9). Interface,
  avisos, mensagens, docstrings, comentários e YAML passaram a ter acento. Nomes de código e
  chaves de configuração continuam em ASCII. Os casos ambíguos (e/é, esta/está, a/à, cópia/copia,
  válida/valida) foram revistos um a um. `notes/figuras/tabelas.md` foi corrigido à mão; as
  figuras PNG ganham os títulos acentuados na próxima execução de `scripts/make_report.py`
  (os resultados das suítes não estavam acessíveis naquela data).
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
- **2026-11-15 (noite, fim das filas)**: entraram `mia_regimes` e `gi_utility` na seção 6.8 e
  a nova seção 6.9 com o LoRA (`lora_rank`, `lora_he`). Principais resultados:
  - o pertencimento sobrevive à agregação segura, ao CKKS e à DP que zera a reconstrução;
  - a participação completa esconde o cliente, mas não a federação;
  - há uma janela de ruído sem custo de utilidade contra quem observa uma rodada;
  - o LoRA de posto baixo zera a reconstrução, mas não o pertencimento.

  O controle corrigido dos lotes fixos confirma o vazamento residual. Resumo (seção 1),
  análise crítica (seção 7) e roteiro (seção 8) foram atualizados. Figuras: legenda da
  `gi_utility` fora do eixo, linha do acaso no pertencimento por regime e escala log no erro
  do isolamento do LoRA.
- **2026-11-15 (fim da tarde)**: réplica do artigo refeita com lote completo (seção 6.1:
  `replication_check`, `inversion_regimes`, `inversion_signal`). Os números agora batem com as
  figuras do artigo, o ganho sobre o controle continua nulo e, com o modelo congelado, há um
  ganho consistente mas minúsculo (0,003 de SSIM). Entram também `gi_labels` e `gi_datasets`
  (seção 6.8). Resumo (seção 1), seção 5 e descrição do controle (seção 3.6) foram
  atualizados. As referências que estavam `a verificar` (KMNIST [43] e as sete citadas como
  contexto em `docs/referencias.md`) foram conferidas nas fontes primárias. Correções: o
  POSEIDON é do NDSS 2021, e os nomes FAS e FLPoison não aparecem nos títulos dos artigos.
- **2026-11-15 (noite)**: `gi_capacity` completa (seção 6.8: no modelo e tamanho do artigo, 2%
  de amostras recuperadas e AUC de pertencimento 0,69); Flower de ponta a ponta no WSL validando
  o núcleo em três cenários (seção 6.5) e `tests/test_flower_e2e.py`; Ray enxuto no adaptador;
  células não medidas do mapa de capacidade marcadas como "n/d".
- **2026-11-15 (tarde)**: inferência de pertencimento (seção 3.5.1); `gi_regimes` completa com
  Mann-Whitney ajustado por Holm e Wilcoxon pareado para o ganho sobre o controle (seções 3.6 e
  6.8); cenário LoRA com modelo-base pré-treinado, ataque analítico pelo adaptador e suítes
  `lora_rank`/`lora_he` (seção 3.5.2); suítes `mia_regimes` e `gi_utility`; galeria pareada;
  fila à prova de suspensão; métrica de pertencimento e raio X do LoRA na interface; figuras
  antigas (lote 16) movidas para `notes/figuras/antigas_lote16/`.
- **2026-11-15**: criação. Análise da proposta x estado; conceitos; mapa do código; resultados
  de isolamento; inversão de gradientes (analítico + casamento) com controles; seleção
  estruturada por lotes; conjuntos Fashion-MNIST e KMNIST; memória por rodada; correção do
  tamanho de lote; escrita robusta das suítes; fila de suítes; interface com sete abas e
  visualizações novas; referências verificadas (34 de 40 conferem; 3 corrigidas) e explicadas.
