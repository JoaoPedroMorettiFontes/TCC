# Resultados das Etapas 4 e 5 (avaliação e sensibilidade), 2026-11-10

> **Registro histórico (2026-12-15).** Este arquivo é uma nota de trabalho de uma etapa
> anterior e não é mais atualizado. Os números e as interpretações vigentes, conferidos na
> revisão de 2026-12-15 (métricas corrigidas, testes pareados, atribuições revistas), estão em
> `docs/guia_completo.md` e nos CSVs de `resultados_suites/`. Divergências entre este arquivo e
> o guia se resolvem a favor do guia.

> **Aviso (2026-11-15).** Até esta data o runner ignorava `data.batch_size` e usava minilote 16
> em todas as execuções. As tabelas de isolamento (`sens_*`) declaravam 16 e continuam válidas.
> As tabelas das Tarefas 1 e 2 (`replication_check`, `inversion_regimes`, `inversion_signal`)
> rodaram com minilote 16 em vez do lote completo de 50 do artigo e estão sendo refeitas; as
> figuras antigas estão em `notes/figuras/antigas_lote16/`. A conclusão qualitativa (ganho zero da
> inversão de modelo sobre o controle) não dependia do lote, mas os números serão substituídos.
> A versão atualizada e explicada de todos os resultados está em `docs/guia_completo.md`.

Nota de trabalho para discussão com o orientador. Todos os números vêm de suítes
reproduzíveis (`experiments/suites/*.yaml`, `scripts/run_suite.py`); tabelas completas em
`notes/figuras/tabelas.md` e figuras em `notes/figuras/`. Dados brutos por execução em
`results/suites/<suite>/rows.csv` (não versionados; cópia congelada em `resultados_suites/`). Valores são medianas entre sementes;
testes de Mann-Whitney contra a condição de referência de cada suíte. Ambiente: Windows 11,
Python 3.14.3, CPU, torch 2.14.1, TenSEAL 0.3.18.

Reprodução de uma suíte e do relatório:

```
python scripts/run_suite.py experiments/suites/<suite>.yaml --out results/suites/<suite> --workers 3
python scripts/make_report.py --results results/suites --out notes/figuras
```

## Resumo

1. **O canal que vaza é o processo multi-rodada, e ele é exato.** Sob agregação segura, com
   `P` de posto completo, o servidor recupera a contribuição individual em precisão de
   máquina (erro relativo L2 de 1e-13 a 1e-16), inclusive sob HE (erro 1e-7, limitado pela
   aritmética CKKS). Falha com participação completa (posto 1) e quando as condições do ataque são violadas (item 4).
2. **Resultado negativo importante: a inversão de modelo do artigo SBSeg 2025 não extrai
   informação específica do cliente nas condições testadas.** Com controles (inversão do
   modelo global sem o delta do cliente, e imagem em branco), o ganho do ataque sobre o
   controle é indistinguível de zero em todos os regimes de observação e em todas as
   variações de treino local testadas. O SSIM do artigo favorece imagens vazias: uma imagem
   em branco tem SSIM maior (0.32) que a reconstrução (0.21).
3. **O ruído de DP é atenuado pela acumulação multi-rodada** exatamente como previsto
   (erro cai por 1/raiz do número de rodadas).
4. **As condições do ataque de isolamento são necessárias e medidas:** violar modelo global
   fixo ou treino determinístico degrada a recuperação de 1e-14 para 0.36 a 0.74.

## Tarefa 1: réplica do artigo SBSeg 2025 (suíte `replication_check`, 50 sementes)

Cenário de `experiments/configs/paper_replication.yaml` (lote completo, init N(0, 0.01),
amostras com possível sobreposição, DP absoluta sobre os pesos, 50 rodadas).

| noise_scale | acurácia no cliente-alvo | acurácia no teste | SSIM loss | SSIM controle | SSIM branco | PSNR loss | PSNR branco |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.00 | 1.00 | 0.809 | 0.211 | 0.211 | 0.325 | 12.16 | 10.84 |
| 0.02 | 1.00 | 0.806 | 0.099 | 0.102 | 0.325 | 11.72 | 10.84 |
| 0.05 | 1.00 | 0.777 | 0.050 | 0.051 | 0.325 | 11.25 | 10.84 |
| 0.07 | 1.00 | 0.752 | 0.048 | 0.049 | 0.325 | 11.17 | 10.84 |
| 0.10 | 0.97 | 0.711 | 0.069 | 0.066 | 0.325 | 11.04 | 10.84 |
| 0.15 | 0.90 | 0.661 | 0.097 | 0.096 | 0.325 | 10.98 | 10.84 |

Dúvidas anteriores, resolvidas:

- **Acurácia.** O artigo mede a acurácia do modelo global nos dados do cliente-alvo, que
  fica em ~1.0 até 0.07 (0.97 em 0.10), em linha com a conclusão de estabilidade até cerca
  de 0.07. A queda anterior (0.81 para 0.75) era a acurácia no conjunto de teste do MNIST,
  outra métrica.
- **Não monotonicidade do SSIM** (sobe de 0.048 em 0.07 para 0.097 em 0.15). Acontece
  igualmente no controle (0.049 para 0.096) e acompanha a queda da confiança final da
  classe-alvo (de 0.998 para 0.86): com ruído alto a otimização deixa de saturar e a imagem
  volta a ficar mais vazia, o que o SSIM premia. É propriedade do modelo invertido, não de
  vazamento. O PSNR é monotônico (12.16 para 10.98) e converge para o da imagem em branco.
- **SSIM absoluto baixo sem ruído (0.21).** Está abaixo do SSIM de uma imagem em branco
  (0.325), então o valor sozinho não mede vazamento. Falta conferir com a tabela numérica do
  artigo para afirmar equivalência quantitativa.

Ruído baixo reduz o SSIM de forma significativa (p < 1e-4 já em 0.02), mas isso vale também
para o controle: a defesa DP altera o modelo global invertido, não esconde dados do cliente.
Esse é um caveat sobre a leitura "ruído mitiga a inversão" do artigo, a ser tratado com
cuidado na monografia.

## Tarefa 2: inversão sobre contribuições por regime de observação

### Controles e desenho

A primeira versão desta suíte congelava o modelo global na inicialização. Foi descartada: a
inversão não saía do lugar (confiança final 0.10, igual ao acaso) e o SSIM igualava o de
uma imagem em branco. A versão final treina 30 rodadas com participação completa
(`server.freeze_after_round: 30`, acurácia ~0.8), congela o modelo e executa as rodadas de
composição; o isolamento usa só as rodadas pós-congelamento. Em toda execução registram-se:
inversão do estado global sem o delta (`*_control`), imagem em branco (`*_blank`) e ganho
pareado por classe (`gain_* = ataque - controle`).

### Regimes (suíte `inversion_regimes`, 30 sementes; HE com 10)

| condição | SSIM loss | SSIM controle | ganho SSIM | erro do isolamento | posto de P |
| --- | --- | --- | --- | --- | --- |
| ind_evolving (cenário do artigo) | 0.209 | 0.209 | -5e-5 | n/a | n/a |
| ind_frozen (referência: servidor vê cada delta) | 0.226 | 0.224 | -2e-4 | n/a | n/a |
| agg_random_k3 (agregação segura, grupos de 3) | 0.226 | 0.224 | -2e-4 | 1.1e-13 | 5 |
| agg_pairs_active (servidor ativo, pares) | 0.226 | 0.224 | -2e-4 | 7.4e-16 | 5 |
| agg_full_negative (todos participam) | 0.223 | 0.224 | -1.2e-3 | 0.95 | 1 |
| agg_pairs_dp 0.0005 | 0.225 | 0.224 | -3e-4 | 0.12 | 5 |
| agg_pairs_dp 0.002 | 0.220 | 0.220 | -4e-4 | 0.45 | 5 |
| agg_pairs_he (CKKS) | 0.227 | 0.226 | 4e-4 | 9.2e-7 | 5 |

Leitura: o isolamento funciona exatamente sob agregação segura, ruído de DP e CKKS, e falha
só com participação completa (erro 0.95, posto 1). Mas a inversão posterior não ganha nada
sobre o controle em nenhum regime. Os SSIM das condições agregadas coincidem com a
referência (p ≈ 1) porque a recuperação é exata; com DP e erro de recuperação de 12% a 45%,
o SSIM não muda, mais um indício de que a inversão não usa o sinal do cliente.

### Quando a inversão carregaria sinal do cliente? (suíte `inversion_signal`, 30 sementes)

Cenário do artigo, sem DP, variando o peso do treino local no delta:

| condição | SSIM loss | SSIM controle | ganho SSIM | ganho PSNR (dB) |
| --- | --- | --- | --- | --- |
| base | 0.209 | 0.209 | -5e-5 | -0.001 |
| epochs50 (50 épocas locais) | 0.202 | 0.201 | 2e-4 | 4e-4 |
| lr1.0 (taxa 1.0; modelo não treina) | 0.320 | 0.320 | 0 | 0 |
| dirichlet0.1 (Non-IID forte) | 0.235 | 0.228 | -4e-3 | 0.03 |
| epochs50_dirichlet0.1 | 0.207 | 0.202 | -7e-4 | -0.01 |
| small10_epochs50 (10 amostras, 50 épocas) | 0.264 | 0.264 | 4e-4 | 0.001 |

O ganho fica abaixo de 0.005 em todas as condições. Hipótese para o texto (não testada
isoladamente): o `loss-based` maximiza a confiança da classe-alvo a partir de uma imagem
nula, convergindo para um protótipo da classe do próprio modelo; deltas de poucos passos de
gradiente alteram pouco esse protótipo. Um ataque que use o delta como sinal (casamento de
atualizações, no estilo de Zhu et al. 2019 e Geiping et al. 2020) é o próximo passo natural
e deve ser avaliado com os mesmos controles.

## Tarefa 3: sensibilidade (Etapa 5)

Isolamento sob agregação segura, 5 clientes e subconjuntos aleatórios, salvo indicação.
Utilidade: nestas suítes o modelo global fica fixo, então a acurácia não é informativa;
a relação privacidade x utilidade sob DP vem da `replication_check` (modelo evoluindo).

### Número de clientes (`sens_clients`, 20 sementes; rodadas = 4N)

| clientes | erro relativo L2 | posto de P | cond(P) |
| --- | --- | --- | --- |
| 3 | 7.6e-16 | 3 | 2.7 |
| 5 | 1.5e-14 | 5 | 3.4 |
| 10 | 5.4e-14 | 10 | 5.0 |
| 20 | 2.5e-13 | 20 | 7.9 |

Recuperação exata em todos os tamanhos; o erro cresce com cond(P), na escala do erro de
máquina. Não há ganho de privacidade em aumentar N se as rodadas cobrem `P`.

### Sobreposição dos grupos (`sens_overlap`, 30 sementes, 20 rodadas, N=5)

| tamanho do grupo k | erro relativo L2 | posto de P | cond(P) |
| --- | --- | --- | --- |
| 1 | 1.9e-16 | 5 | 1.7 |
| 2 | 8.0e-16 | 5 | 2.7 |
| 3 | 1.5e-14 | 5 | 3.5 |
| 4 | 4.4e-14 | 5 | 7.4 |
| 5 (participação completa) | 0.73 | 1 | 1.6e64 |

### Número de rodadas (`sens_rounds`, 30 sementes, N=5, k=3)

| rodadas | erro relativo L2 | posto de P |
| --- | --- | --- |
| 3 | 0.55 | 3 |
| 4 | 0.44 | 3 |
| 5 | 0.35 | 4 |
| 6 | 4e-14 (Q3 0.37) | 4 |
| 8 | 3e-14 | 5 |
| 12 | 2e-14 | 5 |
| 20 | 1.5e-14 | 5 |

A transição é abrupta: com posto completo a recuperação passa de erro da ordem de 0.4 a 0.5
para precisão de máquina. Em N=5, k=3, bastam cerca de 8 rodadas para posto completo na
maioria das sementes.

### Violação das condições (`sens_violation`, 30 sementes, minilote de 16, 20 rodadas)

| condição | erro relativo L2 | variação relativa da contribuição entre rodadas |
| --- | --- | --- |
| satisfeitas (modelo fixo, treino determinístico) | 1.5e-14 | 0 |
| modelo global evoluindo | 0.65 | 0.72 |
| semente de treino por rodada (condição 2 violada) | 0.36 | 0.53 |
| as duas violações | 0.74 | 0.86 |
| modelo evoluindo, 60 rodadas | 0.52 | 0.96 |

Violar qualquer condição destrói a exatidão do isolamento (erro 0.36 a 0.74). Mais rodadas
sob modelo evoluindo reduzem pouco o erro (0.65 para 0.52). A hipótese central do ataque
depende, portanto, de o servidor ativo manter o modelo global fixo; isto é uma capacidade
adicional concedida, não do servidor passivo (ver `docs/especificacao.md`, seção 5).

### DP local x rodadas (`sens_dp_rounds`, 20 sementes, agenda ativa de pares)

| noise_scale (absoluta) | 10 rodadas | 20 rodadas | 40 rodadas |
| --- | --- | --- | --- |
| 0.0005 | 0.0235 | 0.0167 | 0.0118 |
| 0.002 | 0.0938 | 0.0667 | 0.0473 |
| 0.005 | 0.2307 | 0.1653 | 0.1177 |

Quadruplicar as rodadas divide o erro por 1.99 a 1.96, como a lei 1/raiz(k) prevê
(`notes/figuras/sens_dp_rounds.png`). O ruído por rodada, portanto, não protege um cliente
cuja contribuição o servidor consegue observar repetidamente. O erro é proporcional ao
ruído (0.0005 para 0.005: fator 9.8).

### HE/CKKS: parâmetros e custo (`sens_he`, 10 sementes por condição)

| condição | erro numérico da agregação | erro do isolamento | cifra por cliente | agregação | decifração |
| --- | --- | --- | --- | --- | --- |
| N=4096, escala 2^20 | 0.126 | 0.173 | 324 KB | 16.2 ms | 3.3 ms |
| N=8192, escala 2^40 (padrão) | 2.7e-7 | 3.5e-7 | 663 KB | 24.7 ms | 6.4 ms |
| N=16384, escala 2^40 | 1.5e-6 | 1.6e-6 | 658 KB | 29.2 ms | 6.1 ms |
| N=16384, escala 2^50 | 2.0e-9 | 2.0e-9 | 734 KB | 23.2 ms | 5.8 ms |
| N=8192, 3 clientes | 2.3e-7 | 2.0e-7 | 663 KB | 15.7 ms | 5.9 ms |
| N=8192, 10 clientes | 3.5e-7 | 5.6e-7 | 663 KB | 35.4 ms | 6.0 ms |

Com escala 2^20 a precisão é insuficiente (erro 12.6%) e o isolamento passa a errar; a
partir de 2^40 o erro numérico é desprezível frente à exatidão do isolamento. O tamanho da
cifra por cliente é independente do número de clientes; o tempo de agregação cresce com ele.
Em nenhum caso a criptografia foi quebrada: o servidor só usa agregados decifrados
legitimamente (seção 5.3 da especificação).

## Limitações e pontos de atenção

- A inversão avaliada é a do artigo SBSeg 2025 (MLP 784-10-10, MNIST, 5 clientes); o
  resultado de ganho nulo não se generaliza para ataques por casamento de atualização,
  modelos maiores ou LoRA.
- Réplica estatística, não bit a bit (float32 contra float64; geradores diferentes).
- Convenção de DP: absoluta sobre os pesos (como no artigo) nestas suítes; a convenção
  relativa ao delta da plataforma não foi usada aqui.
- HE: decifração colaborativa simulada; não é CKKS multi-chave (seção 7.3 da especificação).
- Na `sens_dp_rounds` e demais suítes de isolamento o modelo global é fixo; utilidade só
  é interpretável na `replication_check`.
- O `scripts/run_suite.py` chegou a perder uma linha de progresso por escrita concorrente
  (corrigido; execuções faltantes foram completadas).

## Próximos passos sugeridos

1. Ataque por casamento de atualização (DLG/Inverting Gradients) com o delta isolado,
   avaliado com os mesmos controles e baselines.
2. Verificar a tabela numérica do artigo para fechar a equivalência quantitativa da réplica.
3. Cenário LoRA/PEFT e custos de HE com mais parâmetros, conforme cronograma.
