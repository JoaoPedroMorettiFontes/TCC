# Resultados preliminares do cenário controlado (outubro/2026)

> **Registro histórico (2026-12-15).** Este arquivo é uma nota de trabalho de uma etapa
> anterior e não é mais atualizado. Os números e as interpretações vigentes, conferidos na
> revisão de 2026-12-15 (métricas corrigidas, testes pareados, atribuições revistas), estão em
> `docs/guia_completo.md` e nos CSVs de `resultados_suites/`. Divergências entre este arquivo e
> o guia se resolvem a favor do guia.

Nota de trabalho para discussão com o orientador. Números reproduzíveis via
`scripts/run_controlled.ps1`, `scripts/run_sensitivity.ps1` e
`python scripts/collect_results.py` (tabela em `results/results_summary.csv`).
Ambiente: Windows 11, Python 3.14.3, torch 2.14.1+cu126 (GTX 1650), TenSEAL 0.3.18,
Flower 1.40.0.

## Montagem

MNIST, MLP 784→10→10, 5 clientes com 50 amostras IID cada, treino local 5 épocas,
lr 0.1, batch 16, CPU (determinismo bit a bit verificável). Ataque: isolamento de
contribuições por mínimos quadrados sobre observações acumuladas multi-rodada
(`A = P G`), com a condição de modelo global fixo e treino local determinístico
(contribuições constantes verificadas: desvio relativo entre rodadas = 0.0).

Todos os ataques usam *somente* o que o servidor legitimamente observa: agregados
por rodada (após agregacção segura simulada ou decifração colaborativa do CKKS) e a
matriz de participação que o servidor conhece ou controla.

## Resultados (semente 42, exceto onde indicado)

| Experimento | Defesa | Rodadas | posto(P) | rel_L2 médio da recuperação |
| --- | --- | --- | --- | --- |
| Composição aleatória | agregação segura | 12 | 5 | 2e-14 (exata) |
| Servidor ativo (agenda de pares) | agregação segura | 10 | 5 | 5e-16 (exata); cond(P)=1.63 |
| Participação completa (controle negativo) | agregação segura | 6 | 1 | 0.69 (falha) |
| DP local, noise_scale=0.002 | agregação segura | 10 | 5 | 1.2e-3 |
| DP local, noise_scale=0.01 | agregação segura | 10 | 5 | 5.8e-3 |
| DP local, noise_scale=0.05 | agregação segura | 10 | 5 | 2.9e-2 |
| DP local 0.01, agenda repetida 2x | agregação segura | 20 | 5 | 4.1e-3 |
| DP local 0.01, agenda repetida 4x | agregação segura | 40 | 5 | 2.9e-3 |
| CKKS (TenSEAL, protótipo) | HE | 12 | 5 | 3.5e-7 |

Sementes 1 a 3 (composição aleatória): recuperação exata em todas
(rel_L2 ~2e-14), posto 5, cond(P) entre 3.98 e 5.97.

## Leitura dos resultados

1. **O canal explorado é o processo multi-rodada, não a criptografia.** Com
   agregação segura (servidor vê apenas somas) a recuperação é exata em precisão
   de máquina; com CKKS, o limite é o erro numérico da própria aritmética
   homomórfica (~2.6e-7 por rodada), não a confidencialidade das cifras.
2. **A composição controlada pelo servidor importa.** A agenda de pares
   (servidor ativo) atinge posto completo com 10 rodadas e cond(P)=1.63, contra
   cond(P)≈4 a 6 da composição aleatória; participação completa (posto 1) é o
   único caso em que o ataque falha.
3. **O ruído de DP é atenuado pela acumulação multi-rodada.** Repetir a agenda
   de pares k vezes reduz o erro da recuperação na proporção ~1/√k
   (k=1: 5.8e-3; k=2: 4.1e-3; k=4: 2.9e-3), como previsto pela média implícita
   nos mínimos quadrados. Em todos os casos com ruído a similaridade de cosseno
   ficou acima de 0.9996: a **direção** da contribuição permanece praticamente
   exposta mesmo sob DP local moderada.
4. **Custos registrados** (eficiência): cifra CKKS de ~663 KB por cliente
   (vetor de 7960 parâmetros em 2 cifras), agregação sobre cifras ~20 ms,
   decifração ~5 ms; agregação segura com 382 KB de comunicação de máscaras por
   rodada de 3 clientes.

## Limitações e próximos passos

- O cenário acima usa a condição controlada (modelo global fixo); a extensão
  natural é medir a degradação da recuperação quando o modelo evolui normalmente
  entre rodadas (contribuições variáveis) e quando apenas parte dos clientes é
  reamostrada com sobreposição parcial.
- O protótipo HE não é FHE multi-chave (ver `docs/especificacao.md`, seção 7.3);
  a decifração colaborativa é simulada no ambiente controlado.
- A simulação do Flower (Ray) não inicializa nesta máquina; adapter validado por
  testes unitários e execução pendente em ambiente com Ray funcional.
- Próximos experimentos previstos: inversão de gradientes sobre as contribuições
  recuperadas; cenário de adaptação eficiente (LoRA); varredura de custos de HE
  (grau de polinômio, número de clientes).

## Decisões pendentes (registro para a próxima sessão)

- **Portar os ataques do artigo SBSeg 2025 (loss-based e naive)** para
  `attacks/gradient_inversion/`, decisão adiada nesta sessão. Ao fazer o port,
  buscar o repositório MIT (github.com/GTA-UFRJ/Model-Inversion-DP-Module) para
  fidelidade: descida de gradiente na perda de entropia cruzada da classe-alvo
  (momentum 0.9, até 3000 iterações, clip [0,1]); ataque naive por perturbação
  localizada aceita quando aumenta a confiança da classe-alvo; avaliação com
  MSE/PSNR/SSIM, 30 sementes e teste de Mann-Whitney U contra a melhor
  correspondência real do cliente.
- Alinhar a convenção de DP para comparação direta com o artigo: o ruído do
  artigo é aplicado nos pesos do cliente (noise_scale 0.0 a 0.1); o da
  plataforma é aplicado no delta (sigma = noise_scale * ||v||_2 / sqrt(d)).
- Encaixe dos ataques: regime individual (deltas por cliente) e regime agregado
  (contribuições G_hat recuperadas pelo isolamento multi-rodada).

## Inversão de modelo: réplica do artigo SBSeg 2025 (2026-11-10)

Conferência contra o código original (GTA-UFRJ/Model-Inversion-DP-Module). Os algoritmos
loss-based e naive foram portados fielmente (teste numérico contra cópia do original:
diferença < 1e-3, apenas float32 vs float64). O cenário foi ajustado em
`experiments/configs/paper_replication.yaml` para o que o código original faz de fato:
lote completo (5 passos de GD por rodada, não minilote), inicialização N(0, 0.01) com
vieses nulos, amostras sorteadas por cliente com possível sobreposição, DP como ruído
absoluto N(0, noise_scale) sobre os pesos. Divergência texto/código: o momentum 0.9
citado não é aplicado no código original; mantido 0.0.

Varredura: 30 sementes x 5 níveis de ruído, 50 rodadas, cliente-alvo 0, 10 classes
(`scripts/run_inversion_sweep.py`; dados em `results/inversion_sweep*.csv`, não versionados).
Mediana entre sementes:

| noise_scale | SSIM loss | SSIM naive | PSNR loss (dB) | acurácia global |
| --- | --- | --- | --- | --- |
| 0.00 | 0.209 | 0.127 | 12.10 | 0.809 |
| 0.02 | 0.099 | 0.083 | 11.67 | 0.804 |
| 0.05 | 0.048 | 0.039 | 11.21 | 0.773 |
| 0.07 | 0.047 | 0.030 | 11.08 | 0.748 |
| 0.10 | 0.073 | 0.025 | 10.96 | 0.707 |

Mann-Whitney contra ruído 0: SSIM cai de forma significativa já em 0.02 (p ~ 3e-11, loss e
naive). Leitura: ruído baixo já degrada a reconstrução, em linha com a conclusão
qualitativa do artigo. Pontos a conferir antes de afirmar equivalência: (i) a acurácia
global aqui cai a 0.748 em 0.07, enquanto o artigo reporta estabilidade até ~0.07 (a
métrica do artigo é medida sobre os dados do cliente, a daqui sobre o teste do MNIST);
(ii) o SSIM do loss-based sobe de 0.047 (0.07) para 0.073 (0.10), não monotônico;
(iii) a baixa SSIM absoluta sem ruído (0.21) deve ser comparada com os números do artigo.

> Atualização (2026-11-10): as Etapas 4 e 5, com controles para a inversão de modelo e
> as análises de sensibilidade, estão em `notes/resultados_etapa4_5.md`.
