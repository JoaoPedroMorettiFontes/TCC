# Plano da monografia (cerca de 60 páginas)

Mapa de cada capítulo para o material que já existe no repositório: seções do guia
(`docs/guia_completo.md`), da especificação (`docs/especificacao.md`), suítes
(`resultados_suites/`), tabelas (`notes/figuras/tabelas.md`) e figuras (`notes/figuras/`).
As páginas são estimativas. Regras de texto do guia, seção 2: sem travessão, sem a sigla em
inglês para "produto mínimo", citações numéricas, sem superafirmar novidade, resultados
negativos valem.

**Linha do texto.** O trabalho parte do artigo do SBSeg 2025 [12]: dois ataques de inversão de modelo,
o loss-based e o naive, contra privacidade diferencial em aprendizado federado. O TCC (1) transforma o código do artigo em
plataforma modular, (2) repete o experimento com controles, (3) o estende com as defesas
criptográficas da proposta e com LoRA e (4) mostra que a plataforma aceita outros ataques, usando
como prova os que a proposta nomeia (isolamento de contribuições e inversão de gradientes),
implementados como extensões. O peso das páginas segue essa ordem.

**Loss-based e naive são dois ataques.** O texto descreve cada um na própria subseção (o que o servidor
precisa, algoritmo, parâmetros) e dá a cada um a própria tabela de resultados, com o próprio controle.
O que é comum (cenário, controles, métricas) aparece uma vez só.

| Capítulo | Páginas | Conteúdo | Fonte no repositório |
| --- | --- | --- | --- |
| Elementos pré-textuais | 8 | capa, folha de rosto, resumo, abstract, listas, sumário | |
| 1. Introdução | 5 | contexto, problema (implementações dispersas), o ponto de partida [12], objetivos da proposta, contribuições sem superafirmar, organização | guia 1 e 2; proposta |
| 2. Fundamentação | 10 | FL e FedAvg [1, 2]; modelos de ameaça (passivo, ativo); inversão de modelo [11] e os dois ataques de [12], loss-based e naive, um de cada vez; DP [36, 37]; agregação segura [15]; HE e CKKS [30, 31, 32, 46]; LoRA [24]; métricas (SSIM [39], correlação com a classe, controles) | guia 3.1 a 3.3, 3.5.2, 3.6, 3.7; especificação 5 e 6.1 |
| 3. Trabalhos relacionados | 5 | o artigo do SBSeg 2025 [12] em detalhe; ataques que a plataforma aceita como extensão: isolamento multi-rodada [13, 14], inversão de gradientes [4, 5, 6, 7], servidor que adultera o modelo [18], pertencimento [22, 23]; plataformas: o Flower [3] e, em especial, o FedSecurity [47], com uma tabela de comparação (o que cada uma mede, quem é o adversário, defesas avaliadas) | guia 3.4, 3.5, 5, 10 |
| 4. A plataforma | 10 | arquitetura e interface comum; o que o servidor observa (cada cliente, alguns ou só a soma) e o que ele pode fazer, com o desenho baixado da prévia; catálogo, núcleo e extensões (ligar, desligar, remover, acrescentar; os exemplos de `plugins/`); registro por execução; suítes, fila, relatório; interface montada a partir do catálogo; testes, inclusive o que roda o núcleo sem extensão alguma; validação contra o Flower | guia 3.2, 4 (sobretudo 4.6 e 4.9), 6.5; especificação 2, 3 e 5; `plugins/README.md` |
| 5. Metodologia experimental | 4 | cenários e dados; a réplica do artigo; controles obrigatórios (modelo sem o cliente, modelo sem treino, imagem em branco, ganho pareado); por que a SSIM sozinha engana e o que a correlação corrige; sementes; Wilcoxon pareado com Holm | guia 3.6, 4.5, 5, 6 (abertura) |
| 6. Resultados | 14 | seções abaixo | |
| 7. Discussão | 4 | o que o loss-based e o naive revelam (a classe, não o cliente) e em que diferem; as três distinções (criptografia x protocolo, passivo x ativo, confidencialidade x inferência); limitações e ameaças à validade | guia 3.7, 7, 9 |
| 8. Conclusão | 2 | objetivos cumpridos (tabela do guia 7) e trabalhos futuros (guia 8) | guia 7, 8 |
| Referências e apêndices | 4 ou mais | referências; apêndice com as tabelas completas e um exemplo de YAML; se faltar espaço no capítulo 6, os detalhes das extensões | `docs/referencias.md`; `notes/figuras/tabelas.md` |

## Capítulo 6, seção por seção

As quatro primeiras seções são o centro do capítulo (cerca de 10 páginas); a 6.5 cabe em 4.

| Seção | Pergunta | Suítes | Figuras | Guia |
| --- | --- | --- | --- | --- |
| 6.1 O experimento de [12] com controles: loss-based e naive | os resultados do artigo se repetem em cada ataque? o que cada um revela: a classe ou o cliente? | replication_check, inversion_signal | replication_check, inversion_signal_*, vitrine_loss_based, vitrine_naive | 5, 6.1 |
| 6.1 (fim) Além do MNIST | a conclusão vale para outros dados, para redes maiores e para um loss-based que otimiza mais? | conjuntos_inversao | conjuntos_inversao | 6.1.1 |
| 6.1 (fim) Treino convergido | o que muda com 100 e 200 rodadas em vez das 50 do artigo? | rodadas_inversao | rodadas_inversao | 6.1.2 |
| 6.1 (fim) Mais tempo de ataque | 3000 iterações bastam para cada ataque? o ruído segura um ataque mais longo? | iteracoes_inversao | iteracoes_inversao | 6.1.3 |
| 6.2 Defesas contra o loss-based e o naive | esconder a atualização protege? o ruído protege? a que custo de acurácia? | defesas_inversao | defesas_inversao | 6.2 |
| 6.3 Custos das defesas | tempo por etapa, bytes enviados e memória de cada defesa | custos_defesas, sens_he, lora_he | sens_he_*, lora_he | 6.4, 6.6, 6.9 |
| 6.4 Ajuste fino com LoRA | o posto baixo muda o que cada ataque revela? quanto custa em acurácia? | lora_inversao | lora_inversao | 6.3 |
| 6.5 A plataforma com outros ataques (extensões) | | | | |
| 6.5.1 Isolamento multi-rodada | o servidor separa um cliente da soma? quando deixa de separar? | sens_clients, sens_overlap, sens_rounds, sens_violation, sens_dp_rounds, def_batch_partition, inversion_regimes | sens_*, def_batch_partition, inversion_regimes_* | 6.6, 6.7 |
| 6.5.2 Inversão de gradientes | o que se reconstrói quando o servidor só vê agregados? quanto ruído desfaz isso? | gi_regimes, gi_capacity, gi_dp, gi_utility, gi_labels, gi_datasets, gi_conjuntos_favoravel, gi_janela_ssim, gi_orcamento, mia_regimes, lora_rank, lora_camadas | gi_regimes_*, gi_capacity, gi_dp, gi_utility, gi_galeria, lora_rank | 6.8, 6.9 |
| 6.5.3 Servidor que adultera o modelo | o que muda quando o servidor altera o modelo enviado? | gi_imprint | imprint_lote | 6.10 |

## O que não bloqueia a escrita

Itens do roteiro (guia 8) que podem entrar como trabalhos futuros: DP com recorte e epsilon
contra o pertencimento; LoRA x DP; variantes do servidor ativo [17, 19];
contagem de rótulos com p médio interpolado [45]; Dockerfile; conferir o texto de [7], da
versão CCS de [15] e de [30].
