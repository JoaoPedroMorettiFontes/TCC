# PROMPT DE INÍCIO — NOVA SESSÃO DO OPENCODE (implementação do TCC)

> Instruções: leia este arquivo por inteiro antes de fazer qualquer coisa.
> Ele é o briefing completo da situação. O documento da proposta já está
> FINALIZADO e APROVADO — não altere o documento. Seu trabalho agora é
> implementar o projeto de pesquisa aqui descrito, começando pelas
> "Primeiras tarefas" da seção 10.

---

## 1. Quem eu sou e qual é o projeto

- **Aluno:** João Pedro Moretti Fontes Ferreira (joaomoretti.20221@poli.ufrj.br)
- **Instituição:** UFRJ, Escola Politécnica, curso Computação e Informação
- **Orientador:** Prof. Miguel Elias Mitre Campista (GTA — Grupo de Teleinformática e Automação, UFRJ)
- **TCC (Engenharia de Computação, nível graduação):** implementar a plataforma de
  testes de ataques e defesas de privacidade em aprendizado federado descrita na
  proposta (seção 3), conforme a metodologia em 6 etapas (seção 4).
- **Prazo:** defesa ideal em dezembro/2026; cronograma nominal outubro/2026 a
  fevereiro/2027 (5 meses, com folga — executar mais rápido quando possível).

## 2. O documento da proposta (NÃO ALTERAR)

- Arquivo final: **`Proposta_TCC_Joao_Pedro_Moretti_Ferreira_envio.odt`** (no diretório do projeto).
- Versão final aprovada e apresentada ao orientador. Contém gráfico de Gantt embutido.
- **NÃO modifique este arquivo em nenhuma hipótese.** Novos documentos de pesquisa
  (especificações, anotações, papers) devem ir para `docs/` ou `notes/`.
- O template original da UFRJ (`Modelo de Proposta de Projeto de Graduacao (1).odt`)
  e versões intermediárias (`..._simplificada.odt`, `..._v1.odt` etc.) são histórico.

## 3. O que a proposta define (enquadramento aprovado)

**Tema:** plataforma modular para testes de ataques e defesas de privacidade em
aprendizado federado (FL).

**Problema:** cada trabalho da área define seu próprio ambiente, seus ataques e
suas métricas — isso dificulta reprodução, comparação justa e investigação
sistemática do que permanece explorável sob diferentes configurações de proteção.

**A plataforma organiza os experimentos em três dimensões configuráveis:**
1. **Ambiente federado** — clientes, servidor, agregação, seleção de participantes e rodadas controláveis; treinamento determinístico; registro de configurações e resultados (reprodutibilidade).
2. **Ataques** — pelo menos: (a) **isolamento de contribuições individuais a partir de observações acumuladas ao longo de múltiplas rodadas** (hipótese central: o servidor controla/observa a composição dos grupos e tenta isolar a contribuição de um cliente); (b) **inversão de gradientes** (incorporável conforme viabilidade). Manipulações ativas do servidor também devem ser suportadas.
3. **Defesas** — (a) **privacidade diferencial** como referência; (b) **agregação segura**; (c) **criptografia homomórfica como extensão experimental**: clientes cifram atualizações, o servidor agrega cifras, decifração colaborativa simulada no ambiente controlado. Importante: o protótipo HE é baseado em CKKS (biblioteca de mercado) e **não** equivale a implementar FHE multi-chave (ver protocolo FedAvg-FHEMK, seção 5).

**Modelos de ameaça (separados, não misturados):**
- **Servidor passivo (honesto-mas-curioso):** executa o protocolo e usa apenas as informações legitimamente reveladas (cifras, agregados decifrados, modelo global).
- **Servidor ativo:** além disso, usa capacidades explicitamente concedidas pelo modelo de ameaça: manipular o modelo distribuído e a composição dos grupos de participantes. Ataques ativos são **extensões do modelo de ameaça original** (o protocolo de referência FedAvg-FHEMK assume servidor semi-honesto) — não vulnerabilidades do protocolo original.

**Modelos/datasets:** deixados em aberto na proposta, escolhidos na implementação por três critérios: viabilidade computacional, controlabilidade experimental (determinismo/reprodutibilidade) e licenças abertas. Direção de trabalho: cenário controlado (modelo/dados pequenos, ex. MNIST + MLP ou equivalente) para validação e para as condições matemáticas do ataque de isolamento; cenário de adaptação eficiente de parâmetros (família PEFT, ex. LoRA) como cenário moderno secundário.

**Métricas:**
- Privacidade: conforme a modalidade (SSIM/PSNR/MSE para imagens; exatidão em nível de token, correspondência exata de sequência, distância de edição, taxa de recuperação de tokens para texto; BLEU/ROUGE apenas como secundárias); acurácia de inferência de pertencimento quando aplicável.
- Utilidade: acurácia/F1/perplexidade conforme a tarefa.
- Eficiência: tempos de cifragem/agregação/decifração, tamanho das cifras, comunicação, memória; corretude numérica da agregação cifrada.

**Resultados negativos são válidos e científicos** — demonstrar que um ataque deixa de ser viável sob uma defesa é contribuição tanto quanto demonstrar vazamento. Não assuma que ataques funcionam: formule como hipóteses com condições explícitas (ex.: modelo global fixo entre rodadas, treinamento local determinístico, mesmos hiperparâmetros, controle da participação).

## 4. Metodologia (6 etapas — implementar nesta ordem)

1. **Especificação da plataforma e dos modelos de ameaça** — revisão bibliográfica focada; arquitetura modular; requisitos de configuração; modelos de ameaça (passivo/ativo).
2. **Implementação do ambiente federado** — núcleo (cliente, servidor, agregação, seleção de participantes, múltiplas rodadas); configurável; registro de configurações e resultados.
3. **Integração dos ataques e mecanismos de defesa** — interface comum de experimentação; primeiro o isolamento multi-rodada; inversão de gradientes depois; DP como referência; HE como extensão experimental (agregação sobre cifras com decifração colaborativa).
4. **Avaliação experimental** — comparativos variando ambiente, modelos de ameaça e proteções; condições em que ataques recuperam (ou não) informação.
5. **Análise de sensibilidade e custos** — nº de clientes, sobreposição de grupos, parâmetros das adaptações, parâmetros criptográficos; privacidade × utilidade × eficiência.
6. **Consolidação e disponibilização** — documentação, configs, sementes, logs, scripts de reprodução; repositório reproduzível; limitações.

**Contingência:** concluídas as etapas 1–4 no cenário controlado, o trabalho já caracteriza contribuição válida (responde o que a defesa protege e o que permanece exposto).

## 5. Protocolo de referência de HE: FedAvg-FHEMK (não tenho o PDF no folder)

- **Referência:** ROSA, G. S.; PEREIRA, H. V. L. FedAvg-FHEMK: Aprendizado Federado Seguro com Criptografia Homomórfica Multi-Chave Eficiente. In: SBRC 2026 (XLIV Simpósio Brasileiro de Redes de Computadores e Sistemas Distribuídos), p. 786–799. DOI: 10.5753/sbrc.2026.19794
- **PDF público:** https://sol.sbc.org.br/index.php/sbrc/article/view/42329/42096
- **O que é (verificado lendo o paper):** protocolo de FL seguro com FHE multi-chave (arranjo multi-chave modificado, linhagem CDKS); uma única rodada de comunicação por iteração; processamento concentrado em operações quase-lineares; adequado a cross-silo estável (fase de setup custosa; não tolera dropouts); garante proteção contra servidor **semi-honesto** mesmo sob colusão de até P−2 clientes.
- **Avaliação do paper (verificada):** MNIST com MLP e CIFAR-10 com ResNet-20; P = 10 clientes; 20 rodadas; cenários IID e Non-IID. **Não usa LLMs nem LoRA.**
- **Uso no TCC:** é o protocolo de referência do lado criptográfico; a plataforma estuda o que sobrevive quando o servidor sai do modelo semi-honesto (extensão de threat model). Reproduzir o arranjo multi-chave completo NÃO é requisito — é análise de viabilidade/menor prioridade. O código dos experimentos é anunciado como disponível no paper (procurar repositório público, provavelmente no GitHub do autor).

## 6. O meu artigo anterior (motivação do TCC — não tenho o PDF no folder)

- **Referência ABNT:** MANHÃES, B. V.; FERREIRA, J. P. M. F.; THOMAZ, G. A.; CAMPISTA, M. E. M. Avaliação da Privacidade Diferencial Aplicada ao Aprendizado Federado Através de Ataques de Inversão de Modelo. In: SBSeg 2025 (25º Simpósio Brasileiro de Cibersegurança), Foz do Iguaçu/PR, p. 211–225. DOI: 10.5753/sbseg.2025.11428
- **Código público (USE):** https://github.com/GTA-UFRJ/Model-Inversion-DP-Module (branch main, licença MIT)
- **Resumo técnico do repositório (inspecionado em sessão anterior):**
  - Python puro + NumPy, sem framework de DL. MLP 784→10→10 (ReLU + softmax) implementado à mão; MNIST em CSV (download automático de python-course.eu).
  - FL simulado: 5 clientes × 50 amostras cada (split aleatório); 50 rodadas; 5 épocas locais; lr 0.1; agregação = média dos pesos.
  - **Extração para ataque:** pesos do cliente atacado (o de menor nº de amostras) após o treino local, por rodada.
  - **Dois ataques:** (1) "loss-based": reconstrução da imagem via gradiente descendente na perda de entropia cruzada da classe-alvo (momentum 0.9, ≤3000 iterações, clip [0,1]); (2) "naive": escalada por perturbação localizada aleatória aceita quando aumenta a confiança da classe-alvo.
  - **Defesa:** privacidade diferencial local — ruído gaussiano adicionado aos pesos do cliente (noise_scale 0.0 a 0.1).
  - **Métricas:** MSE, PSNR e SSIM (scikit-image) entre a reconstrução e a melhor correspondência real do cliente; acurácia do modelo global; teste de Mann-Whitney U; 30 seeds; tratamento de exceções por (seed, classe).
  - **Conclusões:** ruídos baixos já mitigam significativamente a reconstrução; acurácia estável até ruído moderado (~0.07).
  - **Limitações (por isso o TCC evolui):** monolítico, sem HE, servidor honesto, NumPy puro.
- **Reuso no TCC:** a metodologia de avaliação (SSIM/PSNR/MSE + seeds + testes estatísticos) serve de baseline de validação da nova plataforma; o cenário controlado do TCC é a continuação natural (FL determinístico + ataque multi-rodada + HE).

## 7. Estado da arte essencial (verificado; use para a revisão da Etapa 1)

**Vazamento multi-rodada (núcleo da hipótese central):**
- SO, J.; ALI, R. E.; GULER, B.; JIAO, J.; AVESTIMEHR, S. Securing Secure Aggregation: Mitigating Multi-Round Privacy Leakage in Federated Learning. AAAI 2023; eprint IACR 2021/771. → Agregação segura garante privacidade por rodada, mas participação parcial entre rodadas vaza os modelos individuais em nº de rodadas linear no nº de usuários; propõe Multi-RoundSecAgg (métrica de privacidade multi-rodada + seleção estruturada).
- LAM, M. et al. Gradient Disaggregation: Breaking Privacy in FL by Reconstructing the User Participant Matrix. ICML 2021 (PMLR v139). → Múltiplas rodadas de agregados + side-channel de participação → reconstrói a matriz de participação P e resolve G_agg = P·G_ind, quebrando a agregação segura; funciona com FedAvg e mesmo com ruído.
- MONTAÑA-FERNÁNDEZ, P.; ORTEGA-FERNÁNDEZ, I. An Efficient Gradient-Based Inference Attack for FL. arXiv:2512.15143 (dez/2025). → MIA pela evolução temporal dos gradientes da última camada ao longo de múltiplas rodadas; conclui que FL multi-rodada aumenta a vulnerabilidade.
- AGIC (arXiv:2204.13784): inversão aproximada explorando múltiplas épocas/updates do FedAvg.

**Ataques em PEFT/LoRA (o cenário moderno — não reivindicar como novidade):**
- SAMI, H. U. et al. Gradient Inversion Attacks on Parameter-Efficient Fine-Tuning. CVPR 2025 (pp. 10224–10234). → Inversão em adaptadores com design malicioso do modelo pré-treinado; imagens, batches grandes. Código: github.com/PEFTLeak/Inversion
- SAMI, H. U.; SEN, S.; GULER, B. MineGrad: Gradient Inversion Attacks on LoRA Fine-Tuning. AISTATS 2026; arXiv:2608.01521. → Ataque analítico com modelo pré-treinado envenenado + parâmetros LoRA; linguagem e visão; não exige nº de tokens < posto. Código: github.com/info-ucr/MineGrad
- XIE, J. et al. ReCIT. arXiv:2504.20570 (2025). → Reconstrução completa (contexto + PII) a partir de gradientes PEFT; extração de tokens por filtros + pareamento.
- CHEN, S. et al. Reconstructing Training Data from Adapter-based Federated LLMs. WWW 2026; arXiv:2601.17533. → Ataque UTR; ROUGE-1/2 > 99 em GPT2-Large/BERT/Qwen2.5-7B.
- SHI, S. et al. From Efficiency to Leakage (NeuroImprint). arXiv:2606.20553 (2026). → Servidor malicioso transforma adaptador PEFT em backdoor de privacidade (neurônios de memorização; reconstrução de forma fechada; 59–79% de recuperação; stealth; funciona sob LoRA).

**Servidor ativo:**
- BOENISCH, F. et al. Attack of the Tails. NeurIPS 2020 (trap weights).
- OASIS. arXiv:2311.13739 (defesa contra reconstrução ativa; caracteriza os ataques CAH/RTF).
- CARLETTI, V. et al. SoK: Gradient Inversion Attacks in FL. USENIX Security 2025 (taxonomia completa; correlação temporal multi-rodada).
- NGUYEN, T. et al. Active Membership Inference under LDP. AISTATS 2023; arXiv:2302.12685 (servidor desonesto quebra até LDP).

**Segurança do HE (relevante para a extensão homomórfica):**
- LI, B.; MICCIANCIO, D. On the Security of Homomorphic Encryption on Approximate Numbers. EUROCRYPT 2021; eprint 2020/1533. → CKKS não é seguro com decifrações reveladas (ataque passivo de recuperação de chave); notion **IND-CPA-D**. Implicação direta: decifrações repetidas do agregado ao longo das rodadas vazam informação da chave/ruído — limitar nº de decifrações ou aplicar noise flooding.
- LI, B.; MICCIANCIO, D.; SCHULTZ, M.; SORRELL, J. Securing approximate HE using DP. CRYPTO 2022; eprint 2022/816.
- OpenFHE: default tolera N_d ≥ 128 decifrações (CKKS_M_FACTOR).
- eprint 2024/127: ataques IND-CPA-D também em FHE exatos com corretude imperfeita (incl. versões threshold).

**HE + FL (sistemas):**
- FedAvg-FHEMK (seção 5).
- LIU, J. et al. SHE-LoRA. ICLR 2026; arXiv:2505.21051. → HE seletiva + LoRA federado; usa TenSEAL (CKKS, poly 8192) + Flower; cifra subconjunto sensível; reduz comunicação ~99,71% e cifragem ~99,87% vs HE total; resiste a DAGER e MIA. **Código público: github.com/liyan2015/SHE-LoRA** (tem pipeline Flower: flowertune_llm/).
- BlindFL. arXiv:2501.11659 (Flower + Pyfhel/CKKS; segmentação do modelo por cliente).
- FAS. arXiv:2501.12911 (HE seletiva + DP + scrambling no Flower).
- MA, J. et al. xMK-CKKS. Int. J. Intelligent Systems 37(9), 2022.
- BatchCrypt (USENIX ATC 2020); Poseidon (arXiv:2009.00349); FROELICHER, D. et al. (MPHE federated analytics, Nature Communications 2021).

**Benchmarks/plataformas de ataques e defesas em FL (nossos comparáveis):**
- FEDLAD. arXiv:2411.03019 (Baglin; Zhu; Hadfield). Benchmark de ataques de deep leakage e defesas sobre Flower; inclui ataques multi-observação; **sem HE**.
- ByzFL (arXiv:2505.24802); FedSecurity (FedML); FLPoison (arXiv:2502.03801).

**Clássicos:** McMAHAN (FedAvg, AISTATS 2017); ZHU (DLG, NeurIPS 2019); GEIPING (Inverting Gradients, NeurIPS 2020); HUANG et al. (Evaluating GI attacks and defenses, NeurIPS 2021); BONAWITZ (Secure Aggregation, CCS 2017); HU, E. J. et al. (LoRA, ICLR 2022); CHEON et al. (CKKS, ASIACRYPT 2017); KAIRouz et al. (Advances and Open Problems in FL, 2021).

## 8. Stack tecnológica (decidida) e ambiente desta máquina (verificado)

**Stack:**
- Python ≥ 3.11; **Flower** (framework FL — v1.29+; tem DP e SecAgg/SecAgg+ nativos; NÃO tem HE nativo — nosso módulo preenche isso);
- **PyTorch**; **HuggingFace PEFT** (adaptação eficiente; ex. LoRA);
- **TenSEAL** (CKKS sobre Microsoft SEAL) para o protótipo de agregação homomórfica; candidato a integrar depois: OpenFHE-python (tem multi-key nativo, C++) — como análise de viabilidade;
- scikit-image, SciPy, pandas, Matplotlib; Git; Docker (opcional).

**Ambiente desta máquina (verificado agora):**
- Windows 11 (win32), PowerShell 5.1. Shell: powershell; evitar `&&` (usar `;`/`if ($?)`).
- Python 3.14.3 + pip 26.1.2 — **TenSEAL 0.3.18 tem wheel cp314 win_amd64 ✓; PyTorch resolve ✓; NumPy 2.4.4 ✓** (verificado com `pip install --dry-run`).
- **GPU: NVIDIA GeForce GTX 1650, 4 GB VRAM** (nvidia-smi funcional). GPU é requisito da proposta (treinamento local). Modelos pequenos também rodam em CPU.
- pypdf 6.6.2 instalado; **não há** LaTeX, pandoc nem LibreOffice (documentos ODT são manipulados via Python: zipfile + ElementTree — ver tools/).

## 9. Regras de conduta (herdadas; respeite)

1. **Não alterar** `Proposta_TCC_Joao_Pedro_Moretti_Ferreira_envio.odt` (final/aprovado).
2. Textos em português: **sem travessão (—)**; **não usar o termo "MVP"** (dizer "escopo mínimo" ou "contingência").
3. **Não superafirmar novidade:** o estado da arte (seção 7) já cobre ataques a LoRA/PEFT e integrações HE+LoRA; a lacuna explorada é a avaliação sistemática dos canais que sobrevivem à proteção criptográfica sob servidores passivo e ativo.
4. **Ataques são hipóteses:** identificar explicitamente as condições em que funcionam ou falham; resultados negativos válidos.
5. **Manter as distinções:** (i) quebrar a criptografia vs. explorar o protocolo/saídas reveladas; (ii) servidor passivo vs. ativo (ativos = extensão do threat model, não falha do protocolo original); (iii) confidencialidade criptográfica vs. privacidade contra inferência.
6. Citações em formato numérico [N] quando escrever textos técnicos.
7. Reprodutibilidade sempre: seeds, configs (YAML/TOML), logs estruturados, métricas salvas em CSV/JSON.

## 10. Primeiras tarefas sugeridas (nesta ordem)

1. **Inventário + ambiente:** confirmar o estado do diretório; testar `import torch`, `import tenseal`, `nvidia-smi`; instalar torch (com CUDA se viável para a GTX 1650; senão CPU), tenseal, flower, peft, transformers, scikit-image, scipy, pandas, matplotlib; `git init`.
2. **Especificação (Etapa 1):** em `docs/`, escrever a especificação da arquitetura da plataforma: módulos, interfaces (ataques/defesas plugáveis), registro de experimentos (schema de resultado: id, timestamp, seed, config FL/LoRA/cripto, métricas de privacidade/utilidade/eficiência), modelos de ameaça formalizados (passivo/ativo, com as capacidades explícitas).
3. **Esqueleto do repositório** (estrutura modular sugerida):
   ```
   federated/ (client, server, aggregation, participant_selection)
   attacks/   (isolation/, gradient_inversion/)
   defenses/  (dp/, secure_agg/, he/)
   models/    (cenário controlado; adaptação eficiente)
   data/      (carregamento; partições federais IID/Non-IID)
   experiments/ (runner, configs YAML)
   evaluation/  (métricas de privacidade, utilidade, eficiência)
   docs/, scripts/, tests/
   ```
4. **Núcleo FL (Etapa 2):** Flower simulation; FedAvg; 5–20 clientes; seeds; logging; determinismo.
5. **Primeiro ataque (Etapa 3, parte 1):** isolamento por observações acumuladas ao longo de múltiplas rodadas no cenário controlado — condições: modelo global fixo entre rodadas, treino local determinístico, controle da composição dos grupos; medir quando funciona e quando falha; comparar com/sem DP; depois sob HE.
6. Seguir o cronograma (seções 4 e 9 da proposta; Gantt embutido no ODT).

## 11. Inventário do workspace (estado atual)

```
TCC/
├── Proposta_TCC_Joao_Pedro_Moretti_Ferreira_envio.odt   # FINAL (não alterar)
├── Modelo de Proposta de Projeto de Graduacao (1).odt    # template UFRJ original
├── Proposta_TCC_Joao_Pedro_Moretti_Ferreira.odt          # histórico (edição manual)
├── Proposta_TCC_Joao_Pedro_Moretti_Ferreira_simplificada.odt  # histórico
├── cronograma_gantt.tex                                  # fonte do gráfico (pgfgantt)
├── image.png                                             # print do Gantt (1295×554)
├── main.py                                               # vazio (placeholder)
├── PROMPT_NOVA_SESSAO.md                                 # este arquivo
└── tools/
    ├── gerar_proposta.py            # gerador ODT (template -> proposta)
    ├── revisar_odt_atual.py         # revisão incremental ODT
    ├── gerar_proposta_envio.py      # gera versão de envio
    ├── finalizar_envio.py           # ajustes MVP/travessões
    ├── atualizar_metodologia.py     # metodologia em etapas + cronograma
    ├── formatar_citacoes.py         # citações numéricas [N]
    ├── ajustar_materiais.py / fix_pontuacao_materiais.py  # GPU como requisito
    ├── inserir_imagem.py / repair_imagem.py               # imagem no ODT
    └── backup_envio_*.odt           # backups do documento
```

## 12. Notas finais

- O histórico desta sessão de planejamento: ~10 iterações de refinamento da proposta com o orientador (resumo das diretrizes: sem "centralização" no título; plataforma é o núcleo; HE é um dos testes, não o tema; modelos/datasets em aberto; cronograma out–fev; GPU necessária).
- Para recompilar o gráfico: `cronograma_gantt.tex` (pgfgantt; Overleaf ou MiKTeX).
- Fonte das referências verificadas em sessão anterior: buscas web + leitura dos PDFs do SBRC 2026 (FedAvg-FHEMK) e dos repositórios citados.
- Comece pela seção 10, tarefa 1. Bom trabalho!
