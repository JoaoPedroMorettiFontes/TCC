# Referências do TCC

Lista de trabalho com o registro bibliográfico e o estado de verificação de cada referência.
A explicação de cada uma (o que é, por que é citada, onde é usada no projeto) está em
`docs/guia_completo.md`, seção 10, com a mesma numeração [N] usada aqui.

Estados: `verificada` (registro bibliográfico conferido em fonte primária ou base
bibliográfica: Crossref, PMLR, arXiv, IACR ePrint, USENIX, NeurIPS, SBC OpenLib), `a verificar`
(apenas apontada). Se o **texto** do trabalho foi lido para conferir o que a plataforma afirma
sobre ele, o guia (seção 10) marca a entrada com `texto conferido`; na revisão de 2026-12-15 o
texto de todas as referências usadas no código foi conferido, exceto Phong et al. [7], a versão
CCS de Bonawitz et al. [15] e Cheon et al. [30].
Verificação em lote feita em 2026-11-15 (34 de 40 registros conferiam; 3 corrigidos; páginas
não confirmadas ficam em branco). Entre parênteses: numeração na proposta (P) e na versão antiga
da especificação (E); desde 2026-12-15 a especificação usa a mesma numeração deste arquivo.

## Correções feitas em 2026-11-15

- FEDLAD: primeiro autor é **I.** Baglin (não T.) e o título é "Federated Evaluation of Deep
  Leakage Attacks and Defenses" (não "...benchmark").
- "Attack of the Tails" (NeurIPS 2020) é de **Wang, H. et al.** e trata de backdoor
  (integridade), não de privacidade. A referência pretendida para "trap weights" é Boenisch et
  al., EuroS&P 2023 [17]. A especificação foi corrigida.
- Shi et al. 2026: o título no arXiv usa " -- " ("From Efficiency to Leakage -- Privacy Backdoor
  in Federated Language Model Fine-Tuning").
- Sami et al. CVPR 2025 ataca módulos **adaptadores**, não LoRA (LoRA é o MineGrad [26]).
- SHE-LoRA: o resumo atual cita redução de até 94,9% na comunicação e 99,8% na cifragem;
  conferir o PDF final antes de citar números.

## Lista

**Fundamentos**
- [1] McMAHAN, B.; MOORE, E.; RAMAGE, D. et al. Communication-Efficient Learning of Deep Networks
  from Decentralized Data. AISTATS 2017, PMLR 54:1273-1282. (P1, E4) `verificada`
- [2] KAIROUZ, P.; McMAHAN, H. B.; AVENT, B. et al. Advances and Open Problems in Federated
  Learning. Foundations and Trends in Machine Learning, v. 14, n. 1-2, p. 1-210, 2021.
  DOI 10.1561/2200000083. (E13) `verificada`
- [3] BEUTEL, D. J.; TOPAL, T.; MATHUR, A. et al. Flower: A Friendly Federated Learning Research
  Framework. arXiv:2007.14390, 2020. `verificada`

**Vazamento por gradientes e inversão**
- [4] ZHU, L.; LIU, Z.; HAN, S. Deep Leakage from Gradients. NeurIPS 2019. arXiv:1906.08935.
  (P2, E5) `verificada` (páginas 14774-14784 só em fonte secundária). Código dos autores (MIT):
  github.com/mit-han-lab/dlg (conferido em 2026-12-14).
- [5] GEIPING, J.; BAUERMEISTER, H.; DRÖGE, H.; MOELLER, M. Inverting Gradients - How easy is it
  to break privacy in federated learning? NeurIPS 2020. arXiv:2003.14053. (P3, E6) `verificada`.
  Código: github.com/JonasGeiping/invertinggradients; versão modernizada na biblioteca breaching
  (github.com/JonasGeiping/breaching, MIT), conferidos em 2026-12-14.
- [6] ZHAO, B.; MOPURI, K. R.; BILEN, H. iDLG: Improved Deep Leakage from Gradients.
  arXiv:2001.02610, 2020. `verificada` (preprint)
- [7] PHONG, L. T.; AONO, Y.; HAYASHI, T.; WANG, L.; MORIAI, S. Privacy-Preserving Deep Learning
  via Additively Homomorphic Encryption. IEEE TIFS, v. 13, n. 5, p. 1333-1345, 2018.
  DOI 10.1109/TIFS.2017.2787987. `verificada`
- [8] HUANG, Y.; GUPTA, S.; SONG, Z. et al. Evaluating Gradient Inversion Attacks and Defenses in
  Federated Learning. NeurIPS 2021. arXiv:2112.00059. (E26) `verificada`
- [9] CARLETTI, V.; FOGGIA, P.; MAZZOCCA, C. et al. SoK: Gradient Inversion Attacks in
  Federated Learning. 34th USENIX Security Symposium, 2025, p. 6439-6459. `verificada`
- [10] XU, J.; HONG, C.; HUANG, J. et al. AGIC: Approximate Gradient Inversion Attack on
  Federated Learning. SRDS 2022, p. 12-22. DOI 10.1109/SRDS55811.2022.00012. (E20) `verificada`
- [11] FREDRIKSON, M.; JHA, S.; RISTENPART, T. Model Inversion Attacks that Exploit Confidence
  Information and Basic Countermeasures. ACM CCS 2015, p. 1322-1333.
  DOI 10.1145/2810103.2813677. `verificada`
- [12] MANHÃES, B. V.; FERREIRA, J. P. M. F.; THOMAZ, G. A.; CAMPISTA, M. E. M. Avaliação da
  Privacidade Diferencial Aplicada ao Aprendizado Federado Através de Ataques de Inversão de
  Modelo. SBSeg 2025, p. 211-225. DOI 10.5753/sbseg.2025.11428. (P4, E14) `verificada`.
  Código MIT: github.com/GTA-UFRJ/Model-Inversion-DP-Module. O artigo não traz tabela numérica
  (só figuras); ver guia, seção 5.

**Vazamento multi-rodada e agregação segura**
- [13] LAM, M.; WEI, G.-Y.; BROOKS, D. et al. Gradient Disaggregation: Breaking Privacy in
  Federated Learning by Reconstructing the User Participant Matrix. ICML 2021,
  PMLR 139:5959-5968. (E1) `verificada`. Código citado no arXiv 2106.06089:
  github.com/gdisag/gradient_disaggregation (conferido em 2026-12-14).
- [14] SO, J.; ALI, R. E.; GÜLER, B.; JIAO, J.; AVESTIMEHR, A. S. Securing Secure Aggregation:
  Mitigating Multi-Round Privacy Leakage in Federated Learning. AAAI 2023, v. 37, n. 8,
  p. 9864-9873. DOI 10.1609/aaai.v37i8.26177. (E2) `verificada`
- [15] BONAWITZ, K.; IVANOV, V.; KREUTER, B. et al. Practical Secure Aggregation for
  Privacy-Preserving Machine Learning. ACM CCS 2017, p. 1175-1191.
  DOI 10.1145/3133956.3133982. (E3) `verificada`
- [16] MONTAÑA-FERNÁNDEZ, P.; ORTEGA-FERNANDEZ, I. An Efficient Gradient-Based Inference Attack
  for Federated Learning. arXiv:2512.15143, 2025. (E19) `verificada` (preprint)

**Servidor ativo**
- [17] BOENISCH, F.; DZIEDZIC, A.; SCHUSTER, R. et al. When the Curious Abandon Honesty:
  Federated Learning Is Not Private. IEEE EuroS&P 2023, p. 175-199.
  DOI 10.1109/EuroSP57164.2023.00020. `verificada` (substitui a atribuição errada de E18)
- [18] FOWL, L.; GEIPING, J.; CZAJA, W. et al. Robbing the Fed: Directly Obtaining Private Data
  in Federated Learning with Modified Models. ICLR 2022. arXiv:2110.13057. `verificada`. Implementado
  na biblioteca breaching, cujo README cita "Robbing The Fed" (conferido em 2026-12-14).
- [19] PASQUINI, D.; FRANCATI, D.; ATENIESE, G. Eluding Secure Aggregation in Federated Learning
  via Model Inconsistency. ACM CCS 2022, p. 2429-2443. DOI 10.1145/3548606.3560557. `verificada`
- [20] NGUYEN, T.; LAI, P.; TRAN, K. et al. Active Membership Inference Attack under Local
  Differential Privacy in Federated Learning. AISTATS 2023, PMLR 206:5714-5730. (E24) `verificada`
- [21] JETER, T. R.; NGUYEN, T.; ALHARBI, R.; THAI, M. T. OASIS: Offsetting Active
  Reconstruction Attacks in Federated Learning. IEEE ICDCS 2024, p. 1004-1015.
  DOI 10.1109/ICDCS60910.2024.00097. (E17) `verificada`

**Inferência de pertencimento**
- [22] SHOKRI, R.; STRONATI, M.; SONG, C.; SHMATIKOV, V. Membership Inference Attacks Against
  Machine Learning Models. IEEE S&P 2017, p. 3-18. DOI 10.1109/SP.2017.41. `verificada`
- [23] YEOM, S.; GIACOMELLI, I.; FREDRIKSON, M.; JHA, S. Privacy Risk in Machine Learning:
  Analyzing the Connection to Overfitting. IEEE CSF 2018, p. 268-282.
  DOI 10.1109/CSF.2018.00027. `verificada`

**Adaptação eficiente (PEFT/LoRA)**
- [24] HU, E. J.; SHEN, Y.; WALLIS, P. et al. LoRA: Low-Rank Adaptation of Large Language
  Models. ICLR 2022. arXiv:2106.09685. (P5, E25) `verificada`
- [25] SAMI, H. U.; SEN, S.; ROY-CHOWDHURY, A. K. et al. Gradient Inversion Attacks on
  Parameter-Efficient Fine-Tuning. CVPR 2025, p. 10224-10234.
  DOI 10.1109/CVPR52734.2025.00956. (E7) `verificada`
- [26] SAMI, H. U.; SEN, S.; GULER, B. MineGrad: Gradient Inversion Attacks on LoRA Fine-Tuning.
  AISTATS 2026, PMLR 300:3817-3825. arXiv:2608.01521. (P6, E8) `verificada`
- [27] XIE, J. et al. ReCIT: Reconstructing Full Private Data from Gradient in
  Parameter-Efficient Fine-Tuning. arXiv:2504.20570, 2025. (E22) `verificada` (sessão anterior)
- [28] CHEN, S. et al. Reconstructing Training Data from Adapter-based Federated LLMs. WWW 2026.
  arXiv:2601.17533. (E21) `verificada` (sessão anterior)
- [29] SHI, S.; ZHANG, C.; JIN, H. et al. From Efficiency to Leakage -- Privacy Backdoor in
  Federated Language Model Fine-Tuning. arXiv:2606.20553, 2026. (P7, E23) `verificada` (preprint)

**Criptografia homomórfica**
- [30] CHEON, J. H.; KIM, A.; KIM, M.; SONG, Y. Homomorphic Encryption for Arithmetic of
  Approximate Numbers. ASIACRYPT 2017, p. 409-437. DOI 10.1007/978-3-319-70694-8_15. (E11)
  `verificada`
- [31] LI, B.; MICCIANCIO, D. On the Security of Homomorphic Encryption on Approximate Numbers.
  EUROCRYPT 2021, p. 648-677. DOI 10.1007/978-3-030-77870-5_23. (E9) `verificada`
- [32] LI, B.; MICCIANCIO, D.; SCHULTZ(-WU), M.; SORRELL, J. Securing Approximate Homomorphic
  Encryption Using Differential Privacy. CRYPTO 2022, p. 560-589.
  DOI 10.1007/978-3-031-15802-5_20. (E10) `verificada`
- [33] ROSA, G. S.; PEREIRA, H. V. L. FedAvg-FHEMK: Aprendizado Federado Seguro com
  Criptografia Homomórfica Multi-Chave Eficiente. SBRC 2026, p. 786-799.
  DOI 10.5753/sbrc.2026.19794. (E12) `verificada`
- [34] LIU, J.; YAN, L.; LI, B. et al. SHE-LoRA: Selective Homomorphic Encryption for Federated
  Tuning with Heterogeneous LoRA. ICLR 2026. arXiv:2505.21051. (E16) `verificada`
- [35] BENAISSA, A.; RETIAT, B.; CEBERE, B.; BELFEDHAL, A. E. TenSEAL: A Library for Encrypted
  Tensor Operations Using Homomorphic Encryption. arXiv:2104.03152, 2021. `verificada`
- Citadas como contexto (sem número no guia), conferidas em 2026-11-15:
  - GRONBERG, E.; D'ALIBERTI, L.; SAEBO, M.; HOOK, A. BlindFL: Segmented Federated Learning
    with Fully Homomorphic Encryption. arXiv:2501.11659, 2025. `verificada`
  - KORKMAZ, A.; RAO, P. A Selective Homomorphic Encryption Approach for Faster
    Privacy-Preserving Federated Learning. IEEE CCNC 2026. arXiv:2501.12911. O método se chama
    FAS (Fast and Secure Federated Learning). `verificada`
  - ZHANG, C.; LI, S.; XIA, J.; WANG, W.; YAN, F.; LIU, Y. BatchCrypt: Efficient Homomorphic
    Encryption for Cross-Silo Federated Learning. USENIX ATC 2020, p. 493-506. `verificada`
  - SAV, S.; PYRGELIS, A.; TRONCOSO-PASTORIZA, J. R. et al. POSEIDON: Privacy-Preserving
    Federated Neural Network Learning. NDSS 2021. arXiv:2009.00349. `verificada` (o ano do
    evento é 2021, não 2020)
  - MA, J.; NAAS, S.-A.; SIGG, S.; LYU, X. Privacy-preserving federated learning based on
    multi-key homomorphic encryption. International Journal of Intelligent Systems, v. 37, n. 9,
    p. 5880-5901, 2022. DOI 10.1002/int.22818. O esquema é conhecido como xMK-CKKS; o nome
    não aparece no registro do Crossref. `verificada`
  - GONZÁLEZ, M.; GUERRAOUI, R.; PINOT, R.; RIZK, G.; STEPHAN, J.; TAÏANI, F. ByzFL: Research
    Framework for Robust Federated Learning. arXiv:2505.24802, 2025. `verificada`
  - ZHANG, H.; LIU, Y.; HE, X.; WU, J.; CONG, T.; HUANG, X. SoK: Benchmarking Poisoning Attacks
    and Defenses in Federated Learning. arXiv:2502.03801, 2025. O benchmark se chama FLPoison.
    `verificada`

**Privacidade diferencial**
- [36] DWORK, C.; ROTH, A. The Algorithmic Foundations of Differential Privacy. Foundations and
  Trends in Theoretical Computer Science, v. 9, n. 3-4, p. 211-407, 2014.
  DOI 10.1561/0400000042. `verificada`
- [37] ABADI, M.; CHU, A.; GOODFELLOW, I. et al. Deep Learning with Differential Privacy. ACM CCS
  2016, p. 308-318. DOI 10.1145/2976749.2978318. `verificada`

**Plataformas comparáveis**
- [38] BAGLIN, I.; ZHU, X.; HADFIELD, S. FEDLAD: Federated Evaluation of Deep Leakage Attacks
  and Defenses. arXiv:2411.03019, 2025. (E15) `verificada` (corrigida)

**Métricas, estatística e dados**
- [39] WANG, Z.; BOVIK, A. C.; SHEIKH, H. R.; SIMONCELLI, E. P. Image Quality Assessment: From
  Error Visibility to Structural Similarity. IEEE TIP, v. 13, n. 4, p. 600-612, 2004.
  DOI 10.1109/TIP.2003.819861. `verificada`
- [40] MANN, H. B.; WHITNEY, D. R. On a Test of Whether One of Two Random Variables Is
  Stochastically Larger than the Other. Annals of Mathematical Statistics, v. 18, n. 1,
  p. 50-60, 1947. DOI 10.1214/aoms/1177730491. `verificada`
- [41] LECUN, Y.; BOTTOU, L.; BENGIO, Y.; HAFFNER, P. Gradient-Based Learning Applied to Document
  Recognition. Proceedings of the IEEE, v. 86, n. 11, p. 2278-2324, 1998.
  DOI 10.1109/5.726791. `verificada`
- [42] XIAO, H.; RASUL, K.; VOLLGRAF, R. Fashion-MNIST: a Novel Image Dataset for Benchmarking
  Machine Learning Algorithms. arXiv:1708.07747, 2017. `verificada`
- [43] CLANUWAT, T.; BOBER-IRIZAR, M.; KITAMOTO, A.; LAMB, A.; YAMAMOTO, K.; HA, D. Deep
  Learning for Classical Japanese Literature. NeurIPS 2018 Workshop on Machine Learning for
  Creativity and Design. arXiv:1812.01718, 2018 (KMNIST). `verificada`

**Acrescentadas na revisão de 2026-12-15**
- [44] GENG, J.; MOU, Y.; LI, F.; LI, Q.; BEYAN, O.; DECKER, S.; RONG, C. Towards General Deep
  Leakage in Federated Learning. arXiv:2110.09074, 2021 (v2, 2022). `verificada` (preprint).
  Origem da contagem de rótulos repetidos pelo gradiente da última camada (seção 3.2).
- [45] DIMITROV, D. I.; BALUNOVIĆ, M.; KONSTANTINOV, N.; VECHEV, M. Data Leakage in Federated
  Averaging. Transactions on Machine Learning Research, 2022. arXiv:2206.12395. `verificada`.
  Estende a contagem de rótulos a vários passos locais (seção 4.5).
- [46] ALBRECHT, M.; CHASE, M.; CHEN, H. et al. Homomorphic Encryption Standard.
  HomomorphicEncryption.org, 2018. `verificada`. Tabelas 1 e 2: limites do módulo para cada
  grau do polinômio e nível de segurança (base da escolha N = 8192 com 200 bits).
- [47] HAN, S.; BUYUKATES, B.; HU, Z. et al. FedSecurity: A Benchmark for Attacks and Defenses in
  Federated Learning and Federated LLMs. In: KDD, 2024. p. 5070-5081. arXiv:2306.04959. `texto
  conferido` (v5, em 2026-12-23). Plataforma mais próxima desta: ataques e defesas por configuração, sobre a
  biblioteca FedML. Implementa três ataques de reconstrução (DLG, Inverting Gradients, revelação de
  rótulos), mas as dez avaliações do artigo são de envenenamento e bizantinas, medidas pela
  acurácia ou pela perda. Compara-se com Blades e FederatedScope (seção 2.1 dele).

## Decisões motivadas por leituras

- 2026-12-15 (revisão completa contra o texto dos artigos):
  - isolamento com P conhecida atribuído a So et al. [14, apêndice H.2], não a Lam et al. [13],
    que reconstroem P desconhecida; condições declaradas como as da recuperação exata e limites
    do modelo de ameaça discutidos com Pasquini et al. [19];
  - contagem de rótulos pelo viés da saída atribuída a [44, 45] (o iDLG [6] trata uma amostra);
  - FedAvg-FHEMK [33] descrito como ele é (decifra a soma de todos, sem desistências) e
    separado dos cenários com subconjunto, que modelam CKKS de chave única ou de limiar;
  - [31, seção 4.1]: uma única decifração pode revelar a chave, então limitar a uma decifração
    por rodada não mitiga; a correção é a de [32]; parâmetros conferidos com o padrão [46];
  - ruído gaussiano sem corte tratado como linha de base, sem garantia formal [36, 37];
  - diferenças do casamento em relação a [5] (cosseno por tensor, orçamento menor) e da SSIM
    em relação à forma canônica de [39] declaradas; resultados negativos do casamento são
    limites inferiores;
  - fração exata ao lado da fração por SSIM no imprint [18], e verificação do modelo pelo
    cliente registrada como contornável [18, apêndice A.7];
  - pertencimento descrito como inspirado em Yeom et al. [23], com vantagem de oráculo.
- 2026-11-15: cosseno como objetivo do casamento e ataque sobre vários passos locais [5];
  regra de rótulo pelo viés da saída generalizada para contagens (atribuída na época ao iDLG
  [6]; corrigido em 2026-12-15: o método de contagens é de [44, 45]); ataque analítico da primeira camada [7];
  seleção por lotes fixos como defesa contra o vazamento multi-rodada [14]; hipótese de rótulos
  registrada em toda execução porque ataques dependem dela [8].
- 2026-11-10: controles da inversão de modelo (imagem em branco, modelo global) motivados pela
  definição do SSIM [39]; Mann-Whitney [40] como no artigo [12].
