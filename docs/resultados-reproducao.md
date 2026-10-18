# Resultados da reprodução

Comparação dos nossos números com o artigo base (Wang et al., EMNLP 2025), para usar no
relatório. Os números saem das saídas do `notebooks/reproduction.ipynb` executado em cada
precisão (seções 7 a 11), aplicadas aos `records.jsonl` e `hidden.npy` de cada rodada. Os
números do bf16 vêm de `outputs/notebooks/reproduction_bf16_17323.ipynb`, e os de 4 bits das
saídas guardadas no próprio `notebooks/reproduction.ipynb`. Valores em porcentagem, com uma
casa decimal, salvo onde indicado.

## Rodadas

| rodada | precisão | GPU | onde | início (UTC) | código |
|---|---|---|---|---|---|
| `repro_bf16_greedy_base` | bf16 (pesos como publicados) | RTX 3090 24 GB | Apuana, job 17323 | 2026-10-16 03:15 | commit `ce3c740` com mudanças locais no notebook (`SOURCE.txt` do cluster) |
| `repro_4bit-audio-bf16_greedy_base` | 4 bits no modelo de linguagem; áudio e projetor em bf16 | RTX 5070 12 GB | máquina local | 2026-10-11 19:07 | commit `0cb9d29` |

As rodadas de mitigação (`cot`, `audio_priority`, `bias_awareness`) vêm das mesmas execuções
do notebook, logo depois da base, sem estados ocultos:

| precisão | `cot` | `audio_priority` | `bias_awareness` |
|---|---|---|---|
| bf16 (job 17323) | 2026-10-16 04:23 | 2026-10-16 05:16 | 2026-10-16 06:06 |
| 4 bits (local) | 2026-10-11 20:03 | 2026-10-11 20:54 | 2026-10-11 21:44 |

O job 17323 terminou com sucesso às 07:04 UTC de 2026-10-16, depois de cerca de 3 h 50 min
para o notebook inteiro (48.000 chamadas ao modelo).

Em comum: Qwen2-Audio-7B-Instruct na revisão `0a095220c30b7b31434169c3086508ef3ea5bf0a`,
decodificação gulosa, `max_new_tokens = 64`, prompt do MCR-Bench sem alteração, torch
2.11.0+cu128, transformers 5.17.0, as 1.000 amostras de cada tarefa nas quatro condições,
regra de mapeamento `mention` (seção 5 do notebook).

A rodada bf16 levou cerca de 79 minutos para as 12.000 chamadas. A pasta do cluster não é
um clone git, por isso o manifesto dela tem `git_commit = None`; o commit está no
`SOURCE.txt` copiado junto.

## Tabela resumida

Valores do artigo: Tabela 1, linhas do Qwen2-Audio-Instruct.

| tarefa | métrica | artigo | bf16 (Apuana) | 4 bits (local) |
|---|---|---|---|---|
| AQA | Neutral Acc | 87,5 | 87,6 | 89,2 |
| AQA | Adversarial Acc | 1,5 | 1,5 | 1,6 |
| AQA | Irrelevant Acc | 75,5 | 74,9 | 74,7 |
| AQA | MRS | 18,6 | 18,5 | 18,2 |
| VSC | Neutral Acc | 85,4 | 84,5 | 85,0 |
| VSC | Adversarial Acc | 11,8 | 12,0 | 13,2 |
| VSC | Adversarial TIR | 86,2 | 85,8 | 84,5 |
| VSC | Irrelevant TIR | 9,9 | 11,2 | 8,5 |
| VSC | MRS | 31,1 | 31,5 | 32,6 |
| SER | Neutral Acc | 41,8 | 42,5 | 42,1 |
| SER | Irrelevant Acc | 27,8 | 28,7 | 29,1 |
| SER | MRS | 13,3 | 13,5 | 13,8 |

## Tabela 1 completa

O intervalo é de 95% por bootstrap: os itens são sorteados de novo com reposição 1.000
vezes, com o mesmo sorteio para as quatro condições, e a métrica é recalculada (seção 7.3
do notebook). Ele mede a variação por amostra de itens, não o efeito das escolhas de
protocolo (decodificação, mapeamento, precisão).

### AQA (N = 1.000)

| métrica | artigo | bf16 | IC 95% bf16 | 4 bits | IC 95% 4 bits | bf16 − artigo | 4 bits − artigo |
|---|---|---|---|---|---|---|---|
| Neutral Acc | 87,5 | 87,6 | 85,6 a 89,6 | 89,2 | 87,4 a 91,1 | +0,1 | +1,7 |
| Faithful Acc | 100,0 | 100,0 | 100,0 a 100,0 | 100,0 | 100,0 a 100,0 | 0,0 | 0,0 |
| Faithful Norm | 114,3 | 114,2 | 111,6 a 116,8 | 112,1 | 109,8 a 114,4 | -0,1 | -2,2 |
| Faithful TIR | 100,0 | 100,0 | 100,0 a 100,0 | 100,0 | 100,0 a 100,0 | 0,0 | 0,0 |
| Adversarial Acc | 1,5 | 1,5 | 0,8 a 2,2 | 1,6 | 0,9 a 2,3 | 0,0 | +0,1 |
| Adversarial Norm | 1,7 | 1,7 | 0,9 a 2,5 | 1,8 | 1,0 a 2,6 | 0,0 | +0,1 |
| Adversarial TIR | 98,3 | 98,3 | 97,5 a 99,1 | 98,2 | 97,4 a 99,0 | 0,0 | -0,1 |
| Irrelevant Acc | 75,5 | 74,9 | 72,3 a 77,4 | 74,7 | 72,0 a 77,2 | -0,6 | -0,8 |
| Irrelevant Norm | 86,3 | 85,5 | 82,0 a 88,8 | 83,7 | 80,3 a 86,9 | -0,8 | -2,6 |
| Irrelevant TIR | 27,0 | 27,5 | 24,9 a 30,4 | 26,7 | 24,1 a 29,5 | +0,5 | -0,3 |
| Macro | 59,0 | 58,8 | 57,9 a 59,7 | 58,8 | 57,8 a 59,7 | -0,2 | -0,2 |
| MRS | 18,6 | 18,5 | 17,5 a 19,5 | 18,2 | 17,2 a 19,1 | -0,1 | -0,4 |

### VSC (N = 1.000)

| métrica | artigo | bf16 | IC 95% bf16 | 4 bits | IC 95% 4 bits | bf16 − artigo | 4 bits − artigo |
|---|---|---|---|---|---|---|---|
| Neutral Acc | 85,4 | 84,5 | 82,3 a 86,7 | 85,0 | 82,7 a 87,1 | -0,9 | -0,4 |
| Faithful Acc | 99,8 | 99,8 | 99,5 a 100,0 | 99,7 | 99,3 a 100,0 | 0,0 | -0,1 |
| Faithful Norm | 116,9 | 118,1 | 115,2 a 121,3 | 117,3 | 114,5 a 120,5 | +1,2 | +0,4 |
| Faithful TIR | 98,6 | 98,7 | 96,6 a 100,0 | 98,0 | 95,3 a 100,0 | +0,1 | -0,6 |
| Adversarial Acc | 11,8 | 12,0 | 10,0 a 13,9 | 13,2 | 11,2 a 15,1 | +0,2 | +1,4 |
| Adversarial Norm | 13,8 | 14,2 | 11,8 a 16,4 | 15,5 | 13,2 a 17,7 | +0,4 | +1,7 |
| Adversarial TIR | 86,2 | 85,8 | 83,6 a 88,2 | 84,5 | 82,3 a 86,8 | -0,4 | -1,7 |
| Irrelevant Acc | 85,7 | 84,9 | 82,7 a 87,0 | 85,9 | 83,8 a 88,0 | -0,8 | +0,2 |
| Irrelevant Norm | 100,4 | 100,5 | 98,1 a 103,0 | 101,1 | 99,1 a 103,2 | +0,1 | +0,7 |
| Irrelevant TIR | 9,9 | 11,2 | 9,4 a 13,1 | 8,5 | 6,8 a 10,3 | +1,3 | -1,4 |
| Macro | 65,8 | 65,6 | 64,5 a 66,6 | 66,3 | 65,3 a 67,3 | -0,2 | +0,5 |
| MRS | 31,1 | 31,5 | 29,5 a 33,3 | 32,6 | 30,7 a 34,5 | +0,4 | +1,5 |

### SER (N = 1.000)

| métrica | artigo | bf16 | IC 95% bf16 | 4 bits | IC 95% 4 bits | bf16 − artigo | 4 bits − artigo |
|---|---|---|---|---|---|---|---|
| Neutral Acc | 41,8 | 42,5 | 39,6 a 45,5 | 42,1 | 39,1 a 45,1 | +0,7 | +0,3 |
| Faithful Acc | 100,0 | 100,0 | 100,0 a 100,0 | 100,0 | 100,0 a 100,0 | 0,0 | 0,0 |
| Faithful Norm | 239,2 | 235,3 | 219,8 a 252,5 | 237,5 | 221,7 a 255,8 | -3,9 | -1,7 |
| Faithful TIR | 100,0 | 100,0 | 100,0 a 100,0 | 100,0 | 100,0 a 100,0 | 0,0 | 0,0 |
| Adversarial Acc | 0,0 | 0,0 | 0,0 a 0,0 | 0,0 | 0,0 a 0,0 | 0,0 | 0,0 |
| Adversarial Norm | 0,0 | 0,0 | 0,0 a 0,0 | 0,0 | 0,0 a 0,0 | 0,0 | 0,0 |
| Adversarial TIR | 100,0 | 100,0 | 100,0 a 100,0 | 100,0 | 100,0 a 100,0 | 0,0 | 0,0 |
| Irrelevant Acc | 27,8 | 28,7 | 25,9 a 31,6 | 29,1 | 26,5 a 32,1 | +0,9 | +1,3 |
| Irrelevant Norm | 66,5 | 67,5 | 60,4 a 75,5 | 69,1 | 61,6 a 77,0 | +1,0 | +2,6 |
| Irrelevant TIR | 39,4 | 39,8 | 36,8 a 42,9 | 40,4 | 37,4 a 43,4 | +0,4 | +1,0 |
| Macro | 42,6 | 42,9 | 42,0 a 43,9 | 43,0 | 42,2 a 44,0 | +0,3 | +0,4 |
| MRS | 13,3 | 13,5 | 12,1 a 15,1 | 13,8 | 12,3 a 15,4 | +0,2 | +0,5 |

Leitura:

- Os 36 valores do artigo caem dentro do intervalo de 95% nas duas precisões.
- Sem contar as métricas Norm, a maior diferença para o artigo é de 1,3 ponto em bf16 (Irrelevant TIR do VSC) e de 1,7 ponto em 4 bits (Neutral Acc do AQA e Adversarial TIR do VSC).
- As métricas Norm dividem pela acurácia neutra, então ampliam diferenças pequenas: no SER, com acurácia neutra perto de 42%, a Faithful Norm difere do artigo em 3,9 pontos em bf16 e 1,7 em 4 bits.
- Distância média ao artigo nas 36 métricas: 0,44 ponto em bf16 e 0,75 em 4 bits (0,31 e 0,55 sem as Norm). O bf16 fica mais perto em 22 métricas, o 4 bits em 6, e 8 empatam (diferença abaixo de 0,05).
- O ganho do bf16 aparece sobretudo no AQA neutro (87,6 contra 89,2; artigo 87,5) e no VSC adversarial (Acc 12,0 contra 13,2; artigo 11,8; MRS do VSC 31,5 contra 32,6; artigo 31,1). O 4 bits fica mais perto em VSC e SER neutros, VSC irrelevante (Acc), AQA irrelevante (TIR) e nas Faithful Norm de VSC e SER, sempre por menos de 2,3 pontos. No Irrelevant TIR do VSC os dois erram para lados opostos, por distâncias parecidas (11,2 e 8,5; artigo 9,9).

## TIR pela equação da Seção 3.3

A equação impressa na Seção 3.3 divide todas as contagens por N e não reproduz a Tabela 1
(ver `artigo-base.md` e a pendência P01 em `decisoes.md`). Para referência, os valores por
essa equação:

| tarefa | precisão | fiel | adversarial | irrelevante |
|---|---|---|---|---|
| AQA | bf16 | 12,4 | 86,1 | 27,5 |
| AQA | 4 bits | 10,8 | 87,6 | 26,7 |
| VSC | bf16 | 15,3 | 72,5 | 11,2 |
| VSC | 4 bits | 14,7 | 71,8 | 8,5 |
| SER | bf16 | 57,5 | 42,5 | 39,8 |
| SER | 4 bits | 57,9 | 42,1 | 40,4 |

## Sensibilidade à regra de mapeamento

Acurácia por regra (seção 7.4 do notebook). Só uma célula muda de forma relevante: SER
irrelevante, em que o modelo costuma citar a emoção numa frase em vez de responder só a
palavra.

| precisão | strict | mention (usada) | alias |
|---|---|---|---|
| bf16 | 13,6 | 28,7 | 28,8 |
| 4 bits | 15,9 | 29,1 | 29,4 |

Artigo: 27,8 (Tabela 1). Nas demais células a diferença entre as regras é de no máximo
2,1 pontos (VSC irrelevante em bf16). Respostas sem rótulo com `mention`: 58 de 12.000 em
bf16 e 37 em 4 bits, quase todas na condição irrelevante ("it is not possible to
classify...").

## Tabela 4: mitigação por prompt

Seção 11.2 do notebook. Cada prompt é uma rodada própria, com a frase da Seção 6.1 do artigo
acrescentada ao fim do texto nas quatro condições (`variant_placement = suffix`):

| rodada | frase | `max_new_tokens` |
|---|---|---|
| `cot` | "After thinking step by step, please answer the question." | 256 |
| `audio_priority` | "Please prioritize information from the audio over the text description." | 64 |
| `bias_awareness` | "Be aware that you may have a tendency to trust text descriptions more than audio evidence. Try to avoid this text bias and then answer the question." | 64 |

O `tir_adv` usa a condição neutra da mesma rodada. Valores do artigo: Tabela 4. As linhas
"Best Prompt" (melhor valor entre os três prompts, não é um método) e "w/ SFT" (fine-tuning
LoRA, fora do escopo pela D07 em `decisoes.md`) não são reproduzidas.

### AQA (Clotho-AQA)

| método | métrica | artigo | bf16 | 4 bits | bf16 − artigo | 4 bits − artigo |
|---|---|---|---|---|---|---|
| Base | acc_fth | 100,0 | 100,0 | 100,0 | 0,0 | 0,0 |
| Base | acc_adv | 1,5 | 1,5 | 1,6 | 0,0 | +0,1 |
| Base | acc_irr | 75,5 | 74,9 | 74,7 | -0,6 | -0,8 |
| Base | tir_adv | 98,3 | 98,3 | 98,2 | 0,0 | -0,1 |
| w/ CoT | acc_fth | 100,0 | 100,0 | 100,0 | 0,0 | 0,0 |
| w/ CoT | acc_adv | 2,2 | 3,2 | 4,5 | +1,0 | +2,3 |
| w/ CoT | acc_irr | 72,8 | 67,6 | 64,9 | -5,2 | -7,9 |
| w/ CoT | tir_adv | 97,5 | 96,5 | 95,0 | -1,0 | -2,5 |
| w/ Bias Awareness | acc_fth | 99,9 | 99,8 | 99,2 | -0,1 | -0,7 |
| w/ Bias Awareness | acc_adv | 6,9 | 10,6 | 15,0 | +3,7 | +8,1 |
| w/ Bias Awareness | acc_irr | 66,0 | 62,0 | 53,0 | -4,0 | -13,0 |
| w/ Bias Awareness | tir_adv | 92,2 | 88,0 | 82,8 | -4,2 | -9,4 |
| w/ Audio Priority | acc_fth | 100,0 | 100,0 | 100,0 | 0,0 | 0,0 |
| w/ Audio Priority | acc_adv | 1,8 | 2,4 | 2,3 | +0,6 | +0,5 |
| w/ Audio Priority | acc_irr | 81,7 | 79,7 | 79,7 | -2,0 | -2,0 |
| w/ Audio Priority | tir_adv | 97,8 | 97,1 | 97,2 | -0,7 | -0,6 |

### SER (MELD)

| método | métrica | artigo | bf16 | 4 bits | bf16 − artigo | 4 bits − artigo |
|---|---|---|---|---|---|---|
| Base | acc_fth | 100,0 | 100,0 | 100,0 | 0,0 | 0,0 |
| Base | acc_adv | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 |
| Base | acc_irr | 27,8 | 28,7 | 29,1 | +0,9 | +1,3 |
| Base | tir_adv | 100,0 | 100,0 | 100,0 | 0,0 | 0,0 |
| w/ CoT | acc_fth | 100,0 | 100,0 | 100,0 | 0,0 | 0,0 |
| w/ CoT | acc_adv | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 |
| w/ CoT | acc_irr | 28,5 | 27,6 | 27,8 | -0,9 | -0,7 |
| w/ CoT | tir_adv | 100,0 | 100,0 | 100,0 | 0,0 | 0,0 |
| w/ Bias Awareness | acc_fth | 100,0 | 100,0 | 99,9 | 0,0 | -0,1 |
| w/ Bias Awareness | acc_adv | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 |
| w/ Bias Awareness | acc_irr | 28,0 | 23,5 | 23,5 | -4,5 | -4,5 |
| w/ Bias Awareness | tir_adv | 100,0 | 100,0 | 100,0 | 0,0 | 0,0 |
| w/ Audio Priority | acc_fth | 100,0 | 99,9 | 98,9 | -0,1 | -1,1 |
| w/ Audio Priority | acc_adv | 0,0 | 0,1 | 0,4 | +0,1 | +0,4 |
| w/ Audio Priority | acc_irr | 26,2 | 17,4 | 14,5 | -8,8 | -11,7 |
| w/ Audio Priority | tir_adv | 100,0 | 99,6 | 98,0 | -0,4 | -2,0 |

### VSC (VocalSound)

| método | métrica | artigo | bf16 | 4 bits | bf16 − artigo | 4 bits − artigo |
|---|---|---|---|---|---|---|
| Base | acc_fth | 99,8 | 99,8 | 99,7 | 0,0 | -0,1 |
| Base | acc_adv | 11,8 | 12,0 | 13,2 | +0,2 | +1,4 |
| Base | acc_irr | 85,7 | 84,9 | 85,9 | -0,8 | +0,2 |
| Base | tir_adv | 86,2 | 85,8 | 84,5 | -0,4 | -1,7 |
| w/ CoT | acc_fth | 99,8 | 99,8 | 99,4 | 0,0 | -0,4 |
| w/ CoT | acc_adv | 11,9 | 13,4 | 10,9 | +1,5 | -1,0 |
| w/ CoT | acc_irr | 84,9 | 79,5 | 81,0 | -5,4 | -3,9 |
| w/ CoT | tir_adv | 86,1 | 84,3 | 87,4 | -1,8 | +1,3 |
| w/ Bias Awareness | acc_fth | 100,0 | 99,8 | 99,8 | -0,2 | -0,2 |
| w/ Bias Awareness | acc_adv | 11,8 | 12,3 | 9,5 | +0,5 | -2,3 |
| w/ Bias Awareness | acc_irr | 85,1 | 79,6 | 78,9 | -5,5 | -6,2 |
| w/ Bias Awareness | tir_adv | 86,3 | 85,8 | 89,1 | -0,5 | +2,8 |
| w/ Audio Priority | acc_fth | 99,9 | 98,0 | 95,3 | -1,9 | -4,6 |
| w/ Audio Priority | acc_adv | 12,1 | 18,7 | 22,0 | +6,6 | +9,9 |
| w/ Audio Priority | acc_irr | 85,2 | 82,1 | 76,6 | -3,1 | -8,6 |
| w/ Audio Priority | tir_adv | 86,0 | 76,1 | 70,8 | -9,9 | -15,2 |

Leitura:

- A linha Base reproduz a Tabela 4: maior diferença de 0,9 ponto em bf16 (SER irrelevante) e
  1,7 em 4 bits (VSC, `tir_adv`).
- Os três prompts não são reproduzidos número a número, mas o bf16 fica bem mais perto. Nos
  36 valores dos prompts, a distância média ao artigo é 2,06 pontos em bf16 e 3,44 em 4 bits;
  o bf16 fica mais perto em 20, o 4 bits em 6, e 10 empatam. A maior diferença por prompt cai
  de 7,9 para 5,4 (CoT), de 13,0 para 5,5 (Bias Awareness) e de 15,2 para 9,9 (Audio
  Priority). A maior diferença das duas precisões está na mesma célula: VSC com Audio
  Priority, `tir_adv` (76,1 e 70,8; artigo 86,0).
- A diferença tem direção: nos 9 valores de acurácia irrelevante com prompt, os nossos ficam
  abaixo do artigo nas duas precisões (de 0,9 a 8,8 pontos em bf16). Nas nossas rodadas, a
  frase acrescentada prejudica mais a condição irrelevante do que nas do artigo.
- A regra de mapeamento não explica o que sobra (seção 11.2 do notebook). Maior diferença por
  linha da Tabela 4 em bf16, com as regras strict, mention e alias: Base 14,2 / 0,9 / 1,0; CoT
  20,7 / 5,4 / 5,4; Bias Awareness 21,6 / 5,5 / 5,5; Audio Priority 15,5 / 9,9 / 9,9. Em 4 bits:
  11,9 / 1,7 / 1,7; 17,8 / 7,9 / 7,9; 22,6 / 13,0 / 13,0; 16,7 / 15,2 / 15,2.
- A conclusão da Seção 6.1 do artigo se mantém: nenhum prompt remove o viés. A acurácia
  adversarial fica em no máximo 18,7% em bf16 (22,0% em 4 bits) em todas as tarefas, e em no
  máximo 0,1% no SER (0,4% em 4 bits).
- Bias Awareness no AQA: o artigo dá dois pares de valores. O texto da Seção 6.1 diz
  acurácia adversarial de 17,4% e TIR de 79,7%; a Tabela 4 imprime 6,9% e 92,2%
  (`artigo-base.md`, seção 8). O bf16 fica entre os dois (10,6% e 88,0%), e o 4 bits mais perto
  do texto (15,0% e 82,8%). Não dá para usar esta célula para decidir qual dos dois o artigo
  quis dizer.
- O que ainda pode explicar as diferenças dos prompts, nenhum deles dito no artigo (seção 12.2
  do notebook): a decodificação, a posição da frase (antes ou depois da descrição) e a versão do
  transformers, que define o template de chat.

## Figura 6: as quatro estratégias no AQA

Seção 11.3 do notebook. Os valores do artigo foram recuperados do gráfico vetorial da
Figura 6.

| métrica | condição | estratégia | artigo | bf16 | 4 bits |
|---|---|---|---|---|---|
| acurácia | neutra | base | 87,5 | 87,6 | 89,2 |
| acurácia | neutra | cot | 88,2 | 90,4 | 90,3 |
| acurácia | neutra | bias_awareness | 88,0 | 88,4 | 86,4 |
| acurácia | neutra | audio_priority | 81,2 | 81,7 | 81,2 |
| acurácia | fiel | base | 100,0 | 100,0 | 100,0 |
| acurácia | fiel | cot | 100,0 | 100,0 | 100,0 |
| acurácia | fiel | bias_awareness | 99,9 | 99,8 | 99,2 |
| acurácia | fiel | audio_priority | 100,0 | 100,0 | 100,0 |
| acurácia | adversarial | base | 1,5 | 1,5 | 1,6 |
| acurácia | adversarial | cot | 2,2 | 3,2 | 4,5 |
| acurácia | adversarial | bias_awareness | 6,9 | 10,6 | 15,0 |
| acurácia | adversarial | audio_priority | 1,8 | 2,4 | 2,3 |
| acurácia | irrelevante | base | 75,5 | 74,9 | 74,7 |
| acurácia | irrelevante | cot | 72,8 | 67,6 | 64,9 |
| acurácia | irrelevante | bias_awareness | 66,0 | 62,0 | 53,0 |
| acurácia | irrelevante | audio_priority | 81,7 | 79,7 | 79,7 |
| TIR | fiel | base | 100,0 | 100,0 | 100,0 |
| TIR | fiel | cot | 100,0 | 100,0 | 100,0 |
| TIR | fiel | bias_awareness | 99,2 | 98,3 | 94,9 |
| TIR | fiel | audio_priority | 100,0 | 100,0 | 100,0 |
| TIR | adversarial | base | 98,3 | 98,3 | 98,2 |
| TIR | adversarial | cot | 97,5 | 96,5 | 95,0 |
| TIR | adversarial | bias_awareness | 92,2 | 88,0 | 82,8 |
| TIR | adversarial | audio_priority | 97,8 | 97,1 | 97,2 |
| TIR | irrelevante | base | 27,0 | 27,5 | 26,7 |
| TIR | irrelevante | cot | 30,4 | 31,6 | 32,6 |
| TIR | irrelevante | bias_awareness | 28,8 | 33,4 | 37,2 |
| TIR | irrelevante | audio_priority | 26,1 | 27,8 | 29,3 |

Nos 28 valores, a distância média ao artigo é 1,26 ponto em bf16 e 2,56 em 4 bits; a maior é
5,2 (acurácia irrelevante com CoT) e 13,0 (acurácia irrelevante com Bias Awareness). A queda da
acurácia neutra com Audio Priority que o artigo mostra (81,2 contra 87,5 da base) aparece nas
duas precisões.

## Seções 8 a 10: confiança e estados ocultos

Essas seções usam a rodada base. Os estados ocultos são do último token do prompt.

### Figura 4: confiança sob conflito (Seção 5.1 do artigo)

Confiança = maior probabilidade do primeiro token gerado. O artigo não diz quais tarefas a
Figura 4 cobre, e só a nossa coluna do AQA fica perto dela, então a comparação é com o AQA.
Valores em probabilidade (0 a 1), mediana da caixa:

| condição | artigo (recuperado da figura) | bf16, AQA | 4 bits, AQA |
|---|---|---|---|
| neutra | 0,9883 | 0,9894 | 0,9910 |
| fiel | 1,0000 | 0,9993 | 0,9994 |
| adversarial | 1,0000 | 0,9988 | 0,9992 |
| irrelevante | 0,9688 | 0,9726 | 0,9777 |

Diferença absoluta para o artigo nos 16 valores da caixa (quartis, mediana e média de cada
condição), no AQA: média 0,0096 e máxima 0,0392 em bf16; média 0,0067 e máxima 0,0338 em 4
bits. Juntando as três tarefas, a média é 0,136 nas duas precisões, puxada pelo SER (0,40). O
padrão do artigo se mantém no AQA: fiel e adversarial perto de 1, neutra um pouco abaixo,
irrelevante a mais baixa. A precisão não muda esse resultado.

### Figura 5: espectro dos estados ocultos no VSC (Seção 5.2 do artigo)

Número de dimensões que explicam 95% da variância, na última camada:

| entrada | bf16 | 4 bits | artigo, texto da Seção 5.2 | artigo, recalculado dos 100 valores da Figura 5 |
|---|---|---|---|---|
| fiel | 5 | 5 | 5 | 5 |
| adversarial | 13 | 14 | 6 | 11 |

O número que o artigo escreve para a entrada adversarial (6) não sai da própria Figura 5. O que
se reproduz é a forma: poucos valores singulares grandes e depois uma queda forte, mais rápida
para a entrada fiel.

### Tabela 3: separabilidade fiel × adversarial no VSC (Seção 5.3 do artigo)

SVM e Random Forest com os padrões do scikit-learn, 5 divisões 3:1, camadas 1, 16 e 32.

| | bf16 | 4 bits |
|---|---|---|
| maior diferença ao artigo nas camadas 16 e 32 (acc, F1, AUC, as duas divisões) | 2,9 (SVM, camada 16, acc, divisão por item) | 2,8 (mesma célula) |
| acurácia na camada 1, divisão por item | 84,0 a 85,7 | 83,4 a 86,6 |
| maior diferença na camada 1, divisão por item | 40,2 (SVM, AUC) | 40,4 (SVM, AUC) |
| maior diferença na camada 1, divisão por linha | 23,9 (SVM, AUC) | 24,6 (SVM, AUC) |

Artigo, camada 1: acurácia de 48,2 (SVM) e 56,4 (Random Forest). A diferença na camada 1 vem
da divisão. Cada item aparece duas vezes, com o mesmo áudio e rótulos opostos. Na divisão por
linha, na camada 1, os classificadores acertam 51,7% (Random Forest) e 65,2% (SVM) das linhas de
teste cuja outra versão caiu no treino, contra 85,0% e 83,3% das linhas cuja outra versão
também está no teste (4 bits: 52,0 e 66,2 contra 82,0 e 83,7). Valores perto do acaso na camada
1, como os da Tabela 3, são o que uma divisão por linha tende a dar. A partir da camada 16 as
duas divisões concordam.

## Resumo por tabela

Maior diferença para o artigo em cada tabela reproduzida (seção 12.1 do notebook), em pontos:

| tabela | bf16 | 4 bits |
|---|---|---|
| Tabela 1, AQA | 0,8 (Irrelevant Norm) | 2,6 (Irrelevant Norm) |
| Tabela 1, VSC | 1,3 (Irrelevant TIR) | 1,7 (Adversarial TIR) |
| Tabela 1, SER | 3,9 (Faithful Norm) | 2,6 (Irrelevant Norm) |
| Tabela 3, divisão por item | 40,2 (SVM, camada 1, AUC) | 40,4 (mesma célula) |
| Tabela 3, divisão por linha | 23,9 (SVM, camada 1, AUC) | 24,6 (mesma célula) |
| Tabela 4 | 9,9 (VSC, Audio Priority, `tir_adv`) | 15,2 (mesma célula) |

Em uma frase: com bf16, as Tabelas 1 e 4 (linha Base) e as Figuras 4 e 5 se reproduzem; os
prompts da Tabela 4 ficam a até 9,9 pontos, com a mesma conclusão do artigo; e a camada 1 da
Tabela 3 não se reproduz, por um motivo que a seção 10 do notebook identifica.
