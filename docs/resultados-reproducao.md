# Resultados da reprodução

Comparação dos nossos números com o artigo base (Wang et al., EMNLP 2025), para usar no
relatório. Os números saem das células de métricas do `notebooks/reproduction.ipynb`
(seções 5 e 7), aplicadas aos `records.jsonl` de cada rodada. Valores em porcentagem,
com uma casa decimal.

## Rodadas

| rodada | precisão | GPU | onde | início (UTC) | código |
|---|---|---|---|---|---|
| `repro_bf16_greedy_base` | bf16 (pesos como publicados) | RTX 3090 24 GB | Apuana, job 17323 | 2026-10-16 03:15 | commit `ce3c740` com mudanças locais no notebook (`SOURCE.txt` do cluster) |
| `repro_4bit-audio-bf16_greedy_base` | 4 bits no modelo de linguagem; áudio e projetor em bf16 | RTX 5070 12 GB | máquina local | 2026-10-11 19:07 | commit `0cb9d29` |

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

## Pendente

- Tabela 4 e Figura 6 (rodadas `cot`, `audio_priority`, `bias_awareness`) em bf16: o job
  17323 ainda está rodando.
- Seções 8 a 10 do notebook (confiança, espectro, separabilidade) em bf16, que usam os
  estados ocultos.
