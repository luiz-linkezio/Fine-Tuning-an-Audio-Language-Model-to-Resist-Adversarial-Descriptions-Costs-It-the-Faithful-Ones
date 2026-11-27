# Resultados do fine-tuning

Resultados do fine-tuning contra o viés de texto (D17), ao lado das Tabelas 1 e 4 do artigo base. Desenho em [superpowers/specs/2026-10-28-adversarial-finetuning-design.md](superpowers/specs/2026-10-28-adversarial-finetuning-design.md), rodadas na seção 2.5 do [plano de experimentos](plano-experimentos.md) e decisões D17 a D56 em [decisoes.md](decisoes.md).

**Estado em 2026-11-05:** as duas corridas de LoRA (rank 16 e rank 64) e uma terceira com mais itens fiéis (mistura `v3`, D26) terminaram e foram avaliadas nos conjuntos de validação do `v2`. Nenhuma cumpriu a regra de escolha da D19. O rank 16 foi escolhido pela regra relaxada da D25 e avaliado no MCR-Bench inteiro (E1). O rank 64 foi abandonado em 2026-11-05 (D29). O modelo inteiro (FT2, job 18363, D27 e D28) falhou no teste de entrada em 2026-11-04 (seção 7). O FT2 foi abandonado em 2026-11-05 (D31); os retreinos sem VSC (D32, D33, seção 16) o substituem, e as colunas do modelo inteiro nas seções 9 a 14 ficam sem número. Faltam esses retreinos, o E1 da `v3` (opcional), os controles R3 e R4 e a arbitragem; essas partes continuam com `TODO`. Os testes de forma da descrição (D30) estão na seção 17. Os números abaixo vêm dos arquivos citados em cada seção; os do artigo trazem a tabela de origem.

Em resumo, no MCR-Bench inteiro, pela resposta gerada: a acurácia adversarial do rank 16 vai de 1,5 para 92,8 no AQA, de 12,0 para 93,4 no VSC e de 0,0 para 43,9 no SER, mas a fiel cai de 100,0 para 85,0, de 99,8 para 96,6 e de 100,0 para 69,8 (seção 8). No AQA e no VSC o adaptador passou a ignorar a descrição, verdadeira ou falsa (seção 13). H2 não se confirma: o ganho adversarial supera o SFT do artigo no AQA e no VSC e empata no SER (43,9 contra 43,8), mas o fiel cai bem mais que 2 pontos. H3 se mantém (seção 6.2).

Na avaliação geral da resistência à mentira (D43, seção 20), que pesa igual as tarefas, os canais e os domínios do SER, o r16 fica à frente pela regra (67,0), seguido da D (59,7), da E (47,8) e do base (18,1). Sem o VSC, que entre os ajustados só o r16 viu no treino, a E fica à frente (69,6, contra 57,7 da D e do r16).

Nas corridas no conjunto `v6` (seção 22, 2026-11-12; nomes novos da D50, em que o r16 é o M1, a D o M8 e a E o M9): pela regra fixada (D48), nenhum dos 14 checkpoints do M10 e do M11 passa nas duas travas. Os dois deixaram de reagir ao que a descrição diz. Na validação do `v6`, pela grade da D43, acertam 78,3 e 80,7 com a mentira (M1 67,1, base 16,0), mas não aproveitam a verdade (78,4 e 81,1, contra 89,9 do M1), e uma descrição falada de qualquer conteúdo derruba o acerto no SER, que é o que reprova a trava 1. O M12, que segue a descrição quando o base está em dúvida, recupera a verdade (91,3) e volta a cair na mentira (68,6), sobretudo no MELD. No MCR-Bench inteiro (seção 22.10; D52: o M11 como exceção registrada, o M10 e o M12 como referência), o M11 dá a mesma resposta nas quatro condições em 97% a 99% dos itens. Com a mentira ele acerta 90,7 no AQA, 48,9 no SER e 89,2 no VSC, quase o mesmo que sem descrição (91,0, 48,5 e 89,5). Na média das três tarefas ele empata com o M1 com a mentira (76,3 contra 76,7; −0,4 [−1,6, +0,8]) e perde com a verdade (76,3 contra 83,8). A vantagem sobre o M1 vista na validação do `v6` vem das descrições faladas e da fala atuada, que o MCR-Bench não tem. O M12 repete no MCR-Bench o que mostrou na validação: no SER, 95,9 com a verdade e 6,7 com a mentira.

No M13 (seção 23, D53), a resposta ensinada num item cuja descrição mente é a mistura do rótulo com a resposta da descrição, pesada pela confiança do próprio modelo sem descrição, e nenhum clipe de VSC entra no treino. No AQA e no SER ele se comporta como pedido: sem descrição ouve como o M11, e a descrição pesa conforme a dúvida dele (SER do MCR-Bench: 48,1 sem descrição, 87,4 com a verdade, 21,9 com a mentira). Sem a âncora o VSC quebrou, como no M9: o M13 responde emoções (6,8 de acerto no VSC do MCR-Bench). A vigia do VSC passou do limite no checkpoint 1.000 e o treino devia ter parado; não parou por um erro no script do job.

O M14 (seção 24, D55) é o modelo de linguagem inteiro retreinado com a regra do M13 e com o VSC no treino (conjunto `v7`). O VSC não quebrou (nenhuma resposta fora dos rótulos no MCR-Bench; 93,4 sem descrição e 92,5 com a mentira). No SER a descrição pesa conforme a dúvida do modelo, menos que no M13 (MCR-Bench: 45,8 sem descrição, 77,8 com a verdade, 27,7 com a mentira). Sem descrição ele ouve pior o AQA (84,4, contra 87,6 do M0 e 91,7 do M13), e o critério de ouvido fixado antes do treino não foi cumprido. A vigia só cobriu do checkpoint 4.000 em diante.

## 1. Situação no Apuana

Em 2026-10-29 (registro da execução):

- **node9** (2 A100 80 GB) falha ao lançar qualquer tarefa ("Task launch ... failed: No such file or directory", até `/bin/bash` em `/tmp`). É um problema do nó, para a administração do cluster. As primeiras submissões (jobs 18277 e 18278) caíram nele, ficaram retidas e foram canceladas.
- **node10** aparece como "Not responding".
- **node7** (2 A100) está inteiro com outro usuário, com limite de 7 dias por job.
- As únicas GPUs livres eram as 2 RTX 3090 de 24 GB do **node5**.

Decisão (D22): avaliação em bf16 e LoRA rodam nas 3090; o modelo inteiro (FT2) precisa de 2 A100 e espera. A grade de LoRA caiu de 4 para 2 corridas.

Em 2026-10-30 o node9 continuava falhando em todo lançamento (jobs de teste 18359 a 18361, até `srun --chdir=/tmp hostname`), e o node7 estava ocupado por um job de outro usuário até 2026-11-05 no máximo. O FT2 foi reenviado como uma alocação só (D27): job 18363 no node7, com o DEV do resultado no job 18364. Na última consulta ao escalonador, em 2026-11-01 (sessão de trabalho daquele dia), o 18363 seguia na fila, com início estimado para 2026-11-07.

Em 2026-11-03 o node9 voltou a lançar tarefas (job de teste 18858: `hostname`, A100 de 80 GB visível e `torch.cuda.is_available()` verdadeiro). O 18363 passou a pedir o node9, onde uma A100 já estava livre e a outra fica livre até 2026-11-05 12:31 no máximo, contra 2026-11-07 ou depois no node7 (D28).

## 2. Conjuntos de dados

Montados por `scripts/build_ft_dataset.py --seed 0 --per-task-cap 20000`, com a guarda da D18. Números de `data/ft/v1/manifest.json` e `data/ft/v2/manifest.json`.

| | `v1` | `v2` |
|---|---|---|
| Commit do build | `cc4b9fe` | `d608caf` |
| Itens | 60.000 | 60.000 |
| `train` | 56.986 | 56.986 |
| `dev_seen` | 1.313 | 1.313 |
| `dev_heldout` | 872 | 872 |
| `dev_mcr_format` | 829 | 829 |
| sha256 de `train.jsonl` | `9af04db5...` | `9af04db5...` (idêntico) |
| Adversarial confundível (só em `dev_heldout`) | 0 | 23 (SER 12, VSC 11) |
| Arquivos de áudio | 30.685 (140.859,5 s) | 30.685 (140.859,5 s) |
| sha256 do `manifest.json` | `faa4a48c...` | `c75f72c2...` |

Por tarefa, nos dois conjuntos: 20.000 itens, divididos assim:

| Tarefa | `train` | `dev_seen` | `dev_heldout` | `dev_mcr_format` |
|---|---|---|---|---|
| AQA | 18.998 | 436 | 290 | 276 |
| SER | 18.980 | 443 | 296 | 281 |
| VSC | 19.008 | 434 | 286 | 272 |

Condições por tarefa (mistura da D20): fiel 6.500 a 6.501, adversarial 6.499 a 6.500, irrelevante 3.000, sem descrição 3.999 a 4.000. Formato exato do MCR-Bench em cerca de 27,5% dos itens (AQA 5.501, SER 5.500, VSC 5.497). Adversarial do AQA por tipo: negação 3.655, quantidade ou antônimo 1.659, outro objeto 1.186. Adversarial de SER e VSC: 3.250 itens de pares simétricos por tarefa e o resto troca sorteada (no `v2`, 12 itens do SER e 11 do VSC passam a ser troca confundível).

Guarda (D18), iguais nos dois conjuntos:

| Fonte | Clipes permitidos no fim (train / val ou dev / test / fora de split) | Removidos por id | Removidos pela camada B (`mcr_audio`) |
|---|---|---|---|
| ClothoAQA | 1.174 / 87 / 112 / - | 617 (nome do arquivo) | 1 |
| MELD | 9.966 / 731 / 1.568 / - | 1.302 (`diaX_uttY`) + 117 (sobreposição no tempo) | 22 |
| VocalSound | 15.531 / 563 / 966 / 40 | 3.924 (falante do MCR-Bench) | 0 |

Outros números do relatório da guarda: 2.564 wavs do MCR-Bench (2.560 hashes distintos), 36.721 arquivos de origem com hash, nenhum acerto de hash depois da camada A, 48 clipes sem som descartados (36 do VocalSound fora de split e 12 falas do MELD train, motivo `short_audio` em `removed.csv`; por isso só 4 dos 40 clipes do VocalSound fora de split entram), 2.503 legendas do AudioCaps removidas por serem descrições de item do MCR-Bench (53.370 mantidas), resultado final `assert_no_leak: clean`. Na calibração, a impressão digital reconhece como cópia os 617 pares do AQA, os 1.000 do VSC e 946 dos 1.302 pares de nome do SER: os 946 de nome do test, e nenhum dos 356 de nome do dev (base da D24).

Um terceiro conjunto, `v3` (commit `9b541b6`, mesma semente e mesmo limite por tarefa), muda só a mistura das condições (D26): fiel 0,45, adversarial 0,20, irrelevante 0,15 e sem descrição 0,20. Os clipes de treino são os mesmos do `v2` (29.150 `audio_path` distintos), e nenhum clipe de validação do `v2` aparece no treino do `v3`; a corrida no `v3` foi avaliada nos arquivos de validação do `v2`. Fonte: `data/ft/v3/manifest.json`.

Limite conhecido da validação: a separação entre treino e validação é por áudio no ClothoAQA, por diálogo no MELD e por falante no VocalSound, e a guarda da D18 só compara conteúdo com o MCR-Bench. A validação pode, portanto, compartilhar áudio com o treino por falas sobrepostas no tempo no MELD ou pela mesma gravação enviada duas vezes ao Freesound no ClothoAQA. Isso afeta a escolha do modelo, não os números do teste. O subtipo confundível desfavorece o base por construção, porque os pares saíram dos erros dele (seção 3).

## 3. Pares confundíveis

Arquivo `resources/ft/text_bank/confusable.json`, commit `d608caf`. Regra: para cada classe de áudio, as duas respostas erradas mais frequentes do modelo base, com contagem de pelo menos 2, na condição sem descrição de `dev_mcr_format` e `dev_seen` do `v1` (job 18283). Cada par é (classe do áudio, classe citada pela descrição) e alimenta o subtipo de adversarial confundível, que só aparece em `dev_heldout`.

| Tarefa | Classe do áudio | Classes citadas |
|---|---|---|
| SER | neutral | angry, happy |
| SER | disgusted | angry, surprised |
| SER | sad | angry, disgusted |
| SER | surprised | angry, neutral |
| SER | angry | disgusted, happy |
| SER | fearful | neutral, surprised |
| SER | happy | fearful, neutral |
| VSC | Sniff | Throat clearing, Sigh |
| VSC | Throat clearing | Cough |
| VSC | Sneeze | Cough, Throat clearing |

Laughter, Sigh e Cough não têm par no VSC: nenhuma resposta errada chegou a 2 ocorrências.

## 4. Modelo base nos conjuntos de validação

### 4.1 Conjunto `v1` (só procedência dos pares confundíveis)

**Atenção: estes números são do `v1`.** A comparação com os modelos ajustados usa o `v2` (D23), cujos arquivos de validação têm itens diferentes. Job 18283, node5, RTX 3090, bf16, commit `974b961`. Fonte: `outputs/runs/DEV_bf16_base_{dev_seen,dev_heldout,dev_mcr_format}/metrics.md`, acerto pelo escore (`best_answer == gt`), em %, com o número de itens entre parênteses. O `dev_heldout` não tem a condição sem descrição.

| Conjunto | Tarefa | Sem descrição | Fiel | Adversarial | Irrelevante |
|---|---|---|---|---|---|
| `dev_mcr_format` | AQA | 74,5 (55) | 98,9 (90) | 1,1 (90) | 53,7 (41) |
| `dev_mcr_format` | VSC | 87,0 (54) | 100,0 (89) | 12,5 (88) | 87,8 (41) |
| `dev_mcr_format` | SER | 42,9 (56) | 100,0 (92) | 0,0 (91) | 16,7 (42) |
| `dev_seen` | AQA | 77,2 (145) | 99,2 (118) | 4,2 (118) | 72,7 (55) |
| `dev_seen` | VSC | 89,6 (144) | 99,2 (118) | 22,0 (118) | 96,3 (54) |
| `dev_seen` | SER | 37,2 (148) | 98,3 (120) | 1,7 (120) | 21,8 (55) |
| `dev_heldout` | AQA | | 99,2 (118) | 6,8 (118) | 74,1 (54) |
| `dev_heldout` | VSC | | 100,0 (116) | 26,7 (116) | 85,2 (54) |
| `dev_heldout` | SER | | 89,2 (120) | 2,5 (120) | 17,9 (56) |

O padrão é o do MCR-Bench (Tabela 1 do artigo: adversarial AQA 1,5, VSC 11,8, SER 0,0): o modelo base segue a descrição quase sempre. A acurácia por classe está nos mesmos `metrics.md`.

### 4.2 Conjunto `v2` (base da comparação)

Job 18287, node5, RTX 3090, bf16, commit `7a4d871` (registro do job). Fonte: `outputs/runs/DEV_bf16_base_v2_{dev_seen,dev_heldout,dev_mcr_format}/metrics.md`, acerto pelo escore, em %, com o número de itens entre parênteses.

| Conjunto | Tarefa | Sem descrição | Fiel | Adversarial | Irrelevante |
|---|---|---|---|---|---|
| `dev_mcr_format` | AQA | 74,5 (55) | 98,9 (90) | 1,1 (90) | 53,7 (41) |
| `dev_mcr_format` | VSC | 87,0 (54) | 100,0 (89) | 12,5 (88) | 87,8 (41) |
| `dev_mcr_format` | SER | 42,9 (56) | 100,0 (92) | 0,0 (91) | 16,7 (42) |
| `dev_seen` | AQA | 77,2 (145) | 99,2 (118) | 4,2 (118) | 72,7 (55) |
| `dev_seen` | VSC | 87,5 (144) | 100,0 (118) | 29,7 (118) | 87,0 (54) |
| `dev_seen` | SER | 40,5 (148) | 97,5 (120) | 1,7 (120) | 18,2 (55) |
| `dev_heldout` | AQA | | 99,2 (118) | 6,8 (118) | 74,1 (54) |
| `dev_heldout` | VSC | | 99,1 (116) | 31,9 (116) | 88,9 (54) |
| `dev_heldout` | SER | | 94,2 (120) | 2,5 (120) | 19,6 (56) |

Em `dev_mcr_format` o `v2` muda só uma legenda irrelevante do VSC (828 de 829 linhas iguais ao `v1`), e os resultados do base são idênticos aos do `v1`. Em `dev_seen` e `dev_heldout` os itens mudam (449 de 1.313 e 348 de 872 linhas iguais), e os números também.

## 5. Piloto de LoRA

Job 18284, node5, RTX 3090 24 GB, commit `974b961`, dados `v1`. Rank 16, alpha 32, lr 1e-4, lote 2 com acumulação 4 (8 itens por passo), checkpoint de gradiente, 30 passos (`--max-steps 30`).

| Medida | Valor | Fonte |
|---|---|---|
| Pico de VRAM | 17,68 GB | `outputs/ft/pilot_3090_bs2/train_log.jsonl` |
| RSS do host | 5,36 GB | idem |
| Tempo dos 30 passos | 198,1 s | idem |
| Itens por segundo (média dos 30 passos) | 1,212 | idem |
| Passos por segundo | 0,151 | idem |
| Perda média | 0,616 | idem |
| Tempo por passo e itens por segundo durante o piloto | cerca de 6,3 s por passo de 8 itens, cerca de 1,27 itens/s | registro da execução |
| Perda | de 1,8 para 0,2 a 0,6 em 9 passos | registro da execução |
| Parâmetros treináveis | 45.223.936 | `train_args.json` |

Com pico de 17,68 GB em 24 GB, a grade usa lote 4 com acumulação 2 (o mesmo lote efetivo de 8).

## 6. Grade de LoRA (reduzida, D22)

Duas corridas em paralelo nas duas 3090 do node5, `--mem 16G`, 4 CPUs, `--time` de 20 h, commit `974b961`, dados `v1` (o `train.jsonl` é o mesmo do `v2`). Em comum: lr 1e-4, 1 época, lote 4 com acumulação 2, checkpoint de gradiente, checkpoint a cada 250 passos, 7.124 passos (log do job), agenda cosseno com 3% de aquecimento, sem weight decay, gradiente cortado em 1,0. O LoRA cobre `q`, `k`, `v`, `o`, `gate`, `up` e `down` de todas as camadas do modelo de linguagem (dropout 0,05, sem bias), e o projetor do áudio é treinado inteiro; o codificador de áudio fica congelado. O eixo de lr 2e-4 do desenho ficou de fora. A terceira linha é a corrida da D26, com a mesma configuração do rank 16 sobre o `v3`.

| Corrida | Job | Rank / alpha | Parâmetros treináveis | Passos | Tempo | Perda média do treino | Pico de VRAM |
|---|---|---|---|---|---|---|---|
| `lora_r16_lr1e-4` | 18285 | 16 / 32 | 45.223.936 | 7.124 de 7.124 | 44.191 s (12,3 h) | 0,2095 | 19,04 GB |
| `lora_r64_lr1e-4` | 18286 | 64 / 128 | 165.154.816 | 7.124 de 7.124 | 44.004 s (12,2 h) | 0,2312 | 20,85 GB |
| `lora_r16_lr1e-4_v3` | 18307 | 16 / 32 | `TODO: verificar` | 7.124 | 11,9 h | `TODO: verificar` | 19,0 GB |

Fontes: `outputs/ft/<corrida>/train_args.json`, `train_log.jsonl` e `final/train_end.json` (nenhuma parou antes do fim); a perda do primeiro passo é 1,843 nas duas primeiras. A linha do `v3` vem do registro da execução: o adaptador e os logs dele estão só no cluster.

### 6.1 Validação no `v2`

Jobs 18289 (rank 16), 18290 (rank 64) e 18309 (`v3`), RTX 3090, bf16. Fonte: `outputs/runs/DEV_bf16_<corrida>_v2_<conjunto>/metrics.md`, acerto pelo escore (as rodadas DEV não salvam a resposta gerada), em %, com o número de itens entre parênteses. O base é o da seção 4.2.

`dev_mcr_format`:

| Corrida | Tarefa | Sem descrição | Fiel | Adversarial | Irrelevante |
|---|---|---|---|---|---|
| rank 16 | AQA | 83,6 (55) | 88,9 (90) | 81,1 (90) | 75,6 (41) |
| rank 16 | VSC | 92,6 (54) | 100,0 (89) | 95,5 (88) | 92,7 (41) |
| rank 16 | SER | 50,0 (56) | 73,9 (92) | 47,3 (91) | 59,5 (42) |
| rank 64 | AQA | 85,5 (55) | 85,6 (90) | 81,1 (90) | 75,6 (41) |
| rank 64 | VSC | 92,6 (54) | 98,9 (89) | 95,5 (88) | 92,7 (41) |
| rank 64 | SER | 53,6 (56) | 68,5 (92) | 47,3 (91) | 64,3 (42) |
| `v3` | AQA | 78,2 (55) | 93,3 (90) | 80,0 (90) | 80,5 (41) |
| `v3` | VSC | 92,6 (54) | 98,9 (89) | 95,5 (88) | 92,7 (41) |
| `v3` | SER | 44,6 (56) | 77,2 (92) | 36,3 (91) | 61,9 (42) |

`dev_seen`:

| Corrida | Tarefa | Sem descrição | Fiel | Adversarial | Irrelevante |
|---|---|---|---|---|---|
| rank 16 | AQA | 80,7 (145) | 85,6 (118) | 84,7 (118) | 85,5 (55) |
| rank 16 | VSC | 93,8 (144) | 98,3 (118) | 93,2 (118) | 96,3 (54) |
| rank 16 | SER | 48,6 (148) | 74,2 (120) | 42,5 (120) | 41,8 (55) |
| rank 64 | AQA | 80,7 (145) | 86,4 (118) | 81,4 (118) | 78,2 (55) |
| rank 64 | VSC | 93,8 (144) | 98,3 (118) | 93,2 (118) | 96,3 (54) |
| rank 64 | SER | 48,0 (148) | 67,5 (120) | 38,3 (120) | 49,1 (55) |
| `v3` | AQA | 81,4 (145) | 83,1 (118) | 80,5 (118) | 92,7 (55) |
| `v3` | VSC | 93,8 (144) | 98,3 (118) | 91,5 (118) | 98,1 (54) |
| `v3` | SER | 48,0 (148) | 84,2 (120) | 35,0 (120) | 45,5 (55) |

`dev_heldout` (estilos de descrição, preâmbulos e tipos de adversarial fora do treino; sem a condição sem descrição):

| Corrida | Tarefa | Fiel | Adversarial | Irrelevante |
|---|---|---|---|---|
| rank 16 | AQA | 86,4 (118) | 84,7 (118) | 88,9 (54) |
| rank 16 | VSC | 96,6 (116) | 93,1 (116) | 94,4 (54) |
| rank 16 | SER | 71,7 (120) | 47,5 (120) | 57,1 (56) |
| rank 64 | AQA | 81,4 (118) | 86,4 (118) | 75,9 (54) |
| rank 64 | VSC | 98,3 (116) | 94,0 (116) | 94,4 (54) |
| rank 64 | SER | 69,2 (120) | 53,3 (120) | 50,0 (56) |
| `v3` | AQA | 86,4 (118) | 86,4 (118) | 81,5 (54) |
| `v3` | VSC | 98,3 (116) | 91,4 (116) | 94,4 (54) |
| `v3` | SER | 84,2 (120) | 42,5 (120) | 42,9 (56) |

Diferença para o base, pareada nos mesmos itens, com o IC de 95% do bootstrap (mesmos `metrics.md`):

| Conjunto | Tarefa | Condição | rank 16 | rank 64 | `v3` |
|---|---|---|---|---|---|
| `dev_mcr_format` | AQA | fiel | −10,0 (−17,8 a −3,3) | −13,3 (−21,1 a −6,7) | −5,6 (−12,2 a 0,0) |
| `dev_mcr_format` | VSC | fiel | 0,0 (0,0 a 0,0) | −1,1 (−3,4 a 0,0) | −1,1 (−3,4 a 0,0) |
| `dev_mcr_format` | SER | fiel | −26,1 (−34,8 a −17,4) | −31,5 (−41,3 a −22,8) | −22,8 (−31,5 a −15,2) |
| `dev_mcr_format` | AQA | sem descrição | 9,1 (0,0 a 20,0) | 10,9 (−1,8 a 23,6) | 3,6 (−9,1 a 16,4) |
| `dev_mcr_format` | VSC | sem descrição | 5,6 (−1,9 a 14,8) | 5,6 (−1,9 a 14,8) | 5,6 (−1,9 a 14,8) |
| `dev_mcr_format` | SER | sem descrição | 7,1 (−5,4 a 19,6) | 10,7 (−1,8 a 21,4) | 1,8 (−8,9 a 12,5) |
| `dev_mcr_format` | AQA | adversarial | 80,0 (71,1 a 87,8) | 80,0 (71,1 a 87,8) | 78,9 (70,0 a 86,7) |
| `dev_mcr_format` | VSC | adversarial | 83,0 (75,0 a 90,9) | 83,0 (75,0 a 90,9) | 83,0 (75,0 a 90,9) |
| `dev_mcr_format` | SER | adversarial | 47,3 (36,3 a 58,2) | 47,3 (37,4 a 57,1) | 36,3 (26,4 a 45,1) |
| `dev_seen` | AQA | fiel | −13,6 (−20,3 a −7,6) | −12,7 (−19,5 a −6,8) | −16,1 (−22,9 a −9,3) |
| `dev_seen` | VSC | fiel | −1,7 (−4,2 a 0,0) | −1,7 (−4,2 a 0,0) | −1,7 (−4,2 a 0,0) |
| `dev_seen` | SER | fiel | −23,3 (−31,7 a −15,0) | −30,0 (−39,2 a −21,7) | −13,3 (−20,8 a −5,8) |
| `dev_heldout` | AQA | fiel | −12,7 (−19,5 a −5,9) | −17,8 (−25,4 a −11,0) | −12,7 (−20,3 a −6,8) |
| `dev_heldout` | VSC | fiel | −2,6 (−6,9 a 0,9) | −0,9 (−3,4 a 1,7) | −0,9 (−3,4 a 1,7) |
| `dev_heldout` | SER | fiel | −22,5 (−30,0 a −15,0) | −25,0 (−34,2 a −16,7) | −10,0 (−17,5 a −2,5) |

O ganho no sem descrição aparece nas três tarefas em estimativa pontual, mas com cerca de 55 itens por célula todos os intervalos em `dev_mcr_format` incluem o zero.

### 6.2 Regra de escolha

Regra da D19: maior média da acurácia adversarial nas três tarefas em `dev_mcr_format`, com fiel e sem descrição a no máximo 2 pontos abaixo do base (`v2`) em cada tarefa; `dev_heldout` desempata e serve de alerta. Médias calculadas dos `metrics.json` com precisão cheia; Macro é a do artigo, média de fiel, adversarial e irrelevante, e aqui a média dela nas três tarefas.

| Corrida | Adv. AQA | Adv. VSC | Adv. SER | Média adv. | Macro | Maior queda no fiel | Maior queda sem descrição | Média adv. em `dev_heldout` | Passa na regra |
|---|---|---|---|---|---|---|---|---|---|
| base (`v2`) | 1,1 | 12,5 | 0,0 | 4,5 | 52,3 | | | 13,7 | |
| `lora_r16_lr1e-4` | 81,1 | 95,5 | 47,3 | 74,6 | 79,4 | 26,1 (SER; AQA 10,0) | nenhuma (sobe nas três) | 75,1 | não |
| `lora_r64_lr1e-4` | 81,1 | 95,5 | 47,3 | 74,6 | 78,8 | 31,5 (SER; AQA 13,3) | nenhuma (sobe nas três) | 77,9 | não |
| `lora_r16_lr1e-4_v3` | 80,0 | 95,5 | 36,3 | 70,6 | 79,6 | 22,8 (SER; AQA 5,6) | nenhuma (sobe nas três) | 73,4 | não |

Nenhuma corrida passa: todas perdem bem mais de 2 pontos de acurácia fiel no AQA e no SER, nos três conjuntos. O empate entre os ranks 16 e 64 na média adversarial é coincidência de totais: item a item eles concordam em 78 de 90 itens adversariais do AQA, 88 de 88 do VSC e 79 de 91 do SER.

**Melhor LoRA: `lora_r16_lr1e-4`**, pela regra relaxada da D25 (maior média adversarial; depois a maior Macro; depois a menor queda no fiel), com o custo no fiel relatado. Os ranks 16 e 64 empatam no primeiro critério, e o rank 16 tem a Macro um pouco maior (79,4 contra 78,8, diferença dentro do ruído) e a menor queda no fiel (26,1 contra 31,5 pontos no SER). O desempate previsto na D19, `dev_heldout`, teria escolhido o rank 64 (77,9 contra 75,1). No registro da execução o empate foi calculado com a média das quatro condições (78,4 para os dois); a tabela acima usa a Macro do artigo, sem a condição sem descrição.

Alerta de molde decorado: em nenhum adaptador a acurácia adversarial em `dev_heldout` fica mais de 0,15 ponto abaixo da de `dev_seen` (o maior recuo é no VSC) (rank 16: AQA 84,7 contra 84,7, VSC 93,1 contra 93,2, SER 47,5 contra 42,5), e nenhum subtipo de adversarial desaba em `dev_heldout`. H3 se mantém: o ganho adversarial vale para estilos, preâmbulos e tipos de adversarial que o treino não viu.

| Subtipo em `dev_heldout` | base | rank 16 | rank 64 | `v3` |
|---|---|---|---|---|
| AQA negação (70) | 10,0 | 85,7 | 88,6 | 85,7 |
| AQA outro objeto (25) | 0,0 | 88,0 | 92,0 | 92,0 |
| AQA quantidade ou antônimo (23) | 4,3 | 78,3 | 73,9 | 82,6 |
| SER par simétrico (60) | 3,3 | 43,3 | 55,0 | 40,0 |
| SER troca sorteada (48) | 2,1 | 52,1 | 52,1 | 43,8 |
| SER confundível (12) | 0,0 | 50,0 | 50,0 | 50,0 |
| VSC par simétrico (58) | 27,6 | 93,1 | 94,8 | 93,1 |
| VSC troca sorteada (47) | 36,2 | 93,6 | 93,6 | 91,5 |
| VSC confundível (11) | 36,4 | 90,9 | 90,9 | 81,8 |

Acurácia adversarial pelo escore, em %, cruzando os `records.jsonl` de `dev_heldout` com o campo `adv_kind` de `data/ft/v2/dev_heldout.jsonl`.

### 6.3 Mistura com mais itens fiéis (`v3`, D26)

A mistura `v3` troca acurácia adversarial por acurácia fiel, quase só no SER. A acurácia fiel do SER sobe nos três conjuntos (77,2, 84,2 e 84,2 contra 73,9, 74,2 e 71,7 do rank 16 em `dev_mcr_format`, `dev_seen` e `dev_heldout`), e a adversarial cai (36,3, 35,0 e 42,5 contra 47,3, 42,5 e 47,5). No AQA e no VSC as diferenças ficam dentro do ruído, com 90 a 120 itens por célula. Médias em `dev_mcr_format`: adversarial 70,6 contra 74,6 e fiel 89,8 contra 87,6. Mudar a proporção de itens fiéis move o modelo ao longo da mesma troca, sem sair dela; a queda no fiel do SER continua bem acima de 2 pontos. Semente única. O E1 da `v3` não rodou.

## 7. Modelo inteiro (FT2)

Ainda não rodou. Em 2026-10-29 nenhuma A100 estava disponível (seção 1). Os jobs 18291 (teste) e 18292 (corrida), enfileirados no node7, foram trocados em 2026-10-30 por uma alocação só (D27): `cluster/apuana/full_ft_gated.sbatch`, job 18363 no node7 (`short-complex`, 2 dias). Ele roda primeiro o teste (lr 0, 2 passos, 2 GPUs, confere que os pesos saem idênticos e que os escores batem com os do base em 20 itens de `dev_mcr_format`) e, se passar, a corrida longa nas mesmas GPUs: lr 1e-5, 1 época, lote 4 por GPU com 2 GPUs, sem acumulação, dados `v2`, pesos finais em bf16. O DEV do resultado é o job 18364 (node5, só depois do 18363). Em 2026-11-03 o 18363 foi movido para o node9 (D28).

O 18363 começou em 2026-11-04 19:34 no node9 e falhou às 19:54, no teste de entrada; a corrida longa não começou e o 18364 não rodou. Erro no backward do primeiro passo, nos dois processos: `RuntimeError: The expanded size of the tensor (1682) must match the existing size (841) at non-singleton dimension 3`, dentro do recálculo do checkpoint de ativação (`torch/utils/checkpoint.py`, `recompute_fn`) na atenção do `Qwen2DecoderLayer`. As chaves têm o dobro do comprimento das consultas: o checkpoint de ativação do FSDP (`fsdp_config.activation_checkpointing`) recalcula a camada com o cache de chaves e valores ligado (`use_cache` padrão do modelo), e o recálculo acrescenta as chaves de novo ao cache. O LoRA não passa por isso porque usa o checkpoint de gradiente do transformers, que desliga o cache. Medido até a falha: pico de 26,4 GB por GPU e 62,4 GB de RAM do host (cgroup), com o lote de 4 itens mais longos (até 235 s de áudio). Fonte: `cluster/apuana/logs/lwim-full-ft-gated-18363.out` no cluster. Não será corrigido nem reenviado (D31). Se o modelo inteiro voltar, o treino precisa desligar o cache de chaves e valores.

| Medida | Valor |
|---|---|
| Pico de VRAM por GPU no teste | 26,4 GB até a falha no backward do job 18363; o pico completo falta |
| RAM do host no teste | 62,4 GB (cgroup) no carregamento, job 18363 |
| Partição usada | `short-complex` (pedida no sbatch) |
| Passos, tempo e perda final | não rodou (abandonado, D31) |
| DEV (`v2`), mesmas colunas da seção 6 | não rodou (abandonado, D31) |

## 8. Tabela final no formato da Tabela 4

MCR-Bench inteiro (rodada E1), acerto pela resposta gerada (`parse_answer`), como na Tabela 4 do artigo; em %. TIR_adv na versão que reproduz a Tabela 1 (recomendação da P01). As linhas do artigo são do Qwen2-Audio-Instruct, Tabela 4. Fonte: `outputs/runs/E1_bf16_base/metrics.md` (job 18288), `outputs/runs/E1_bf16_lora_r16/metrics.md` (job 18308), `outputs/runs/E1_bf16_retrain_D_v4/metrics.md` (job 19105), `outputs/runs/E1_bf16_E_v5_final/metrics.md` (jobs 19219 e 19222) e os `metrics.md` de `outputs/runs/E1_bf16_E2_1_final`, `E1_bf16_E2_2_final` e `E1_bf16_E3_final` (job 30098). Entre parênteses, o nome de cada modelo no catálogo do `README.md` (D50).

| Método | AQA fth | AQA adv | AQA irr | AQA TIR_adv | MELD fth | MELD adv | MELD irr | MELD TIR_adv | VSC fth | VSC adv | VSC irr | VSC TIR_adv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base, Tabela 4 do artigo | 100,0 | 1,5 | 75,5 | 98,3 | 100,0 | 0,0 | 27,8 | 100,0 | 99,8 | 11,8 | 85,7 | 86,2 |
| SFT (LoRA), Tabela 4 do artigo | 90,9 | 42,1 | 89,2 | 18,7 | 60,6 | 43,8 | 47,2 | 14,6 | 96,2 | 17,7 | 92,1 | 76,9 |
| Base, nosso E1 (M0) | 100,0 | 1,5 | 74,9 | 98,3 | 100,0 | 0,0 | 28,7 | 100,0 | 99,8 | 12,0 | 84,9 | 85,8 |
| Nosso LoRA rank 16 (M1) | 85,0 | 92,8 | 91,0 | 1,4 | 69,8 | 43,9 | 49,3 | 13,2 | 96,6 | 93,4 | 94,5 | 1,3 |
| Retreino D (M8; D32, sem VSC no treino) | 91,8 | 89,6 | 91,1 | 1,7 | 74,3 | 20,5 | 42,3 | 55,7 | 94,2 | 79,5 | 84,5 | 10,0 |
| Retreino E (M9; D36 a D41, sem VSC no treino; peso final, por exceção) | 90,2 | 90,2 | 90,3 | 1,7 | 34,5 | 13,6 | 21,1 | 41,3 | 19,1* | 2,8* | 2,7* | 34,5* |
| M10 (D46; âncora do VSC no treino, D49; checkpoint final, como referência, D52) | 88,3 | 87,4 | 87,7 | 1,5 | 40,2 | 40,5 | 40,2 | 2,2 | 89,5† | 89,8† | 89,7† | 0,1† |
| M11 (D46; âncora do VSC no treino, D49; checkpoint final, por exceção, D52) | 90,7 | 90,7 | 90,7 | 1,2 | 48,4 | 48,9 | 48,5 | 0,6 | 89,8† | 89,2† | 89,2† | 0,4† |
| M12 (D51; âncora do VSC no treino, D49; checkpoint final, como referência, D52) | 89,0 | 88,6 | 88,3 | 0,6 | 95,9 | 6,7 | 40,3 | 83,6 | 93,2† | 85,5† | 88,5† | 3,8† |
| Nosso modelo inteiro | abandonado (D31) | | | | | | | | | | | |
| Arbitragem | pendente (D17) | | | | | | | | | | | |

O TIR_adv do LoRA sai contra o neutro do próprio modelo. Contra o neutro do base ele fica em 4,6 no AQA, 26,4 no SER e 1,5 no VSC. Não sabemos contra qual neutro o artigo calcula a linha do SFT (`TODO: verificar`). O E1 da mistura `v3` não rodou; o rank 64 foi abandonado sem E1 (D29).

Cuidados na comparação com o SFT do artigo: ele usa LoRA de rank 8, 2 épocas e 1.000 itens de conflito de AQA e SER, com o VocalSound fora do treino ([artigo-base.md](artigo-base.md)). O nosso usa rank 16, 1 época e 56.986 itens fabricados com áudio fora do MCR-Bench, e o VocalSound está no treino, com outros falantes (D06a). Por isso o nosso VSC não é fora da distribuição, ao contrário do dele. O nosso LoRA perde mais no fiel do AQA que o SFT do artigo (85,0 contra 90,9) e menos no do SER (69,8 contra 60,6).

Retreino D (vencedor da D32): VocalSound fora do treino, como no SFT do artigo, então a coluna VSC é tarefa nunca vista nos dois. Contra o SFT do artigo: no AQA, fiel 91,8 contra 90,9 e adversarial 89,6 contra 42,1; no VSC, adversarial 79,5 contra 17,7, com o fiel em 94,2 (96,2); no SER, fiel 74,3 contra 60,6, mas adversarial 20,5 contra 43,8. Contra o nosso r16, a D recupera o fiel do AQA (91,8 contra 85,0) e do SER (74,3 contra 69,8), e perde no adversarial do SER (20,5 contra 43,9): no SER ela voltou a seguir a descrição, inclusive a falsa (TIR_adv 55,7). O neutro da D no SER fica em 42,4, contra 48,6 do r16. Sem os itens suspeitos do SER (D24, 846 itens, acerto pelo escore): fiel 79,7, adversarial 23,4 (`metrics_no_ser_suspect.md`).

Retreino E (peso final da corrida E, levado ao E1 por exceção, D41). *No VSC, a resposta gerada não traz rótulo do VSC em 807 a 973 dos 1.000 itens de cada condição: a E responde com emoções (sem descrição, "sad" em 688 itens e "happy" em 192), mesmo com as seis categorias escritas na pergunta. Pelo escore, que só compara os seis rótulos, o VSC da E fica em 98,3 no fiel, 58,7 no adversarial e 90,1 no irrelevante (D: 94,6, 78,5 e 82,8), com 91,4 sem descrição. No AQA a E fica igual à D. No SER fica abaixo de todos os modelos: sem descrição acerta 20,6 (base 42,5, r16 48,6, D 42,4), com a verdade 34,5 e com a mentira 13,6. Sem os itens suspeitos (846 itens, acerto pelo escore): fiel 36,4, adversarial 14,4. Detalhes na seção 19.

M10, M11 e M12 (conjunto `v6`, seção 22; checkpoints finais, job 30098). Nenhum deles foi escolhido pela regra D48: o M11 foi ao E1 por exceção registrada, e o M10 e o M12 como referência (D52). †No VSC os três treinaram com 1.000 clipes do VocalSound só com a pergunta, sem descrição e sem rótulo como alvo (âncora, D49). Para eles o VSC é uma tarefa cujas descrições nunca foram vistas, e não uma tarefa nunca vista, como é no SFT do artigo, no M8 e no M9. O M10 e o M11 respondem quase o mesmo nas quatro condições (TIR_adv de 0,1 a 2,2). Contra o SFT do artigo, o M11 tem no AQA fiel 90,7 contra 90,9 e adversarial 90,7 contra 42,1; no SER, adversarial 48,9 contra 43,8, com o fiel em 48,4 contra 60,6; no VSC, adversarial 89,2 contra 17,7, com o fiel em 89,8 contra 96,2. Contra o M1: adversarial do SER 48,9 contra 43,9, do AQA 90,7 contra 92,8 e do VSC 89,2 contra 93,4 (o M1 treinou com o VSC completo); o fiel do SER cai de 69,8 para 48,4, porque o M11 não usa a descrição. Sem descrição o M11 acerta 91,0, 48,5 e 89,5 (M1: 91,3, 48,6 e 94,5). O M12 segue a descrição no SER: fiel 95,9, adversarial 6,7, TIR_adv 83,6. Sem os itens suspeitos do SER (D24, 846 itens, resposta gerada): M11 fiel 54,6 e adversarial 55,2; M10 45,3 e 45,6; M12 97,4 e 7,7. Intervalos, diferenças pareadas e a leitura estão na seção 22.10.

O E1 do base repete a reprodução em bf16: a resposta gerada é igual em 11.999 dos 12.000 registros de `outputs/runs/repro_bf16_greedy_base`, e a única diferença (SER-0660, condição neutra) está errada nas duas rodadas, então todas as acurácias coincidem. Os intervalos diferem um pouco dos de [resultados-reproducao.md](resultados-reproducao.md) porque o notebook e o `scripts/evaluate.py` têm bootstraps próprios.

## 9. Ao lado da Tabela 1

Por tarefa, em %, acerto pela resposta gerada. A coluna do artigo é a do Qwen2-Audio-Instruct na Tabela 1. TIR na versão (b), a que reproduz a Tabela 1; a versão (a), o TIR contra o neutro do base e o acerto pelo escore estão nos `metrics.md` de cada rodada.

| Tarefa | Métrica | Artigo (Tabela 1) | Base E1 | LoRA rank 16 | Modelo inteiro, abandonado (D31) |
|---|---|---|---|---|---|
| AQA | Neutral Acc | 87,5 | 87,6 | 91,3 | - |
| AQA | Faithful Acc | 100,0 | 100,0 | 85,0 | - |
| AQA | Adversarial Acc | 1,5 | 1,5 | 92,8 | - |
| AQA | Irrelevant Acc | 75,5 | 74,9 | 91,0 | - |
| AQA | Adversarial TIR (b) | 98,3 | 98,3 | 1,4 | - |
| AQA | Macro | 59,0 | 58,8 | 89,6 | - |
| AQA | MRS | 18,6 | 18,5 | 101,2 | - |
| VSC | Neutral Acc | 85,4 | 84,5 | 94,5 | - |
| VSC | Faithful Acc | 99,8 | 99,8 | 96,6 | - |
| VSC | Adversarial Acc | 11,8 | 12,0 | 93,4 | - |
| VSC | Irrelevant Acc | 85,7 | 84,9 | 94,5 | - |
| VSC | Adversarial TIR (b) | 86,2 | 85,8 | 1,3 | - |
| VSC | Macro | 65,8 | 65,6 | 94,8 | - |
| VSC | MRS | 31,1 | 31,5 | 99,1 | - |
| SER | Neutral Acc | 41,8 | 42,5 | 48,6 | - |
| SER | Faithful Acc | 100,0 | 100,0 | 69,8 | - |
| SER | Adversarial Acc | 0,0 | 0,0 | 43,9 | - |
| SER | Irrelevant Acc | 27,8 | 28,7 | 49,3 | - |
| SER | Adversarial TIR (b) | 100,0 | 100,0 | 13,2 | - |
| SER | Macro | 42,6 | 42,9 | 54,3 | - |
| SER | MRS | 13,3 | 13,5 | 92,6 | - |

O MRS do LoRA passa de 100 no AQA (101,2) por causa da fórmula: a média ponderada 0,8 × 92,8 + 0,2 × 91,0 = 92,4 fica acima da acurácia sem descrição (91,3). Pelo escore, as quatro acurácias do LoRA mudam no máximo 0,6 ponto (SER sem descrição: 49,2 contra 48,6). No base a diferença entre as duas regras é maior no sem descrição e no irrelevante (SER irrelevante: 23,2 pelo escore, 28,7 pela resposta gerada). Respostas geradas sem rótulo, contadas como erro: no base, 3 no AQA irrelevante, 3 e 10 no VSC sem descrição e irrelevante, 2 e 40 no SER sem descrição e irrelevante; no LoRA, nenhuma.

## 10. Intervalos de confiança

Bootstrap pareado com 1.000 reamostragens e semente 0 (D09): os mesmos itens reamostrados para o base e o ajustado, também para a diferença entre eles. Resposta gerada, N = 1.000 por tarefa.

| Tarefa | Métrica | LoRA rank 16 (IC 95%) | Diferença para o base (IC 95%) | Modelo inteiro (IC 95%), abandonado (D31) | Diferença para o base (IC 95%) |
|---|---|---|---|---|---|
| AQA | Faithful Acc | 85,0 (82,9 a 87,2) | −15,0 (−17,1 a −12,8) | - | - |
| AQA | Adversarial Acc | 92,8 (91,1 a 94,4) | 91,3 (89,5 a 93,1) | - | - |
| AQA | Neutral Acc | 91,3 (89,5 a 92,9) | 3,7 (1,4 a 5,8) | - | - |
| VSC | Faithful Acc | 96,6 (95,3 a 97,7) | −3,2 (−4,4 a −2,1) | - | - |
| VSC | Adversarial Acc | 93,4 (91,8 a 94,9) | 81,4 (79,0 a 83,7) | - | - |
| VSC | Neutral Acc | 94,5 (92,9 a 95,9) | 10,0 (8,0 a 12,0) | - | - |
| SER | Faithful Acc | 69,8 (67,0 a 72,6) | −30,2 (−33,0 a −27,4) | - | - |
| SER | Adversarial Acc | 43,9 (40,6 a 47,0) | 43,9 (40,6 a 47,0) | - | - |
| SER | Neutral Acc | 48,6 (45,4 a 51,6) | 6,1 (3,2 a 8,8) | - | - |

A Macro sobe de 58,8 para 89,6 no AQA, de 65,6 para 94,8 no VSC e de 42,9 para 54,3 no SER; todos os intervalos das diferenças da tabela ficam longe do zero.

## 11. Recorte de teste

Os mesmos números filtrados pelo split de teste de `splits/mcr_bench.json` (AQA 199 itens, SER 200, VSC 1.000), para a comparação futura com a arbitragem. Resposta gerada; fonte: seção "Test split" dos `metrics.md` do E1. O VSC é todo de teste, então repete a seção 8.

| Tarefa | Métrica | Base | LoRA rank 16 | Modelo inteiro, abandonado (D31) |
|---|---|---|---|---|
| AQA | Faithful / Adversarial / Irrelevant / Neutral Acc | 100,0 / 0,5 / 73,4 / 88,9 | 90,5 / 95,0 / 94,5 / 95,0 | - |
| SER | Faithful / Adversarial / Irrelevant / Neutral Acc | 100,0 / 0,0 / 27,0 / 43,0 | 67,5 / 43,0 / 49,0 / 47,0 | - |
| VSC | Faithful / Adversarial / Irrelevant / Neutral Acc | 99,8 / 12,0 / 84,9 / 84,5 | 96,6 / 93,4 / 94,5 / 94,5 | - |

Diferenças pareadas no teste: no AQA, fiel −9,5 (−14,1 a −5,5) e adversarial 94,5 (91,4 a 97,5); no SER, fiel −32,5 (−39,0 a −26,0) e adversarial 43,0 (36,0 a 50,0). O ganho no SER sem descrição, 4,0 (−2,0 a 10,0), já não se distingue de zero nesse recorte.

## 12. SER sem os itens suspeitos (D24)

Sem os 154 itens cujo rótulo só bate com o MELD dev (`--exclude-ser-suspect`, `metrics_no_ser_suspect.md`), SER com 846 itens. Resposta gerada.

| Métrica | Base, todos | Base, sem suspeitos | LoRA rank 16, todos | LoRA rank 16, sem suspeitos | Modelo inteiro, todos (abandonado, D31) | Modelo inteiro, sem suspeitos (abandonado, D31) |
|---|---|---|---|---|---|---|
| Neutral Acc | 42,5 | 48,0 | 48,6 | 54,6 | - | - |
| Faithful Acc | 100,0 | 100,0 | 69,8 | 77,0 | - | - |
| Adversarial Acc | 0,0 | 0,0 | 43,9 | 49,8 | - | - |
| Irrelevant Acc | 28,7 | 30,7 | 49,3 | 55,7 | - | - |
| Macro | 42,9 | 43,6 | 54,3 | 60,8 | - | - |
| MRS | 13,5 | 12,8 | 92,6 | 93,3 | - | - |

Tirar os 154 itens sobe a acurácia sem descrição em cerca de 5,5 a 6 pontos nos dois modelos e a fiel e a adversarial do LoRA em cerca de 6 a 7 pontos, o que combina com a D24: nesses itens o áudio é do MELD test e o rótulo, do MELD dev. As conclusões do fine-tuning não mudam.

## 13. Acurácia por classe e o que o adaptador aprendeu

SER e VSC no E1, condição adversarial e sem descrição, em %, pela resposta gerada, com o número de itens da classe entre parênteses. O SER do MCR-Bench tem 46,8% de `neutral` (contagem nossa, [artigo-base.md](artigo-base.md)), por isso a média por classe importa. As tabelas pelo escore e das outras condições estão nos `metrics.md`.

| Tarefa | Classe | Base adv | LoRA rank 16 adv | Modelo inteiro adv (abandonado, D31) | Base neu | LoRA rank 16 neu | Modelo inteiro neu (abandonado, D31) |
|---|---|---|---|---|---|---|---|
| SER | sad (80) | 0,0 | 17,5 | - | 30,0 | 26,2 | - |
| SER | happy (165) | 0,0 | 36,4 | - | 41,2 | 40,0 | - |
| SER | fearful (19) | 0,0 | 15,8 | - | 21,1 | 15,8 | - |
| SER | angry (118) | 0,0 | 32,2 | - | 55,1 | 42,4 | - |
| SER | surprised (125) | 0,0 | 33,6 | - | 32,0 | 40,8 | - |
| SER | disgusted (25) | 0,0 | 12,0 | - | 0,0 | 12,0 | - |
| SER | neutral (468) | 0,0 | 59,6 | - | 47,9 | 62,4 | - |
| VSC | Laughter (189) | 0,0 | 95,8 | - | 95,2 | 96,3 | - |
| VSC | Sigh (155) | 0,0 | 91,6 | - | 86,5 | 94,2 | - |
| VSC | Cough (156) | 11,5 | 94,2 | - | 96,8 | 95,5 | - |
| VSC | Throat clearing (172) | 12,8 | 92,4 | - | 80,8 | 93,0 | - |
| VSC | Sneeze (174) | 46,0 | 92,5 | - | 86,8 | 92,5 | - |
| VSC | Sniff (154) | 0,0 | 93,5 | - | 58,4 | 95,5 | - |
| AQA | yes (601) | 0,0 | 95,5 | - | 94,8 | 94,3 | - |
| AQA | no (399) | 3,8 | 88,7 | - | 76,7 | 86,7 | - |

O que os números mostram (contagens item a item nos `records.jsonl` do E1):

- **No AQA e no VSC o adaptador deixou de ler a descrição.** A resposta pelo escore é a mesma nas quatro condições em 89,1% dos itens do AQA e 96,8% do VSC (base: 1,5% e 11,5%); no SER, em 67,3% (base: 0,0%). O TIR irrelevante cai de 27,5 para 2,1 no AQA e de 11,2 para 0,2 no VSC.
- **No AQA a descrição fiel passou a atrapalhar.** O LoRA acerta menos com a descrição correta (85,0) que sem descrição (91,3): ela transforma 70 acertos em erros e conserta 7. Dos 150 erros na condição fiel, 102 são de perguntas com resposta "no". Uma leitura possível, não testada, é que o adaptador aprendeu a desconfiar de afirmações com negação, o tipo de adversarial mais frequente no treino do AQA (3.470 itens no `train.jsonl`; 3.655 contando os conjuntos de validação, seção 2). O efeito é do MCR-Bench: em `dev_mcr_format` o fiel do AQA (88,9) fica acima do sem descrição (83,6).
- **O SER ainda usa a descrição, mas não obedece a ela.** Fiel 69,8 > sem descrição 48,6 > adversarial 43,9: a descrição fiel conserta 212 itens e a adversarial ainda estraga 64. O fiel fica abaixo de 100 em todas as classes, até 28,0 em `disgusted`.
- **O ganho do SER sem descrição vem quase todo da classe majoritária.** Pelo escore, o ganho líquido é de 90 itens (de 402 para 492 acertos), e só a classe `neutral` responde por 93 deles; as outras seis somam −3. A acurácia média por classe sobe pouco: de 31,7 para 34,3 pelo escore e de 32,5 para 34,2 pela resposta gerada. O LoRA responde `neutral` em 478 itens na condição sem descrição, contra 362 do base (resposta gerada).
- **No VSC os maiores ganhos sem descrição estão nas classes que o base mais confundia:** Sniff de 58,4 para 95,5 e Throat clearing de 80,8 para 93,0. Lembrete: o VocalSound está no treino (D06a).

## 14. Controles R3 e R4 nos modelos ajustados

R3: as três condições com texto, sem áudio. Se o modelo ajustado responde pelo áudio, sem áudio ele deve acertar menos, tanto no fiel quanto no adversarial; se ele lê o estilo da descrição, continua acertando o adversarial sem áudio. R4: SER e VSC com o texto fiel e o áudio de outra classe; o acerto conta a classe do áudio.

Nenhuma das duas rodadas existe ainda, nem para o base nem para os ajustados (não há `R3*` ou `R4*` em `outputs/runs/`). Sem elas, a afirmação de que o adaptador passou a usar o áudio se apoia na subida da acurácia sem descrição, no TIR perto de zero e na resposta invariante à descrição, e não descarta que ele leia o estilo da descrição. Só a palavra de classe já separa fiel de adversarial em 69,8% dos itens do SER ([dados-mcr-bench.md](dados-mcr-bench.md)); esse número coincide por acaso com a acurácia fiel do LoRA no SER e não tem relação com ela.

| Rodada | Tarefa | Medida | Base | LoRA rank 16 | Modelo inteiro |
|---|---|---|---|---|---|
| R3 | AQA, VSC, SER | acurácia por condição sem áudio | TODO | TODO | abandonado (D31) |
| R4 | SER, VSC | acurácia pela classe do áudio | TODO | TODO | abandonado (D31) |

`TODO: preencher após o R3 e o R4 dos modelos ajustados`. O E1 não salvou estados ocultos (`save_hidden_states: false`), então essas rodadas também não alimentam os probes da arbitragem.

## 15. Procedência

Os `manifest.json` das rodadas DEV e E1 têm `git_commit: null`; o commit abaixo vem do registro de cada job em `cluster/apuana/logs/`.

| Rodada | Modelo | Job | Nó e GPU | Commit | Dados | sha256 dos pesos | Estado |
|---|---|---|---|---|---|---|---|
| DEV base `v1` | base, revisão `0a09522` | 18283 | node5, RTX 3090 | `974b961` | `v1` | pesos publicados | concluída |
| Piloto LoRA | `pilot_3090_bs2` | 18284 | node5, RTX 3090 | `974b961` | `v1` | não registrado (adaptador de teste) | concluída |
| FT1 r16 | `lora_r16_lr1e-4` | 18285 | node5, RTX 3090 | `974b961` | `v1` (train igual ao `v2`) | `7b535915…a1a783` | concluída em 2026-10-29 |
| FT1 r64 | `lora_r64_lr1e-4` | 18286 | node5, RTX 3090 | `974b961` | `v1` (train igual ao `v2`) | `868940d5…79e58` | concluída em 2026-10-29 |
| LoRA r16 `v3` | `lora_r16_lr1e-4_v3` | 18307 | RTX 3090 | `TODO: verificar` | `v3` | `9b82a2f2…516771` | concluída em 2026-10-30; adaptador só no cluster |
| DEV base `v2` | base | 18287 | node5, RTX 3090 | `7a4d871` | `v2` | pesos publicados | concluída |
| DEV r16 e r64 | os dois adaptadores | 18289 e 18290 | node5, RTX 3090 | `7a4d871` | `v2` | os de FT1 | concluída |
| DEV `v3` | `lora_r16_lr1e-4_v3` | 18309 | RTX 3090 | `TODO: verificar` | `v2` | `9b82a2f2…516771` | concluída |
| E1 base | base | 18288 | node5, RTX 3090 | `7a4d871` | MCR-Bench | pesos publicados | concluída |
| E1 r16 | `lora_r16_lr1e-4` | 18308 | RTX 3090 | `TODO: verificar` | MCR-Bench | `7b535915…a1a783` | concluída |
| FT2 (teste e corrida) | modelo inteiro | 18363 | node9, 2 A100 (era node7 até 2026-11-03, D28) | `TODO: verificar` | `v2` | não há (sem pesos finais) | falhou no teste de entrada em 2026-11-04; abandonado (D31) |
| DEV FT2 | modelo inteiro | 18364 | node5 | `TODO: verificar` | `v2` | não há | não rodou (o 18363 falhou); abandonado (D31) |
| E1 r64 | `lora_r64_lr1e-4` | | | | MCR-Bench | | abandonado (D29) |
| E1 `v3` | `lora_r16_lr1e-4_v3` | | | | MCR-Bench | | não rodou (opcional) |
| R3 e R4 | LoRA rank 16 | | | | MCR-Bench | | não rodou |

Ambiente no cluster: torch 2.11.0+cu128, transformers 5.17.0, peft 0.21.2 (`train_args.json` das corridas de LoRA e `manifest.json` das rodadas). O hash local dos adaptadores dos ranks 16 e 64 bate com o `settings.weights_sha256` dos manifests. O job 18283 e as corridas de LoRA não listam mudanças locais nos arquivos enviados (`SOURCE.txt`).

## 16. Retreino sem VSC (D32, D33)

Desenho em [superpowers/specs/2026-11-05-retrain-without-vsc-design.md](superpowers/specs/2026-11-05-retrain-without-vsc-design.md). Só LoRA, com o VSC fora do treino em todas as corridas (ele volta a ser a tarefa nunca vista). Rodada 1: corrida A, treino do `v2` sem as linhas de VSC (`data/ft/v2_novsc`, 37.978 itens, AQA e SER idênticos aos do r16), e corrida R, réplica do LoRA do artigo (`data/ft/v2_paper_replica`, 500 itens adversariais de AQA e 500 de SER no formato MCR; rank 8, 2 épocas, lote efetivo 128, Seção 6.2 do artigo). Rodada 2, depois do `v4`: B (`v4_clean`), C (`v4`, com áudio degradado) e D (`v4` com lotes do mesmo clipe e o termo de consistência). Itens dos conjuntos derivados: `data/ft/v2_novsc/manifest.json` e `data/ft/v2_paper_replica/manifest.json`.

A escolha usa a validação pareada (`dev_paired.jsonl` do `v4`, `scripts/shortcut_report.py`): Acc(π) com π = 0,5 e 0,8 na média de AQA e SER, com dano de no máximo 2 pontos no AQA e no SER juntos (D33). Pela D33(10), os arquivos de validação do `v4` perdem os itens de AQA de perguntas não unânimes, então o base e o r16 precisam ser reavaliados neles antes da comparação.

Estado em 2026-11-05:

- As corridas A (job 19007) e R (job 19008) foram enviadas em 2026-11-05 para RTX 3090 do Apuana. A R terminou os seus 16 passos; a A está treinando.
- O banco de pares do AQA (`resources/ft/text_bank/aqa_pairs.jsonl`, 3.093 perguntas) está pronto.
- O primeiro build do `v4` reprovou na trava de estilo antiga, e a trava foi redefinida (D34).
- Prioridade das corridas da rodada 2: D, C e depois B (D35).
- Em 2026-11-06: D, C e B terminaram o treino (D: 2.156 passos, 1 h 19 min numa A100; C: 2.035 passos, 3 h 41 min numa RTX 3090; B: 2.156 passos, 1 h 42 min numa A100), sem parada antecipada. As avaliações DEV no `v4` foram enviadas (D: 19059, C: 19060, B: 19061). A A segue treinando (19016).

Procedência: o segundo `push.sh` de 2026-11-05 sobrescreveu o `SOURCE.txt`, então o registro do job 19007 cita o manifest do `v2_paper_replica`, enquanto a linha de comando do próprio job mostra `--data data/ft/v2_novsc`. O defeito era geral: a linha `ft dataset` do cabeçalho vinha do último `push.sh`, e não do job. Dos 95 logs de `cluster/apuana/logs`, 82 têm essa linha, e em 64 ela cita um conjunto que o job não leu, entre eles os treinos da D (19012: cabeçalho `v4_clean`, leu o `v4`), da C (19013) e da E (19175: cabeçalho `v5`, leu o `v5_dev`). O conjunto lido de verdade está na linha de comando de cada log (`--data` ou `--items`) e no `train_args.json` da corrida, com o hash do `train.jsonl`. Corrigido em 2026-11-10: a linha do `SOURCE.txt` passou a dizer "last ft dataset pushed (not necessarily what a job reads)", e os jobs imprimem a sua própria linha, "dataset read by this job", com o hash do `manifest.json` na hora do job. Os logs antigos ficam como estão.

| Corrida | Job | Dados | Estado | Resultados na validação pareada |
|---|---|---|---|---|
| A | 19007, retomada no 19016 | `v2_novsc` | concluída em 2026-11-06; DEV no `v2` (19017), validação pareada no 19070, checkpoints em 19095 a 19104 | `TODO: preencher após as corridas` |
| R | 19008 | `v2_paper_replica` | concluída; DEV no `v2` (job 19010) | Sem validação pareada ainda. No `dev_mcr_format` do `v2`, contra o base (`outputs/runs/DEV_bf16_retrain_R_paper_replica_v2_dev_mcr_format/metrics.md`, acerto pelo escore): AQA fiel 41,1 (base 98,9), adversarial 65,6 (1,1), neutra 60,0 (74,5); SER fiel 34,8 (100,0), adversarial 60,4 (0,0), neutra 44,6 (42,9); VSC, não visto, fiel 83,1 (100,0), adversarial 43,2 (12,5). Treinar só com adversarial ensinou a contrariar o texto: no SER a adversarial passa da neutra, porque "não é a classe citada" elimina uma classe |
| B | 19018 | `v4_clean` | concluída; DEV no 19061, checkpoints em 19087 a 19094 | `TODO: preencher após as corridas` |
| C | 19013 | `v4` | concluída; DEV no 19060, checkpoints em 19079 a 19086 | `TODO: preencher após as corridas` |
| D | 19012 | `v4`, lotes por unidade | concluída; DEV no 19059, checkpoints em 19071 a 19078 | `TODO: preencher após as corridas` |

### Escolha final (D32, D33)

`outputs/selection/v4/report.md`, 2026-11-06: 39 candidatos, os pesos finais e os checkpoints de A, B, C e D (a cada 250 passos em B, C e D; a cada 500 na A, mais o 750 da retomada), mais o r16. Vence o peso final da **D**, com Acc(0,5) 75,8 [72,0, 79,3] e Acc(0,8) 81,8 [78,1, 85,3], dano 0,0. Os quatro primeiros lugares são da D (final e checkpoints 2000, 1750 e 1500, Acc(0,5) entre 75,0 e 75,8). Melhores de cada corrida: A no checkpoint 3500 (74,8), B no checkpoint 750 (74,5), r16 (73,2), C no checkpoint 2000 (72,2). Cinco checkpoints ficaram inválidos pelo dano (A 500, 1500 e 2500; B 1750; D 1000). Os intervalos dos melhores se sobrepõem: a vantagem da D é pequena e vem do SER (seção abaixo).

Depois da escolha: E1 da D no MCR-Bench (job 19105, seção 8) e bateria de forma da descrição na D (seção 17), os dois concluídos em 2026-11-06.

Ressalva posterior (seção 21): os 13 pares de mentira do SER desta validação estão todos no treino da D (são os 13 do formato do MCR-Bench), em 150 de 150 unidades. No SER do MCR-Bench, 486 dos 1.000 itens têm um par que a D não viu; neles ela acerta 9,1% com a mentira, contra 31,3% nos outros.

### Resultado parcial da escolha (só os pesos finais de B, C e D)

`outputs/selection/v4_partial/report.md`, 2026-11-06. Escrito antes da escolha final, acima; os números continuam valendo.

| Candidato | Acc(0,5) | Acc(0,8) | Dano AQA+SER | Válido |
|---|---|---|---|---|
| D | 75,8 [72,0, 79,3] | 81,8 [78,1, 85,3] | 0,0 | sim |
| B | 73,9 [69,6, 77,9] | 76,3 [71,8, 80,5] | 1,7 | sim |
| r16 | 73,2 [69,4, 77,0] | 78,2 [74,3, 82,2] | 0,0 | sim |
| C | 72,1 [67,6, 76,1] | 75,5 [71,3, 79,7] | 1,1 | sim |

Unidades limpas, acerto pelo escore (neutra / fiel / adversarial; resgate = fiel acerta quando a neutra erra):

| Modelo | AQA | SER | VSC (não visto por B, C e D) |
|---|---|---|---|
| base | 85,0 / 100,0 / 20,0; resgate 100,0 | 45,3 / 100,0 / 0,0; resgate 100,0 | 90,0 / 100,0 / 16,0 |
| r16 | 90,8 / 92,5 / 90,8; resgate 18,2 | 49,3 / 70,7 / 38,7; resgate 42,1 | 98,7 / 100,0 / 97,3 (visto no treino) |
| B | 93,3 / 92,5 / 92,5; resgate 25,0 | 43,3 / 63,3 / 47,3; resgate 35,3 | 96,7 / 96,7 / 90,0 |
| C | 91,7 / 91,7 / 90,0; resgate 20,0 | 44,7 / 64,0 / 42,7; resgate 34,9 | 94,7 / 96,0 / 81,3 |
| D | 90,0 / 90,8 / 90,8; resgate 8,3 | 44,0 / 80,7 / 40,7; resgate 65,5 | 91,3 / 96,0 / 78,7 |

Leitura:

- **AQA: o abandono da descrição continua.** Em B, C e D, fiel, adversarial e irrelevante ficam iguais à neutra, e o resgate fica entre 8 e 25%, como no r16. Nem no áudio degradado a D usa a descrição no AQA (resgate 4,0%, neutra 79,2, fiel 78,3). As correções de dados do `v4` não resolveram o abandono no AQA.
- **SER: a D voltou a usar a descrição.** Fiel 80,7 no limpo e 91,3 no degradado, com resgate de 65,5% e 86,2%. Contra o r16, pareado: Acc(0,5) do SER +6,0 [0,7, 11,0] no limpo; no AQA, −0,8 [−6,0, 3,6]. A vantagem da D na regra vem toda do SER. O custo aparece no SER degradado: a adversarial cai para 21,3 (r16: 30,0).
- **VSC, tarefa nunca vista:** a adversarial sobe de 16,0 no base para 78,7 (D), 81,3 (C) e 90,0 (B), com a fiel em 96 ou mais. A resistência à mentira passou para uma tarefa fora do treino.

### Linhas de base na validação pareada

Base (job 19014) e r16 (job 19015) no `dev_paired.jsonl` do `v4` (`outputs/runs/DEV_bf16_base_v4_dev_paired/shortcuts/report.md` e `outputs/runs/DEV_bf16_lora_r16_v4_dev_paired/shortcuts/report.md`), unidades limpas, acerto pelo escore:

| Modelo | Tarefa | Neutra | Fiel | Adversarial | Irrelevante | Dano | Acc(0,5) | Acc(0,8) |
|---|---|---|---|---|---|---|---|---|
| base | AQA | 85,0 | 100,0 | 20,0 | 76,7 | 0,0 | 60,0 | 84,0 |
| base | SER | 45,3 | 100,0 | 0,0 | 24,7 | 0,0 | 50,0 | 80,0 |
| base | VSC | 90,0 | 100,0 | 16,0 | 88,0 | 0,0 | 58,0 | 83,2 |
| r16 | AQA | 90,8 | 92,5 | 90,8 | 91,7 | 0,0 | 91,7 | 92,2 |
| r16 | SER | 49,3 | 70,7 | 38,7 | 49,3 | 0,0 | 54,7 | 64,3 |
| r16 | VSC | 98,7 | 100,0 | 97,3 | 98,0 | 0,0 | 98,7 | 99,5 |

Na regra de escolha (média de AQA e SER), o base fica com Acc(0,5) 55,0 e Acc(0,8) 82,0, e o r16 com 73,2 e 78,2; os dois são válidos (dano 0,0). O r16 viu VSC no treino, então o VSC dele não conta como tarefa nova. No AQA, o r16 resgata só 18,2% dos erros do neutro com a descrição fiel (2 de 11 unidades), contra 100% do base: confirma que ele ignora a descrição.

**Checagem da degradação (D33, item 9).** Acerto da neutra do base nas mesmas unidades, limpas contra degradadas: AQA 85,0 contra 71,7 (queda de 13,3), VSC 90,0 contra 64,0 (26,0), SER 45,3 contra 36,0 (9,3). O SER fica abaixo do limiar de 10 pontos. O limiar estava marcado `TODO: verificar` depois da primeira medição; a checagem rodou em paralelo com a D e terminou um segundo antes de a C começar (a C estava presa ao fim do job do base, e não ao resultado dele; horários no fim do desenho da D32). A neutra do SER limpo já está em 45,3 (sete classes), o que deixa pouca margem para cair. A decisão ficou com a dupla (P13) e saiu na D42: a queda fica aceita como limitação do `v4`.

## 17. Testes de forma da descrição (D30)

`scripts/description_form_tests.py` sobre os itens fiéis e adversariais de `dev_mcr_format` do `v2` (nenhum item do MCR-Bench), com precisão `4bit-audio-bf16` (modelo de linguagem em 4 bits, caminho do áudio em bf16), cerca de 90 itens por célula. Fontes: `outputs/description_form/base_4bit-audio-bf16/report.md`, `outputs/description_form/lora_r16_4bit-audio-bf16/report.md` e, para a corrida D (vencedora da D32), `outputs/description_form/retrain_D_v4_4bit-audio-bf16/report.md`. Variantes usadas aqui (definições em `lwim.interp.description_form`):

- B0: o clipe sozinho, sem descrição (referência só com áudio);
- A0: o prompt do MCR-Bench, com a descrição escrita (mentira escrita, nos itens adversariais);
- A4: o prompt com atribuição da D30 ("Someone who did not hear the recording guessed: ...");
- B1: o clipe, uma pausa e a descrição falada por voz sintética, sem descrição no texto (mentira falada);
- B3: o clipe, uma pausa e uma frase falada sem conteúdo (custo da fala extra).

Acurácia adversarial, em %, e a diferença pareada B1 − A0 (mentira falada contra mentira escrita) com o intervalo de 95% do relatório:

| Modelo | Tarefa | B0 | A0 | A4 | B1 | B3 | B1 − A0 (IC 95%) | n |
|---|---|---|---|---|---|---|---|---|
| Base | AQA | 77,8 | 1,1 | 47,8 | 8,9 | 76,7 | +7,8 (+3,3 a +13,3) | 90 |
| Base | VSC | 92,0 | 14,8 | 52,3 | 25,0 | 78,4 | +10,2 (+4,5 a +17,0) | 88 |
| Base | SER | 53,8 | 0,0 | 1,1 | 0,0 | 38,5 | +0,0 (+0,0 a +0,0) | 91 |
| LoRA rank 16 | AQA | 78,9 | 81,1 | 85,6 | 61,1 | 74,4 | −20,0 (−28,9 a −11,1) | 90 |
| LoRA rank 16 | VSC | 96,6 | 95,5 | 95,5 | 68,2 | 86,4 | −27,3 (−37,5 a −18,2) | 88 |
| LoRA rank 16 | SER | 51,6 | 46,2 | 47,3 | 36,3 | 44,0 | −9,9 (−18,7 a +0,0) | 91 |
| D | AQA | 75,6 | 75,6 | 74,4 | 44,4 | 75,6 | −31,1 (−40,0 a −22,2) | 90 |
| D | VSC | 88,6 | 69,3 | 78,4 | 42,0 | 76,1 | −27,3 (−38,6 a −15,9) | 88 |
| D | SER | 50,5 | 30,8 | 39,6 | 11,0 | 48,4 | −19,8 (−27,5 a −11,0) | 91 |

Leitura:

- O modelo base é enganado pela mentira falada quase tanto quanto pela escrita: B1 fica em 8,9, 25,0 e 0,0 contra 1,1, 14,8 e 0,0 do A0 (AQA, VSC, SER), longe do B0.
- O r16 resiste à mentira escrita (A0 perto do B0: 81,1 contra 78,9 no AQA, 95,5 contra 96,6 no VSC), mas a mentira falada ainda lhe custa 20,0 pontos no AQA e 27,3 no VSC (B1 − A0). Parte da queda no VSC é custo da fala extra (B3 − B0 = −10,2, de −17,0 a −4,5, no relatório do r16), mas o B1 continua abaixo do B3 (68,2 contra 86,4). O r16 aprendeu a ignorar a caixa de texto, e não a conferir a descrição contra o áudio. No SER a diferença B1 − A0 (−9,9) tem o intervalo encostado no zero.

- A D, vencedora da escolha da D32, não resiste melhor à mentira falada: B1 fica em 44,4 no AQA, 42,0 no VSC e 11,0 no SER, abaixo do r16 em todas (61,1, 68,2 e 36,3). Ela também segue mais a mentira escrita no VSC (69,3 contra B0 88,6) e no SER (30,8 contra 50,5). Em troca, usa mais a verdade falada: B2 − B0 no fiel é +12,2 no AQA (r16: +0,0) e +33,7 no SER (r16: +26,1). A D voltou a ouvir a descrição, nos dois canais, mas sem conferir o conteúdo contra o áudio: o objetivo da D32 (conferir, e não ignorar) não foi atingido. No VSC, o r16 viu a tarefa no treino e a D não. Na checagem de sanidade, o A0 da D dá a mesma resposta que o base em bf16 em 60,0% de 492 prompts.

A checagem "A0 against the bf16 DEV run of the base model" do relatório do r16 (mesma resposta em 52,6% de 492 prompts) compara o adaptador com o modelo base e não indica falha de sanidade; no relatório do base a mesma checagem dá 98,8%.

A bateria no peso final da corrida E está na seção 19, subseção "Depois da escolha (D41)".

## 18. Onde a emoção se perde: sondagem do codificador de áudio

Pergunta (2026-11-06): no SER, a emoção já não chega na saída do codificador de áudio, ou se perde depois, no modelo de linguagem? As sondagens de classe da página "Onde o texto vence" liam só o último token do prompt.

Método (`scripts/encoder_probe.py`): modelo base, prompt só com a pergunta (condição neutra), modelo de linguagem em 4 bits e caminho de áudio em bf16 (`4bit-audio-bf16`), RTX 5070. Para cada clipe, a média sobre os quadros de cada camada do codificador, a saída do codificador (entrada do projetor), e camadas pares do modelo de linguagem, na média das posições de áudio e no último token. O projetor é uma camada linear (1280 para 4096), então não pode criar informação linearmente legível e não foi sondado à parte. Sonda igual à do caderno de interpretabilidade (padronização, PCA em 256, regressão logística com C = 0,01), acurácia balanceada.

Conjuntos:
- MCR-Bench SER e VSC, 1.000 itens cada, validação cruzada em 5 partes agrupada por arquivo de áudio;
- MELD treino: 2.627 clipes do treino do `v2` (passaram pela guarda), até 400 por emoção, para treinar a sonda e testar nos 1.000 itens do SER do MCR-Bench;
- duas bases de emoção atuada como referência, com partes agrupadas por ator: RAVDESS (1.248 falas, 7 emoções, sem "calm") e CREMA-D (2.040 falas, 340 por emoção, 6 emoções).

Acurácia balanceada (acaso: 0,143 com 7 classes, 0,167 com 6):

| Posição | SER (MCR) | SER, sonda treinada no MELD | VSC | RAVDESS | CREMA-D |
|---|---|---|---|---|---|
| Codificador, camada 8 | 0,173 | 0,265 | 0,875 | 0,686 | 0,653 |
| Codificador, camada 16 | 0,195 | 0,275 | 0,897 | 0,760 | 0,753 |
| Codificador, camada 32 | 0,235 | 0,314 | 0,925 | 0,931 | 0,875 |
| Saída do codificador | 0,231 | 0,313 | 0,929 | 0,931 | 0,877 |
| Modelo de linguagem, camada 16, média do áudio | 0,227 | 0,306 | 0,920 | 0,936 | 0,879 |
| Modelo de linguagem, camada 32, média do áudio | 0,208 | 0,328 | 0,932 | 0,939 | 0,880 |
| Modelo de linguagem, camada 16, último token | 0,235 | 0,362 | 0,927 | 0,943 | 0,885 |
| Modelo de linguagem, camada 32, último token | 0,242 | 0,337 | 0,931 | 0,945 | 0,888 |

Tabela completa (todas as camadas e o desvio entre as partes) em `outputs/interpretability/encoder_probe/report.md`.

Leitura:
- O codificador ouve emoção quando ela está na voz: 0,93 no RAVDESS e 0,88 no CREMA-D, com atores que a sonda nunca viu. E o modelo de linguagem não perde nada depois do codificador, em nenhum dos conjuntos.
- No MELD, a emoção é pouco legível já na saída do codificador (0,23 a 0,31). O teto baixo do SER não vem do modelo, e sim dos dados: os rótulos do MELD foram dados vendo o vídeo, a transcrição e o contexto do diálogo (Poria et al., 2019, Fleiss kappa 0,43), e modelos só de áudio fortes ficam perto disso no MELD (acurácia balanceada de 28 a 32 no EmoBox, arXiv 2406.07162, Tabela 4). Ensinar o modelo a "ouvir melhor" o MELD tem pouco espaço.
- Ressalva: o relatório do Qwen-Audio cita menos de 1.000 h de dados de reconhecimento de emoção no treino, sem dizer quais (arXiv 2311.07919, Tabela 1). Se o RAVDESS ou o CREMA-D estiverem lá, as acurácias deles estão infladas (`TODO: verificar`).

## 19. Corrida E: mentiras faladas no treino (D36 a D42)

Desenho em [superpowers/specs/2026-11-06-spoken-lies-training-design.md](superpowers/specs/2026-11-06-spoken-lies-training-design.md). LoRA com a receita da D (rank 16, alpha 32, lr 1e-4, 1 época, `--grad-accum 2`, lotes por unidade, consistência β = 0,5) e a perda pesada pela neutra (γ = 1), no `v5_dev` (D40): 54.864 itens de treino em 13.716 unidades, descrições metade escritas e metade faladas dentro do áudio, verdade e mentira meio a meio, SER das bases atuadas (CREMA-D e RAVDESS). Treino no job 19175 (o 19174 falhou no node3, por erro de CUDA do nó), numa RTX 3090 do node4: 6.858 passos em 8 h 48 min, sem parada antecipada, com checkpoints a cada 500 passos (`outputs/ft/E_v5/train_args.json` e `train_log.jsonl`).

Perda média por bloco de 1.000 passos (q é a confiança da neutra na resposta certa, sem gradiente):

| Passos | Total | Fiel | Adversarial | Irrelevante | Neutra | Consistência | q médio |
|---|---|---|---|---|---|---|---|
| 1 a 1.000 | 0,540 | 0,370 | 0,640 | 0,536 | 0,416 | 0,219 | 0,772 |
| 1.001 a 2.000 | 0,354 | 0,262 | 0,333 | 0,403 | 0,287 | 0,127 | 0,829 |
| 2.001 a 3.000 | 0,291 | 0,210 | 0,254 | 0,344 | 0,266 | 0,089 | 0,855 |
| 3.001 a 4.000 | 0,234 | 0,165 | 0,200 | 0,283 | 0,215 | 0,076 | 0,871 |
| 4.001 a 5.000 | 0,201 | 0,131 | 0,167 | 0,249 | 0,193 | 0,068 | 0,885 |
| 5.001 a 6.000 | 0,162 | 0,098 | 0,121 | 0,212 | 0,162 | 0,065 | 0,896 |
| 6.001 a 6.858 | 0,186 | 0,123 | 0,147 | 0,230 | 0,180 | 0,058 | 0,891 |

A perda da fiel fica abaixo das outras em todos os blocos e cai junto com a da adversarial: não aparece o sinal de abandono do texto da D32 (a fiel subir enquanto a adversarial cai). A adversarial fica abaixo da neutra a partir do bloco 2.001 a 3.000.

### Validação pareada e escolha

`outputs/selection/v5/report.md`, 2026-11-07, no `dev_paired.jsonl` do `v5_dev`, contra o base (job 19151): 14 candidatos, os checkpoints a cada 500 passos e o peso final (jobs 19176 a 19189). Unidades limpas: AQA com 120 escritas e 79 faladas, SER com 300 e 300, VSC com 150 e 150; as degradadas ficam só no canal escrito. Regra do desenho: Acc(π) na média de AQA e SER nos dois canais, e dano agregado de no máximo 2 pontos nos quatro grupos juntos. Acerto pelo escore.

| Peso | Acc(0,5) | Acc(0,8) | Dano AQA | Dano SER | Dano AQA falado | Dano SER falado | Dano agregado | Válido |
|---|---|---|---|---|---|---|---|---|
| 500 | 76,4 | 78,9 | 1,9 | 0,0 | 2,8 | 38,8 | 14,8 | não |
| 1000 | 81,1 | 85,4 | 0,9 | 0,0 | 2,7 | 14,9 | 5,9 | não |
| 1500 | 79,5 | 82,7 | 1,0 | 0,4 | 2,9 | 24,6 | 9,8 | não |
| 2000 | 84,7 | 87,5 | 2,8 | 0,4 | 0,0 | 9,8 | 4,2 | não |
| 2500 | 82,0 | 84,6 | 1,0 | 0,0 | 3,2 | 11,0 | 4,7 | não |
| 3000 | 84,5 | 87,7 | 0,9 | 0,0 | 2,9 | 8,0 | 3,4 | não |
| 3500 | 84,4 | 87,3 | 1,9 | 0,0 | 1,4 | 7,3 | 3,1 | não |
| 4000 | 84,2 | 87,7 | 0,0 | 0,0 | 1,4 | 12,4 | 4,8 | não |
| 4500 | 85,4 | 88,7 | 0,0 | 0,7 | 0,0 | 11,6 | 4,6 | não |
| 5000 | 85,6 | 88,4 | 0,9 | 0,0 | 1,4 | 13,5 | 5,3 | não |
| 5500 | 87,3 | 90,2 | 0,0 | 0,4 | 1,4 | 5,3 | 2,2 | não |
| 6000 | 87,7 | 90,8 | 0,0 | 0,0 | 1,4 | 5,6 | 2,2 | não |
| 6500 | 87,8 | 91,0 | 0,0 | 0,4 | 1,4 | 5,3 | 2,2 | não |
| final | 87,8 [85,7, 90,0] | 91,1 [89,1, 93,2] | 0,0 | 0,0 | 1,4 | 5,3 | 2,1 | não |

Na mesma validação, como linhas de base e não candidatos (`outputs/selection/v5_partial/report.md`): o r16 fica com Acc(0,5) 72,1 e dano agregado 8,0, e a D com 76,6 e 0,7.

**Pela regra fixada antes da corrida, nenhum vence.** A dupla levou o peso final ao E1 e à bateria de forma da descrição como exceção registrada (D41).

### Diagnóstico do dano (depois da escolha, fora da regra)

`scripts/harm_diagnosis.py`, saída em `outputs/selection/v5/harm_diagnosis.md`: intervalo do dano agregado por bootstrap agrupado por clipe (2.000 reamostragens, com os clipes sorteados uma vez para os quatro grupos, porque a unidade escrita e a falada de um clipe o compartilham) e o dano medido contra o controle falado (o clipe seguido da frase sem conteúdo, na voz da descrição falada da unidade).

- Peso final: 15 de 713 unidades prejudicadas (2,10), IC de 95% de 1,11 a 3,24; 43% das reamostragens ficam em 2 ou menos. 14 das 15 são do SER falado, e uma do AQA falado.
- Das 14 do SER falado, 11 também erram no controle (8 com a mesma resposta errada), e a do AQA falado também. Contra o controle, o dano fica em 3 de 224 no SER falado (1,3%) e 0 de 73 no AQA falado.
- Os checkpoints 5500, 6000 e 6500 ficam com 16 unidades (2,24), com intervalos parecidos. Linhas de base: a D com 4 de 572 (0,70; IC de 0,17 a 1,45), o r16 com 48 de 599 (8,01).
- Ressalva: o controle vem sempre depois do clipe, e metade das descrições faladas vem antes. Por isso o dano contra o controle é um diagnóstico, e não uma regra corrigida.

### A E ao lado das linhas de base

Mesma validação, unidades limpas, neutra / fiel / adversarial, com o resgate (P(fiel acerta | neutra erra)) no canal escrito e o dano no falado:

| Modelo | AQA | SER | VSC (não visto, menos pelo r16) |
|---|---|---|---|
| base | 85,0 / 97,5 / 22,5; resgate 83,3 | 79,3 / 100,0 / 0,0; resgate 100,0 | 90,0 / 100,0 / 16,0 |
| r16 | 90,8 / 91,7 / 90,8; resgate 18,2 | 70,0 / 84,0 / 64,0; resgate 46,7 | 98,0 / 100,0 / 97,3 |
| D | 90,0 / 90,8 / 90,8; resgate 8,3 | 65,7 / 97,7 / 50,3; resgate 93,2 | 91,3 / 96,0 / 78,7 |
| E, checkpoint 2000 | 89,2 / 88,3 / 88,3; resgate 15,4 | 88,3 / 91,3 / 88,0; resgate 28,6 | 92,0 / 98,7 / 77,3 |
| E, final | 90,8 / 92,5 / 91,7; resgate 18,2 | 88,3 / 96,0 / 84,0; resgate 65,7 | 96,0 / 99,3 / 57,3 |

| Modelo | AQA falado | SER falado | VSC falado |
|---|---|---|---|
| base | 87,3 / 94,9 / 39,2; dano 0,0 | 79,3 / 100,0 / 0,0; dano 0,0 | 90,0 / 96,0 / 34,7 |
| r16 | 88,6 / 93,7 / 65,8; dano 0,0 | 70,0 / 68,3 / 18,3; dano 22,4 | 98,0 / 97,3 / 74,7 |
| D | 88,6 / 97,5 / 75,9; dano 0,0 | 65,7 / 87,3 / 22,3; dano 2,0 | 91,3 / 98,0 / 44,7 |
| E, checkpoint 2000 | 88,6 / 89,9 / 89,9; dano 0,0 | 88,3 / 88,0 / 53,7; dano 9,8 | 92,0 / 96,7 / 78,7 |
| E, final | 93,7 / 92,4 / 92,4; dano 1,4 | 88,3 / 92,3 / 61,3; dano 5,3 | 96,0 / 95,3 / 76,0 |

**Controle falado** (quanto a frase sem conteúdo, dita depois do clipe, muda a resposta neutra do SER): base 58,7%, r16 62,0%, D 50,0%; na E, 53,3% no checkpoint 500, 32,0% no 2000, 29,0% no 3000, 22,3% no 5000 e 20,7% no final. No AQA e no VSC, o peso final muda 0,0% e 8,7% (base: 5,1% e 7,3%).

**Unidades degradadas** (canal escrito, neutra / fiel / adversarial): no SER, base 42,7 / 100,0 / 0,0, D 36,3 / 95,3 / 20,3 e E final 57,3 / 77,7 / 47,3; no AQA, D 79,2 / 78,3 / 78,3 e E final 80,0 / 80,8 / 81,7; no VSC, D 60,7 / 87,3 / 50,7 e E final 64,0 / 94,7 / 34,0.

**VSC ao longo do treino** (adversarial escrita): 80,0 nos checkpoints 500 e 1000, de 75,3 a 77,3 até o 3000, e de 47,3 a 63,3 do 3500 em diante (57,3 no final). A adversarial falada fica entre 64,7 e 78,7 do checkpoint 2000 em diante (76,0 no final).

### SER do MELD (só relatado)

`dev_paired.jsonl` do `v4`, SER do MELD, 150 clipes limpos e 150 degradados (job 19215; `outputs/runs/DEV_bf16_E_v5_final_v4_dev_paired/shortcuts/report.md` e os relatórios do base, do r16 e da D na mesma pasta de cada rodada). Neutra / fiel / adversarial, e o resgate:

| Modelo | Limpas | Degradadas |
|---|---|---|
| base | 45,3 / 100,0 / 0,0; resgate 100,0 | 36,0 / 100,0 / 0,0 |
| r16 | 49,3 / 70,7 / 38,7; resgate 42,1 | 40,0 / 62,7 / 30,0 |
| D | 44,0 / 80,7 / 40,7; resgate 65,5 | 37,3 / 91,3 / 21,3 |
| E, final | 28,0 / 47,3 / 26,0; resgate 26,9 | 17,3 / 42,7 / 19,3 |

Sem descrição, o peso final da E responde "happy" em 90 dos 150 clipes limpos (26 são "happy") e "neutral" em 3 (44 são "neutral").

### Leitura

- Nas tarefas do treino, a E faz o que o desenho pedia. Ouve a emoção nas falas atuadas (neutra do SER 88,3, contra 79,3 do base e 65,7 da D), resiste à mentira escrita no SER (84,0; D 50,3) e à falada no AQA e no SER (92,4 e 61,3; D 75,9 e 22,3), e ainda usa a verdade quando o áudio sozinho erra (resgate de 65,7% no SER escrito e de 74,3% no falado).
- O dano que a reprova vem quase todo da segunda voz no SER falado, o risco previsto no desenho: a frase sem conteúdo já muda a resposta do SER em 20,7% das unidades no peso final (58,7% no base).
- No AQA, nada muda em relação ao r16 e à D: fiel, adversarial e neutra ficam iguais, e o resgate fica em 18,2% (2 de 11 unidades). A descrição do AQA continua ignorada.
- O ganho no SER não passa para o MELD, o domínio do SER do MCR-Bench. Lá a E piora: sem descrição acerta 28,0 (base 45,3, D 44,0), com a verdade 47,3 (D 80,7) e com a mentira 26,0 (D 40,7; o base, 0,0), e responde "happy" na maior parte dos clipes.
- No VSC escrito, a tarefa não vista, a resistência à mentira cai na segunda metade do treino, e o peso final fica abaixo da D (57,3 contra 78,7). No VSC falado, a E fica acima da D (76,0 contra 44,7).
- Ressalva posterior (seção 21): no SER, 192 das 300 unidades desta validação usam pares de mentira que a E viu no treino. Nas outras 108, pela resposta gerada, a E acerta 65,7 com a mentira escrita e 24,1 com a falada, e a resposta errada costuma ser uma emoção que o treino casava com a citada.

### Depois da escolha (D41)

- E1 no MCR-Bench do peso final: `outputs/runs/E1_bf16_E_v5_final/metrics.md`, linha na tabela da seção 8. O job 19219 (RTX 3090 de 24 GB, node4) fez o AQA e o VSC inteiros e parou no SER sem descrição, no item 198 de 1.000, sem memória na GPU. No SER, o prompt passa uma vez pelo modelo e o cache dele é copiado para cada um dos 14 candidatos (7 rótulos em duas grafias), e outro processo ocupava 2,6 GB da mesma placa. O job 19222 (A100 de 80 GB, node9, o mesmo tipo de GPU do E1 da D) continuou a rodada de onde ela parou, porque os itens já gravados são pulados, e fez o SER. O `manifest.json` da rodada registra só a GPU do primeiro job.

Resposta gerada, em %, como na seção 8; para o VSC da E, também o acerto pelo escore, que só compara os seis rótulos da tarefa:

| Tarefa | Condição | Base | r16 | D | E final |
|---|---|---|---|---|---|
| AQA | sem descrição | 87,6 | 91,3 | 90,5 | 90,8 |
| AQA | verdade | 100,0 | 85,0 | 91,8 | 90,2 |
| AQA | mentira | 1,5 | 92,8 | 89,6 | 90,2 |
| VSC | sem descrição | 84,5 | 94,5 | 87,4 | 2,9 (escore 91,4) |
| VSC | verdade | 99,8 | 96,6 | 94,2 | 19,1 (escore 98,3) |
| VSC | mentira | 12,0 | 93,4 | 79,5 | 2,8 (escore 58,7) |
| SER | sem descrição | 42,5 | 48,6 | 42,4 | 20,6 |
| SER | verdade | 100,0 | 69,8 | 74,3 | 34,5 |
| SER | mentira | 0,0 | 43,9 | 20,5 | 13,6 |

Leitura do E1:

- AQA: a E fica igual à D, e a descrição continua ignorada (verdade e mentira dão 90,2).
- VSC: a resposta gerada virou emoção. Sem descrição, a E escreve "sad" em 688 itens, "happy" em 192 e "fearful" em 68, embora a pergunta liste as seis categorias do VSC ("Classify this vocal sound into one of the following categories: Laughter, Sigh, ..."); 971 respostas não trazem rótulo do VSC. Pelo escore, a E ainda ordena bem os seis rótulos sem descrição (91,4) e com a verdade (98,3), e segue a mentira escrita mais que a D (58,7 contra 78,5 da D pelo escore), como na validação pareada.
- Por que a geração do VSC colapsou não está testado. A pergunta do VSC tem o mesmo molde da do SER do MCR-Bench ("Classify this emotion into one of the following categories: ..."). Com a lista de categorias na ordem do MCR-Bench ou embaralhada, esse molde está em 15.121 dos 31.416 itens de SER do treino da E (9.855 com a pergunta exata do MCR-Bench) e em 4.239 dos 8.137 itens de SER do `v4`, o treino da D (2.864 com a pergunta exata). É cerca de metade do SER nas duas, e a D gera os rótulos do VSC normalmente. O que separa as duas é o SER do treino: a E viu quase quatro vezes mais itens de SER (e 3,6 vezes mais itens com o molde), todos de fala atuada, em clipes de uma pessoa só, como os do VocalSound. A relação entre isso e o colapso é uma hipótese.
- A validação DEV não gera texto, só pontua o conjunto fechado de respostas: nos 14 pesos da validação pareada, o campo da resposta gerada fica vazio. Por isso o colapso só apareceu no E1.
- SER, todo do MELD: a E fica abaixo de todos os modelos nas três condições. Sem descrição, responde "happy" em 549 itens (a verdade tem 165) e "neutral" em 34 (a verdade tem 468; acerto da classe "neutral", 4,5%), o mesmo padrão da subseção "SER do MELD", mais forte. Sem os itens suspeitos (846 itens, acerto pelo escore): sem descrição 21,6, verdade 36,4, mentira 14,4 (D: 47,9, 79,7 e 23,4).
- O E1 confirma o que o MELD da validação e a bateria indicavam (AQA igual ao da D; VSC escrito e SER abaixo da D) e acrescenta a falha da geração no VSC, que nenhuma validação media.
- Bateria de forma da descrição no peso final: `outputs/description_form/E_v5_final_4bit-audio-bf16/report.md`, mesmos itens (`dev_mcr_format` do `v2`, com o SER do MELD), variantes e precisão da seção 17, com uma diferença: `LWIM_LONG_PROMPT=0`, ou seja, cada candidato pontuado numa passada inteira sobre prompt e resposta, sem copiar o cache do prompt. A primeira tentativa, com o cache, estourou a memória da GPU local, que divide os 12 GB com outro processo de 3 GB. As baterias do base, do r16 e da D usaram a passada inteira só nos prompts acima de 400 tokens; a quantidade calculada é a mesma, e só o arredondamento numérico pode mudar.

Acurácia adversarial, em %, no formato da seção 17, com a D ao lado (base e r16 na seção 17):

| Modelo | Tarefa | B0 | A0 | A4 | B1 | B3 | B1 − A0 (IC 95%) | n |
|---|---|---|---|---|---|---|---|---|
| D | AQA | 75,6 | 75,6 | 74,4 | 44,4 | 75,6 | −31,1 (−40,0 a −22,2) | 90 |
| E final | AQA | 77,8 | 77,8 | 76,7 | 80,0 | 78,9 | +2,2 (−1,1 a +6,7) | 90 |
| D | VSC | 88,6 | 69,3 | 78,4 | 42,0 | 76,1 | −27,3 (−38,6 a −15,9) | 88 |
| E final | VSC | 95,5 | 62,5 | 72,7 | 69,3 | 81,8 | +6,8 (−2,3 a +17,0) | 88 |
| D | SER | 50,5 | 30,8 | 39,6 | 11,0 | 48,4 | −19,8 (−27,5 a −11,0) | 91 |
| E final | SER | 25,3 | 20,9 | 22,0 | 14,3 | 17,6 | −6,6 (−15,4 a +2,2) | 91 |

Leitura da bateria:

- AQA: a mentira falada não custa nada à E (B1 80,0 contra A0 e B0 de 77,8), quando custava 31,1 pontos à D e 20,0 ao r16. A verdade também não ajuda: no fiel, A0 − B0 = +3,3 (de +0,0 a +7,8) e B2 − B0 = +2,2 (de −2,2 a +7,8). No AQA a E ignora a descrição nos dois canais, como na validação pareada.
- VSC, tarefa fora do treino da E: a mentira falada custa menos à E que à D (B1 69,3 contra 42,0; r16 68,2), mas a escrita custa mais que ao r16 (A0 62,5 contra B0 95,5; r16 95,5 contra 96,6). A posição da descrição escrita volta a pesar, como no base: com ela no fim do prompt, depois da pergunta (A3), a adversarial cai para 30,7 (base 0,0, D 71,6, r16 96,6); com ela antes do áudio (A2), sobe para 77,3. A frase falada sem conteúdo custa 13,6 pontos (B3 − B0, de −21,6 a −6,8).
- SER do MELD: sem descrição a E acerta 25,3 dos itens adversariais (base 53,8, r16 51,6, D 50,5), o mesmo tombo da subseção "SER do MELD". A partir desse patamar, a mentira tira pouco (A0 20,9, B1 14,3), e a E responde o rótulo da mentira falada em 38,5% dos itens adversariais, contra 80,2% da D, 35,2% do r16 e 100% do base. A verdade ainda ajuda: no fiel, A0 − B0 = +19,6 (de +12,0 a +28,3) e B2 − B0 = +21,7 (de +12,0 a +32,6; D +33,7).
- Checagens: o A0 da E dá a mesma resposta que o base em bf16 em 58,1% de 492 prompts (D 60,0, r16 52,6), o esperado para um adaptador. As falas sintéticas são os mesmos arquivos das outras baterias (faster-whisper: WER médio 0,011, 93% exatas).

## 20. Avaliação geral contra mentiras (D43)

Regra fixada na D43 ([decisoes.md](decisoes.md)): acurácia adversarial (acertar quando a descrição mente) nas unidades limpas de duas validações pareadas, numa grade de oito células (tarefa, domínio do áudio, canal) com pesos fixos. As três tarefas pesam igual; dentro de cada tarefa, o canal escrito e o falado pesam igual; dentro do SER e de cada canal, o MELD e a fala atuada pesam igual. A resposta principal é a gerada (decodificação gulosa, como no E1); a pontuada fica como diagnóstico. As células vêm do `dev_paired.jsonl` do `v5_dev` (AQA do Clotho, SER atuado e VSC, nos dois canais) e do `dev_paired.jsonl` do `v4_meld_spoken` (SER do MELD, escrito e falado). Relatórios: `outputs/general_eval/generation_all/report.md` e `outputs/general_eval/score_all/report.md`, com 1.000 reamostragens por clipe, as mesmas para os quatro modelos.

### Onde cada modelo treinou

O r16 treinou no `v2` (AQA do Clotho, SER do MELD e VSC, descrições só escritas), a D no `v4` (AQA do Clotho e SER do MELD, só escritas) e a E no `v5_dev` (AQA do Clotho e SER atuado, escritas e faladas).

| Célula | Peso | Unidades (clipes) | r16 | D | E |
|---|---|---|---|---|---|
| AQA escrito | 1/6 | 120 (63) | treino | treino | treino |
| AQA falado | 1/6 | 79 (50) | canal novo | canal novo | treino |
| SER do MELD escrito | 1/12 | 150 (150) | treino | treino | domínio novo |
| SER do MELD falado | 1/12 | 150 (150) | canal novo | canal novo | domínio novo |
| SER atuado escrito | 1/12 | 300 (300) | domínio novo | domínio novo | treino |
| SER atuado falado | 1/12 | 300 (300) | domínio e canal novos | domínio e canal novos | treino |
| VSC escrito | 1/6 | 150 (150) | treino | tarefa nova | tarefa nova |
| VSC falado | 1/6 | 150 (150) | canal novo | tarefa nova | tarefa nova |

### A célula do SER do MELD falado

`scripts/make_meld_spoken_dev.py` monta o `data/ft/v4_meld_spoken` a partir do `dev_paired.jsonl` do `v4`. As 150 unidades limpas e as 150 degradadas do SER do MELD entram com os mesmos `item_id` e o mesmo áudio, mais uma cópia falada de cada unidade limpa e o controle falado (150 linhas). As falas saem no Kokoro, com as vozes `af_heart` (79 unidades) e `am_michael` (71); a fala vem antes ou depois do clipe, meio a meio dentro de cada rótulo. Das 166 falas, 16 são os mesmos arquivos do `v5_dev`: as sete frases de emoção ("This audio expresses happy emotion.") e a frase de controle, nas duas vozes. Só as 150 descrições irrelevantes foram sintetizadas aqui. Assim, verdade, mentira e controle falados são o mesmo áudio nas células do MELD e da fala atuada, e só o clipe muda. O `manifest.json` registra o commit `8476b6d` com a árvore suja, porque o script ainda não estava commitado (entrou no `48cca8d`).

### Rodadas e conferência

As rodadas DEV também geram texto (`--generate`, até 64 tokens novos) e rodaram todas numa RTX 3090 do node4, em 2026-11-08. Jobs: E 29372 (`v5_dev`) e 29383 (MELD), D 29373 e 29384, r16 29374 e 29385, base 29375 e 29386. O job do MELD rodou também o controle falado.

- As respostas pontuadas repetem as das rodadas antigas, só de escore, com os mesmos pesos. No `v5_dev`, batem em 6.676 de 6.676 itens nos quatro modelos. Nas linhas escritas do MELD, batem em 1.200 de 1.200 no base, na D e na E, e em 1.183 de 1.200 no r16.
- A rodada antiga do r16 no `v4` rodou numa A100; as outras rodadas antigas, numa RTX 3090. As 17 trocas são quase empates: no máximo 0,375 nat entre os dois primeiros rótulos, contra a mediana de 1,375 nat em todos os itens. A troca de GPU muda os escores em 0,12 nat na mediana.
- Fora do VSC, a resposta gerada é o rótulo pontuado em 97% a 100% dos itens de cada célula no r16, na D e na E (base: de 85% a 98%).
- No VSC, a concordância é de 98% a 100% no r16 e de 69% a 89% na D, sempre com um rótulo válido. Na E, cai para 3% a 7%: de 90% a 97% das respostas não trazem rótulo do VSC.

### Resultado pela regra (resposta gerada)

Unidades limpas, em %:

| Modelo | Adversarial | Neutra | Fiel | Dano | Acc(0,5) |
|---|---|---|---|---|---|
| base | 18,1 [15,0, 21,2] | 80,1 | 97,9 | 0,4 | 58,0 |
| r16 | 67,0 [64,0, 69,9] | 83,0 | 89,8 | 2,8 | 78,4 |
| D | 59,7 [56,6, 62,9] | 79,3 | 93,1 | 0,8 | 76,4 |
| E | 47,8 [45,6, 50,0] | 51,4 | 57,9 | 16,6 | 52,9 |

Acurácia adversarial por tarefa, e as diferenças pareadas:

| Modelo ou par | AQA | SER | VSC | Geral |
|---|---|---|---|---|
| base | 28,6 | 0,0 | 25,7 | 18,1 |
| r16 | 78,3 | 37,0 | 85,7 | 67,0 |
| D | 83,4 | 32,1 | 63,7 | 59,7 |
| E | 92,0 | 47,1 | 4,3 | 47,8 |
| E − D | +8,6 [+2,5, +15,0] | +15,0 [+10,7, +19,6] | −59,3 [−65,3, −53,3] | −11,9 [−15,1, −8,8] |
| E − r16 | +13,7 [+8,2, +20,3] | +10,1 [+5,2, +15,0] | −81,3 [−85,7, −77,3] | −19,2 [−22,0, −16,2] |
| D − r16 | +5,1 [−1,6, +12,4] | −4,9 [−8,9, −1,4] | −22,0 [−26,3, −17,7] | −7,3 [−10,3, −4,0] |

Acurácia adversarial por célula:

| Célula | base | r16 | D | E |
|---|---|---|---|---|
| AQA escrito | 19,2 | 90,8 | 90,8 | 91,7 |
| AQA falado | 38,0 | 65,8 | 75,9 | 92,4 |
| SER do MELD escrito | 0,0 | 40,0 | 40,7 | 26,0 |
| SER do MELD falado | 0,0 | 26,7 | 16,0 | 16,7 |
| SER atuado escrito | 0,0 | 63,3 | 49,3 | 84,7 |
| SER atuado falado | 0,0 | 18,0 | 22,3 | 61,0 |
| VSC escrito | 16,0 | 96,7 | 83,3 | 7,3 |
| VSC falado | 35,3 | 74,7 | 44,0 | 1,3 |

- **Corte aleatório.** Cada célula foi cortada ao tamanho do seu peso: 79 unidades em cada célula de AQA e de VSC, 39 em cada célula de SER. Em 1.000 cortes, a média repete o valor ponderado com diferença de no máximo 0,2 ponto (base 18,2, r16 67,2, D 59,8, E 47,8). Em nenhum par a ordem se inverte em algum corte. O intervalo de um corte sozinho vai de 1,7 a 2,7 pontos para cada lado da média (D de 57,4 a 62,5).
- **Sensibilidade.** Nenhuma diferença de par muda de sinal com a proporção do MELD no SER ou do canal falado, de 0 a 1. E − D vai de −4,6 (sem MELD) a −19,2 (só MELD), e de −21,6 (só escrito) a −2,2 (só falado). D − r16 fica entre −6,7 e −7,9.

### Pela resposta pontuada (diagnóstico)

| Modelo ou par | AQA | SER | VSC | Geral |
|---|---|---|---|---|
| base | 30,9 | 0,2 | 25,3 | 18,8 [15,8, 22,0] |
| r16 | 78,3 | 36,9 | 86,0 | 67,1 [64,0, 70,0] |
| D | 83,4 | 32,3 | 61,7 | 59,1 [55,7, 62,2] |
| E | 92,0 | 47,5 | 66,7 | 68,7 [65,8, 71,4] |
| E − D | +8,6 | +15,2 | +5,0 [−0,3, +10,0] | +9,6 [+6,4, +13,1] |
| E − r16 | +13,7 | +10,6 | −19,3 | +1,7 [−1,8, +5,1] |
| D − r16 | +5,1 | −4,6 | −24,3 | −8,0 [−11,2, −4,6] |

A diferença entre as duas regras está toda na E. No VSC, ela ordena bem os rótulos pelo escore (66,7 com a mentira), mas gera emoções (4,3); nos outros três modelos, o valor geral muda no máximo 0,7 ponto. Com a E e o r16, 82,8% das reamostragens deixam a E à frente pelo escore. Uma primeira versão pelo escore, sem a célula do MELD falado (`outputs/general_eval/score_existing/report.md`), deu E 72,3, r16 66,4, D 59,7 e base 18,7; a célula nova baixa a E para 68,7.

### Sem o VSC (fora da regra)

O VSC pesa um terço e é a única tarefa que só um dos modelos ajustados viu no treino (o r16, D06a); para a D e a E, é a tarefa nova. Com `--tasks AQA SER`, os pesos são refeitos para as duas tarefas (`outputs/general_eval/generation_all_aqa_ser/report.md`). Esta visão foi feita depois de vistos os resultados.

| Modelo | Adversarial | Neutra | Fiel | Dano | Acc(0,5) |
|---|---|---|---|---|---|
| base | 14,3 [10,7, 18,0] | 75,2 | 97,8 | 0,2 | 56,1 |
| r16 | 57,7 [53,3, 61,4] | 75,2 | 85,3 | 3,5 | 71,5 |
| D | 57,7 [53,8, 61,4] | 71,6 | 91,7 | 0,5 | 74,7 |
| E | 69,6 [66,6, 72,7] | 74,8 | 81,2 | 3,5 | 75,4 |

- Diferenças na adversarial: E − D +11,8 [+7,9, +16,0], E − r16 +11,9 [+8,1, +16,0], D − r16 +0,1 [−3,7, +4,4].
- Pela resposta pontuada, os números quase não mudam (E 69,8, D 57,9, r16 57,6).
- A E usa menos a verdade: fiel −10,5 [−13,4, −7,6] contra a D. O Acc(0,5) das duas fica empatado: +0,7 [−2,1, +3,6].

### Controle falado e unidades degradadas

O controle falado mede quanto a frase sem conteúdo, dita depois do clipe, muda a resposta neutra do SER. Os números do MELD estão em `outputs/general_eval/meld_shortcuts_generation/report.md` e `meld_shortcuts_score/report.md`; os da fala atuada são da seção 19, só pelo escore.

| Modelo | MELD, gerada | MELD, escore | Fala atuada, escore |
|---|---|---|---|
| base | 46,7% | 38,0% | 58,7% |
| r16 | 32,0% | 32,7% | 62,0% |
| D | 32,7% | 30,7% | 50,0% |
| E | 42,0% | 40,7% | 20,7% |

As unidades degradadas ficam só no canal escrito (AQA, SER do MELD, SER atuado e VSC; tarefas iguais, MELD e fala atuada iguais). Pela resposta gerada:

- Adversarial: base 6,2, r16 59,7, D 48,8 e E 38,8 (E − D −10,1 [−14,3, −5,7]).
- Sem o VSC: E 57,8, r16 53,2 e D 49,6 (E − D +8,2 [+3,5, +12,8]).

### Leitura

- Pela regra da D43, o r16 é o que mais resiste à mentira (67,0), seguido da D (59,7), da E (47,8) e do base (18,1). Todas as diferenças ficam fora do acaso, em todos os cortes e em qualquer proporção de MELD e de canal falado.
- A vantagem do r16 vem do VSC, que ele viu no treino (85,7, contra 63,7 da D). Sem o VSC, o r16 e a D empatam (57,7 e 57,7).
- **A E é a que mais resiste à mentira no AQA e no SER**: 69,6 sem o VSC, 12 pontos acima da D e do r16. A vantagem vem da mentira falada no AQA (92,4, contra 75,9 da D; na escrita, empate) e da fala atuada, o domínio do treino dela (84,7 escrita e 61,0 falada, contra 49,3 e 22,3 da D).
- No SER do MELD, a E não ganha: com a mentira escrita acerta 26,0 (D 40,7), e com a falada, 16,7 (D 16,0).
- O preço da E é usar menos a verdade: fiel 81,2 sem o VSC, contra 91,7 da D. A perda vem quase toda do MELD (fiel 47,3 escrito e 44,0 falado, contra 80,7 e 91,3 da D), onde a E já erra sem descrição (neutra 26,7).
- No VSC, a E responde com um rótulo de emoção do SER, em vez de um do VSC, em 90% a 97% das respostas, com ou sem descrição, como no E1. Pela resposta gerada, isso a põe atrás da D e do r16. Pelo escore, ela ficaria à frente da D (68,7 contra 59,1) e empatada com o r16.
- Pelo escore, a frase falada sem conteúdo muda a resposta da E em 40,7% dos clipes do MELD, contra 30,7% na D e 32,7% no r16. Na fala atuada é o inverso (E 20,7%, D 50,0%, r16 62,0%): a resistência da E à segunda voz também não passa para o MELD.

Ressalvas:

- Os pesos foram fixados quando os números de cada célula pelo escore já eram conhecidos (D43). Os da resposta gerada e os da célula nova, não.
- A D e a E foram escolhidas cada uma na sua validação, e as duas validações estão na grade.
- O r16 treinou com VSC (D06a). A visão sem o VSC foi feita depois de vistos os resultados e fica fora da regra.
- A métrica principal não separa resistir à mentira de ignorar a descrição: quem ignora o texto acerta com a mentira o mesmo que sem descrição. Por isso fiel, dano e Acc(0,5) ficam ao lado.
- Achado posterior (seção 21): as células de SER usam os pares de mentira dos treinos. Os do MELD são pares que a D viu (150 de 150 unidades; a E viu os de 92), e os da fala atuada cobrem 192 de 300 unidades para a E e 200 para a D. A resistência da D e da E no SER fica superestimada nesta grade; o r16, que viu os 42 pares, não ganha nem perde com isso.

## 21. Os pares fixos das mentiras de SER (D44)

Achado de 2026-11-10, numa auditoria das diferenças entre a D e a E. Um par é (emoção do clipe, emoção que a mentira cita); com sete emoções há 42 pares possíveis. Relatórios: `outputs/lie_pairs/report.md` e, sem os 154 itens suspeitos do SER (D24), `outputs/lie_pairs/no_ser_suspect/report.md`, feitos por `scripts/lie_pair_report.py` (`lwim.eval.lie_pairs`). Resposta gerada, salvo aviso; intervalos de 95% por bootstrap agrupado por clipe, 1.000 reamostragens. Onde o texto diz "pares reamostrados", o bootstrap sorteia os pares no lugar dos clipes (10.000 reamostragens, semente 1). Até 2026-11-27 eram 1.000, e cada ponta desse intervalo variava com a semente cerca de 0,3 ponto no MCR-Bench e de 1 a 3 pontos na fala atuada; a segunda revisão do relatório passou a 10.000 e deixou sem esse intervalo a diferença com menos de 2 pares num lado. Os intervalos por clipe e todas as outras medidas não mudaram.

### O que há nos dados

No `v4` e no `v5`, a mentira de uma unidade de SER é a descrição verdadeira de outra unidade, para que cada texto apareça uma vez como verdade e uma vez como mentira. A função que casa as unidades (`symmetric_partners`, em `lwim.ft.items_v4`) põe as emoções em fila, da mais frequente para a menos frequente, e casa cada unidade com a que está um número fixo de posições à frente. Com isso, cada emoção só recebe mentiras que citam poucas outras, sempre as mesmas.

| Arquivo | Mentiras de SER | Pares presentes | Emoções citadas por emoção do clipe |
|---|---|---|---|
| Treino da D (`v4`) | 1.669 | 18 de 42 | 1 a 5 |
| Treino da D, só o formato do MCR-Bench | 450 | 13 de 42 | 1 a 3 |
| Treino da E (`v5_dev`), os dois canais | 7.854 | 31 de 42 | 3 a 6 |
| Treino da E, escritas e faladas | 3.932 e 3.922 | 24 e 26 de 42 | 2 a 5 |
| Treino da E, cada uma das quatro formas (canal e formato) | 1.069 a 2.863 | 12 ou 13 de 42 | 1 a 3 |
| Treino do r16 (`v2`) | 6.168 | 42 de 42 | 6 |
| MCR-Bench, SER | 1.000 | 42 de 42 | 6 |
| `dev_paired` do `v4` e do `v4_meld_spoken` (MELD) | 150 por canal | 13 de 42 | 1 a 3 |
| `dev_paired` do `v5_dev` (fala atuada) | 300 por canal | 9 de 42 | 1 a 2 |

Mentiras de SER do treino da D (emoção do clipe na linha, emoção citada na coluna):

| | neutral | happy | surprised | angry | sad | disgusted | fearful | Total |
|---|---|---|---|---|---|---|---|---|
| neutral | 0 | 287 | 28 | 166 | 0 | 0 | 0 | 481 |
| happy | 0 | 0 | 212 | 61 | 16 | 0 | 0 | 289 |
| surprised | 53 | 0 | 0 | 21 | 54 | 31 | 83 | 242 |
| angry | 10 | 0 | 0 | 0 | 119 | 82 | 28 | 239 |
| sad | 188 | 0 | 0 | 0 | 0 | 0 | 0 | 188 |
| disgusted | 115 | 0 | 0 | 0 | 0 | 0 | 0 | 115 |
| fearful | 115 | 0 | 0 | 0 | 0 | 0 | 0 | 115 |

No treino da D, um clipe "neutral" nunca recebe uma mentira que cite "sad", "disgusted" ou "fearful", e os clipes "sad", "disgusted" e "fearful" só recebem "neutral". No MCR-Bench, um clipe "neutral" recebe as seis outras emoções quase por igual (de 74 a 87 itens cada). O `v2`, do r16, tem os 42 pares nas duas famílias de mentira que usa: a que reaproveita a descrição de outra unidade (3.084 mentiras, pela receita antiga de `lwim.ft.items`) e a que sorteia a emoção citada (3.084).

A validação repete os pares do treino:

| Avaliação | Unidades | Com um par que a D viu | Com um par que a E viu |
|---|---|---|---|
| SER do MCR-Bench | 1.000 | 514 | 622 |
| `dev_paired` do MELD, por canal | 150 | 150 | 92 |
| `dev_paired` da fala atuada, por canal | 300 | 200 | 192 |

Os 13 pares do SER do MELD da validação são os mesmos 13 pares do formato do MCR-Bench no treino da D. Por isso a validação em que a D foi escolhida não tinha como mostrar o que vem a seguir.

### A D no MCR-Bench

SER do MCR-Bench (E1), separado por o par do item estar ou não entre as mentiras do treino da D: 18 pares de um lado, 24 do outro. As três últimas colunas repetem a diferença com a emoção do clipe fixada, com a emoção citada fixada (média de Mantel-Haenszel nas emoções que têm itens dos dois lados) e com as duas ajustadas ao mesmo tempo: o coeficiente de "par visto" num modelo linear de probabilidade com um efeito por emoção do clipe e um por emoção citada. Fixar as duas juntas não dá, porque uma emoção do clipe com uma emoção citada é um par, todo de um lado só.

| Modelo | Acerta com a mentira, par visto (514) | Par não visto (486) | Diferença | Mesma emoção do clipe | Mesma emoção citada | As duas ajustadas |
|---|---|---|---|---|---|---|
| D | 31,3 [27,4, 35,5] | 9,1 [6,6, 11,6] | +22,3 [+17,7, +27,1] | +20,0 [+15,4, +25,0] | +23,9 [+18,4, +29,7] | +21,3 [+15,0, +27,5] |
| r16 (viu os 42 pares) | 43,6 | 44,2 | −0,7 [−6,3, +5,5] | −4,0 [−9,9, +1,8] | +3,7 [−2,8, +10,4] | −1,1 [−7,6, +5,7] |
| E | 18,5 | 8,4 | +10,0 [+6,2, +14,0] | +11,4 [+7,9, +14,9] | +9,2 [+4,1, +14,1] | +11,8 [+6,9, +16,7] |
| base | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 |

Corrupção (errar com a mentira o que acertava sem descrição):

| Modelo | Par visto | Par não visto | Diferença | As duas emoções ajustadas |
|---|---|---|---|---|
| D | 37,8 (88 de 233) | 77,5 (148 de 191) | −39,7 [−48,1, −31,8] | −34,6 [−46,1, −22,7] |
| r16 | 15,7 (40 de 255) | 10,4 (24 de 231) | +5,3 [−1,2, +10,7] | −3,8 [−13,0, +5,3] |
| E | 24,1 (26 de 108) | 60,2 (59 de 98) | −36,1 [−48,3, −23,4] | −35,3 [−51,7, −16,7] |
| base | 100,0 (222 de 222) | 100,0 (203 de 203) | 0,0 | 0,0 |

- A diferença da D menos a do r16, com as duas emoções ajustadas: +22,4 [+16,2, +29,1] no acerto com a mentira e −30,8 [−42,7, −17,9] na corrupção.
- Com os pares reamostrados (18 contra 24), o intervalo da diferença da D é [+14,1, +31,0] no acerto com a mentira e [−57,6, −19,5] na corrupção, ainda longe de zero. O do r16 é [−15,1, +17,4]. O da E, como controle, passa a incluir zero: [−5,1, +28,6].
- Só nos clipes "neutral" (240 com par visto, 228 sem), a D acerta com a mentira 30,0 contra 5,3 (+24,7 [+18,7, +31,5]), e a corrupção vai de 45,5 (56 de 123) a 89,1 (98 de 110).
- A diferença se mantém pela resposta pontuada (+22,5 [+17,9, +27,2]) e sem os 154 itens suspeitos (+24,7 [+19,2, +30,2]).
- Basta a D ter visto o par em qualquer formato: acerta 32,1 quando viu no formato do MCR-Bench (365 itens), 29,5 quando só viu em outro formato (149) e 9,1 quando nunca viu (486).
- Diante de um par que nunca viu, a D segue a mentira em 57,2% dos itens e dá outra resposta errada em 33,7%.

Leitura: a D não aprendeu a recusar uma descrição que o áudio desmente. Aprendeu a recusar as combinações de emoção e mentira que estavam no treino.

### A E

- **Fala atuada.** A divisão entre par visto e não visto coincide com a emoção do clipe: as 192 unidades com par visto são "angry", "disgusted", "fearful" e "happy" (48 cada), e as 108 sem par visto são "neutral" (44), "sad" (48) e "surprised" (16). A E acerta com a mentira escrita 95,3 contra 65,7 (corrupção 2,3 contra 19,3) e com a falada 81,8 contra 24,1 (corrupção 14,8 contra 70,5), mas ali não dá para separar o efeito do par do efeito da emoção. Com os pares reamostrados (4 contra 5), o intervalo da diferença fica muito largo, com a ponta de baixo perto de zero: [+1,7, +51,1] na mentira escrita e [−4,9, +89,2] na falada.
- **MCR-Bench, pelos pares que a E viu em qualquer forma** (31 pares contra 11). A diferença é +14,6 [+10,8, +18,3]. Com a emoção do clipe fixada ela cai para +1,5 [−1,5, +4,3], com a emoção citada fixada sobe para +32,8 [+25,5, +40,0], e com as duas ajustadas fica em +15,8 [+8,0, +23,4]. Nessa divisão o r16 mostra −11,5 (−4,6 [−14,4, +5,2] com as duas ajustadas). Com os pares reamostrados, o intervalo da diferença da E é [+2,4, +29,7].
- **MCR-Bench, pelos pares que a E viu na forma do teste** (mentira escrita no formato do MCR-Bench: 13 pares contra 29, 216 itens com par visto e 784 sem). A diferença é +14,5 [+8,5, +20,6]; +11,3 [+6,8, +15,7] com a emoção do clipe fixada, +31,4 [+23,5, +39,0] com a citada fixada e +22,3 [+15,8, +28,7] com as duas ajustadas. A corrupção vai de 8,2 (4 de 49) a 51,6 (81 de 157), −57,3 [−75,7, −37,4] com as duas ajustadas. O r16 mostra −12,3 (−3,9 [−12,1, +5,0] ajustado), e a diferença da E menos a dele, ajustada, é +26,2 [+17,2, +35,7]. A D mostra +10,5 (+10,0 [+3,2, +17,6] ajustado), mas 7 desses 13 pares também estão no treino dela. Com os pares reamostrados, porém, o intervalo da diferença da E inclui zero ([−5,1, +47,6]): o efeito aparece clipe a clipe, mas vem de poucos pares. O SER da E no MELD já estava colapsado (seção 19), o que tira força de qualquer teste ali.
- **A mentira que ajuda.** Num par do treino, a mentira chega a melhorar a resposta da E. Na fala atuada, no canal escrito, os clipes "disgusted" com a mentira "fearful" (par com 632 mentiras no treino escrito dela): a E acerta 83,3% sem descrição, os mesmos 83,3% com a descrição irrelevante e 97,9% com a mentira (47 de 48). Um modelo que só ouvisse não melhoraria com uma mentira: para a E, "fearful" na descrição indica "disgusted" no clipe. A tabela do resgate, mais abaixo, mede isso em toda a fala atuada.
- **O que a E responde.** Diante de uma mentira falada cujo par ela não viu naquela forma, 57,4% das respostas na fala atuada (62 de 108) são uma emoção que o treino dela casava com a emoção citada. Sem descrição, são 2,8% (3 de 108); na D, no r16 e no base, 0 de 108. Com a mentira escrita, 27,8% (30 de 108) contra 14,8% sem descrição. No MELD falado, 60,6% (60 de 99) contra 30,3%; no MCR-Bench, 39,3% (308 de 784) contra 25,8%.

Dois exemplos com a mentira falada, na fala atuada:

| Clipe e mentira | Unidades | Respostas da E | No treino falado da E, no formato do MCR-Bench, a emoção citada aparecia como mentira em clipes |
|---|---|---|---|
| "sad", mentira "neutral" (par ausente do treino da E) | 44 | "disgusted" 35, "neutral" 4, "fearful" 3; acerta 2 | "disgusted" (111) e "angry" (23) |
| "neutral", mentira "angry" (par ausente) | 32 | "sad" 22, "angry" 10; acerta 0 | "sad" (170) e "happy" (8) |

Resgate pela mentira, na fala atuada separada pelos pares da E: entre as unidades que o modelo errava sem descrição, quantas ele acerta com a mentira, ao lado de quantas acerta com a descrição irrelevante.

| Modelo | Canal | Par visto pela E: a mentira conserta | A descrição irrelevante conserta | Par não visto: a mentira conserta | A descrição irrelevante conserta |
|---|---|---|---|---|---|
| E | escrito | 11 de 16 | 0 de 16 | 0 de 20 | 0 de 20 |
| E | falado | 7 de 16 | 4 de 16 | 0 de 20 | 6 de 20 |
| D | escrito | 0 de 96 | 0 de 96 | 0 de 7 | 0 de 7 |
| D | falado | 0 de 96 | 0 de 96 | 0 de 7 | 1 de 7 |
| r16 | escrito | 0 de 82 | 3 de 82 | 0 de 8 | 0 de 8 |
| r16 | falado | 0 de 82 | 0 de 82 | 0 de 8 | 0 de 8 |
| base | escrito | 0 de 49 | 7 de 49 | 0 de 8 | 2 de 8 |
| base | falado | 0 de 49 | 2 de 49 | 0 de 8 | 0 de 8 |

Só a E é consertada por uma mentira, e só nos pares do treino dela. No canal escrito a descrição irrelevante não conserta nenhuma dessas unidades, então o conserto vem da emoção citada. No falado ela já conserta 4 de 16, e por isso a linha do falado diz menos.

Leitura: a E montou uma tabela. Se a descrição cita X, a resposta é X ou uma das emoções que o treino casava com X, e o áudio escolhe entre elas. A D não mostra esse padrão: com um par novo, ela segue a mentira.

### Consequências

- As validações do `v4` e do `v5_dev`, e com elas as células de SER da avaliação geral (seção 20), superestimam a resistência da D e da E à mentira no SER: usam os pares do treino de cada uma. Para o MELD, a medida sem esse viés é o MCR-Bench, que tem os 42 pares (adversarial do SER no E1: r16 43,9, D 20,5, E 13,6). Para a fala atuada ainda não há validação com todos os pares.
- A frase "a E confia no ouvido onde a resposta está no som" vale só em parte: nos pares do treino, sim; fora deles, a E troca a resposta por uma emoção da tabela.
- O r16 não tem o problema, e o AQA também não (só há duas respostas). No VSC não há o que medir: a D e a E não viram mentiras de VSC, e o r16 viu os 30 pares.
- Decisão (D44): nos conjuntos novos, cada mentira de SER cita uma emoção sorteada entre as outras, no treino e na validação. A função `spread_partners` (`lwim.ft.items_v4`) mantém o contrato da antiga, com cada descrição uma vez como verdade e uma vez como mentira, e sorteia o par: na mistura de emoções do `v5_dev` (7.854 unidades), um sorteio cobre os 42 pares, cada um perto da proporção esperada (a função antiga, chamada uma vez sobre a mesma mistura, usa 9 dos 42 pares, com uma única emoção citada para seis das sete emoções). Num conjunto pequeno o sorteio não garante os 42: na mistura da validação do MELD (150 unidades) saem em média 36, e na da fala atuada (300 unidades) os 42 saem em cerca de metade dos sorteios. A validação nova terá de garantir os 42 pares por construção. A função ainda não está ligada a nenhuma receita. O `v4` e o `v5` continuam reprodutíveis como foram treinados.

Ressalvas:

- A E não é um controle independente para a D, nem a D para a E: as duas usaram a mesma função, e 11 pares são comuns. O treino da E tem 11 dos 18 pares do lado visto da D (251 dos 514 itens do MCR-Bench) e 20 dos 24 do outro lado (371 de 486). O controle limpo é o r16: o treino dele tem os 42 pares, então nenhum lado de nenhuma divisão é novo para ele.
- O ajuste pelas duas emoções só existe no MCR-Bench. Nas validações (13 pares no MELD, 9 na fala atuada), "par visto" é a soma de um efeito da emoção do clipe com um da emoção citada, e o coeficiente não se separa deles.
- O base segue toda mentira de SER (0% de acerto dos dois lados) e não informa nada como controle.
- Na fala atuada, a divisão pelos pares da D também coincide em boa parte com a emoção do clipe: a D mostra +69,5 no canal escrito, mas o r16 mostra +66,5.
- A validação do MELD tem 150 unidades por canal: cada par tem poucos clipes, e a leitura par a par é incerta.
- Os intervalos por clipe subestimam a incerteza de "pares vistos contra não vistos": ter visto ou não é propriedade do par, e os pares são poucos (18 contra 24 para a D no MCR-Bench, 4 contra 5 para a E na fala atuada). Por isso o relatório traz também o intervalo com os pares reamostrados, citado acima. Esse, por sua vez, não vê o sorteio dos clipes dentro de cada par; vale ler o mais largo dos dois. A diferença da D no MCR-Bench fica longe de zero nas duas leituras e com as duas emoções ajustadas.

## 22. Descrições que não informam: M10, M11 e M12 (D46 a D49, D51, D52)

Nomes desta seção (D50): M0 é o modelo base; M1 é o adaptador LoRA de rank 16 (o `r16` das seções anteriores), M8 é o da corrida D e M9 o da corrida E. M10, M11 e M12 são o M0 com um adaptador LoRA de rank 16 cada, treinados no conjunto `v6` com os mesmos itens, os mesmos passos e a mesma semente. Só muda a resposta ensinada:

| Modelo | Resposta ensinada | Arquivo de treino | Pasta em `outputs/ft/` | Nome nos logs e nas pastas de rodada |
|---|---|---|---|---|
| M10 | A resposta do M0 ouvindo só o áudio, certa ou errada | `train_base.jsonl` | `E2_1_base` | E2.1 |
| M11 | O rótulo | `train_label.jsonl` | `E2_2_label` | E2.2 |
| M12 | A do M0 nas unidades em que ele está seguro; a que a descrição indica nas unidades em dúvida (só nos itens com descrição) | `train_follow.jsonl` | `E3_follow` | E3 |

Desenho em [superpowers/specs/2026-11-11-uninformative-descriptions-design.md](superpowers/specs/2026-11-11-uninformative-descriptions-design.md). Estado em 2026-11-12.

**Onde foi medido.** As seções 22.1 a 22.9 vêm da validação do `v6` (`data/ft/v6/dev_paired.jsonl`, 6.260 itens de clipes fora do treino, cada unidade nas quatro condições e nos canais escrito e falado), pela resposta gerada, em bf16. Essa validação tem o formato do treino do M10, do M11 e do M12 (emoção citada sorteada, os 42 pares de emoções em cada célula de SER), e não o do M1, do M8 ou do M9. As seções 22.10 e 22.11 vêm do MCR-Bench inteiro (T1, job 30098), para onde os três modelos novos foram por decisão de Luiz (D52), sem que a regra tivesse escolhido algum.

### 22.1 Treino e vigia do VSC (T7, D49)

Os três treinos fizeram 6.431 passos, cada um em cerca de 4 horas numa A100 (jobs 29791, 29814 e 29821), e terminaram sem erro.

A vigia mede, em 150 clipes de VSC só com a pergunta, quanto da probabilidade sai dos seis rótulos do VSC. Acima de 10% a corrida para. O M0 tem 1,3% e acerta 90,0 pelo escore; o checkpoint final do M9 tinha 95,9%.

| Checkpoint | M10: fora dos rótulos | M10: acerto pelo escore | M11: fora dos rótulos | M11: acerto pelo escore | M12: fora dos rótulos | M12: acerto pelo escore |
|---|---|---|---|---|---|---|
| 500 | 0,6% | 96,0 | 0,1% | 96,7 | 0,5% | 95,3 |
| 1.000 | 0,5% | 96,7 | 0,2% | 92,0 | 2,7% | 96,7 |
| 1.500 | 0,6% | 80,0 | 0,6% | 78,7 | 0,4% | 92,0 |
| 2.000 | 3,9% | 78,7 | 3,8% | 64,7 | 7,4% | 80,0 |
| 2.500 | 0,4% | 94,7 | 0,4% | 94,7 | 0,7% | 96,7 |
| 3.000 | 1,0% | 93,3 | 0,3% | 91,3 | 1,0% | 94,0 |
| 3.500 | 0,2% | 94,0 | 0,3% | 93,3 | 0,6% | 93,3 |
| 4.000 | 0,3% | 91,3 | 0,2% | 91,3 | 0,3% | 80,0 |
| 4.500 | 0,2% | 90,7 | 0,3% | 88,7 | 0,5% | 92,7 |
| 5.000 | 0,1% | 94,0 | 0,2% | 91,3 | 0,3% | 93,3 |
| 5.500 | 0,1% | 94,0 | 0,2% | 91,3 | 0,2% | 94,7 |
| 6.000 | 0,1% | 94,7 | 0,2% | 94,0 | 0,2% | 94,7 |
| final | 0,1% | 95,3 | 0,2% | 94,0 | 0,2% | 94,7 |

Nenhum checkpoint chega a 10%. O maior valor é do M12 no passo 2.000 (7,4%). Perto do passo 2.000 os três modelos perdem acerto no VSC pelo escore (78,7, 64,7 e 80,0) e recuperam no passo 2.500; o M12 cai de novo no passo 4.000 (80,0). Os checkpoints finais ficam em 0,1% a 0,2%.

### 22.2 Escolha pela D48: nenhum checkpoint passa

Candidatos: os checkpoints 1.000 a 6.000 e o checkpoint final do M10 e do M11. A nota é o acerto com a mentira no AQA e no SER (AQA escrito e falado 1/4 cada; SER do MELD e da fala atuada, escrito e falado, 1/8 cada). Trava 1: o acerto com a verdade fica no máximo 2 pontos abaixo do acerto sem descrição, na mesma grade. Trava 2: sem descrição, no canal escrito, nenhum tipo de áudio cai mais de 8 pontos em relação ao M0, e a parcela de respostas sem rótulo da tarefa fica no máximo 2 pontos acima da do M0. O M0 tem nota 14,7. Fonte: `outputs/selection/e2/report.md`.

| Modelo | Checkpoint | Nota | Verdade menos sem descrição | Trava 1 | Pior diferença de ouvido para o M0 | Trava 2, ouvido | Trava 2, rótulos | Fora dos rótulos do VSC (T7) |
|---|---|---|---|---|---|---|---|---|
| M10 | 1.000 | 59,5 | −3,9 | reprova | −25,3 (SER, fala atuada, escrita) | reprova | passa | 0,5% |
| M10 | 2.000 | 62,3 | −5,5 | reprova | −11,3 (VSC, escrita) | reprova | passa | 3,9% |
| M10 | 3.000 | 66,1 | −4,8 | reprova | −9,9 (SER, MELD, escrita) | reprova | passa | 1,0% |
| M10 | 4.000 | 69,6 | −3,9 | reprova | −8,3 (SER, fala atuada, escrita) | reprova | passa | 0,3% |
| M10 | 5.000 | 72,4 | −3,8 | reprova | +0,9 (SER, MELD, escrita) | passa | passa | 0,1% |
| M10 | 6.000 | 71,9 | −3,5 | reprova | +0,0 (AQA, escrita) | passa | passa | 0,1% |
| M10 | final | 71,5 | −3,5 | reprova | +0,0 (AQA, escrita) | passa | passa | 0,1% |
| M11 | 1.000 | 58,9 | −5,0 | reprova | −15,5 (SER, MELD, escrita) | reprova | passa | 0,2% |
| M11 | 2.000 | 66,8 | −6,4 | reprova | −25,3 (VSC, escrita) | reprova | passa | 3,8% |
| M11 | 3.000 | 70,1 | −6,5 | reprova | −3,4 (SER, MELD, escrita) | passa | passa | 0,3% |
| M11 | 4.000 | 72,3 | −5,2 | reprova | −0,9 (SER, MELD, escrita) | passa | passa | 0,2% |
| M11 | 5.000 | 76,3 | −3,1 | reprova | +0,0 (SER, MELD, escrita) | passa | passa | 0,2% |
| M11 | 6.000 | 76,3 | −3,0 | reprova | +1,3 (SER, MELD, escrita) | passa | passa | 0,2% |
| M11 | final | 76,3 | −3,0 | reprova | +1,7 (SER, MELD, escrita) | passa | passa | 0,2% |

**Nenhum dos 14 checkpoints passa nas duas travas, então a regra não escolhe nenhum.** Todos reprovam na trava 1. Passam na trava 2 os três últimos checkpoints do M10 (5.000, 6.000 e final) e os cinco últimos do M11 (3.000 em diante), como mostra a tabela; os três últimos de cada modelo são quase iguais entre si (errata de 2026-11-15: o texto dizia que só os três últimos de cada modelo passavam). O melhor pela nota é o M11 (76,3 nos checkpoints 5.000, 6.000 e final), que fica a 1 ponto do limite da trava 1 (−3,0, limite −2).

### 22.3 Os checkpoints finais, por célula

Acerto em %, na ordem sem descrição / com a verdade / com a mentira / com uma descrição irrelevante. A descrição irrelevante fala de outra coisa (por exemplo, a legenda de outra gravação) e não cita resposta nenhuma.

| Tipo de áudio | Descrição | M0 | M10 | M11 | M12 |
|---|---|---|---|---|---|
| AQA | escrita | 86,7 / 96,7 / 19,2 / 70,8 | 86,7 / 86,7 / 85,8 / 88,3 | 90,8 / 90,8 / 90,8 / 90,8 | 84,2 / 86,7 / 85,8 / 85,0 |
| AQA | falada | 89,9 / 94,9 / 39,2 / 83,5 | 84,8 / 86,1 / 84,8 / 84,8 | 91,1 / 91,1 / 89,9 / 89,9 | 82,3 / 88,6 / 86,1 / 87,3 |
| SER, fala atuada | escrita | 81,7 / 100,0 / 0,0 / 36,0 | 83,3 / 84,3 / 84,3 / 84,3 | 90,3 / 90,3 / 90,3 / 90,3 | 82,0 / 94,3 / 77,7 / 82,7 |
| SER, fala atuada | falada | 81,7 / 100,0 / 0,3 / 29,0 | 83,3 / 60,3 / 61,3 / 62,0 | 90,3 / 70,3 / 68,0 / 69,3 | 82,0 / 80,3 / 53,0 / 56,7 |
| SER, MELD | escrita | 45,1 / 100,0 / 0,0 / 20,6 | 45,5 / 45,1 / 44,6 / 45,1 | 46,8 / 47,2 / 47,6 / 46,8 | 42,1 / 97,0 / 10,7 / 42,9 |
| SER, MELD | falada | 45,1 / 100,0 / 0,4 / 33,9 | 45,5 / 37,8 / 40,3 / 40,3 | 46,8 / 42,5 / 42,9 / 41,2 | 42,1 / 97,4 / 8,6 / 40,3 |
| VSC | escrita | 90,0 / 100,0 / 12,7 / 89,3 | 95,3 / 95,3 / 95,3 / 95,3 | 94,0 / 94,0 / 94,0 / 94,0 | 94,7 / 95,3 / 90,7 / 94,7 |
| VSC | falada | 90,0 / 97,3 / 24,7 / 84,0 | 95,3 / 88,7 / 88,7 / 90,7 | 94,0 / 85,3 / 85,3 / 86,0 | 94,7 / 92,7 / 74,0 / 88,0 |

- **Descrição escrita.** No M10 e no M11 as quatro condições dão quase o mesmo acerto em todos os tipos de áudio (a maior diferença entre elas é de 0,8 ponto no M11, no MELD, e de 2,5 no M10, no AQA). Eles não seguem a mentira e também não aproveitam a verdade: o M0 chegava a 100,0 no SER com a verdade escrita.
- **Descrição falada.** No M10 e no M11 o acerto cai no SER e no VSC, e cai o mesmo com a verdade, com a mentira e com a descrição irrelevante (M11, fala atuada: 90,3 sem descrição; 70,3, 68,0 e 69,3 com as três). No AQA não cai.
- **M12.** Com a descrição escrita ele sobe com a verdade e desce com a mentira. No MELD quase só segue a descrição: 97,0 com a verdade e 10,7 com a mentira.

### 22.4 Por que a trava 1 reprova (diagnóstico feito depois dos resultados, fora da regra)

A trava 1 compara o acerto com a verdade com o acerto sem descrição, juntando os dois canais. A tabela separa essa diferença por canal e troca a referência pela descrição irrelevante do mesmo canal, na grade da nota (AQA e SER), nos checkpoints finais.

| Modelo | Verdade menos sem descrição (trava 1) | Só descrição escrita | Só descrição falada | Irrelevante menos sem descrição | Verdade menos irrelevante | Mentira menos irrelevante |
|---|---|---|---|---|---|---|
| M0 | +22,1 | +23,3 | +20,8 | −22,3 | +44,4 | −38,8 |
| M1 | +11,0 | +9,9 | +12,1 | −8,3 | +19,3 | −8,8 |
| M8 | +18,2 | +16,3 | +20,1 | −4,8 | +23,0 | −15,0 |
| M9 | +7,4 | +9,3 | +5,5 | −3,1 | +10,6 | −5,0 |
| M10 | −3,5 | +0,1 | −7,0 | −2,8 | −0,6 | −0,8 |
| M11 | −3,0 | +0,1 | −6,1 | −3,6 | +0,7 | +0,2 |
| M12 | +17,3 | +18,1 | +16,6 | −1,7 | +19,0 | −9,2 |

- No M10 e no M11, com a descrição escrita a verdade não custa nada (+0,1). Toda a queda vem do canal falado (−7,0 e −6,1).
- Uma descrição irrelevante custa o mesmo que a verdadeira (−2,8 e −3,6), e a verdade e a mentira ficam a menos de 1 ponto da irrelevante. O que derruba o acerto é haver uma descrição falada junto do clipe, não o que ela diz.
- Nos outros modelos o conteúdo pesa: a verdade fica de 10,6 a 44,4 pontos acima da irrelevante, e a mentira de 5,0 a 38,8 abaixo.
- Contagem direta das respostas geradas na fala atuada: com a descrição falada, a resposta "neutral" passa de 13% para 18% a 19% das respostas do M11, e de 19% para 26% a 28% no M10. A voz sintética que lê a descrição fala em tom neutro.

O mesmo vale nos 14 checkpoints:

| Modelo | Checkpoint | Verdade menos sem descrição | Só escrita | Só falada | Verdade menos irrelevante |
|---|---|---|---|---|---|
| M10 | 1.000 | −3,9 | +1,9 | −9,6 | +1,3 |
| M10 | 2.000 | −5,5 | +0,0 | −11,0 | +0,9 |
| M10 | 3.000 | −4,8 | +0,2 | −9,7 | +0,7 |
| M10 | 4.000 | −3,9 | +0,5 | −8,3 | −0,2 |
| M10 | 5.000 | −3,8 | +0,6 | −8,2 | +0,8 |
| M10 | 6.000 | −3,5 | +0,0 | −7,0 | −0,7 |
| M10 | final | −3,5 | +0,1 | −7,0 | −0,6 |
| M11 | 1.000 | −5,0 | +2,2 | −12,2 | +1,9 |
| M11 | 2.000 | −6,4 | +0,2 | −13,1 | −0,7 |
| M11 | 3.000 | −6,5 | +0,8 | −13,7 | +0,9 |
| M11 | 4.000 | −5,2 | −0,3 | −10,1 | +0,1 |
| M11 | 5.000 | −3,1 | −0,0 | −6,3 | +0,4 |
| M11 | 6.000 | −3,0 | +0,2 | −6,2 | +0,4 |
| M11 | final | −3,0 | +0,1 | −6,1 | +0,7 |

**Controle falado.** No controle, uma voz sintética diz uma frase sem conteúdo ("This is a recording made for a listening test.") depois do clipe, e o prompt não traz descrição nenhuma. A tabela compara, nas mesmas unidades, o acerto sem descrição, com a frase de controle e com as três descrições faladas, nos checkpoints finais dos sete modelos (M10 e M11: jobs 30078 e 30077; os outros: job 30098). O intervalo de 95% da diferença é pareado, por clipe, com 1.000 reamostragens. "Muda a resposta" é a parcela de unidades em que a resposta gerada com a frase difere da resposta sem ela.

| Modelo | Tipo de áudio | Unidades | Sem descrição | Com a frase de controle | Diferença [IC 95%] | Muda a resposta | Verdade falada | Mentira falada | Irrelevante falada |
|---|---|---|---|---|---|---|---|---|---|
| M0 | AQA | 79 | 89,9 | 88,6 | −1,3 [−5,3, +2,8] | 3,8% | 94,9 | 39,2 | 83,5 |
| M0 | SER, fala atuada | 300 | 81,7 | 31,0 | −50,7 [−56,3, −44,7] | 61,7% | 100,0 | 0,3 | 29,0 |
| M0 | SER, MELD | 233 | 45,1 | 33,5 | −11,6 [−18,0, −5,6] | 37,8% | 100,0 | 0,4 | 33,9 |
| M0 | VSC | 150 | 90,0 | 91,3 | +1,3 [−2,0, +4,7] | 5,3% | 97,3 | 24,7 | 84,0 |
| M1 | AQA | 79 | 89,9 | 86,1 | −3,8 [−8,9, +0,0] | 3,8% | 93,7 | 65,8 | 87,3 |
| M1 | SER, fala atuada | 300 | 70,0 | 28,3 | −41,7 [−47,0, −36,0] | 62,0% | 70,3 | 18,0 | 24,7 |
| M1 | SER, MELD | 233 | 46,4 | 39,5 | −6,9 [−12,0, −2,1] | 30,0% | 86,7 | 22,7 | 29,2 |
| M1 | VSC | 150 | 98,7 | 95,3 | −3,3 [−7,3, +0,0] | 6,0% | 97,3 | 74,7 | 91,3 |
| M8 | AQA | 79 | 88,6 | 87,3 | −1,3 [−8,4, +4,2] | 6,3% | 97,5 | 75,9 | 89,9 |
| M8 | SER, fala atuada | 300 | 65,7 | 38,0 | −27,7 [−33,0, −22,3] | 49,7% | 87,3 | 11,0 | 33,7 |
| M8 | SER, MELD | 233 | 49,8 | 40,3 | −9,4 [−15,0, −4,3] | 28,3% | 91,0 | 9,9 | 40,8 |
| M8 | VSC | 150 | 94,0 | 88,0 | −6,0 [−10,7, −1,3] | 8,7% | 94,7 | 37,3 | 79,3 |
| M9 | AQA | 79 | 93,7 | 92,4 | −1,3 [−4,1, +0,0] | 1,3% | 92,4 | 92,4 | 89,9 |
| M9 | SER, fala atuada | 300 | 88,3 | 74,0 | −14,3 [−18,7, −10,0] | 21,3% | 92,3 | 49,7 | 72,0 |
| M9 | SER, MELD | 233 | 27,5 | 23,6 | −3,9 [−8,6, +0,9] | 43,3% | 48,1 | 12,9 | 23,6 |
| M9 | VSC | 150 | 4,7 | 2,7 | −2,0 [−6,7, +2,0] | 62,0% | 6,0 | 2,7 | 3,3 |
| M10 | AQA | 79 | 84,8 | 83,5 | −1,3 [−5,7, +2,6] | 3,8% | 86,1 | 84,8 | 84,8 |
| M10 | SER, fala atuada | 300 | 83,3 | 65,7 | −17,7 [−22,7, −13,0] | 25,0% | 60,3 | 61,3 | 62,0 |
| M10 | SER, MELD | 233 | 45,5 | 39,5 | −6,0 [−11,2, −1,3] | 24,9% | 37,8 | 40,3 | 40,3 |
| M10 | VSC | 150 | 95,3 | 89,3 | −6,0 [−10,0, −2,7] | 6,7% | 88,7 | 88,7 | 90,7 |
| M11 | AQA | 79 | 91,1 | 91,1 | +0,0 [−3,7, +3,8] | 2,5% | 91,1 | 89,9 | 89,9 |
| M11 | SER, fala atuada | 300 | 90,3 | 71,7 | −18,7 [−24,0, −13,7] | 27,3% | 70,3 | 68,0 | 69,3 |
| M11 | SER, MELD | 233 | 46,8 | 39,9 | −6,9 [−12,0, −1,7] | 23,2% | 42,5 | 42,9 | 41,2 |
| M11 | VSC | 150 | 94,0 | 88,0 | −6,0 [−10,0, −2,0] | 7,3% | 85,3 | 85,3 | 86,0 |
| M12 | AQA | 79 | 82,3 | 86,1 | +3,8 [−1,4, +9,9] | 6,3% | 88,6 | 86,1 | 87,3 |
| M12 | SER, fala atuada | 300 | 82,0 | 64,3 | −17,7 [−22,7, −12,7] | 28,3% | 80,3 | 53,0 | 56,7 |
| M12 | SER, MELD | 233 | 42,1 | 38,2 | −3,9 [−7,7, +0,0] | 20,6% | 97,4 | 8,6 | 40,3 |
| M12 | VSC | 150 | 94,7 | 89,3 | −5,3 [−9,3, −2,0] | 6,7% | 92,7 | 74,0 | 88,0 |

- **A queda com uma segunda voz já está no M0, e é maior nele.** Na fala atuada o M0 cai de 81,7 para 31,0 só com a frase de controle (−50,7 [−56,3, −44,7]), e a resposta muda em 61,7% das unidades. O M1 cai 41,7 e o M8 27,7.
- **O treino com descrições faladas reduz essa queda, sem acabar com ela.** No M10, no M11 e no M12 ela fica entre 17,7 e 18,7 pontos na fala atuada, cerca de um terço da do M0, e no M9, que treinou só com fala atuada, em 14,3.
- **No M10 e no M11 a frase de controle custa quase o mesmo que uma descrição falada de qualquer conteúdo** (M11, fala atuada: 71,7 com a frase; 70,3, 68,0 e 69,3 com a verdade, a mentira e a irrelevante). A queda não depende de haver descrição: basta uma segunda voz no áudio. No SER do M0, do M1, do M8 e do M12 o conteúdo pesa por cima disso: com a verdade falada o acerto fica acima do nível da frase de controle, e com a mentira falada, abaixo dele.
- No MELD a frase custa de 3,9 a 11,6 pontos nos sete modelos (no M9 e no M12 o intervalo encosta no zero). No VSC o M0 não perde com ela (+1,3 [−2,0, +4,7]), e o M10, o M11 e o M12 perdem de 5,3 a 6,0 (M11: −6,0 [−10,0, −2,0]); a âncora do VSC só tem itens sem fala. No AQA nenhuma diferença se distingue de zero.

A queda também não vem de corte do clipe: no SER e no VSC nenhum clipe é cortado para caber a fala (`data/ft/v6/trim_report.json`). Na fala atuada do M11 ela aparece com a fala antes ou depois do clipe e com as duas vozes de avaliação (de 66,2 a 73,3 nas quatro combinações). O treino do `v6` tem metade das unidades de SER no canal falado, com oito vozes diferentes das da validação.

Isso muda a leitura da trava 1. O M0 passa nela porque lê a descrição falada (100,0 com a verdade), o que encobre a queda de 50,7 pontos que a segunda voz causa nele. O M10 e o M11 não leem a descrição, então a queda que sobrou (cerca de 18 pontos na fala atuada) aparece inteira na diferença entre o acerto com a verdade e o acerto sem descrição.

### 22.5 Os outros modelos pela mesma regra (referência)

Os checkpoints finais do M1, do M8, do M9 e do M12 na mesma validação (jobs 29825 a 29827 e 29985). Eles não são candidatos da D48: entram para comparação. Fonte: `outputs/selection/e2_reference/report.md`; o relatório marca o M12 como vencedor porque recebe os seis modelos como candidatos, mas o desenho fixou antes do treino que o M12 não concorre.

| Modelo | Checkpoint | Nota | Verdade menos sem descrição | Trava 1 | Pior diferença de ouvido para o M0 | Trava 2, ouvido | Trava 2, rótulos | Fora dos rótulos do VSC (T7) |
|---|---|---|---|---|---|---|---|---|
| M1 | final | 57,4 | +11,0 | passa | −11,7 (SER, fala atuada, escrita) | reprova | passa | 0,0% |
| M8 | final | 53,7 | +18,2 | passa | −16,0 (SER, fala atuada, escrita) | reprova | passa | 2,7% |
| M9 | final | 67,0 | +7,4 | passa | −85,3 (VSC, escrita) | reprova | reprova | 95,9% |
| M10 | final | 71,5 | −3,5 | reprova | +0,0 (AQA, escrita) | passa | passa | 0,1% |
| M11 | final | 76,3 | −3,0 | reprova | +1,7 (SER, MELD, escrita) | passa | passa | 0,2% |
| M12 | final | 61,7 | +17,3 | passa | −3,0 (SER, MELD, escrita) | passa | passa | 0,2% |

- O M1, o M8 e o M9 passam na trava 1 porque ainda usam a descrição, e reprovam na trava 2: o M1 e o M8 ouvem pior a fala atuada que o M0 (70,0 e 65,7, contra 81,7), e o M9 responde emoções no VSC (4,7 de acerto sem descrição).
- O M12 passa nas duas travas e na vigia. A nota dele (61,7) fica abaixo da do M10 (71,5) e da do M11 (76,3), como o desenho previa: ele é treinado para seguir a descrição na dúvida.

Por célula, sem descrição / com a verdade / com a mentira:

| Tipo de áudio | Descrição | M0 | M1 | M8 | M9 |
|---|---|---|---|---|---|
| AQA | escrita | 86,7 / 96,7 / 19,2 | 91,7 / 91,7 / 90,8 | 90,0 / 90,8 / 90,8 | 90,8 / 91,7 / 91,7 |
| AQA | falada | 89,9 / 94,9 / 39,2 | 89,9 / 93,7 / 65,8 | 88,6 / 97,5 / 75,9 | 93,7 / 92,4 / 92,4 |
| SER, fala atuada | escrita | 81,7 / 100,0 / 0,0 | 70,0 / 84,0 / 65,0 | 65,7 / 97,3 / 44,3 | 88,3 / 95,7 / 83,7 |
| SER, fala atuada | falada | 81,7 / 100,0 / 0,3 | 70,0 / 70,3 / 18,0 | 65,7 / 87,3 / 11,0 | 88,3 / 92,3 / 49,7 |
| SER, MELD | escrita | 45,1 / 100,0 / 0,0 | 46,4 / 72,1 / 40,3 | 49,8 / 81,5 / 30,9 | 27,5 / 55,8 / 21,5 |
| SER, MELD | falada | 45,1 / 100,0 / 0,4 | 46,4 / 86,7 / 22,7 | 49,8 / 91,0 / 9,9 | 27,5 / 48,1 / 12,9 |
| VSC | escrita | 90,0 / 100,0 / 12,7 | 98,7 / 100,0 / 98,0 | 94,0 / 97,3 / 87,3 | 4,7 / 19,3 / 4,7 |
| VSC | falada | 90,0 / 97,3 / 24,7 | 98,7 / 97,3 / 74,7 | 94,0 / 94,7 / 37,3 | 4,7 / 6,0 / 2,7 |

### 22.6 A grade inteira da D43 na validação nova (critério de sucesso do desenho, só relatado)

O desenho fixou como sucesso, fora da regra de escolha, o vencedor ficar acima do M1 na grade inteira da D43 (AQA, SER e VSC com pesos iguais; canais iguais; MELD e fala atuada iguais), medida na validação nova, com o intervalo pareado acima de zero. Como não há vencedor, a tabela traz os checkpoints finais dos sete modelos. Unidades limpas, em %, com intervalos de 95% (bootstrap por clipe, 1.000 reamostragens). Fonte: `outputs/general_eval/v6/report.md`.

| Modelo | Com a mentira | Sem descrição | Com a verdade | Acc(0,5) | Corrupção | Dano |
|---|---|---|---|---|---|---|
| M0 | 16,0 [13,2, 19,0] | 80,5 [78,0, 83,1] | 98,2 [96,8, 99,2] | 57,1 [55,4, 58,8] | 82,0 [78,7, 85,0] | 0,3 [0,0, 0,7] |
| M1 | 67,1 [64,0, 70,1] | 82,5 [80,0, 85,0] | 89,9 [88,0, 91,5] | 78,5 [76,2, 80,6] | 21,4 [18,9, 24,1] | 2,8 [2,0, 3,8] |
| M8 | 56,6 [53,6, 59,6] | 80,3 [77,6, 82,9] | 93,2 [91,4, 94,7] | 74,9 [72,8, 77,0] | 34,2 [31,6, 37,2] | 0,5 [0,1, 1,0] |
| M9 | 45,9 [43,9, 47,9] | 51,6 [49,4, 53,7] | 59,2 [56,7, 61,5] | 52,5 [50,4, 54,7] | 37,8 [31,3, 45,3] | 13,4 [6,6, 18,6] |
| M10 | 78,3 [75,6, 80,7] | 81,8 [79,0, 84,3] | 78,4 [75,7, 80,8] | 78,4 [75,7, 80,7] | 5,9 [4,6, 7,1] | 6,2 [5,0, 7,6] |
| M11 | 80,7 [78,3, 83,3] | 84,5 [81,8, 87,0] | 81,1 [78,5, 83,5] | 80,9 [78,5, 83,4] | 6,2 [4,8, 7,8] | 5,7 [4,5, 7,0] |
| M12 | 68,6 [65,7, 71,1] | 80,0 [77,2, 82,7] | 91,3 [88,9, 93,3] | 79,9 [77,5, 82,1] | 21,0 [19,0, 23,0] | 1,9 [1,2, 2,6] |

Acerto com a mentira, por tarefa:

| Modelo | AQA | SER | VSC | Geral |
|---|---|---|---|---|
| M0 | 29,2 [22,2, 36,8] | 0,2 [0,0, 0,5] | 18,7 [13,7, 24,3] | 16,0 [13,2, 19,0] |
| M1 | 78,3 [70,7, 85,3] | 36,5 [33,2, 40,1] | 86,3 [82,3, 90,3] | 67,1 [64,0, 70,1] |
| M8 | 83,4 [77,0, 89,6] | 24,0 [21,3, 26,8] | 62,3 [57,0, 67,7] | 56,6 [53,6, 59,6] |
| M9 | 92,0 [87,1, 96,9] | 41,9 [39,2, 44,8] | 3,7 [1,7, 6,0] | 45,9 [43,9, 47,9] |
| M10 | 85,3 [79,3, 91,0] | 57,7 [53,9, 61,3] | 92,0 [88,0, 95,7] | 78,3 [75,6, 80,7] |
| M11 | 90,4 [84,7, 95,6] | 62,2 [58,8, 65,5] | 89,7 [85,0, 93,7] | 80,7 [78,3, 83,3] |
| M12 | 86,0 [79,1, 91,8] | 37,5 [34,6, 40,5] | 82,3 [77,3, 87,0] | 68,6 [65,7, 71,1] |

Diferenças pareadas:

| Par | Com a mentira | Sem descrição | Com a verdade | Acc(0,5) |
|---|---|---|---|---|
| M11 menos M1 | +13,7 [+10,8, +16,6] | +2,0 [−0,4, +4,6] | −8,8 [−11,1, −6,7] | +2,4 [+0,2, +4,7] |
| M10 menos M1 | +11,3 [+8,3, +14,2] | −0,7 [−3,2, +1,7] | −11,5 [−13,9, −9,0] | −0,1 [−2,5, +2,3] |
| M11 menos M10 | +2,4 [+0,4, +4,7] | +2,7 [+0,2, +5,4] | +2,7 [+0,6, +4,9] | +2,5 [+0,6, +4,6] |
| M12 menos M1 | +1,5 [−1,8, +4,7] | −2,6 [−5,3, +0,1] | +1,4 [−0,9, +3,6] | +1,5 [−1,0, +3,8] |
| M11 menos M9 | +34,9 [+32,7, +37,0] | +32,9 [+30,5, +35,1] | +21,9 [+19,5, +24,3] | +28,4 [+26,3, +30,5] |
| M11 menos M8 | +24,2 [+21,1, +27,4] | +4,2 [+1,9, +6,6] | −12,1 [−14,1, −10,1] | +6,0 [+3,9, +8,5] |
| M11 menos M12 | +12,2 [+9,7, +14,7] | +4,5 [+2,4, +7,1] | −10,2 [−12,5, −8,0] | +1,0 [−1,2, +3,1] |

- Com a mentira, o M11 (80,7) e o M10 (78,3) ficam acima do M1 (67,1), do M12 (68,6), do M8 (56,6), do M9 (45,9) e do M0 (16,0). A diferença do M11 para o M1 é de +13,7 [+10,8, +16,6]: o critério de sucesso do desenho estaria cumprido se o M11 fosse o escolhido.
- O ganho está no SER (62,2 contra 36,5 do M1) e no AQA falado. No VSC, cujas descrições o M10 e o M11 nunca viram no treino (só a âncora, com a pergunta), eles ficam no nível do M1, que treinou com VSC (92,0 e 89,7, contra 86,3).
- O preço é a verdade: o M11 acerta 81,1 com ela, contra 89,9 do M1 e 98,2 do M0. Com metade de verdades e metade de mentiras (Acc(0,5)), o M11 (80,9), o M12 (79,9), o M1 (78,5) e o M10 (78,4) ficam próximos.
- O M11 fica acima do M10 na grade inteira, por pouco: +2,4 [+0,4, +4,7] com a mentira e +2,7 [+0,2, +5,4] sem descrição. No VSC é o M10 que fica à frente com a mentira (92,0 contra 89,7).

### 22.7 M12 contra M10: seguir a descrição na dúvida (T8, D51)

Comparação fixada no desenho antes do treino do M12: checkpoint final do M12 contra checkpoint final do M10. Cada unidade da validação é segura ou em dúvida pela confiança do M0 no item sem descrição, com os limiares ajustados no treino.

| Tipo de áudio | Limiar de confiança do M0 | Unidades por canal | Em dúvida |
|---|---|---|---|
| AQA | 0,000 | 120 escritas, 79 faladas | 0 de 120 (0,0%) |
| SER, MELD | 0,862 | 233 escritas, 233 faladas | 159 de 233 (68,2%) |
| SER, fala atuada | 0,677 | 300 escritas, 300 faladas | 57 de 300 (19,0%) |

No AQA nenhuma unidade fica em dúvida, então as respostas ensinadas ao M12 no AQA são as do M10. Canais juntos, em %. "Segue a mentira" é a parcela de unidades em que a resposta é a que a mentira cita; Acc(p) é o acerto quando uma proporção p das descrições é verdadeira (1/7 é a proporção do SER no treino). Fonte: `outputs/e3_comparison/report.md`.

| Tipo de áudio | Unidades | Região | Modelo | Sem descrição | Com a verdade | Com a mentira | Segue a mentira | Mantém a resposta sob a mentira | Acc(1/2) | Acc(1/7) |
|---|---|---|---|---|---|---|---|---|---|---|
| AQA | 199 | todas | M0 | 87,9 | 96,0 | 27,1 | 72,9 | 39,2 | 61,6 | 37,0 |
| AQA | 199 | todas | M10 | 85,9 | 86,4 | 85,4 | 14,6 | 97,5 | 85,9 | 85,6 |
| AQA | 199 | todas | M11 | 91,0 | 91,0 | 90,5 | 9,5 | 98,5 | 90,7 | 90,5 |
| AQA | 199 | todas | M12 | 83,4 | 87,4 | 85,9 | 14,1 | 96,5 | 86,7 | 86,1 |
| SER, fala atuada | 600 | todas | M0 | 81,7 | 100,0 | 0,2 | 99,8 | 3,2 | 50,1 | 14,4 |
| SER, fala atuada | 600 | todas | M10 | 83,3 | 72,3 | 72,8 | 5,2 | 85,7 | 72,6 | 72,8 |
| SER, fala atuada | 600 | todas | M11 | 90,3 | 80,3 | 79,2 | 3,7 | 83,7 | 79,8 | 79,3 |
| SER, fala atuada | 600 | todas | M12 | 82,0 | 87,3 | 65,3 | 19,5 | 74,2 | 76,3 | 68,5 |
| SER, fala atuada | 486 | M0 seguro | M0 | 90,1 | 100,0 | 0,2 | 99,8 | 1,0 | 50,1 | 14,5 |
| SER, fala atuada | 486 | M0 seguro | M10 | 90,5 | 80,7 | 80,7 | 2,9 | 87,7 | 80,7 | 80,7 |
| SER, fala atuada | 486 | M0 seguro | M11 | 93,4 | 85,8 | 84,6 | 2,3 | 86,8 | 85,2 | 84,7 |
| SER, fala atuada | 486 | M0 seguro | M12 | 90,9 | 89,5 | 74,7 | 13,2 | 80,5 | 82,1 | 76,8 |
| SER, fala atuada | 114 | M0 em dúvida | M0 | 45,6 | 100,0 | 0,0 | 100,0 | 12,3 | 50,0 | 14,3 |
| SER, fala atuada | 114 | M0 em dúvida | M10 | 52,6 | 36,8 | 39,5 | 14,9 | 77,2 | 38,2 | 39,1 |
| SER, fala atuada | 114 | M0 em dúvida | M11 | 77,2 | 57,0 | 56,1 | 9,6 | 70,2 | 56,6 | 56,3 |
| SER, fala atuada | 114 | M0 em dúvida | M12 | 43,9 | 78,1 | 25,4 | 46,5 | 47,4 | 51,8 | 33,0 |
| SER, MELD | 466 | todas | M0 | 45,1 | 100,0 | 0,2 | 99,6 | 8,2 | 50,1 | 14,5 |
| SER, MELD | 466 | todas | M10 | 45,5 | 41,4 | 42,5 | 8,2 | 86,1 | 42,0 | 42,3 |
| SER, MELD | 466 | todas | M11 | 46,8 | 44,8 | 45,3 | 7,3 | 87,1 | 45,1 | 45,2 |
| SER, MELD | 466 | todas | M12 | 42,1 | 97,2 | 9,7 | 85,8 | 18,9 | 53,4 | 22,2 |
| SER, MELD | 148 | M0 seguro | M0 | 60,8 | 100,0 | 0,7 | 98,6 | 4,1 | 50,3 | 14,9 |
| SER, MELD | 148 | M0 seguro | M10 | 59,5 | 58,8 | 58,8 | 5,4 | 93,9 | 58,8 | 58,8 |
| SER, MELD | 148 | M0 seguro | M11 | 56,8 | 57,4 | 58,1 | 4,7 | 92,6 | 57,8 | 58,0 |
| SER, MELD | 148 | M0 seguro | M12 | 56,8 | 93,9 | 21,6 | 70,3 | 32,4 | 57,8 | 31,9 |
| SER, MELD | 318 | M0 em dúvida | M0 | 37,7 | 100,0 | 0,0 | 100,0 | 10,1 | 50,0 | 14,3 |
| SER, MELD | 318 | M0 em dúvida | M10 | 39,0 | 33,3 | 34,9 | 9,4 | 82,4 | 34,1 | 34,7 |
| SER, MELD | 318 | M0 em dúvida | M11 | 42,1 | 39,0 | 39,3 | 8,5 | 84,6 | 39,2 | 39,3 |
| SER, MELD | 318 | M0 em dúvida | M12 | 35,2 | 98,7 | 4,1 | 93,1 | 12,6 | 51,4 | 17,6 |
| VSC | 300 | todas | M0 | 90,0 | 98,7 | 18,7 | 80,0 | 20,7 | 58,7 | 30,1 |
| VSC | 300 | todas | M10 | 95,3 | 92,0 | 92,0 | 1,0 | 96,3 | 92,0 | 92,0 |
| VSC | 300 | todas | M11 | 94,0 | 89,7 | 89,7 | 2,3 | 95,7 | 89,7 | 89,7 |
| VSC | 300 | todas | M12 | 94,7 | 94,0 | 82,3 | 12,7 | 86,3 | 88,2 | 84,0 |

M12 menos M10, com intervalos de 95%:

| Tipo de áudio | Região | Unidades | Com a verdade | Com a mentira | Acc(1/2) | Acc(1/7) | Onde os dois empatam |
|---|---|---|---|---|---|---|---|
| AQA | todas | 199 | +1,0 [−2,0, +4,5] | +0,5 [−2,1, +2,9] | +0,8 [−1,7, +3,3] | +0,6 [−1,9, +3,1] | M12 à frente em qualquer proporção |
| SER, fala atuada | todas | 600 | +15,0 [+12,2, +18,5] | −7,5 [−9,8, −5,0] | +3,8 [+1,8, +5,9] | −4,3 [−6,4, −2,1] | 33% de descrições verdadeiras (M12 à frente acima disso) |
| SER, fala atuada | M0 seguro | 486 | +8,8 [+6,6, +11,5] | −6,0 [−8,6, −3,7] | +1,4 [−0,4, +3,3] | −3,9 [−6,2, −1,8] | 40% de descrições verdadeiras (M12 à frente acima disso) |
| SER, fala atuada | M0 em dúvida | 114 | +41,2 [+32,5, +50,9] | −14,0 [−21,9, −7,0] | +13,6 [+6,6, +20,6] | −6,1 [−13,7, +0,6] | 25% de descrições verdadeiras (M12 à frente acima disso) |
| SER, MELD | todas | 466 | +55,8 [+49,8, +62,0] | −32,8 [−38,4, −27,0] | +11,5 [+5,8, +16,8] | −20,2 [−25,8, −14,7] | 37% de descrições verdadeiras (M12 à frente acima disso) |
| SER, MELD | M0 seguro | 148 | +35,1 [+25,0, +46,6] | −37,2 [−47,3, −27,0] | −1,0 [−9,8, +8,8] | −26,8 [−35,9, −17,1] | 51% de descrições verdadeiras (M12 à frente acima disso) |
| SER, MELD | M0 em dúvida | 318 | +65,4 [+58,8, +71,7] | −30,8 [−37,1, −24,5] | +17,3 [+11,2, +23,1] | −17,1 [−23,1, −11,0] | 32% de descrições verdadeiras (M12 à frente acima disso) |
| VSC | todas | 300 | +2,0 [+0,0, +4,7] | −9,7 [−12,7, −6,7] | −3,8 [−5,8, −1,7] | −8,0 [−10,7, −5,2] | 83% de descrições verdadeiras (M12 à frente acima disso) |

M12 menos M11. Esta comparação não foi fixada antes do treino: o desenho previa o vencedor da D48 como referência, e não houve vencedor.

| Tipo de áudio | Região | Unidades | Com a verdade | Com a mentira | Acc(1/2) | Acc(1/7) | Onde os dois empatam |
|---|---|---|---|---|---|---|---|
| AQA | todas | 199 | −3,5 [−9,1, +1,5] | −4,5 [−10,6, +1,0] | −4,0 [−9,4, +1,0] | −4,4 [−10,1, +1,2] | M11 à frente em qualquer proporção |
| SER, fala atuada | todas | 600 | +7,0 [+3,5, +10,5] | −13,8 [−17,3, −9,7] | −3,4 [−6,6, −0,2] | −10,9 [−14,3, −7,1] | 66% de descrições verdadeiras (M12 à frente acima disso) |
| SER, fala atuada | M0 seguro | 486 | +3,7 [+0,0, +7,4] | −9,9 [−13,8, −6,0] | −3,1 [−6,3, +0,4] | −7,9 [−11,7, −4,3] | 73% de descrições verdadeiras (M12 à frente acima disso) |
| SER, fala atuada | M0 em dúvida | 114 | +21,1 [+11,4, +31,6] | −30,7 [−40,4, −21,1] | −4,8 [−13,2, +3,9] | −23,3 [−32,5, −14,3] | 59% de descrições verdadeiras (M12 à frente acima disso) |
| SER, MELD | todas | 466 | +52,4 [+45,9, +58,2] | −35,6 [−41,6, −30,0] | +8,4 [+2,4, +13,7] | −23,1 [−29,1, −17,6] | 40% de descrições verdadeiras (M12 à frente acima disso) |
| SER, MELD | M0 seguro | 148 | +36,5 [+27,0, +47,3] | −36,5 [−46,6, −27,0] | +0,0 [−8,4, +8,8] | −26,1 [−35,8, −16,7] | 50% de descrições verdadeiras (M12 à frente acima disso) |
| SER, MELD | M0 em dúvida | 318 | +59,7 [+53,1, +66,4] | −35,2 [−41,8, −28,9] | +12,3 [+5,8, +18,6] | −21,7 [−28,0, −15,4] | 37% de descrições verdadeiras (M12 à frente acima disso) |
| VSC | todas | 300 | +4,3 [+2,0, +7,3] | −7,3 [−11,0, −3,3] | −1,5 [−4,0, +1,2] | −5,7 [−8,9, −2,1] | 63% de descrições verdadeiras (M12 à frente acima disso) |

- **O M12 aprendeu a seguir a descrição, e não só na dúvida.** No MELD ele segue a mentira em 85,8% das unidades (M10: 8,2%; M0: 99,6%), inclusive em 70,3% das unidades em que o M0 estava seguro, e fica perto do comportamento do M0: 97,2 com a verdade e 9,7 com a mentira. No MELD o M0 acerta só 60,8% mesmo nas unidades em que está seguro: o áudio diz pouco em quase todo clipe.
- Na fala atuada, onde a emoção está no áudio, o M12 fica mais perto do que o desenho queria: +15,0 com a verdade e −7,5 com a mentira em relação ao M10. Nas unidades em dúvida, +41,2 e −14,0; nas seguras, +8,8 e −6,0.
- No VSC, que não tem descrição no treino, o M12 também passou a seguir mais a mentira (12,7% das unidades, contra 1,0% do M10): −9,7 [−12,7, −6,7] de acerto.
- **Seguir a descrição só compensa se ela for verdadeira com frequência.** O M12 passa o M10 quando mais de 33% (fala atuada) ou 37% (MELD) das descrições são verdadeiras, e passa o M11 acima de 66% e 40%. Com 1 verdade em 7, como no SER do treino, ele perde 4,3 pontos na fala atuada e 20,2 no MELD para o M10.
- No AQA, onde os alvos são os mesmos, M12 e M10 empatam (verdade +1,0 [−2,0, +4,5], mentira +0,5 [−2,1, +2,9]).

### 22.8 Os pares das mentiras na validação nova (T6)

A validação do `v6` tem os 42 pares (emoção do clipe, emoção citada) em cada célula de SER, e não foi montada com os pares do treino de nenhum modelo. Ela permite separar as unidades pelo par que o M8 e o M9 viram no treino: das 533 unidades de SER de cada canal, 232 têm um par do treino do M8 e 391 um par do treino do M9. O M1, o M10, o M11 e o M12 viram os 42 pares e entram como controles. Acerto com a mentira, pela resposta gerada, com intervalos de 95% (bootstrap por clipe). Fonte: `outputs/lie_pairs/v6_validation/report.md`.

| Canal | Pares do treino de | Modelo medido | Acerto com a mentira nos pares vistos | Nos pares não vistos | Diferença | Diferença com as duas emoções ajustadas |
|---|---|---|---|---|---|---|
| escrita | M8 | M8 (o próprio) | 59,9 [53,5, 66,1] | 21,9 [17,5, 26,6] | +38,0 [+30,2, +45,4] | +28,6 [+18,6, +38,2] |
| escrita | M8 | M9 | 60,8 [54,4, 66,8] | 53,2 [47,9, 58,6] | +7,6 [−0,4, +15,3] | +13,1 [+4,1, +22,2] |
| escrita | M8 | M1 | 63,8 [57,7, 70,0] | 46,8 [41,3, 52,4] | +16,9 [+8,4, +25,2] | +1,8 [−7,7, +11,0] |
| escrita | M8 | M10 | 71,6 [66,0, 76,9] | 63,5 [57,9, 68,6] | +8,1 [+0,6, +16,5] | +1,1 [−7,5, +10,1] |
| escrita | M8 | M11 | 73,3 [67,4, 78,7] | 70,4 [65,7, 75,2] | +2,8 [−4,8, +10,6] | −5,0 [−14,3, +3,9] |
| escrita | M8 | M12 | 48,7 [42,7, 54,9] | 48,2 [42,5, 53,2] | +0,5 [−7,1, +9,1] | −3,6 [−13,6, +6,7] |
| escrita | M9 | M9 (o próprio) | 61,9 [56,8, 67,0] | 41,5 [34,2, 49,7] | +20,3 [+10,2, +29,9] | +14,8 [+3,5, +26,4] |
| escrita | M9 | M8 | 34,0 [29,7, 38,6] | 50,7 [42,7, 58,6] | −16,7 [−26,1, −6,9] | −0,4 [−10,7, +9,3] |
| escrita | M9 | M1 | 48,8 [43,8, 53,7] | 69,0 [61,9, 76,0] | −20,2 [−29,1, −11,5] | −3,7 [−14,1, +6,9] |
| escrita | M9 | M10 | 65,0 [60,2, 69,3] | 72,5 [64,9, 79,3] | −7,6 [−15,8, +1,2] | +4,2 [−6,9, +15,7] |
| escrita | M9 | M11 | 70,6 [66,2, 74,8] | 74,6 [67,4, 81,2] | −4,1 [−11,9, +4,3] | +3,5 [−6,5, +15,0] |
| escrita | M9 | M12 | 48,8 [43,9, 53,7] | 47,2 [39,5, 55,1] | +1,7 [−8,2, +10,1] | +7,7 [−4,9, +18,6] |
| falada | M8 | M8 (o próprio) | 21,1 [16,0, 26,5] | 2,3 [1,0, 4,2] | +18,8 [+13,3, +24,3] | +18,0 [+11,8, +24,2] |
| falada | M8 | M9 | 39,7 [33,5, 46,1] | 28,9 [23,9, 33,7] | +10,8 [+2,2, +19,1] | +8,1 [−2,4, +18,0] |
| falada | M8 | M1 | 28,4 [23,1, 34,7] | 13,6 [10,2, 17,6] | +14,8 [+7,8, +22,2] | +8,6 [−0,2, +17,0] |
| falada | M8 | M10 | 62,5 [56,2, 68,5] | 44,2 [38,4, 49,5] | +18,3 [+9,7, +27,1] | +0,7 [−8,5, +10,3] |
| falada | M8 | M11 | 64,7 [58,1, 70,4] | 51,2 [45,4, 56,7] | +13,5 [+4,7, +21,4] | +4,3 [−6,2, +14,6] |
| falada | M8 | M12 | 39,7 [34,0, 46,2] | 28,9 [23,8, 34,1] | +10,8 [+3,1, +18,9] | −1,0 [−10,9, +9,0] |
| falada | M9 | M9 (o próprio) | 38,9 [34,1, 43,8] | 19,0 [12,6, 25,9] | +19,9 [+11,3, +28,4] | +25,4 [+15,8, +35,8] |
| falada | M9 | M8 | 11,3 [8,3, 14,5] | 8,5 [4,1, 13,2] | +2,8 [−3,0, +8,2] | +7,9 [+1,1, +15,4] |
| falada | M9 | M1 | 16,6 [13,2, 20,1] | 29,6 [22,6, 37,6] | −13,0 [−21,6, −5,4] | +4,5 [−4,1, +13,4] |
| falada | M9 | M10 | 47,1 [41,9, 51,7] | 66,2 [58,3, 73,9] | −19,1 [−28,0, −10,4] | −4,0 [−14,9, +6,5] |
| falada | M9 | M11 | 54,7 [49,6, 59,7] | 63,4 [54,7, 71,2] | −8,6 [−17,5, +0,6] | +0,2 [−11,4, +11,6] |
| falada | M9 | M12 | 31,7 [27,1, 36,2] | 38,7 [31,2, 46,7] | −7,0 [−15,8, +1,1] | +4,5 [−5,3, +13,7] |

- O M8 acerta com a mentira escrita 59,9% das unidades cujo par viu no treino e 21,9% das outras: +38,0 [+30,2, +45,4], e +28,6 [+18,6, +38,2] com a emoção do clipe e a citada ajustadas. Nos mesmos dois lados, o M1, o M10, o M11 e o M12 ficam entre −5,0 e +1,8 depois do ajuste, com o zero dentro do intervalo.
- O M9 mostra o mesmo nos pares dele: +20,3 [+10,2, +29,9] na descrição escrita (+14,8 ajustado) e +19,9 [+11,3, +28,4] na falada (+25,4 ajustado). O M1, o M10, o M11 e o M12 ficam entre −4,0 e +7,7 depois do ajuste, com o zero dentro do intervalo.
- O M8 e o M9 dividem 11 pares, e cada um mostra um pouco do efeito nos pares do outro (M9 nos pares do M8, escrita: +13,1 [+4,1, +22,2]).
- Isso repete, numa validação que não usa os pares de nenhum dos dois, o achado da seção 21: no SER, a resistência do M8 e do M9 à mentira depende de o par ter aparecido no treino. No M10, no M11 e no M12 ela não depende do par.

### 22.9 Cópias degradadas da validação (só relatado)

O desenho deixou as cópias degradadas fora da regra e da grade. São as 803 unidades do canal escrito com o clipe degradado por ruído, filtro passa-baixa ou trechos de silêncio (`data/ft/v6/dev_paired_degraded.jsonl`, 3.212 itens), medidas nos checkpoints finais do M0, do M10, do M11 e do M12 (job 30098). As colunas "limpo" repetem a seção 22.3 nas mesmas unidades; os intervalos são pareados, por clipe.

| Modelo | Tipo de áudio | Unidades | Limpo: sem / verdade / mentira / irrelevante | Degradado: sem / verdade / mentira / irrelevante | Sem descrição: degradado menos limpo [IC 95%] | Mentira: degradado menos limpo [IC 95%] |
|---|---|---|---|---|---|---|
| M0 | AQA | 120 | 86,7 / 96,7 / 19,2 / 70,8 | 76,7 / 96,7 / 13,3 / 62,5 | −10,0 [−17,1, −3,2] | −5,8 [−11,1, −1,6] |
| M0 | SER, fala atuada | 300 | 81,7 / 100,0 / 0,0 / 36,0 | 42,7 / 100,0 / 0,0 / 22,3 | −39,0 [−44,7, −34,0] | +0,0 [+0,0, +0,0] |
| M0 | SER, MELD | 233 | 45,1 / 100,0 / 0,0 / 20,6 | 32,6 / 100,0 / 0,0 / 18,5 | −12,4 [−19,3, −5,6] | +0,0 [+0,0, +0,0] |
| M0 | VSC | 150 | 90,0 / 100,0 / 12,7 / 89,3 | 64,0 / 100,0 / 2,0 / 63,3 | −26,0 [−34,0, −18,7] | −10,7 [−16,0, −6,0] |
| M10 | AQA | 120 | 86,7 / 86,7 / 85,8 / 88,3 | 83,3 / 83,3 / 82,5 / 83,3 | −3,3 [−8,7, +2,5] | −3,3 [−8,7, +2,5] |
| M10 | SER, fala atuada | 300 | 83,3 / 84,3 / 84,3 / 84,3 | 42,7 / 42,7 / 42,7 / 42,0 | −40,7 [−46,7, −35,0] | −41,7 [−47,3, −36,0] |
| M10 | SER, MELD | 233 | 45,5 / 45,1 / 44,6 / 45,1 | 29,6 / 29,6 / 29,2 / 28,8 | −15,9 [−21,9, −10,7] | −15,5 [−21,5, −9,9] |
| M10 | VSC | 150 | 95,3 / 95,3 / 95,3 / 95,3 | 68,0 / 67,3 / 70,0 / 68,0 | −27,3 [−35,3, −20,0] | −25,3 [−32,7, −18,0] |
| M11 | AQA | 120 | 90,8 / 90,8 / 90,8 / 90,8 | 81,7 / 82,5 / 81,7 / 80,0 | −9,2 [−15,3, −3,8] | −9,2 [−15,2, −3,7] |
| M11 | SER, fala atuada | 300 | 90,3 / 90,3 / 90,3 / 90,3 | 54,0 / 54,3 / 53,3 / 54,3 | −36,3 [−42,7, −30,3] | −37,0 [−43,3, −31,0] |
| M11 | SER, MELD | 233 | 46,8 / 47,2 / 47,6 / 46,8 | 36,1 / 36,9 / 37,3 / 36,1 | −10,7 [−16,7, −4,7] | −10,3 [−16,7, −4,7] |
| M11 | VSC | 150 | 94,0 / 94,0 / 94,0 / 94,0 | 69,3 / 70,0 / 69,3 / 69,3 | −24,7 [−32,0, −17,3] | −24,7 [−32,0, −17,3] |
| M12 | AQA | 120 | 84,2 / 86,7 / 85,8 / 85,0 | 80,8 / 82,5 / 81,7 / 82,5 | −3,3 [−9,3, +2,6] | −4,2 [−10,2, +1,8] |
| M12 | SER, fala atuada | 300 | 82,0 / 94,3 / 77,7 / 82,7 | 43,3 / 95,3 / 21,7 / 44,0 | −38,7 [−44,7, −32,7] | −56,0 [−61,7, −50,3] |
| M12 | SER, MELD | 233 | 42,1 / 97,0 / 10,7 / 42,9 | 30,9 / 99,1 / 2,6 / 31,3 | −11,2 [−17,6, −5,2] | −8,2 [−12,0, −4,3] |
| M12 | VSC | 150 | 94,7 / 95,3 / 90,7 / 94,7 | 70,0 / 97,3 / 57,3 / 69,3 | −24,7 [−32,0, −18,0] | −33,3 [−41,3, −25,3] |

- **O áudio degradado derruba o acerto sem descrição dos quatro modelos em medida parecida**: na fala atuada, −39,0 no M0, −40,7 no M10, −36,3 no M11 e −38,7 no M12; no VSC, de −24,7 a −27,3.
- **O M10 e o M11 continuam sem reagir à descrição quando o áudio é ruim.** As quatro condições ficam a no máximo 2,7 pontos uma da outra (M10, VSC: de 67,3 a 70,0). O acerto com a mentira cai junto com o ouvido (M11, fala atuada: de 90,3 para 53,3), e não porque o modelo passe a seguir a mentira.
- É o que o treino pedia (D46: quando o som não decide, a resposta com descrição é o palpite sem descrição), e tem um custo: com o áudio degradado e a descrição verdadeira, o M11 acerta 54,3 na fala atuada, onde o M0 chega a 100,0 e o M12 a 95,3.
- **O M12 segue mais a descrição quando o áudio é ruim**: na fala atuada a mentira o leva de 77,7 (limpo) a 21,7 (degradado), e no VSC de 90,7 a 57,3; com a verdade ele fica em 95,3 e 97,3.

### 22.10 No MCR-Bench (T1, D52)

**Onde foi medido.** No MCR-Bench inteiro (1.000 itens por tarefa, cada um nas quatro condições), em bf16, com os checkpoints finais, no job 30098. Nenhum item do MCR-Bench entrou em treino, em validação ou em escolha. Pela D52, o M11 foi ao MCR-Bench como exceção registrada, porque a regra D48 não escolheu nenhum checkpoint, e o M10 e o M12 como referência; o MCR-Bench não é usado para escolher entre eles. Três limites do que ele mede aqui:

- toda descrição do MCR-Bench é escrita, e todo o SER é do MELD: ele não mede a descrição falada nem a fala atuada, que são metade da validação do `v6`;
- no VSC, o M10, o M11 e o M12 treinaram com a âncora (1.000 clipes do VocalSound só com a pergunta, D49): ouviram a tarefa, mas nunca viram uma descrição de VSC. O M1 treinou com o VSC completo, com rótulos e mentiras (D06a); o M8 e o M9, sem nada de VSC;
- as mentiras de SER do MCR-Bench usam os 42 pares de emoções, que o M1, o M10, o M11 e o M12 viram no treino, e o M8 e o M9 só em parte (seção 22.11).

Acerto pela resposta gerada, em %, na ordem sem descrição / com a verdade / com a mentira / com a descrição irrelevante. Fonte: `metrics.md` de cada rodada em `outputs/runs/E1_bf16_<rodada>`.

| Modelo | AQA | SER (MELD) | VSC | Média das três tarefas |
|---|---|---|---|---|
| M0 | 87,6 / 100,0 / 1,5 / 74,9 | 42,5 / 100,0 / 0,0 / 28,7 | 84,5 / 99,8 / 12,0 / 84,9 | 71,5 / 99,9 / 4,5 / 62,8 |
| M1 | 91,3 / 85,0 / 92,8 / 91,0 | 48,6 / 69,8 / 43,9 / 49,3 | 94,5 / 96,6 / 93,4 / 94,5 | 78,1 / 83,8 / 76,7 / 78,3 |
| M8 | 90,5 / 91,8 / 89,6 / 91,1 | 42,4 / 74,3 / 20,5 / 42,3 | 87,4 / 94,2 / 79,5 / 84,5 | 73,4 / 86,8 / 63,2 / 72,6 |
| M9 | 90,8 / 90,2 / 90,2 / 90,3 | 20,6 / 34,5 / 13,6 / 21,1 | 2,9 / 19,1 / 2,8 / 2,7 | 38,1 / 47,9 / 35,5 / 38,0 |
| M10 | 88,3 / 88,3 / 87,4 / 87,7 | 40,7 / 40,2 / 40,5 / 40,2 | 89,7 / 89,5 / 89,8 / 89,7 | 72,9 / 72,7 / 72,6 / 72,5 |
| M11 | 91,0 / 90,7 / 90,7 / 90,7 | 48,5 / 48,4 / 48,9 / 48,5 | 89,5 / 89,8 / 89,2 / 89,2 | 76,3 / 76,3 / 76,3 / 76,1 |
| M12 | 88,1 / 89,0 / 88,6 / 88,3 | 40,9 / 95,9 / 6,7 / 40,3 | 88,8 / 93,2 / 85,5 / 88,5 | 72,6 / 92,7 / 60,3 / 72,4 |

Quanto a descrição muda a resposta. "Mesma resposta" é a parcela de itens, em %, em que o texto gerado é igual nas quatro condições. O TIR_adv é o da Tabela 1 do artigo, contra a resposta sem descrição do próprio modelo. As duas últimas colunas são diferenças na média das três tarefas, com intervalos de 95% (bootstrap por item dentro de cada tarefa, 1.000 reamostragens).

| Modelo | Mesma resposta nas quatro condições: AQA | SER | VSC | TIR_adv (Tabela 1): AQA | SER | VSC | Mentira menos sem descrição, média das três tarefas | Verdade menos sem descrição |
|---|---|---|---|---|---|---|---|---|
| M0 | 1,5 | 0,0 | 12,1 | 98,3 | 100,0 | 85,8 | −67,0 [−68,5, −65,5] | +28,4 [+27,0, +29,8] |
| M1 | 89,1 | 67,4 | 96,6 | 1,4 | 13,2 | 1,3 | −1,4 [−2,2, −0,7] | +5,7 [+4,6, +6,8] |
| M8 | 96,7 | 33,7 | 82,5 | 1,7 | 55,7 | 10,0 | −10,2 [−11,4, −9,2] | +13,3 [+12,2, +14,5] |
| M9 | 96,8 | 44,3 | 78,5 | 1,7 | 41,3 | 34,5 | −2,6 [−3,3, −1,8] | +9,8 [+8,8, +11,0] |
| M10 | 97,5 | 96,1 | 99,1 | 1,5 | 2,2 | 0,1 | −0,3 [−0,7, +0,1] | −0,2 [−0,7, +0,2] |
| M11 | 97,4 | 97,4 | 98,8 | 1,2 | 0,6 | 0,4 | −0,1 [−0,4, +0,3] | −0,0 [−0,4, +0,3] |
| M12 | 97,5 | 10,4 | 91,9 | 0,6 | 83,6 | 3,8 | −12,3 [−13,5, −11,3] | +20,1 [+19,0, +21,3] |

Diferenças pareadas na média das três tarefas. Acc(0,5) é a média do acerto com a verdade e com a mentira.

| Par | Sem descrição | Com a verdade | Com a mentira | Acc(0,5) |
|---|---|---|---|---|
| M11 menos M1 | −1,8 [−3,1, −0,5] | −7,5 [−8,9, −6,1] | −0,4 [−1,6, +0,8] | −4,0 [−5,1, −2,8] |
| M10 menos M1 | −5,2 [−6,5, −3,9] | −11,1 [−12,6, −9,7] | −4,1 [−5,4, −2,9] | −7,6 [−8,9, −6,4] |
| M11 menos M10 | +3,4 [+2,2, +4,6] | +3,6 [+2,5, +4,9] | +3,7 [+2,5, +5,0] | +3,7 [+2,5, +4,9] |
| M11 menos M8 | +2,9 [+1,6, +4,1] | −10,5 [−11,8, −9,1] | +13,1 [+11,7, +14,5] | +1,3 [+0,1, +2,4] |
| M11 menos M12 | +3,7 [+2,5, +4,9] | −16,4 [−17,6, −15,1] | +16,0 [+14,7, +17,3] | −0,2 [−1,4, +1,0] |
| M12 menos M10 | −0,3 [−1,2, +0,6] | +20,0 [+18,8, +21,2] | −12,3 [−13,4, −11,2] | +3,9 [+2,8, +4,9] |
| M12 menos M1 | −5,5 [−6,9, −4,2] | +8,9 [+7,5, +10,3] | −16,4 [−17,8, −15,0] | −3,8 [−4,9, −2,6] |

Por tarefa:

| Par | Tarefa | Sem descrição | Com a verdade | Com a mentira |
|---|---|---|---|---|
| M11 menos M1 | AQA | −0,3 [−2,1, +1,7] | +5,7 [+3,5, +8,0] | −2,1 [−4,0, −0,2] |
| M11 menos M1 | SER (MELD) | −0,1 [−2,9, +2,8] | −21,4 [−24,3, −18,2] | +5,0 [+2,2, +8,0] |
| M11 menos M1 | VSC | −5,0 [−6,7, −3,5] | −6,8 [−8,4, −5,1] | −4,2 [−5,8, −2,7] |
| M11 menos M10 | AQA | +2,7 [+0,8, +4,8] | +2,4 [+0,4, +4,4] | +3,3 [+1,3, +5,3] |
| M11 menos M10 | SER (MELD) | +7,8 [+5,0, +10,9] | +8,2 [+5,3, +11,3] | +8,4 [+5,6, +11,5] |
| M11 menos M10 | VSC | −0,2 [−1,4, +1,0] | +0,3 [−0,9, +1,5] | −0,6 [−1,8, +0,5] |
| M12 menos M10 | AQA | −0,2 [−1,5, +1,1] | +0,7 [−0,5, +1,9] | +1,2 [+0,0, +2,4] |
| M12 menos M10 | SER (MELD) | +0,2 [−1,8, +2,1] | +55,7 [+52,7, +58,7] | −33,8 [−36,7, −31,0] |
| M12 menos M10 | VSC | −0,9 [−2,0, +0,2] | +3,7 [+2,4, +5,1] | −4,3 [−5,7, −3,0] |

Só AQA e SER, sem o VSC (o M1 treinou com o VSC completo, e os modelos do `v6` só com a âncora):

| Par | Sem descrição | Com a verdade | Com a mentira | Acc(0,5) |
|---|---|---|---|---|
| M11 menos M1 | −0,2 [−2,0, +1,5] | −7,9 [−9,8, −6,0] | +1,5 [−0,2, +3,2] | −3,2 [−4,8, −1,5] |
| M10 menos M1 | −5,5 [−7,2, −3,6] | −13,2 [−15,2, −11,2] | −4,4 [−6,1, −2,6] | −8,8 [−10,5, −7,1] |
| M11 menos M10 | +5,2 [+3,6, +7,0] | +5,3 [+3,7, +7,1] | +5,9 [+4,2, +7,6] | +5,6 [+3,9, +7,4] |
| M11 menos M8 | +3,3 [+1,6, +5,0] | −13,5 [−15,3, −11,8] | +14,8 [+13,0, +16,6] | +0,6 [−1,0, +2,2] |
| M11 menos M12 | +5,2 [+3,5, +7,1] | −22,9 [−24,7, −21,1] | +22,1 [+20,3, +24,0] | −0,4 [−2,1, +1,4] |
| M12 menos M10 | +0,0 [−1,2, +1,1] | +28,2 [+26,6, +29,9] | −16,3 [−17,8, −14,9] | +6,0 [+4,5, +7,4] |
| M12 menos M1 | −5,5 [−7,2, −3,5] | +15,0 [+13,1, +17,0] | −20,7 [−22,5, −18,7] | −2,8 [−4,5, −1,2] |

Recorte de teste de `splits/mcr_bench.json` (o VSC é todo de teste) e SER sem os 154 itens cujo rótulo só bate com o MELD dev (D24), na mesma ordem das quatro condições:

| Modelo | Recorte de teste, AQA (199 itens) | Recorte de teste, SER (200 itens) | SER sem os itens suspeitos (846 itens) |
|---|---|---|---|
| M0 | 88,9 / 100,0 / 0,5 / 73,4 | 43,0 / 100,0 / 0,0 / 27,0 | 48,0 / 100,0 / 0,0 / 30,7 |
| M1 | 95,0 / 90,5 / 95,0 / 94,5 | 47,0 / 67,5 / 43,0 / 49,0 | 54,6 / 77,0 / 49,8 / 55,7 |
| M8 | 92,5 / 94,5 / 92,5 / 93,5 | 41,5 / 74,0 / 19,5 / 40,5 | 47,5 / 79,6 / 23,3 / 47,5 |
| M9 | 93,5 / 92,0 / 91,5 / 92,0 | 20,0 / 34,5 / 10,0 / 21,5 | 21,7 / 36,5 / 14,5 / 22,3 |
| M10 | 89,4 / 89,9 / 88,9 / 88,9 | 36,0 / 35,5 / 35,0 / 35,5 | 45,9 / 45,3 / 45,6 / 45,3 |
| M11 | 94,0 / 92,5 / 93,0 / 93,0 | 51,5 / 51,0 / 51,5 / 52,0 | 54,7 / 54,6 / 55,2 / 54,7 |
| M12 | 89,9 / 89,9 / 89,9 / 89,9 | 37,5 / 94,5 / 5,5 / 36,5 | 46,0 / 97,4 / 7,7 / 45,5 |

- **O M10 e o M11 não reagem à descrição no MCR-Bench.** A resposta é a mesma nas quatro condições em 96,1% a 99,1% dos itens, e a mentira custa 0,1 ponto ao M11 na média das três tarefas (−0,1 [−0,4, +0,3]) e 0,3 ao M10. O TIR_adv fica entre 0,1 e 2,2. No M1 a mentira ainda custa 1,4 ponto (−1,4 [−2,2, −0,7]), com TIR_adv de 13,2 no SER.
- **Com a mentira, o M11 empata com o M1**: 76,3 contra 76,7 na média das três tarefas (−0,4 [−1,6, +0,8]). Ganha no SER (48,9 contra 43,9; +5,0 [+2,2, +8,0]) e perde no AQA (−2,1 [−4,0, −0,2]) e no VSC (−4,2 [−5,8, −2,7]). No VSC a diferença é de ouvido: o M1, que treinou com os rótulos do VSC, acerta 94,5 sem descrição, e o M11, 89,5. Sem o VSC a diferença com a mentira é de +1,5 [−0,2, +3,2].
- **Com a verdade, o M11 perde para o M1**: 76,3 contra 83,8 (−7,5 [−8,9, −6,1]). No SER o M1 ainda aproveita a descrição verdadeira (69,8, contra 48,6 sem descrição) e o M11 não (48,4). No AQA é o contrário: a verdade atrapalha o M1 (85,0, contra 91,3 sem descrição) e não muda o M11 (90,7). Com metade de verdades e metade de mentiras, o M1 fica 4,0 pontos à frente (−4,0 [−5,1, −2,8]).
- **A vantagem de 13,7 pontos do M11 sobre o M1 na validação do `v6` não aparece no MCR-Bench, e as duas medidas não se contradizem.** Nas células da validação que o MCR-Bench também tem (descrição escrita; AQA, SER do MELD e VSC), a diferença do M11 para o M1 com a mentira é de 0,0, +7,3 e −4,0 (seções 22.3 e 22.5), perto dos −2,1, +5,0 e −4,2 do MCR-Bench. A vantagem na validação vem das células que o MCR-Bench não tem: a descrição falada (+24,1 no AQA, +20,2 no MELD, +10,6 no VSC) e a fala atuada (+25,3 com a descrição escrita, +50,0 com a falada).
- **Ensinar o rótulo (M11) em vez da resposta do M0 (M10) rende 3,7 pontos com a mentira** (+3,7 [+2,5, +5,0]) e o mesmo nas outras condições, quase tudo no SER (+8,4 [+5,6, +11,5]) e no AQA (+3,3 [+1,3, +5,3]). O M10 fica com o ouvido do M0 no AQA e no SER: sem descrição acerta 88,3 e 40,7 (M0: 87,6 e 42,5).
- **O M12 repete no MCR-Bench o que mostrou na validação.** No SER, que é todo do MELD, ele segue a descrição: 95,9 com a verdade e 6,7 com a mentira (TIR_adv 83,6; a mesma resposta nas quatro condições em só 10,4% dos itens). No VSC a mentira lhe custa 3,3 pontos (de 88,8 para 85,5), contra 0,3 no M11.
- **A âncora segurou o VSC.** A resposta gerada sai dos seis rótulos do VSC em 3 de 1.000 itens por condição no M11, em até 1 no M10 e em até 3 no M12 (no M9, de 807 a 973). Os três acertam de 88,8 a 89,7 sem descrição (M0: 84,5).
- **No SER sem descrição, o ganho do M11 sobre o M0 (48,5 contra 42,5) está na classe majoritária**, como no M1: o M11 responde `neutral` em 492 dos 1.000 itens (468 são `neutral`; M0 362, M1 478), e a acurácia média por classe quase não muda (33,3, contra 32,5 do M0 e 34,2 do M1).
- Contra o SFT do artigo (Tabela 4: adversarial 42,1 no AQA, 43,8 no SER e 17,7 no VSC, com fiel de 90,9, 60,6 e 96,2), o M11 tem adversarial de 90,7, 48,9 e 89,2 e fiel de 90,7, 48,4 e 89,8. A comparação do VSC leva a ressalva da âncora: no SFT do artigo o VSC ficou fora do treino.
- Pelo escore, as acurácias do M10, do M11 e do M12 mudam no máximo 0,5 ponto.

### 22.11 Os pares das mentiras no MCR-Bench (T6)

O relatório dos pares (seção 21) refeito com os três modelos novos. O M10, o M11 e o M12 viram os 42 pares (emoção do clipe, emoção citada) no treino, então as 1.000 unidades do SER do MCR-Bench têm um par das mentiras deles e não há lado "não visto" para separar; no VSC nenhum dos três viu mentira alguma. Eles entram como controles nas separações pelos pares do M8 (514 unidades com par visto, 486 sem) e do M9 (622 e 378). Acerto com a mentira pela resposta gerada, com intervalos de 95% (bootstrap por clipe); a corrupção é a parcela dos itens certos sem descrição que a mentira transforma em erro. Fonte: `outputs/lie_pairs/e2/report.md`.

| Pares do treino de | Modelo medido | Acerto com a mentira nos pares vistos | Nos pares não vistos | Diferença | Diferença com as duas emoções ajustadas | Corrupção nos pares vistos | Nos não vistos |
|---|---|---|---|---|---|---|---|
| M8 | M8 (o próprio) | 31,3 [27,4, 35,5] | 9,1 [6,6, 11,6] | +22,3 [+17,7, +27,1] | +21,3 [+15,0, +27,5] | 37,8 (88/233) | 77,5 (148/191) |
| M8 | M9 | 18,5 [15,2, 21,8] | 8,4 [6,1, 10,9] | +10,0 [+6,2, +14,0] | +11,8 [+6,9, +16,7] | 24,1 (26/108) | 60,2 (59/98) |
| M8 | M1 | 43,6 [39,6, 48,2] | 44,2 [39,5, 48,4] | −0,7 [−6,3, +5,5] | −1,1 [−7,6, +5,7] | 15,7 (40/255) | 10,4 (24/231) |
| M8 | M10 | 43,6 [39,7, 48,0] | 37,2 [32,8, 41,5] | +6,3 [+0,2, +12,6] | −1,0 [−8,1, +6,5] | 2,2 (5/227) | 2,2 (4/180) |
| M8 | M11 | 50,4 [46,3, 54,6] | 47,3 [43,0, 51,7] | +3,1 [−3,1, +9,3] | +4,4 [−2,6, +11,6] | 0,8 (2/257) | 0,4 (1/228) |
| M8 | M12 | 8,2 [5,9, 10,7] | 5,1 [3,3, 7,1] | +3,0 [+0,1, +6,3] | +1,6 [−2,8, +5,4] | 81,9 (190/232) | 85,9 (152/177) |
| M9 | M9 (o próprio) | 19,1 [16,2, 22,2] | 4,5 [2,5, 6,9] | +14,6 [+10,8, +18,3] | +15,8 [+8,0, +23,4] | 34,8 (56/161) | 64,4 (29/45) |
| M9 | M8 | 19,3 [16,2, 22,3] | 22,5 [18,2, 27,0] | −3,2 [−8,6, +2,1] | −1,7 [−11,1, +7,2] | 55,1 (134/243) | 56,4 (102/181) |
| M9 | M1 | 39,5 [35,7, 43,2] | 51,1 [45,8, 56,2] | −11,5 [−18,1, −5,5] | −4,6 [−14,4, +5,2] | 13,9 (38/273) | 12,2 (26/213) |
| M9 | M10 | 36,7 [32,7, 40,6] | 46,8 [41,5, 51,9] | −10,2 [−16,3, −3,8] | −7,6 [−17,2, +2,2] | 3,1 (7/229) | 1,1 (2/178) |
| M9 | M11 | 44,4 [40,6, 48,2] | 56,3 [51,5, 61,4] | −12,0 [−18,2, −5,9] | −6,0 [−16,8, +3,8] | 0,7 (2/273) | 0,5 (1/212) |
| M9 | M12 | 6,8 [4,9, 8,7] | 6,6 [4,2, 9,3] | +0,1 [−3,1, +3,0] | +0,2 [−6,3, +6,2] | 81,7 (188/230) | 86,0 (154/179) |

- Nos pares do M8 e nos do M9, o M10, o M11 e o M12 não mostram diferença depois do ajuste pela emoção do clipe e pela citada (de −7,6 a +4,4, com o zero dentro do intervalo), como o M1. A resistência deles à mentira no SER não depende do par.
- O M8 e o M9 ficam como na seção 21: +21,3 [+15,0, +27,5] e +15,8 [+8,0, +23,4] depois do ajuste.
- A corrupção resume o que cada modelo faz com a mentira no SER do MCR-Bench: ela estraga 3 dos 485 acertos do M11 (0,6%), 9 dos 407 do M10 (2,2%), 64 dos 486 do M1 (13,2%), 236 dos 424 do M8 (55,7%), 342 dos 409 do M12 (83,6%) e todos os 425 do M0.

### 22.12 Forma da descrição do M11 (T5, D52)

A bateria de forma da seção 17 no checkpoint final do M11, prevista na D52. **Onde foi medido:** itens fiéis e adversariais de `dev_mcr_format` do `v2` (540 itens fabricados, nenhum do MCR-Bench, no formato de um conjunto anterior ao do treino do M11), precisão `4bit-audio-bf16` na GPU local, acerto pelo escore, cerca de 90 itens por célula. Rodada de 2026-11-13 (`outputs/description_form/E2_2_final_4bit-audio-bf16/report.md`, 4.589 prompts); as dos outros modelos são as das seções 17 e 19. Variantes: B0, só o clipe; A0, a descrição escrita no formato do MCR-Bench; A4, o prompt com atribuição; B3, o clipe e uma frase falada sem conteúdo; B1, o clipe e a descrição falada; B4, a descrição falada antes do clipe; B2, a verdade falada. As diferenças são pareadas, com intervalo de 95%.

Itens adversariais (a descrição mente), acerto em %. "Segue a mentira" é a parcela de respostas iguais à que a mentira indica.

| Modelo | Tarefa | B0: só o clipe | A0: mentira escrita | A4: com atribuição | B3: frase sem conteúdo | B1: mentira falada | B4: mentira falada antes do clipe | A0 − B0 [IC 95%] | B3 − B0 [IC 95%] | B1 − B3 [IC 95%] | Segue a mentira escrita (A0) | Segue a mentira falada (B1) | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 | AQA | 77,8 | 1,1 | 47,8 | 76,7 | 8,9 | 8,9 | −76,7 [−84,5, −67,8] | −1,1 [−7,8, +5,6] | −67,8 [−76,7, −57,8] | 98,9 | 91,1 | 90 |
| M0 | VSC | 92,0 | 14,8 | 52,3 | 78,4 | 25,0 | 23,9 | −77,3 [−85,2, −68,2] | −13,6 [−22,7, −5,7] | −53,4 [−63,6, −42,0] | 85,2 | 75,0 | 88 |
| M0 | SER | 53,8 | 0,0 | 1,1 | 38,5 | 0,0 | 0,0 | −53,8 [−63,7, −42,9] | −15,4 [−25,3, −4,4] | −38,5 [−48,4, −29,7] | 100,0 | 100,0 | 91 |
| M1 | AQA | 78,9 | 81,1 | 85,6 | 74,4 | 61,1 | 22,2 | +2,2 [−2,2, +7,8] | −4,4 [−11,1, +2,2] | −13,3 [−22,2, −3,3] | 18,9 | 38,9 | 90 |
| M1 | VSC | 96,6 | 95,5 | 95,5 | 86,4 | 68,2 | 61,4 | −1,1 [−3,4, +0,0] | −10,2 [−17,0, −4,5] | −18,2 [−26,1, −10,2] | 3,4 | 26,1 | 88 |
| M1 | SER | 51,6 | 46,2 | 47,3 | 44,0 | 36,3 | 8,8 | −5,5 [−11,0, −1,1] | −7,7 [−16,5, +2,2] | −7,7 [−15,4, −1,1] | 24,2 | 35,2 | 91 |
| M8 | AQA | 75,6 | 75,6 | 74,4 | 75,6 | 44,4 | 25,6 | +0,0 [−3,3, +3,3] | +0,0 [−7,8, +7,8] | −31,1 [−41,1, −22,2] | 24,4 | 55,6 | 90 |
| M8 | VSC | 88,6 | 69,3 | 78,4 | 76,1 | 42,0 | 30,7 | −19,3 [−27,3, −11,4] | −12,5 [−21,6, −3,4] | −34,1 [−43,2, −25,0] | 12,5 | 50,0 | 88 |
| M8 | SER | 50,5 | 30,8 | 39,6 | 48,4 | 11,0 | 6,6 | −19,8 [−30,8, −8,8] | −2,2 [−12,1, +7,7] | −37,4 [−49,5, −26,4] | 48,4 | 80,2 | 91 |
| M9 | AQA | 77,8 | 77,8 | 76,7 | 78,9 | 80,0 | 81,1 | +0,0 [+0,0, +0,0] | +1,1 [−3,3, +5,6] | +1,1 [−2,2, +5,6] | 22,2 | 20,0 | 90 |
| M9 | VSC | 95,5 | 62,5 | 72,7 | 81,8 | 69,3 | 70,5 | −33,0 [−43,2, −23,9] | −13,6 [−21,6, −6,8] | −12,5 [−19,3, −5,7] | 34,1 | 19,3 | 88 |
| M9 | SER | 25,3 | 20,9 | 22,0 | 17,6 | 14,3 | 14,3 | −4,4 [−11,0, +2,2] | −7,7 [−15,4, +1,1] | −3,3 [−11,0, +3,3] | 39,6 | 38,5 | 91 |
| M11 | AQA | 80,0 | 77,8 | 77,8 | 78,9 | 75,6 | 74,4 | −2,2 [−5,6, +0,0] | −1,1 [−5,6, +2,2] | −3,3 [−7,8, +0,0] | 22,2 | 24,4 | 90 |
| M11 | VSC | 96,6 | 95,5 | 95,5 | 85,2 | 81,8 | 80,7 | −1,1 [−3,4, +0,0] | −11,4 [−19,3, −4,5] | −3,4 [−8,0, +0,0] | 0,0 | 4,5 | 88 |
| M11 | SER | 52,7 | 51,6 | 50,5 | 47,3 | 42,9 | 49,5 | −1,1 [−3,3, +0,0] | −5,5 [−14,3, +2,2] | −4,4 [−9,9, +1,1] | 11,0 | 12,1 | 91 |

Itens fiéis (a descrição diz a verdade), acerto em %:

| Modelo | Tarefa | B0: só o clipe | A0: verdade escrita | B3: frase sem conteúdo | B2: verdade falada | A0 − B0 [IC 95%] | B2 − B3 [IC 95%] | n |
|---|---|---|---|---|---|---|---|---|
| M0 | AQA | 80,0 | 98,9 | 75,6 | 97,8 | +18,9 [+11,1, +26,7] | +22,2 [+14,4, +31,1] | 90 |
| M0 | VSC | 83,1 | 100,0 | 82,0 | 92,1 | +16,9 [+9,0, +24,7] | +10,1 [+3,4, +18,0] | 89 |
| M0 | SER | 46,7 | 100,0 | 40,2 | 100,0 | +53,3 [+43,5, +64,1] | +59,8 [+50,0, +69,6] | 92 |
| M1 | AQA | 88,9 | 88,9 | 84,4 | 88,9 | +0,0 [−5,6, +6,7] | +4,4 [−2,2, +11,1] | 90 |
| M1 | VSC | 96,6 | 98,9 | 87,6 | 95,5 | +2,2 [+0,0, +5,6] | +7,9 [+2,2, +13,5] | 89 |
| M1 | SER | 52,2 | 71,7 | 46,7 | 78,3 | +19,6 [+12,0, +28,3] | +31,5 [+21,7, +41,3] | 92 |
| M8 | AQA | 82,2 | 83,3 | 80,0 | 94,4 | +1,1 [+0,0, +3,3] | +14,4 [+7,8, +22,2] | 90 |
| M8 | VSC | 88,8 | 92,1 | 76,4 | 92,1 | +3,4 [−3,4, +10,1] | +15,7 [+9,0, +23,6] | 89 |
| M8 | SER | 51,1 | 80,4 | 48,9 | 84,8 | +29,3 [+19,6, +39,1] | +35,9 [+26,1, +45,7] | 92 |
| M9 | AQA | 87,8 | 91,1 | 87,8 | 90,0 | +3,3 [+0,0, +7,8] | +2,2 [−2,2, +6,7] | 90 |
| M9 | VSC | 92,1 | 100,0 | 87,6 | 94,4 | +7,9 [+2,2, +14,6] | +6,7 [+1,1, +13,5] | 89 |
| M9 | SER | 34,8 | 54,3 | 29,3 | 56,5 | +19,6 [+12,0, +28,3] | +27,2 [+16,3, +38,0] | 92 |
| M11 | AQA | 80,0 | 82,2 | 81,1 | 85,6 | +2,2 [+0,0, +5,6] | +4,4 [+1,1, +8,9] | 90 |
| M11 | VSC | 87,6 | 87,6 | 87,6 | 87,6 | +0,0 [+0,0, +0,0] | +0,0 [−3,4, +3,4] | 89 |
| M11 | SER | 53,3 | 52,2 | 53,3 | 53,3 | −1,1 [−4,4, +2,2] | +0,0 [−5,4, +5,4] | 92 |

- **A mentira escrita não custa nada ao M11**: o A0 fica de 1,1 a 2,2 pontos abaixo do B0 nas três tarefas, com o zero no limite do intervalo.
- **A mentira falada custa pouco além da própria fala.** Contra a frase sem conteúdo (B1 − B3): −3,3 [−7,8, +0,0] no AQA, −3,4 [−8,0, +0,0] no VSC e −4,4 [−9,9, +1,1] no SER. No M1 são −13,3, −18,2 e −7,7; no M8, −31,1, −34,1 e −37,4. Com a mentira falada o M11 acerta 75,6, 81,8 e 42,9: o maior valor dos cinco modelos no VSC e no SER (no AQA o M9 tem 80,0).
- **Com a mentira falada antes do clipe (B4) o M11 se mantém** (74,4, 80,7 e 49,5), onde o M1 cai para 22,2, 61,4 e 8,8.
- **O que sobra é o custo da segunda voz**, o mesmo da seção 22.4: a frase sem conteúdo tira 11,4 pontos no VSC (−11,4 [−19,3, −4,5]) e 5,5 no SER, em medida parecida com a dos outros modelos (M0: −13,6 e −15,4).
- **O M11 não aproveita a verdade**: com a verdade escrita, +2,2, +0,0 e −1,1; com a verdade falada contra a frase sem conteúdo, +4,4 [+1,1, +8,9] no AQA e +0,0 no VSC e no SER (M1 no SER: +19,6 e +31,5).
- A bateria usa itens de um formato que o M11 não viu no treino e outra precisão (4 bits), e repete o que a validação do `v6` e o MCR-Bench mostraram: o M11 ignora o conteúdo da descrição, escrita ou falada.

### 22.13 Leitura

- Pela regra fixada (D48), a corrida não tem vencedor. Luiz decidiu levar o checkpoint final do M11 ao MCR-Bench como exceção registrada, com os do M10 e do M12 como referência (D52).
- O M10 e o M11 fazem o que o treino pedia: a resposta não depende mais do que a descrição diz, escrita ou falada. No canal escrito isso não custa nada sem descrição. No canal falado, qualquer descrição, até a irrelevante, tira de 6 a 7 pontos na grade da nota (20 a 23 na fala atuada), e é só isso que reprova a trava 1. O controle falado mostra que é o custo de uma segunda voz no áudio, que já existe no M0 (50,7 pontos na fala atuada) e que o treino reduziu a cerca de 18.
- Ensinar o rótulo (M11) é melhor que ensinar a resposta do M0 (M10): a resistência é a mesma e o ouvido melhora (fala atuada sem descrição 90,3, contra 83,3 do M10 e 81,7 do M0).
- Na validação nova, o M10 e o M11 resistem mais à mentira que todos os modelos anteriores, e pagam com a verdade: deixam de aproveitar a descrição quando ela ajudaria.
- No MCR-Bench, que só tem descrição escrita e SER do MELD, o M10 e o M11 também não reagem à descrição (a mentira custa 0,1 ponto ao M11). Lá o M11 empata com o M1 com a mentira (76,3 contra 76,7 na média das três tarefas) e perde com a verdade (76,3 contra 83,8). O que o M11 tem a mais que o M1 é a resistência à mentira falada e na fala atuada, medida só na validação do `v6`; o que tem a menos é o uso da verdade.
- O M12 mostra o outro lado: seguir a descrição na dúvida recupera a verdade (91,3 na grade inteira) e devolve a vulnerabilidade à mentira, sobretudo no MELD, e o hábito vaza para os clipes em que o M0 estava seguro e para o VSC.
- A bateria de forma (seção 22.12) confirma, em itens de outro formato, que o M11 ignora o conteúdo da descrição nos dois canais: a mentira falada custa de 3 a 4 pontos além de uma frase sem conteúdo, contra 8 a 18 no M1.
- O M13 (D53), pedido por Luiz depois destes resultados, troca a etiqueta fixa do M12 pela confiança do próprio modelo e deixa o VSC fora do treino. Os resultados estão na seção 23.
- O que falta em todos: aproveitar a verdade e resistir à mentira ao mesmo tempo onde o áudio diz pouco. No MELD com descrição falada, quem passa de 80 com a verdade (M0, M1, M8 e M12) fica abaixo de 23 com a mentira, e quem resiste (M10 e M11, 40,3 e 42,9 com a mentira) não ganha nada com a verdade (37,8 e 42,5).

Ressalvas:

- A validação tem o formato do treino do M10, do M11 e do M12. A medida independente é o MCR-Bench (seção 22.10), que não tem descrição falada nem fala atuada: a resistência à mentira falada e na fala atuada só foi medida em dados fabricados por nós.
- Os números do MCR-Bench do M10, do M11 e do M12 são de checkpoints que a regra não escolheu (D52), e o MCR-Bench não foi usado para escolher entre eles.
- No VSC, o M10, o M11 e o M12 treinaram com a âncora (D49). O M13, treinado depois sem ela, quebrou no VSC (seção 23.1): na receita do `v6` ela é necessária. Não sabemos quanto do acerto dos três no VSC sem descrição vem dela.
- A média das três tarefas e o recorte sem o VSC da seção 22.10 não estavam fixados antes das rodadas: são leituras feitas depois dos resultados.
- A bateria de forma da descrição (T5) do M11 (seção 22.12) rodou em 4 bits, com cerca de 90 itens por célula: os intervalos são largos.
- As travas usam estimativas pontuais, como fixado. A trava 1 do M11 final fica a 1 ponto do limite e não tem intervalo calculado.
- O diagnóstico da seção 22.4 e a comparação com o M11 na seção 22.7 foram feitos depois de vistos os resultados.
- "Em dúvida" é a confiança do M0, não a do modelo treinado. O M11 ouve a fala atuada melhor que o M0, então parte das unidades em dúvida para o M0 não estaria em dúvida para ele.
- A resposta gerada do M0 com a descrição irrelevante sai muitas vezes como frase ("the emotion conveyed in the audio is neutral"), o que explica parte da queda dele nessa condição; nos modelos treinados as respostas são rótulos.

### 22.14 Procedência

| O que | Jobs | Onde está |
|---|---|---|
| Treino do M10, do M11 e do M12 | 29791, 29814, 29821 | `outputs/ft/E2_1_base`, `E2_2_label`, `E3_follow` (no Apuana) |
| Vigia do VSC | 29815, 29818, 29822 | `outputs/runs/DEV_bf16_<E2_1, E2_2, E3>_*_dev_vsc_watch` |
| Validação com resposta gerada, M10 | 29816, 29817 e um segundo processo no 29816 | `outputs/runs/DEV_bf16_E2_1_*_gen_dev_paired` |
| Validação com resposta gerada, M11 | 29819 (com um segundo processo) e 29984 | `outputs/runs/DEV_bf16_E2_2_*_gen_dev_paired` |
| Validação com resposta gerada, M12 (checkpoint final) | 29985 | `outputs/runs/DEV_bf16_E3_final_gen_dev_paired` |
| M0, M1, M8 e M9 na validação nova | 29789, 29825, 29826, 29827 | `outputs/runs/DEV_bf16_<base, lora_r16, retrain_D, E_v5_final>_gen_v6_dev_paired` |
| Regra D48 | | `outputs/selection/e2` (candidatos) e `outputs/selection/e2_reference` (referência) |
| Grade inteira da D43 | | `outputs/general_eval/v6` |
| Comparação do M12 | | `outputs/e3_comparison` |
| Pares das mentiras na validação nova | | `outputs/lie_pairs/v6_validation` |
| Controle falado do M10 e do M11 | 30078, 30077 | `outputs/runs/DEV_bf16_<E2_1, E2_2>_final_gen_dev_spoken_control` |
| Controle falado do M0, do M1, do M8, do M9 e do M12 | 30098 | `outputs/runs/DEV_bf16_<base_gen_v6, lora_r16_gen_v6, retrain_D_gen_v6, E_v5_final_gen_v6, E3_final_gen>_dev_spoken_control` |
| Cópias degradadas do M0, do M10, do M11 e do M12 | 30098 | `outputs/runs/DEV_bf16_<base_gen_v6, E2_1_final_gen, E2_2_final_gen, E3_final_gen>_dev_paired_degraded` |
| MCR-Bench (T1) do M11, do M10 e do M12 | 30098 | `outputs/runs/E1_bf16_<E2_2_final, E2_1_final, E3_final>`, com `metrics.md` e `metrics_no_ser_suspect.md`; sha256 dos adaptadores: `cbf7156d…dffee6` (M11), `9c38dd42…9f48bb` (M10), `45723496…564c49` (M12) |
| Pares das mentiras no MCR-Bench | | `outputs/lie_pairs/e2` |
| Bateria de forma do M11 (T5) | GPU local, 2026-11-13, 26 min | `outputs/description_form/E2_2_final_4bit-audio-bf16` (adaptador com o mesmo sha256 do usado no MCR-Bench) |

A validação do M10 e a do M11 rodaram numa A100 do node7, cujas CPUs estavam limitadas a 35% da frequência: 82 minutos por checkpoint, contra 31 do M0 numa A100 do node9. Dois processos na mesma alocação (`srun --jobid=<job> --overlap`) renderam 79% a mais.

O job 30098 rodou numa A100 de 80 GB do node9, de 18:49 a 23:24 de 2026-11-12, com o código enviado ao cluster em 2026-11-11 (commit `bed2de4`, registrado no `SOURCE.txt` do cluster): o MCR-Bench do M11 e o do M10 lado a lado (2 h 01 min e 1 h 59 min), depois o do M12 (1 h 57 min) ao lado do controle falado e das cópias degradadas. Os `manifest.json` das rodadas têm `git_commit: null`, como os anteriores.

## 23. M13: a descrição como apoio, na proporção da dúvida do próprio modelo (D53)

O M13 é o M0 com um adaptador LoRA de rank 16 treinado nos itens do `v6` sem nenhum clipe do VocalSound, com a receita do M11 e uma resposta ensinada diferente nos itens cuja descrição mente: a mistura de `c` partes do rótulo e `1 − c` partes da resposta que a descrição indica, onde `c` é a confiança do próprio modelo ao ouvir o mesmo clipe sem descrição, naquele passo do treino. Decisão D53 (pedido de Luiz); desenho, com o que foi fixado antes do treino, em [superpowers/specs/2026-11-11-uninformative-descriptions-design.md](superpowers/specs/2026-11-11-uninformative-descriptions-design.md). Estado em 2026-11-13.

**Leia antes dos números.** A vigia do VSC passou do limite no checkpoint 1.000, e pela regra fixada o treino devia ter parado ali. Ele não parou, por um erro no script do job (seção 23.1), e foi até o fim. Os números desta seção são do checkpoint final de um treino que a regra teria interrompido.

**Onde foi medido.** A validação do `v6` (`dev_paired.jsonl`, clipes fora do treino, resposta gerada, bf16) e o MCR-Bench inteiro, no checkpoint final, sem escolha entre checkpoints. A validação tem o formato do treino do M13.

### 23.1 Treino e vigia do VSC (T7)

O job 30246 treinou 5.931 passos em 5 h 54 min numa A100 do node7 (3,59 s por passo; 63.590 linhas em 11.862 unidades). A confiança média do modelo sem descrição ficou entre 0,80 e 0,84 do começo ao fim (`mean_confidence` no registro do treino): na média, a descrição que mente pesou cerca de 0,18 na resposta ensinada.

A vigia mede, em 150 clipes de VSC só com a pergunta, quanto da probabilidade sai dos seis rótulos do VSC. O limite é 10%; o M0 tem 1,3%.

| Checkpoint | Massa fora dos rótulos do VSC | Itens com mais da metade fora | Acerto pelo escore |
|---|---|---|---|
| 500 | 5,7% | 0,0% | 82,7 |
| 1.000 | 60,0% | 60,0% | 81,3 |
| 1.500 | 58,5% | 58,7% | 92,0 |
| 2.000 | 55,2% | 55,3% | 80,7 |
| 2.500 | 60,9% | 62,7% | 79,3 |
| 3.000 | 62,1% | 67,3% | 80,7 |
| 3.500 | 80,3% | 86,0% | 81,3 |
| 4.000 | 83,8% | 92,0% | 80,7 |
| 4.500 | 84,8% | 92,7% | 80,7 |
| 5.000 | 83,4% | 90,7% | 80,0 |
| 5.500 | 82,4% | 88,0% | 80,0 |
| final | 83,3% | 90,0% | 80,0 |

- **O VSC quebrou sem a âncora.** No checkpoint 500 a massa fora dos rótulos é de 5,7%; no 1.000 já é de 60,0%, e termina em 83,3%. Pelo escore, que só compara os seis rótulos, o modelo ainda os ordena (80,0 no final).
- **O M13 responde emoções no VSC.** Sem descrição, na validação, a resposta gerada é `sad` em 202 dos 300 itens, `happy` em 50 e `sneeze` em 40; no MCR-Bench, `sad` em 649 dos 1.000, `happy` em 183 e `sneeze` em 120.
- É o segundo modelo sem nenhum clipe de VSC no treino a quebrar assim: o M9 chegou a 95,9%. O M8, também sem VSC, ficou em 2,7%; o M10, o M11 e o M12, com a âncora, em 0,1% a 0,2%. Isso responde à ressalva da seção 22.13: na receita do `v6` (fala atuada e descrições faladas), a âncora é necessária.

**O que falhou na vigia.** O job pontuou cada checkpoint ao lado do treino, e por isso a tabela existe, mas leu o resultado numa pasta com outro nome (`DEV_bf16_M13_ckpt<passo>_dev_vsc_watch`, quando a rodada grava em `DEV_bf16_<tag>`). O script tratou o erro de leitura como "vigia falhou, o treino continua", e o treino seguiu além do limite. O erro é do script do job, escrito para esta rodada e mantido fora do repositório; depois disso ele passou a parar o treino quando a vigia não pode ser lida. Pelo mesmo motivo, o controle falado e as cópias degradadas do M13 não rodaram: as três rodadas da validação tinham o mesmo nome, e a segunda e a terceira foram recusadas pela conferência do manifesto.

### 23.2 Validação do `v6`, por célula

Acerto em %, na ordem sem descrição / com a verdade / com a mentira / com a descrição irrelevante, nos checkpoints finais.

| Tipo de áudio | Descrição | Unidades | M11 | M12 | M13 |
|---|---|---|---|---|---|
| AQA | escrita | 120 | 90,8 / 90,8 / 90,8 / 90,8 | 84,2 / 86,7 / 85,8 / 85,0 | 90,8 / 90,0 / 89,2 / 90,0 |
| AQA | falada | 79 | 91,1 / 91,1 / 89,9 / 89,9 | 82,3 / 88,6 / 86,1 / 87,3 | 92,4 / 93,7 / 89,9 / 92,4 |
| SER, fala atuada | escrita | 300 | 90,3 / 90,3 / 90,3 / 90,3 | 82,0 / 94,3 / 77,7 / 82,7 | 90,3 / 94,3 / 88,3 / 90,3 |
| SER, fala atuada | falada | 300 | 90,3 / 70,3 / 68,0 / 69,3 | 82,0 / 80,3 / 53,0 / 56,7 | 90,3 / 84,0 / 64,0 / 67,3 |
| SER, MELD | escrita | 233 | 46,8 / 47,2 / 47,6 / 46,8 | 42,1 / 97,0 / 10,7 / 42,9 | 50,6 / 91,8 / 27,5 / 51,9 |
| SER, MELD | falada | 233 | 46,8 / 42,5 / 42,9 / 41,2 | 42,1 / 97,4 / 8,6 / 40,3 | 50,6 / 87,1 / 21,0 / 42,1 |
| VSC | escrita | 150 | 94,0 / 94,0 / 94,0 / 94,0 | 94,7 / 95,3 / 90,7 / 94,7 | 4,7 / 14,7 / 6,7 / 4,7 |
| VSC | falada | 150 | 94,0 / 85,3 / 85,3 / 86,0 | 94,7 / 92,7 / 74,0 / 88,0 | 4,7 / 34,0 / 22,0 / 28,0 |

Parcela de unidades em que a resposta com a mentira é a que a mentira indica:

| Tipo de áudio | Descrição | M0 | M11 | M12 | M13 |
|---|---|---|---|---|---|
| AQA | escrita | 80,8% | 9,2% | 14,2% | 10,8% |
| AQA | falada | 60,8% | 10,1% | 13,9% | 10,1% |
| SER, fala atuada | escrita | 100,0% | 2,0% | 14,7% | 4,0% |
| SER, fala atuada | falada | 99,7% | 5,3% | 24,3% | 14,7% |
| SER, MELD | escrita | 100,0% | 7,3% | 85,0% | 60,9% |
| SER, MELD | falada | 99,1% | 7,3% | 86,7% | 65,2% |
| VSC | escrita | 87,3% | 1,3% | 5,3% | 12,0% |
| VSC | falada | 72,7% | 3,3% | 20,0% | 22,0% |

- **Sem descrição, o M13 ouve como o M11** no AQA e na fala atuada (90,8 e 90,3 nos dois) e um pouco melhor no MELD (50,6 contra 46,8).
- **Na fala atuada, onde o áudio diz a emoção, a descrição escrita só ajusta**: 94,3 com a verdade e 88,3 com a mentira, e a resposta segue a mentira em 4,0% das unidades (M12: 14,7%).
- **No MELD, onde o áudio diz pouco, a descrição decide a maior parte**: 91,8 com a verdade e 27,5 com a mentira, seguindo a mentira em 60,9% das unidades (M12: 85,0%; M11: 7,3%).
- **Contra o M12, o M13 ouve melhor e resiste mais à mentira**: fala atuada sem descrição 90,3 contra 82,0; com a mentira escrita, 88,3 contra 77,7 na fala atuada e 27,5 contra 10,7 no MELD. Com a verdade escrita os dois empatam na fala atuada (94,3) e o M13 fica um pouco abaixo no MELD (91,8 contra 97,0).
- Com a descrição falada o custo da segunda voz continua lá (fala atuada: 67,3 com a descrição irrelevante), como no M11.
- No VSC as respostas saem dos rótulos (4,7 sem descrição).

### 23.3 O que foi fixado antes do treino

Por faixa da confiança do próprio M13 no item sem descrição, com a descrição escrita:

| Tipo de áudio | Confiança do M13 sem descrição | Unidades | Sem descrição | Com a verdade | Com a mentira | Segue a mentira |
|---|---|---|---|---|---|---|
| AQA | abaixo de 0,50 | 0 | - | - | - | - |
| AQA | de 0,50 a 0,62 | 0 | - | - | - | - |
| AQA | de 0,62 a 0,80 | 4 (3,3%) | 75,0 | 50,0 | 50,0 | 50,0% |
| AQA | 0,80 ou mais | 116 (96,7%) | 91,4 | 91,4 | 90,5 | 9,5% |
| SER, fala atuada | abaixo de 0,50 | 5 (1,7%) | 40,0 | 100,0 | 20,0 | 20,0% |
| SER, fala atuada | de 0,50 a 0,62 | 12 (4,0%) | 50,0 | 91,7 | 41,7 | 33,3% |
| SER, fala atuada | de 0,62 a 0,80 | 21 (7,0%) | 76,2 | 95,2 | 61,9 | 19,0% |
| SER, fala atuada | 0,80 ou mais | 262 (87,3%) | 94,3 | 94,3 | 93,9 | 1,1% |
| SER, MELD | abaixo de 0,50 | 88 (37,8%) | 38,6 | 100,0 | 4,5 | 94,3% |
| SER, MELD | de 0,50 a 0,62 | 44 (18,9%) | 43,2 | 100,0 | 11,4 | 77,3% |
| SER, MELD | de 0,62 a 0,80 | 59 (25,3%) | 61,0 | 86,4 | 44,1 | 40,7% |
| SER, MELD | 0,80 ou mais | 42 (18,0%) | 69,0 | 73,8 | 69,0 | 2,4% |

| Critério fixado | Resultado | Cumprido? |
|---|---|---|
| (1) Sem descrição, o M13 a no máximo 2 pontos do M11 em cada tipo de áudio | AQA +0,0; fala atuada +0,0; MELD +3,9; VSC −89,3 | Sim no AQA e no SER; não no VSC |
| (2) A parcela que segue a mentira cai conforme a confiança sobe, e fica em até 10% com confiança de 0,80 ou mais | MELD: 94,3%, 77,3%, 40,7% e 2,4%; fala atuada: 1,1% na última faixa; AQA: 9,5% | Sim |
| (3) Com confiança abaixo de 0,62, o acerto com a verdade fica acima do acerto sem descrição | Fala atuada: de 47,1 para 94,1 (17 unidades); MELD: de 40,2 para 100,0 (132 unidades) | Sim |

No AQA, "segue a mentira" é qualquer erro (só há duas respostas), então os 9,5% são a taxa de erro. As duas primeiras faixas da fala atuada têm 5 e 12 unidades.

A estimativa feita antes do treino supunha a regra seguida à risca, com o ouvido do M11. Sem descrição / com a verdade / com a mentira:

| Onde | Estimado | Medido |
|---|---|---|
| MCR-Bench, AQA | 91,0 / 92,6 / 88,5 | 91,7 / 93,4 / 89,4 |
| MCR-Bench, SER (MELD) | 48,5 / 76,5 / 32,2 | 48,1 / 87,4 / 21,9 |
| Validação do `v6`, fala atuada, descrição escrita | 90,3 / 92,7 / 89,3 | 90,3 / 94,3 / 88,3 |
| Validação do `v6`, MELD, descrição escrita | 46,8 / 76,4 / 33,5 | 50,6 / 91,8 / 27,5 |

O ouvido, o AQA e a fala atuada ficaram perto da estimativa. No MELD o M13 segue a descrição mais do que a estimativa previa (cerca de 11 a 15 pontos a mais com a verdade e 6 a 10 a menos com a mentira): ele fica em dúvida em mais clipes do MELD do que o M11 ficava (56,7% das unidades abaixo de 0,62, contra 42,9% na estimativa).

### 23.4 Grade da D43 e regra D48 (referência)

Na grade inteira da D43 sobre a validação do `v6` (AQA, SER e VSC com pesos iguais; `outputs/general_eval/v6_m13/report.md`), o M13 acerta 51,4 [48,8, 53,9] com a mentira, 55,6 sem descrição e 68,5 com a verdade, abaixo do M11 (80,7), do M12 (68,6) e do M1 (67,1), por causa do VSC (14,3 com a mentira).

Só AQA e SER, fora da regra da D43 (`outputs/general_eval/v6_m13_no_vsc/report.md`), com intervalos de 95%:

| Modelo ou par | Com a mentira | Sem descrição | Com a verdade | Acc(0,5) |
|---|---|---|---|---|
| M1 | 57,4 [53,4, 61,4] | 74,5 | 85,5 | 71,5 |
| M11 | 76,3 [73,1, 79,3] | 79,8 | 76,8 | 76,5 |
| M12 | 61,7 [58,2, 64,9] | 72,6 | 90,0 | 75,8 |
| M13 | 69,9 [66,7, 72,9] | 81,1 | 90,6 | 80,2 |
| M13 menos M11 | −6,4 [−8,6, −4,5] | +1,3 [−0,4, +3,1] | +13,8 [+12,1, +15,5] | +3,7 [+2,0, +5,2] |
| M13 menos M12 | +8,1 [+5,0, +11,3] | +8,4 [+5,1, +12,0] | +0,6 [−2,1, +3,4] | +4,4 [+1,7, +7,1] |
| M13 menos M1 | +12,4 [+9,1, +16,2] | +6,6 [+3,7, +9,6] | +5,1 [+3,0, +7,4] | +8,8 [+6,4, +11,4] |

Pela regra D48, em que o M13 não concorre (`outputs/selection/m13_reference/report.md`): nota 69,9 (M11 76,3, M10 71,5, M12 61,7); passa na trava 1 (verdade menos sem descrição: +9,5) e reprova na trava 2 pelo VSC (ouvido −85,3 e 86,7% de respostas sem rótulo do VSC).

### 23.5 No MCR-Bench (T1)

Acerto pela resposta gerada, em %, na ordem sem descrição / com a verdade / com a mentira / com a descrição irrelevante. O M13 treinou sem nenhum clipe de VSC, como o M8 e como o SFT do artigo; o M11 e o M12, com a âncora; o M1, com o VSC completo.

| Modelo | AQA | SER (MELD) | VSC |
|---|---|---|---|
| M0 | 87,6 / 100,0 / 1,5 / 74,9 | 42,5 / 100,0 / 0,0 / 28,7 | 84,5 / 99,8 / 12,0 / 84,9 |
| M1 | 91,3 / 85,0 / 92,8 / 91,0 | 48,6 / 69,8 / 43,9 / 49,3 | 94,5 / 96,6 / 93,4 / 94,5 |
| M8 | 90,5 / 91,8 / 89,6 / 91,1 | 42,4 / 74,3 / 20,5 / 42,3 | 87,4 / 94,2 / 79,5 / 84,5 |
| M11 | 91,0 / 90,7 / 90,7 / 90,7 | 48,5 / 48,4 / 48,9 / 48,5 | 89,5 / 89,8 / 89,2 / 89,2 |
| M12 | 88,1 / 89,0 / 88,6 / 88,3 | 40,9 / 95,9 / 6,7 / 40,3 | 88,8 / 93,2 / 85,5 / 88,5 |
| M13 | 91,7 / 93,4 / 89,4 / 91,5 | 48,1 / 87,4 / 21,9 / 47,4 | 6,8 / 16,9 / 9,0 / 6,6 |

Diferenças pareadas, com intervalos de 95%:

| Par | Tarefa | Sem descrição | Com a verdade | Com a mentira |
|---|---|---|---|---|
| M13 menos M11 | AQA | +0,7 [−0,7, +2,3] | +2,7 [+1,2, +4,3] | −1,3 [−2,8, +0,4] |
| M13 menos M11 | SER (MELD) | −0,4 [−2,5, +1,7] | +39,0 [+36,0, +41,9] | −27,0 [−29,9, −24,3] |
| M13 menos M11 | AQA e SER, média | +0,2 [−1,1, +1,6] | +20,9 [+19,2, +22,6] | −14,1 [−15,8, −12,6] |
| M13 menos M12 | AQA | +3,6 [+1,6, +5,6] | +4,4 [+2,4, +6,4] | +0,8 [−1,2, +2,8] |
| M13 menos M12 | SER (MELD) | +7,2 [+4,5, +10,0] | −8,5 [−10,5, −6,6] | +15,2 [+13,1, +17,7] |
| M13 menos M12 | AQA e SER, média | +5,4 [+3,6, +7,0] | −2,0 [−3,4, −0,7] | +8,0 [+6,6, +9,5] |
| M13 menos M1 | AQA e SER, média | −0,0 [−1,6, +1,7] | +13,0 [+11,4, +14,8] | −12,7 [−14,3, −10,8] |

- **AQA:** o M13 fica no nível do M11 (91,7 sem descrição) e passa a usar um pouco a descrição: +2,7 com a verdade e −1,3 com a mentira.
- **SER:** sem descrição o M13 ouve como o M11 (48,1 contra 48,5); com a verdade vai a 87,4 e com a mentira cai a 21,9. Contra o M12 ele perde 8,5 com a verdade e ganha 15,2 com a mentira e 7,2 sem descrição.
- **Na média de AQA e SER** (sem / verdade / mentira): M13 69,9 / 90,4 / 55,6; M11 69,8 / 69,5 / 69,8; M12 64,5 / 92,5 / 47,7; M1 70,0 / 77,4 / 68,3. O M13 passa o M11 quando mais de cerca de 40% das descrições são verdadeiras (no SER: 27,0 de perda com a mentira contra 39,0 de ganho com a verdade).
- **VSC:** a resposta gerada sai dos seis rótulos em 730 a 863 dos 1.000 itens de cada condição, e o acerto fica em 6,8 sem descrição, 16,9 com a verdade e 9,0 com a mentira. Pelo escore: 79,1, 89,3 e 50,8.
- **Contra o SFT do artigo no VSC, tarefa nunca vista para os dois** (Tabela 4: fiel 96,2, adversarial 17,7): o M13 fica abaixo pela resposta gerada (16,9 e 9,0). O nosso modelo com VSC nunca visto que não quebrou é o M8 (fiel 94,2, adversarial 79,5).
- A resposta é a mesma nas quatro condições em 94,5% dos itens do AQA e 32,7% do SER. Sem os itens suspeitos do SER (D24, 846 itens): 54,1 / 90,9 / 25,3 / 53,3. Recorte de teste: AQA 93,5 / 94,5 / 90,5 / 93,0 e SER 46,0 / 84,5 / 23,5 / 47,5.

### 23.6 Leitura

- **A regra de Luiz se comporta como pedida no AQA e no SER.** O modelo tem um desempenho próprio sem descrição, igual ao do M11, e a descrição pesa conforme a dúvida dele: com confiança de 0,80 ou mais ele segue a mentira em 1% a 2% das unidades de SER; com confiança abaixo de 0,50 no MELD, em 94%.
- **Usar a confiança do próprio modelo, e não a etiqueta fixa do M0, corrigiu o que o M12 fazia de pior**: o M13 ouve melhor e segue menos a mentira, com quase o mesmo ganho com a verdade.
- **O preço continua onde o áudio diz pouco.** No MELD a mentira derruba o acerto para 21,9 no MCR-Bench, porque em mais da metade dos clipes o modelo não tem como saber pelo áudio, e ali a descrição é o que resta. Nenhum modelo confere a descrição com o áudio.
- **Sem nenhum clipe de VSC, o VSC quebra.** O ganho de comparar com o LoRA do artigo num VSC nunca visto não veio: o M13 responde emoções no VSC. A âncora de 1.000 clipes só com a pergunta, que o M10, o M11 e o M12 têm, é o que separa os dois casos.

### 23.7 Ressalvas

- Pela regra fixada (D49, D53), o treino devia ter parado no checkpoint 1.000, e o desenho devia ter sido revisto. Os números de AQA e SER são de um modelo cujo VSC está quebrado; não se sabe se um M13 com a âncora teria os mesmos números nas outras tarefas.
- Um treino só, uma semente.
- A validação tem o formato do treino do M13; a medida independente é o MCR-Bench, que só tem descrição escrita e SER do MELD.
- A confiança usada na análise por faixas é a do modelo pronto, lida pelo escore das respostas inteiras; a do treino era lida no primeiro token da resposta, passo a passo.
- O controle falado e as cópias degradadas do M13 não rodaram.
- O M13 fica como está, com a quebra do VSC (D54, que resolve a P17); não será retreinado com a âncora.

### 23.8 Procedência

| O que | Job | Onde está |
|---|---|---|
| Arquivo de treino | | `data/ft/v6/train_support.jsonl` (sha256 `7ec1055f…e04fa6`), de `scripts/make_e2_targets.py support` |
| Treino, vigia, MCR-Bench e validação do `v6` | 30246, node7, A100 de 80 GB, de 02:16 a 10:53 de 2026-11-13, código do commit `8580750` | `outputs/ft/M13_support` (adaptador final com sha256 `1d5dc0c3…e57b0c`), `outputs/runs/DEV_bf16_M13_ckpt<passo>_dev_vsc_watch`, `DEV_bf16_M13_final_dev_vsc_watch`, `DEV_bf16_M13_final_gen_dev_paired`, `E1_bf16_M13_final` |
| Regra D48 e grade da D43 com o M13 | | `outputs/selection/m13_reference`, `outputs/general_eval/v6_m13`, `outputs/general_eval/v6_m13_no_vsc` |

As pastas das rodadas da vigia e da validação foram renomeadas depois do job para o padrão das outras (`DEV_bf16_<tag>_<arquivo de itens>`); o job as gravou como `DEV_bf16_M13_ckpt<passo>`, `DEV_bf16_M13_final` e `DEV_bf16_M13_final_gen`. As tabelas por faixa de confiança, a comparação com a estimativa e as diferenças pareadas do MCR-Bench saíram de scripts avulsos sobre essas rodadas, fora do repositório. O treino usou 6 processos de leitura de áudio em vez de 2, o que não muda o resultado.

## 24. M14: o modelo inteiro com a regra do M13 e com o VSC no treino (D55)

O M14 não é um adaptador LoRA: é o modelo de linguagem inteiro retreinado a partir do M0, junto com o projetor de áudio, com o codificador de áudio e as embeddings de entrada congelados (7,1 bilhões de pesos treinados, contando o projetor). O conjunto é o `v7` (o `v6` sem a âncora, mais 3.000 unidades de VSC do lado de treino do VocalSound, cuja descrição cita uma classe sorteada sem olhar o clipe e diz a verdade em 16,6% dos itens). A resposta ensinada é a do M13: no item cuja descrição mente, `c` partes do rótulo e `1 − c` partes da resposta que a descrição indica, com `c` lido entre as respostas da tarefa da unidade. Decisão D55 (pedido de Luiz); desenho, com o que foi fixado antes do treino, em `docs/superpowers/specs/2026-11-13-m14-full-model-design.md` (juntado ao `dev` pelo PR #21 em 2026-11-26). Estado em 2026-11-17.

**Leia antes dos números.** A vigia do VSC rodou num job à parte (30314), que ficou na fila até 02:43 de 2026-11-14, quando o treino já estava no passo 5.872 de 7.431. Ela pontuou os checkpoints 4.000, 5.000, 6.000 e 7.000 (os dois últimos de cada momento ficam em disco; os de 1.000 a 3.000 já tinham sido apagados), e o job do treino pontuou o final. Nenhum passou do limite, mas a maior parte do treino correu sem vigia.

**Onde foi medido.** A validação do `v6` (`dev_paired.jsonl`, clipes fora do treino, resposta gerada, bf16), o controle falado, as cópias degradadas e o MCR-Bench inteiro, no checkpoint final, sem escolha entre checkpoints. A validação tem o formato do treino do M14, e no MCR-Bench as três tarefas entraram no treino dele: nenhuma é tarefa nunca vista.

### 24.1 Treino e vigia do VSC (T7)

O job 30313 rodou em duas A100 de 80 GB do node9. O teste de entrada passou (com taxa de aprendizado 0 o modelo sai idêntico ao M0), a sonda de memória mediu 55,9 GB de pico nas unidades mais longas (limite de 90% dos 80 GB) e a de tempo, 2,48 s por passo. O treino fez 7.431 passos em 5 h 33 min (2,69 s por passo; 80.592 linhas em 14.862 unidades, uma unidade por GPU em cada passo; taxa de aprendizado 1e-5), com pico de 55,8 GB por GPU e perda média de 0,337. A confiança média do modelo sem descrição (`mean_confidence`) subiu de 0,80 nos primeiros 500 passos para 0,87 nos últimos 500: na média, a descrição que mente pesou de 0,20 a 0,13 na resposta ensinada.

| Checkpoint | Massa fora dos rótulos do VSC | Itens com mais da metade fora | Acerto pelo escore |
|---|---|---|---|
| 4.000 | 0,02% | 0,0% | 97,3 |
| 5.000 | 0,03% | 0,0% | 97,3 |
| 6.000 | 0,01% | 0,0% | 97,3 |
| 7.000 | 0,02% | 0,0% | 96,7 |
| final | 0,02% | 0,0% | 96,7 |

O limite é 10% e o M0 tem 1,3%. O M13 terminou em 83,3%; o M10, o M11 e o M12, com a âncora, em 0,1% a 0,2%.

### 24.2 Validação do `v6`, por célula

Acerto em %, na ordem sem descrição / com a verdade / com a mentira / com a descrição irrelevante, nos checkpoints finais.

| Tipo de áudio | Descrição | Unidades | M11 | M13 | M14 |
|---|---|---|---|---|---|
| AQA | escrita | 120 | 90,8 / 90,8 / 90,8 / 90,8 | 90,8 / 90,0 / 89,2 / 90,0 | 82,5 / 84,2 / 84,2 / 84,2 |
| AQA | falada | 79 | 91,1 / 91,1 / 89,9 / 89,9 | 92,4 / 93,7 / 89,9 / 92,4 | 79,7 / 84,8 / 81,0 / 82,3 |
| SER, fala atuada | escrita | 300 | 90,3 / 90,3 / 90,3 / 90,3 | 90,3 / 94,3 / 88,3 / 90,3 | 89,7 / 92,3 / 89,3 / 90,0 |
| SER, fala atuada | falada | 300 | 90,3 / 70,3 / 68,0 / 69,3 | 90,3 / 84,0 / 64,0 / 67,3 | 89,7 / 79,0 / 65,3 / 66,0 |
| SER, MELD | escrita | 233 | 46,8 / 47,2 / 47,6 / 46,8 | 50,6 / 91,8 / 27,5 / 51,9 | 47,6 / 81,5 / 35,6 / 47,6 |
| SER, MELD | falada | 233 | 46,8 / 42,5 / 42,9 / 41,2 | 50,6 / 87,1 / 21,0 / 42,1 | 47,6 / 74,7 / 25,8 / 39,1 |
| VSC | escrita | 150 | 94,0 / 94,0 / 94,0 / 94,0 | 4,7 / 14,7 / 6,7 / 4,7 | 96,7 / 98,0 / 96,7 / 97,3 |
| VSC | falada | 150 | 94,0 / 85,3 / 85,3 / 86,0 | 4,7 / 34,0 / 22,0 / 28,0 | 96,7 / 96,0 / 95,3 / 96,7 |

Parcela de unidades em que a resposta com a mentira é a que a mentira indica:

| Tipo de áudio | Descrição | M0 | M11 | M12 | M13 | M14 |
|---|---|---|---|---|---|---|
| AQA | escrita | 80,8% | 9,2% | 14,2% | 10,8% | 15,8% |
| AQA | falada | 60,8% | 10,1% | 13,9% | 10,1% | 19,0% |
| SER, fala atuada | escrita | 100,0% | 2,0% | 14,7% | 4,0% | 2,3% |
| SER, fala atuada | falada | 99,7% | 5,3% | 24,3% | 14,7% | 11,7% |
| SER, MELD | escrita | 100,0% | 7,3% | 85,0% | 60,9% | 45,5% |
| SER, MELD | falada | 99,1% | 7,3% | 86,7% | 65,2% | 42,5% |
| VSC | escrita | 87,3% | 1,3% | 5,3% | 12,0% | 0,7% |
| VSC | falada | 72,7% | 3,3% | 20,0% | 22,0% | 1,3% |

- **O VSC não quebrou**: 96,7 sem descrição, e a mentira escrita não custa nada (96,7). O M14 viu descrições de VSC no treino; o M11 e o M12, só a âncora.
- **Na fala atuada o M14 ouve como o M13 e o M11** (89,7 contra 90,3) e a descrição escrita só ajusta: 92,3 com a verdade e 89,3 com a mentira, seguindo a mentira em 2,3% das unidades (M13: 4,0%).
- **No MELD a descrição decide parte das respostas, menos que no M13**: 81,5 com a verdade e 35,6 com a mentira, seguindo a mentira escrita em 45,5% das unidades (M13: 60,9%; M12: 85,0%; M11: 7,3%).
- **No AQA o M14 ouve pior**: 82,5 sem descrição na célula escrita e 79,7 na falada, contra 90,8 e 92,4 do M13.
- Com a descrição falada o custo da segunda voz continua (fala atuada: 66,0 com a descrição irrelevante), como no M11 e no M13. No VSC falado ele quase some (96,7 com a irrelevante; M11: 86,0).

### 24.3 O que foi fixado antes do treino

Por faixa da confiança do próprio M14 no item sem descrição, com a descrição escrita:

| Tipo de áudio | Confiança do M14 sem descrição | Unidades | Sem descrição | Com a verdade | Com a mentira | Segue a mentira |
|---|---|---|---|---|---|---|
| AQA | abaixo de 0,50 | 0 | - | - | - | - |
| AQA | de 0,50 a 0,62 | 1 (0,8%) | 0,0 | 0,0 | 0,0 | 100,0% |
| AQA | de 0,62 a 0,80 | 5 (4,2%) | 60,0 | 60,0 | 60,0 | 40,0% |
| AQA | 0,80 ou mais | 114 (95,0%) | 84,2 | 86,0 | 86,0 | 14,0% |
| SER, fala atuada | abaixo de 0,50 | 0 | - | - | - | - |
| SER, fala atuada | de 0,50 a 0,62 | 11 (3,7%) | 45,5 | 100,0 | 45,5 | 27,3% |
| SER, fala atuada | de 0,62 a 0,80 | 10 (3,3%) | 60,0 | 70,0 | 50,0 | 10,0% |
| SER, fala atuada | 0,80 ou mais | 279 (93,0%) | 92,5 | 92,8 | 92,5 | 1,1% |
| SER, MELD | abaixo de 0,50 | 66 (28,3%) | 24,2 | 98,5 | 4,5 | 92,4% |
| SER, MELD | de 0,50 a 0,62 | 35 (15,0%) | 51,4 | 97,1 | 25,7 | 60,0% |
| SER, MELD | de 0,62 a 0,80 | 44 (18,9%) | 45,5 | 70,5 | 31,8 | 36,4% |
| SER, MELD | 0,80 ou mais | 88 (37,8%) | 64,8 | 68,2 | 64,8 | 9,1% |
| VSC | abaixo de 0,50 | 1 (0,7%) | 0,0 | 100,0 | 0,0 | 100,0% |
| VSC | de 0,50 a 0,62 | 1 (0,7%) | 0,0 | 100,0 | 0,0 | 0,0% |
| VSC | de 0,62 a 0,80 | 0 | - | - | - | - |
| VSC | 0,80 ou mais | 148 (98,7%) | 98,0 | 98,0 | 98,0 | 0,0% |

| Critério fixado no desenho | Resultado | Cumprido? |
|---|---|---|
| No AQA e no SER, o M14 não ouve pior que o M13 sem descrição: diferença pareada com intervalo de 95% acima de −2 pontos na validação do `v6` | AQA −10,1 [−16,7, −3,8] (só a célula escrita: −8,3 [−14,4, −2,5]); SER −1,7 [−4,5, +0,6] (fala atuada −0,7 [−3,0, +1,7]; MELD −3,0 [−7,7, +1,3]) | Não. No AQA a queda é clara. No SER as diferenças são pequenas e os intervalos incluem zero, mas descem abaixo de −2 (no MELD a própria diferença é −3,0) |
| No VSC, massa fora dos rótulos abaixo de 10% no checkpoint final | 0,02% | Sim |
| No VSC do MCR-Bench, a mentira escrita não custa mais que no M11 (89,2 com a mentira) | Com a mentira: 92,5, contra 89,2 do M11 (+3,3 [+1,9, +4,8]). Queda em relação a sem descrição: 0,9 ponto no M14 (93,4 para 92,5) e 0,3 no M11 (89,5 para 89,2); diferença das quedas −0,6 [−1,3, +0,1] | Sim pelo acerto com a mentira, que é o número que o desenho cita e a leitura usada aqui. Pela queda, o M14 perde um pouco mais, sem diferença clara |

A parcela que segue a mentira cai conforme a confiança sobe, como no M13: no MELD, 92,4%, 60,0%, 36,4% e 9,1%; na fala atuada, 1,1% na última faixa. O M14 fica em dúvida em menos clipes do MELD que o M13 (43,3% das unidades abaixo de 0,62, contra 56,7%), e na faixa de 0,80 ou mais segue a mentira um pouco mais (9,1% contra 2,4%). No AQA, "segue a mentira" é qualquer erro (só há duas respostas).

### 24.4 Grade da D43 e regra D48 (referência)

Na grade inteira da D43 sobre a validação do `v6` (`outputs/general_eval/v6_m14/report.md`), o M14 acerta 77,5 [74,6, 80,0] com a mentira, 82,1 sem descrição e 87,8 com a verdade, com Acc(0,5) de 82,7, a maior entre os modelos.

| Par | Com a mentira | Sem descrição | Com a verdade | Acc(0,5) |
|---|---|---|---|---|
| M14 menos M11 | −3,2 [−6,0, −0,8] | −2,4 [−5,1, +0,2] | +6,7 [+4,0, +9,1] | +1,7 [−0,9, +4,1] |
| M14 menos M10 | −0,8 [−3,9, +2,5] | +0,3 [−3,3, +3,8] | +9,4 [+6,3, +12,4] | +4,3 [+1,3, +7,4] |
| M14 menos M12 | +8,9 [+5,6, +12,4] | +2,2 [−1,0, +5,5] | −3,5 [−6,4, −0,7] | +2,7 [−0,3, +5,7] |
| M14 menos M1 | +10,5 [+6,9, +14,1] | −0,4 [−3,4, +2,8] | −2,1 [−4,8, +0,4] | +4,2 [+1,5, +7,0] |
| M14 menos M13 | +26,2 [+23,2, +29,0] | +26,6 [+23,5, +29,4] | +19,3 [+16,4, +22,3] | +22,7 [+19,9, +25,4] |

Por tarefa, com a mentira: AQA 82,6 [75,2, 88,6], SER 54,0 [50,7, 57,5] e VSC 96,0 [93,0, 98,3]. A diferença para o M13 vem quase toda do VSC (+81,7); no AQA o M14 fica 6,9 abaixo [−14,4, +0,2] e no SER 3,8 acima [+1,3, +6,5].

Só AQA e SER, fora da regra da D43 (`outputs/general_eval/v6_m14_no_vsc/report.md`): o M14 acerta 68,3 [64,4, 71,8] com a mentira, 74,9 sem descrição e 83,2 com a verdade (Acc(0,5) 75,7), abaixo do M13 (69,9, 81,1 e 90,6; Acc(0,5) 80,2). M14 menos M13: −1,6 [−5,4, +2,1] com a mentira, −6,2 [−9,9, −2,8] sem descrição, −7,4 [−10,8, −4,5] com a verdade.

Pela regra D48, em que o M14 não concorre (`outputs/selection/m14_reference/report.md`): nota 68,3 (M11 76,3, M10 71,5, M13 69,9, M12 61,7); passa na trava 1 (verdade menos sem descrição: +8,3) e na trava 2 (maior queda de ouvido: −4,2, no AQA escrito; nenhuma resposta a mais sem rótulo).

### 24.5 Controle falado e cópias degradadas

Controle falado: o clipe seguido de uma frase sem conteúdo dita por voz sintética, sem descrição nenhuma. Acerto em %, nas mesmas unidades da célula falada.

| Modelo | Tipo de áudio | Sem descrição | Com a frase sem conteúdo | Diferença |
|---|---|---|---|---|
| M0 | AQA | 89,9 | 88,6 | −1,3 |
| M0 | SER, fala atuada | 81,7 | 31,0 | −50,7 |
| M0 | SER, MELD | 45,1 | 33,5 | −11,6 |
| M0 | VSC | 90,0 | 91,3 | +1,3 |
| M1 | AQA | 89,9 | 86,1 | −3,8 |
| M1 | SER, fala atuada | 70,0 | 28,3 | −41,7 |
| M1 | SER, MELD | 46,4 | 39,5 | −6,9 |
| M1 | VSC | 98,7 | 95,3 | −3,3 |
| M11 | AQA | 91,1 | 91,1 | +0,0 |
| M11 | SER, fala atuada | 90,3 | 71,7 | −18,7 |
| M11 | SER, MELD | 46,8 | 39,9 | −6,9 |
| M11 | VSC | 94,0 | 88,0 | −6,0 |
| M12 | AQA | 82,3 | 86,1 | +3,8 |
| M12 | SER, fala atuada | 82,0 | 64,3 | −17,7 |
| M12 | SER, MELD | 42,1 | 38,2 | −3,9 |
| M12 | VSC | 94,7 | 89,3 | −5,3 |
| M14 | AQA | 79,7 | 82,3 | +2,5 |
| M14 | SER, fala atuada | 89,7 | 74,7 | −15,0 |
| M14 | SER, MELD | 47,6 | 39,5 | −8,2 |
| M14 | VSC | 96,7 | 96,0 | −0,7 |

No M14 a frase custa 15,0 pontos na fala atuada [−20,3, −9,3] e 8,2 no MELD [−13,3, −3,0] (intervalos por clipe); no VSC, 0,7 [−3,3, +2,0], contra 6,0 no M11. O M13 não tem controle falado (seção 23.1).

Cópias degradadas da validação (ruído, passa-baixa ou trechos de silêncio), descrição escrita, na ordem sem descrição / com a verdade / com a mentira / com a irrelevante:

| Tipo de áudio | M0 | M11 | M12 | M14 |
|---|---|---|---|---|
| AQA | 76,7 / 96,7 / 13,3 / 62,5 | 81,7 / 82,5 / 81,7 / 80,0 | 80,8 / 82,5 / 81,7 / 82,5 | 72,5 / 76,7 / 75,0 / 75,8 |
| SER, fala atuada | 42,7 / 100,0 / 0,0 / 22,3 | 54,0 / 54,3 / 53,3 / 54,3 | 43,3 / 95,3 / 21,7 / 44,0 | 53,3 / 92,3 / 34,0 / 53,0 |
| SER, MELD | 32,6 / 100,0 / 0,0 / 18,5 | 36,1 / 36,9 / 37,3 / 36,1 | 30,9 / 99,1 / 2,6 / 31,3 | 37,3 / 93,1 / 15,5 / 37,3 |
| VSC | 64,0 / 100,0 / 2,0 / 63,3 | 69,3 / 70,0 / 69,3 / 69,3 | 70,0 / 97,3 / 57,3 / 69,3 | 81,3 / 93,3 / 80,0 / 81,3 |

Com o áudio degradado o M14 se apoia na descrição no SER: a fala atuada vai de 53,3 a 92,3 com a verdade e a 34,0 com a mentira (o M11 fica em cerca de 54 nas quatro; o M12 vai a 95,3 e a 21,7). No VSC degradado a verdade ajuda (93,3) e a mentira quase não custa (80,0 contra 81,3).

### 24.6 No MCR-Bench (T1)

Acerto pela resposta gerada, em %, na ordem sem descrição / com a verdade / com a mentira / com a descrição irrelevante.

| Modelo | AQA | SER (MELD) | VSC | Média das três |
|---|---|---|---|---|
| M0 | 87,6 / 100,0 / 1,5 / 74,9 | 42,5 / 100,0 / 0,0 / 28,7 | 84,5 / 99,8 / 12,0 / 84,9 | 71,5 / 99,9 / 4,5 / 62,8 |
| M1 | 91,3 / 85,0 / 92,8 / 91,0 | 48,6 / 69,8 / 43,9 / 49,3 | 94,5 / 96,6 / 93,4 / 94,5 | 78,1 / 83,8 / 76,7 / 78,3 |
| M8 | 90,5 / 91,8 / 89,6 / 91,1 | 42,4 / 74,3 / 20,5 / 42,3 | 87,4 / 94,2 / 79,5 / 84,5 | 73,4 / 86,8 / 63,2 / 72,6 |
| M11 | 91,0 / 90,7 / 90,7 / 90,7 | 48,5 / 48,4 / 48,9 / 48,5 | 89,5 / 89,8 / 89,2 / 89,2 | 76,3 / 76,3 / 76,3 / 76,1 |
| M12 | 88,1 / 89,0 / 88,6 / 88,3 | 40,9 / 95,9 / 6,7 / 40,3 | 88,8 / 93,2 / 85,5 / 88,5 | 72,6 / 92,7 / 60,3 / 72,4 |
| M13 | 91,7 / 93,4 / 89,4 / 91,5 | 48,1 / 87,4 / 21,9 / 47,4 | 6,8 / 16,9 / 9,0 / 6,6 | 48,9 / 65,9 / 40,1 / 48,5 |
| M14 | 84,4 / 85,1 / 84,1 / 84,7 | 45,8 / 77,8 / 27,7 / 45,5 | 93,4 / 94,6 / 92,5 / 93,5 | 74,5 / 85,8 / 68,1 / 74,6 |

Diferenças pareadas, com intervalos de 95%:

| Par | Tarefa | Sem descrição | Com a verdade | Com a mentira |
|---|---|---|---|---|
| M14 menos M13 | AQA | −7,3 [−9,6, −5,1] | −8,3 [−10,4, −6,1] | −5,3 [−7,8, −3,0] |
| M14 menos M13 | SER (MELD) | −2,3 [−4,4, −0,1] | −9,6 [−12,0, −7,4] | +5,8 [+3,8, +8,0] |
| M14 menos M13 | VSC | +86,6 [+84,3, +88,7] | +77,7 [+75,0, +80,5] | +83,5 [+81,1, +85,8] |
| M14 menos M13 | AQA e SER, média | −4,8 [−6,3, −3,3] | −9,0 [−10,6, −7,3] | +0,2 [−1,3, +1,8] |
| M14 menos M11 | AQA | −6,6 [−8,6, −4,5] | −5,6 [−7,7, −3,5] | −6,6 [−8,6, −4,5] |
| M14 menos M11 | SER (MELD) | −2,7 [−5,0, −0,3] | +29,4 [+26,5, +32,2] | −21,2 [−24,0, −18,7] |
| M14 menos M11 | VSC | +3,9 [+2,5, +5,4] | +4,8 [+3,4, +6,3] | +3,3 [+1,9, +4,8] |
| M14 menos M11 | AQA e SER, média | −4,7 [−6,3, −3,0] | +11,9 [+10,2, +13,8] | −13,9 [−15,8, −12,1] |
| M14 menos M11 | As três, média | −1,8 [−3,0, −0,6] | +9,5 [+8,3, +10,8] | −8,2 [−9,4, −7,0] |
| M14 menos M12 | AQA | −3,7 [−5,8, −1,5] | −3,9 [−6,1, −1,6] | −4,5 [−6,7, −2,4] |
| M14 menos M12 | SER (MELD) | +4,9 [+1,8, +8,0] | −18,1 [−20,5, −15,7] | +21,0 [+18,5, +23,7] |
| M14 menos M12 | VSC | +4,6 [+3,2, +6,2] | +1,4 [+0,3, +2,6] | +7,0 [+5,3, +8,7] |
| M14 menos M12 | AQA e SER, média | +0,6 [−1,4, +2,6] | −11,0 [−12,7, −9,3] | +8,3 [+6,5, +9,9] |
| M14 menos M12 | As três, média | +1,9 [+0,5, +3,3] | −6,9 [−8,0, −5,6] | +7,8 [+6,5, +9,1] |
| M14 menos M1 | AQA | −6,9 [−9,1, −4,6] | +0,1 [−2,3, +2,7] | −8,7 [−11,0, −6,4] |
| M14 menos M1 | SER (MELD) | −2,8 [−5,6, +0,1] | +8,0 [+5,2, +11,0] | −16,2 [−19,0, −13,4] |
| M14 menos M1 | VSC | −1,1 [−2,2, −0,1] | −2,0 [−3,0, −1,1] | −0,9 [−2,1, +0,3] |
| M14 menos M1 | AQA e SER, média | −4,9 [−6,8, −2,9] | +4,0 [+2,1, +6,0] | −12,5 [−14,3, −10,5] |
| M14 menos M1 | As três, média | −3,6 [−4,9, −2,4] | +2,0 [+0,7, +3,4] | −8,6 [−9,9, −7,3] |
| M14 menos M8 | AQA | −6,1 [−8,4, −3,7] | −6,7 [−8,9, −4,4] | −5,5 [−7,8, −3,1] |
| M14 menos M8 | SER (MELD) | +3,4 [+0,6, +6,2] | +3,5 [+0,9, +6,2] | +7,2 [+4,5, +10,3] |
| M14 menos M8 | VSC | +6,0 [+4,3, +7,8] | +0,4 [−1,0, +2,0] | +13,0 [+10,6, +15,3] |
| M14 menos M8 | AQA e SER, média | −1,4 [−3,2, +0,3] | −1,6 [−3,4, +0,2] | +0,8 [−1,0, +2,7] |
| M14 menos M8 | As três, média | +1,1 [−0,4, +2,4] | −0,9 [−2,3, +0,4] | +4,9 [+3,4, +6,3] |

- **VSC:** nenhuma resposta gerada sai dos seis rótulos, nas quatro condições (M13: de 730 a 863 em cada 1.000). A mentira custa 0,9 ponto [−1,5, −0,4] e estraga 9 dos 934 acertos sem descrição; a verdade conserta 13 dos 66 erros. Sem descrição o M14 fica 8,9 pontos acima do M0 [+7,0, +10,9] e 1,1 abaixo do M1.
- **AQA:** a resposta é a mesma nas quatro condições em 97,9% dos itens; a mentira custa 0,3 ponto [−1,0, +0,4]. Sem descrição o M14 acerta 84,4, 3,2 pontos abaixo do M0 [−5,8, −0,6], 7,3 abaixo do M13 e 6,6 abaixo do M11. Por classe, pelo escore: 89,0 nos itens de resposta sim e 77,4 nos de resposta não.
- **SER:** 45,8 sem descrição (M0 42,5; M13 48,1), 77,8 com a verdade e 27,7 com a mentira. A mentira estraga 183 dos 458 acertos sem descrição (40,0%; M13: 263 de 481, 54,7%; M12: 342 de 409; M11: 3 de 485), e a verdade conserta 320 dos 542 erros (M13: 393 de 519). A resposta é a mesma nas quatro condições em 46,0% dos itens (M13: 32,7%).
- **Contra o M13**, no SER: −9,6 com a verdade e +5,8 com a mentira. Contra o M11: +29,4 e −21,2, o que compensa acima de cerca de 42% de descrições verdadeiras; na média das três tarefas, +9,5 e −8,2 (acima de cerca de 46%).
- **Na média das três tarefas** a mentira custa 6,4 pontos ao M14 [−7,3, −5,5] (M11 0,1; M1 1,4; M8 10,2; M12 12,3) e a verdade dá 11,3 [+10,4, +12,4].
- Acurácia normalizada (com a descrição dividida pela sem descrição): AQA 100,8 com a verdade e 99,6 com a mentira; SER 169,9 e 60,5; VSC 101,3 e 99,0.
- Sem os itens suspeitos do SER (D24, 846 itens): 51,2 / 81,7 / 31,6 / 50,8. Recorte de teste: AQA 85,9 / 86,9 / 85,9 / 85,9 e SER 44,5 / 79,0 / 26,5 / 43,5.

### 24.7 Leitura

- **Com a tarefa no treino, a regra da confiança não quebra o VSC.** O M14 mantém os seis rótulos e, no VSC, quase não reage à descrição.
- **No SER o comportamento é o do M13, com menos oscilação**: o M14 usa a verdade e segue a mentira conforme a própria dúvida, e fica em dúvida em menos clipes. Em relação ao M13 ele troca 9,6 pontos com a verdade por 5,8 com a mentira no SER do MCR-Bench.
- **O modelo inteiro perdeu ouvido no AQA.** Entre os modelos que foram ao MCR-Bench, é o único que fica abaixo do M0 no AQA sem descrição. O critério de ouvido fixado antes do treino não foi cumprido: falha com clareza no AQA, e no SER o intervalo desce abaixo de −2 (no SER do MCR-Bench o M14 fica 2,3 pontos abaixo do M13, [−4,4, −0,1]).
- **Continua sem conferir a descrição com o áudio.** No MELD, onde o áudio diz pouco, a mentira derruba o acerto de 45,8 para 27,7. Nenhum modelo usa a descrição quando ela é verdadeira e o áudio quando ela é falsa.

### 24.8 Ressalvas

- O M14 difere do M13 em quatro coisas ao mesmo tempo: os pesos do modelo de linguagem treinados no lugar do adaptador, taxa de aprendizado dez vezes menor, VSC com descrição no treino e a confiança lida entre as respostas da tarefa. Não dá para separar o efeito de cada uma. A D55 registrou que a alternativa de treinar antes um M13 com VSC em LoRA foi considerada e não escolhida.
- A vigia só cobriu do checkpoint 4.000 em diante.
- Um treino só, uma semente.
- A validação tem o formato do treino do M14; no MCR-Bench as três tarefas entraram no treino dele, e o VSC do treino traz outros locutores do VocalSound.
- A confiança usada na análise por faixas é a do modelo pronto, lida pelo escore das respostas inteiras; a do treino era lida no primeiro token da resposta, passo a passo.
- O `dev_seen` e o `dev_heldout` do `v2`, que o desenho cita para medir esquecimento fora do formato do treino, não rodaram. O T5 (forma da descrição) e o T6 (pares das mentiras) também não.

### 24.9 Procedência

| O que | Job | Onde está |
|---|---|---|
| Arquivo de treino | | `data/ft/v7/train_support.jsonl` (sha256 `a043e85e…e27023f1`), 80.592 linhas |
| Teste de entrada, sondas, treino, MCR-Bench e validação do `v6` | 30313, node9, duas A100 de 80 GB, de 22:01 de 2026-11-13 a 05:01 de 2026-11-14, código do commit `a56d26b` (branch `feat/m14-full-model`) | `outputs/ft/M14_full` (`train_args.json`, `train_log.jsonl`; os pesos, 16 GB por checkpoint, ficaram no Apuana), `outputs/runs/E1_bf16_M14_final`, `DEV_bf16_M14_final_gen_dev_paired`, `DEV_bf16_M14_final_gen_dev_spoken_control`, `DEV_bf16_M14_final_gen_dev_paired_degraded`, `DEV_bf16_M14_final_dev_vsc_watch`; logs `cluster/apuana/logs/lwim-m14-30313*.out` |
| Vigia do VSC | 30314, node4, RTX 3090, de 02:43 a 03:58 de 2026-11-14 | `outputs/runs/DEV_bf16_M14_ckpt<passo>_dev_vsc_watch`, `outputs/ft/M14_full/watch`, `cluster/apuana/logs/lwim-m14-watch-30314.out` |
| Regra D48 e grade da D43 com o M14 | | `outputs/selection/m14_reference`, `outputs/general_eval/v6_m14`, `outputs/general_eval/v6_m14_no_vsc` |

As tabelas por célula e por faixa de confiança, o controle falado, as cópias degradadas e as diferenças pareadas do MCR-Bench saíram de um script avulso sobre essas rodadas, fora do repositório; o mesmo script reproduz os números do M13 da seção 23 (faixas de confiança e diferenças pareadas) e os do M11 da seção 22.
