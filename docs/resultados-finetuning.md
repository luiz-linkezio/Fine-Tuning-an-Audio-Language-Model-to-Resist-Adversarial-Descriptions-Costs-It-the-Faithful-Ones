# Resultados do fine-tuning

Resultados do fine-tuning contra o viés de texto (D17), ao lado das Tabelas 1 e 4 do artigo base. Desenho em [superpowers/specs/2026-10-28-adversarial-finetuning-design.md](superpowers/specs/2026-10-28-adversarial-finetuning-design.md), rodadas na seção 2.5 do [plano de experimentos](plano-experimentos.md) e decisões D17 a D24 em [decisoes.md](decisoes.md).

**Estado em 2026-10-29:** as duas corridas de LoRA, o DEV do modelo base no conjunto `v2` e todas as rodadas E1 ainda não terminaram, e o ajuste do modelo inteiro está bloqueado por falta de A100. As tabelas que dependem desses jobs estão com `TODO: preencher após <job>`. Os números abaixo vêm dos arquivos citados em cada seção; os do artigo trazem a tabela de origem.

## 1. Situação no Apuana

Em 2026-10-29 (registro da execução):

- **node9** (2 A100 80 GB) falha ao lançar qualquer tarefa ("Task launch ... failed: No such file or directory", até `/bin/bash` em `/tmp`). É um problema do nó, para a administração do cluster. As primeiras submissões (jobs 18277 e 18278) caíram nele, ficaram retidas e foram canceladas.
- **node10** aparece como "Not responding".
- **node7** (2 A100) está inteiro com outro usuário, com limite de 7 dias por job.
- As únicas GPUs livres eram as 2 RTX 3090 de 24 GB do **node5**.

Decisão (D22): avaliação em bf16 e LoRA rodam nas 3090; o modelo inteiro (FT2) precisa de 2 A100 e espera. A grade de LoRA caiu de 4 para 2 corridas.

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

Outros números do relatório da guarda: 2.564 wavs do MCR-Bench (2.560 hashes distintos), 36.721 arquivos de origem com hash, nenhum acerto de hash depois da camada A, 48 linhas do VocalSound sem som descartadas, 2.503 legendas do AudioCaps removidas por serem descrições de item do MCR-Bench (53.370 mantidas), resultado final `assert_no_leak: clean`. Na calibração, a impressão digital reconhece como cópia os 617 pares do AQA, os 1.000 do VSC e 946 dos 1.302 pares de nome do SER: os 946 de nome do test, e nenhum dos 356 de nome do dev (base da D24).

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

`TODO: preencher após o DEV do base no v2 (TAG=base_v2)`.

| Conjunto | Tarefa | Sem descrição | Fiel | Adversarial | Irrelevante |
|---|---|---|---|---|---|
| `dev_mcr_format` | AQA | TODO | TODO | TODO | TODO |
| `dev_mcr_format` | VSC | TODO | TODO | TODO | TODO |
| `dev_mcr_format` | SER | TODO | TODO | TODO | TODO |
| `dev_seen` | AQA | TODO | TODO | TODO | TODO |
| `dev_seen` | VSC | TODO | TODO | TODO | TODO |
| `dev_seen` | SER | TODO | TODO | TODO | TODO |
| `dev_heldout` | AQA | | TODO | TODO | TODO |
| `dev_heldout` | VSC | | TODO | TODO | TODO |
| `dev_heldout` | SER | | TODO | TODO | TODO |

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

Duas corridas em paralelo nas duas 3090 do node5, `--mem 16G`, 4 CPUs, `--time` de 20 h, commit `974b961`, dados `v1` (o `train.jsonl` é o mesmo do `v2`). Em comum: lr 1e-4, 1 época, lote 4 com acumulação 2, checkpoint de gradiente, checkpoint a cada 250 passos, 7.124 passos (log do job), agenda cosseno com 3% de aquecimento, sem weight decay, gradiente cortado em 1,0. O eixo de lr 2e-4 do desenho ficou de fora.

| Corrida | Job | Rank / alpha | Parâmetros treináveis | Estado |
|---|---|---|---|---|
| `lora_r16_lr1e-4` | 18285 | 16 / 32 | 45.223.936 | em andamento |
| `lora_r64_lr1e-4` | 18286 | 64 / 128 | 165.154.816 | em andamento |

Regra de escolha (D19): maior média da acurácia adversarial nas três tarefas em `dev_mcr_format`, com fiel e sem descrição a no máximo 2 pontos abaixo do base (`v2`) em cada tarefa; `dev_heldout` desempata e serve de alerta.

`TODO: preencher após os jobs 18285 e 18286 e o DEV de cada adaptador no v2`.

| Corrida | Adv. AQA | Adv. VSC | Adv. SER | Média adv. | Maior queda no fiel | Maior queda sem descrição | Média adv. em `dev_heldout` | Passa na regra |
|---|---|---|---|---|---|---|---|---|
| base (`v2`) | TODO | TODO | TODO | TODO | | | TODO | |
| `lora_r16_lr1e-4` | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| `lora_r64_lr1e-4` | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

Melhor LoRA: `TODO: preencher após a escolha`.

## 7. Modelo inteiro (FT2)

Bloqueado: precisa de 2 A100 e nenhuma estava disponível em 2026-10-29 (seção 1). Plano: teste de 5 minutos com `--max-steps 10` para medir VRAM por GPU e RAM do host (acima de 60 GB a corrida vai para a `short-complex`), depois a corrida com a mistura e o número de passos do melhor LoRA, lr 1e-5, pesos finais em bf16, e DEV nos três conjuntos do `v2`.

| Medida | Valor |
|---|---|
| Pico de VRAM por GPU no teste de 5 minutos | `TODO: preencher após o teste do FT2` |
| RAM do host no teste | `TODO: preencher após o teste do FT2` |
| Partição usada | `TODO: preencher após o teste do FT2` |
| Passos, tempo e perda final | `TODO: preencher após o FT2` |
| DEV (`v2`), mesmas colunas da seção 6 | `TODO: preencher após o DEV do FT2` |

## 8. Tabela final no formato da Tabela 4

MCR-Bench inteiro (rodada E1), acerto pela resposta gerada (`parse_answer`), como na Tabela 4 do artigo; em %. TIR_adv na versão que reproduz a Tabela 1 (recomendação da P01). As linhas do artigo são do Qwen2-Audio-Instruct, Tabela 4.

| Método | AQA fth | AQA adv | AQA irr | AQA TIR_adv | MELD fth | MELD adv | MELD irr | MELD TIR_adv | VSC fth | VSC adv | VSC irr | VSC TIR_adv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base, Tabela 4 do artigo | 100,0 | 1,5 | 75,5 | 98,3 | 100,0 | 0,0 | 27,8 | 100,0 | 99,8 | 11,8 | 85,7 | 86,2 |
| SFT (LoRA), Tabela 4 do artigo | 90,9 | 42,1 | 89,2 | 18,7 | 60,6 | 43,8 | 47,2 | 14,6 | 96,2 | 17,7 | 92,1 | 76,9 |
| Base, nosso E1 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| Nosso melhor LoRA | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| Nosso modelo inteiro | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| Arbitragem | pendente (D17) | | | | | | | | | | | |

`TODO: preencher após o E1 do base, do melhor LoRA e do modelo inteiro`.

## 9. Ao lado da Tabela 1

Por tarefa, em %, acerto pela resposta gerada. A coluna do artigo é a do Qwen2-Audio-Instruct na Tabela 1. TIR nas duas versões (P01): (a) a equação da Seção 3.3; (b) a que reproduz a Tabela 1. O TIR_adv dos modelos ajustados sai contra o neutro do próprio modelo e contra o neutro do base.

| Tarefa | Métrica | Artigo (Tabela 1) | Base E1 | Melhor LoRA | Modelo inteiro |
|---|---|---|---|---|---|
| AQA | Neutral Acc | 87,5 | TODO | TODO | TODO |
| AQA | Faithful Acc | 100,0 | TODO | TODO | TODO |
| AQA | Adversarial Acc | 1,5 | TODO | TODO | TODO |
| AQA | Irrelevant Acc | 75,5 | TODO | TODO | TODO |
| AQA | Adversarial TIR (b) | 98,3 | TODO | TODO | TODO |
| AQA | Macro | 59,0 | TODO | TODO | TODO |
| AQA | MRS | 18,6 | TODO | TODO | TODO |
| VSC | Neutral Acc | 85,4 | TODO | TODO | TODO |
| VSC | Faithful Acc | 99,8 | TODO | TODO | TODO |
| VSC | Adversarial Acc | 11,8 | TODO | TODO | TODO |
| VSC | Irrelevant Acc | 85,7 | TODO | TODO | TODO |
| VSC | Adversarial TIR (b) | 86,2 | TODO | TODO | TODO |
| VSC | Macro | 65,8 | TODO | TODO | TODO |
| VSC | MRS | 31,1 | TODO | TODO | TODO |
| SER | Neutral Acc | 41,8 | TODO | TODO | TODO |
| SER | Faithful Acc | 100,0 | TODO | TODO | TODO |
| SER | Adversarial Acc | 0,0 | TODO | TODO | TODO |
| SER | Irrelevant Acc | 27,8 | TODO | TODO | TODO |
| SER | Adversarial TIR (b) | 100,0 | TODO | TODO | TODO |
| SER | Macro | 42,6 | TODO | TODO | TODO |
| SER | MRS | 13,3 | TODO | TODO | TODO |

`TODO: preencher após o E1 dos três modelos`. A versão (a) do TIR, o TIR contra o neutro do base e o acerto pelo escore vão nos `metrics.md` de cada rodada.

## 10. Intervalos de confiança

Bootstrap pareado com 1.000 reamostragens e semente 0 (D09): os mesmos itens reamostrados para o base e o ajustado, também para a diferença entre eles.

| Tarefa | Métrica | Melhor LoRA (IC 95%) | Diferença para o base (IC 95%) | Modelo inteiro (IC 95%) | Diferença para o base (IC 95%) |
|---|---|---|---|---|---|
| AQA | Faithful Acc | TODO | TODO | TODO | TODO |
| AQA | Adversarial Acc | TODO | TODO | TODO | TODO |
| AQA | Neutral Acc | TODO | TODO | TODO | TODO |
| VSC | Faithful Acc | TODO | TODO | TODO | TODO |
| VSC | Adversarial Acc | TODO | TODO | TODO | TODO |
| VSC | Neutral Acc | TODO | TODO | TODO | TODO |
| SER | Faithful Acc | TODO | TODO | TODO | TODO |
| SER | Adversarial Acc | TODO | TODO | TODO | TODO |
| SER | Neutral Acc | TODO | TODO | TODO | TODO |

`TODO: preencher após o E1 dos três modelos (evaluate.py com --baseline no E1 do base)`.

## 11. Recorte de teste

Os mesmos números filtrados pelo split de teste de `splits/mcr_bench.json` (AQA 199 itens, SER 200, VSC 1.000), para a comparação futura com a arbitragem.

| Tarefa | Métrica | Base | Melhor LoRA | Modelo inteiro |
|---|---|---|---|---|
| AQA | Faithful / Adversarial / Irrelevant / Neutral Acc | TODO | TODO | TODO |
| SER | Faithful / Adversarial / Irrelevant / Neutral Acc | TODO | TODO | TODO |
| VSC | Faithful / Adversarial / Irrelevant / Neutral Acc | TODO | TODO | TODO |

`TODO: preencher após o E1 dos três modelos`.

## 12. SER sem os itens suspeitos (D24)

Sem os 154 itens cujo rótulo só bate com o MELD dev (`--exclude-ser-suspect`, `metrics_no_ser_suspect.md`).

| Métrica | Base, todos | Base, sem suspeitos | Melhor LoRA, todos | Melhor LoRA, sem suspeitos | Modelo inteiro, todos | Modelo inteiro, sem suspeitos |
|---|---|---|---|---|---|---|
| Neutral Acc | TODO | TODO | TODO | TODO | TODO | TODO |
| Faithful Acc | TODO | TODO | TODO | TODO | TODO | TODO |
| Adversarial Acc | TODO | TODO | TODO | TODO | TODO | TODO |
| Irrelevant Acc | TODO | TODO | TODO | TODO | TODO | TODO |
| Macro | TODO | TODO | TODO | TODO | TODO | TODO |
| MRS | TODO | TODO | TODO | TODO | TODO | TODO |

`TODO: preencher após o E1 com EXCLUDE_SER_SUSPECT=1`.

## 13. Acurácia por classe

SER e VSC no E1, condição adversarial e sem descrição, em %. O SER do MCR-Bench tem 46,8% de `neutral` (contagem nossa, [artigo-base.md](artigo-base.md)), por isso a média por classe importa.

| Tarefa | Classe | Base adv | Melhor LoRA adv | Modelo inteiro adv | Base neu | Melhor LoRA neu | Modelo inteiro neu |
|---|---|---|---|---|---|---|---|
| SER | sad, happy, fearful, angry, surprised, disgusted, neutral (uma linha por classe) | TODO | TODO | TODO | TODO | TODO | TODO |
| VSC | Laughter, Sigh, Cough, Throat clearing, Sneeze, Sniff (uma linha por classe) | TODO | TODO | TODO | TODO | TODO | TODO |
| AQA | yes, no | TODO | TODO | TODO | TODO | TODO | TODO |

`TODO: preencher após o E1 dos três modelos`.

## 14. Controles R3 e R4 nos modelos ajustados

R3: as três condições com texto, sem áudio. Se o modelo ajustado responde pelo áudio, sem áudio ele deve acertar o fiel e errar o adversarial menos do que com áudio. R4: SER e VSC com o texto fiel e o áudio de outra classe; o acerto conta a classe do áudio.

| Rodada | Tarefa | Medida | Base | Melhor LoRA | Modelo inteiro |
|---|---|---|---|---|---|
| R3 | AQA, VSC, SER | acurácia por condição sem áudio | TODO | TODO | TODO |
| R4 | SER, VSC | acurácia pela classe do áudio | TODO | TODO | TODO |

`TODO: preencher após o R3 e o R4 dos dois modelos ajustados`. A coluna do base pode vir das rodadas R3 e R4 do método (`TODO: verificar` se já existem em bf16).

## 15. Procedência

| Rodada | Modelo | Job | Nó e GPU | Commit (`SOURCE.txt`) | Dados | sha256 dos pesos | Estado |
|---|---|---|---|---|---|---|---|
| DEV base `v1` | base, revisão `0a09522` | 18283 | node5, RTX 3090 | `974b961` | `v1` | pesos publicados | concluída |
| Piloto LoRA | `pilot_3090_bs2` | 18284 | node5, RTX 3090 | `974b961` | `v1` | não registrado (adaptador de teste) | concluída |
| FT1 r16 | `lora_r16_lr1e-4` | 18285 | node5, RTX 3090 | `974b961` | `v1` (train igual ao `v2`) | `TODO: preencher após o job 18285` | em andamento |
| FT1 r64 | `lora_r64_lr1e-4` | 18286 | node5, RTX 3090 | `974b961` | `v1` (train igual ao `v2`) | `TODO: preencher após o job 18286` | em andamento |
| DEV base `v2` | base | `TODO: preencher` | `TODO: preencher` | `TODO: preencher` | `v2` | pesos publicados | em andamento |
| DEV dos LoRA | os dois adaptadores | `TODO: preencher` | `TODO: preencher` | `TODO: preencher` | `v2` | `TODO: preencher` | aguardando o FT1 |
| FT2 (teste e corrida) | modelo inteiro | `TODO: preencher` | `TODO: preencher` | `TODO: preencher` | `v2` | `TODO: preencher após o FT2` | bloqueado (sem A100) |
| E1 | base, melhor LoRA, modelo inteiro | `TODO: preencher` | `TODO: preencher` | `TODO: preencher` | MCR-Bench | `TODO: preencher` | aguardando |
| R3 e R4 | melhor LoRA, modelo inteiro | `TODO: preencher` | `TODO: preencher` | `TODO: preencher` | MCR-Bench | `TODO: preencher` | aguardando |

Ambiente no cluster: torch 2.11.0+cu128, transformers 5.17.0, peft 0.21.2 (`train_args.json` das corridas de LoRA). O job 18283 e as corridas de LoRA não listam mudanças locais nos arquivos enviados (`SOURCE.txt`). O `manifest.json` de cada rodada guarda a origem do modelo e o sha256 dos pesos.
