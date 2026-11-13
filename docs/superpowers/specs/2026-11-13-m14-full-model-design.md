# M14: o modelo inteiro com a regra do M13 e com o VSC no treino (D55)

Desenho de 2026-11-13. Decisão em `docs/decisoes.md`, D55; o M13 fica como está (D54).

## Objetivo

O M14 deve ser o modelo mais robusto possível em todos os casos, sem a restrição de comparar com o LoRA do artigo (essa comparação é dos LoRAs, D54). Ele é o modelo de linguagem inteiro (não um adaptador LoRA) treinado com a regra do M13: a descrição conta na proporção da dúvida do próprio modelo, e as três tarefas do MCR-Bench entram no treino com descrição.

## O que muda em relação ao M13

| Ponto | M13 (adaptador LoRA) | M14 (modelo inteiro) |
|---|---|---|
| O que treina | Adaptador LoRA de rank 16 e o projetor | Todo o modelo de linguagem e o projetor; o codificador de áudio e as embeddings de entrada ficam congelados, como no FT2 (D27) e no artigo (Apêndice C) |
| Conjunto de treino | `v6` sem os clipes de VSC (`train_support`) | `v7`: o `v6` mais 3.000 unidades de VSC com descrição (`train_support` do `v7`) |
| Confiança `c` | Primeiro token da resposta, renormalizada entre os primeiros tokens das respostas de todas as tarefas | A mesma leitura, renormalizada entre as respostas da tarefa da unidade; no VSC, Sigh e Sneeze começam pelo mesmo token (ver abaixo) |
| GPUs | 1 A100 | 2 GPUs de 80 GB ou mais (FSDP2), uma unidade por GPU em cada passo |
| Taxa de aprendizado | 1e-4 | 1e-5 (a do FT2, D27) |
| Cache de chaves e valores | Desligado pelo checkpoint de gradiente do transformers | Desligado explicitamente, como pede a D31 |

O resto é igual ao M13: 1 época, cosseno com 3% de aquecimento, semente 0, termo de consistência com β 0,5 só no item irrelevante, também nas unidades degradadas, e duas unidades por passo do otimizador.

## Conjunto `v7`

- As 3.000 unidades de VSC vêm do lado de treino do VocalSound (16.218 clipes disponíveis no `v6`; a guarda da D18 já tira os clipes do MCR-Bench). São montadas como as unidades de SER do `v6`. Cada unidade tem dois itens com descrição, o irrelevante e o neutro. Cada descrição cita uma classe sorteada sem olhar o clipe, balanceada dentro de cada estrato. Em média, uma descrição em seis diz a verdade. Metade das unidades usa o canal escrito e metade o falado, 30% são degradadas e 27,5% seguem o formato do MCR-Bench.
- Não entra a âncora da D49: as unidades de VSC já trazem o item sem descrição.
- O AQA e o SER do treino são os do `v6`, com os mesmos itens. A validação (`dev_paired`, cópias degradadas, controle falado) é a do `v6`, com os mesmos ids, para comparar o M14 com o M10 a M13 nas mesmas unidades.
- Total previsto: 5.862 unidades de AQA, 6.000 de SER e 3.000 de VSC, ou 14.862 unidades e cerca de 7.431 passos.
- As descrições faladas novas do VSC são sintetizadas no Kokoro, como as do `v5` e do `v6`.

## A confiança no VSC

No tokenizador do Qwen2-Audio, `Sigh` e `Sneeze` começam pelo mesmo token. A confiança é lida no item neutro da unidade:

- no primeiro token da resposta, a probabilidade de cada primeiro token das respostas da tarefa, renormalizada entre eles;
- quando o rótulo é Sigh ou Sneeze, o treino passa pelo token comum, e a probabilidade de cada um é a do token comum vezes a do segundo token, renormalizada entre os dois;
- quando o rótulo é outro, o par conta como uma resposta só, com a probabilidade do token comum. Isso pode superestimar `c` quando o modelo hesita entre Sigh e Sneeze. Um `c` maior só ensina mais o rótulo, que é a resposta certa.

`c` é a maior dessas probabilidades, sem gradiente. A renormalização por tarefa muda pouco o M13, que tinha quase toda a massa nas respostas da própria tarefa. Mesmo assim, o M13 só se reproduz com o código do commit `8580750`.

## Vigia e parada

- A cada 1.000 passos o treino grava o modelo inteiro em bf16 (cerca de 16 GB), sem o estado do otimizador. O modo inteiro não retoma de checkpoint.
- Cada checkpoint é pontuado na vigia do VSC (T7, D49) num job à parte, porque as duas GPUs do treino estão ocupadas. Com o VSC no treino, a vigia continua como alarme, com o mesmo limite de 10% de massa fora dos seis rótulos.
- A vigia falha fechada. Se um resultado passa do limite, ou se a rodada termina e o resultado não pode ser lido, o job da vigia cria o arquivo de parada, e o treino para no passo seguinte, em todas as GPUs ao mesmo tempo. Um resultado que ainda está na fila não para o treino.
- Antes do envio, a leitura da vigia é testada à mão num checkpoint que já existe.

## Teste de entrada

Na mesma alocação do treino, antes da corrida longa:

1. lr 0 por 2 passos com a mistura do M13: os pesos têm de sair idênticos, e os escores têm de bater com os do base em 20 itens de `dev_mcr_format` (o teste da D27);
2. 20 passos de verdade, que medem a memória por GPU e o tempo por passo. Se o pico passar de 90% da memória da GPU, a corrida longa não começa.

O treino só começa se os dois passarem.

## Avaliação

As mesmas rodadas do M13, no checkpoint final:

- T7 nos checkpoints, durante o treino;
- T3 e T4 na validação do `v6`, com resposta gerada, incluindo o controle falado e as cópias degradadas;
- T1 (MCR-Bench inteiro), com resposta gerada;
- T8 por faixa de confiança, como no M13 (seção 23 de `docs/resultados-finetuning.md`).

O MCR-Bench deixa de ter tarefa nunca vista para o M14: as três tarefas entram no treino. A comparação com o LoRA do artigo continua com os LoRAs (D54).

## Fixado antes do treino

- Vale o checkpoint final; não há escolha entre checkpoints.
- O M14 não concorre na regra D48. A comparação é com o M13 e com o M11, nas mesmas unidades da validação do `v6` e no MCR-Bench.
- O critério de sucesso: no AQA e no SER, o M14 não pode ouvir pior que o M13 sem descrição (diferença pareada com intervalo de 95% acima de −2 pontos na validação do `v6`). No VSC, a massa fora dos rótulos tem de ficar abaixo de 10% no checkpoint final, e a mentira escrita não pode custar mais que no M11 (89,2 com a mentira no MCR-Bench).

## Riscos

- **Memória.** O estado de treino do modelo inteiro (pesos e gradientes em fp32 e os dois momentos do Adam) ocupa cerca de 112 GB, ou 56 GB por GPU com duas GPUs, antes das ativações. O teste de entrada mede o pico. Se não couber, as opções são quatro GPUs (a QoS `complex` permite) ou a RTX PRO 6000 de 96 GB.
- **Fila.** São duas GPUs ao mesmo tempo, com a prioridade baixa da conta (só pelo uso recente). O job pode ficar horas na fila.
- **Confiança.** O ajuste do modelo inteiro tende a deixar o modelo confiante demais. Com `c` perto de 1, o item gêmeo deixa de pesar e o M14 vira um M11 do modelo inteiro. O registro do treino mostra a confiança média (`mean_confidence`), e a análise por faixas de confiança é a mesma do M13.
- **Esquecimento.** Com todos os pesos livres, o modelo pode piorar em perguntas fora do formato do treino. O `dev_seen` e o `dev_heldout` do `v2` medem isso; a tarefa nova que Luiz quer criar também.
- **Tempo.** Nunca foi medido. O único teste do modelo inteiro (job 18363) falhou antes do primeiro passo. O teste de entrada dá o tempo por passo, e o limite do job vem dele.
