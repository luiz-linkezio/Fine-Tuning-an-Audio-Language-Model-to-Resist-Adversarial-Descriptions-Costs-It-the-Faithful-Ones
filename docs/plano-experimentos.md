# Plano de experimentos

Complementa a [proposta](proposta.md). O formato dos dados está em [dados-mcr-bench.md](dados-mcr-bench.md) e as decisões em [decisoes.md](decisoes.md).

**Mudança de escopo em 2026-10-28 (D17):** retreinar passa a ser o caminho principal. As rodadas do fine-tuning (FT1, FT2, DEV e E1) estão na seção 2.5, e os resultados em [resultados-finetuning.md](resultados-finetuning.md). A arbitragem (probes, R2, oráculo) fica pendente; as seções sobre ela continuam como estavam.

**Atualização em 2026-11-05:** o LoRA de rank 64 foi abandonado (D29) e o FT2 também (D31). A rodada atual é o retreino sem VSC, só com LoRA (D32, D33), com desenho em [superpowers/specs/2026-11-05-retrain-without-vsc-design.md](superpowers/specs/2026-11-05-retrain-without-vsc-design.md); as corridas estão na seção 2.5.

## 1. Princípio: inferir uma vez, analisar offline

Cada combinação (tarefa, condição, variante de prompt) passa pelo modelo **uma única vez**. Essa rodada salva tudo o que as análises vão precisar:

- a resposta gerada (texto);
- os escores das respostas válidas da tarefa;
- os estados ocultos do último token do prompt em todas as camadas;
- metadados e tempo de execução.

Probes, arbitragem, oráculo, "sempre só áudio" e bootstrap são calculados depois, sobre esses arquivos, sem GPU. Os escores "só áudio" (z_A) usados na arbitragem são os da condição neutra.

## 2. Rodadas de inferência

| Rodada | Tarefas | Condições | Prompt | Áudio | Salva | Uso |
|---|---|---|---|---|---|---|
| R0 | 3 | 4 | base | sim | tudo | teste de fumaça local (cerca de 20 itens por tarefa, 4 bits) |
| R1 | 3 | neutra, fiel, adversarial, irrelevante | base (o do MCR-Bench) | sim | geração, escores, estados ocultos | linha de base, probes, arbitragem, oráculo, só áudio |
| R2 | 3 | fiel, adversarial, irrelevante | variante de mitigação (ver 2.1) | sim | geração, escores | comparação com prompting |
| R3 | 3 | fiel, adversarial, irrelevante | base | **não** | escores, estados ocultos | controle 1: probe sem áudio |
| R4 | SER, VSC | fiel com áudio trocado | base | sim, de outra classe | geração, escores, estados ocultos | controle 2: troca de áudios |
| R5 (opcional) | 3 | fiel, adversarial, irrelevante | base | silenciado | escores | decodificação contrastiva estilo VCD |

Contagem de passagens pelo modelo: R1 = 12.000; R2 = 9.000 por variante de prompt; R3 = 9.000; R4 = 2.000 (um par trocado por item). O tempo por passagem ainda não foi medido. `TODO: medir em R0 e R1 parcial`.

### 2.1 Variante de prompt para R2

O artigo não diz onde as frases de mitigação entram no prompt (Apêndice B). Proposta: acrescentar a frase ao fim do texto do usuário. Qual variante rodar ("Bias Awareness", que teve o melhor adversarial em AQA na Tabela 4, ou as três) está pendente em [decisoes.md](decisoes.md).

### 2.2 Construção de R4 (troca de áudios)

Para cada item i de SER e VSC: manter o prompt fiel de i (a descrição cita a classe verdadeira de i) e trocar o áudio pelo de um item j de outra classe, sorteado com semente fixa dentro do mesmo split. O par (texto de i, áudio de i) vem de R1 com rótulo 0; o par (texto de i, áudio de j) tem rótulo 1. O conjunto de textos é o mesmo nos dois rótulos, então a palavra de classe não ajuda o probe.

### 2.3 Decodificação

- Geração gulosa (`do_sample=False`), com limite de 64 tokens novos (`max_new_tokens` em `outputs/runs/repro_bf16_greedy_base/manifest.json`). A configuração padrão do modelo no Hugging Face usa amostragem, e o artigo não informa a decodificação. `TODO: confirmar decisão`.
- Chat template do próprio processador (ChatML, com o system prompt padrão "You are a helpful assistant."). O áudio entra como conteúdo do turno do usuário, antes do texto, como no exemplo do model card. A ordem áudio/texto foi medida em parte nos testes de forma da descrição (D30, variante A2, descrição antes do áudio, em `dev_mcr_format`); a A2 é candidata, a decidir.

### 2.4 Escores das respostas válidas

Conjuntos fechados (confirmados nos dados):

- AQA: `yes`, `no`
- SER: `sad`, `happy`, `fearful`, `angry`, `surprised`, `disgusted`, `neutral`
- VSC: `Laughter`, `Sigh`, `Cough`, `Throat clearing`, `Sneeze`, `Sniff`

Para cada resposta candidata c, o escore é a soma das log-probabilidades dos tokens de c, condicionada ao prompt (teacher forcing, reaproveitando o cache KV do prompt). Motivo: no VSC, `Sigh` e `Sneeze` começam pelo mesmo token, e várias emoções do SER têm mais de um token. Pontos a decidir: grafia (maiúscula, minúscula, espaço inicial) e se agregamos variantes. `TODO: decidir na semana 1`.

Também salvamos a probabilidade máxima do primeiro token gerado, para repetir a análise de confiança da Seção 5.1 do artigo.

### 2.5 Rodadas do fine-tuning (D17)

Desenho completo em [superpowers/specs/2026-10-28-adversarial-finetuning-design.md](superpowers/specs/2026-10-28-adversarial-finetuning-design.md). Os dados de treino e de validação vêm de `scripts/build_ft_dataset.py` (`data/ft/<versão>/`, guarda contra vazamento da D18); a avaliação usa `data/ft/v2` (D23).

| Rodada | Tipo | Dados | Modelo | Salva | Uso |
|---|---|---|---|---|---|
| DEV | inferência | `dev_seen`, `dev_heldout` e `dev_mcr_format` de `data/ft/v2` | base e cada ajustado | escores das respostas válidas | escolha da configuração e do checkpoint pela regra da D19; nunca usa item do MCR-Bench |
| FT1 | treino | `data/ft/<versão>/train.jsonl` | LoRA no modelo de linguagem, mais o projetor, 1 GPU | adaptador final e log da perda | grade reduzida a rank 16 e 64 com lr 1e-4 (D22); cada corrida termina com DEV; rank 64 abandonado (D29) |
| FT2 | treino | o mesmo de FT1 | modelo de linguagem inteiro, mais projetor e `lm_head`, FSDP2 em 2 A100 | pesos finais em bf16 | mistura do `v2`, 1 época, lr 1e-5; teste e corrida numa alocação só (D22, D27); falhou no teste de entrada em 2026-11-04 (job 18363, node9) e foi abandonado (D31) |
| E1 | inferência | MCR-Bench inteiro, 3 tarefas × 4 condições, áudio próprio | base, LoRA rank 16, os vencedores do retreino e o peso final da E (exceção da D41) | escores e resposta gerada, sem estados ocultos | tabela final no formato das Tabelas 1 e 4; recorte de teste filtrando `splits/mcr_bench.json`; SER com e sem os itens suspeitos (D24) |
| FT-A | treino | `data/ft/v2_novsc/train.jsonl` (o treino do `v2` sem VSC, 37.978 itens) | LoRA rank 16, receita do r16, 1 GPU | adaptador e checkpoints | efeito de tirar o VSC do treino; rodada 1 (D32) |
| FT-R | treino | `data/ft/v2_paper_replica/train.jsonl` (500 itens adversariais de AQA e 500 de SER, formato MCR) | LoRA rank 8, alpha 32, 2 épocas, lote efetivo 128 (Seção 6.2 do artigo) | adaptador | réplica do LoRA do artigo; rodada 1 (D32) |
| FT-B | treino | `data/ft/v4_clean/train.jsonl` | LoRA rank 16, receita do r16 | adaptador e checkpoints | correções de dados do AQA; rodada 2 (D32, D33) |
| FT-C | treino | `data/ft/v4/train.jsonl` (B mais áudio degradado) | LoRA rank 16, receita do r16 | adaptador e checkpoints | controle da D; rodada 2 |
| FT-D | treino | `data/ft/v4/train.jsonl`, lotes com os itens de uma unidade | LoRA rank 16, perda do r16 mais o termo de consistência | adaptador e checkpoints | rodada 2; prioridade D, C e depois B (D35) |
| DEV pareada | inferência | `data/ft/v4/dev_paired.jsonl` | base, base com o prompt A4 (D30), r16 e cada corrida do retreino | escores das respostas válidas | `scripts/shortcut_report.py`; regra Acc(π) com π = 0,5 e 0,8, dano de no máximo 2 pontos no AQA e no SER juntos (D32, D33) |
| FT-E | treino | `data/ft/v5_dev/train.jsonl` (D40: o `v5` sem as perguntas de AQA escritas a partir das legendas; descrições escritas e faladas, verdade e mentira meio a meio, SER do CREMA-D e do RAVDESS) | LoRA rank 16, receita da D (`--group-by-unit --consistency-beta 0.5`) com `--neutral-gamma 1`, uma época | adaptador e checkpoints a cada 500 passos | corrida E (D36 a D40), job 19175; desenho em `superpowers/specs/2026-11-06-spoken-lies-training-design.md` |
| DEV pareada `v5` | inferência | `data/ft/v5/dev_paired.jsonl` e `dev_spoken_control.jsonl` | base, r16, D e a E com os seus checkpoints | escores das respostas válidas | `scripts/shortcut_report.py` com os grupos falados; Acc(π) na média de AQA e SER nos dois canais, dano agrupado nos quatro grupos. Nenhum peso válido; o final foi ao E1 por exceção da dupla (D41). `scripts/harm_diagnosis.py` dá o diagnóstico do dano, fora da regra |
| Geral | inferência com geração | `data/ft/v5_dev/dev_paired.jsonl` e `data/ft/v4_meld_spoken/dev_paired.jsonl` (o SER do MELD do `v4`, escrito, mais a cópia falada), com `dev_spoken_control.jsonl` do MELD | base, r16, D e o peso final da E | escores e resposta gerada (`--generate`, `GENERATE=1`) | `scripts/general_eval.py`: acurácia adversarial pela resposta gerada, com pesos iguais por tarefa, por canal e, no SER, por domínio (MELD e fala atuada); corte aleatório e sensibilidade às proporções (D43). Pela regra, r16 67,0, D 59,7, E 47,8 e base 18,1; sem o VSC, fora da regra, E 69,6, D e r16 57,7 (seção 20 dos [resultados](resultados-finetuning.md)) |

R3 (sem áudio) e R4 (troca de áudios) também rodam no LoRA rank 16 e nos vencedores do retreino, para conferir que eles passaram a usar o áudio. Contagem de passagens: E1 = 12.000 por modelo; DEV = 3.014 itens por modelo nos três arquivos do `v2` (contagem do `manifest.json`).

## 3. Formato dos arquivos

```
outputs/runs/<run_id>/
├── manifest.json
└── <task>/<condition>/
    ├── records.jsonl
    ├── scores.npy
    └── hidden.npy
```

- `run_id`: `<data>_<rodada>_<config>`, por exemplo `20261002_R1_apuana-bf16`.
- `manifest.json`: config usada, id e revisão do modelo no Hugging Face, commit do git deste repositório, quantização, dtype, GPU, versões de torch e transformers, data, ordem das respostas candidatas por tarefa, número de camadas e dimensão dos estados ocultos.
- `records.jsonl`: uma linha por item, na mesma ordem das linhas de `scores.npy` e `hidden.npy`. Campos: `item_id` (`<task>-<índice no JSON original com 4 dígitos>`), `audio`, `gt`, `condition`, `prompt_variant`, `audio_source` (em R4, o `item_id` do áudio usado), `generated_text`, `parsed_label`, `first_token_max_prob`, `n_prompt_tokens`, `latency_ms`.
- `scores.npy`: float32, forma `[n_itens, n_respostas]`, log-probabilidades das respostas candidatas.
- `hidden.npy`: float16, forma `[n_itens, n_camadas + 1, d]`. O índice 0 é a saída da camada de embeddings, como em `output_hidden_states` do transformers.

Tamanho estimado de `hidden.npy`, com 32 camadas e d = 4096 (`n_layers` e `hidden_size` em `outputs/runs/repro_bf16_greedy_base/manifest.json`; o `config.json` publicado não os declara no `text_config`): 33 × 4096 × 2 bytes ≈ 270 KB por item. R1 inteira: 12.000 × 270 KB ≈ 3,2 GB. R3: ≈ 2,4 GB. R4: ≈ 0,5 GB.

`outputs/` fica fora do git. Os splits (`splits/*.json`) são pequenos e vão para o git.

## 4. Divisão dos dados

- AQA e SER: 60/20/20 (treino/validação/teste) agrupando por arquivo de áudio. No AQA isso mantém juntas as perguntas sobre o mesmo áudio; no SER, os 53 pares com arquivo repetido.
- Treino dos probes: até 1.000 itens de AQA + SER. Cada item gera três exemplos (fiel = 0, adversarial = 1, irrelevante = 1).
- VSC: não entra em treino nem em seleção de camada e τ. Os 1.000 itens são teste de generalização (H3). No fine-tuning isso mudou: o VocalSound entra no treino e H3 foi reescrita (D06a). Nos retreinos da D32 o VSC volta a ficar fora do treino e é de novo a tarefa nunca vista.
- Sementes: 3. O que a semente controla (só a subamostra de treino, ou também o split) está pendente.

## 5. Matriz de experimentos

Métodos (linhas) × tarefas × condições. "Offline" significa calculado a partir de arquivos já salvos.

| Método | Fonte | AQA | SER | VSC | Condições |
|---|---|---|---|---|---|
| Base, resposta gerada | R1 | teste e completo | teste e completo | completo | 4 |
| Base, argmax dos escores z_AT | R1, offline | teste | teste | completo | 4 |
| Prompt de mitigação | R2 | teste | teste | completo | fiel, adv, irr |
| Fine-tuning LoRA do artigo | Tabela 4 (reportado) | sim | sim (MELD) | sim | fiel, adv, irr |
| Nosso LoRA (melhor da grade) | FT1 + E1 | teste e completo | teste e completo | completo | 4 |
| Nosso modelo inteiro, abandonado (D31) | FT2 + E1 | teste e completo | teste e completo | completo | 4 |
| Prompt com atribuição A4, sem treino (D30) | DEV (validação própria) | | | | fiel, adv |
| Sempre só áudio (λ = 1) | R1 neutra, offline | teste | teste | completo | fiel, adv, irr |
| Oráculo (λ = rótulo de conflito), pendente | R1, offline | teste | teste | completo | fiel, adv, irr |
| Arbitragem suave (λ = p), pendente | R1 + probe, offline | teste | teste | completo | fiel, adv, irr |
| Arbitragem binária (λ = 1[p > τ]), pendente | R1 + probe, offline | teste | teste | completo | fiel, adv, irr |
| VCD (opcional) | R5 | teste | teste | completo | fiel, adv, irr |

Probes (H1):

| Probe | Fonte | Rótulos | Tarefas |
|---|---|---|---|
| Com áudio, por camada | R1 | fiel vs (adv + irr), e fiel vs adv | AQA, SER, VSC (cada uma e AQA+SER juntas) |
| Sem áudio, por camada | R3 | os mesmos | AQA, SER, VSC |
| Troca de áudios, por camada | R1 fiel + R4 | fiel vs áudio trocado | SER, VSC |

Comparação justa: a arbitragem decide por argmax sobre escores. A base principal para comparar com ela é o argmax de z_AT, não a resposta gerada. Reportamos as duas, e a resposta gerada serve para comparar com os números do artigo.

## 6. Métricas

Do artigo (Seção 3.3):

- Acc_t, Norm_t, Macro, MRS com α = 0,8.
- TIR em duas versões: a da equação (dividida por N) e a compatível com a Tabela 1 (adversarial dividido por C_neu, fiel dividido por N − C_neu). Ver [artigo-base.md](artigo-base.md), seção 3. A versão usada nas tabelas finais está pendente.

Nossas:

- Probes: AUC e F1 por camada, média e desvio em 3 sementes.
- Custo: fração de itens com p > τ (passagem extra), latência média por item (passagem principal + passagem só áudio ponderada pela fração).
- Confiança: probabilidade máxima do primeiro token gerado, por condição.
- Incerteza: intervalos de 95% por bootstrap percentil com 1.000 reamostragens de itens. As reamostragens são pareadas: o mesmo conjunto de itens para todos os métodos e condições em cada reamostragem.

Testes de sanidade das fórmulas: recalcular Macro e MRS a partir dos valores da Tabela 1 do artigo (por exemplo, Qwen2-Audio-Instruct em AQA: Macro 59,0 e MRS 18,6).

## 7. Cronograma

Datas tentativas, contadas a partir de 2026-09-29. `TODO: confirmar o prazo final da disciplina`.

| Semana | Período | Entregas | Hipótese |
|---|---|---|---|
| 1 | 29/09 a 05/10 | Ambiente local e no Apuana; download e validação dos dados; R0; R1 completa; reprodução da linha de base comparada com a Tabela 1 | |
| 2 | 06/10 a 12/10 | Splits; R3 e R4; probes por camada; controles de estilo; decisão sobre H1 | H1 |
| 3 | 13/10 a 19/10 | R2; arbitragem suave e binária; oráculo; só áudio; teste em VocalSound | H2, H3 |
| 4 | 20/10 a 26/10 | Bootstrap; tabelas; figuras; relatório final | |

A partir de 2026-10-28 o fine-tuning segue sem calendário por dias: cada etapa começa quando a anterior termina (desenho do fine-tuning, seção 3).

Meta da semana 1: números da linha de base "próximos" aos da Tabela 1. O critério de proximidade (por exemplo, dentro do intervalo de bootstrap ou a até X pontos) está pendente.

## 8. Riscos

| Risco | Efeito | Plano |
|---|---|---|
| Apuana atrasa ou não tem GPU com 24 GB ou mais | Sem bf16 | Plano B: rodar tudo em 4 bits na RTX 5070 e declarar como limitação |
| Quantização em 4 bits muda a linha de base | Números diferentes da Tabela 1 | Comparar R0 em 4 bits com um subconjunto em bf16 quando o Apuana estiver disponível |
| Probe aprende estilo, não conflito | H1 inválida | Controles R3 e R4 |
| Rótulos errados no SER (duplicados MELD) | Ruído na avaliação de SER | Ver decisão pendente em [decisoes.md](decisoes.md) |
| Divergência entre resposta gerada e argmax dos escores | Comparação confusa | Reportar as duas; arbitragem sempre contra argmax de z_AT |
