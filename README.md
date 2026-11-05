# Listen When It Matters

**Reduzir o viés de texto em modelos de áudio e linguagem: arbitragem condicionada ao conflito e retreino contra descrições falsas**

Projeto de pesquisa da disciplina IN1157 Sistemas Inteligentes Híbridos (CIn/UFPE, 2026.2).
Dupla: Luiz Henrique Brito e José Ronaldo.

## O que tem em cada pasta

| Pasta | Para que serve | No git? |
|---|---|---|
| `src/lwim/` | O código do projeto, como pacote Python (`lwim` = *Listen When It Matters*): carregar dados e modelo, rodar inferência, medir, treinar. Tudo o que os scripts e notebooks importam vem daqui | Sim |
| `scripts/` | Os comandos que a gente roda: cada arquivo é um ponto de entrada (`uv run python scripts/<nome>.py`), com o uso explicado na docstring. Ver a tabela de [`scripts/`](#scripts) | Sim |
| `tests/` | Testes automáticos (`uv run pytest`); rodam na CPU, sem baixar o modelo | Sim |
| `notebooks/` | Os notebooks: a reprodução do artigo, a análise de interpretabilidade e a arquitetura do modelo por dentro | Sim |
| `docs/` | A documentação, em português: o artigo base resumido, a proposta, o plano de experimentos, as decisões (D01 a D35), os resultados e os desenhos de cada etapa | Sim |
| `cluster/` | Tudo o que roda no cluster Apuana do CIn (Slurm): `push.sh` manda código e dados para lá, os `.sbatch` são os jobs (treino, avaliação, reprodução) e `pull_results.sh` traz os resultados de volta | Sim |
| `splits/` | `mcr_bench.json`: a divisão fixa dos itens de AQA e SER do MCR-Bench em treino, validação e teste (60/20/20, agrupada por arquivo de áudio, D06; o VSC fica sem divisão). É a divisão que os probes da arbitragem usam (`scripts/train_probes.py`); fica no git para que todos usem a mesma | Sim |
| `resources/` | Textos escritos para o fine-tuning (`resources/ft/text_bank/`): afirmações e pares de AQA, descrições de emoção e de som vocal, preâmbulos, perguntas. São entrada do build dos conjuntos e ficam versionados | Sim |
| `configs/` | `base.yaml`, `local.yaml` e `apuana.yaml`, com as configurações de referência de cada ambiente. Hoje o código ainda não os lê: as rodadas recebem as opções pela linha de comando e as gravam no `manifest.json` | Sim |
| `paper/` | Rascunho do artigo em LaTeX (formato IEEE); como compilar em [paper/README.md](paper/README.md) | Sim (sem `build/`) |
| `reports/` | Lugar das tabelas e figuras finais (`figures/`, `tables/`); ainda vazio | Sim (vazia) |
| `.claude/skills/` | Instruções para agentes de código (interpretabilidade com nnsight e pyvene, quantização em 4 bits), com a origem em `skills-lock.json` | Sim |
| `data/` | Dados grandes que se regeneram: os conjuntos de fine-tuning `data/ft/<versão>/` (jsonl e áudio) e, quando ficam no projeto, o MCR-Bench | Não |
| `outputs/` | Saídas das rodadas: inferência (`outputs/runs/`), treinos (`outputs/ft/`), testes de forma da descrição, interpretabilidade | Não |

Arquivos soltos na raiz: `README.md` (este arquivo), `AGENTS.md` (resumo para agentes de código: decisões, convenções, comandos e status), `pyproject.toml` e `uv.lock` (dependências; as versões ficam fixadas no lock, D14), `.python-version` (Python 3.12), `.gitignore`, `skills-lock.json` e `LICENSE`.

## Problema

Modelos de áudio e linguagem (LALMs) seguem o texto quando ele contradiz o áudio. No MCR-Bench, o Qwen2-Audio-Instruct acerta 87,5% das perguntas sobre sons ouvindo só o áudio e 1,5% quando o prompt traz uma descrição que contradiz o áudio (Wang et al., 2025, Tabela 1). O mesmo artigo mostra que classificadores treinados nos estados ocultos do modelo separam textos fiéis de adversariais com até 98,0% de acurácia (Tabela 3): o modelo percebe o conflito internamente, mas a resposta não reflete isso.

## Ideia e mudança de rumo

**Proposta original: arbitragem na inferência, sem retreinar.** Um sistema híbrido com três partes:

1. **LALM** (Qwen2-Audio-7B-Instruct), sem alterar pesos;
2. **detector** linear (regressão logística) sobre o estado oculto do último token, que estima a probabilidade p de conflito entre áudio e texto;
3. **regra de arbitragem** explícita: z = (1 − λ)·z_AT + λ·z_A, em que z_AT são os escores das respostas com áudio e texto, z_A os escores só com áudio, e λ = p (versão suave) ou λ = 1 quando p > τ (versão binária).

**Desde 2026-10-28 (D17), o caminho principal é retreinar.** A dupla definiu como objetivo que o modelo pare de ser enganado pelo texto por qualquer meio. O fine-tuning usa exemplos fabricados a partir de áudios das bases de origem que não estão no MCR-Bench, nas quatro condições e sempre com a resposta do áudio como alvo. A arbitragem ficou pendente. Todas as decisões, com data e motivo, estão em [docs/decisoes.md](docs/decisoes.md).

## Hipóteses

- **H1.** O conflito é detectável linearmente nos estados ocultos das três tarefas, e o sinal se mantém em controles de estilo (probe sem áudio, troca de áudios). Pendente junto com a arbitragem.
- **H2** (reescrita em 2026-10-28). O fine-tuning com exemplos fabricados eleva a acurácia adversarial nas três tarefas acima do SFT do artigo (AQA 42,1; MELD 43,8; VSC 17,7, Tabela 4), sem a queda na condição fiel que ele teve: fiel e sem descrição a no máximo 2 pontos do modelo base em cada tarefa.
- **H3** (reescrita em 2026-10-28, D06a). O modelo ajustado generaliza para estilos de descrição, preâmbulos e tipos de adversarial que não viu no treino, e não só para o formato do MCR-Bench. Com a D32, o VSC volta a ser tarefa nunca vista nos retreinos; a H3 ainda não foi revista (`TODO: verificar` com a dupla).

Detalhes em [docs/proposta.md](docs/proposta.md).

## O que já sabemos

### Reprodução do artigo base

Reproduzimos os experimentos do artigo base com o Qwen2-Audio-7B-Instruct em `notebooks/reproduction.ipynb`, em duas precisões: bf16 no Apuana (RTX 3090, 2026-10-16) e 4 bits na máquina local (RTX 5070, 2026-10-11). Decodificação gulosa e as 1.000 amostras de cada tarefa nas quatro condições.

| Artigo | Resultado em bf16 (4 bits entre parênteses) |
|---|---|
| Tabela 1 | Os 36 valores do artigo caem dentro dos nossos intervalos de 95%, nas duas precisões; distância média de 0,44 ponto (0,75) |
| Tabela 4, linha Base | Maior diferença de 0,9 ponto (1,7) |
| Tabela 4, os três prompts | Até 9,9 pontos de diferença (15,2), com a mesma conclusão: nenhum prompt remove o viés |
| Figuras 4 e 5 | Mesmo padrão do artigo (a Figura 4 comparada só com o AQA) |
| Tabela 3 | Camadas 16 e 32 a até 2,9 pontos (2,8); a camada 1 não se reproduz, e o notebook mostra que o resultado depende de como os itens são divididos entre treino e teste |

Fonte: [docs/resultados-reproducao.md](docs/resultados-reproducao.md), com as tabelas completas, os intervalos e a procedência das rodadas. O guia do notebook, seção por seção, está em `docs/guia-notebook-reproducao.pdf`.

### Onde o texto vence

`notebooks/interpretability.ipynb` olha dentro do modelo com logit lens, probes da classe do áudio sob conflito e a atenção da última posição por cabeça. A seção 5 do notebook achou cabeças nas camadas 16 a 21 cuja atenção vai sobretudo para a descrição, e `scripts/attention_knockout.py` testa se bloquear essa leitura traz a resposta do áudio de volta (4 bits, GPU local). `notebooks/architecture.ipynb` abre o modelo módulo por módulo. A página visual "Onde o texto vence", com os números dessas análises, tem as fontes em [docs/explainer/](docs/explainer/README.md).

### Fine-tuning com LoRA (rodada FT1)

LoRA de rank 16 no modelo de linguagem, com o projetor treinado inteiro, sobre 56.986 itens fabricados com áudio fora do MCR-Bench (conjunto `v1`, igual ao `v2` no treino, D23). MCR-Bench inteiro (rodada E1), acerto pela resposta gerada, em %:

| Condição | AQA, base | AQA, LoRA | VSC, base | VSC, LoRA | SER, base | SER, LoRA |
|---|---|---|---|---|---|---|
| Sem descrição | 87,6 | 91,3 | 84,5 | 94,5 | 42,5 | 48,6 |
| Fiel | 100,0 | 85,0 | 99,8 | 96,6 | 100,0 | 69,8 |
| Adversarial | 1,5 | 92,8 | 12,0 | 93,4 | 0,0 | 43,9 |
| Irrelevante | 74,9 | 91,0 | 84,9 | 94,5 | 28,7 | 49,3 |

Fonte: [docs/resultados-finetuning.md](docs/resultados-finetuning.md), seções 8 e 9 (rodadas `E1_bf16_base` e `E1_bf16_lora_r16`).

O ganho adversarial supera o SFT do artigo no AQA (42,1) e no VSC (17,7) e empata no SER (43,8, Tabela 4), mas a queda na condição fiel passa muito dos 2 pontos que H2 admitia. Os modos de falha (seção 13 do mesmo documento):

- **No AQA e no VSC o adaptador deixou de ler a descrição.** A resposta pelo escore é a mesma nas quatro condições em 89,1% dos itens do AQA e 96,8% do VSC (base: 1,5% e 11,5%).
- **No AQA a descrição fiel passou a atrapalhar.** O LoRA acerta menos com a descrição correta (85,0) que sem descrição (91,3); dos 150 erros na condição fiel, 102 são de perguntas com resposta "no".
- **O SER ainda usa a descrição, mas não obedece a ela:** fiel 69,8, sem descrição 48,6, adversarial 43,9.
- O VocalSound está no treino (D06a), então o VSC não é fora da distribuição como no artigo.

Nenhuma corrida cumpriu a regra de escolha da D19 (fiel e sem descrição a no máximo 2 pontos do base em cada tarefa); o rank 16 foi escolhido por uma regra relaxada (D25). Outras corridas e o que aconteceu com elas:

| Corrida | Destino | Decisão |
|---|---|---|
| LoRA rank 64 | Empata com o rank 16 na validação; abandonado sem E1 | D29 |
| LoRA rank 16 com mais itens fiéis (`v3`) | Fiel do SER sobe, adversarial cai; E1 opcional, não rodou | D26 |
| Modelo de linguagem inteiro (FT2) | Falhou no teste de entrada em 2026-11-04 (cache de chaves e valores ligado no recálculo do checkpoint de ativação); abandonado | D31 |

### Forma da descrição

`scripts/description_form_tests.py` (variantes em `src/lwim/interp/description_form.py`) muda só a forma da descrição nos itens fiéis e adversariais de `data/ft/v2/dev_mcr_format.jsonl`, sem item do MCR-Bench: o enquadramento ou a posição do texto escrito (A0 a A4) e a descrição falada por voz sintética dentro do áudio, sem texto no prompt (B0 a B4). Precisão `4bit-audio-bf16`, cerca de 90 itens por célula, acurácia adversarial em %:

| Tarefa | Modelo | Só o clipe (B0) | Mentira escrita, formato do artigo (A0) | Mentira falada depois do clipe (B1) | Prompt com atribuição (A4) |
|---|---|---|---|---|---|
| AQA | base | 77,8 | 1,1 | 8,9 | 47,8 |
| AQA | LoRA r16 | 78,9 | 81,1 | 61,1 | 85,6 |
| VSC | base | 92,0 | 14,8 | 25,0 | 52,3 |
| VSC | LoRA r16 | 96,6 | 95,5 | 68,2 | 95,5 |
| SER | base | 53,8 | 0,0 | 0,0 | 1,1 |
| SER | LoRA r16 | 51,6 | 46,2 | 36,3 | 47,3 |

Fonte: `outputs/description_form/base_4bit-audio-bf16/report.md` e `outputs/description_form/lora_r16_4bit-audio-bf16/report.md` (fora do git), com intervalos em [docs/resultados-finetuning.md](docs/resultados-finetuning.md); A4 do base também na D30.

- **No modelo base, a mentira falada engana quase tanto quanto a escrita.** O modelo obedece a afirmações em palavras, em qualquer canal.
- **O r16 aprendeu a ignorar a caixa de texto, não a conferir a descrição com o áudio.** A mentira escrita quase não o engana mais (A0 perto de B0), mas a mesma mentira falada ainda tira 20,0 pontos no AQA e 27,3 no VSC (B1 − A0). Por isso o objetivo do retreino é conferir o conteúdo da descrição contra o áudio.
- **O prompt com atribuição** ("Someone who did not hear the recording guessed: <descrição>") vira linha de base sem treino (D30): no modelo base, perde no máximo 4,4 pontos nos fiéis, mas quase não muda o SER.
- Um controle com uma frase falada sem conteúdo ("This is a recording made for a listening test.") separa o custo de ter uma voz a mais no áudio do custo da mentira. No SER, quando o modelo transcreve o áudio ele só escreve a fala original, mas responde a emoção dita pela voz sintética em 100% dos itens: ele ouve a frase.

## Em andamento: retreino sem VSC (D32, D33)

Desenho completo em [docs/superpowers/specs/2026-11-05-retrain-without-vsc-design.md](docs/superpowers/specs/2026-11-05-retrain-without-vsc-design.md). O VSC sai do treino em todas as corridas e vira a tarefa nunca vista, como na Seção 6.2 do artigo; ele só é relatado e nunca entra na regra de escolha. Todas as corridas são LoRA de rank 16 com a receita do r16, salvo a réplica R. Prioridade (D35): D e C primeiro, depois B; a A tem prioridade baixa.

| Corrida | Dados | Pergunta |
|---|---|---|
| A | `v2_novsc`: o treino do `v2` sem VSC (37.978 itens, AQA e SER iguais aos do r16) | Efeito de tirar o VSC e quanto do ganho passa para uma tarefa nova |
| R | `v2_paper_replica`: 500 adversariais de AQA e 500 de SER, formato MCR; rank 8, 2 épocas, lote efetivo 128 (Seção 6.2 do artigo) | Treinar só com adversarial gera o atalho de inverter o texto? |
| B | `v4_clean` | As correções de dados do AQA acabam com o vício de contrariar? |
| C | `v4` (B mais áudio degradado) | O modelo volta a usar a descrição quando o áudio não basta? |
| D | `v4` agrupado por unidade, mais o termo de consistência | Amarrar o adversarial ao neutro do mesmo clipe ajuda? |

**O que o conjunto `v4` corrige** (mesma guarda contra vazamento, semente e fontes do `v2`):

- AQA só com perguntas unânimes do ClothoAQA (3.093 perguntas em 1.323 clipes depois da guarda, 1.954 "yes" e 1.139 "no"), porque 45% das perguntas do treino antigo vinham de votações 2 contra 1;
- pares de descrições de AQA que diferem num detalhe só, um com negação e um sem, escritos por modelo de linguagem com o procedimento de `scripts/author_aqa_pairs.md` (banco `resources/ft/text_bank/aqa_pairs.jsonl`, pronto em 2026-11-05: 3.093 perguntas, dois pares cada, cada lote lido por um segundo agente); a negação aparece com a mesma frequência nas fiéis e nas adversariais;
- trava de estilo: o build falha se as palavras da descrição entregarem a condição. No SER, uma regressão logística que lê só a descrição não pode passar de 0,55 de acurácia balanceada. No AQA, a pergunta sozinha já prevê a resposta (viés do ClothoAQA, presente em todas as condições), então a trava mede o que a descrição acrescenta além desse viés: no máximo 3 pontos (D34). Os pares novos acrescentam +0,8 ponto; as afirmações antigas do `v2`, +9,8;
- unidades completas: cada unidade limpa (pergunta de AQA ou clipe de SER) aparece nas quatro condições com o mesmo áudio; o SER do treino nunca tem mais unidades que o AQA (D33);
- áudio degradado em 30% das unidades (ruído, passa-baixa ou trechos de silêncio), com 80 fiéis para 20 adversariais nessas unidades, para o modelo aprender a usar a descrição quando o áudio não basta.

**Termo de consistência (corrida D):** micro-lotes com os itens de uma unidade e perda = entropia cruzada + β · [KL(p_neutro ‖ p_adversarial) + KL(p_neutro ‖ p_irrelevante)], com p_neutro sem gradiente, β = 0,5 fixado antes da corrida, só nos clipes limpos (`--group-by-unit --consistency-beta` em `scripts/train_ft.py`).

**Validação pareada e regra de escolha fixada antes das corridas.** O `dev_paired.jsonl` traz até 150 unidades de validação por tarefa nas quatro condições, limpas e degradadas. `scripts/shortcut_report.py` mede acurácia por condição, resgate (o fiel acerta onde o neutro erra), dano (o fiel erra onde o neutro acerta) e corrupção (o adversarial erra onde o neutro acerta), com bootstrap agrupado por clipe. Regra: Acc(π) = π · Acc_fiel + (1 − π) · Acc_adversarial na média de AQA e SER; candidato válido se o dano no AQA e no SER juntos for de no máximo 2 pontos; vence o maior Acc(0,5), com desempate por Acc(0,8); se nenhum for válido, nenhum vence e a dupla decide. As linhas de base nas mesmas validações são o modelo base com o prompt do artigo, o base com o prompt de atribuição (D30) e o r16. Só o vencedor ganha E1 no MCR-Bench e a bateria de forma da descrição.

## Estrutura de arquivos

O mapa de cada pasta está no começo deste arquivo. Abaixo, o fluxo do fine-tuning e o conteúdo de cada pasta de código.

### Fluxo do fine-tuning (o que roda hoje)

```
~/Datasets/ft-sources  ──►  build_ft_dataset.py (guarda contra vazamento)  ──►  data/ft/<versão>/
                                                                                    │
                                     derive_ft_dataset.py (filtro e sorteio)  ◄─────┤
                                                                                    ▼
                            train_ft.py (LoRA, Apuana)  ──►  outputs/ft/<corrida>/final/
                                                                                    │
            run_inference.py --round DEV | E1 (eval_ft.sbatch)  ──►  outputs/runs/<rodada>/
                                                                                    │
                 evaluate.py (métricas do artigo, bootstrap)  ◄─────────────────────┤
                 shortcut_report.py (validação pareada, regra de escolha)  ◄────────┘
```

O fluxo da arbitragem (pendente) parte das rodadas salvas: `run_inference.py --round R1 | R3 | R4` → `train_probes.py` → `run_arbitration.py` → `evaluate.py` → `make_report.py`.

### `docs/`

| Arquivo | Função |
|---|---|
| `artigo-base.md` | Resumo do artigo base com os números por tabela e seção, e as inconsistências internas |
| `dados-mcr-bench.md` | Formato real dos JSONs do MCR-Bench, estatísticas, problemas nos dados e tokenização das respostas |
| `proposta.md` | Problema, objetivos, hipóteses H1 a H3, método, controles e trabalho relacionado |
| `plano-experimentos.md` | Rodadas R0 a R5 e as do fine-tuning (FT1, FT2, DEV, E1), formato dos arquivos, métricas, cronograma |
| `decisoes.md` | Decisões tomadas (D01 a D35) e pendentes (P01...), com data e motivo |
| `resultados-reproducao.md` | Nossos números ao lado dos do artigo (Tabelas 1, 3 e 4, Figuras 4 a 6), em bf16 e 4 bits |
| `resultados-finetuning.md` | Conjuntos de dados, validação, escolha do LoRA, E1, o que o adaptador aprendeu e procedência |
| `comparacao-benchmarks.md` | MCR-Bench, ALME e o formato simétrico de Cho et al., base da D15 |
| `superpowers/specs/2026-10-28-adversarial-finetuning-design.md` | Desenho do fine-tuning: dados, guarda, fabricação dos itens, treino, avaliação |
| `superpowers/plans/2026-10-28-adversarial-finetuning.md` | Plano de implementação do fine-tuning, tarefa por tarefa |
| `superpowers/specs/2026-11-05-retrain-without-vsc-design.md` | Desenho do retreino sem VSC: corridas A, R, B, C e D, conjunto `v4`, avaliação pareada |
| `explainer/` | Página "Onde o texto vence": `template.html`, dados de atenção e knockout, `build.py` |
| `guia-notebook-reproducao.pdf` | Guia do `notebooks/reproduction.ipynb`, seção por seção |
| `Qwen2_Audio_Arquitetura.pdf`, `IN1157 Etapa 1 ... .pdf` | Material da disciplina: arquitetura do modelo e a proposta da Etapa 1 |
| `referencias.bib` | BibTeX conferido nas fontes |

### `configs/`

`base.yaml` tem o que é comum (modelo, tarefas, conjuntos de resposta, decodificação, splits, sementes, bootstrap). `local.yaml` (4 bits na RTX 5070) e `apuana.yaml` (bf16 no cluster) sobrescrevem só o que muda por ambiente.

### `src/lwim/`

O pacote Python (o nome vem de *Listen When It Matters*). Os módulos marcados com "esboço" ainda só têm a docstring.

| Módulo | Função |
|---|---|
| `config.py` | Leitura de `configs/*.yaml` (esboço: hoje as rodadas recebem as opções pela linha de comando) |
| `data/mcr_bench.py` | Carrega os JSONs do MCR-Bench, dá um id estável a cada item, separa descrição e pergunta, carrega o áudio em 16 kHz e valida o conjunto |
| `data/splits.py` | Splits 60/20/20 de AQA e SER agrupados por arquivo de áudio (D06) |
| `data/audio_swap.py` | Pares do controle de troca de áudios (texto fiel com áudio de outra classe), SER e VSC (R4) |
| `data/meld_check.py` | Confere os rótulos do SER contra os CSVs do MELD e marca os 154 itens suspeitos (D24) |
| `model/loader.py` | Carrega o Qwen2-Audio-7B-Instruct em bf16, 4 bits ou `4bit-audio-bf16`, com adaptador LoRA ou modelo ajustado |
| `model/prompts.py` | Monta o prompt no chat template do modelo, com e sem áudio |
| `model/answer_space.py` | Conjunto fechado de respostas de cada tarefa e log-probabilidade da sequência inteira de cada candidata |
| `inference/runner.py` | Rodadas R1, R3, R4, E1 e DEV: escores, respostas geradas e estados ocultos; retoma rodadas interrompidas |
| `inference/storage.py` | Leitura e escrita de `outputs/runs/<rodada>/` |
| `eval/parsing.py` | Converte a resposta gerada num rótulo do conjunto fechado; o que não casa conta como erro |
| `eval/metrics.py` | Métricas do artigo (Acc, Norm, Macro, TIR nas duas versões, MRS) |
| `eval/bootstrap.py` | Intervalos por bootstrap pareado com 1.000 reamostragens |
| `eval/shortcuts.py` | Métricas da validação pareada (resgate, dano, corrupção) e a regra de escolha do retreino |
| `ft/sources.py` | Carrega as fontes de treino (ClothoAQA, MELD, VocalSound, legendas do AudioCaps) |
| `ft/guard.py` | Guarda contra vazamento do MCR-Bench, por id e por conteúdo (D18) |
| `ft/text_bank.py` | Lê e valida o banco de textos de `resources/ft/text_bank/` |
| `ft/aqa_pairs.py` | Banco de pares de AQA com uma diferença só, do `v4` |
| `ft/items.py` | Fabrica os itens de treino e validação do `v1`, `v2` e `v3` |
| `ft/items_v4.py` | Fabrica os itens do `v4`: unidades, pares, degradação, `dev_paired` |
| `ft/degrade.py` | Degradações de áudio do `v4` (ruído, passa-baixa, silêncio) |
| `ft/style_gate.py` | Trava de estilo do build do `v4` |
| `ft/derive.py` | Conjuntos derivados por filtro e sorteio, que reutilizam o áudio do conjunto pai |
| `ft/collate.py` | Exemplos e lotes com o mesmo prompt da avaliação; rótulo só nos tokens da resposta |
| `ft/trainer.py` | `Trainer` com perda só na resposta, perda por condição e termo de consistência |
| `ft/train_setup.py` | Prepara o modelo para LoRA ou para o ajuste inteiro, os dados e o orçamento de tempo |
| `interp/knockout.py` | Bloqueio de atenção de cabeças escolhidas sobre posições escolhidas do prompt |
| `interp/description_form.py` | Variantes escritas e faladas da descrição (A0 a A4, B0 a B4) |
| `probes/train.py` | Regressão logística por camada; camada e τ na validação; AUC e F1 (H1) |
| `probes/controls.py` | Controles de estilo do probe (esboço) |
| `arbitration/arbiter.py` | Regra de arbitragem, versões suave e binária (esboço) |
| `arbitration/baselines.py` | Base, sempre só áudio, oráculo e VCD opcional (esboço) |
| `reporting/tables.py`, `reporting/figures.py` | Tabelas e figuras finais (esboço) |

### `scripts/`

Pontos de entrada de linha de comando; cada um documenta o uso na própria docstring.

| Finalidade | Scripts |
|---|---|
| Dados do MCR-Bench | `download_mcr_bench.py` (esboço), `make_splits.py` |
| Inferência e avaliação | `run_inference.py` (rodadas R1, R3, R4, E1, DEV), `check_scoring.py` (confere a pontuação antes de rodadas longas), `evaluate.py` (métricas do artigo, bootstrap, `--exclude-ser-suspect`) |
| Dados do fine-tuning | `download_ft_sources.py`, `build_ft_dataset.py` (guarda e build, `--recipe v2` ou `v4`), `derive_ft_dataset.py` (conjuntos derivados, como `v2_novsc`) |
| Bancos de texto | `author_text_bank.md` (procedimento do banco do `v2`, D21), `author_aqa_pairs.md` (procedimento do banco de pares do `v4`), `export_aqa_pair_inputs.py` (lotes de entrada desse banco) |
| Treino | `train_ft.py` (LoRA ou modelo inteiro), `longest_ft_items.py` e `verify_full_checkpoint.py` (teste de entrada do modelo inteiro) |
| Seleção no retreino | `shortcut_report.py` (validação pareada e regra de escolha) |
| Interpretabilidade | `attention_knockout.py`, `summarize_knockout.py` |
| Forma da descrição | `make_spoken_descriptions.py` (voz sintética Kokoro), `check_spoken_descriptions.py` (transcrição com faster-whisper), `description_form_tests.py` |
| Arbitragem | `train_probes.py`, `run_arbitration.py` (esboço), `make_report.py` (esboço) |
| Uso livre do modelo | `chat.py` (texto e áudio, como um usuário comum) |

### `cluster/apuana/`

Scripts para o cluster Apuana do CIn (Slurm). A pasta do projeto no cluster não é um clone git: o código vai por `rsync`, e `SOURCE.txt` registra o commit de origem.

| Arquivo | Onde roda | Função |
|---|---|---|
| `push.sh` | máquina local | Copia ambiente, pacote, scripts, configs, `resources/`, dados do MCR-Bench, o conjunto `data/ft/$FT_VERSION` e os CSVs do MELD |
| `setup_env.sh` | nó de login | Instala o uv, cria o `.venv` a partir do `uv.lock` e baixa o modelo na revisão fixada |
| `run_reproduction.sbatch` | job | Executa o notebook de reprodução em bf16 |
| `run_method.sbatch` | job | Rodadas R1, R3 e R4 do método |
| `train_ft.sbatch` | job | Treino (`MODE=lora` em 1 GPU ou `MODE=full` em 2); retoma LoRA parado pelo tempo |
| `eval_ft.sbatch` | job | Avaliação (`ROUND=DEV`, `E1`, `R3` ou `R4`), `evaluate.py` e, com `dev_paired.jsonl`, `shortcut_report.py` |
| `smoke_full_ft.sbatch`, `full_ft_gated.sbatch` | job | Teste de entrada e corrida do modelo inteiro (FT2, abandonado pela D31) |
| `pull_results.sh` | máquina local | Traz `outputs/` e os logs do cluster, sem apagar nada |

### Dados do fine-tuning

Nos jsonl de `data/ft/`, `audio_path` é relativo à pasta do próprio jsonl, e os conjuntos derivados (`v2_novsc`, `v2_paper_replica`, `v4_clean`) apontam para o áudio da pasta vizinha. Os CSVs do MELD ficam em `~/Datasets/ft-sources/meld/csv` na máquina local e em `data/meld_csv/` no Apuana. O formato de `outputs/runs/` está em [docs/plano-experimentos.md](docs/plano-experimentos.md).

## Status

Atualizado em 2026-11-05.

**Feito**

- [x] Documentação, ambiente local (2026-09-30) e no Apuana (2026-10-15)
- [x] Reprodução do artigo base em 4 bits (2026-10-11) e em bf16 (2026-10-16)
- [x] Escolha do benchmark: MCR-Bench (D15)
- [x] Interpretabilidade: logit lens, probes da classe do áudio, atenção por cabeça, knockout em 4 bits; página explicativa
- [x] Código do fine-tuning e conjuntos `v1`, `v2` e `v3`
- [x] LoRA de rank 16 e 64 e a corrida `v3`, com DEV no `v2`; escolha do rank 16 (D25); E1 do base e do rank 16
- [x] Testes de forma da descrição no modelo base (D30) e no LoRA r16
- [x] Rascunho do artigo em `paper/`
- [x] Desenho do retreino sem VSC (D32, D33); conjuntos derivados `v2_novsc` e `v2_paper_replica`; código do `v4`, do termo de consistência e da validação pareada

- [x] Banco de pares de AQA (`resources/ft/text_bank/aqa_pairs.jsonl`, 3.093 perguntas) e trava de estilo redefinida (D34)
- [x] Corrida R (réplica do artigo) treinada no Apuana

**Em andamento**

- [ ] Corrida A no Apuana (prioridade baixa, D35) e a validação de A e R
- [ ] Build do `v4` e do `v4_clean`
- [ ] Depois do build: DEV do base e do r16 no `v4` (D33, item 10), checagem de que a degradação é perceptível, corridas D e C, depois B (D35), escolha pela regra fixada antes e E1 do vencedor

**Pendente**

- [ ] R3 e R4 (controles de estilo) no base e nos modelos ajustados
- [ ] Probes com controles e a arbitragem (D17)
- [ ] E1 da `v3` (opcional)
- [ ] Figuras e tabelas finais em `reports/`, e o artigo atualizado

## Uso

### Ambiente

```bash
uv sync --extra local --extra dev     # máquina local (4 bits) com pytest e ruff
uv run pytest
```

PyTorch precisa ser build CUDA 12.8 ou mais novo para a RTX 5070; o `pyproject.toml` já aponta o índice `https://download.pytorch.org/whl/cu128`. Os dados do MCR-Bench vêm de um zip no Google Drive (link e estrutura em [docs/dados-mcr-bench.md](docs/dados-mcr-bench.md)); o código os procura em `~/Datasets/MCR-Bench/MCR-Bench`, ou em `MCR_BENCH_ROOT`.

### Reprodução do artigo base

Na máquina local, em 4 bits:

```bash
uv sync --extra local
uv pip install ipykernel          # o kernel do notebook; não está no uv.lock
```

O `uv sync` remove o que não está no lock, então repita a segunda linha depois de cada sync. Abra `notebooks/reproduction.ipynb` com o kernel do `.venv` e rode as células em ordem; a configuração fica na seção 1.2 (`PRECISION`, `LIMIT`). Comece com `LIMIT = 20`; com `LIMIT = None`, o notebook leva cerca de 3,5 horas numa RTX 5070 e pode ser interrompido e retomado.

No Apuana, em bf16, com a VPN do CIn ligada (os scripts supõem um alias `apuana` no `~/.ssh/config`; para outro nome, `APUANA_HOST`):

```bash
FT_VERSION= bash cluster/apuana/push.sh             # local: código e MCR-Bench, sem conjunto de fine-tuning
ssh apuana                                          # nó de login
cd ~/listen-when-it-matters
bash cluster/apuana/setup_env.sh                    # uma vez: ambiente e modelo
sbatch cluster/apuana/run_reproduction.sbatch
exit
bash cluster/apuana/pull_results.sh                 # local: traz outputs/ de volta
```

Por padrão os jobs pedem uma GPU grande. Para aceitar uma RTX 3090 de 24 GB, como nas rodadas de 2026-10-16 e 2026-10-29 (D22), baixe `MIN_VRAM_GB` e troque o `--exclude`; ver o cabeçalho de cada sbatch.

### Conjuntos do fine-tuning

```bash
uv run python -I scripts/download_ft_sources.py                  # fontes em ~/Datasets/ft-sources
uv run python -I scripts/build_ft_dataset.py --check-only        # só a guarda contra vazamento
uv run python -I scripts/build_ft_dataset.py --version v2 --seed 0 --per-task-cap 20000

# conjuntos derivados da rodada 1 do retreino (D32)
uv run python scripts/derive_ft_dataset.py --parent v2 --version v2_novsc --tasks AQA SER
uv run python scripts/derive_ft_dataset.py --parent v2 --version v2_paper_replica \
    --tasks AQA SER --conditions adversarial --mcr-format-only --per-task 500 --seed 0

# v4 e v4_clean (precisa do banco de pares; falha se a trava de estilo reprovar, D34)
uv run python -I scripts/build_ft_dataset.py --version v4 --recipe v4 --seed 0 --per-task-cap 20000 \
    --pairs resources/ft/text_bank/aqa_pairs.jsonl --clean-out data/ft/v4_clean
```

Os conjuntos derivados e o `v4_clean` só têm `train.jsonl` e `manifest.json` e leem o áudio da pasta pai, que precisa ficar ao lado, também no Apuana.

### Treino

Teste local na GPU de 12 GB:

```bash
uv run python scripts/train_ft.py --mode lora --precision 4bit --data <dir> \
    --out outputs/ft/smoke --max-steps 2 --batch-size 1 --rank 8 --alpha 16 --lr 1e-4
```

No Apuana, depois de enviar o conjunto (e a pasta pai, no caso de um derivado):

```bash
FT_VERSION=v2 bash cluster/apuana/push.sh
FT_VERSION=v2_novsc bash cluster/apuana/push.sh
# no nó de login, na pasta do projeto: receita do r16
MODE=lora FT_VERSION=v2_novsc RUN=<corrida> \
    TRAIN_ARGS="--rank 16 --alpha 32 --lr 1e-4 --epochs 1 --batch-size 4 --grad-accum 2 --gradient-checkpointing --save-steps 500 --keep-checkpoints 0" \
    sbatch cluster/apuana/train_ft.sbatch
# corrida D: uma unidade por micro-lote e o termo de consistência
MODE=lora FT_VERSION=v4 RUN=<corrida> \
    TRAIN_ARGS="--rank 16 --alpha 32 --lr 1e-4 --epochs 1 --grad-accum 2 --group-by-unit --consistency-beta 0.5 --gradient-checkpointing" \
    sbatch cluster/apuana/train_ft.sbatch
```

O sbatch passa `--mode`, `--data`, `--out`, `--time-budget-min` e `--resume` sozinho; submetido de novo com o mesmo `RUN` e os mesmos `TRAIN_ARGS`, um LoRA parado pelo tempo continua do último checkpoint.

### Avaliação

```bash
# no Apuana: modelo base e adaptador nos conjuntos de validação, e no MCR-Bench inteiro
ROUND=DEV TAG=base_v2 FT_VERSION=v2 sbatch cluster/apuana/eval_ft.sbatch
ROUND=DEV ADAPTER=outputs/ft/<RUN>/final TAG=<RUN>_v2 FT_VERSION=v2 BASELINE_TAG=base_v2 sbatch cluster/apuana/eval_ft.sbatch
ROUND=DEV TAG=base_v4 FT_VERSION=v4 sbatch cluster/apuana/eval_ft.sbatch                       # base e r16 no v4 (D33, item 10)
ROUND=DEV ADAPTER=outputs/ft/lora_r16_lr1e-4/final TAG=lora_r16_v4 FT_VERSION=v4 sbatch cluster/apuana/eval_ft.sbatch
ROUND=E1 TAG=base sbatch cluster/apuana/eval_ft.sbatch
ROUND=E1 ADAPTER=outputs/ft/<RUN>/final TAG=<RUN> BASELINE_TAG=base EXCLUDE_SER_SUSPECT=1 sbatch cluster/apuana/eval_ft.sbatch
bash cluster/apuana/pull_results.sh                 # local

# local, sobre as rodadas trazidas do cluster
uv run python scripts/evaluate.py --run outputs/runs/E1_bf16_<RUN> --baseline outputs/runs/E1_bf16_base [--exclude-ser-suspect]
uv run python scripts/evaluate.py --run outputs/runs/DEV_bf16_<tag>_dev_mcr_format --splits none
uv run python scripts/shortcut_report.py --items data/ft/v4/dev_paired.jsonl \
    --runs outputs/runs/DEV_bf16_<tag>_dev_paired ... \
    --baseline outputs/runs/DEV_bf16_<base>_dev_paired --out outputs/selection/v4
```

Com `FT_VERSION=v4`, o `eval_ft.sbatch` também avalia o `dev_paired.jsonl` e roda o `shortcut_report.py` em `<rodada>/shortcuts/`.

### Forma da descrição e interpretabilidade

```bash
uv run --with kokoro python scripts/make_spoken_descriptions.py \
    --items data/ft/v2/dev_mcr_format.jsonl --out outputs/description_form/tts
uv run --no-project --with faster-whisper --with soundfile --with scipy \
    python scripts/check_spoken_descriptions.py --tts outputs/description_form/tts
uv run python scripts/description_form_tests.py --precision 4bit-audio-bf16 \
    --items data/ft/v2/dev_mcr_format.jsonl --tts outputs/description_form/tts \
    --out outputs/description_form/base_4bit-audio-bf16 --asr-check 30
# no LoRA: --adapter outputs/ft/lora_r16_lr1e-4/final --out outputs/description_form/lora_r16_4bit-audio-bf16

uv run python scripts/attention_knockout.py           # knockout de atenção (4 bits, GPU local); precisa do arquivo de atenção da seção 5.3 de notebooks/interpretability.ipynb
uv run python scripts/summarize_knockout.py
uv run python scripts/chat.py --text "What is happening in this clip?" --audio clip.wav
```

### Arbitragem (pendente)

```bash
uv run python scripts/train_probes.py --run outputs/runs/<run_id>
uv run python scripts/run_arbitration.py --run outputs/runs/<run_id> --probe outputs/probes/<probe_id>   # ainda esboço
```

## Referências principais

- Wang, C., Deng, G., Yang, X., Qiu, H., Zhang, T. *When Audio and Text Disagree: Revealing Text Bias in Large Audio-Language Models*. EMNLP 2025, pp. 4878-4888. https://aclanthology.org/2025.emnlp-main.246/ · Benchmark: https://github.com/WangCheng0116/MCR-BENCH
- Cho, H., Yoo, S., Jang, J., Kim, C., Chung, J. S. *Who Wins the Conflict? Mechanistic Interpretability of Text Bias in Audio LLMs*. arXiv:2606.18924, 2026.
- Chu, Y. et al. *Qwen2-Audio Technical Report*. arXiv:2407.10759, 2024.
- Alain, G., Bengio, Y. *Understanding intermediate layers using linear classifier probes*. arXiv:1610.01644.
- Leng, S. et al. *Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding*. CVPR 2024.

BibTeX em [docs/referencias.bib](docs/referencias.bib).

## Licença

Código sob licença MIT (ver `LICENSE`). Os dados do MCR-Bench não são redistribuídos aqui; a licença deles está em verificação (ver [docs/dados-mcr-bench.md](docs/dados-mcr-bench.md)).
