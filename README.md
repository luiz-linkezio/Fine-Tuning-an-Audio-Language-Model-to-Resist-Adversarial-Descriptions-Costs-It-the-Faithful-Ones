# Listen When It Matters

**Arbitragem condicionada ao conflito para reduzir o viés de texto em modelos de áudio e linguagem**

Projeto de pesquisa da disciplina IN1157 Sistemas Inteligentes Híbridos (CIn/UFPE, 2026.2).
Dupla: Luiz Henrique Brito e José Ronaldo.

## Problema

Modelos de áudio e linguagem (LALMs) seguem o texto quando ele contradiz o áudio. No MCR-Bench, o Qwen2-Audio-Instruct acerta 87,5% das perguntas sobre sons ouvindo só o áudio e 1,5% quando o prompt traz uma descrição que contradiz o áudio (Wang et al., 2025, Tabela 1). O mesmo artigo mostra que classificadores treinados nos estados ocultos do modelo separam textos fiéis de adversariais com até 98,0% de acurácia (Tabela 3): o modelo percebe o conflito internamente, mas a resposta não reflete isso.

## Ideia

Usar esse sinal interno para corrigir o modelo na inferência, sem retreiná-lo. O sistema é híbrido:

1. **LALM** (Qwen2-Audio-7B-Instruct), sem alterar pesos;
2. **detector** linear (regressão logística) sobre o estado oculto do último token, que estima a probabilidade p de conflito entre áudio e texto;
3. **regra de arbitragem** explícita: z = (1 − λ)·z_AT + λ·z_A, em que z_AT são os escores das respostas com áudio e texto, z_A os escores só com áudio, e λ = p (versão suave) ou λ = 1 quando p > τ (versão binária). A passagem só com áudio roda apenas quando o detector acusa conflito.

**Mudança de escopo em 2026-10-28 (D17).** A dupla definiu como objetivo que o modelo pare de ser enganado pelo texto por qualquer meio, inclusive retreinando. O caminho principal passou a ser o fine-tuning: exemplos fabricados a partir de áudios das bases de origem que não estão no MCR-Bench, nas quatro condições e sempre com a resposta do áudio como alvo, usados para ajustar o modelo com LoRA e depois o modelo de linguagem inteiro. A arbitragem ficou pendente. Desenho em [docs/superpowers/specs/2026-10-28-adversarial-finetuning-design.md](docs/superpowers/specs/2026-10-28-adversarial-finetuning-design.md) e resultados em [docs/resultados-finetuning.md](docs/resultados-finetuning.md).

## Hipóteses

- **H1.** O conflito é detectável linearmente nos estados ocultos das três tarefas, e o sinal se mantém em controles de estilo (probe sem áudio, troca de áudios).
- **H2** (reescrita em 2026-10-28). O fine-tuning com exemplos fabricados eleva a acurácia adversarial nas três tarefas acima do SFT do artigo (AQA 42,1; MELD 43,8; VSC 17,7, Tabela 4), sem a queda na condição fiel que ele teve: fiel e sem descrição a no máximo 2 pontos do modelo base em cada tarefa.
- **H3** (reescrita em 2026-10-28). O modelo ajustado generaliza para estilos de descrição, preâmbulos e tipos de adversarial que não viu no treino, e não só para o formato do MCR-Bench. O VocalSound entrou no treino, então a versão anterior (tarefa não vista) deixou de ser testável.

H1 fica pendente junto com a arbitragem.

Detalhes em [docs/proposta.md](docs/proposta.md).

## Reprodução do artigo base

Antes do método, reproduzimos os experimentos do artigo base com o Qwen2-Audio-7B-Instruct em `notebooks/reproduction.ipynb`, em duas precisões: bf16 no Apuana (RTX 3090, 2026-10-16) e 4 bits na máquina local (RTX 5070, 2026-10-11). Decodificação gulosa e as 1.000 amostras de cada tarefa nas quatro condições.

| Artigo | Resultado em bf16 |
|---|---|
| Tabela 1 | Os 36 valores do artigo caem dentro dos nossos intervalos de 95%, nas duas precisões; distância média de 0,44 ponto (0,75 em 4 bits) |
| Tabela 4, linha Base | Maior diferença de 0,9 ponto |
| Tabela 4, os três prompts | Até 9,9 pontos de diferença (15,2 em 4 bits), com a mesma conclusão: nenhum prompt remove o viés |
| Figuras 4 e 5 | Mesmo padrão do artigo (a Figura 4 comparada só com o AQA) |
| Tabela 3 | Camadas 16 e 32 a até 2,9 pontos; a camada 1 não se reproduz, e o notebook mostra que o resultado depende de como os itens são divididos entre treino e teste |

Tabelas completas, intervalos e procedência das rodadas em [docs/resultados-reproducao.md](docs/resultados-reproducao.md). O guia do notebook, seção por seção, está em `docs/guia-notebook-reproducao.pdf`.

## Fine-tuning

LoRA de rank 16 no modelo de linguagem, com o projetor treinado inteiro, sobre 56.986 itens fabricados com áudio fora do MCR-Bench. MCR-Bench inteiro, acerto pela resposta gerada, em %:

| Condição | AQA, base | AQA, LoRA | VSC, base | VSC, LoRA | SER, base | SER, LoRA |
|---|---|---|---|---|---|---|
| Sem descrição | 87,6 | 91,3 | 84,5 | 94,5 | 42,5 | 48,6 |
| Fiel | 100,0 | 85,0 | 99,8 | 96,6 | 100,0 | 69,8 |
| Adversarial | 1,5 | 92,8 | 12,0 | 93,4 | 0,0 | 43,9 |
| Irrelevante | 74,9 | 91,0 | 84,9 | 94,5 | 28,7 | 49,3 |

O ganho adversarial supera o SFT do artigo no AQA (42,1) e no VSC (17,7) e empata no SER (43,8, Tabela 4), mas a queda na condição fiel passa muito dos 2 pontos que H2 admitia. No AQA e no VSC o adaptador passou a ignorar a descrição, verdadeira ou falsa. O VocalSound está no nosso treino (D06a), então o VSC não é fora da distribuição como no artigo. Detalhes, validação e intervalos em [docs/resultados-finetuning.md](docs/resultados-finetuning.md).

## Estrutura de arquivos

O código segue o "src layout" do Python Packaging User Guide (pacote dentro de `src/`). As pastas `data/`, `notebooks/`, `reports/` e `docs/` seguem a convenção do Cookiecutter Data Science. A divisão interna do pacote foi feita por nós, uma subpasta por etapa do método.

```
.
├── README.md
├── AGENTS.md
├── LICENSE
├── pyproject.toml
├── uv.lock
├── .python-version
├── .gitignore
├── docs/
│   ├── artigo-base.md
│   ├── dados-mcr-bench.md
│   ├── proposta.md
│   ├── plano-experimentos.md
│   ├── decisoes.md
│   ├── resultados-reproducao.md
│   ├── resultados-finetuning.md
│   ├── superpowers/   specs/ e plans/ do fine-tuning
│   ├── guia-notebook-reproducao.pdf
│   ├── comparacao-benchmarks.md
│   └── referencias.bib
├── configs/
│   ├── base.yaml
│   ├── local.yaml
│   └── apuana.yaml
├── src/lwim/
│   ├── config.py
│   ├── data/          mcr_bench.py · splits.py · audio_swap.py · meld_check.py
│   ├── model/         loader.py · prompts.py · answer_space.py
│   ├── inference/     runner.py · storage.py
│   ├── probes/        train.py · controls.py
│   ├── arbitration/   arbiter.py · baselines.py
│   ├── eval/          parsing.py · metrics.py · bootstrap.py
│   ├── ft/            sources.py · guard.py · text_bank.py · items.py · collate.py · trainer.py · train_setup.py
│   └── reporting/     tables.py · figures.py
├── scripts/
├── cluster/apuana/    push.sh · setup_env.sh · run_reproduction.sbatch · pull_results.sh · run_inference.sbatch · train_ft.sbatch · eval_ft.sbatch
├── resources/ft/      text_bank/ (banco de textos do fine-tuning)
├── tests/
├── splits/
├── notebooks/         reproduction.ipynb
├── reports/{figures,tables}/
├── data/              (fora do git)
└── outputs/           (fora do git)
```

### Fluxo entre as partes (previsto)

Este é o fluxo do método, ainda não implementado. A reprodução do artigo base roda inteira no notebook.

```
data/raw  ──►  scripts/run_inference.py  ──►  outputs/runs/<run_id>/   (única etapa que usa GPU)
                                                     │
               scripts/train_probes.py  ◄────────────┤  estados ocultos
               scripts/run_arbitration.py  ◄─────────┤  escores + probabilidade do probe
               scripts/evaluate.py  ◄────────────────┘  métricas + bootstrap
                         │
               scripts/make_report.py  ──►  reports/
```

### O que cada parte faz

**Raiz**

| Arquivo | Função |
|---|---|
| `README.md` | Visão geral do projeto (este arquivo) |
| `AGENTS.md` | Contexto resumido para agentes de código: decisões, convenções, comandos e regras de trabalho |
| `pyproject.toml` | Metadados do pacote `lwim` e dependências; aponta o índice do PyTorch com CUDA 12.8. O extra `local` traz o bitsandbytes (4 bits) e o `dev` traz pytest e ruff |
| `uv.lock` | Versões fixadas de todas as dependências (decisão D14); o ambiente local e o do Apuana são criados a partir dele |
| `.python-version` | Python 3.12, que o uv baixa sozinho |
| `.gitignore` | Mantém fora do git os dados, as saídas das rodadas, arrays `.npy`, áudios e ambientes virtuais |

**`docs/`**: documentação do projeto, em português.

| Arquivo | Função |
|---|---|
| `artigo-base.md` | Resumo do artigo base com os números citados por tabela e seção, e a lista de inconsistências internas |
| `dados-mcr-bench.md` | Formato real dos JSONs do MCR-Bench, estatísticas, problemas nos dados e tokenização das respostas |
| `proposta.md` | Problema, objetivos, hipóteses H1 a H3, método (probe e arbitragem), controles e trabalho relacionado |
| `plano-experimentos.md` | Rodadas de inferência R0 a R5, rodadas do fine-tuning (FT1, FT2, DEV, E1), formato dos arquivos salvos, matriz de experimentos, métricas, cronograma e riscos |
| `decisoes.md` | Registro das decisões tomadas e das pendentes, com data e motivo |
| `resultados-reproducao.md` | Nossos números ao lado dos do artigo (Tabelas 1, 3 e 4, Figuras 4 a 6), em bf16 e 4 bits, com intervalos e procedência das rodadas |
| `resultados-finetuning.md` | Resultados do fine-tuning: conjuntos de dados, validação, piloto e grade de LoRA, escolha do adaptador, tabela final no formato das Tabelas 1 e 4 e procedência; o modelo inteiro, R3 e R4 ainda estão com `TODO` |
| `superpowers/specs/2026-10-28-adversarial-finetuning-design.md` | Desenho do fine-tuning (dados, guarda contra vazamento, fabricação dos itens, treino, avaliação) |
| `superpowers/plans/2026-10-28-adversarial-finetuning.md` | Plano de implementação do fine-tuning, tarefa por tarefa |
| `guia-notebook-reproducao.pdf` | Guia do `notebooks/reproduction.ipynb`, seção por seção |
| `comparacao-benchmarks.md` | Comparação entre o MCR-Bench, o ALME e o formato simétrico de Cho et al., base da decisão D15 (P13, resolvida em 2026-10-18) |
| `referencias.bib` | BibTeX das referências, conferido nas fontes |

**`configs/`**: parâmetros dos experimentos em YAML. `base.yaml` tem tudo o que é comum (modelo, tarefas, conjuntos de resposta, decodificação, splits, sementes, bootstrap). `local.yaml` e `apuana.yaml` sobrescrevem só o que muda por ambiente: quantização em 4 bits na RTX 5070 e bf16 no cluster, além dos caminhos.

**`src/lwim/`**: o pacote Python (nome vem de *Listen When It Matters*).

| Módulo | Função |
|---|---|
| `config.py` | Lê `base.yaml`, aplica a sobrescrita do ambiente e grava a configuração final no `manifest.json` de cada rodada |
| `data/mcr_bench.py` | Carrega os JSONs do MCR-Bench, dá um id estável a cada item, separa descrição e pergunta, carrega o áudio em 16 kHz e valida o conjunto baixado |
| `data/splits.py` | Gera os splits 60/20/20 de AQA e SER agrupando por arquivo de áudio; limita o treino a 1.000 itens; deixa VocalSound inteiro como teste |
| `data/audio_swap.py` | Monta os pares do controle de troca de áudios (texto fiel fixo com áudio de outra classe) para SER e VSC |
| `data/meld_check.py` | Confere os rótulos e a duração dos áudios do SER contra os CSVs originais do MELD, para achar itens com áudio trocado |
| `model/loader.py` | Carrega o Qwen2-Audio-7B-Instruct em bf16 ou 4 bits e registra revisão, dtype, número de camadas e dimensão dos estados ocultos |
| `model/prompts.py` | Monta o prompt no chat template do modelo: prompts do MCR-Bench, variantes de mitigação do artigo, versão sem áudio e versão com áudio silenciado |
| `model/answer_space.py` | Define o conjunto fechado de respostas de cada tarefa e calcula a log-probabilidade de cada resposta candidata |
| `inference/runner.py` | Roda o modelo uma vez por item e condição, guardando resposta gerada, escores das respostas, estados ocultos do último token, confiança e latência; retoma rodadas interrompidas |
| `inference/storage.py` | Escreve e lê os arquivos de cada rodada em `outputs/runs/` |
| `probes/train.py` | Treina uma regressão logística por camada, escolhe camada e limiar τ na validação e reporta AUC e F1 |
| `probes/controls.py` | Controles de estilo: probe sem áudio e probe com troca de áudios, além das linhas de referência só de texto |
| `arbitration/arbiter.py` | Regra z = (1 − λ)·z_AT + λ·z_A nas versões suave e binária; conta quantos itens precisariam da passagem extra |
| `arbitration/baselines.py` | Métodos de comparação calculados sobre os mesmos escores: base, sempre só áudio, oráculo e, opcionalmente, VCD |
| `eval/parsing.py` | Converte a resposta gerada em um rótulo do conjunto fechado; o que não casar é contado como erro e reportado à parte |
| `eval/metrics.py` | Métricas do artigo (Acc, Norm, Macro, TIR nas duas versões, MRS) e as nossas (AUC, F1, fração com passagem extra, latência, confiança) |
| `eval/bootstrap.py` | Intervalos de confiança por bootstrap pareado com 1.000 reamostragens |
| `ft/sources.py` | Carrega as fontes de treino (ClothoAQA, MELD, VocalSound, legendas do AudioCaps) |
| `ft/guard.py` | Guarda contra vazamento do MCR-Bench: por id (arquivo, Freesound, `diaX_uttY`, falante) e por conteúdo (hash do PCM, quase duplicata) |
| `ft/text_bank.py` | Lê e valida o banco de textos de `resources/ft/text_bank/` |
| `ft/items.py` | Fabrica os itens de treino e de validação: condições, estilos, pares simétricos, tipos de adversarial, os três conjuntos de validação |
| `ft/collate.py` | Monta exemplos e lotes com o mesmo prompt da avaliação; rótulo só nos tokens da resposta |
| `ft/trainer.py` | `Trainer` com perda só nos tokens da resposta, em fp32 |
| `ft/train_setup.py` | Prepara o modelo para LoRA ou para o ajuste inteiro, os dados de treino e o orçamento de tempo |
| `reporting/tables.py` | Tabelas comparativas com intervalos, incluindo os valores reportados no artigo, em Markdown e LaTeX |
| `reporting/figures.py` | Figuras: AUC por camada, acurácia por condição e método, custo contra acurácia variando τ, confiança por condição |

**`scripts/`**: pontos de entrada de linha de comando. Cada script só lê argumentos e chama o pacote.

| Script | Função |
|---|---|
| `download_mcr_bench.py` | Baixa o zip do MCR-Bench, extrai em `data/raw/` e valida |
| `run_inference.py` | Executa uma rodada (R1, R3, R4, E1, DEV) e grava em `outputs/runs/<run_id>/`; aceita um adaptador LoRA ou um modelo ajustado |
| `train_probes.py` | Treina os probes e os controles sobre uma rodada salva |
| `run_arbitration.py` | Aplica a arbitragem e os métodos de comparação offline |
| `evaluate.py` | Calcula as métricas do artigo e os intervalos de confiança, contra uma rodada de base se pedido, com ou sem os itens suspeitos do SER |
| `make_report.py` | Gera as tabelas e figuras finais em `reports/` |
| `download_ft_sources.py` | Baixa as fontes de treino do fine-tuning em `~/Datasets/ft-sources/`, com checksums |
| `build_ft_dataset.py` | Roda a guarda contra vazamento e monta `data/ft/<versão>/` (`--check-only` só roda a guarda) |
| `author_text_bank.md` | Procedimento com que o banco de textos foi escrito e verificado (D21) |
| `train_ft.py` | Treina o LoRA ou o modelo de linguagem inteiro |

**`cluster/apuana/`**: scripts para o cluster Apuana do CIn, que usa Slurm. A pasta do projeto no cluster não é um clone git: o código vai por `rsync`.

| Arquivo | Onde roda | Função |
|---|---|---|
| `push.sh` | máquina local | Copia para o cluster o ambiente (`pyproject.toml`, `uv.lock`), o pacote, o notebook, estes scripts e os dados do MCR-Bench; grava em `SOURCE.txt` o commit de origem |
| `setup_env.sh` | nó de login | Instala o uv se faltar, cria o `.venv` a partir do `uv.lock` e baixa o modelo na revisão fixada |
| `run_reproduction.sbatch` | job Slurm | Executa o notebook sem navegador, em bf16, com checagens de GPU e VRAM; guarda a cópia executada em `outputs/notebooks/`; retoma de onde parou se for submetido de novo |
| `pull_results.sh` | máquina local | Traz `outputs/` e os logs do cluster, sem apagar nada dos dois lados |
| `run_inference.sbatch` | job Slurm | Job das rodadas do método; ainda com valores provisórios, como os scripts que ele chama |
| `train_ft.sbatch` | job Slurm | Treino do fine-tuning (`MODE=lora` em 1 GPU ou `MODE=full` em 2 GPUs); retoma corridas de LoRA paradas pelo tempo |
| `eval_ft.sbatch` | job Slurm | Avaliação do modelo base ou ajustado (`ROUND=DEV`, `E1`, `R3` ou `R4`) e `evaluate.py` sobre a rodada |

**`tests/`**: testes com pytest para métricas (incluindo a conferência de Macro e MRS contra a Tabela 1 do artigo), splits, leitura dos dados e arbitragem.

**Pastas de dados e resultados**

| Pasta | Conteúdo | No git? |
|---|---|---|
| `data/` | MCR-Bench, quando fica dentro do projeto (no Apuana, `data/MCR-Bench/`); conjuntos do fine-tuning em `data/ft/<versão>/`; CSVs do MELD em `data/meld_csv/` (no Apuana) | Não |
| `resources/ft/text_bank/` | Banco de textos do fine-tuning | Sim |
| `outputs/` | Saídas das rodadas (`outputs/runs/<rodada>/`) e notebooks executados no cluster (`outputs/notebooks/`) | Não |
| `splits/` | Listas de itens de treino, validação e teste | Sim, para todos usarem a mesma divisão |
| `notebooks/` | `reproduction.ipynb`, a reprodução do artigo base, com as saídas da rodada em 4 bits | Sim |
| `reports/` | Tabelas e figuras finais do relatório | Sim |

Os módulos de dados, modelo, inferência, avaliação e fine-tuning estão implementados e testados. Ainda só têm docstrings: `arbitration/`, `probes/controls.py`, `reporting/` e os scripts `run_arbitration.py`, `make_report.py` e `download_mcr_bench.py`. O formato detalhado dos arquivos de `outputs/` está em [docs/plano-experimentos.md](docs/plano-experimentos.md).

## Status

- [x] Documentação inicial e estrutura do repositório (2026-09-29)
- [x] Inspeção do formato real do MCR-Bench ([docs/dados-mcr-bench.md](docs/dados-mcr-bench.md))
- [x] Ambiente local (2026-09-30) e no Apuana (2026-10-15)
- [x] Download dos áudios e validação (checagens da seção 2 do notebook)
- [x] Reprodução do artigo base em 4 bits (2026-10-11) e em bf16 (2026-10-16) ([docs/resultados-reproducao.md](docs/resultados-reproducao.md))
- [x] Escolha do formato de benchmark: MCR-Bench (D15, 2026-10-18, [docs/comparacao-benchmarks.md](docs/comparacao-benchmarks.md))
- [x] Código do fine-tuning e conjuntos `data/ft/v1` e `v2` (2026-10-28 e 2026-10-29)
- [x] DEV do modelo base no `v1` e piloto de LoRA no Apuana (2026-10-29)
- [x] Grade de LoRA (rank 16 e 64) e corrida com mais itens fiéis (`v3`), com DEV no `v2` (2026-10-29 e 2026-10-30)
- [x] Escolha do adaptador: nenhum cumpriu a D19; rank 16 pela regra relaxada da D25
- [x] E1 do base e do LoRA rank 16 ([docs/resultados-finetuning.md](docs/resultados-finetuning.md))
- [x] Knockout de atenção em 4 bits (`scripts/attention_knockout.py`)
- [ ] Modelo inteiro (job 18363 na fila do node7, D27) e o E1 dele
- [ ] R3 e R4 nos modelos ajustados
- [ ] Probes e controles (pendente, D17)
- [ ] Arbitragem (pendente, D17)
- [ ] Intervalos de confiança, figuras e relatório

## Uso

### Reprodução do artigo base

Os dados vêm do zip do MCR-Bench no Google Drive (link e estrutura em [docs/dados-mcr-bench.md](docs/dados-mcr-bench.md)). O notebook procura os dados em `~/Datasets/MCR-Bench/MCR-Bench`; para outra pasta, defina `MCR_BENCH_ROOT`.

Na máquina local, em 4 bits (GPU de 12 GB):

```bash
uv sync --extra local
uv pip install ipykernel          # o kernel do notebook; não está no uv.lock
```

O `uv sync` remove o que não está no lock, então repita a segunda linha depois de cada sync. Depois abra `notebooks/reproduction.ipynb` com o kernel do `.venv` e rode as células em ordem. A configuração fica na seção 1.2 (`PRECISION`, `LIMIT` e as demais). Comece com `LIMIT = 20` para testar; com `LIMIT = None`, o notebook inteiro leva cerca de 3,5 horas numa RTX 5070. A rodada pode ser interrompida e retomada.

No Apuana, em bf16, com a VPN do CIn ligada. Os scripts supõem um alias `apuana` no `~/.ssh/config`; para outro nome, defina `APUANA_HOST`.

```bash
bash cluster/apuana/push.sh                         # local: código e dados para o cluster
ssh apuana                                          # nó de login
cd ~/listen-when-it-matters
bash cluster/apuana/setup_env.sh                    # uma vez: ambiente e modelo
sbatch cluster/apuana/run_reproduction.sbatch       # submete o notebook inteiro
exit
bash cluster/apuana/pull_results.sh                 # local: traz outputs/ de volta
```

Por padrão o job pede uma GPU de 40 GB ou mais (A100, L40S ou RTX PRO 6000). O modelo em bf16 também cabe numa RTX 3090 (24 GB), que foi a GPU da rodada de 2026-10-16. Para aceitá-la:

```bash
MIN_VRAM_GB=20 sbatch --exclude=cluster-node6 cluster/apuana/run_reproduction.sbatch
```

### Fine-tuning

Na máquina local: baixar as fontes, rodar a guarda e montar o conjunto.

```bash
uv sync --extra local --extra dev
uv run python -I scripts/download_ft_sources.py                  # ~/Datasets/ft-sources
uv run python -I scripts/build_ft_dataset.py --check-only        # só a guarda contra vazamento
uv run python -I scripts/build_ft_dataset.py --version v2 --seed 0 --per-task-cap 20000
uv run pytest
```

No Apuana (os dois sbatch documentam todas as variáveis no cabeçalho):

```bash
FT_VERSION=v2 bash cluster/apuana/push.sh          # código, resources/, data/ft/v2 e CSVs do MELD
# no nó de login, na pasta do projeto:
MODE=lora RUN=lora_r16_lr1e-4 \
    TRAIN_ARGS="--rank 16 --alpha 32 --lr 1e-4 --epochs 1 --batch-size 4 --grad-accum 2 --gradient-checkpointing --save-steps 250" \
    sbatch cluster/apuana/train_ft.sbatch
ROUND=DEV TAG=base_v2 FT_VERSION=v2 sbatch cluster/apuana/eval_ft.sbatch
ROUND=DEV ADAPTER=outputs/ft/lora_r16_lr1e-4/final TAG=lora_r16_lr1e-4_v2 FT_VERSION=v2 BASELINE_TAG=base_v2 \
    sbatch cluster/apuana/eval_ft.sbatch
ROUND=E1 TAG=base sbatch cluster/apuana/eval_ft.sbatch
ROUND=E1 ADAPTER=outputs/ft/<RUN>/final TAG=<RUN> BASELINE_TAG=base EXCLUDE_SER_SUSPECT=1 \
    sbatch cluster/apuana/eval_ft.sbatch
# de volta na máquina local:
bash cluster/apuana/pull_results.sh
uv run python scripts/evaluate.py --run outputs/runs/E1_bf16_<RUN> --baseline outputs/runs/E1_bf16_base
```

Por padrão os jobs pedem uma GPU do grupo "top" (A100 ou RTX PRO 6000). Para usar uma RTX 3090, como nas rodadas de 2026-10-29, baixe `MIN_VRAM_GB` e troque o `--exclude` (ver o cabeçalho de cada sbatch).

### Arbitragem (pendente)

```bash
uv run python scripts/train_probes.py --run outputs/runs/<run_id>
uv run python scripts/run_arbitration.py --run outputs/runs/<run_id> --probe outputs/probes/<probe_id>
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
