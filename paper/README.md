# Artigo

Rascunho do artigo do projeto, em inglês, no modelo de conferência do IEEE em duas colunas
(`\documentclass[conference]{IEEEtran}`, o mesmo de
https://www.ieee.org/conferences/publishing/templates). Cobre a reprodução do artigo base, a
análise de onde o texto vence (logit lens, probes, knockout de atenção), os treze adaptadores
LoRA (M1 a M13) e o modelo de linguagem inteiro retreinado (M14). Os nomes dos modelos são os do `README.md` da raiz (D50); o texto não usa os
códigos T1 a T8, só o nome de cada teste. A arbitragem com probe e os controles de estilo ainda
não rodaram e aparecem como trabalho futuro e limitações.

Revisão de ponta a ponta em 2026-11-15: checagem de cada número e afirmação contra a fonte
(artigo base, `docs/`, `outputs/`, código e referências), resultados em tabelas e figuras, texto
mais curto (de 12.473 para 8.661 palavras de texto pelo `texcount`; de 16 para 13 páginas) e
título novo. No mesmo dia, a pedido de Luiz, a acurácia normalizada do artigo base (Norm, a acurácia
com cada descrição dividida pela acurácia só com áudio, Tabela 1 de Wang et al.) virou a medida
principal do efeito da descrição: entrou nas Tabelas II, VI, VIII e IX e no texto. Para caber em 13
páginas saíram a tabela da primeira rodada (os números que sustentam conclusões ficaram no texto), o
parágrafo de roteiro da introdução e a citação de Leng et al. (8.800 palavras de texto). Depois, as
legendas das tabelas e figuras foram encurtadas para o título e as abreviações das colunas; o que
elas explicavam a mais (definições do knockout, tamanho das amostras, respostas do M9 e do M13 no
VSC pontuadas pelos rótulos) passou para o texto, e a procedência das figuras ficou só neste arquivo.

Em 2026-11-17 entraram os resultados do M14 (D55; job 30313): uma linha nas Tabelas V, VI, VIII e
IX, o M14 nas Fig. 4 e 5, um parágrafo de método, a subseção VII-E de resultados e os ajustes no
resumo, na introdução, na discussão, nas limitações e na conclusão ("adapters" passou a "models"
onde a frase inclui o M14). O artigo foi de 13 para 14 páginas; o título e a tese não mudaram.

Ainda em 2026-11-17 o artigo foi resumido de 14 para 8 páginas, contando as referências (de 10.189
para 6.188 palavras pela soma do `texcount`, de 14 para 7 tabelas e figuras, de 26 para 17
referências). O título, a tese e a ordem das seções não mudaram. O que saiu:

- Sete tabelas e figuras: a tabela de comparação com trabalhos relacionados, a dos prompts, a
  figura do logit lens, a do pipeline, a de barras do MCR-Bench, a da vigia do VSC e a tabela da
  validação do `v6`. Os números delas que sustentam o argumento ficaram no texto.
- Tabelas encurtadas: a da reprodução ficou em uma coluna, só com o artigo base e a nossa rodada
  em bf16, sem intervalos nem 4 bits (7 das 12 métricas); a do knockout perdeu quatro linhas; a dos
  modelos perdeu a coluna do resultado; a do MCR-Bench perdeu a linha do modelo base do artigo
  (repetia a da reprodução); a do SER ficou só com o bloco da fala atuada, e os valores do MELD que
  o texto usa aparecem na frase.
- Equações: ficaram a da acurácia normalizada e a da mistura do M13. A do TIR e a do MRS saíram
  (o TIR é explicado em duas frases; Macro e MRS não aparecem mais), e o termo de consistência
  passou para dentro do texto.
- Texto: a arquitetura dos LALMs e as ferramentas de interpretabilidade nos trabalhos
  relacionados, o espectro dos estados e a confiança na reprodução, os detalhes da guarda e da
  fabricação dos itens, os hiperparâmetros secundários, a primeira tentativa do modelo inteiro, as
  receitas do `v4` e do `v5_dev` (ficaram na tabela dos modelos), os números da primeira rodada na
  validação, os limites de proporção de descrições verdadeiras do M12 e parte das limitações.

O corte foi conferido contra a versão de 14 páginas: nenhum número novo, cada número com o mesmo
valor e o mesmo dono (modelo, tarefa, condição, conjunto), e as ressalvas dos resultados que
ficaram foram mantidas. A versão de 14 páginas não foi commitada; uma cópia está em
`build/paper-14p-2026-11-17.tar.gz` e `build/main-14p-2026-11-17.pdf` (a pasta `build/` fica fora
do git).

## Compilar

Com TeX Live (pdfLaTeX, o mesmo do Overleaf):

    latexmk -pdf -outdir=build main.tex

Sem TeX Live local, pela imagem Docker do TeX Live:

    docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v "$PWD":/w -w /w \
      texlive/texlive:latest latexmk -pdf -outdir=build main.tex

Em 2026-11-17, a versão resumida compilou com a imagem `texlive/texlive:latest` em 8 páginas
cheias (14 antes do resumo), sem `Overfull \hbox` e sem referência indefinida. A última página
tem cerca de cinco linhas livres: qualquer acréscimo pede um corte do mesmo tamanho.

`scripts/paper_figures.py` lê as rodadas em `outputs/runs/` e grava em `figures/` a acurácia
normalizada das tabelas (`tab_mcr_normalized.csv`, com intervalos de 95%;
`tab_v6_normalized.csv`; `tab_ser_normalized.csv`) e as duas figuras de dados
(`fig_mcr_models.pdf` e `fig_vsc_watch.pdf`, cada uma com um CSV dos valores desenhados). A versão
de 8 páginas não inclui mais essas duas figuras; elas continuam sendo geradas e servem para slides.
Para refazer, da raiz do repositório:

    uv run python scripts/paper_figures.py

A única figura do artigo, a Fig. 1 (as quatro condições, adaptada da Fig. 1 do artigo base), é
TikZ dentro de `sections/benchmark.tex`.

### Overleaf

Compacte `main.tex`, `references.bib` e `sections/` (sem `build/`; `figures/` não é mais usada pelo artigo) e, no Overleaf,
use New Project, Upload Project. O padrão (pdfLaTeX, documento principal `main.tex`) funciona
como está.

## Estrutura

| Arquivo | Conteúdo |
|---|---|
| `main.tex` | Preâmbulo, título, autores e a ordem das seções |
| `sections/abstract.tex` | Resumo e palavras-chave |
| `sections/introduction.tex` | Problema, perguntas em aberto, contribuições |
| `sections/related.tex` | Trabalho relacionado, sem tabela (Wang et al., Billa, Banerjee et al., Cho et al., Gao et al.) |
| `sections/benchmark.tex` | MCR-Bench (Fig. 1), problemas dos dados, modelo, métricas (acurácia normalizada como medida principal, Eq. 1; a versão do TIR que bate com a Tabela 1, P01, em texto) |
| `sections/reproduction.tex` | Reprodução: Tabela I (Tabela 1 do artigo, linhas principais em bf16), protocolo, prompts (em texto) e a separabilidade na camada 1 |
| `sections/analysis.tex` | Logit lens e probes (em texto; inclui o probe de conflito preliminar) e knockout de atenção (Tabela II) |
| `sections/method.tex` | Retreino: dados e guarda contra vazamento, treino e escolha, Tabela III (os catorze modelos), as rodadas seguintes com o termo de consistência em texto e a mistura do M13 (Eq. 2), e o M14 com os critérios fixados antes do treino |
| `sections/results.tex` | Resultados, a partir do principal: Tabela IV (MCR-Bench, acurácia e acurácia normalizada), Tabela V (forma da descrição), Tabela VI (SER da fala atuada por canal e controle falado, normalizado); o M14 fecha a última subseção |
| `sections/discussion.tex`, `sections/conclusion.tex` | Discussão, limitações e próximo passo |
| `references.bib` | Entradas de `docs/referencias.bib`, as conferidas na fonte em 2026-11-01 e as quatro acrescentadas em 2026-11-15 (Gao et al., Banerjee et al., CREMA-D e RAVDESS); a versão de 8 páginas cita 17 delas |
| `figures/` | CSVs e PDFs gerados por `scripts/paper_figures.py`; o artigo não inclui mais os PDFs |

## De onde vem cada número

| Item | Fonte |
|---|---|
| Tabela I, diferenças para o artigo base (seção IV), Tabela 3 (camada 1) | `docs/resultados-reproducao.md`; rodadas `outputs/runs/repro_bf16_greedy_*` (job 17323) e `repro_4bit-audio-bf16_greedy_*`; as linhas Norm, de `figures/tab_mcr_normalized.csv`. A maior diferença em bf16 (1,3 ponto) é do TIR irrelevante do VSC, linha que não está mais na tabela |
| Prompts (texto da seção IV) | `docs/resultados-reproducao.md`, seção da Tabela 4 |
| Logit lens e probes de classe do áudio (texto da seção V-A) | `notebooks/interpretability.ipynb` executado (branch `dev`, commit `7099708`), seções 3 e 4 |
| Tabela II (knockout) | `outputs/interpretability/knockout_summary.txt` (`scripts/attention_knockout.py`, 4 bits, GPU local) |
| Probe de conflito (camada 22) | `outputs/probes/repro_bf16_greedy_base_audio/sweep.csv` (corte fiel contra adversarial) |
| Dados do fine-tuning e guarda | `data/ft/v2/manifest.json`, `removed.csv`; decisões D18 a D23 |
| Treino do M1 e do M2 | `outputs/ft/lora_r{16,64}_lr1e-4/train_args.json` e `train_log.jsonl` (jobs 18285 e 18286) |
| Tabela III (itens por modelo) | `data/ft/<versão>/manifest.json` e os `train*.jsonl`; o `v6` tem 47.448 itens mais os 1.000 da âncora (48.448 no M10 a M12), o `train_support.jsonl` do M13 tem 63.590 linhas e o do M14 (`data/ft/v7`), 80.592 |
| Tabela IV | `outputs/runs/E1_bf16_{base,lora_r16,retrain_D_v4,E_v5_final,E2_1_final,E2_2_final,E3_final,M13_final,M14_final}/metrics.json` (resposta gerada); Norm de `figures/tab_mcr_normalized.csv` (com intervalos); a linha do SFT publicado é a Tabela 4 do artigo base, sem acurácia só com áudio, portanto sem Norm |
| Primeira rodada (texto da seção VII-A) | `outputs/runs/DEV_bf16_{base,lora_r16,lora_r64,lora_r16v3}_v2_*/metrics.md` (acerto pelo escore) |
| Tabela V | `outputs/description_form/*/report.md`; `docs/resultados-finetuning.md`, seções 17 e 22.12 |
| Vigia do VSC (texto das seções VII-C e VII-D) | `outputs/runs/DEV_bf16_{E2_1,E2_2,E3,M13,M14}_*_dev_vsc_watch` (do M14, só os checkpoints 4.000 em diante); o nível do M0 vem dos itens de VSC sem descrição de `outputs/runs/DEV_bf16_base_gen_v6_dev_paired` |
| Avaliação geral e travas na validação do `v6` (texto das seções VII-C e VII-D) | `outputs/general_eval/v6`, `v6_m13` e `v6_m14`, `outputs/selection/e2`, `e2_reference`, `m13_reference` e `m14_reference`; `docs/resultados-finetuning.md`, seções 22.2, 22.4 a 22.6, 23.4 e 24.4; Norm de `figures/tab_v6_normalized.csv` |
| Tabela VI (só a fala atuada) e os valores do MELD no texto | `figures/tab_ser_normalized.csv`, a partir de `outputs/general_eval/v6_m14` (os mesmos valores do `v6_m13` para os outros modelos) e das rodadas `outputs/runs/DEV_bf16_<run>_dev_spoken_control`; `docs/resultados-finetuning.md`, seções 22.3 a 22.5 (controle falado: tabela da seção 22.4), 23.2, 24.2 e 24.5 |
| M14 (método e seção VII-D) | `outputs/ft/M14_full/train_args.json` e `train_log.jsonl` (job 30313); `docs/resultados-finetuning.md`, seção 24 (critérios fixados: 24.3; MCR-Bench e diferenças pareadas: 24.6; cópias degradadas: 24.5); desenho em `docs/superpowers/specs/2026-11-13-m14-full-model-design.md` |
| Escolha do M8 (seção VII-B) | `outputs/selection/v4` (39 candidatos; melhores checkpoints do M4 e do M6) |
| Pares das mentiras do SER | `outputs/lie_pairs/report.md` e `outputs/lie_pairs/e2` (seção 21 e 22.11 do documento de resultados) |
| M12 contra M10 e M13 por faixa de confiança | `outputs/e3_comparison/report.md`; `docs/resultados-finetuning.md`, seções 22.7 e 23.3 |
| SER sem os 154 itens suspeitos | `outputs/runs/E1_bf16_*/metrics_no_ser_suspect.md` (D24) |

## Pendente antes de entregar

- Incluir os controles R3 e R4 quando existirem.
- Leitura final da dupla, incluindo a confirmação de que nenhum humano revisou o banco de textos (o artigo afirma isso, mas nenhum documento diz com essas palavras).

O resumo tem 223 palavras (contagem de 2026-11-17, na versão de 8 páginas). A orientação do IEEE para autores pede de 150 a 250 palavras (TODO: verificar se a disciplina pede outro limite).
