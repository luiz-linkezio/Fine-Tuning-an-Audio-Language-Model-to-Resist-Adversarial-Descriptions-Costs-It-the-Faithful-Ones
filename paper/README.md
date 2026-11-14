# Artigo

Rascunho do artigo do projeto, em inglês, no modelo de conferência do IEEE em duas colunas
(`\documentclass[conference]{IEEEtran}`, o mesmo de
https://www.ieee.org/conferences/publishing/templates), com o estado do trabalho em 2026-11-12:
reprodução do artigo base, análise de onde o texto vence (logit lens, probes, knockout de
atenção), o primeiro retreino com LoRA (M1) e as rodadas seguintes (M4 a M12, com os testes T3 a
T7). Os nomes dos modelos e dos testes são os do `README.md` da raiz (D50). A arbitragem com probe
e os controles de estilo ainda não rodaram e aparecem como trabalho futuro e limitações.

## Compilar

Com TeX Live (pdfLaTeX, o mesmo do Overleaf):

    latexmk -pdf -outdir=build main.tex

Sem TeX Live local, pela imagem Docker do TeX Live:

    docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v "$PWD":/w -w /w \
      texlive/texlive:latest latexmk -pdf -outdir=build main.tex

Em 2026-11-12 o rascunho compilou com a imagem `texlive/texlive:latest` em 15 páginas, sem `Overfull \hbox` e sem referência indefinida.

### Overleaf

Compacte `main.tex`, `references.bib` e `sections/` (sem `build/`; não há pasta `figures/`, as
figuras são TikZ dentro de `sections/analysis.tex` e `sections/finetuning.tex`) e, no Overleaf,
use New Project, Upload Project. O padrão (pdfLaTeX, documento principal `main.tex`) funciona
como está.

## Estrutura

| Arquivo | Conteúdo |
|---|---|
| `main.tex` | Preâmbulo, título, autores e a ordem das seções |
| `sections/abstract.tex` | Resumo e palavras-chave |
| `sections/introduction.tex` | Problema, lacunas, contribuições |
| `sections/related.tex` | Trabalho relacionado e Tabela I (comparação) |
| `sections/benchmark.tex` | MCR-Bench, modelo, métricas (inclui a versão do TIR que reproduz a Tabela 1, P01) |
| `sections/reproduction.tex` | Reprodução: Tabelas II (Tabela 1 do artigo) e III (prompts), análises dos estados ocultos |
| `sections/analysis.tex` | Logit lens (Fig. 1), probes de classe do áudio, knockout (Tabela IV), probe de conflito preliminar |
| `sections/finetuning.tex` | Dados, guarda contra vazamento, fabricação dos itens, treino, regra de escolha (Fig. 2) |
| `sections/results.tex` | Validação (Tabela V), MCR-Bench inteiro (Tabela VI), o que o adaptador aprendeu |
| `sections/followup.tex` | Rodadas seguintes: tabela de todos os modelos (M1 a M12), mentira falada (T5), retreino sem VSC e termo de consistência (M4 a M8), mentiras faladas e fala atuada (M9), MCR-Bench de M0, M1 e M8 a M12, avaliação geral (T4), pares das mentiras (T6) e a rodada das descrições que não informam (M10 a M12), com a validação do `v6` (tabela dos checkpoints finais), o controle falado, o MCR-Bench dos três, as cópias degradadas e a comparação do M12 com o M10 (T8) |
| `sections/discussion.tex`, `sections/conclusion.tex` | Discussão, limitações e próximos passos |
| `references.bib` | Entradas de `docs/referencias.bib` mais as conferidas na fonte em 2026-11-01 |

## De onde vem cada número

| Item | Fonte |
|---|---|
| Tabela II, Fig. 4 e 5 do artigo base, Tabela 3 (camada 1) | `docs/resultados-reproducao.md`; rodadas `outputs/runs/repro_bf16_greedy_*` (job 17323) e `repro_4bit-audio-bf16_greedy_*` |
| Tabela III (prompts) | `docs/resultados-reproducao.md`, seção da Tabela 4 |
| Fig. 1 (logit lens) e probes de classe do áudio | `notebooks/interpretability.ipynb` executado (branch `dev`, commit `7099708`), seções 3 e 4 |
| Tabela IV (knockout) | `outputs/interpretability/knockout_summary.txt` (`scripts/attention_knockout.py`, 4 bits, GPU local) |
| Probe de conflito (camada 22) | `outputs/probes/repro_bf16_greedy_base_audio/sweep.csv` |
| Dados do fine-tuning e guarda | `data/ft/v2/manifest.json`, `removed.csv`; decisões D18 a D23 |
| Treino dos LoRA | `outputs/ft/lora_r{16,64}_lr1e-4/train_args.json` e `train_log.jsonl` (jobs 18285 e 18286); a corrida com a mistura 0,45/0,20 (job 18307) só tem os pesos no cluster |
| Tabela V (validação) | `outputs/runs/DEV_bf16_{base,lora_r16,lora_r64,lora_r16v3}_v2_*/metrics.md` (acerto pelo escore) |
| Tabela VI e Seção VII-C | `outputs/runs/E1_bf16_base/metrics.md` e `outputs/runs/E1_bf16_lora_r16/metrics.md` (acerto pela resposta gerada; os números pelo escore estão marcados no texto) |
| `sections/followup.tex` | `docs/resultados-finetuning.md`, seções 8 (MCR-Bench de M8 a M12), 16 (escolha do M8), 17 (forma da descrição), 18 (sondagem do codificador), 19 (M9), 20 (avaliação geral), 21 (pares das mentiras) e 22 (M10 a M12; saídas em `outputs/selection/e2`, `outputs/selection/e2_reference`, `outputs/general_eval/v6`, `outputs/e3_comparison` e `outputs/lie_pairs/e2`; MCR-Bench em `outputs/runs/E1_bf16_E2_1_final`, `E1_bf16_E2_2_final` e `E1_bf16_E3_final`) |
| SER sem os 154 itens suspeitos | `outputs/runs/E1_bf16_*/metrics_no_ser_suspect.md` (D24) |

## Pendente antes de entregar

- M13 (D53): entrou em `sections/followup.tex` com a ressalva da vigia do VSC; fica como está (D54), e o texto diz por quê. O M14 (D55) aparece só como próximo modelo, sem números, no fim da seção do M13 e na conclusão; os resultados entram quando o job 30313 terminar.
- Incluir os controles R3 e R4 quando existirem.
- Leitura final da dupla.

O resumo tem 250 palavras (contagem de 2026-11-12, depois de incluir o MCR-Bench do M11). A orientação do IEEE para autores pede de 150 a 250 palavras (TODO: verificar se a disciplina pede outro limite).
