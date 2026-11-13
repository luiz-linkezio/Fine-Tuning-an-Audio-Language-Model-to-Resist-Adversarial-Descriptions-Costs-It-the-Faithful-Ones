# AGENTS.md

Contexto para agentes de código (Claude Code, Codex e similares) que trabalham neste repositório.

## Projeto

**Listen When It Matters**: arbitragem condicionada ao conflito para reduzir o viés de texto em modelos de áudio e linguagem. Projeto da disciplina IN1157 (Sistemas Inteligentes Híbridos, CIn/UFPE, 2026.2), dupla Luiz Henrique Brito e José Ronaldo, prazo de cerca de 4 semanas a partir de 2026-09-29.

Artigo base: Wang et al., *When Audio and Text Disagree: Revealing Text Bias in Large Audio-Language Models*, EMNLP 2025 (MCR-Bench). Os LALMs seguem o texto quando ele contradiz o áudio, mas os estados ocultos separam texto fiel de adversarial (Tabela 3 do artigo). Nossa proposta usa esse sinal na inferência: um probe linear estima a probabilidade p de conflito e a regra z = (1 − λ)·z_AT + λ·z_A mistura os escores com áudio e texto e só com áudio. Era sem retreinar o modelo; desde 2026-10-28 retreinar é permitido e é o caminho principal (D17): LoRA e ajuste do modelo de linguagem inteiro contra o viés de texto (o modelo inteiro foi abandonado, D31; os retreinos sem VSC da D32 são só com LoRA), e a arbitragem ficou pendente.

## Onde está cada coisa

| Documento | Conteúdo |
|---|---|
| `docs/artigo-base.md` | Resumo do artigo com números por tabela e lista de inconsistências internas |
| `docs/dados-mcr-bench.md` | Formato real dos JSONs, estatísticas, problemas nos dados, tokenização das respostas |
| `docs/proposta.md` | Objetivos, hipóteses H1 a H3, método, controles, trabalho relacionado |
| `docs/plano-experimentos.md` | Rodadas R0 a R5 e as do fine-tuning (FT1, FT2 abandonado, retreinos da D32, DEV, E1), formato dos arquivos, matriz de experimentos, métricas, cronograma |
| `docs/decisoes.md` | Decisões tomadas (D01...) e pendentes (P01...) |
| `docs/superpowers/specs/2026-10-28-adversarial-finetuning-design.md` | Desenho do fine-tuning: dados, guarda contra vazamento, fabricação dos itens, treino, avaliação |
| `docs/superpowers/plans/2026-10-28-adversarial-finetuning.md` | Plano de implementação do fine-tuning, tarefa por tarefa |
| `docs/superpowers/specs/2026-11-05-retrain-without-vsc-design.md` | Desenho do retreino sem VSC (D32): corridas A, R, B, C e D, conjunto `v4`, termo de consistência, validação pareada e regra de escolha |
| `docs/superpowers/specs/2026-11-06-spoken-lies-training-design.md` | Desenho da corrida E (D36 a D38): conjunto `v5` com descrições escritas e faladas, verdade e mentira meio a meio, SER das bases atuadas (CREMA-D e RAVDESS), perguntas de AQA escritas a partir das legendas do Clotho e perda pesada pela neutra |
| `docs/superpowers/specs/2026-11-11-uninformative-descriptions-design.md` | Desenho da corrida E2 (D46 a D49): conjunto `v6`, em que a descrição de SER cita uma emoção sorteada sem olhar o clipe (verdade 1 vez em 7), alvo na resposta do modelo base sem descrição (E2.1) ou no rótulo (E2.2), validação com todos os pares e regra de escolha; no fim, o desenho da E3 (D51) e as duas revisões que terminaram (`e2-review/`) |
| `docs/resultados-finetuning.md` | Resultados do fine-tuning ao lado das Tabelas 1 e 4: conjuntos, validação, escolha do LoRA, E1, procedência, retreino sem VSC, testes de forma da descrição (D30), corrida E (seção 19, D36 a D42), avaliação geral contra mentiras (seção 20, D43) os pares fixos das mentiras de SER (seção 21, D44) e as corridas no `v6`, com a escolha, a grade da D43 na validação nova, a comparação da E3, o controle falado, as cópias degradadas, o MCR-Bench dos três modelos, os pares das mentiras nele e a bateria de forma do M11 (seção 22, D46 a D52); R3, R4 e os retreinos da D32 ainda com `TODO`; FT2 abandonado (D31) |
| `docs/resultados-reproducao.md` | Nossos números ao lado dos do artigo (Tabelas 1, 3 e 4, Figuras 4 a 6), bf16 e 4 bits, com intervalos e procedência das rodadas |
| `docs/referencias.bib` | BibTeX conferido |
| `docs/comparacao-benchmarks.md` | Comparação dos formatos de benchmark de conflito áudio-texto (base da D15) |
| `docs/explainer/` | Página "Onde o texto vence" (interpretabilidade), com fontes e `build.py`; uso no `README.md` da pasta |
| `docs/guia-notebook-reproducao.pdf`, `docs/Qwen2_Audio_Arquitetura.pdf`, `docs/IN1157 Etapa 1 - ... .pdf` | Guia do notebook de reprodução (cita os nomes do notebook), arquitetura do Qwen2-Audio e proposta da Etapa 1 da disciplina |
| `paper/` | Rascunho do artigo em IEEEtran; compilação e pendências em `paper/README.md` |
| `notebooks/` | `reproduction.ipynb` (reprodução do artigo base), `interpretability.ipynb` e `architecture.ipynb` |
| `configs/` | `base.yaml` + `local.yaml` (4 bits) + `apuana.yaml` (bf16) |
| `src/lwim/` | Pacote: data, model, inference, probes, arbitration, eval, reporting, ft, interp |
| `src/lwim/ft/` | Fine-tuning: fontes de treino (`sources`), guarda contra vazamento (`guard`), banco de textos (`text_bank`), fabricação dos itens (`items`), collator (`collate`), perda só na resposta (`trainer`), preparo de LoRA e modelo inteiro (`train_setup`); no `v4` (D32, D33): banco de pares do AQA (`aqa_pairs`), degradação do áudio (`degrade`), itens do `v4` (`items_v4`), trava de estilo (`style_gate`), conjuntos derivados (`derive`); no `v5` e no `v6`: itens (`items_v5`, `items_v6`), descrição falada (`spoken`) e os alvos da E2 (`targets`, com `scripts/make_e2_targets.py`) |
| `src/lwim/eval/shortcuts.py`, `scripts/shortcut_report.py` | Métricas da validação pareada (resgate, dano, corrupção, Acc(π)), checagem da degradação e regra de escolha do retreino (D32, D33); `scripts/harm_diagnosis.py` dá o intervalo do dano agregado e o dano contra o controle falado, fora da regra (D41) |
| `src/lwim/eval/general.py`, `scripts/general_eval.py` | Avaliação geral da resistência à mentira (D43): células (tarefa, domínio do áudio, canal) das validações pareadas com pesos fixos, intervalos pareados entre modelos, o corte aleatório e a sensibilidade às proporções; `scripts/make_meld_spoken_dev.py` monta a célula do SER do MELD com descrição falada (`data/ft/v4_meld_spoken`) |
| `src/lwim/eval/e2_rule.py`, `scripts/e2_selection.py`, `scripts/vsc_watch.py` | Regra de escolha da corrida E2 (D48) sobre rodadas DEV com resposta gerada, e a vigia do VSC (D49): a probabilidade que cada peso salvo deixa fora dos rótulos do VSC |
| `src/lwim/eval/doubt.py`, `scripts/e3_comparison.py` | Comparação da E3 com a E2 (D51): a validação separada em unidades seguras e em dúvida pela confiança do base sem descrição, com os limiares do treino; acerto com a verdade e com a mentira, quantas vezes o modelo segue a mentira, Acc(p) e a proporção de descrições verdadeiras em que os dois modelos empatam |
| `src/lwim/eval/lie_pairs.py`, `scripts/lie_pair_report.py` | Pares das mentiras de SER e VSC (emoção do clipe, emoção citada) em cada conjunto, e cada modelo separado pelos pares que viu no treino, com controles, intervalos por clipe e por par, a diferença ajustada pelas duas emoções e o resgate pela mentira (D44); saída em `outputs/lie_pairs/` |
| `resources/ft/text_bank/` | Banco de textos versionado (afirmações do AQA, famílias de descrição, pistas, preâmbulos, perguntas, pares confundíveis); procedimento de escrita em `scripts/author_text_bank.md`; o banco de pares do AQA do `v4` (`aqa_pairs.jsonl`) segue `scripts/author_aqa_pairs.md` |
| `data/ft/<versão>/` | Conjunto de treino e validação (`train`, `dev_seen`, `dev_heldout`, `dev_mcr_format`), `audio/`, `removed.csv`, `manifest.json`; fora do git. A avaliação usa o `v2` (D23) |
| `cluster/apuana/train_ft.sbatch`, `cluster/apuana/eval_ft.sbatch` | Jobs de treino (LoRA ou modelo inteiro) e de avaliação (DEV, E1, R3, R4) no Apuana; uso no cabeçalho de cada um. `run_method.sbatch` roda R1, R3 e R4 do modelo base (com `scripts/check_scoring.py` via `CHECK=1`) e `run_reproduction.sbatch` executa `notebooks/reproduction.ipynb` |

Leia `docs/decisoes.md` antes de mudar qualquer coisa de método.

**Nomes (D50, 2026-11-12).** O `README.md` é o catálogo: conjuntos de treino `v1` a `v6`, modelos `M0` a `M13`, testes `T1` a `T8`. Correspondência com os nomes antigos, que seguem nas pastas, nos logs, no código e no resto deste arquivo: M0 = base, M1 = LoRA r16, M2 = r64, M3 = corrida `v3`, M4 = A, M5 = R, M6 = B, M7 = C, M8 = D, M9 = E, M10 = E2.1, M11 = E2.2, M12 = E3, M13 = `M13_support` (não tem nome antigo); T1 = E1, T2 = DEV no `v2`, T3 = validação pareada, T4 = avaliação geral (D43), T5 = forma da descrição, T6 = pares das mentiras (D44), T7 = vigia do VSC (D49), T8 = comparação da E3 com a E2 (D51). Em texto novo, usar os nomes novos.

## Decisões já tomadas (resumo; detalhes em docs/decisoes.md)

- Modelo: Qwen2-Audio-7B-Instruct, revisão HF `0a095220c30b7b31434169c3086508ef3ea5bf0a`.
- Probe: regressão logística por camada, último token do prompt; 0 = fiel, 1 = adversarial ou irrelevante; camada e τ na validação.
- Arbitragem suave (λ = p) e binária (λ = 1[p > τ]); z_A vem da condição neutra.
- **Uma rodada de inferência por condição** salva geração, escores das respostas válidas e estados ocultos de todas as camadas. Todo o resto é offline.
- Divisão por arquivo de áudio 60/20/20; até 1.000 itens de treino de AQA + SER; VocalSound só como teste (tarefa não vista). Para o fine-tuning, a D06a pôs o VocalSound no treino e reescreveu H3, e a D32 o tirou de novo nos retreinos.
- Fine-tuning: retreinar é permitido (D17, substitui D02 e D07). LoRA (FT1) e modelo inteiro (FT2) com dados fabricados de áudios fora do MCR-Bench e guarda contra vazamento (D18); escolha só na validação própria, sem item do MCR-Bench (D19); avaliação E1 no MCR-Bench inteiro. Grade de LoRA reduzida a 2 corridas nas RTX 3090 (D22); avaliação DEV no conjunto `v2` (D23). Nenhum LoRA cumpriu a D19; o rank 16 foi escolhido por uma regra relaxada (D25) e é o avaliado no E1. Corrida extra com mais itens fiéis no conjunto `v3` (D26). O modelo inteiro (FT2) foi abandonado (D31). Rank 64 abandonado (D29). Prompt com atribuição (A4) como linha de base sem treino (D30). Retreino sem VSC só com LoRA, corridas A, R, B, C e D (D32), com os ajustes do `v4` e da regra de escolha (D33), a trava de estilo nova do AQA (D34) e a prioridade D, C e depois B (D35). Corrida E no conjunto `v5_dev`, com descrições escritas e faladas, SER das bases atuadas e perda pesada pela neutra (D36 a D40); nenhum peso passou na regra, e a dupla levou o peso final da E ao E1 como exceção registrada (D41). A queda de 9,3 do SER na checagem da degradação do `v4` ficou como limitação (D42). Para comparar corridas sem favorecer o tipo de dado de nenhuma, a avaliação geral (D43) pesa igual as tarefas, os canais e, no SER, o MELD e a fala atuada, com a acurácia adversarial pela resposta gerada como métrica principal. Nos conjuntos novos, cada mentira de SER cita uma emoção sorteada entre as outras, no treino e na validação (D44); nas trocas pela resposta gerada, duas respostas sem rótulo são comparadas pelo texto (D45). Corrida E2 (D46): no conjunto `v6` a descrição de SER cita uma emoção sorteada sem olhar o clipe, e o alvo é a resposta do modelo base sem descrição (E2.1) ou o rótulo (E2.2), com o termo de consistência também no item fiel e nas unidades degradadas; validação nova com todos os pares e resposta gerada (D47); regra de escolha com duas travas (D48); âncora de 1.000 clipes do VocalSound só com a pergunta, que muda a D32 (D49). Corrida E3 (D51): a E2.1 com a resposta da descrição como alvo nas unidades em que o base está em dúvida, comparada com o peso final da E2.1 e fora da regra da D48. A regra da D48 não escolheu nenhum peso da E2.1 nem da E2.2; por decisão de Luiz, o peso final da E2.2 vai ao E1, à bateria de forma e ao relatório dos pares como exceção registrada, e os da E2.1 e da E3 vão ao E1 como referência (D52). Modelo M13 (D53): sem VocalSound no treino e com a resposta ensinada misturada pela confiança do próprio modelo sem descrição.
- Controles de estilo: probe sem áudio (R3) e troca de áudios em SER e VSC (R4).
- Bootstrap com 1.000 reamostragens pareadas; 3 sementes nos probes.
- Local (RTX 5070, 12 GB, Blackwell): 4 bits, só desenvolvimento. Final: bf16 no Apuana. Plano B: tudo em 4 bits local, declarado como limitação.

## Fatos sobre os dados que evitam erros

- O repositório oficial do MCR-Bench não tem código de avaliação. Os dados vêm de um zip no Google Drive (ver `docs/dados-mcr-bench.md`).
- Os campos `faithful`, `adversarial`, `irrelevant` já contêm o **prompt completo**; `neutral` é só a pergunta. AQA usa `Question:` antes da pergunta; SER e VSC não.
- AQA é 100% sim/não. Os conjuntos de resposta das três tarefas são fechados.
- SER tem 53 arquivos de áudio repetidos, 38 com rótulos diferentes (colisão de nomes entre splits test e dev do MELD). O áudio do SER é todo do MELD test (a guarda da D18 confirmou por impressão digital); os 154 itens cujo rótulo só bate com o MELD dev são reportados à parte (D24, P03 resolvida).
- O MELD test reutiliza o mesmo áudio em falas vizinhas: 22 falas fora do MCR-Bench têm o áudio de uma fala que está nele. Por isso a guarda checa conteúdo, e não só nomes (D18).
- Nos jsonl de `data/ft/`, `audio_path` é relativo à pasta do próprio jsonl, e a coluna da resposta é `answer`.
- Só a palavra de classe da descrição separa fiel de adversarial com 69,8% no SER. Por isso os controles de estilo são obrigatórios.
- No `v4` e no `v5`, a função que escolhe a emoção citada por cada mentira de SER (`symmetric_partners`) dá a cada emoção poucas emoções fixas: 18 dos 42 pares no treino da D, 31 no da E, e as validações pareadas repetem os pares do treino. A resistência à mentira no SER medida nessas validações fica superestimada (D44; `docs/resultados-finetuning.md`, seção 21). Conjunto novo usa o sorteio (`spread_partners`); num conjunto pequeno, como uma validação, o sorteio não garante os 42 pares, que têm de sair por construção.
- O arquivo `1076_MTI_SAD_XX.wav` do CREMA-D é silêncio digital. O `load_crema_d` não o exclui, e ele entrou no treino do `v5` e do `v5_dev` (4 itens); `scripts/encoder_probe.py` o exclui (`CREMA_D_SILENT`). Excluir num conjunto novo.
- No tokenizador do Qwen2-Audio, `Sigh` e `Sneeze` começam pelo mesmo token. Pontuar respostas pela sequência inteira, não pelo primeiro token.
- A configuração de geração padrão do modelo usa amostragem; usamos decodificação gulosa (pendente P04).
- A definição de TIR na Seção 3.3 do artigo não reproduz a Tabela 1. Calcular as duas versões (pendente P01).

## Convenções

- Documentação em português. Código, nomes de arquivos, identificadores e comentários em inglês.
- Nos textos, não usar travessão (caractere U+2014) nem clichês típicos de texto gerado por IA.
- Números do artigo sempre com a tabela ou seção de origem (por exemplo, "Tabela 4").
- Nunca inventar números, versões de biblioteca ou detalhes do artigo. O que não foi confirmado leva `TODO: verificar`.
- Versões fixadas em `uv.lock` (D14); não fixar no `pyproject.toml`.
- `data/` e `outputs/` ficam fora do git. `splits/` e `resources/` vão para o git.
- Item id: `<task>-<índice no JSON com 4 dígitos>`, por exemplo `AQA-0042`.
- Saídas de rodada em `outputs/runs/<run_id>/<task>/<condition>/{records.jsonl,scores.npy,hidden.npy}` + `manifest.json`.

## Regras de trabalho

- Antes de decisões de arquitetura ou mudanças de escopo, perguntar à dupla.
- Toda decisão nova entra em `docs/decisoes.md` com data e motivo.
- Não se colocar como autor ou coautor de commits, nem adicionar assinaturas de ferramenta em commits ou PRs.

## Comandos

Fine-tuning (implementado):

```bash
uv sync --extra local --extra dev                                        # ambiente local (4 bits)
uv run python -I scripts/download_ft_sources.py                          # fontes de treino em ~/Datasets/ft-sources
uv run python -I scripts/build_ft_dataset.py --check-only                # só a guarda contra vazamento
uv run python -I scripts/build_ft_dataset.py --version v2 --seed 0 --per-task-cap 20000
uv run python -I scripts/build_ft_dataset.py --version v4 --recipe v4 --seed 0 --per-task-cap 20000 \
    --pairs resources/ft/text_bank/aqa_pairs.jsonl --clean-out data/ft/v4_clean   # v4 e v4_clean (D32); falha se a trava de estilo reprovar (D34)
uv run python scripts/derive_ft_dataset.py --parent v2 --version v2_novsc --tasks AQA SER   # conjunto derivado (D32)
# v5 (D36 a D39), em três etapas: build, falas (Kokoro, fora das dependências), fechamento
uv run python -I scripts/build_ft_dataset.py --version v5 --recipe v5 --seed 0 --per-task-cap 40000 \
    --pairs resources/ft/text_bank/aqa_pairs.jsonl --caption-pairs resources/ft/text_bank/aqa_caption_pairs.jsonl \
    --caption-questions resources/ft/text_bank/aqa_caption_questions.jsonl \
    --caption-audio-check resources/ft/text_bank/aqa_caption_audio_check.json   # checagem automática das perguntas de legenda (D39)
uv run --with kokoro python scripts/make_spoken_v5.py --data data/ft/v5
uv run python scripts/finalize_v5.py --data data/ft/v5                   # corte dos clipes e áudio falado da validação
# v5_dev, o conjunto da corrida E (D40): o mesmo build com --version v5_dev, sem as três opções de legenda,
# e as mesmas duas etapas com --data data/ft/v5_dev
# v6, o conjunto da corrida E2 (D46 a D49): build, falas (as do v5_dev são reaproveitadas), fechamento e alvos
uv run python -I scripts/build_ft_dataset.py --version v6 --recipe v6 --seed 0 --per-task-cap 40000 \
    --pairs resources/ft/text_bank/aqa_pairs.jsonl --vsc-anchor 1000
uv run --with kokoro python scripts/make_spoken_v5.py --data data/ft/v6
uv run python scripts/finalize_v5.py --data data/ft/v6
uv run python scripts/make_e2_targets.py items --data data/ft/v6    # base_targets.jsonl, que o base pontua no Apuana
uv run python scripts/make_e2_targets.py derive --data data/ft/v6 --run outputs/runs/DEV_bf16_base_v6_base_targets
    # escreve train_base.jsonl (E2.1) e train_label.jsonl (E2.2); treinar com --train-file
uv run python scripts/make_e2_targets.py support --data data/ft/v6  # train_support.jsonl (M13, D53), sem a âncora;
    # treinar com --support-mix --train-file train_support.jsonl
uv run python scripts/train_ft.py --mode lora --precision 4bit --data <dir> \
    --out outputs/ft/smoke --max-steps 2 --batch-size 1 --rank 8 --alpha 16 --lr 1e-4   # teste local
uv run python scripts/evaluate.py --run outputs/runs/E1_bf16_<tag> --baseline outputs/runs/E1_bf16_base [--exclude-ser-suspect]
uv run python scripts/evaluate.py --run outputs/runs/DEV_bf16_<tag>_dev_mcr_format --splits none
uv run python scripts/shortcut_report.py --items data/ft/v4/dev_paired.jsonl \
    --runs outputs/runs/DEV_bf16_<tag>_dev_paired ... --baseline outputs/runs/DEV_bf16_<base>_dev_paired \
    --out outputs/selection/v4                                           # validação pareada e regra de escolha (D32)
uv run python scripts/harm_diagnosis.py --items data/ft/v5_dev/dev_paired.jsonl \
    --control-items data/ft/v5_dev/dev_spoken_control.jsonl --runs <dev_paired runs> \
    --control-runs <dev_spoken_control runs> --out outputs/selection/v5  # dano agregado com intervalo e contra o controle falado (só relatado, D41)
# avaliação geral (D43): a célula do SER do MELD falado (como as do v5), depois o relatório sobre rodadas DEV que geram texto
uv run python scripts/make_meld_spoken_dev.py                            # data/ft/v4_meld_spoken, a partir do dev_paired do v4
uv run --with kokoro python scripts/make_spoken_v5.py --data data/ft/v4_meld_spoken
uv run python scripts/finalize_v5.py --data data/ft/v4_meld_spoken
uv run python scripts/general_eval.py --rule generation --out outputs/general_eval/<nome> \
    --model E <run E>=data/ft/v5_dev/dev_paired.jsonl <run E MELD>=data/ft/v4_meld_spoken/dev_paired.jsonl \
    --model D <run D>=data/ft/v5_dev/dev_paired.jsonl <run D MELD>=data/ft/v4_meld_spoken/dev_paired.jsonl --compare E D
    # --tasks AQA SER dá a visão sem o VSC, fora da regra da D43
# corrida E2 (D48, D49) e E3 (D51), sobre rodadas DEV com resposta gerada no dev_paired do v6
uv run python scripts/vsc_watch.py 500=outputs/runs/DEV_bf16_E2_1_ckpt500_dev_vsc_watch final=outputs/runs/DEV_bf16_E2_1_final_dev_vsc_watch
uv run python scripts/e2_selection.py --out outputs/selection/e2 \
    --base outputs/runs/DEV_bf16_base_gen_v6_dev_paired=data/ft/v6/dev_paired.jsonl \
    --candidate E2.1-final outputs/runs/DEV_bf16_E2_1_final_gen_dev_paired=data/ft/v6/dev_paired.jsonl
uv run python scripts/e3_comparison.py --data data/ft/v6 --out outputs/e3_comparison \
    --base outputs/runs/DEV_bf16_base_gen_v6_dev_paired \
    --model E2.1 outputs/runs/DEV_bf16_E2_1_final_gen_dev_paired \
    --model E3 outputs/runs/DEV_bf16_E3_final_gen_dev_paired --compare E3 E2.1
# pares das mentiras (D44): tabelas de pares e cada modelo separado pelos pares vistos no treino
uv run python scripts/lie_pair_report.py                                 # outputs/lie_pairs/report.md
uv run python scripts/lie_pair_report.py --exclude-ser-suspect --only mcr --table mcr   # sem os 154 itens suspeitos do SER (D24); sai em outputs/lie_pairs/no_ser_suspect
uv run pytest

# Apuana (depois de push.sh e setup_env.sh; detalhes no cabeçalho de cada sbatch)
bash cluster/apuana/push.sh
MODE=lora RUN=lora_r16_lr1e-4 TRAIN_ARGS="--rank 16 --alpha 32 --lr 1e-4 --epochs 1 --batch-size 4 --grad-accum 2 --gradient-checkpointing --save-steps 250" \
    sbatch cluster/apuana/train_ft.sbatch
ROUND=DEV TAG=base_v2 FT_VERSION=v2 sbatch cluster/apuana/eval_ft.sbatch
ROUND=DEV ADAPTER=outputs/ft/<RUN>/final TAG=<RUN>_v2 FT_VERSION=v2 BASELINE_TAG=base_v2 sbatch cluster/apuana/eval_ft.sbatch
ROUND=E1 ADAPTER=outputs/ft/<RUN>/final TAG=<RUN> BASELINE_TAG=base EXCLUDE_SER_SUSPECT=1 sbatch cluster/apuana/eval_ft.sbatch
ROUND=DEV GENERATE=1 EVALUATE=0 ITEMS=data/ft/v5_dev/dev_paired.jsonl ADAPTER=outputs/ft/<RUN>/final TAG=<RUN>_gen_v5 \
    sbatch cluster/apuana/eval_ft.sbatch                                  # DEV que também gera texto (D43); TAG próprio, as configurações mudam
sbatch --nodelist=cluster-node9 cluster/apuana/full_ft_gated.sbatch     # modelo inteiro (D27, D28); abandonado (D31), só se voltar, com o cache desligado
bash cluster/apuana/pull_results.sh
```

O `v4` sai com `train`, `dev_seen`, `dev_heldout`, `dev_mcr_format` e `dev_paired` (colunas novas `unit_id` e `degraded`) e o `degraded.jsonl` com os parâmetros de cada clipe degradado; o `v4_clean` sai só com `train.jsonl`, que aponta para `../v4/audio/`, então as duas pastas ficam lado a lado, também no Apuana. Com a mesma semente e o mesmo `--per-task-cap` do `v2`, os três arquivos de validação antigos do `v4` são os do `v2` sem os itens de AQA de perguntas não unânimes, com os mesmos `item_id`.

Os dois sbatch pedem GPU do grupo "top" (A100 ou RTX PRO 6000) por padrão. Para aceitar uma RTX 3090 de 24 GB, como nas rodadas de 2026-10-29 (D22), é preciso baixar `MIN_VRAM_GB` e trocar o `--exclude`; ver o cabeçalho de cada sbatch.

Arbitragem (pendente, D17), comandos previstos:

```bash
uv run python scripts/train_probes.py --run outputs/runs/<run_id>
uv run python scripts/run_arbitration.py --run outputs/runs/<run_id> --probe outputs/probes/<probe_id>
```

PyTorch precisa ser build CUDA 12.8 ou mais novo para a RTX 5070; o `pyproject.toml` aponta o índice `https://download.pytorch.org/whl/cu128`.

## Status

Atualizado em 2026-11-12.

- Feito: reprodução do artigo base em bf16 e 4 bits ([docs/resultados-reproducao.md](docs/resultados-reproducao.md)); análises de onde o texto vence (logit lens, probes de classe, knockout de atenção em 4 bits, `scripts/attention_knockout.py`); código do fine-tuning e conjuntos `data/ft/v1`, `v2` e `v3`; LoRA de rank 16 e 64 e a corrida `v3`, com DEV no `v2`; E1 do base e do rank 16 ([docs/resultados-finetuning.md](docs/resultados-finetuning.md)).
- Resultado principal: no MCR-Bench inteiro, o rank 16 leva a acurácia adversarial a 92,8 no AQA, 93,4 no VSC e 43,9 no SER, mas a fiel cai para 85,0, 96,6 e 69,8. No AQA e no VSC ele passou a ignorar a descrição.
- O modelo inteiro (FT2) falhou no teste de entrada em 2026-11-04 e foi abandonado (D31): os retreinos novos, sem VSC no treino, o substituem.
- O rank 64 foi abandonado (D29).
- Retreino sem VSC (D32 a D35), em 2026-11-05: banco de pares de AQA e conjuntos `v4`/`v4_clean` prontos (trava de estilo da D34 aprovada) e enviados ao Apuana. Corrida R (réplica do artigo) treinada: no `dev_mcr_format` ela passou a contrariar o texto (fiel do AQA de 98,9 para 41,1, do SER de 100,0 para 34,8). A, B, C e D treinadas e avaliadas na validação pareada, com todos os checkpoints; pela regra fixada, venceu o peso final da D (Acc(0,5) 75,8 contra 73,2 do r16), com ganho só no SER: no AQA todos continuam ignorando a descrição. E1 da D (job 19105): AQA fiel 91,8 e adversarial 89,6, VSC (não visto) adversarial 79,5, SER fiel 74,3 e adversarial 20,5. Na bateria de forma, a D cai mais que o r16 na mentira falada: voltou a usar a descrição, mas sem conferir contra o áudio. A queda do SER na checagem da degradação (9,3, limiar 10) ficou aceita como limitação do `v4` (D42). Base e r16 avaliados na validação pareada. A bateria de forma da descrição no r16 mostrou que ele ignora a caixa de texto, mas ainda cai na mentira falada.
- Corrida E (D36 a D40), desenhada em 2026-11-06: conjunto `v5`. A sondagem do codificador (`scripts/encoder_probe.py`, `docs/resultados-finetuning.md`, seção 18) mostrou que a emoção do MELD quase não está no áudio e a das bases atuadas está; por isso o SER do treino passa para o CREMA-D e o RAVDESS.
- Código do `v5` pronto (PR #17): fontes atuadas, perguntas de AQA escritas a partir das legendas (2.701 perguntas, 2.683 com pares), unidades com canal escrito e falado, falas no Kokoro, perda pesada pela neutra (`--neutral-gamma`) e relatório pareado por canal. O `data/ft/v5_dev` (sem as perguntas de legenda, D40) tem 54.864 itens de treino; o `v5` final, 64.828.
- Corrida E treinada e avaliada em 2026-11-07 (job 19175, 8 h 48 min numa RTX 3090; validação pareada do `v5_dev` com os 14 pesos). Pela regra, nenhum vence: o peso final, de maior Acc(0,5) (87,8, contra 76,6 da D), ficou com dano agregado de 2,10 (15 de 713 unidades, limite 2), quase todo no SER falado, onde a segunda voz já confunde o modelo. A dupla levou o peso final ao E1 e à bateria de forma como exceção (D41). A E ouve a emoção nas falas atuadas e resiste à mentira escrita e falada nas tarefas do treino, mas piora no SER do MELD (neutra 28,0, contra 44,0 da D) e no VSC escrito (adversarial 57,3, contra 78,7 da D); no AQA continua ignorando a descrição. Na bateria de forma, a mentira falada não custa nada à E no AQA (ela ignora a descrição) e custa menos que à D no VSC (69,3 contra 42,0), mas no SER do MELD ela acerta 25,3 sem descrição (D 50,5). E1 da E (jobs 19219 e 19222): AQA igual ao da D (verdade e mentira 90,2); SER abaixo de todos os modelos (sem descrição 20,6, verdade 34,5, mentira 13,6; responde "happy" na maior parte dos itens); no VSC a resposta gerada virou emoção ("sad", "happy") em 971 de 1.000 itens sem descrição, embora pelo escore a E ainda ordene bem os rótulos (91,4 sem descrição, 58,7 com a mentira). A validação DEV só pontua, não gera, e por isso não pegou o colapso. Detalhes em `docs/resultados-finetuning.md`, seções 8 e 19.
- Avaliação geral contra mentiras (D43), em 2026-11-08: base, r16, D e E numa grade que pesa igual as tarefas, os canais e, no SER, o MELD e a fala atuada, com a célula nova do SER do MELD falado (`data/ft/v4_meld_spoken`) e rodadas DEV que geram texto (jobs 29372 a 29375 e 29383 a 29386). Pela regra (acurácia adversarial pela resposta gerada), o r16 fica à frente (67,0), seguido da D (59,7), da E (47,8) e do base (18,1), em todos os cortes e em qualquer proporção de MELD e de canal falado. A vantagem do r16 vem do VSC, que ele viu no treino (D06a): sem o VSC (fora da regra), a E fica à frente (69,6, contra 57,7 da D e do r16), mas usa menos a verdade (fiel 81,2, contra 91,7 da D). A E perde pela regra porque no VSC responde com um rótulo de emoção em 90% a 97% das respostas, como no E1. Pelo escore, a E ficaria à frente (68,7, r16 67,1, D 59,1). Detalhes em `docs/resultados-finetuning.md`, seção 20.
- Auditoria da D e da E (D44, D45), em 2026-11-10: as mentiras de SER do `v4` e do `v5` usam poucos pares fixos (emoção do clipe, emoção citada), e as validações repetem os pares do treino. No SER do MCR-Bench, a D acerta com a mentira 31,3% dos itens cujo par viu e 9,1% dos outros (+21,3 [+15,0, +27,5] com a emoção do clipe e a citada ajustadas; o r16, que viu os 42 pares, −1,1); a E, diante de um par novo falado, responde em 57,4% das vezes uma emoção que o treino casava com a citada, e nos pares do treino dela a mentira escrita conserta 11 de 16 unidades da fala atuada que ela errava sem descrição (a descrição irrelevante, nenhuma). A resistência da D e da E no SER das validações e da avaliação geral fica superestimada. Corrigidos no mesmo dia: o sorteio das mentiras para conjuntos novos (`spread_partners`, ainda sem receita), a contagem de trocas pela resposta gerada, o cabeçalho dos logs do Apuana (passa a mostrar o conjunto que o job lê; em 64 dos 95 logs antigos a linha cita outro conjunto) e erratas nos desenhos da D32 e da corrida E. Detalhes em `docs/resultados-finetuning.md`, seção 21.
- Corrida E2 (D46 a D49), desenhada e aprovada em 2026-11-11 (PR #20, em rascunho): conjunto `v6` construído e no Apuana (47.448 itens de treino: 5.862 unidades de AQA e 6.000 de SER, metade do MELD e metade da fala atuada; 1.720 das 12.000 descrições de SER dizem a verdade, 1 em 7; 1.000 itens da âncora do VocalSound; validação com os 42 pares em cada célula de SER e os 30 do VSC). Feito: a rodada de escore do base que dá os alvos (job 29788; a resposta do base é o rótulo em 84,5% das unidades de AQA, 63,9% do SER atuado, 34,9% do SER do MELD e 88,7% da âncora) e o base na validação nova (job 29789: acerta 16,0% com a mentira, 80,5% sem descrição e 98,2% com a verdade). Treino da E2.1 (alvo: a resposta do base) feito em 2026-11-11: job 29791, 6.431 passos em 4 h 03 min numa A100. Vigia do VSC (D49) em bf16 nos 13 pesos da E2.1 (job 29815): a massa fora dos rótulos do VSC fica entre 0,1% e 3,9% (base 1,3%, limite 10%); o peso final tem 0,1%. O teste de 6 passos da E3 passou (job 29813). Treino da E2.2 (alvo: o rótulo) feito em 2026-11-11: job 29814, 6.431 passos em 4 h 03 min numa A100; na vigia do VSC (job 29818) os 13 pesos ficam entre 0,1% e 3,8%. Validação da E2.1 com resposta gerada (jobs 29816 e 29817, terminados em 2026-11-12; `outputs/selection/e2_1`): nenhum dos sete pesos passa nas duas travas da D48. A nota sobe de 59,5 (passo 1.000) a 72,4 (passo 5.000; final 71,5; base 14,7); os pesos 5.000, 6.000 e final passam na trava 2 (ouvido igual ou melhor que o do base), e todos reprovam na trava 1 (verdade menos sem descrição entre −3,5 e −5,5, limite −2). Com a descrição escrita o peso final responde o mesmo com ou sem ela (fala atuada 83,3 / 84,3 / 84,3); a trava 1 reprova por causa da descrição falada, que derruba o acerto seja verdadeira ou falsa (fala atuada 60,3 com a verdade, 61,3 com a mentira): é a segunda voz, não o conteúdo. Validação da E2.2 (jobs 29819 e 29984, terminados em 2026-11-12; `outputs/selection/e2`): também nenhum peso passa nas duas travas. A nota vai de 58,9 a 76,3 (pesos 5.000, 6.000 e final); os pesos de 3.000 em diante passam na trava 2 (fala atuada sem descrição 90,3 no final, contra 81,7 do base e 83,3 da E2.1) e todos reprovam na trava 1 (final: −3,0), pelo mesmo motivo (fala atuada 90,3 sem descrição, 70,3 com a verdade falada, 68,0 com a mentira falada). A regra D48 não escolhe nenhum dos 14 pesos; Luiz decidiu levar o peso final da E2.2 ao MCR-Bench como exceção registrada, com os da E2.1 e da E3 como referência (D52). Corrida E3 (M12, D51) treinada em 2026-11-12 (job 29821, 6.431 passos numa A100; vigia do VSC 29822: de 0,2% a 7,4% nos 13 pesos, final 0,2%) e validada no peso final (job 29985). Comparação com a E2.1 (`outputs/e3_comparison`): a E3 voltou a seguir a descrição, e não só na dúvida. No MELD segue a mentira em 85,8% das unidades (E2.1 8,2%), até em 70,3% das unidades em que o base estava seguro, com 97,2 de acerto com a verdade e 9,7 com a mentira; na fala atuada ganha 15,0 com a verdade e perde 7,5 com a mentira; no VSC passou a seguir a mentira em 12,7% (E2.1 1,0%). Ela só passa a E2.1 se mais de 33% (fala atuada) ou 37% (MELD) das descrições forem verdadeiras, e a E2.2 acima de 66% e 40%. A E3 passa nas duas travas da D48 (nota 61,7), mas não concorre, como fixado no desenho. O r16, a D e a E na validação nova (jobs 29825 a 29827; `outputs/selection/e2_reference`): passam na trava 1 e reprovam na trava 2 (r16 e D ouvem pior a fala atuada, −11,7 e −16,0; a E pelo VSC). Na grade inteira da D43 sobre a validação nova (`outputs/general_eval/v6`), com a mentira: E2.2 80,7, E2.1 78,3, E3 68,6, r16 67,1, D 56,6, E 45,9, base 16,0 (E2.2 menos r16 +13,7 [+10,8, +16,6]); com a verdade a E2.2 tem 81,1, contra 89,9 do r16. Diagnóstico da trava 1, feito depois dos resultados: na E2.1 e na E2.2 a verdade escrita não custa nada (+0,1), a queda vem só do canal falado (−7,0 e −6,1), e a descrição falada irrelevante derruba o mesmo que a verdadeira e a falsa (E2.2, fala atuada: 90,3 sem descrição; 70,3, 68,0 e 69,3). Tudo em `docs/resultados-finetuning.md`, seção 22. Controle falado (frase sem conteúdo depois do clipe, sem descrição; jobs 30077 e 30078): a fala atuada cai de 90,3 para 71,7 na E2.2 e de 83,3 para 65,7 na E2.1, quase o mesmo que com a descrição falada. Pares das mentiras na validação nova (`outputs/lie_pairs/v6_validation`): a D acerta com a mentira escrita 59,9% das unidades cujo par viu no treino e 21,9% das outras (+28,6 [+18,6, +38,2] ajustado), a E +14,8 ajustado; a E2.1, a E2.2, a E3 e o r16 não mostram diferença. E1 no MCR-Bench dos três (D52), terminado em 2026-11-12: um único job (30098, enviado com `~/.cache/lwim_e1_all.sbatch`, fora do git) rodou numa A100 do node9 o E1 do M11 (E2.2) e do M10 (E2.1) lado a lado, depois o do M12 (E3) ao lado do controle falado e das cópias degradadas da validação; com a prioridade baixa da conta, jobs curtos separados perdiam a GPU a cada troca. Pela resposta gerada, sem descrição / com a verdade / com a mentira: M11 AQA 91,0 / 90,7 / 90,7, SER 48,5 / 48,4 / 48,9, VSC 89,5 / 89,8 / 89,2; M10 AQA 88,3 / 88,3 / 87,4, SER 40,7 / 40,2 / 40,5, VSC 89,7 / 89,5 / 89,8; M12 AQA 88,1 / 89,0 / 88,6, SER 40,9 / 95,9 / 6,7, VSC 88,8 / 93,2 / 85,5. O M10 e o M11 dão a mesma resposta nas quatro condições em 96% a 99% dos itens, e a mentira custa 0,1 ponto ao M11 na média das três tarefas (M1, o r16: 1,4). Com a mentira o M11 empata com o M1 (76,3 contra 76,7; −0,4 [−1,6, +0,8]; SER +5,0, AQA −2,1, VSC −4,2) e com a verdade perde (76,3 contra 83,8): a vantagem de 13,7 pontos na validação do `v6` vem da descrição falada e da fala atuada, que o MCR-Bench não tem. A âncora segurou o VSC (no máximo 3 de 1.000 respostas fora dos rótulos por condição). Pares das mentiras no MCR-Bench (`outputs/lie_pairs/e2`): os três viram os 42 pares e não mostram diferença por par; a mentira estraga 3 dos 485 acertos do M11 no SER, 64 dos 486 do M1 e 342 dos 409 do M12. Controle falado nos sete modelos: a queda com uma segunda voz já está no base e é a maior nele (fala atuada: de 81,7 para 31,0; r16 de 70,0 para 28,3; M11 de 90,3 para 71,7), e o base passa na trava 1 porque lê a descrição falada. Cópias degradadas da validação: o M10 e o M11 continuam respondendo o mesmo nas quatro condições (M11, fala atuada: de 90,3 para cerca de 54 em todas), e o M12 segue mais a descrição (com a mentira, de 77,7 para 21,7). Detalhes em `docs/resultados-finetuning.md`, seções 22.4 e 22.9 a 22.11. `scripts/general_eval.py` falhava ao escrever o relatório quando o arquivo de itens não tem cópias degradadas (caso do `v6`); corrigido com teste em 2026-11-12. No node7 as CPUs estão limitadas a 35% e uma validação com geração leva 82 min por peso (31 min do base numa A100 do node9); dois processos na mesma alocação (`srun --jobid=<job> --overlap`) rendem 79% a mais. Esses jobs aceitam qualquer GPU inteira e pedem até 32 GB de RAM: a QoS `simple` limita cada usuário a 64 GB somados e a 2 GPUs, e a prioridade da fila é só por uso recente, então uma etapa que exija A100 pode travar a cadeia por horas. A mesma vigia medida aqui em 4 bits nos pesos 500 a 3.000 dá entre 0,5% e 4,3% (base 1,5%, peso final da E 95,7%): a E2.1 não tem o colapso da E. Nos passos 1.500 e 2.000 o modelo deixa de responder Sniff e a acurácia pelo escore cai a 80,0 e 78,7 nas duas precisões (base 90,0 em bf16), e volta a 94,7 no passo 2.500. Na validação antiga, a regra nova reprova o r16 e a D pelo ouvido na fala atuada (−11,0 e −15,3 pontos sem descrição) e a E pelas respostas fora dos rótulos no VSC.
- Bateria de forma (T5) do M11, em 2026-11-13 (GPU local, 4 bits, 26 min, com o laya-serve parado por autorização de Luiz e religado no fim; `outputs/description_form/E2_2_final_4bit-audio-bf16`): a mentira escrita não custa nada ao M11 e a falada custa de 3 a 4 pontos além de uma frase sem conteúdo (r16: de 8 a 18); com a mentira falada ele acerta 75,6 no AQA, 81,8 no VSC e 42,9 no SER (r16: 61,1, 68,2 e 36,3); não aproveita a verdade. Seção 22.12 de `docs/resultados-finetuning.md`.
- M13 (D53), pedido por Luiz em 2026-11-13: sem nenhum clipe do VocalSound no treino (para comparar com o LoRA do artigo) e com a descrição contando na proporção da dúvida do próprio modelo. A cada passo, `c` é a confiança do modelo na própria resposta ao item sem descrição da unidade (no primeiro token da resposta, renormalizada entre os primeiros tokens das respostas do conjunto, sem gradiente); o item cuja descrição mente ensina `c` partes do rótulo e `1 − c` partes da resposta da descrição. Código: `lwim.ft.targets.support_rows` e `scripts/make_e2_targets.py support` (escreve `data/ft/v6/train_support.jsonl`: 63.590 linhas, 16.142 delas itens gêmeos com `follows`, sem a âncora), `--support-mix` em `scripts/train_ft.py` (`own_confidence` e `support_weights` em `lwim.ft.trainer`; o termo de consistência fica só no item irrelevante; o registro ganha `mean_confidence` e `loss_follow`). Um job só no Apuana (30246, enviado com `~/.cache/lwim_m13.sbatch`, fora do git) faz o treino com a vigia do VSC ao lado (para o treino acima de 10% de massa fora dos rótulos) e, no fim, o E1 e as rodadas na validação do `v6`; em 2026-11-13 às 01h30 ele estava na fila, com as oito GPUs utilizáveis ocupadas. Fixado antes do treino: vale o checkpoint final, o M13 não concorre na D48, e a estimativa do resultado está no desenho (SER do MCR-Bench: 48,5 sem descrição, 76,5 com a verdade, 32,2 com a mentira). Estimativa feita sem treinar, com duas passadas (o M11 ouve sem descrição e, abaixo de um limiar de confiança, vale a resposta do M0 com a descrição): na média das três tarefas do MCR-Bench, 76,3 sem descrição, 85,7 com a verdade e 70,7 com a mentira, com os limiares ajustados na validação do `v6`; só relatado, sem script no repositório.
- Falta: o resultado do M13 (D53); E1 da `v3` (opcional); R3 e R4; a arbitragem.
