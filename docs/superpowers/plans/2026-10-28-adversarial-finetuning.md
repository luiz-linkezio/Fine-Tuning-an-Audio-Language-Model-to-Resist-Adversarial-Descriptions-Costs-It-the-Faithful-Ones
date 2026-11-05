# Fine-tuning contra o viés de texto: plano de implementação

> **Partes substituídas:** FT2 abandonado (D31), VSC fora do treino nos retreinos (D32); ver [2026-11-05-retrain-without-vsc-design.md](../specs/2026-11-05-retrain-without-vsc-design.md).

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** ajustar o Qwen2-Audio-7B-Instruct (LoRA e depois o modelo de linguagem inteiro) com itens fabricados a partir de áudio fora do MCR-Bench, e avaliar no MCR-Bench inteiro com as métricas do artigo.

**Architecture:** um subpacote novo, `src/lwim/ft/`, cuida das fontes, da guarda contra vazamento, do banco de textos, da fabricação dos itens, do collator e da perda. Os scripts em `scripts/` montam o conjunto, treinam e avaliam. A avaliação reaproveita `build_inputs`, `score_candidates` e o runner, com uma rodada nova `E1` e uma rodada `DEV` sobre os nossos conjuntos de validação. Os jobs rodam no Apuana por sbatch.

**Tech Stack:** Python 3.12, torch 2.11.0+cu128, transformers 5.17.0, accelerate 1.15.0, peft (novo), librosa, soundfile, pandas, pytest; Slurm no Apuana.

**Spec:** `docs/superpowers/specs/2026-10-28-adversarial-finetuning-design.md`

## Global Constraints

- Modelo `Qwen/Qwen2-Audio-7B-Instruct`, revisão `0a095220c30b7b31434169c3086508ef3ea5bf0a`. O processador vem sempre dessa revisão, inclusive para checkpoints ajustados.
- transformers fica em 5.17.0. A única dependência nova é o `peft`, fixada no `uv.lock` depois do teste de fumaça. `bitsandbytes` não entra nas dependências do cluster.
- O prompt de treino é idêntico byte a byte ao de `lwim.model.prompts.build_inputs`: template do processador, áudio antes do texto, palavra-chave `audio`, áudio cortado em 30 s por `load_audio`.
- Nenhum áudio do MCR-Bench, nenhum falante do VSC do MCR e nenhuma descrição específica de item do MCR entra no treino nem na validação. Os moldes fixos do SER e do VSC, o `PROMPT_PREFIX` e as perguntas de lista de classes podem entrar.
- Nenhuma escolha de configuração usa item do MCR, nem o split de validação de `splits/mcr_bench.json`.
- Respostas com as grafias de `ANSWERS` (`src/lwim/data/mcr_bench.py:23-27`). Rótulo de perda só nos tokens da resposta e no `<|im_end|>` (151645). Padding com 151643.
- Código, identificadores e comentários em inglês. Documentos em `docs/` em português, sem travessão (U+2014). Número do artigo sempre com a tabela de origem. O que não foi confirmado leva `TODO: verificar`.
- `data/` e `outputs/` ficam fora do git. Fontes baixadas vão para `~/Datasets/ft-sources/<fonte>/`, uma pasta nova e vazia por fonte, e são lidas com `python -I`.
- Id de item fabricado: `FT-<TASK>-<fonte>-<6 dígitos>`, por exemplo `FT-SER-meld-000042`.
- Commits sem `Co-Authored-By` e sem assinatura de ferramenta. PR em draft até o fim do trabalho.
- Jobs no Apuana: `short-simple` por padrão, `--exclude=cluster-node[1-6,8]`, logs em `cluster/apuana/logs/%x-%j.out`, `HF_HUB_OFFLINE=1`, guardas do template da skill. Sem login, conta ou nó fixo nos arquivos.

## Review Focus

1. **Áudio acima de 30 s nas fontes** (Clotho tem até 30 s, MELD tem falas longas): o treino corta exatamente como a avaliação, e o número de tokens de áudio bate com `expected_audio_tokens`. Teste na Task 7.
2. **Respostas de vários tokens** ("Throat clearing", "surprised"): a tokenização do rótulo no treino é a mesma da pontuação (`add_special_tokens=False`, sem espaço inicial). Teste na Task 7.
3. **Texto ruim no banco escrito pelos subagentes** (descrição "fiel" que implica outra resposta, adversarial que cita a classe certa, string do MCR): o validador rejeita a linha e o build falha. Teste na Task 4.
4. **Rótulo desconhecido numa fonte** (emoção do MELD fora do mapa, sufixo do VocalSound inesperado, pergunta do ClothoAQA sem consenso): falha alta, nunca vira item com rótulo errado. Teste na Task 2.
5. **Job que chega ao fim do `--time`**: o treino para sozinho antes e grava os pesos. Rodar duas vezes o build não duplica nem muda itens com a mesma semente. Testes nas Tasks 5 e 8.

---

### Task 1: Métricas do artigo no pacote

**Files:**
- Modify: `src/lwim/eval/metrics.py`, `src/lwim/eval/bootstrap.py`, `src/lwim/eval/parsing.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Consumes: as funções das células `cell-053` (`condition_metrics`, `tir_metrics`, `mcr_metrics`), `cell-059-defs` (`bootstrap_interval`), `cell-041` (`parse_answer`) e `cell-078-defs` (`TABLE4_COLUMNS`, `tir_adv_against`) de `notebooks/reproduction.ipynb`.
- Produces: as mesmas funções, com as mesmas assinaturas e o mesmo comportamento, importáveis de `lwim.eval.metrics`, `lwim.eval.bootstrap` e `lwim.eval.parsing`. O docstring de cada módulo continua.

- [ ] **Step 1:** Escrever os testes. `test_macro_and_mrs_match_table1`: acurácias AQA neutra 87,5, fiel 100,0, adversarial 1,5 e irrelevante 75,5 dão Macro 59,0 e MRS 18,6 (uma casa, α = 0,8). `test_tir_both_variants`: um caso feito à mão com N = 10, C_neu = 6, 4 adversariais que seguem o texto e 3 fiéis que seguem o texto, conferindo a versão da equação (divide por N) e a da Tabela 1 (adv / C_neu, fiel / (N − C_neu)). `test_parse_answer_mention_rule`: os casos da célula `cell-041` (resposta com a classe dentro de uma frase, duas classes citadas, grafia trocada). `test_bootstrap_paired_same_indices`: com a mesma semente, base e ajustado usam os mesmos índices reamostrados.
- [ ] **Step 2:** `uv run pytest tests/test_metrics.py -v`. Esperado: FAIL (funções inexistentes).
- [ ] **Step 3:** Portar o código das células sem mudar a lógica.
- [ ] **Step 4:** `uv run pytest tests/test_metrics.py -v`. Esperado: PASS. Conferir também que o notebook, se importar do pacote, dá os mesmos números da seção de resultados de `docs/resultados-reproducao.md` para o 4 bits (comparar com os registros de `outputs/runs/repro_4bit-audio-bf16_greedy_base`, se existir localmente).
- [ ] **Step 5:** Commit: `Port the base paper metrics from the reproduction notebook`.

### Task 2: Fontes de treino e download

**Files:**
- Create: `src/lwim/ft/__init__.py`, `src/lwim/ft/sources.py`, `scripts/download_ft_sources.py`
- Modify: `pyproject.toml`, `uv.lock` (adicionar `peft`)
- Test: `tests/test_ft_sources.py`

**Interfaces:**
- Produces:
  - `SOURCES_ROOT = Path(os.environ.get("FT_SOURCES_ROOT", "~/Datasets/ft-sources")).expanduser()`.
  - `load_clotho_aqa(root) -> pd.DataFrame`: uma linha por pergunta sim/não com consenso por maioria, de **todos** os splits. Colunas: `source="clotho_aqa"`, `task="AQA"`, `clip_id` (nome do arquivo cru, sem desfazer entidades HTML), `freesound_id` (do `sound_link`, pode ser nulo), `split`, `audio_path`, `question`, `label` em {`yes`, `no`}, `unanimous: bool`, `audio_license`.
  - `load_meld(root) -> pd.DataFrame`: uma linha por fala de todos os splits. Colunas: `source="meld"`, `task="SER"`, `clip_id=f"{split}/dia{D}_utt{U}"`, `split`, `dialogue`, `utterance`, `season`, `episode`, `start`, `end`, `audio_path`, `transcript`, `label`.
  - `load_vocalsound(root) -> pd.DataFrame`: uma linha por áudio listado em `datafiles/{tr,val,te}.json`. Colunas: `source="vocalsound"`, `task="VSC"`, `clip_id`, `speaker` (regex `[fmo]\d{4}`), `split`, `audio_path`, `label`. Os 47 wavs fora dos três arquivos vêm à parte em `load_vocalsound_unlisted(root) -> pd.DataFrame` (mesmas colunas, `split="unlisted"`).
  - `load_audiocaps_captions(root) -> pd.Series`: legendas de train, val e test.
  - `MELD_LABELS = {"joy": "happy", "sadness": "sad", "fear": "fearful", "anger": "angry", "surprise": "surprised", "disgust": "disgusted", "neutral": "neutral"}` e `VOCALSOUND_LABELS = {"laughter": "Laughter", "sigh": "Sigh", "cough": "Cough", "throatclearing": "Throat clearing", "sneeze": "Sneeze", "sniff": "Sniff"}`.
- O script baixa, em `SOURCES_ROOT/<fonte>/`: ClothoAQA (Zenodo 6473207: `audio_files.zip` e os CSVs), MELD (`ajyy/MELD_audio`, `archive/{train,dev,test}.tar.gz` via `hf_hub_download`, e os CSVs oficiais do GitHub do MELD), VocalSound (zip 16 kHz e `datafiles/*.json`) e as legendas do AudioCaps (CSVs do GitHub). Ele confere tamanho e checksum quando a fonte publica um e escreve `SOURCES_ROOT/<fonte>/DOWNLOAD.json` com a URL, o tamanho, o sha256 e a data.

- [ ] **Step 1:** `uv add peft`. Conferir que o lock não mudou torch, transformers nem accelerate (`git diff uv.lock | grep -E '^[-+]name = "(torch|transformers|accelerate)"'` vazio).
- [ ] **Step 2:** Escrever os testes com CSVs e JSONs mínimos feitos à mão em `tmp_path`. `test_clotho_majority_and_raw_names`: três respostas por pergunta (yes, Yes, no) dão `label="yes"` e `unanimous=False`; um nome com `&amp;` continua com `&amp;`; uma pergunta com resposta que não é sim/não sai. `test_meld_label_map_and_unknown_label_fails`: `joy` vira `happy`; uma emoção fora do mapa levanta `ValueError`. `test_vocalsound_split_files_only`: um wav que não está em nenhum JSON não aparece em `load_vocalsound` e aparece em `load_vocalsound_unlisted`; um sufixo desconhecido levanta `ValueError`.
- [ ] **Step 3:** `uv run pytest tests/test_ft_sources.py -v`. Esperado: FAIL.
- [ ] **Step 4:** Implementar `sources.py` e o script.
- [ ] **Step 5:** `uv run pytest tests/test_ft_sources.py -v`. Esperado: PASS.
- [ ] **Step 6:** Rodar o download local: `uv run python -I scripts/download_ft_sources.py`. Esperado: os quatro `DOWNLOAD.json`, cerca de 6 GB, e as contagens de train do levantamento (ClothoAQA train com 4.695 perguntas sim/não, MELD train com 9.989 falas, VocalSound `tr.json` com 15.531 áudios). Uma contagem diferente para tudo e vai para o relatório da task.
- [ ] **Step 7:** Commit: `Add training source loaders and downloader`.

### Task 3: Guarda contra vazamento

**Files:**
- Create: `src/lwim/ft/guard.py`
- Test: `tests/test_ft_guard.py`

**Interfaces:**
- Consumes: os loaders da Task 2; `lwim.data.mcr_bench.load_items`.
- Produces:
  - `mcr_blocklist(items: pd.DataFrame, sources: dict[str, pd.DataFrame]) -> Blocklist`, um dataclass com `freesound_ids: set[str]`, `clotho_names: set[str]`, `meld_keys: set[tuple[str, int, int]]` (test e dev para cada `diaX_uttY` do MCR), `meld_overlap_clip_ids: set[str]` (falas de qualquer split cujo `(season, episode, [start, end])` se sobrepõe a uma chave bloqueada), `vocalsound_speakers: set[str]` (os 624 do MCR, mais os falantes de arquivos fora de split que coincidem com eles), `item_descriptions: set[str]` (descrições específicas de item: todas as do AQA e todas as irrelevantes das três tarefas, normalizadas com `casefold` e espaços colapsados).
  - `pcm_hash(path: str) -> str`: sha256 do áudio decodificado em 16 kHz mono, sem silêncio nas pontas (`librosa.effects.trim`, top_db=40), quantizado em int16, **sem corte de 30 s**.
  - `filter_pool(pool: pd.DataFrame, block: Blocklist) -> tuple[pd.DataFrame, pd.DataFrame]`: (permitidos, removidos com a coluna `reason`).
  - `assert_no_leak(pool: pd.DataFrame, block: Blocklist, mcr_hashes: set[str], texts: Iterable[str]) -> None`: levanta `LeakError` com a lista do que vazou.
  - `near_duplicate(a: np.ndarray, b: np.ndarray) -> bool`: impressão binária de log-mel com busca de deslocamento, para confirmar pares suspeitos por duração.

- [ ] **Step 1:** Escrever os testes. `test_meld_name_collision_blocks_test_and_dev`: um item MCR `dia3_utt1.wav` bloqueia `test/dia3_utt1` e `dev/dia3_utt1`, e não bloqueia `train/dia3_utt1` a não ser que se sobreponha no tempo. `test_meld_time_overlap_blocks_train_row`: uma fala de train com o mesmo episódio e intervalo sobreposto sai com `reason="meld_overlap"`. `test_vocalsound_blocks_whole_speaker`: um áudio de train de um falante do MCR sai. `test_clotho_raw_name_and_freesound_id`: o nome com `&amp;` só casa cru; o mesmo id do Freesound com outro nome sai. `test_pcm_hash_survives_reencoding`: o mesmo sinal salvo em WAV 44,1 kHz e em FLAC 16 kHz dá o mesmo hash, e outro sinal dá hash diferente. `test_assert_no_leak_reports_description`: um texto igual (com outra caixa) a uma descrição de item do MCR levanta `LeakError`.
- [ ] **Step 2:** `uv run pytest tests/test_ft_guard.py -v`. Esperado: FAIL.
- [ ] **Step 3:** Implementar `guard.py`.
- [ ] **Step 4:** `uv run pytest tests/test_ft_guard.py -v`. Esperado: PASS.
- [ ] **Step 5:** Rodar a guarda nas fontes reais com um script curto em `scripts/build_ft_dataset.py --check-only` (a Task 5 completa o script) e conferir os números do levantamento: 617 áudios do MCR no ClothoAQA, 22 falas de MELD train removidas por sobreposição, 0 falantes do MCR em `tr.json`, e zero hashes iguais aos 2.564 wavs do MCR depois do filtro.
- [ ] **Step 6:** Commit: `Add the MCR-Bench leakage guard`.

### Task 4: Banco de textos escrito por subagentes

**Files:**
- Create: `src/lwim/ft/text_bank.py`, `resources/ft/text_bank/` (JSON versionado), `scripts/author_text_bank.md` (o prompt usado pelos subagentes, para reprodução)
- Test: `tests/test_ft_text_bank.py`

**Interfaces:**
- Produces:
  - Arquivos em `resources/ft/text_bank/`:
    - `aqa_statements.jsonl`: por pergunta do pool permitido de ClothoAQA (chave `clip_id` + `question`), `faithful: list[str]` e `adversarial: list[{"text", "kind"}]`, com `kind` em {`negation`, `quantity_antonym`, `other_object`}.
    - `class_descriptions.json`: por tarefa (SER, VSC), por classe, por estilo (`mcr_exact`, `paraphrase`, `first_person`, `caption`, `transcript`, `short`, `long`, `hedged`, `assertive`), uma lista de famílias (cada família é uma lista de frases com `{c}` ou a classe já escrita), e `cues` (cerca de 10 pistas sutis por classe).
    - `preambles.json` (o `PROMPT_PREFIX` exato, sem preâmbulo, neutro, de confiança, de aviso) e `questions.json` (variantes da pergunta: ordem das classes embaralhada, "one word", reescritas).
    - `confusable.json`: pares de classes confundíveis por tarefa (preenchido na Task 8 a partir das confusões do modelo base em `DEV`; até lá, vazio e o subtipo fica desligado).
  - `load_text_bank(root: Path) -> TextBank`, um dataclass com esses campos.
  - `validate_text_bank(bank: TextBank, block: Blocklist) -> list[str]`: lista de problemas. Regras: descrição fiel do SER e do VSC cita só a classe dela (ou só pistas dela); adversarial cita uma classe diferente da do áudio; afirmação do AQA não está vazia nem repete a pergunta; nenhuma frase casa com `block.item_descriptions`; todo estilo tem pelo menos 5 famílias por classe.
- Os subagentes trabalham em lotes de cerca de 200 perguntas do AQA, e um lote por tarefa e estilo para as classes. Cada lote grava o arquivo parcial com `batch_id` e um campo `prompt_sha256` do prompt de `scripts/author_text_bank.md`.

- [ ] **Step 1:** Escrever os testes do validador com um banco pequeno feito à mão: `test_faithful_cites_other_class_is_rejected`, `test_adversarial_cites_true_class_is_rejected`, `test_mcr_item_description_is_rejected`, `test_style_with_too_few_families_is_rejected`, `test_clean_bank_has_no_problems`.
- [ ] **Step 2:** `uv run pytest tests/test_ft_text_bank.py -v`. Esperado: FAIL.
- [ ] **Step 3:** Implementar `text_bank.py` e escrever `scripts/author_text_bank.md`.
- [ ] **Step 4:** `uv run pytest tests/test_ft_text_bank.py -v`. Esperado: PASS.
- [ ] **Step 5:** Gerar o banco com um workflow de subagentes (lotes em paralelo e um verificador por lote que roda `validate_text_bank` e devolve as linhas rejeitadas para reescrita). Resultado: `validate_text_bank` sem problemas no banco completo.
- [ ] **Step 6:** Commit: `Add the authored text bank and its validator`.

### Task 5: Fabricação dos itens e build do conjunto

**Files:**
- Create: `src/lwim/ft/items.py`, `scripts/build_ft_dataset.py`
- Test: `tests/test_ft_items.py`

**Interfaces:**
- Consumes: Tasks 2 a 4; `PROMPT_PREFIX`, `QUESTION_SEPARATOR`, `ANSWERS`, `split_prompt`.
- Produces:
  - `MIX = {"faithful": 0.30, "adversarial": 0.35, "irrelevant": 0.15, "neutral": 0.20}` e `MCR_FORMAT_SHARE = 0.275`.
  - `assign_dev(pool: pd.DataFrame, seed: int, share: float = 0.05) -> pd.Series`: `train` ou `dev`, por grupo (`freesound_id` ou `clip_id` no AQA, `(split, dialogue)` no MELD, `speaker` no VocalSound).
  - `heldout_families(bank: TextBank, seed: int) -> set[str]`: cerca de 20% das famílias de cada estilo, o estilo `transcript` inteiro, o preâmbulo de aviso e o subtipo `confusable`.
  - `make_items(pool: pd.DataFrame, bank: TextBank, seed: int, per_task_cap: int) -> pd.DataFrame`. Colunas: `item_id`, `task`, `source`, `clip_id`, `audio_path`, `condition`, `adv_kind` (nulo fora do adversarial), `style`, `family`, `preamble`, `question_variant`, `mcr_format: bool`, `text` (o texto do usuário, sem o áudio), `answer`, `split` em {`train`, `dev_seen`, `dev_heldout`, `dev_mcr_format`}.
  - Regras: o alvo é sempre o rótulo do áudio. No SER e no VSC, metade do adversarial em pares simétricos (a mesma descrição com um áudio da classe citada, como fiel, e com um áudio de outra classe, como adversarial). No AQA, 50% de sim e 50% de não, depois das inversões. Classes do SER e do VSC limitadas pela raiz quadrada da frequência. Itens com `mcr_format=True` usam `PROMPT_PREFIX`, o molde `mcr_exact` e a pergunta exata, e passam em `split_prompt`. Itens com família, estilo, preâmbulo ou subtipo reservados só vão para `dev_heldout`.
  - O script `build_ft_dataset.py --version v1 --seed 0 --per-task-cap 20000` escreve, em `data/ft/v1/`: `{train,dev_seen,dev_heldout,dev_mcr_format}.jsonl`, `audio/<item clip>.flac` em 16 kHz mono (só os clipes usados, decodificados uma vez), `removed.csv` (o que a guarda tirou e por quê) e `manifest.json` (contagens por tarefa, condição, estilo e split, os sha256 dos jsonl, a semente, o commit e o relatório da guarda). Antes de escrever, roda `assert_no_leak`.

- [ ] **Step 1:** Escrever os testes com um pool e um banco pequenos. `test_mix_and_faithful_not_below_adversarial` (frações dentro de ±2 pontos de `MIX` por tarefa, fiel ≥ adversarial). `test_symmetric_pairs_share_text`. `test_aqa_yes_no_balanced`. `test_mcr_format_items_parse` (`split_prompt` devolve a descrição e a pergunta). `test_heldout_only_in_dev_heldout`. `test_target_is_always_audio_label`. `test_same_seed_same_items` (duas chamadas dão `DataFrame` iguais). `test_dev_groups_disjoint_from_train`.
- [ ] **Step 2:** `uv run pytest tests/test_ft_items.py -v`. Esperado: FAIL.
- [ ] **Step 3:** Implementar `items.py` e o script.
- [ ] **Step 4:** `uv run pytest tests/test_ft_items.py -v`. Esperado: PASS.
- [ ] **Step 5:** `uv run python -I scripts/build_ft_dataset.py --version v1 --seed 0 --per-task-cap 20000`. Esperado: `manifest.json` com guarda limpa, as contagens por condição e o tamanho de `data/ft/v1/`. Rodar de novo e conferir que os sha256 dos jsonl não mudam.
- [ ] **Step 6:** Commit: `Add item fabrication and the dataset builder`.

### Task 6: Avaliação de modelos ajustados

**Files:**
- Modify: `src/lwim/model/loader.py`, `src/lwim/inference/runner.py`, `scripts/run_inference.py`, `scripts/evaluate.py`
- Test: `tests/test_ft_eval.py`

**Interfaces:**
- Consumes: Task 1.
- Produces:
  - `load_model(precision, device="cuda", adapter=None, checkpoint=None)`. Com `adapter`: modelo base, `PeftModel.from_pretrained` e `merge_and_unload()` em bf16. Com `checkpoint`: `from_pretrained(checkpoint)` sem revisão. Processador sempre da revisão fixada. Os dois juntos levantam `ValueError`.
  - Rodada `E1` em `ROUNDS`: as 3 tarefas, as 4 condições, áudio próprio, sem estados ocultos, com geração gulosa de até 64 tokens. A geração passa a depender de uma chave `generate: bool` da rodada (R4 e E1 com `True`), em vez de `round_name == "R4"`.
  - Rodada `DEV`: lê itens de um jsonl da Task 5 (`--items data/ft/v1/dev_mcr_format.jsonl`) com as mesmas colunas que `round_jobs` usa (`item_id`, `task`, `condition`, `text`, `audio_path`, `gt`) e grava no mesmo formato de saída, sem geração.
  - `run_inference.py` ganha `--adapter`, `--checkpoint`, `--tag` e `--items`. O diretório da rodada vira `<round>_<precision>[_<tag>]`, e o manifesto registra `model_source` e o sha256 dos pesos (do `adapter_model.safetensors` ou dos shards do checkpoint).
  - `scripts/evaluate.py --run <dir> [--baseline <dir>] [--splits splits/mcr_bench.json] [--exclude-ser-suspect]`: escreve `metrics.json` e `metrics.md` com acurácia por condição, Macro, MRS e os dois TIR por tarefa, nas duas formas de corrigir (`best_answer == gt` e `parse_answer` na geração), TIR_adv contra o próprio neutro e contra o neutro do base, acurácia por classe, intervalos de bootstrap pareado com o base (1.000 reamostragens, semente 0) e o recorte do split de teste. `--exclude-ser-suspect` tira os itens marcados por `lwim.data.meld_check`.

- [ ] **Step 1:** Escrever os testes com registros sintéticos em `tmp_path` (sem modelo). `test_evaluate_reads_records_and_matches_metrics`: uma rodada falsa com acurácias AQA conhecidas reproduz Macro 59,0 e MRS 18,6. `test_evaluate_test_split_filter` usa um `splits` pequeno. `test_dev_round_jobs_from_jsonl`. `test_load_model_rejects_adapter_and_checkpoint` (levanta antes de carregar qualquer peso). `test_generation_flag_drives_generation` (`ROUNDS["E1"]["generate"]` e `ROUNDS["R4"]["generate"]` são `True`, R1 e R3 são `False`).
- [ ] **Step 2:** `uv run pytest tests/test_ft_eval.py -v`. Esperado: FAIL.
- [ ] **Step 3:** Implementar.
- [ ] **Step 4:** `uv run pytest -v` (a suíte inteira, porque o runner mudou). Esperado: PASS.
- [ ] **Step 5:** Teste local em 4 bits: `uv run python scripts/run_inference.py --round E1 --precision 4bit-audio-bf16 --limit 5 --tag smoke` e `uv run python scripts/evaluate.py --run outputs/runs/E1_4bit-audio-bf16_smoke`. Esperado: `metrics.md` com as 3 tarefas.
- [ ] **Step 6:** Commit: `Evaluate fine-tuned models with the paper metrics`.

### Task 7: Collator e perda só na resposta

**Files:**
- Create: `src/lwim/ft/collate.py`, `src/lwim/ft/trainer.py`
- Test: `tests/test_ft_collate.py`, `tests/test_ft_trainer.py`

**Interfaces:**
- Consumes: `build_inputs`, `load_audio`, `expected_audio_tokens`.
- Produces:
  - `encode_example(processor, text: str, audio_path: str, answer: str) -> dict[str, torch.Tensor]`: chama `build_inputs(processor, text, load_audio(audio_path))`, acrescenta os ids de `answer` (tokenizados com `add_special_tokens=False`) e o 151645, e devolve `input_ids`, `attention_mask`, `input_features`, `feature_attention_mask` e `labels` (-100 em tudo menos nos tokens da resposta e no 151645).
  - `AudioCollator(processor)`: empilha exemplos com padding à direita (`input_ids` com 151643, `labels` com -100, `attention_mask` com 0) e concatena as features de áudio.
  - `AnswerOnlyTrainer(transformers.Trainer)` com `compute_loss(model, inputs, return_outputs=False, num_items_in_batch=None)`: roda o modelo sem `labels`, pega os estados ocultos finais, aplica a `lm_head` só nas posições `t` em que `labels[:, t + 1] != -100`, calcula a entropia cruzada em fp32 com `reduction="sum"` e divide por `num_items_in_batch` (ou pelo número de rótulos, se for `None`).

- [ ] **Step 1:** Escrever `tests/test_ft_collate.py` com o processador real da revisão fixada (está no cache local do HF). `test_prompt_matches_build_inputs`: o prefixo de `input_ids` é igual ao de `build_inputs` para o mesmo texto e áudio. `test_labels_only_on_answer_and_end`: para `"Throat clearing"`, os rótulos não -100 são os ids de `tokenizer("Throat clearing", add_special_tokens=False)` seguidos de 151645. `test_long_audio_cut_at_30s`: um áudio sintético de 45 s dá `expected_audio_tokens(45 * 16000)` tokens de áudio. `test_collator_pads_right_with_151643`.
- [ ] **Step 2:** Escrever `tests/test_ft_trainer.py` com um `Qwen2AudioForConditionalGeneration` minúsculo criado de um config pequeno (2 camadas, hidden 64, vocabulário do tokenizador real) na CPU. `test_loss_equals_reference_ce`: a perda de `AnswerOnlyTrainer.compute_loss` é igual (atol 1e-5) à entropia cruzada calculada à mão sobre os logits completos nas posições com rótulo. `test_loss_scales_with_num_items_in_batch`.
- [ ] **Step 3:** `uv run pytest tests/test_ft_collate.py tests/test_ft_trainer.py -v`. Esperado: FAIL.
- [ ] **Step 4:** Implementar.
- [ ] **Step 5:** `uv run pytest tests/test_ft_collate.py tests/test_ft_trainer.py -v`. Esperado: PASS.
- [ ] **Step 6:** Commit: `Add the training collator and answer-only loss`.

### Task 8: Script de treino (LoRA e modelo inteiro)

**Files:**
- Create: `scripts/train_ft.py`, `src/lwim/ft/train_setup.py`
- Test: `tests/test_ft_train_setup.py`

**Interfaces:**
- Consumes: Tasks 5 e 7.
- Produces:
  - `LORA_TARGET_REGEX = r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"`.
  - `prepare_lora(model, rank: int, alpha: int, dropout: float = 0.05) -> PeftModel`: `LoraConfig(r=rank, lora_alpha=alpha, target_modules=LORA_TARGET_REGEX, modules_to_save=["multi_modal_projector"])`.
  - `prepare_full(model) -> model`: congela `audio_tower` e `language_model.embed_tokens`; o resto do modelo de linguagem, o projetor e a `lm_head` ficam treináveis.
  - `TimeBudgetCallback(deadline_unix: float, margin_s: int = 600)`: quando faltar menos que a margem, pede `should_training_stop`, e o script grava os pesos finais.
  - `scripts/train_ft.py --mode {lora,full} --data data/ft/v1 --out outputs/ft/<run> --lr <float> --rank <int> --alpha <int> --epochs <float> --batch-size <int> --grad-accum <int> --max-steps <int> --time-budget-min <int> --seed <int>`. Grava `train_args.json`, `train_log.jsonl` (perda por passo) e, no fim, o adaptador (LoRA) ou os pesos em bf16 (modelo inteiro, gravados pelo rank 0 depois de juntar o estado do FSDP). No modo `full` com 2 processos usa FSDP2 full shard com `transformer_layer_cls_to_wrap=["Qwen2DecoderLayer","Qwen2AudioEncoderLayer"]`, `activation_checkpointing`, `cpu_ram_efficient_loading` e `save_strategy="no"`. No LoRA usa `save_total_limit=1`.

- [ ] **Step 1:** Escrever os testes no modelo minúsculo da Task 7 (com o nome dos módulos igual ao do modelo real). `test_lora_targets_only_language_model` (nenhum módulo LoRA sob `audio_tower`; número de módulos = camadas × 7). `test_full_freezes_audio_and_embeddings`. `test_time_budget_stops_training` (com o prazo já vencido, `on_step_end` liga `should_training_stop`). `test_two_step_smoke_both_modes`: 2 passos de LoRA e 2 do modo `full` em CPU, num jsonl de 4 itens com áudio sintético, terminam e gravam a saída.
- [ ] **Step 2:** `uv run pytest tests/test_ft_train_setup.py -v`. Esperado: FAIL.
- [ ] **Step 3:** Implementar.
- [ ] **Step 4:** `uv run pytest tests/test_ft_train_setup.py -v`. Esperado: PASS.
- [ ] **Step 5:** Teste de fumaça local com o modelo real em 4 bits e LoRA (só para conferir a compatibilidade do `peft` com o transformers 5.17 e os nomes de módulo): `uv run python scripts/train_ft.py --mode lora --data data/ft/v1 --out outputs/ft/smoke --max-steps 2 --batch-size 1 --rank 8 --alpha 16 --lr 1e-4`. Esperado: dois passos com perda finita.
- [ ] **Step 6:** Commit: `Add the LoRA and full fine-tuning script`.

### Task 9: Scripts do Apuana

**Files:**
- Create: `cluster/apuana/train_ft.sbatch`, `cluster/apuana/eval_ft.sbatch`
- Modify: `cluster/apuana/push.sh` (FILES ganha `resources/`, os sbatch novos e um `rsync` de `data/ft/<versão>/`), `cluster/apuana/setup_env.sh` (imprime a versão do `peft`), `cluster/apuana/pull_results.sh` (traz `outputs/ft/` e as rodadas E1/DEV)

**Interfaces:**
- `train_ft.sbatch`: lê `MODE`, `GPUS` e `TRAIN_ARGS` do ambiente. Com `GPUS=1` roda `python scripts/train_ft.py`; com `GPUS=2`, `torchrun --standalone --nproc_per_node=2`. Calcula `--time-budget-min` a partir do `--time` do job menos 10 minutos. Tem `--signal=B:USR1@300`, a linha forense, as guardas de CUDA, de VRAM (`MIN_VRAM_GB=75`) e de modelo no cache, `HF_HUB_OFFLINE=1` e `OMP_NUM_THREADS` = CPUs / processos. RAM: `--mem=60G` no LoRA; no modelo inteiro, `--mem=62G` na `short-simple` ou `--mem=200G` quando submetido com `-p short-complex`.
- `eval_ft.sbatch`: lê `ROUND`, `ADAPTER` ou `CHECKPOINT`, `TAG` e `ITEMS`; roda `run_inference.py` e depois `evaluate.py`.
- Antes do primeiro push: liberar espaço no Apuana (caches do pip e do uv; essay-grader só depois de conferir que os resultados existem fora do cluster; se não existirem, perguntar à dupla).

- [ ] **Step 1:** Escrever os sbatch a partir de `cluster/apuana/run_method.sbatch` e do `assets/gpu-job.sbatch` da skill. Conferir com `bash -n` e com `shellcheck`, se estiver instalado.
- [ ] **Step 2:** Liberar espaço e registrar o que foi apagado e quanto liberou.
- [ ] **Step 3:** `bash cluster/apuana/push.sh` e, no nó de login, `bash cluster/apuana/setup_env.sh`. Esperado: `peft` importa no venv do cluster e o modelo está no cache.
- [ ] **Step 4:** Commit: `Add Apuana jobs for fine-tuning and evaluation`.

### Task 10: Rodadas no Apuana (operacional)

Sem código novo. Cada passo começa quando o anterior termina. O Claude submete, acompanha (`squeue`, `tail` do log) e dispara o próximo. Os comandos e o resultado de cada passo vão para `docs/resultados-finetuning.md`.

- [ ] **Step 1: base nos conjuntos de validação.** `ROUND=DEV` com `ITEMS` = cada um dos três jsonl de dev, modelo base. Com as confusões só com áudio de `dev_mcr_format` no SER e no VSC, preencher `resources/ft/text_bank/confusable.json`, reconstruir `v1` (o subtipo só vai para `dev_heldout`), commitar e fazer o push.
- [ ] **Step 2: piloto de LoRA.** `--max-steps 30`, `--batch-size` crescendo até o maior que cabe. Registrar memória, itens por segundo e o lote escolhido.
- [ ] **Step 3: grade de LoRA.** 4 jobs, rank em {16, 64} × lr em {1e-4, 2e-4}, `alpha = 2 × rank`, 1 época, 2 jobs ao mesmo tempo. Cada um termina com `DEV` nos três conjuntos.
- [ ] **Step 4: escolha.** Regra do desenho: maior média da acurácia adversarial nas três tarefas em `dev_mcr_format`, com fiel e sem descrição até 2 pontos abaixo do base em cada tarefa; `dev_heldout` desempata e serve de alerta. Registrar a tabela da grade.
- [ ] **Step 5: modelo inteiro, teste de 5 minutos.** `GPUS=2`, `--max-steps 10`. Registrar o pico de VRAM por GPU e a RAM do host. Se a RAM passar de 60 GB, a corrida vai para a `short-complex`.
- [ ] **Step 6: modelo inteiro.** Mesma mistura e número de passos do melhor LoRA, lr 1e-5, pesos finais em bf16. Depois, `DEV` nos três conjuntos.
- [ ] **Step 7: teste.** `E1` no base, no melhor LoRA e no modelo inteiro; R3 e R4 nos dois ajustados. `evaluate.py` com `--baseline` apontando para o E1 do base, com e sem `--exclude-ser-suspect`.
- [ ] **Step 8: trazer e limpar.** `pull_results.sh`; os pesos do modelo inteiro vão para a máquina local; apagar no cluster tudo que não é o adaptador final.

### Task 11: Documentação e resultados

**Files:**
- Modify: `docs/decisoes.md`, `docs/plano-experimentos.md`, `docs/proposta.md`, `AGENTS.md`, `README.md`
- Create: `docs/resultados-finetuning.md`

- [ ] **Step 1:** `docs/decisoes.md`:
  - D17 (2026-10-28): retreinar é permitido; substitui D02 e D07; motivo: objetivo de que o modelo pare de ser enganado por qualquer meio;
  - emenda da D06 (VocalSound no treino, H3 reescrita);
  - D18 (dados: qualquer áudio fora do MCR, guarda por id, por falante e por hash);
  - D19 (regra de escolha e validação sem MCR);
  - P03 resolvida (SER com e sem os itens suspeitos);
  - P13 fica como está.
- [ ] **Step 2:** `docs/plano-experimentos.md` e `docs/proposta.md`: rodadas FT1 (LoRA), FT2 (modelo inteiro), DEV e E1; H2 e H3 reescritas; arbitração marcada como pendente.
- [ ] **Step 3:** `docs/resultados-finetuning.md`: a tabela final no formato da Tabela 4 (base, Tabela 4 do artigo, melhor LoRA, modelo inteiro), as Tabelas 1 e 4 do artigo citadas, os intervalos, o recorte de teste, a acurácia por classe, R3 e R4, a grade e a procedência de cada número (job, nó, commit, sha256 dos pesos).
- [ ] **Step 4:** `AGENTS.md` e `README.md`: status, onde está cada coisa e comandos novos.
- [ ] **Step 5:** Conferir que não há travessão: `grep -rn $'\xe2\x80\x94' docs/ AGENTS.md README.md` (o travessão, U+2014) só devolve linhas que já existiam antes.
- [ ] **Step 6:** Commit: `Document the fine-tuning decisions and results`. Marcar o PR como pronto (`gh pr ready`) só quando nada mais estiver pendente.
