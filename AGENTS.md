# AGENTS.md

Context for coding agents (Claude Code, Codex and similar) that work in this repository.

## Project

**Listen When It Matters**: a study of the text bias of Qwen2-Audio-7B-Instruct on MCR-Bench (Wang et al., *When Audio and Text Disagree: Revealing Text Bias in Large Audio-Language Models*, EMNLP 2025). Audio-language models follow the description in the prompt when it contradicts the audio. The project has three parts: a reproduction of the base paper, an analysis inside the model (logit lens, probes, attention knockout) and retraining against false descriptions (13 LoRA adapters, M1 to M13, and the whole language model, M14).

Course project of IN1157 (Hybrid Intelligent Systems, CIn/UFPE, 2026.2), by Luiz Henrique Brito and José Ronaldo. The original proposal was an arbitration at inference time (a linear probe estimates the probability of conflict and a rule mixes the scores with and without the text). Since 2026-10-28 retraining is the main path (D17), and the arbitration was never built.

The work is finished: the last model (M14) was trained and tested on 2026-11-14 and the repository was prepared for release on 2026-12-12. What was not done is listed in `EXPERIMENTS.md`, section 7.

## Where things are

| Path | Content |
|---|---|
| `README.md` | Landing page: the finding, the main table, quickstart |
| `EXPERIMENTS.md` | The catalog (D50, D57): training sets `v1` to `v7`, models `M0` to `M14`, tests `T1` to `T8`, every experiment in one table, main results, code map and how to run each step |
| `docs/mcr-bench-data.md` | Real format of the MCR-Bench JSONs, statistics, problems in the data, tokenization of the answers |
| `docs/experiment-plan.md` | The plan up to 2026-11-08: rounds, file formats, experiment matrix, metrics |
| `docs/decisions.md` | Decisions taken (D01...) and questions left open (P01...) |
| `docs/results-reproduction.md` | Our numbers next to the paper's (Tables 1, 3 and 4, Figures 4 to 6), bf16 and 4-bit, with intervals and provenance |
| `docs/results-finetuning.md` | Every retraining result, section by section, with intervals and job ids |
| `notebooks/` | `reproduction.ipynb`, `interpretability.ipynb`, `architecture.ipynb` |
| `src/lwim/` | The package: `data`, `model`, `inference`, `eval`, `ft`, `interp`, `probes` |
| `scripts/` | One entry point per step, usage in each docstring |
| `tests/` | Unit tests, CPU only |
| `resources/ft/text_bank/` | The versioned text banks the training sets are built from |
| `reports/` | Figures with their CSVs (`scripts/paper_figures.py`) and the knockout summary |
| `cluster/apuana/` | Slurm jobs and sync scripts for Apuana (CIn/UFPE); usage in each header |
| `data/`, `outputs/` | Built sets, adapters, runs and reports; large, regenerable, out of git |

Read `docs/decisions.md` before changing anything about the method.

Local only, in `.gitignore`, never to be committed: `paper/`, `docs/superpowers/` (the design notes the decisions cite), `docs/explainer/`, `docs/*.pdf`, `docs/referencias.bib`, `docs/artigo-base.md`, `docs/proposta.md`, `docs/comparacao-benchmarks.md`, `.claude/` and `skills-lock.json`. They are not part of the current tree; the git history up to 2026-12-06 still holds the ones that were tracked before.

**Names (D50).** Use `v`, `M`, `T` and `D` names in new text. The folders, the logs, the code docstrings and the documents under `docs/` keep the run names of the time: M0 = base, M1 = LoRA r16, M2 = r64, M3 = the `v3` run, M4 = A, M5 = R, M6 = B, M7 = C, M8 = D, M9 = E, M10 = E2.1, M11 = E2.2, M12 = E3, M13 = `M13_support`, M14 = `M14_full`; T1 = E1, T2 = DEV on `v2`, T3 = paired validation, T4 = general evaluation (D43), T5 = description form, T6 = lie pairs (D44), T7 = VSC watch (D49), T8 = E3 against E2 (D51).

## Facts about the data that prevent mistakes

- The official MCR-Bench repository has no evaluation code. The data is a zip on Google Drive (`docs/mcr-bench-data.md`).
- The fields `faithful`, `adversarial` and `irrelevant` already hold the **whole prompt**; `neutral` is the question alone. AQA puts `Question:` before the question; SER and VSC do not.
- AQA is 100% yes/no. The answer sets of the three tasks are closed.
- SER has 53 repeated audio files, 38 of them with different labels (file names collide between the test and dev splits of MELD). All the SER audio is from MELD test; the 154 items whose label only matches MELD dev are reported apart (D24).
- MELD test reuses the same audio in neighbouring utterances: 22 utterances outside MCR-Bench have the audio of one that is in it. This is why the leakage guard checks content, not only names (D18).
- In the jsonl files of `data/ft/`, `audio_path` is relative to the folder of the jsonl itself, and the answer column is `answer`.
- The class word of the description alone separates faithful from adversarial with 69.8% in SER. This is why style controls matter.
- In `v4` and `v5`, the function that picks the emotion each SER lie names (`symmetric_partners`) gives each emotion a few fixed ones: 18 of the 42 pairs in M8's training, 31 in M9's, and the paired validations repeat the training pairs. Resistance to the lie in SER measured there is overestimated (D44). A new set uses the random draw (`spread_partners`); in a small set the 42 pairs must come out by construction.
- The CREMA-D file `1076_MTI_SAD_XX.wav` is digital silence. `load_crema_d` does not exclude it and it entered the training of `v5` and `v5_dev` (4 items); `scripts/encoder_probe.py` excludes it (`CREMA_D_SILENT`). Exclude it in a new set.
- In the Qwen2-Audio tokenizer, `Sigh` and `Sneeze` start with the same token. Score answers over the whole sequence, not the first token.
- The model's default generation settings sample; every run here uses greedy decoding.
- The TIR definition in Section 3.3 of the paper does not reproduce its Table 1. Compute both versions (P01).

## Conventions

- Everything in the repository is in English: documentation, code, file names, identifiers and comments. The documents under `docs/` were written in Portuguese and translated on 2026-12-12 (D57).
- In text, no em dash (U+2014) and no clichés typical of machine-written text.
- Numbers from the paper always with their table or section (for example "Table 4"). Our numbers always with their source: which data, which selection, which run.
- Never invent numbers, library versions or details of the paper. What was not confirmed gets the marker `TODO: verificar`.
- Say what kind each named thing is (base model, LoRA adapter, training set, test); say "checkpoint" for a saved state of a model.
- Versions are pinned in `uv.lock` (D14), not in `pyproject.toml`.
- `data/` and `outputs/` stay out of git. `splits/`, `resources/` and `reports/` are in git.
- Item id: `<task>-<4-digit index in the JSON>`, for example `AQA-0042`.
- Run outputs go to `outputs/runs/<run_id>/<task>/<condition>/{records.jsonl,scores.npy,hidden.npy}` plus `manifest.json`.
- **Never edit `scripts/author_text_bank.md`, `scripts/author_aqa_pairs.md` or `scripts/author_caption_questions.md`**, not even whitespace: the text banks record the sha256 of each file (`prompt_sha256`) and `scripts/build_ft_dataset.py` refuses a pair bank or a caption-question bank whose recorded hash is not the sha256 of its file (the hash of `author_text_bank.md` is recorded and not compared).
- `notebooks/reproduction.ipynb` has contracts: `cluster/apuana/run_reproduction.sbatch` rewrites its `PRECISION = "..."` and `LIMIT = ...` lines, and its stored outputs are those of the real run. Do not rename those lines, strip the outputs or renumber the cells.

## Work rules

- Before an architecture decision or a change of scope, ask the authors.
- Every new decision goes into `docs/decisions.md` with its date and reason.
- Branches: `main` <- `dev` <- a topic branch with an English name. Do not commit on `main` or `dev` directly.
- Do not put yourself as author or co-author of commits, and add no tool signature to commits or pull requests.

## Commands

```bash
uv sync --extra local --extra dev          # environment; "local" adds 4-bit loading
uv run pytest                              # unit tests, CPU only
uv run ruff check                          # lint (notebooks are excluded)
uv run python scripts/paper_figures.py     # figures and normalized tables into reports/figures/
```

Building each training set, training, every test and the cluster jobs: `EXPERIMENTS.md`, section 9. The heavy steps ran on Apuana (`cluster/apuana/`, with the CIn VPN up): `FT_VERSION=<set> bash cluster/apuana/push.sh`, then `sbatch` the job, then `bash cluster/apuana/pull_results.sh`. The project folder on the cluster is not a git clone; `SOURCE.txt` there records the commit of each push.

PyTorch must be a CUDA 12.8 build or newer for RTX 50 cards; `pyproject.toml` points to the index `https://download.pytorch.org/whl/cu128`. Local work (12 GB GPU) is 4-bit and for development only; the reported runs are bf16.
