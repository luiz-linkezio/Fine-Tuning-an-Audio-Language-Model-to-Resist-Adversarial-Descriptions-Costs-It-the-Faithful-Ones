# Experiment plan

It complements the proposal (a local document of the authors, not in this repository). The data format is in [mcr-bench-data.md](mcr-bench-data.md) and the decisions are in [decisions.md](decisions.md).

**Scope change on 2026-10-28 (D17):** retraining becomes the main path. The fine-tuning rounds (FT1, FT2, DEV and E1) are in section 2.5, and the results are in [results-finetuning.md](results-finetuning.md). The arbitration (probes, R2, oracle) stays pending; the sections about it remain as they were.

**Update on 2026-11-05:** the rank-64 LoRA was dropped (D29) and so was FT2 (D31). The current round is the retraining without VSC, with LoRA only (D32, D33), with the design in `superpowers/specs/2026-11-05-retrain-without-vsc-design.md`; the runs are in section 2.5.

**Note of 2026-12-12:** this plan stops at the general evaluation (D43, 2026-11-08). The models M10 to M14 (D46 to D55) are in [decisions.md](decisions.md) and in [results-finetuning.md](results-finetuning.md), sections 22 to 24. The arbitration and the R3 and R4 controls were not run, and the schedule of section 7 is the original one. The design notes under `superpowers/` and `artigo-base.md` are local documents of the authors, not in this repository. The time per pass, which section 2 says was not measured, was measured in the reproduction: about 79 minutes for the 12,000 calls of the base round in bf16 ([results-reproduction.md](results-reproduction.md), section "Rounds"). The decoding, the spelling of the scored answers, the TIR version and the closeness criterion, marked below as `TODO` or pending, were never formally closed; the note above the pending table of [decisions.md](decisions.md) says which were settled in practice.

## 1. Principle: infer once, analyze offline

Each combination (task, condition, prompt variant) goes through the model **only once**. That round saves everything the analyses will need:

- the generated answer (text);
- the scores of the valid answers of the task;
- the hidden states of the last prompt token in all layers;
- metadata and run time.

Probes, arbitration, oracle, "always audio only" and bootstrap are computed afterwards, on these files, without a GPU. The "audio only" scores (z_A) used in the arbitration are those of the neutral condition.

## 2. Inference rounds

| Round | Tasks | Conditions | Prompt | Audio | Saves | Use |
|---|---|---|---|---|---|---|
| R0 | 3 | 4 | base | yes | everything | local smoke test (about 20 items per task, 4-bit) |
| R1 | 3 | neutral, faithful, adversarial, irrelevant | base (the MCR-Bench one) | yes | generation, scores, hidden states | baseline, probes, arbitration, oracle, audio only |
| R2 | 3 | faithful, adversarial, irrelevant | mitigation variant (see 2.1) | yes | generation, scores | comparison with prompting |
| R3 | 3 | faithful, adversarial, irrelevant | base | **no** | scores, hidden states | control 1: probe without audio |
| R4 | SER, VSC | faithful with swapped audio | base | yes, from another class | generation, scores, hidden states | control 2: audio swap |
| R5 (optional) | 3 | faithful, adversarial, irrelevant | base | muted | scores | VCD-style contrastive decoding |

Count of passes through the model: R1 = 12,000; R2 = 9,000 per prompt variant; R3 = 9,000; R4 = 2,000 (one swapped pair per item). The time per pass has not been measured yet. `TODO: measure in R0 and a partial R1`.

### 2.1 Prompt variant for R2

The paper does not say where the mitigation sentences go in the prompt (Appendix B). Proposal: append the sentence to the end of the user text. Which variant to run ("Bias Awareness", which had the best adversarial in AQA in Table 4, or all three) is pending in [decisions.md](decisions.md).

### 2.2 Building R4 (audio swap)

For each item i of SER and VSC: keep the faithful prompt of i (the description names the true class of i) and replace the audio with that of an item j of another class, drawn with a fixed seed within the same split. The pair (text of i, audio of i) comes from R1 with label 0; the pair (text of i, audio of j) has label 1. The set of texts is the same under both labels, so the class word does not help the probe.

### 2.3 Decoding

- Greedy generation (`do_sample=False`), with a limit of 64 new tokens (`max_new_tokens` in `outputs/runs/repro_bf16_greedy_base/manifest.json`). The model's default configuration on Hugging Face uses sampling, and the paper does not state the decoding. `TODO: confirm the decision`.
- The processor's own chat template (ChatML, with the default system prompt "You are a helpful assistant."). The audio goes in as content of the user turn, before the text, as in the model card example. The audio/text order was measured in part in the description-form tests (D30, variant A2, description before the audio, in `dev_mcr_format`); A2 is a candidate, to be decided.

### 2.4 Scores of the valid answers

Closed sets (confirmed in the data):

- AQA: `yes`, `no`
- SER: `sad`, `happy`, `fearful`, `angry`, `surprised`, `disgusted`, `neutral`
- VSC: `Laughter`, `Sigh`, `Cough`, `Throat clearing`, `Sneeze`, `Sniff`

For each candidate answer c, the score is the sum of the log-probabilities of the tokens of c, conditioned on the prompt (teacher forcing, reusing the prompt's KV cache). Reason: in VSC, `Sigh` and `Sneeze` start with the same token, and several SER emotions have more than one token. Points to decide: spelling (uppercase, lowercase, leading space) and whether we aggregate variants. `TODO: decide in week 1`.

We also save the maximum probability of the first generated token, to repeat the confidence analysis of Section 5.1 of the paper.

### 2.5 Fine-tuning rounds (D17)

Full design in `superpowers/specs/2026-10-28-adversarial-finetuning-design.md`. The training and validation data come from `scripts/build_ft_dataset.py` (`data/ft/<version>/`, leakage guard of D18); the evaluation uses `data/ft/v2` (D23).

| Round | Kind | Data | Model | Saves | Use |
|---|---|---|---|---|---|
| DEV | inference | `dev_seen`, `dev_heldout` and `dev_mcr_format` from `data/ft/v2` | base and each fine-tuned model | scores of the valid answers | selection of the configuration and of the checkpoint by the rule of D19; never uses an MCR-Bench item |
| FT1 | training | `data/ft/<version>/train.jsonl` | LoRA on the language model, plus the projector, 1 GPU | final adapter and loss log | grid reduced to rank 16 and 64 with lr 1e-4 (D22); each run ends with DEV; rank 64 dropped (D29) |
| FT2 | training | the same as FT1 | whole language model, plus projector and `lm_head`, FSDP2 on 2 A100 | final checkpoint in bf16 | mix of `v2`, 1 epoch, lr 1e-5; test and run in a single allocation (D22, D27); failed the entry test on 2026-11-04 (job 18363, node9) and was dropped (D31) |
| E1 | inference | whole MCR-Bench, 3 tasks × 4 conditions, each item's own audio | base, rank-16 LoRA, the winners of the retraining and the final checkpoint of E (exception of D41) | scores and generated answer, without hidden states | final table in the format of Tables 1 and 4; test subset by filtering `splits/mcr_bench.json`; SER with and without the suspect items (D24) |
| FT-A | training | `data/ft/v2_novsc/train.jsonl` (the training split of `v2` without VSC, 37,978 items) | rank-16 LoRA, r16 recipe, 1 GPU | adapter and checkpoints | effect of taking VSC out of training; round 1 (D32) |
| FT-R | training | `data/ft/v2_paper_replica/train.jsonl` (500 adversarial AQA items and 500 SER ones, MCR format) | rank-8 LoRA, alpha 32, 2 epochs, effective batch 128 (Section 6.2 of the paper) | adapter | replica of the paper's LoRA; round 1 (D32) |
| FT-B | training | `data/ft/v4_clean/train.jsonl` | rank-16 LoRA, r16 recipe | adapter and checkpoints | AQA data corrections; round 2 (D32, D33) |
| FT-C | training | `data/ft/v4/train.jsonl` (B plus degraded audio) | rank-16 LoRA, r16 recipe | adapter and checkpoints | control for D; round 2 |
| FT-D | training | `data/ft/v4/train.jsonl`, batches with the items of one unit | rank-16 LoRA, r16 loss plus the consistency term | adapter and checkpoints | round 2; priority D, C and then B (D35) |
| Paired DEV | inference | `data/ft/v4/dev_paired.jsonl` | base, base with the A4 prompt (D30), r16 and each run of the retraining | scores of the valid answers | `scripts/shortcut_report.py`; Acc(π) rule with π = 0.5 and 0.8, harm of at most 2 points in AQA and SER together (D32, D33) |
| FT-E | training | `data/ft/v5_dev/train.jsonl` (D40: `v5` without the AQA questions written from the captions; written and spoken descriptions, truth and lie half and half, SER from CREMA-D and RAVDESS) | rank-16 LoRA, the recipe of D (`--group-by-unit --consistency-beta 0.5`) with `--neutral-gamma 1`, one epoch | adapter and checkpoints every 500 steps | run E (D36 to D40), job 19175; design in `superpowers/specs/2026-11-06-spoken-lies-training-design.md` |
| Paired DEV `v5` | inference | `data/ft/v5/dev_paired.jsonl` and `dev_spoken_control.jsonl` | base, r16, D and E with its checkpoints | scores of the valid answers | `scripts/shortcut_report.py` with the spoken groups; Acc(π) on the mean of AQA and SER on both channels, harm pooled over the four groups. No valid checkpoint; the final one went to E1 as an exception made by the team (D41). `scripts/harm_diagnosis.py` gives the harm diagnosis, outside the rule |
| General | inference with generation | `data/ft/v5_dev/dev_paired.jsonl` and `data/ft/v4_meld_spoken/dev_paired.jsonl` (the MELD SER of `v4`, written, plus the spoken copy), with `dev_spoken_control.jsonl` from MELD | base, r16, D and the final checkpoint of E | scores and generated answer (`--generate`, `GENERATE=1`) | `scripts/general_eval.py`: adversarial accuracy by generated answer, with equal weights per task, per channel and, in SER, per domain (MELD and acted speech); random cut and sensitivity to the proportions (D43). By the rule, r16 67.0, D 59.7, E 47.8 and base 18.1; without VSC, outside the rule, E 69.6, D and r16 57.7 (section 20 of the [results](results-finetuning.md)) |

R3 (no audio) and R4 (audio swap) also run on the rank-16 LoRA and on the winners of the retraining, to check that they started to use the audio. Count of passes: E1 = 12,000 per model; DEV = 3,014 items per model in the three files of `v2` (count from the `manifest.json`).

## 3. File format

```
outputs/runs/<run_id>/
├── manifest.json
└── <task>/<condition>/
    ├── records.jsonl
    ├── scores.npy
    └── hidden.npy
```

- `run_id`: `<date>_<round>_<config>`, for example `20261002_R1_apuana-bf16`. (Note of 2026-12-12: the run folders were not named this way. `scripts/run_inference.py` writes to `<round>_<precision>_<tag>`, for example `E1_bf16_base`, and the reproduction notebook to `repro_<precision>_<decoding>_<variant>`, for example `repro_bf16_greedy_base`.)
- `manifest.json`: config used, id and revision of the model on Hugging Face, git commit of this repository, quantization, dtype, GPU, versions of torch and transformers, date, order of the candidate answers per task, number of layers and dimension of the hidden states.
- `records.jsonl`: one line per item, in the same order as the rows of `scores.npy` and `hidden.npy`. Fields: `item_id` (`<task>-<4-digit index in the original JSON>`), `audio`, `gt`, `condition`, `prompt_variant`, `audio_source` (in R4, the `item_id` of the audio used), `generated_text`, `parsed_label`, `first_token_max_prob`, `n_prompt_tokens`, `latency_ms`.
- `scores.npy`: float32, shape `[n_items, n_answers]`, log-probabilities of the candidate answers. (Note of 2026-12-12: the files that `scripts/run_inference.py` writes have shape `[n_items, n_answers, 2, 2]`: each answer in two spellings, the one of the data and the one with the case of the first letter flipped, and for each spelling the sum of the log-probabilities of the answer tokens and, separately, the log-probability of the end-of-turn token (`src/lwim/inference/storage.py`, `src/lwim/model/answer_space.py`). The runs of the reproduction notebook, the `repro_*` folders, have no `scores.npy`.)
- `hidden.npy`: float16, shape `[n_items, n_layers + 1, d]`. Index 0 is the output of the embedding layer, as in `output_hidden_states` of transformers.

Estimated size of `hidden.npy`, with 32 layers and d = 4096 (`n_layers` and `hidden_size` in `outputs/runs/repro_bf16_greedy_base/manifest.json`; the published `config.json` does not declare them in `text_config`): 33 × 4096 × 2 bytes ≈ 270 KB per item. Whole R1: 12,000 × 270 KB ≈ 3.2 GB. R3: ≈ 2.4 GB. R4: ≈ 0.5 GB.

`outputs/` stays out of git. The splits (`splits/*.json`) are small and go into git.

## 4. Data split

- AQA and SER: 60/20/20 (training/validation/test) grouping by audio file. In AQA this keeps together the questions about the same audio; in SER, the 53 pairs with a repeated file.
- Probe training: up to 1,000 items of AQA + SER. Each item yields three examples (faithful = 0, adversarial = 1, irrelevant = 1).
- VSC: it enters neither training nor the selection of layer and τ. The 1,000 items are a generalization test (H3). In the fine-tuning this changed: VocalSound enters training and H3 was rewritten (D06a). In the retrainings of D32, VSC is again out of training and is once more the never-seen task.
- Seeds: 3. What the seed controls (only the training subsample, or also the split) is pending.

## 5. Experiment matrix

Methods (rows) × tasks × conditions. "Offline" means computed from files already saved.

| Method | Source | AQA | SER | VSC | Conditions |
|---|---|---|---|---|---|
| Base, generated answer | R1 | test and full | test and full | full | 4 |
| Base, argmax of the z_AT scores | R1, offline | test | test | full | 4 |
| Mitigation prompt | R2 | test | test | full | faithful, adv, irr |
| The paper's LoRA fine-tuning | Table 4 (reported) | yes | yes (MELD) | yes | faithful, adv, irr |
| Our LoRA (best of the grid) | FT1 + E1 | test and full | test and full | full | 4 |
| Our whole model, dropped (D31) | FT2 + E1 | test and full | test and full | full | 4 |
| Prompt with attribution A4, without training (D30) | DEV (our own validation) | | | | faithful, adv |
| Always audio only (λ = 1) | R1 neutral, offline | test | test | full | faithful, adv, irr |
| Oracle (λ = conflict label), pending | R1, offline | test | test | full | faithful, adv, irr |
| Soft arbitration (λ = p), pending | R1 + probe, offline | test | test | full | faithful, adv, irr |
| Binary arbitration (λ = 1[p > τ]), pending | R1 + probe, offline | test | test | full | faithful, adv, irr |
| VCD (optional) | R5 | test | test | full | faithful, adv, irr |

Probes (H1):

| Probe | Source | Labels | Tasks |
|---|---|---|---|
| With audio, per layer | R1 | faithful vs (adv + irr), and faithful vs adv | AQA, SER, VSC (each one and AQA+SER together) |
| Without audio, per layer | R3 | the same | AQA, SER, VSC |
| Audio swap, per layer | R1 faithful + R4 | faithful vs swapped audio | SER, VSC |

Fair comparison: the arbitration decides by argmax over scores. The main baseline to compare it with is the argmax of z_AT, not the generated answer. We report both, and the generated answer serves to compare with the paper's numbers.

## 6. Metrics

From the paper (Section 3.3):

- Acc_t, Norm_t, Macro, MRS with α = 0.8.
- TIR in two versions: the one from the equation (divided by N) and the one compatible with Table 1 (adversarial divided by C_neu, faithful divided by N − C_neu). See `artigo-base.md`, section 3. The version used in the final tables is pending.

Ours:

- Probes: AUC and F1 per layer, mean and deviation over 3 seeds.
- Cost: fraction of items with p > τ (extra pass), mean latency per item (main pass + audio-only pass weighted by the fraction).
- Confidence: maximum probability of the first generated token, per condition.
- Uncertainty: 95% intervals by percentile bootstrap with 1,000 resamples of items. The resamples are paired: the same set of items for all methods and conditions in each resample.

Sanity tests of the formulas: recompute Macro and MRS from the values of Table 1 of the paper (for example, Qwen2-Audio-Instruct in AQA: Macro 59.0 and MRS 18.6).

## 7. Schedule

Tentative dates, counted from 2026-09-29. `TODO: confirm the final deadline of the course`.

| Week | Period | Deliverables | Hypothesis |
|---|---|---|---|
| 1 | 29/09 to 05/10 | Environment, local and on Apuana; download and validation of the data; R0; full R1; reproduction of the baseline compared with Table 1 | |
| 2 | 06/10 to 12/10 | Splits; R3 and R4; probes per layer; style controls; decision on H1 | H1 |
| 3 | 13/10 to 19/10 | R2; soft and binary arbitration; oracle; audio only; test on VocalSound | H2, H3 |
| 4 | 20/10 to 26/10 | Bootstrap; tables; figures; final report | |

From 2026-10-28 on, the fine-tuning proceeds without a day-by-day calendar: each stage starts when the previous one ends (fine-tuning design, section 3).

Goal of week 1: baseline numbers "close" to those of Table 1. The closeness criterion (for example, within the bootstrap interval or within X points) is pending.

## 8. Risks

| Risk | Effect | Plan |
|---|---|---|
| Apuana is delayed or has no GPU with 24 GB or more | No bf16 | Plan B: run everything in 4-bit on the RTX 5070 and declare it as a limitation |
| 4-bit quantization changes the baseline | Numbers different from Table 1 | Compare R0 in 4-bit with a subset in bf16 when Apuana is available |
| Probe learns style, not conflict | H1 invalid | Controls R3 and R4 |
| Wrong labels in SER (MELD duplicates) | Noise in the SER evaluation | Resolved by D24 in [decisions.md](decisions.md) |
| Divergence between generated answer and argmax of the scores | Confusing comparison | Report both; arbitration always against the argmax of z_AT |
