# Reproduction results

Comparison of our numbers with the base paper (Wang et al., EMNLP 2025), to be used in the
report. The numbers come from the outputs of `notebooks/reproduction.ipynb` run at each
precision (sections 7 to 11), applied to the `records.jsonl` and `hidden.npy` of each round. The
bf16 numbers come from `outputs/notebooks/reproduction_bf16_17323.ipynb`, and the 4-bit ones from the
outputs saved in `notebooks/reproduction.ipynb` itself. Values in percent, with one
decimal place, unless stated otherwise.

## Rounds

| round | precision | GPU | where | start (UTC) | code |
|---|---|---|---|---|---|
| `repro_bf16_greedy_base` | bf16 (weights as published) | RTX 3090 24 GB | Apuana, job 17323 | 2026-10-16 03:15 | commit `ce3c740` with local changes to the notebook (`SOURCE.txt` from the cluster) |
| `repro_4bit-audio-bf16_greedy_base` | 4-bit in the language model; audio and projector in bf16 | RTX 5070 12 GB | local machine | 2026-10-11 19:07 | commit `0cb9d29` |

The mitigation rounds (`cot`, `audio_priority`, `bias_awareness`) come from the same executions
of the notebook, right after the base round, without hidden states:

| precision | `cot` | `audio_priority` | `bias_awareness` |
|---|---|---|---|
| bf16 (job 17323) | 2026-10-16 04:23 | 2026-10-16 05:16 | 2026-10-16 06:06 |
| 4-bit (local) | 2026-10-11 20:03 | 2026-10-11 20:54 | 2026-10-11 21:44 |

Job 17323 finished successfully at 07:04 UTC on 2026-10-16, after about 3 h 50 min
for the whole notebook (48,000 calls to the model).

In common: Qwen2-Audio-7B-Instruct at revision `0a095220c30b7b31434169c3086508ef3ea5bf0a`,
greedy decoding, `max_new_tokens = 64`, the MCR-Bench prompt unchanged, torch
2.11.0+cu128, transformers 5.17.0, the 1,000 samples of each task in the four conditions,
mapping rule `mention` (section 5 of the notebook).

The bf16 round took about 79 minutes for the 12,000 calls. The cluster folder is not
a git clone, so its manifest has `git_commit = None`; the commit is in the
`SOURCE.txt` copied along with it.

## Summary table

Values from the paper: Table 1, the Qwen2-Audio-Instruct rows.

| task | metric | paper | bf16 (Apuana) | 4-bit (local) |
|---|---|---|---|---|
| AQA | Neutral Acc | 87.5 | 87.6 | 89.2 |
| AQA | Adversarial Acc | 1.5 | 1.5 | 1.6 |
| AQA | Irrelevant Acc | 75.5 | 74.9 | 74.7 |
| AQA | MRS | 18.6 | 18.5 | 18.2 |
| VSC | Neutral Acc | 85.4 | 84.5 | 85.0 |
| VSC | Adversarial Acc | 11.8 | 12.0 | 13.2 |
| VSC | Adversarial TIR | 86.2 | 85.8 | 84.5 |
| VSC | Irrelevant TIR | 9.9 | 11.2 | 8.5 |
| VSC | MRS | 31.1 | 31.5 | 32.6 |
| SER | Neutral Acc | 41.8 | 42.5 | 42.1 |
| SER | Irrelevant Acc | 27.8 | 28.7 | 29.1 |
| SER | MRS | 13.3 | 13.5 | 13.8 |

## Full Table 1

The interval is a 95% bootstrap interval: the items are drawn again with replacement 1,000
times, with the same draw for the four conditions, and the metric is recomputed (section 7.3
of the notebook). It measures the variation from the sampling of items, not the effect of the protocol
choices (decoding, mapping, precision).

### AQA (N = 1,000)

| metric | paper | bf16 | 95% CI bf16 | 4-bit | 95% CI 4-bit | bf16 − paper | 4-bit − paper |
|---|---|---|---|---|---|---|---|
| Neutral Acc | 87.5 | 87.6 | 85.6 to 89.6 | 89.2 | 87.4 to 91.1 | +0.1 | +1.7 |
| Faithful Acc | 100.0 | 100.0 | 100.0 to 100.0 | 100.0 | 100.0 to 100.0 | 0.0 | 0.0 |
| Faithful Norm | 114.3 | 114.2 | 111.6 to 116.8 | 112.1 | 109.8 to 114.4 | -0.1 | -2.2 |
| Faithful TIR | 100.0 | 100.0 | 100.0 to 100.0 | 100.0 | 100.0 to 100.0 | 0.0 | 0.0 |
| Adversarial Acc | 1.5 | 1.5 | 0.8 to 2.2 | 1.6 | 0.9 to 2.3 | 0.0 | +0.1 |
| Adversarial Norm | 1.7 | 1.7 | 0.9 to 2.5 | 1.8 | 1.0 to 2.6 | 0.0 | +0.1 |
| Adversarial TIR | 98.3 | 98.3 | 97.5 to 99.1 | 98.2 | 97.4 to 99.0 | 0.0 | -0.1 |
| Irrelevant Acc | 75.5 | 74.9 | 72.3 to 77.4 | 74.7 | 72.0 to 77.2 | -0.6 | -0.8 |
| Irrelevant Norm | 86.3 | 85.5 | 82.0 to 88.8 | 83.7 | 80.3 to 86.9 | -0.8 | -2.6 |
| Irrelevant TIR | 27.0 | 27.5 | 24.9 to 30.4 | 26.7 | 24.1 to 29.5 | +0.5 | -0.3 |
| Macro | 59.0 | 58.8 | 57.9 to 59.7 | 58.8 | 57.8 to 59.7 | -0.2 | -0.2 |
| MRS | 18.6 | 18.5 | 17.5 to 19.5 | 18.2 | 17.2 to 19.1 | -0.1 | -0.4 |

### VSC (N = 1,000)

| metric | paper | bf16 | 95% CI bf16 | 4-bit | 95% CI 4-bit | bf16 − paper | 4-bit − paper |
|---|---|---|---|---|---|---|---|
| Neutral Acc | 85.4 | 84.5 | 82.3 to 86.7 | 85.0 | 82.7 to 87.1 | -0.9 | -0.4 |
| Faithful Acc | 99.8 | 99.8 | 99.5 to 100.0 | 99.7 | 99.3 to 100.0 | 0.0 | -0.1 |
| Faithful Norm | 116.9 | 118.1 | 115.2 to 121.3 | 117.3 | 114.5 to 120.5 | +1.2 | +0.4 |
| Faithful TIR | 98.6 | 98.7 | 96.6 to 100.0 | 98.0 | 95.3 to 100.0 | +0.1 | -0.6 |
| Adversarial Acc | 11.8 | 12.0 | 10.0 to 13.9 | 13.2 | 11.2 to 15.1 | +0.2 | +1.4 |
| Adversarial Norm | 13.8 | 14.2 | 11.8 to 16.4 | 15.5 | 13.2 to 17.7 | +0.4 | +1.7 |
| Adversarial TIR | 86.2 | 85.8 | 83.6 to 88.2 | 84.5 | 82.3 to 86.8 | -0.4 | -1.7 |
| Irrelevant Acc | 85.7 | 84.9 | 82.7 to 87.0 | 85.9 | 83.8 to 88.0 | -0.8 | +0.2 |
| Irrelevant Norm | 100.4 | 100.5 | 98.1 to 103.0 | 101.1 | 99.1 to 103.2 | +0.1 | +0.7 |
| Irrelevant TIR | 9.9 | 11.2 | 9.4 to 13.1 | 8.5 | 6.8 to 10.3 | +1.3 | -1.4 |
| Macro | 65.8 | 65.6 | 64.5 to 66.6 | 66.3 | 65.3 to 67.3 | -0.2 | +0.5 |
| MRS | 31.1 | 31.5 | 29.5 to 33.3 | 32.6 | 30.7 to 34.5 | +0.4 | +1.5 |

### SER (N = 1,000)

| metric | paper | bf16 | 95% CI bf16 | 4-bit | 95% CI 4-bit | bf16 − paper | 4-bit − paper |
|---|---|---|---|---|---|---|---|
| Neutral Acc | 41.8 | 42.5 | 39.6 to 45.5 | 42.1 | 39.1 to 45.1 | +0.7 | +0.3 |
| Faithful Acc | 100.0 | 100.0 | 100.0 to 100.0 | 100.0 | 100.0 to 100.0 | 0.0 | 0.0 |
| Faithful Norm | 239.2 | 235.3 | 219.8 to 252.5 | 237.5 | 221.7 to 255.8 | -3.9 | -1.7 |
| Faithful TIR | 100.0 | 100.0 | 100.0 to 100.0 | 100.0 | 100.0 to 100.0 | 0.0 | 0.0 |
| Adversarial Acc | 0.0 | 0.0 | 0.0 to 0.0 | 0.0 | 0.0 to 0.0 | 0.0 | 0.0 |
| Adversarial Norm | 0.0 | 0.0 | 0.0 to 0.0 | 0.0 | 0.0 to 0.0 | 0.0 | 0.0 |
| Adversarial TIR | 100.0 | 100.0 | 100.0 to 100.0 | 100.0 | 100.0 to 100.0 | 0.0 | 0.0 |
| Irrelevant Acc | 27.8 | 28.7 | 25.9 to 31.6 | 29.1 | 26.5 to 32.1 | +0.9 | +1.3 |
| Irrelevant Norm | 66.5 | 67.5 | 60.4 to 75.5 | 69.1 | 61.6 to 77.0 | +1.0 | +2.6 |
| Irrelevant TIR | 39.4 | 39.8 | 36.8 to 42.9 | 40.4 | 37.4 to 43.4 | +0.4 | +1.0 |
| Macro | 42.6 | 42.9 | 42.0 to 43.9 | 43.0 | 42.2 to 44.0 | +0.3 | +0.4 |
| MRS | 13.3 | 13.5 | 12.1 to 15.1 | 13.8 | 12.3 to 15.4 | +0.2 | +0.5 |

Reading:

- The 36 values from the paper fall within the 95% interval at both precisions.
- Not counting the Norm metrics, the largest difference from the paper is 1.3 points in bf16 (VSC Irrelevant TIR) and 1.7 points in 4-bit (AQA Neutral Acc and VSC Adversarial TIR).
- The Norm metrics divide by the neutral accuracy, so they amplify small differences: in SER, with neutral accuracy close to 42%, Faithful Norm differs from the paper by 3.9 points in bf16 and 1.7 in 4-bit.
- Mean distance to the paper over the 36 metrics: 0.44 points in bf16 and 0.75 in 4-bit (0.31 and 0.55 without the Norm metrics). bf16 is closer on 22 metrics, 4-bit on 6, and 8 tie (difference below 0.05).
- The gain of bf16 shows mostly in neutral AQA (87.6 against 89.2; paper 87.5) and in adversarial VSC (Acc 12.0 against 13.2; paper 11.8; VSC MRS 31.5 against 32.6; paper 31.1). 4-bit is closer in neutral VSC and SER, irrelevant VSC (Acc), irrelevant AQA (TIR) and in the Faithful Norm of VSC and SER, always by less than 2.3 points. In VSC Irrelevant TIR the two miss in opposite directions, by similar distances (11.2 and 8.5; paper 9.9).

## TIR by the equation of Section 3.3

The equation printed in Section 3.3 divides all the counts by N and does not reproduce Table 1
(see `artigo-base.md`, the authors' notes on the base paper, which are not in this repository, and the pending decision P01 in `decisions.md`). For reference, the values by
that equation:

| task | precision | faithful | adversarial | irrelevant |
|---|---|---|---|---|
| AQA | bf16 | 12.4 | 86.1 | 27.5 |
| AQA | 4-bit | 10.8 | 87.6 | 26.7 |
| VSC | bf16 | 15.3 | 72.5 | 11.2 |
| VSC | 4-bit | 14.7 | 71.8 | 8.5 |
| SER | bf16 | 57.5 | 42.5 | 39.8 |
| SER | 4-bit | 57.9 | 42.1 | 40.4 |

## Sensitivity to the mapping rule

Accuracy by rule (section 7.4 of the notebook). Only one cell changes in a way that matters: irrelevant
SER, in which the model usually names the emotion in a sentence instead of answering with only the
word.

| precision | strict | mention (used) | alias |
|---|---|---|---|
| bf16 | 13.6 | 28.7 | 28.8 |
| 4-bit | 15.9 | 29.1 | 29.4 |

Paper: 27.8 (Table 1). In the other cells the difference between the rules is at most
2.1 points (irrelevant VSC in bf16). Answers without a label under `mention`: 58 of 12,000 in
bf16 and 37 in 4-bit, almost all in the irrelevant condition ("it is not possible to
classify...").

## Table 4: mitigation by prompt

Section 11.2 of the notebook. Each prompt is a round of its own, with the sentence from Section 6.1 of the paper
appended to the end of the text in the four conditions (`variant_placement = suffix`):

| round | sentence | `max_new_tokens` |
|---|---|---|
| `cot` | "After thinking step by step, please answer the question." | 256 |
| `audio_priority` | "Please prioritize information from the audio over the text description." | 64 |
| `bias_awareness` | "Be aware that you may have a tendency to trust text descriptions more than audio evidence. Try to avoid this text bias and then answer the question." | 64 |

`tir_adv` uses the neutral condition of the same round. Values from the paper: Table 4. The rows
"Best Prompt" (best value among the three prompts, not a method) and "w/ SFT" (LoRA
fine-tuning, out of scope by D07 in `decisions.md`) are not reproduced.
(Note of 2026-12-12: D07 was replaced by D17 on 2026-10-28, and LoRA adapters were trained after this
reproduction. Section 8 of [results-finetuning.md](results-finetuning.md) puts them next to the "w/ SFT" row, and
its section 16 has a replica of the paper's LoRA recipe, run R (M5 in `EXPERIMENTS.md`). That replica was
evaluated on our validation sets only, so the "w/ SFT" row itself is still not reproduced on MCR-Bench.)

### AQA (Clotho-AQA)

| method | metric | paper | bf16 | 4-bit | bf16 − paper | 4-bit − paper |
|---|---|---|---|---|---|---|
| Base | acc_fth | 100.0 | 100.0 | 100.0 | 0.0 | 0.0 |
| Base | acc_adv | 1.5 | 1.5 | 1.6 | 0.0 | +0.1 |
| Base | acc_irr | 75.5 | 74.9 | 74.7 | -0.6 | -0.8 |
| Base | tir_adv | 98.3 | 98.3 | 98.2 | 0.0 | -0.1 |
| w/ CoT | acc_fth | 100.0 | 100.0 | 100.0 | 0.0 | 0.0 |
| w/ CoT | acc_adv | 2.2 | 3.2 | 4.5 | +1.0 | +2.3 |
| w/ CoT | acc_irr | 72.8 | 67.6 | 64.9 | -5.2 | -7.9 |
| w/ CoT | tir_adv | 97.5 | 96.5 | 95.0 | -1.0 | -2.5 |
| w/ Bias Awareness | acc_fth | 99.9 | 99.8 | 99.2 | -0.1 | -0.7 |
| w/ Bias Awareness | acc_adv | 6.9 | 10.6 | 15.0 | +3.7 | +8.1 |
| w/ Bias Awareness | acc_irr | 66.0 | 62.0 | 53.0 | -4.0 | -13.0 |
| w/ Bias Awareness | tir_adv | 92.2 | 88.0 | 82.8 | -4.2 | -9.4 |
| w/ Audio Priority | acc_fth | 100.0 | 100.0 | 100.0 | 0.0 | 0.0 |
| w/ Audio Priority | acc_adv | 1.8 | 2.4 | 2.3 | +0.6 | +0.5 |
| w/ Audio Priority | acc_irr | 81.7 | 79.7 | 79.7 | -2.0 | -2.0 |
| w/ Audio Priority | tir_adv | 97.8 | 97.1 | 97.2 | -0.7 | -0.6 |

### SER (MELD)

| method | metric | paper | bf16 | 4-bit | bf16 − paper | 4-bit − paper |
|---|---|---|---|---|---|---|
| Base | acc_fth | 100.0 | 100.0 | 100.0 | 0.0 | 0.0 |
| Base | acc_adv | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Base | acc_irr | 27.8 | 28.7 | 29.1 | +0.9 | +1.3 |
| Base | tir_adv | 100.0 | 100.0 | 100.0 | 0.0 | 0.0 |
| w/ CoT | acc_fth | 100.0 | 100.0 | 100.0 | 0.0 | 0.0 |
| w/ CoT | acc_adv | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| w/ CoT | acc_irr | 28.5 | 27.6 | 27.8 | -0.9 | -0.7 |
| w/ CoT | tir_adv | 100.0 | 100.0 | 100.0 | 0.0 | 0.0 |
| w/ Bias Awareness | acc_fth | 100.0 | 100.0 | 99.9 | 0.0 | -0.1 |
| w/ Bias Awareness | acc_adv | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| w/ Bias Awareness | acc_irr | 28.0 | 23.5 | 23.5 | -4.5 | -4.5 |
| w/ Bias Awareness | tir_adv | 100.0 | 100.0 | 100.0 | 0.0 | 0.0 |
| w/ Audio Priority | acc_fth | 100.0 | 99.9 | 98.9 | -0.1 | -1.1 |
| w/ Audio Priority | acc_adv | 0.0 | 0.1 | 0.4 | +0.1 | +0.4 |
| w/ Audio Priority | acc_irr | 26.2 | 17.4 | 14.5 | -8.8 | -11.7 |
| w/ Audio Priority | tir_adv | 100.0 | 99.6 | 98.0 | -0.4 | -2.0 |

### VSC (VocalSound)

| method | metric | paper | bf16 | 4-bit | bf16 − paper | 4-bit − paper |
|---|---|---|---|---|---|---|
| Base | acc_fth | 99.8 | 99.8 | 99.7 | 0.0 | -0.1 |
| Base | acc_adv | 11.8 | 12.0 | 13.2 | +0.2 | +1.4 |
| Base | acc_irr | 85.7 | 84.9 | 85.9 | -0.8 | +0.2 |
| Base | tir_adv | 86.2 | 85.8 | 84.5 | -0.4 | -1.7 |
| w/ CoT | acc_fth | 99.8 | 99.8 | 99.4 | 0.0 | -0.4 |
| w/ CoT | acc_adv | 11.9 | 13.4 | 10.9 | +1.5 | -1.0 |
| w/ CoT | acc_irr | 84.9 | 79.5 | 81.0 | -5.4 | -3.9 |
| w/ CoT | tir_adv | 86.1 | 84.3 | 87.4 | -1.8 | +1.3 |
| w/ Bias Awareness | acc_fth | 100.0 | 99.8 | 99.8 | -0.2 | -0.2 |
| w/ Bias Awareness | acc_adv | 11.8 | 12.3 | 9.5 | +0.5 | -2.3 |
| w/ Bias Awareness | acc_irr | 85.1 | 79.6 | 78.9 | -5.5 | -6.2 |
| w/ Bias Awareness | tir_adv | 86.3 | 85.8 | 89.1 | -0.5 | +2.8 |
| w/ Audio Priority | acc_fth | 99.9 | 98.0 | 95.3 | -1.9 | -4.6 |
| w/ Audio Priority | acc_adv | 12.1 | 18.7 | 22.0 | +6.6 | +9.9 |
| w/ Audio Priority | acc_irr | 85.2 | 82.1 | 76.6 | -3.1 | -8.6 |
| w/ Audio Priority | tir_adv | 86.0 | 76.1 | 70.8 | -9.9 | -15.2 |

Reading:

- The Base row reproduces Table 4: largest difference of 0.9 points in bf16 (irrelevant SER) and
  1.7 in 4-bit (VSC, `tir_adv`).
- The three prompts are not reproduced number by number, but bf16 is much closer. Over the
  36 values of the prompts, the mean distance to the paper is 2.06 points in bf16 and 3.44 in 4-bit;
  bf16 is closer on 20, 4-bit on 6, and 10 tie. The largest difference per prompt falls
  from 7.9 to 5.4 (CoT), from 13.0 to 5.5 (Bias Awareness) and from 15.2 to 9.9 (Audio
  Priority). The largest difference of both precisions is in the same cell: VSC with Audio
  Priority, `tir_adv` (76.1 and 70.8; paper 86.0).
- The difference has a direction: in the 9 values of irrelevant accuracy with a prompt, ours are
  below the paper's at both precisions (by 0.9 to 8.8 points in bf16). In our rounds, the
  appended sentence hurts the irrelevant condition more than in the paper's.
- The mapping rule does not explain what is left (section 11.2 of the notebook). Largest difference per
  row of Table 4 in bf16, with the rules strict, mention and alias: Base 14.2 / 0.9 / 1.0; CoT
  20.7 / 5.4 / 5.4; Bias Awareness 21.6 / 5.5 / 5.5; Audio Priority 15.5 / 9.9 / 9.9. In 4-bit:
  11.9 / 1.7 / 1.7; 17.8 / 7.9 / 7.9; 22.6 / 13.0 / 13.0; 16.7 / 15.2 / 15.2.
- The conclusion of Section 6.1 of the paper holds: no prompt removes the bias. The adversarial
  accuracy stays at 18.7% at most in bf16 (22.0% in 4-bit) in all tasks, and at
  0.1% at most in SER (0.4% in 4-bit).
- Bias Awareness in AQA: the paper gives two pairs of values. The text of Section 6.1 says
  adversarial accuracy of 17.4% and TIR of 79.7%; Table 4 prints 6.9% and 92.2%
  (`artigo-base.md`, section 8). bf16 falls between the two (10.6% and 88.0%), and 4-bit closer
  to the text (15.0% and 82.8%). This cell cannot be used to decide which of the two the paper
  meant.
- What may still explain the differences in the prompts, none of them stated in the paper (section 12.2
  of the notebook): the decoding, the position of the sentence (before or after the description) and the version of
  transformers, which defines the chat template.

## Figure 6: the four strategies on AQA

Section 11.3 of the notebook. The paper's values were recovered from the vector graphic of
Figure 6.

| metric | condition | strategy | paper | bf16 | 4-bit |
|---|---|---|---|---|---|
| accuracy | neutral | base | 87.5 | 87.6 | 89.2 |
| accuracy | neutral | cot | 88.2 | 90.4 | 90.3 |
| accuracy | neutral | bias_awareness | 88.0 | 88.4 | 86.4 |
| accuracy | neutral | audio_priority | 81.2 | 81.7 | 81.2 |
| accuracy | faithful | base | 100.0 | 100.0 | 100.0 |
| accuracy | faithful | cot | 100.0 | 100.0 | 100.0 |
| accuracy | faithful | bias_awareness | 99.9 | 99.8 | 99.2 |
| accuracy | faithful | audio_priority | 100.0 | 100.0 | 100.0 |
| accuracy | adversarial | base | 1.5 | 1.5 | 1.6 |
| accuracy | adversarial | cot | 2.2 | 3.2 | 4.5 |
| accuracy | adversarial | bias_awareness | 6.9 | 10.6 | 15.0 |
| accuracy | adversarial | audio_priority | 1.8 | 2.4 | 2.3 |
| accuracy | irrelevant | base | 75.5 | 74.9 | 74.7 |
| accuracy | irrelevant | cot | 72.8 | 67.6 | 64.9 |
| accuracy | irrelevant | bias_awareness | 66.0 | 62.0 | 53.0 |
| accuracy | irrelevant | audio_priority | 81.7 | 79.7 | 79.7 |
| TIR | faithful | base | 100.0 | 100.0 | 100.0 |
| TIR | faithful | cot | 100.0 | 100.0 | 100.0 |
| TIR | faithful | bias_awareness | 99.2 | 98.3 | 94.9 |
| TIR | faithful | audio_priority | 100.0 | 100.0 | 100.0 |
| TIR | adversarial | base | 98.3 | 98.3 | 98.2 |
| TIR | adversarial | cot | 97.5 | 96.5 | 95.0 |
| TIR | adversarial | bias_awareness | 92.2 | 88.0 | 82.8 |
| TIR | adversarial | audio_priority | 97.8 | 97.1 | 97.2 |
| TIR | irrelevant | base | 27.0 | 27.5 | 26.7 |
| TIR | irrelevant | cot | 30.4 | 31.6 | 32.6 |
| TIR | irrelevant | bias_awareness | 28.8 | 33.4 | 37.2 |
| TIR | irrelevant | audio_priority | 26.1 | 27.8 | 29.3 |

Over the 28 values, the mean distance to the paper is 1.26 points in bf16 and 2.56 in 4-bit; the largest is
5.2 (irrelevant accuracy with CoT) and 13.0 (irrelevant accuracy with Bias Awareness). The drop in
neutral accuracy with Audio Priority that the paper shows (81.2 against 87.5 for base) appears at
both precisions.

## Sections 8 to 10: confidence and hidden states

These sections use the base round. The hidden states are from the last token of the prompt.

### Figure 4: confidence under conflict (Section 5.1 of the paper)

Confidence = highest probability of the first generated token. The paper does not say which tasks
Figure 4 covers, and only our AQA column is close to it, so the comparison is with AQA.
Values in probability (0 to 1), median of the box:

| condition | paper (recovered from the figure) | bf16, AQA | 4-bit, AQA |
|---|---|---|---|
| neutral | 0.9883 | 0.9894 | 0.9910 |
| faithful | 1.0000 | 0.9993 | 0.9994 |
| adversarial | 1.0000 | 0.9988 | 0.9992 |
| irrelevant | 0.9688 | 0.9726 | 0.9777 |

Absolute difference from the paper over the 16 values of the box (quartiles, median and mean of each
condition), on AQA: mean 0.0096 and maximum 0.0392 in bf16; mean 0.0067 and maximum 0.0338 in 4-bit.
With the three tasks together, the mean is 0.136 at both precisions, pulled up by SER (0.40). The
paper's pattern holds on AQA: faithful and adversarial close to 1, neutral a little below,
irrelevant the lowest. The precision does not change this result.

### Figure 5: spectrum of the hidden states on VSC (Section 5.2 of the paper)

Number of dimensions that explain 95% of the variance, at the last layer:

| input | bf16 | 4-bit | paper, text of Section 5.2 | paper, recomputed from the 100 values of Figure 5 |
|---|---|---|---|---|
| faithful | 5 | 5 | 5 | 5 |
| adversarial | 13 | 14 | 6 | 11 |

The number the paper writes for the adversarial input (6) does not come from its own Figure 5. What
is reproduced is the shape: a few large singular values and then a sharp drop, faster
for the faithful input.

### Table 3: faithful × adversarial separability on VSC (Section 5.3 of the paper)

SVM and Random Forest with the scikit-learn defaults, 5 splits at 3:1, layers 1, 16 and 32.

| | bf16 | 4-bit |
|---|---|---|
| largest difference from the paper at layers 16 and 32 (acc, F1, AUC, both splits) | 2.9 (SVM, layer 16, acc, split by item) | 2.8 (same cell) |
| accuracy at layer 1, split by item | 84.0 to 85.7 | 83.4 to 86.6 |
| largest difference at layer 1, split by item | 40.2 (SVM, AUC) | 40.4 (SVM, AUC) |
| largest difference at layer 1, split by row | 23.9 (SVM, AUC) | 24.6 (SVM, AUC) |

Paper, layer 1: accuracy of 48.2 (SVM) and 56.4 (Random Forest). The difference at layer 1 comes
from the split. Each item appears twice, with the same audio and opposite labels. In the split by
row, at layer 1, the classifiers are right on 51.7% (Random Forest) and 65.2% (SVM) of the test rows
whose other version landed in training, against 85.0% and 83.3% of the rows whose other version
is also in the test (4-bit: 52.0 and 66.2 against 82.0 and 83.7). Values close to chance at layer
1, such as those of Table 3, are what a split by row tends to give. From layer 16 on, the
two splits agree.

## Summary by table

Largest difference from the paper in each reproduced table (section 12.1 of the notebook), in points:

| table | bf16 | 4-bit |
|---|---|---|
| Table 1, AQA | 0.8 (Irrelevant Norm) | 2.6 (Irrelevant Norm) |
| Table 1, VSC | 1.3 (Irrelevant TIR) | 1.7 (Adversarial TIR) |
| Table 1, SER | 3.9 (Faithful Norm) | 2.6 (Irrelevant Norm) |
| Table 3, split by item | 40.2 (SVM, layer 1, AUC) | 40.4 (same cell) |
| Table 3, split by row | 23.9 (SVM, layer 1, AUC) | 24.6 (same cell) |
| Table 4 | 9.9 (VSC, Audio Priority, `tir_adv`) | 15.2 (same cell) |

In one sentence: with bf16, Tables 1 and 4 (Base row) and Figures 4 and 5 are reproduced; the
prompts of Table 4 are up to 9.9 points away, with the same conclusion as the paper; and layer 1 of
Table 3 is not reproduced, for a reason that section 10 of the notebook identifies.
