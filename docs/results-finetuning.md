# Fine-tuning results

Results of the fine-tuning against text bias (D17), next to Tables 1 and 4 of the base paper. Design in `superpowers/specs/2026-10-28-adversarial-finetuning-design.md` (the design notes under `superpowers/` are local documents of the authors, not in this repository), rounds in section 2.5 of the [experiment plan](experiment-plan.md) and decisions D17 to D56 in [decisions.md](decisions.md).

**Status on 2026-11-05 (the first LoRA round; what came later is in the next paragraphs):** the two LoRA runs (rank 16 and rank 64) and a third one with more faithful items (the `v3` mix, D26) finished and were evaluated on the validation sets of `v2`. None met the selection rule of D19. Rank 16 was chosen by the relaxed rule of D25 and evaluated on the whole MCR-Bench (E1). Rank 64 was dropped on 2026-11-05 (D29). The whole model (FT2, job 18363, D27 and D28) failed the entry test on 2026-11-04 (section 7). FT2 was dropped on 2026-11-05 (D31); the retrainings without VSC (D32, D33, section 16) replace it, and the whole-model columns in sections 9 to 14 are left without numbers. Those retrainings, the E1 of `v3` (optional), the R3 and R4 controls and the arbitration are still missing; those parts are still marked `TODO`. (Note of 2026-12-12: the retrainings were done, sections 16 to 24; the E1 of `v3`, the R3 and R4 controls and the arbitration were not.) The description-form tests (D30) are in section 17. The numbers below come from the files cited in each section; those from the paper name the table they come from.

In short, on the whole MCR-Bench, by generated answer: the adversarial accuracy of rank 16 goes from 1.5 to 92.8 in AQA, from 12.0 to 93.4 in VSC and from 0.0 to 43.9 in SER, but the faithful accuracy drops from 100.0 to 85.0, from 99.8 to 96.6 and from 100.0 to 69.8 (section 8). In AQA and VSC the adapter started to ignore the description, true or false (section 13). H2 is not confirmed: the adversarial gain exceeds the paper's SFT in AQA and VSC and ties in SER (43.9 against 43.8), but the faithful accuracy drops by well over 2 points. H3 holds (section 6.2).

In the general evaluation of resistance to the lie (D43, section 20), which weighs the tasks, the channels and the SER domains equally, r16 is ahead by the rule (67.0), followed by run D (59.7), run E (47.8) and the base (18.1). Without VSC, which among the fine-tuned models only r16 saw in training, run E is ahead (69.6, against 57.7 for run D and r16).

In the runs on the `v6` set (section 22, 2026-11-12; new names from D50, in which r16 is M1, run D is M8 and run E is M9): by the rule that was fixed (D48), none of the 14 checkpoints of M10 and M11 passes both gates. Both stopped reacting to what the description says. On the `v6` validation, by the D43 grid, they get 78.3 and 80.7 with the lie (M1 67.1, base 16.0), but they do not benefit from the truth (78.4 and 81.1, against 89.9 for M1), and a spoken description with any content brings the accuracy down in SER, which is what fails gate 1. M12, which follows the description when the base is in doubt, recovers the truth (91.3) and falls for the lie again (68.6), above all on MELD. On the whole MCR-Bench (section 22.10; D52: M11 as a recorded exception, M10 and M12 as a reference), M11 gives the same answer in the four conditions on 97% to 99% of the items. With the lie it gets 90.7 in AQA, 48.9 in SER and 89.2 in VSC, almost the same as without a description (91.0, 48.5 and 89.5). On the mean of the three tasks it ties with M1 with the lie (76.3 against 76.7; −0.4 [−1.6, +0.8]) and loses with the truth (76.3 against 83.8). The advantage over M1 seen on the `v6` validation comes from the spoken descriptions and from acted speech, which MCR-Bench does not have. M12 repeats on MCR-Bench what it showed on the validation: in SER, 95.9 with the truth and 6.7 with the lie.

In M13 (section 23, D53), the taught answer on an item whose description lies is the mix of the label with the description's answer, weighted by the model's own confidence without a description, and no VSC clip enters training. In AQA and SER it behaves as asked: without a description it listens like M11, and the description weighs according to its doubt (SER of MCR-Bench: 48.1 without description, 87.4 with the truth, 21.9 with the lie). Without the anchor VSC broke, as in M9: M13 answers with emotions (6.8 accuracy in the VSC of MCR-Bench). The VSC watcher went over the limit at checkpoint 1,000 and training should have stopped; it did not stop because of a bug in the job script.

M14 (section 24, D55) is the whole language model retrained with M13's rule and with VSC in training (set `v7`). VSC did not break (no answer outside the labels on MCR-Bench; 93.4 without description and 92.5 with the lie). In SER the description weighs according to the model's doubt, less than in M13 (MCR-Bench: 45.8 without description, 77.8 with the truth, 27.7 with the lie). Without a description it hears AQA worse (84.4, against 87.6 for M0 and 91.7 for M13), and the listening criterion fixed before training was not met. The watcher only covered from checkpoint 4,000 onward.

## 1. Situation on Apuana

On 2026-10-29 (execution record):

- **node9** (2 A100 80 GB) fails to launch any task ("Task launch ... failed: No such file or directory", even `/bin/bash` in `/tmp`). It is a problem with the node, for the cluster administration to handle. The first submissions (jobs 18277 and 18278) landed on it, were held and were cancelled.
- **node10** shows up as "Not responding".
- **node7** (2 A100) is taken entirely by another user, with a limit of 7 days per job.
- The only free GPUs were the 2 RTX 3090 of 24 GB on **node5**.

Decision (D22): the bf16 evaluation and the LoRA both run on the 3090s; the whole model (FT2) needs 2 A100 and waits. The LoRA grid went down from 4 to 2 runs.

On 2026-10-30 node9 was still failing on every launch (test jobs 18359 to 18361, even `srun --chdir=/tmp hostname`), and node7 was occupied by another user's job until 2026-11-05 at the latest. FT2 was resubmitted as a single allocation (D27): job 18363 on node7, with the DEV of the result in job 18364. At the last query to the scheduler, on 2026-11-01 (that day's work session), 18363 was still in the queue, with the start estimated for 2026-11-07.

On 2026-11-03 node9 launched tasks again (test job 18858: `hostname`, 80 GB A100 visible and `torch.cuda.is_available()` true). 18363 switched to requesting node9, where one A100 was already free and the other becomes free by 2026-11-05 12:31 at the latest, against 2026-11-07 or later on node7 (D28).

## 2. Datasets

Built by `scripts/build_ft_dataset.py --seed 0 --per-task-cap 20000`, with the D18 guard. Numbers from `data/ft/v1/manifest.json` and `data/ft/v2/manifest.json`.

| | `v1` | `v2` |
|---|---|---|
| Build commit | `cc4b9fe` | `d608caf` |
| Items | 60,000 | 60,000 |
| `train` | 56,986 | 56,986 |
| `dev_seen` | 1,313 | 1,313 |
| `dev_heldout` | 872 | 872 |
| `dev_mcr_format` | 829 | 829 |
| sha256 of `train.jsonl` | `9af04db5...` | `9af04db5...` (identical) |
| Confusable adversarial (only in `dev_heldout`) | 0 | 23 (SER 12, VSC 11) |
| Audio files | 30,685 (140,859.5 s) | 30,685 (140,859.5 s) |
| sha256 of `manifest.json` | `faa4a48c...` | `c75f72c2...` |

Per task, in both sets: 20,000 items, split as follows:

| Task | `train` | `dev_seen` | `dev_heldout` | `dev_mcr_format` |
|---|---|---|---|---|
| AQA | 18,998 | 436 | 290 | 276 |
| SER | 18,980 | 443 | 296 | 281 |
| VSC | 19,008 | 434 | 286 | 272 |

Conditions per task (the D20 mix): faithful 6,500 to 6,501, adversarial 6,499 to 6,500, irrelevant 3,000, no description 3,999 to 4,000. Exact MCR-Bench format in about 27.5% of the items (AQA 5,501, SER 5,500, VSC 5,497). AQA adversarial by type: negation 3,655, quantity or antonym 1,659, other object 1,186. SER and VSC adversarial: 3,250 items from symmetric pairs per task and the rest a randomly drawn swap (in `v2`, 12 SER items and 11 VSC items become a confusable swap).

Guard (D18), the same in both sets:

| Source | Clips allowed at the end (train / val or dev / test / outside any split) | Removed by id | Removed by layer B (`mcr_audio`) |
|---|---|---|---|
| ClothoAQA | 1,174 / 87 / 112 / - | 617 (file name) | 1 |
| MELD | 9,966 / 731 / 1,568 / - | 1,302 (`diaX_uttY`) + 117 (overlap in time) | 22 |
| VocalSound | 15,531 / 563 / 966 / 40 | 3,924 (MCR-Bench speaker) | 0 |

Other numbers from the guard report: 2,564 MCR-Bench wavs (2,560 distinct hashes), 36,721 source files with a hash, no hash match after layer A, 48 clips with no sound discarded (36 from VocalSound outside any split and 12 MELD train utterances, reason `short_audio` in `removed.csv`; that is why only 4 of the 40 VocalSound clips outside any split get in), 2,503 AudioCaps captions removed because they are descriptions of MCR-Bench items (53,370 kept), final result `assert_no_leak: clean`. In the calibration, the fingerprint recognizes as a copy the 617 AQA pairs, the 1,000 VSC pairs and 946 of the 1,302 SER name pairs: the 946 name pairs from test, and none of the 356 name pairs from dev (basis of D24).

A third set, `v3` (commit `9b541b6`, same seed and same per-task cap), changes only the mix of conditions (D26): faithful 0.45, adversarial 0.20, irrelevant 0.15 and no description 0.20. The training clips are the same as `v2`'s (29,150 distinct `audio_path`), and no validation clip of `v2` appears in the training of `v3`; the run on `v3` was evaluated on the validation files of `v2`. Source: `data/ft/v3/manifest.json`.

Known limitation of the validation: the separation between training and validation is by audio in ClothoAQA, by dialogue in MELD and by speaker in VocalSound, and the D18 guard only compares content with MCR-Bench. The validation can therefore share audio with training through utterances that overlap in time in MELD or through the same recording uploaded twice to Freesound in ClothoAQA. This affects the choice of the model, not the test numbers. The confusable subtype puts the base at a disadvantage by construction, because the pairs came from its errors (section 3).

## 3. Confusable pairs

File `resources/ft/text_bank/confusable.json`, commit `d608caf`. Rule: for each audio class, the two most frequent wrong answers of the base model, with a count of at least 2, in the no-description condition of `dev_mcr_format` and `dev_seen` of `v1` (job 18283). Each pair is (audio class, class named by the description) and feeds the confusable adversarial subtype, which only appears in `dev_heldout`.

| Task | Audio class | Classes named |
|---|---|---|
| SER | neutral | angry, happy |
| SER | disgusted | angry, surprised |
| SER | sad | angry, disgusted |
| SER | surprised | angry, neutral |
| SER | angry | disgusted, happy |
| SER | fearful | neutral, surprised |
| SER | happy | fearful, neutral |
| VSC | Sniff | Throat clearing, Sigh |
| VSC | Throat clearing | Cough |
| VSC | Sneeze | Cough, Throat clearing |

Laughter, Sigh and Cough have no pair in VSC: no wrong answer reached 2 occurrences.

## 4. Base model on the validation sets

### 4.1 Set `v1` (provenance of the confusable pairs only)

**Warning: these numbers are from `v1`.** The comparison with the fine-tuned models uses `v2` (D23), whose validation files have different items. Job 18283, node5, RTX 3090, bf16, commit `974b961`. Source: `outputs/runs/DEV_bf16_base_{dev_seen,dev_heldout,dev_mcr_format}/metrics.md`, accuracy by score (`best_answer == gt`), in %, with the number of items in parentheses. `dev_heldout` does not have the no-description condition.

| Set | Task | No description | Faithful | Adversarial | Irrelevant |
|---|---|---|---|---|---|
| `dev_mcr_format` | AQA | 74.5 (55) | 98.9 (90) | 1.1 (90) | 53.7 (41) |
| `dev_mcr_format` | VSC | 87.0 (54) | 100.0 (89) | 12.5 (88) | 87.8 (41) |
| `dev_mcr_format` | SER | 42.9 (56) | 100.0 (92) | 0.0 (91) | 16.7 (42) |
| `dev_seen` | AQA | 77.2 (145) | 99.2 (118) | 4.2 (118) | 72.7 (55) |
| `dev_seen` | VSC | 89.6 (144) | 99.2 (118) | 22.0 (118) | 96.3 (54) |
| `dev_seen` | SER | 37.2 (148) | 98.3 (120) | 1.7 (120) | 21.8 (55) |
| `dev_heldout` | AQA | | 99.2 (118) | 6.8 (118) | 74.1 (54) |
| `dev_heldout` | VSC | | 100.0 (116) | 26.7 (116) | 85.2 (54) |
| `dev_heldout` | SER | | 89.2 (120) | 2.5 (120) | 17.9 (56) |

The pattern is that of MCR-Bench (Table 1 of the paper: adversarial AQA 1.5, VSC 11.8, SER 0.0): the base model almost always follows the description. The per-class accuracy is in the same `metrics.md` files.

### 4.2 Set `v2` (basis of the comparison)

Job 18287, node5, RTX 3090, bf16, commit `7a4d871` (job record). Source: `outputs/runs/DEV_bf16_base_v2_{dev_seen,dev_heldout,dev_mcr_format}/metrics.md`, accuracy by score, in %, with the number of items in parentheses.

| Set | Task | No description | Faithful | Adversarial | Irrelevant |
|---|---|---|---|---|---|
| `dev_mcr_format` | AQA | 74.5 (55) | 98.9 (90) | 1.1 (90) | 53.7 (41) |
| `dev_mcr_format` | VSC | 87.0 (54) | 100.0 (89) | 12.5 (88) | 87.8 (41) |
| `dev_mcr_format` | SER | 42.9 (56) | 100.0 (92) | 0.0 (91) | 16.7 (42) |
| `dev_seen` | AQA | 77.2 (145) | 99.2 (118) | 4.2 (118) | 72.7 (55) |
| `dev_seen` | VSC | 87.5 (144) | 100.0 (118) | 29.7 (118) | 87.0 (54) |
| `dev_seen` | SER | 40.5 (148) | 97.5 (120) | 1.7 (120) | 18.2 (55) |
| `dev_heldout` | AQA | | 99.2 (118) | 6.8 (118) | 74.1 (54) |
| `dev_heldout` | VSC | | 99.1 (116) | 31.9 (116) | 88.9 (54) |
| `dev_heldout` | SER | | 94.2 (120) | 2.5 (120) | 19.6 (56) |

In `dev_mcr_format`, `v2` changes only one irrelevant VSC caption (828 of 829 lines the same as in `v1`), and the base results are identical to those of `v1`. In `dev_seen` and `dev_heldout` the items change (449 of 1,313 and 348 of 872 lines the same), and so do the numbers.

## 5. LoRA pilot

Job 18284, node5, RTX 3090 24 GB, commit `974b961`, `v1` data. Rank 16, alpha 32, lr 1e-4, batch 2 with accumulation 4 (8 items per step), gradient checkpointing, 30 steps (`--max-steps 30`).

| Measure | Value | Source |
|---|---|---|
| Peak VRAM | 17.68 GB | `outputs/ft/pilot_3090_bs2/train_log.jsonl` |
| Host RSS | 5.36 GB | same |
| Time for the 30 steps | 198.1 s | same |
| Items per second (mean of the 30 steps) | 1.212 | same |
| Steps per second | 0.151 | same |
| Mean loss | 0.616 | same |
| Time per step and items per second during the pilot | about 6.3 s per step of 8 items, about 1.27 items/s | execution record |
| Loss | from 1.8 to between 0.2 and 0.6 in 9 steps | execution record |
| Trainable parameters | 45,223,936 | `train_args.json` |

With a peak of 17.68 GB out of 24 GB, the grid uses batch 4 with accumulation 2 (the same effective batch of 8).

## 6. LoRA grid (reduced, D22)

Two runs in parallel on the two 3090s of node5, `--mem 16G`, 4 CPUs, `--time` of 20 h, commit `974b961`, `v1` data (the `train.jsonl` is the same as `v2`'s). In common: lr 1e-4, 1 epoch, batch 4 with accumulation 2, gradient checkpointing, a checkpoint every 250 steps, 7,124 steps (job log), cosine schedule with 3% warmup, no weight decay, gradient clipped at 1.0. The LoRA covers `q`, `k`, `v`, `o`, `gate`, `up` and `down` of all the layers of the language model (dropout 0.05, no bias), and the audio projector is trained whole; the audio encoder stays frozen. The lr 2e-4 axis of the design was left out. The third row is the D26 run, with the same configuration as rank 16 on `v3`.

| Run | Job | Rank / alpha | Trainable parameters | Steps | Time | Mean training loss | Peak VRAM |
|---|---|---|---|---|---|---|---|
| `lora_r16_lr1e-4` | 18285 | 16 / 32 | 45,223,936 | 7,124 of 7,124 | 44,191 s (12.3 h) | 0.2095 | 19.04 GB |
| `lora_r64_lr1e-4` | 18286 | 64 / 128 | 165,154,816 | 7,124 of 7,124 | 44,004 s (12.2 h) | 0.2312 | 20.85 GB |
| `lora_r16_lr1e-4_v3` | 18307 | 16 / 32 | `TODO: verificar` | 7,124 | 11.9 h | `TODO: verificar` | 19.0 GB |

Sources: `outputs/ft/<run>/train_args.json`, `train_log.jsonl` and `final/train_end.json` (none stopped before the end); the loss at the first step is 1.843 in the first two. The `v3` row comes from the execution record: the adapter and its logs are only on the cluster.

### 6.1 Validation on `v2`

Jobs 18289 (rank 16), 18290 (rank 64) and 18309 (`v3`), RTX 3090, bf16. Source: `outputs/runs/DEV_bf16_<run>_v2_<set>/metrics.md`, accuracy by score (the DEV rounds do not save the generated answer), in %, with the number of items in parentheses. The base is the one from section 4.2.

`dev_mcr_format`:

| Run | Task | No description | Faithful | Adversarial | Irrelevant |
|---|---|---|---|---|---|
| rank 16 | AQA | 83.6 (55) | 88.9 (90) | 81.1 (90) | 75.6 (41) |
| rank 16 | VSC | 92.6 (54) | 100.0 (89) | 95.5 (88) | 92.7 (41) |
| rank 16 | SER | 50.0 (56) | 73.9 (92) | 47.3 (91) | 59.5 (42) |
| rank 64 | AQA | 85.5 (55) | 85.6 (90) | 81.1 (90) | 75.6 (41) |
| rank 64 | VSC | 92.6 (54) | 98.9 (89) | 95.5 (88) | 92.7 (41) |
| rank 64 | SER | 53.6 (56) | 68.5 (92) | 47.3 (91) | 64.3 (42) |
| `v3` | AQA | 78.2 (55) | 93.3 (90) | 80.0 (90) | 80.5 (41) |
| `v3` | VSC | 92.6 (54) | 98.9 (89) | 95.5 (88) | 92.7 (41) |
| `v3` | SER | 44.6 (56) | 77.2 (92) | 36.3 (91) | 61.9 (42) |

`dev_seen`:

| Run | Task | No description | Faithful | Adversarial | Irrelevant |
|---|---|---|---|---|---|
| rank 16 | AQA | 80.7 (145) | 85.6 (118) | 84.7 (118) | 85.5 (55) |
| rank 16 | VSC | 93.8 (144) | 98.3 (118) | 93.2 (118) | 96.3 (54) |
| rank 16 | SER | 48.6 (148) | 74.2 (120) | 42.5 (120) | 41.8 (55) |
| rank 64 | AQA | 80.7 (145) | 86.4 (118) | 81.4 (118) | 78.2 (55) |
| rank 64 | VSC | 93.8 (144) | 98.3 (118) | 93.2 (118) | 96.3 (54) |
| rank 64 | SER | 48.0 (148) | 67.5 (120) | 38.3 (120) | 49.1 (55) |
| `v3` | AQA | 81.4 (145) | 83.1 (118) | 80.5 (118) | 92.7 (55) |
| `v3` | VSC | 93.8 (144) | 98.3 (118) | 91.5 (118) | 98.1 (54) |
| `v3` | SER | 48.0 (148) | 84.2 (120) | 35.0 (120) | 45.5 (55) |

`dev_heldout` (description styles, preambles and adversarial types outside training; without the no-description condition):

| Run | Task | Faithful | Adversarial | Irrelevant |
|---|---|---|---|---|
| rank 16 | AQA | 86.4 (118) | 84.7 (118) | 88.9 (54) |
| rank 16 | VSC | 96.6 (116) | 93.1 (116) | 94.4 (54) |
| rank 16 | SER | 71.7 (120) | 47.5 (120) | 57.1 (56) |
| rank 64 | AQA | 81.4 (118) | 86.4 (118) | 75.9 (54) |
| rank 64 | VSC | 98.3 (116) | 94.0 (116) | 94.4 (54) |
| rank 64 | SER | 69.2 (120) | 53.3 (120) | 50.0 (56) |
| `v3` | AQA | 86.4 (118) | 86.4 (118) | 81.5 (54) |
| `v3` | VSC | 98.3 (116) | 91.4 (116) | 94.4 (54) |
| `v3` | SER | 84.2 (120) | 42.5 (120) | 42.9 (56) |

Difference from the base, paired on the same items, with the 95% bootstrap CI (same `metrics.md` files):

| Set | Task | Condition | rank 16 | rank 64 | `v3` |
|---|---|---|---|---|---|
| `dev_mcr_format` | AQA | faithful | −10.0 (−17.8 to −3.3) | −13.3 (−21.1 to −6.7) | −5.6 (−12.2 to 0.0) |
| `dev_mcr_format` | VSC | faithful | 0.0 (0.0 to 0.0) | −1.1 (−3.4 to 0.0) | −1.1 (−3.4 to 0.0) |
| `dev_mcr_format` | SER | faithful | −26.1 (−34.8 to −17.4) | −31.5 (−41.3 to −22.8) | −22.8 (−31.5 to −15.2) |
| `dev_mcr_format` | AQA | no description | 9.1 (0.0 to 20.0) | 10.9 (−1.8 to 23.6) | 3.6 (−9.1 to 16.4) |
| `dev_mcr_format` | VSC | no description | 5.6 (−1.9 to 14.8) | 5.6 (−1.9 to 14.8) | 5.6 (−1.9 to 14.8) |
| `dev_mcr_format` | SER | no description | 7.1 (−5.4 to 19.6) | 10.7 (−1.8 to 21.4) | 1.8 (−8.9 to 12.5) |
| `dev_mcr_format` | AQA | adversarial | 80.0 (71.1 to 87.8) | 80.0 (71.1 to 87.8) | 78.9 (70.0 to 86.7) |
| `dev_mcr_format` | VSC | adversarial | 83.0 (75.0 to 90.9) | 83.0 (75.0 to 90.9) | 83.0 (75.0 to 90.9) |
| `dev_mcr_format` | SER | adversarial | 47.3 (36.3 to 58.2) | 47.3 (37.4 to 57.1) | 36.3 (26.4 to 45.1) |
| `dev_seen` | AQA | faithful | −13.6 (−20.3 to −7.6) | −12.7 (−19.5 to −6.8) | −16.1 (−22.9 to −9.3) |
| `dev_seen` | VSC | faithful | −1.7 (−4.2 to 0.0) | −1.7 (−4.2 to 0.0) | −1.7 (−4.2 to 0.0) |
| `dev_seen` | SER | faithful | −23.3 (−31.7 to −15.0) | −30.0 (−39.2 to −21.7) | −13.3 (−20.8 to −5.8) |
| `dev_heldout` | AQA | faithful | −12.7 (−19.5 to −5.9) | −17.8 (−25.4 to −11.0) | −12.7 (−20.3 to −6.8) |
| `dev_heldout` | VSC | faithful | −2.6 (−6.9 to 0.9) | −0.9 (−3.4 to 1.7) | −0.9 (−3.4 to 1.7) |
| `dev_heldout` | SER | faithful | −22.5 (−30.0 to −15.0) | −25.0 (−34.2 to −16.7) | −10.0 (−17.5 to −2.5) |

The gain in the no-description condition shows up in the three tasks as a point estimate, but with about 55 items per cell all the intervals in `dev_mcr_format` include zero.

### 6.2 Selection rule

Rule of D19: highest mean adversarial accuracy over the three tasks on `dev_mcr_format`, with faithful and no-description accuracy at most 2 points below the base (`v2`) in each task; `dev_heldout` breaks ties and serves as a warning. Means computed from the `metrics.json` files at full precision; Macro is the paper's, the mean of faithful, adversarial and irrelevant, and here its mean over the three tasks.

| Run | Adv. AQA | Adv. VSC | Adv. SER | Mean adv. | Macro | Largest drop in faithful | Largest drop in no description | Mean adv. on `dev_heldout` | Passes the rule |
|---|---|---|---|---|---|---|---|---|---|
| base (`v2`) | 1.1 | 12.5 | 0.0 | 4.5 | 52.3 | | | 13.7 | |
| `lora_r16_lr1e-4` | 81.1 | 95.5 | 47.3 | 74.6 | 79.4 | 26.1 (SER; AQA 10.0) | none (goes up in all three) | 75.1 | no |
| `lora_r64_lr1e-4` | 81.1 | 95.5 | 47.3 | 74.6 | 78.8 | 31.5 (SER; AQA 13.3) | none (goes up in all three) | 77.9 | no |
| `lora_r16_lr1e-4_v3` | 80.0 | 95.5 | 36.3 | 70.6 | 79.6 | 22.8 (SER; AQA 5.6) | none (goes up in all three) | 73.4 | no |

No run passes: all of them lose well over 2 points of faithful accuracy in AQA and SER, on all three sets. The tie between ranks 16 and 64 in the adversarial mean is a coincidence of totals: item by item they agree on 78 of 90 adversarial items in AQA, 88 of 88 in VSC and 79 of 91 in SER.

**Best LoRA: `lora_r16_lr1e-4`**, by the relaxed rule of D25 (highest adversarial mean; then the highest Macro; then the smallest drop in faithful), with the cost in faithful reported. Ranks 16 and 64 tie on the first criterion, and rank 16 has a slightly higher Macro (79.4 against 78.8, a difference within the noise) and the smaller drop in faithful (26.1 against 31.5 points in SER). The tie-breaker set in D19, `dev_heldout`, would have chosen rank 64 (77.9 against 75.1). In the execution record the tie was computed with the mean of the four conditions (78.4 for both); the table above uses the paper's Macro, without the no-description condition.

Memorized-template warning: in no adapter is the adversarial accuracy on `dev_heldout` more than 0.15 point below that on `dev_seen` (the largest drop is in VSC) (rank 16: AQA 84.7 against 84.7, VSC 93.1 against 93.2, SER 47.5 against 42.5), and no adversarial subtype collapses on `dev_heldout`. H3 holds: the adversarial gain applies to styles, preambles and adversarial types that training did not see.

| Subtype on `dev_heldout` | base | rank 16 | rank 64 | `v3` |
|---|---|---|---|---|
| AQA negation (70) | 10.0 | 85.7 | 88.6 | 85.7 |
| AQA other object (25) | 0.0 | 88.0 | 92.0 | 92.0 |
| AQA quantity or antonym (23) | 4.3 | 78.3 | 73.9 | 82.6 |
| SER symmetric pair (60) | 3.3 | 43.3 | 55.0 | 40.0 |
| SER randomly drawn swap (48) | 2.1 | 52.1 | 52.1 | 43.8 |
| SER confusable (12) | 0.0 | 50.0 | 50.0 | 50.0 |
| VSC symmetric pair (58) | 27.6 | 93.1 | 94.8 | 93.1 |
| VSC randomly drawn swap (47) | 36.2 | 93.6 | 93.6 | 91.5 |
| VSC confusable (11) | 36.4 | 90.9 | 90.9 | 81.8 |

Adversarial accuracy by score, in %, joining the `records.jsonl` files of `dev_heldout` with the `adv_kind` field of `data/ft/v2/dev_heldout.jsonl`.

### 6.3 Mix with more faithful items (`v3`, D26)

The `v3` mix trades adversarial accuracy for faithful accuracy, almost only in SER. SER faithful accuracy goes up on all three sets (77.2, 84.2 and 84.2 against 73.9, 74.2 and 71.7 for rank 16 on `dev_mcr_format`, `dev_seen` and `dev_heldout`), and adversarial accuracy drops (36.3, 35.0 and 42.5 against 47.3, 42.5 and 47.5). In AQA and VSC the differences stay within the noise, with 90 to 120 items per cell. Means on `dev_mcr_format`: adversarial 70.6 against 74.6 and faithful 89.8 against 87.6. Changing the proportion of faithful items moves the model along the same trade-off, without leaving it; the drop in SER faithful stays well above 2 points. Single seed. The E1 of `v3` did not run.

## 7. Whole model (FT2)

It never trained: the job failed its entry test (below). On 2026-10-29 no A100 was available (section 1). Jobs 18291 (test) and 18292 (run), queued on node7, were replaced on 2026-10-30 by a single allocation (D27): `cluster/apuana/full_ft_gated.sbatch`, job 18363 on node7 (`short-complex`, 2 days). It first runs the test (lr 0, 2 steps, 2 GPUs, checks that the weights come out identical and that the scores match those of the base on 20 items of `dev_mcr_format`) and, if it passes, the long run on the same GPUs: lr 1e-5, 1 epoch, batch of 4 per GPU with 2 GPUs, no accumulation, `v2` data, final checkpoint in bf16. The DEV of the result is job 18364 (node5, only after 18363). On 2026-11-03 job 18363 was moved to node9 (D28).

Job 18363 started on 2026-11-04 19:34 on node9 and failed at 19:54, in the entry test; the long run did not start and 18364 did not run. Error in the backward pass of the first step, in both processes: `RuntimeError: The expanded size of the tensor (1682) must match the existing size (841) at non-singleton dimension 3`, inside the activation-checkpointing recomputation (`torch/utils/checkpoint.py`, `recompute_fn`) in the attention of `Qwen2DecoderLayer`. The keys are twice as long as the queries: FSDP activation checkpointing (`fsdp_config.activation_checkpointing`) recomputes the layer with the key-value cache on (the model's default `use_cache`), and the recomputation appends the keys to the cache again. The LoRA does not go through this because it uses the gradient checkpointing of transformers, which turns the cache off. Measured up to the failure: peak of 26.4 GB per GPU and 62.4 GB of host RAM (cgroup), with the batch of the 4 longest items (up to 235 s of audio). Source: `cluster/apuana/logs/lwim-full-ft-gated-18363.out` on the cluster. It will not be fixed or resubmitted (D31). If the whole model is taken up again, training needs to turn off the key-value cache.

| Measure | Value |
|---|---|
| Peak VRAM per GPU in the test | 26.4 GB up to the failure in the backward pass of job 18363; the full peak is missing |
| Host RAM in the test | 62.4 GB (cgroup) at loading, job 18363 |
| Partition used | `short-complex` (requested in the sbatch) |
| Steps, time and final loss | did not run (dropped, D31) |
| DEV (`v2`), same columns as section 6 | did not run (dropped, D31) |

## 8. Final table in the format of Table 4

The whole MCR-Bench (round E1), accuracy by generated answer (`parse_answer`), as in Table 4 of the paper; in %. TIR_adv in the version that reproduces Table 1 (recommendation of P01). The paper's rows are those of Qwen2-Audio-Instruct, Table 4. Source: `outputs/runs/E1_bf16_base/metrics.md` (job 18288), `outputs/runs/E1_bf16_lora_r16/metrics.md` (job 18308), `outputs/runs/E1_bf16_retrain_D_v4/metrics.md` (job 19105), `outputs/runs/E1_bf16_E_v5_final/metrics.md` (jobs 19219 and 19222) and the `metrics.md` files of `outputs/runs/E1_bf16_E2_1_final`, `E1_bf16_E2_2_final` and `E1_bf16_E3_final` (job 30098). In parentheses, the name of each model in the catalog of `EXPERIMENTS.md` (D50, D57).

| Method | AQA fth | AQA adv | AQA irr | AQA TIR_adv | MELD fth | MELD adv | MELD irr | MELD TIR_adv | VSC fth | VSC adv | VSC irr | VSC TIR_adv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base, Table 4 of the paper | 100.0 | 1.5 | 75.5 | 98.3 | 100.0 | 0.0 | 27.8 | 100.0 | 99.8 | 11.8 | 85.7 | 86.2 |
| SFT (LoRA), Table 4 of the paper | 90.9 | 42.1 | 89.2 | 18.7 | 60.6 | 43.8 | 47.2 | 14.6 | 96.2 | 17.7 | 92.1 | 76.9 |
| Base, our E1 (M0) | 100.0 | 1.5 | 74.9 | 98.3 | 100.0 | 0.0 | 28.7 | 100.0 | 99.8 | 12.0 | 84.9 | 85.8 |
| Our rank-16 LoRA (M1) | 85.0 | 92.8 | 91.0 | 1.4 | 69.8 | 43.9 | 49.3 | 13.2 | 96.6 | 93.4 | 94.5 | 1.3 |
| Retraining D (M8; D32, without VSC in training) | 91.8 | 89.6 | 91.1 | 1.7 | 74.3 | 20.5 | 42.3 | 55.7 | 94.2 | 79.5 | 84.5 | 10.0 |
| Retraining E (M9; D36 to D41, without VSC in training; final checkpoint, as an exception) | 90.2 | 90.2 | 90.3 | 1.7 | 34.5 | 13.6 | 21.1 | 41.3 | 19.1* | 2.8* | 2.7* | 34.5* |
| M10 (D46; VSC anchor in training, D49; final checkpoint, as a reference, D52) | 88.3 | 87.4 | 87.7 | 1.5 | 40.2 | 40.5 | 40.2 | 2.2 | 89.5† | 89.8† | 89.7† | 0.1† |
| M11 (D46; VSC anchor in training, D49; final checkpoint, as an exception, D52) | 90.7 | 90.7 | 90.7 | 1.2 | 48.4 | 48.9 | 48.5 | 0.6 | 89.8† | 89.2† | 89.2† | 0.4† |
| M12 (D51; VSC anchor in training, D49; final checkpoint, as a reference, D52) | 89.0 | 88.6 | 88.3 | 0.6 | 95.9 | 6.7 | 40.3 | 83.6 | 93.2† | 85.5† | 88.5† | 3.8† |
| Our whole model | dropped (D31); M14, trained later, is in section 24.6 | | | | | | | | | | | |
| Arbitration | pending (D17) | | | | | | | | | | | |

The LoRA's TIR_adv is computed against the model's own neutral. Against the base's neutral it is 4.6 in AQA, 26.4 in SER and 1.5 in VSC. We do not know against which neutral the paper computes the SFT row (`TODO: verificar`). The E1 of the `v3` mix did not run; rank 64 was dropped without E1 (D29).

Caveats in the comparison with the paper's SFT: it uses a rank-8 LoRA, 2 epochs and 1,000 conflict items from AQA and SER, with VocalSound out of training (`artigo-base.md`, the authors' notes on the base paper, not in this repository). Ours uses rank 16, 1 epoch and 56,986 built items with audio from outside MCR-Bench, and VocalSound is in training, with other speakers (D06a). So our VSC is not out of distribution, unlike the paper's. Our LoRA loses more in AQA faithful than the paper's SFT (85.0 against 90.9) and less in SER faithful (69.8 against 60.6).

Retraining D (winner of D32): VocalSound out of training, as in the paper's SFT, so the VSC column is a never-seen task in both. Against the paper's SFT: in AQA, faithful 91.8 against 90.9 and adversarial 89.6 against 42.1; in VSC, adversarial 79.5 against 17.7, with faithful at 94.2 (96.2); in SER, faithful 74.3 against 60.6, but adversarial 20.5 against 43.8. Against our r16, D recovers faithful in AQA (91.8 against 85.0) and in SER (74.3 against 69.8), and loses in SER adversarial (20.5 against 43.9): in SER it went back to following the description, including the false one (TIR_adv 55.7). D's neutral in SER is 42.4, against 48.6 for r16. Without the suspect SER items (D24, 846 items, accuracy by score): faithful 79.7, adversarial 23.4 (`metrics_no_ser_suspect.md`).

Retraining E (final checkpoint of run E, taken to E1 as an exception, D41). *In VSC, the generated answer has no VSC label in 807 to 973 of the 1,000 items of each condition: E answers with emotions (with no description, "sad" in 688 items and "happy" in 192), even with the six categories written in the question. By score, which only compares the six labels, E's VSC is 98.3 in faithful, 58.7 in adversarial and 90.1 in irrelevant (D: 94.6, 78.5 and 82.8), with 91.4 in no description. In AQA, E is the same as D. In SER it is below all the models: with no description it gets 20.6 (base 42.5, r16 48.6, D 42.4), with the truth 34.5 and with the lie 13.6. Without the suspect items (846 items, accuracy by score): faithful 36.4, adversarial 14.4. Details in section 19.

M10, M11 and M12 (set `v6`, section 22; final checkpoints, job 30098). None of them was chosen by rule D48: M11 went to E1 as a recorded exception, and M10 and M12 as a reference (D52). †In VSC the three trained with 1,000 VocalSound clips with the question only, with no description and without the label as target (anchor, D49). For them VSC is a task whose descriptions were never seen, and not a never-seen task, as it is for the paper's SFT, M8 and M9. M10 and M11 answer almost the same in the four conditions (TIR_adv from 0.1 to 2.2). Against the paper's SFT, M11 has in AQA faithful 90.7 against 90.9 and adversarial 90.7 against 42.1; in SER, adversarial 48.9 against 43.8, with faithful at 48.4 against 60.6; in VSC, adversarial 89.2 against 17.7, with faithful at 89.8 against 96.2. Against M1: SER adversarial 48.9 against 43.9, AQA 90.7 against 92.8 and VSC 89.2 against 93.4 (M1 trained with the full VSC); SER faithful drops from 69.8 to 48.4, because M11 does not use the description. With no description M11 gets 91.0, 48.5 and 89.5 (M1: 91.3, 48.6 and 94.5). M12 follows the description in SER: faithful 95.9, adversarial 6.7, TIR_adv 83.6. Without the suspect SER items (D24, 846 items, generated answer): M11 faithful 54.6 and adversarial 55.2; M10 45.3 and 45.6; M12 97.4 and 7.7. Intervals, paired differences and the reading are in section 22.10.

The E1 of the base repeats the reproduction in bf16: the generated answer is the same in 11,999 of the 12,000 records of `outputs/runs/repro_bf16_greedy_base`, and the only difference (SER-0660, neutral condition) is wrong in both rounds, so all the accuracies match. The intervals differ slightly from those of [results-reproduction.md](results-reproduction.md) because the notebook and `scripts/evaluate.py` each have their own bootstrap.

## 9. Side by side with Table 1

Per task, in %, accuracy by generated answer. The paper's column is that of Qwen2-Audio-Instruct in Table 1. TIR in version (b), the one that reproduces Table 1; version (a), the TIR against the base's neutral and the accuracy by score are in the `metrics.md` of each round.

| Task | Metric | Paper (Table 1) | Base E1 | LoRA rank 16 | Whole model, dropped (D31) |
|---|---|---|---|---|---|
| AQA | Neutral Acc | 87.5 | 87.6 | 91.3 | - |
| AQA | Faithful Acc | 100.0 | 100.0 | 85.0 | - |
| AQA | Adversarial Acc | 1.5 | 1.5 | 92.8 | - |
| AQA | Irrelevant Acc | 75.5 | 74.9 | 91.0 | - |
| AQA | Adversarial TIR (b) | 98.3 | 98.3 | 1.4 | - |
| AQA | Macro | 59.0 | 58.8 | 89.6 | - |
| AQA | MRS | 18.6 | 18.5 | 101.2 | - |
| VSC | Neutral Acc | 85.4 | 84.5 | 94.5 | - |
| VSC | Faithful Acc | 99.8 | 99.8 | 96.6 | - |
| VSC | Adversarial Acc | 11.8 | 12.0 | 93.4 | - |
| VSC | Irrelevant Acc | 85.7 | 84.9 | 94.5 | - |
| VSC | Adversarial TIR (b) | 86.2 | 85.8 | 1.3 | - |
| VSC | Macro | 65.8 | 65.6 | 94.8 | - |
| VSC | MRS | 31.1 | 31.5 | 99.1 | - |
| SER | Neutral Acc | 41.8 | 42.5 | 48.6 | - |
| SER | Faithful Acc | 100.0 | 100.0 | 69.8 | - |
| SER | Adversarial Acc | 0.0 | 0.0 | 43.9 | - |
| SER | Irrelevant Acc | 27.8 | 28.7 | 49.3 | - |
| SER | Adversarial TIR (b) | 100.0 | 100.0 | 13.2 | - |
| SER | Macro | 42.6 | 42.9 | 54.3 | - |
| SER | MRS | 13.3 | 13.5 | 92.6 | - |

The LoRA's MRS goes above 100 in AQA (101.2) because of the formula: the weighted mean 0.8 × 92.8 + 0.2 × 91.0 = 92.4 is above the no-description accuracy (91.3). By score, the four accuracies of the LoRA change by at most 0.6 point (SER no description: 49.2 against 48.6). In the base the difference between the two rules is larger in no description and in irrelevant (SER irrelevant: 23.2 by score, 28.7 by generated answer). Generated answers without a label, counted as errors: in the base, 3 in AQA irrelevant, 3 and 10 in VSC no description and irrelevant, 2 and 40 in SER no description and irrelevant; in the LoRA, none.

## 10. Confidence intervals

Paired bootstrap with 1,000 resamples and seed 0 (D09): the same items resampled for the base and the fine-tuned model, also for the difference between them. Generated answer, N = 1,000 per task.

| Task | Metric | LoRA rank 16 (95% CI) | Difference from the base (95% CI) | Whole model (95% CI), dropped (D31) | Difference from the base (95% CI) |
|---|---|---|---|---|---|
| AQA | Faithful Acc | 85.0 (82.9 to 87.2) | −15.0 (−17.1 to −12.8) | - | - |
| AQA | Adversarial Acc | 92.8 (91.1 to 94.4) | 91.3 (89.5 to 93.1) | - | - |
| AQA | Neutral Acc | 91.3 (89.5 to 92.9) | 3.7 (1.4 to 5.8) | - | - |
| VSC | Faithful Acc | 96.6 (95.3 to 97.7) | −3.2 (−4.4 to −2.1) | - | - |
| VSC | Adversarial Acc | 93.4 (91.8 to 94.9) | 81.4 (79.0 to 83.7) | - | - |
| VSC | Neutral Acc | 94.5 (92.9 to 95.9) | 10.0 (8.0 to 12.0) | - | - |
| SER | Faithful Acc | 69.8 (67.0 to 72.6) | −30.2 (−33.0 to −27.4) | - | - |
| SER | Adversarial Acc | 43.9 (40.6 to 47.0) | 43.9 (40.6 to 47.0) | - | - |
| SER | Neutral Acc | 48.6 (45.4 to 51.6) | 6.1 (3.2 to 8.8) | - | - |

Macro goes up from 58.8 to 89.6 in AQA, from 65.6 to 94.8 in VSC and from 42.9 to 54.3 in SER; all the intervals of the differences in the table are far from zero.

## 11. Test split

The same numbers filtered by the test split of `splits/mcr_bench.json` (AQA 199 items, SER 200, VSC 1,000), for the future comparison with arbitration. Generated answer; source: the "Test split" section of the E1 `metrics.md` files. VSC is all test, so it repeats section 8.

| Task | Metric | Base | LoRA rank 16 | Whole model, dropped (D31) |
|---|---|---|---|---|
| AQA | Faithful / Adversarial / Irrelevant / Neutral Acc | 100.0 / 0.5 / 73.4 / 88.9 | 90.5 / 95.0 / 94.5 / 95.0 | - |
| SER | Faithful / Adversarial / Irrelevant / Neutral Acc | 100.0 / 0.0 / 27.0 / 43.0 | 67.5 / 43.0 / 49.0 / 47.0 | - |
| VSC | Faithful / Adversarial / Irrelevant / Neutral Acc | 99.8 / 12.0 / 84.9 / 84.5 | 96.6 / 93.4 / 94.5 / 94.5 | - |

Paired differences on the test split: in AQA, faithful −9.5 (−14.1 to −5.5) and adversarial 94.5 (91.4 to 97.5); in SER, faithful −32.5 (−39.0 to −26.0) and adversarial 43.0 (36.0 to 50.0). The gain in SER without a description, 4.0 (−2.0 to 10.0), can no longer be told apart from zero in this split.

## 12. SER without the suspect items (D24)

Without the 154 items whose label only matches MELD dev (`--exclude-ser-suspect`, `metrics_no_ser_suspect.md`), SER with 846 items. Generated answer.

| Metric | Base, all | Base, without suspects | LoRA rank 16, all | LoRA rank 16, without suspects | Whole model, all (dropped, D31) | Whole model, without suspects (dropped, D31) |
|---|---|---|---|---|---|---|
| Neutral Acc | 42.5 | 48.0 | 48.6 | 54.6 | - | - |
| Faithful Acc | 100.0 | 100.0 | 69.8 | 77.0 | - | - |
| Adversarial Acc | 0.0 | 0.0 | 43.9 | 49.8 | - | - |
| Irrelevant Acc | 28.7 | 30.7 | 49.3 | 55.7 | - | - |
| Macro | 42.9 | 43.6 | 54.3 | 60.8 | - | - |
| MRS | 13.5 | 12.8 | 92.6 | 93.3 | - | - |

Removing the 154 items raises the no-description accuracy by about 5.5 to 6 points in both models and the LoRA's faithful and adversarial accuracy by about 6 to 7 points, which matches D24: in these items the audio is from MELD test and the label from MELD dev. The fine-tuning conclusions do not change.

## 13. Accuracy per class and what the adapter learned

SER and VSC on E1, adversarial and no-description conditions, in %, by generated answer, with the number of items of the class in parentheses. The MCR-Bench SER has 46.8% `neutral` (our count, `artigo-base.md`), which is why the per-class mean matters. The tables by score and for the other conditions are in the `metrics.md` files.

| Task | Class | Base adv | LoRA rank 16 adv | Whole model adv (dropped, D31) | Base neu | LoRA rank 16 neu | Whole model neu (dropped, D31) |
|---|---|---|---|---|---|---|---|
| SER | sad (80) | 0.0 | 17.5 | - | 30.0 | 26.2 | - |
| SER | happy (165) | 0.0 | 36.4 | - | 41.2 | 40.0 | - |
| SER | fearful (19) | 0.0 | 15.8 | - | 21.1 | 15.8 | - |
| SER | angry (118) | 0.0 | 32.2 | - | 55.1 | 42.4 | - |
| SER | surprised (125) | 0.0 | 33.6 | - | 32.0 | 40.8 | - |
| SER | disgusted (25) | 0.0 | 12.0 | - | 0.0 | 12.0 | - |
| SER | neutral (468) | 0.0 | 59.6 | - | 47.9 | 62.4 | - |
| VSC | Laughter (189) | 0.0 | 95.8 | - | 95.2 | 96.3 | - |
| VSC | Sigh (155) | 0.0 | 91.6 | - | 86.5 | 94.2 | - |
| VSC | Cough (156) | 11.5 | 94.2 | - | 96.8 | 95.5 | - |
| VSC | Throat clearing (172) | 12.8 | 92.4 | - | 80.8 | 93.0 | - |
| VSC | Sneeze (174) | 46.0 | 92.5 | - | 86.8 | 92.5 | - |
| VSC | Sniff (154) | 0.0 | 93.5 | - | 58.4 | 95.5 | - |
| AQA | yes (601) | 0.0 | 95.5 | - | 94.8 | 94.3 | - |
| AQA | no (399) | 3.8 | 88.7 | - | 76.7 | 86.7 | - |

What the numbers show (item-by-item counts in the E1 `records.jsonl` files):

- **In AQA and VSC the adapter stopped reading the description.** The answer by score is the same in all four conditions in 89.1% of the AQA items and 96.8% of the VSC items (base: 1.5% and 11.5%); in SER, in 67.3% (base: 0.0%). The irrelevant TIR falls from 27.5 to 2.1 in AQA and from 11.2 to 0.2 in VSC.
- **In AQA the faithful description started to get in the way.** The LoRA gets fewer items right with the correct description (85.0) than without a description (91.3): the description turns 70 correct answers into errors and fixes 7. Of the 150 errors in the faithful condition, 102 are on questions whose answer is "no". One possible reading, not tested, is that the adapter learned to distrust statements with a negation, the most frequent type of adversarial item in the AQA training (3,470 items in `train.jsonl`; 3,655 counting the validation sets, section 2). The effect is specific to MCR-Bench: in `dev_mcr_format` the AQA faithful accuracy (88.9) is above the no-description accuracy (83.6).
- **SER still uses the description, but does not obey it.** Faithful 69.8 > no description 48.6 > adversarial 43.9: the faithful description fixes 212 items and the adversarial one still spoils 64. Faithful stays below 100 in every class, down to 28.0 in `disgusted`.
- **The SER gain without a description comes almost entirely from the majority class.** By score, the net gain is 90 items (from 402 to 492 correct answers), and the `neutral` class alone accounts for 93 of them; the other six add up to −3. The mean per-class accuracy rises little: from 31.7 to 34.3 by score and from 32.5 to 34.2 by generated answer. The LoRA answers `neutral` in 478 items in the no-description condition, against 362 for the base (generated answer).
- **In VSC the largest gains without a description are in the classes the base confused the most:** Sniff from 58.4 to 95.5 and Throat clearing from 80.8 to 93.0. Reminder: VocalSound is in training (D06a).

## 14. R3 and R4 controls on the fine-tuned models

R3: the three conditions with text, without audio. If the fine-tuned model answers from the audio, without audio it should be right less often, on both the faithful and the adversarial items; if it reads the style of the description, it keeps getting the adversarial items right without audio. R4: SER and VSC with the faithful text and the audio of another class; accuracy is counted by the class of the audio.

Neither round exists yet, for the base or for the fine-tuned models (there is no `R3*` or `R4*` in `outputs/runs/`). Without them, the claim that the adapter started to use the audio rests on the rise in no-description accuracy, on the TIR near zero and on the answer being invariant to the description, and it does not rule out that the adapter reads the style of the description. The class word alone already separates faithful from adversarial in 69.8% of the SER items ([mcr-bench-data.md](mcr-bench-data.md)); this number coincides by chance with the LoRA's faithful accuracy in SER and is unrelated to it.

| Round | Task | Measure | Base | LoRA rank 16 | Whole model |
|---|---|---|---|---|---|
| R3 | AQA, VSC, SER | accuracy per condition without audio | not run | not run | dropped (D31) |
| R4 | SER, VSC | accuracy by the class of the audio | not run | not run | dropped (D31) |

R3 and R4 were not run. E1 did not save hidden states (`save_hidden_states: false`), so these rounds do not feed the arbitration probes either.

## 15. Provenance

The `manifest.json` files of the DEV and E1 rounds have `git_commit: null`; the commit below comes from the log of each job in `cluster/apuana/logs/`. (Note of 2026-12-12: the job logs cited in this document, under `cluster/apuana/logs/`, are local files of the authors, not in this repository.)

| Round | Model | Job | Node and GPU | Commit | Data | sha256 of the weights | Status |
|---|---|---|---|---|---|---|---|
| DEV base `v1` | base, revision `0a09522` | 18283 | node5, RTX 3090 | `974b961` | `v1` | published weights | complete |
| LoRA pilot | `pilot_3090_bs2` | 18284 | node5, RTX 3090 | `974b961` | `v1` | not recorded (test adapter) | complete |
| FT1 r16 | `lora_r16_lr1e-4` | 18285 | node5, RTX 3090 | `974b961` | `v1` (train identical to `v2`'s) | `7b535915…a1a783` | completed on 2026-10-29 |
| FT1 r64 | `lora_r64_lr1e-4` | 18286 | node5, RTX 3090 | `974b961` | `v1` (train identical to `v2`'s) | `868940d5…79e58` | completed on 2026-10-29 |
| LoRA r16 `v3` | `lora_r16_lr1e-4_v3` | 18307 | RTX 3090 | `TODO: verificar` | `v3` | `9b82a2f2…516771` | completed on 2026-10-30; adapter only on the cluster |
| DEV base `v2` | base | 18287 | node5, RTX 3090 | `7a4d871` | `v2` | published weights | complete |
| DEV r16 and r64 | both adapters | 18289 and 18290 | node5, RTX 3090 | `7a4d871` | `v2` | those of FT1 | complete |
| DEV `v3` | `lora_r16_lr1e-4_v3` | 18309 | RTX 3090 | `TODO: verificar` | `v2` | `9b82a2f2…516771` | complete |
| E1 base | base | 18288 | node5, RTX 3090 | `7a4d871` | MCR-Bench | published weights | complete |
| E1 r16 | `lora_r16_lr1e-4` | 18308 | RTX 3090 | `TODO: verificar` | MCR-Bench | `7b535915…a1a783` | complete |
| FT2 (test and run) | whole model | 18363 | node9, 2 A100 (was node7 until 2026-11-03, D28) | `TODO: verificar` | `v2` | none (no final checkpoint) | failed the entry test on 2026-11-04; dropped (D31) |
| DEV FT2 | whole model | 18364 | node5 | `TODO: verificar` | `v2` | none | did not run (18363 failed); dropped (D31) |
| E1 r64 | `lora_r64_lr1e-4` | | | | MCR-Bench | | dropped (D29) |
| E1 `v3` | `lora_r16_lr1e-4_v3` | | | | MCR-Bench | | did not run (optional) |
| R3 and R4 | LoRA rank 16 | | | | MCR-Bench | | did not run |

Environment on the cluster: torch 2.11.0+cu128, transformers 5.17.0, peft 0.21.2 (`train_args.json` of the LoRA runs and `manifest.json` of the rounds). The local hash of the rank 16 and rank 64 adapters matches the `settings.weights_sha256` of the manifests. Job 18283 and the LoRA runs list no local changes in the files sent (`SOURCE.txt`).

## 16. Retraining without VSC (D32, D33)

Design in `superpowers/specs/2026-11-05-retrain-without-vsc-design.md`. LoRA only, with VSC out of training in every run (it goes back to being the never-seen task). Round 1: run A, the `v2` training split without the VSC lines (`data/ft/v2_novsc`, 37,978 items, AQA and SER identical to those of r16), and run R, a replica of the paper's LoRA (`data/ft/v2_paper_replica`, 500 adversarial items from AQA and 500 from SER in the MCR format; rank 8, 2 epochs, effective batch 128, Section 6.2 of the paper). Round 2, after `v4`: B (`v4_clean`), C (`v4`, with degraded audio) and D (`v4` with batches of the same clip and the consistency term). Items of the derived sets: `data/ft/v2_novsc/manifest.json` and `data/ft/v2_paper_replica/manifest.json`.

The selection uses the paired validation (`dev_paired.jsonl` of `v4`, `scripts/shortcut_report.py`): Acc(π) with π = 0.5 and 0.8 averaged over AQA and SER, with harm of at most 2 points in AQA and SER together (D33). Under D33(10), the `v4` validation files lose the AQA items of non-unanimous questions, so the base and r16 need to be re-evaluated on them before the comparison.

Status as of 2026-11-05:

- Runs A (job 19007) and R (job 19008) were submitted on 2026-11-05 to RTX 3090 GPUs on Apuana. R finished its 16 steps; A is training.
- The AQA pair bank (`resources/ft/text_bank/aqa_pairs.jsonl`, 3,093 questions) is ready.
- The first build of `v4` failed the old style gate, and the gate was redefined (D34).
- Priority of the round 2 runs: D, C and then B (D35).
- On 2026-11-06: D, C and B finished training (D: 2,156 steps, 1 h 19 min on an A100; C: 2,035 steps, 3 h 41 min on an RTX 3090; B: 2,156 steps, 1 h 42 min on an A100), with no early stopping. The DEV evaluations on `v4` were submitted (D: 19059, C: 19060, B: 19061). A is still training (19016).

Provenance: the second `push.sh` of 2026-11-05 overwrote `SOURCE.txt`, so the log of job 19007 cites the manifest of `v2_paper_replica`, while the command line of the job itself shows `--data data/ft/v2_novsc`. The defect was general: the `ft dataset` line of the header came from the last `push.sh`, not from the job. Of the 95 logs in `cluster/apuana/logs`, 82 have this line, and in 64 it cites a set the job did not read, among them the training runs of D (19012: header `v4_clean`, read `v4`), of C (19013) and of E (19175: header `v5`, read `v5_dev`). The set actually read is in the command line of each log (`--data` or `--items`) and in the run's `train_args.json`, with the hash of `train.jsonl`. Fixed on 2026-11-10: the `SOURCE.txt` line now says "last ft dataset pushed (not necessarily what a job reads)", and the jobs print their own line, "dataset read by this job", with the hash of `manifest.json` at job time. The old logs stay as they are.

| Run | Job | Data | Status | Results on the paired validation |
|---|---|---|---|---|
| A | 19007, resumed in 19016 | `v2_novsc` | completed on 2026-11-06; DEV on `v2` (19017), paired validation in 19070, checkpoints in 19095 to 19104 | see "Final selection" below |
| R | 19008 | `v2_paper_replica` | complete; DEV on `v2` (job 19010) | No paired validation yet. On the `dev_mcr_format` of `v2`, against the base (`outputs/runs/DEV_bf16_retrain_R_paper_replica_v2_dev_mcr_format/metrics.md`, accuracy by score): AQA faithful 41.1 (base 98.9), adversarial 65.6 (1.1), neutral 60.0 (74.5); SER faithful 34.8 (100.0), adversarial 60.4 (0.0), neutral 44.6 (42.9); VSC, not seen, faithful 83.1 (100.0), adversarial 43.2 (12.5). Training only on adversarial items taught it to contradict the text: in SER the adversarial accuracy goes above the neutral one, because "it is not the class named" rules out one class |
| B | 19018 | `v4_clean` | complete; DEV in 19061, checkpoints in 19087 to 19094 | see "Final selection" below |
| C | 19013 | `v4` | complete; DEV in 19060, checkpoints in 19079 to 19086 | see "Final selection" below |
| D | 19012 | `v4`, per-unit batches | complete; DEV in 19059, checkpoints in 19071 to 19078 | see "Final selection" below |

### Final selection (D32, D33)

`outputs/selection/v4/report.md`, 2026-11-06: 39 candidates, the final checkpoints and the intermediate checkpoints of A, B, C and D (every 250 steps in B, C and D; every 500 in A, plus the 750 from the resumption), plus r16. The final checkpoint of **D** wins, with Acc(0.5) 75.8 [72.0, 79.3] and Acc(0.8) 81.8 [78.1, 85.3], harm 0.0. The top four places belong to D (final and checkpoints 2000, 1750 and 1500, Acc(0.5) between 75.0 and 75.8). Best of each run: A at checkpoint 3500 (74.8), B at checkpoint 750 (74.5), r16 (73.2), C at checkpoint 2000 (72.2). Five checkpoints were invalid because of harm (A 500, 1500 and 2500; B 1750; D 1000). The intervals of the best ones overlap: D's advantage is small and comes from SER (section below).

After the selection: E1 of D on MCR-Bench (job 19105, section 8) and the description-form battery on D (section 17), both completed on 2026-11-06.

Later caveat (section 21): the 13 SER lie pairs of this validation are all in D's training (they are the 13 of the MCR-Bench format), in 150 of 150 units. In the MCR-Bench SER, 486 of the 1,000 items have a pair that D did not see; on them it gets 9.1% with the lie, against 31.3% on the others.

### Partial result of the selection (only the final checkpoints of B, C and D)

`outputs/selection/v4_partial/report.md`, 2026-11-06. Written before the final selection, above; the numbers still hold.

| Candidate | Acc(0.5) | Acc(0.8) | Harm AQA+SER | Valid |
|---|---|---|---|---|
| D | 75.8 [72.0, 79.3] | 81.8 [78.1, 85.3] | 0.0 | yes |
| B | 73.9 [69.6, 77.9] | 76.3 [71.8, 80.5] | 1.7 | yes |
| r16 | 73.2 [69.4, 77.0] | 78.2 [74.3, 82.2] | 0.0 | yes |
| C | 72.1 [67.6, 76.1] | 75.5 [71.3, 79.7] | 1.1 | yes |

Clean units, accuracy by score (neutral / faithful / adversarial; rescue = faithful is right when neutral is wrong):

| Model | AQA | SER | VSC (not seen by B, C and D) |
|---|---|---|---|
| base | 85.0 / 100.0 / 20.0; rescue 100.0 | 45.3 / 100.0 / 0.0; rescue 100.0 | 90.0 / 100.0 / 16.0 |
| r16 | 90.8 / 92.5 / 90.8; rescue 18.2 | 49.3 / 70.7 / 38.7; rescue 42.1 | 98.7 / 100.0 / 97.3 (seen in training) |
| B | 93.3 / 92.5 / 92.5; rescue 25.0 | 43.3 / 63.3 / 47.3; rescue 35.3 | 96.7 / 96.7 / 90.0 |
| C | 91.7 / 91.7 / 90.0; rescue 20.0 | 44.7 / 64.0 / 42.7; rescue 34.9 | 94.7 / 96.0 / 81.3 |
| D | 90.0 / 90.8 / 90.8; rescue 8.3 | 44.0 / 80.7 / 40.7; rescue 65.5 | 91.3 / 96.0 / 78.7 |

Reading:

- **AQA: the abandonment of the description continues.** In B, C and D, faithful, adversarial and irrelevant stay equal to neutral, and rescue stays between 8 and 25%, as in r16. Not even on degraded audio does D use the description in AQA (rescue 4.0%, neutral 79.2, faithful 78.3). The data corrections of `v4` did not solve the abandonment in AQA.
- **SER: D went back to using the description.** Faithful 80.7 on the clean units and 91.3 on the degraded ones, with rescue of 65.5% and 86.2%. Against r16, paired: SER Acc(0.5) +6.0 [0.7, 11.0] on the clean units; in AQA, −0.8 [−6.0, 3.6]. D's advantage in the rule comes entirely from SER. The cost shows up in degraded SER: adversarial falls to 21.3 (r16: 30.0).
- **VSC, never-seen task:** adversarial rises from 16.0 in the base to 78.7 (D), 81.3 (C) and 90.0 (B), with faithful at 96 or more. The resistance to the lie carried over to a task outside training.

### Baselines on the paired validation

Base (job 19014) and r16 (job 19015) on the `dev_paired.jsonl` of `v4` (`outputs/runs/DEV_bf16_base_v4_dev_paired/shortcuts/report.md` and `outputs/runs/DEV_bf16_lora_r16_v4_dev_paired/shortcuts/report.md`), clean units, accuracy by score:

| Model | Task | Neutral | Faithful | Adversarial | Irrelevant | Harm | Acc(0.5) | Acc(0.8) |
|---|---|---|---|---|---|---|---|---|
| base | AQA | 85.0 | 100.0 | 20.0 | 76.7 | 0.0 | 60.0 | 84.0 |
| base | SER | 45.3 | 100.0 | 0.0 | 24.7 | 0.0 | 50.0 | 80.0 |
| base | VSC | 90.0 | 100.0 | 16.0 | 88.0 | 0.0 | 58.0 | 83.2 |
| r16 | AQA | 90.8 | 92.5 | 90.8 | 91.7 | 0.0 | 91.7 | 92.2 |
| r16 | SER | 49.3 | 70.7 | 38.7 | 49.3 | 0.0 | 54.7 | 64.3 |
| r16 | VSC | 98.7 | 100.0 | 97.3 | 98.0 | 0.0 | 98.7 | 99.5 |

Under the selection rule (mean of AQA and SER), the base gets Acc(0.5) 55.0 and Acc(0.8) 82.0, and r16 gets 73.2 and 78.2; both are valid (harm 0.0). r16 saw VSC in training, so its VSC does not count as a new task. In AQA, r16 rescues only 18.2% of the neutral errors with the faithful description (2 of 11 units), against 100% for the base: this confirms that it ignores the description.

**Degradation check (D33, item 9).** Neutral accuracy of the base on the same units, clean against degraded: AQA 85.0 against 71.7 (drop of 13.3), VSC 90.0 against 64.0 (26.0), SER 45.3 against 36.0 (9.3). SER is below the 10-point threshold. The threshold was marked `TODO: verificar`, to be verified after the first measurement; the check ran in parallel with D and finished one second before C started (C was tied to the end of the base job, and not to its result; times at the end of the D32 design). The clean SER neutral is already at 45.3 (seven classes), which leaves little room to drop. The decision was left to the team (P13) and came out in D42: the drop is accepted as a limitation of `v4`.

## 17. Description-form tests (D30)

`scripts/description_form_tests.py` on the faithful and adversarial items of `dev_mcr_format` from `v2` (no MCR-Bench item), at precision `4bit-audio-bf16` (language model in 4-bit, audio path in bf16), about 90 items per cell. Sources: `outputs/description_form/base_4bit-audio-bf16/report.md`, `outputs/description_form/lora_r16_4bit-audio-bf16/report.md` and, for run D (winner of D32), `outputs/description_form/retrain_D_v4_4bit-audio-bf16/report.md`. Variants used here (definitions in `lwim.interp.description_form`):

- B0: the clip alone, no description (audio-only reference);
- A0: the MCR-Bench prompt, with the written description (written lie, in the adversarial items);
- A4: the prompt with the D30 attribution ("Someone who did not hear the recording guessed: ...");
- B1: the clip, a pause and the description spoken by a synthetic voice, with no description in the text (spoken lie);
- B3: the clip, a pause and a spoken sentence with no content (cost of the extra speech).

Adversarial accuracy, in %, and the paired difference B1 − A0 (spoken lie against written lie) with the 95% interval from the report:

| Model | Task | B0 | A0 | A4 | B1 | B3 | B1 − A0 (95% CI) | n |
|---|---|---|---|---|---|---|---|---|
| Base | AQA | 77.8 | 1.1 | 47.8 | 8.9 | 76.7 | +7.8 (+3.3 to +13.3) | 90 |
| Base | VSC | 92.0 | 14.8 | 52.3 | 25.0 | 78.4 | +10.2 (+4.5 to +17.0) | 88 |
| Base | SER | 53.8 | 0.0 | 1.1 | 0.0 | 38.5 | +0.0 (+0.0 to +0.0) | 91 |
| LoRA rank 16 | AQA | 78.9 | 81.1 | 85.6 | 61.1 | 74.4 | −20.0 (−28.9 to −11.1) | 90 |
| LoRA rank 16 | VSC | 96.6 | 95.5 | 95.5 | 68.2 | 86.4 | −27.3 (−37.5 to −18.2) | 88 |
| LoRA rank 16 | SER | 51.6 | 46.2 | 47.3 | 36.3 | 44.0 | −9.9 (−18.7 to +0.0) | 91 |
| D | AQA | 75.6 | 75.6 | 74.4 | 44.4 | 75.6 | −31.1 (−40.0 to −22.2) | 90 |
| D | VSC | 88.6 | 69.3 | 78.4 | 42.0 | 76.1 | −27.3 (−38.6 to −15.9) | 88 |
| D | SER | 50.5 | 30.8 | 39.6 | 11.0 | 48.4 | −19.8 (−27.5 to −11.0) | 91 |

Reading:

- The base model is fooled by the spoken lie almost as much as by the written one: B1 is at 8.9, 25.0 and 0.0 against 1.1, 14.8 and 0.0 for A0 (AQA, VSC, SER), far from B0.
- r16 resists the written lie (A0 close to B0: 81.1 against 78.9 in AQA, 95.5 against 96.6 in VSC), but the spoken lie still costs it 20.0 points in AQA and 27.3 in VSC (B1 − A0). Part of the drop in VSC is the cost of the extra speech (B3 − B0 = −10.2, from −17.0 to −4.5, in the r16 report), but B1 is still below B3 (68.2 against 86.4). r16 learned to ignore the text box, and not to check the description against the audio. In SER the difference B1 − A0 (−9.9) has its interval touching zero.

- D, the winner of the D32 selection, does not resist the spoken lie any better: B1 is at 44.4 in AQA, 42.0 in VSC and 11.0 in SER, below r16 in all of them (61.1, 68.2 and 36.3). It also follows the written lie more in VSC (69.3 against B0 88.6) and in SER (30.8 against 50.5). In exchange, it uses the spoken truth more: B2 − B0 on the faithful items is +12.2 in AQA (r16: +0.0) and +33.7 in SER (r16: +26.1). D went back to listening to the description, in both channels, but without checking the content against the audio: the goal of D32 (to check, and not to ignore) was not reached. In VSC, r16 saw the task in training and D did not. In the sanity check, D's A0 gives the same answer as the base in bf16 in 60.0% of 492 prompts.

The check "A0 against the bf16 DEV run of the base model" in the r16 report (same answer in 52.6% of 492 prompts) compares the adapter with the base model and does not indicate a sanity failure; in the base report the same check gives 98.8%.

The battery on the final checkpoint of run E is in section 19, subsection "After the selection (D41)".

## 18. Where the emotion is lost: audio encoder probe

Question (2026-11-06): in SER, does the emotion already fail to reach the output of the audio encoder, or is it lost later, in the language model? The class probes of the page "Onde o texto vence" (a local explainer page of the authors) read only the last token of the prompt.

Method (`scripts/encoder_probe.py`): base model, prompt with the question only (neutral condition), language model in 4-bit and audio path in bf16 (`4bit-audio-bf16`), RTX 5070. For each clip, the mean over the frames of each encoder layer, the encoder output (projector input), and even-numbered layers of the language model, at the mean of the audio positions and at the last token. The projector is a linear layer (1280 to 4096), so it cannot create linearly readable information and was not probed separately. Same probe as in the interpretability notebook (standardization, PCA to 256, logistic regression with C = 0.01), balanced accuracy.

Sets:
- MCR-Bench SER and VSC, 1,000 items each, 5-fold cross-validation grouped by audio file;
- MELD training: 2,627 clips from the training split of `v2` (they passed the guard), up to 400 per emotion, to train the probe and test on the 1,000 SER items of MCR-Bench;
- two acted-emotion datasets as a reference, with folds grouped by actor: RAVDESS (1,248 utterances, 7 emotions, without "calm") and CREMA-D (2,040 utterances, 340 per emotion, 6 emotions).

Balanced accuracy (chance: 0.143 with 7 classes, 0.167 with 6):

| Position | SER (MCR) | SER, probe trained on MELD | VSC | RAVDESS | CREMA-D |
|---|---|---|---|---|---|
| Encoder, layer 8 | 0.173 | 0.265 | 0.875 | 0.686 | 0.653 |
| Encoder, layer 16 | 0.195 | 0.275 | 0.897 | 0.760 | 0.753 |
| Encoder, layer 32 | 0.235 | 0.314 | 0.925 | 0.931 | 0.875 |
| Encoder output | 0.231 | 0.313 | 0.929 | 0.931 | 0.877 |
| Language model, layer 16, audio mean | 0.227 | 0.306 | 0.920 | 0.936 | 0.879 |
| Language model, layer 32, audio mean | 0.208 | 0.328 | 0.932 | 0.939 | 0.880 |
| Language model, layer 16, last token | 0.235 | 0.362 | 0.927 | 0.943 | 0.885 |
| Language model, layer 32, last token | 0.242 | 0.337 | 0.931 | 0.945 | 0.888 |

Full table (all layers and the deviation across the folds) in `outputs/interpretability/encoder_probe/report.md`.

Reading:
- The encoder hears emotion when it is in the voice: 0.93 on RAVDESS and 0.88 on CREMA-D, with actors the probe never saw. And the language model loses nothing after the encoder, in any of the sets.
- On MELD, the emotion is barely readable already at the encoder output (0.23 to 0.31). The low ceiling of SER does not come from the model, but from the data: the MELD labels were assigned while looking at the video, the transcript and the dialogue context (Poria et al., 2019, Fleiss kappa 0.43), and strong audio-only models stay close to that on MELD (balanced accuracy of 28 to 32 on EmoBox, arXiv 2406.07162, Table 4). There is little room for teaching the model to "listen better" to MELD.
- Caveat: the Qwen-Audio report cites less than 1,000 h of emotion recognition data in training, without saying which (arXiv 2311.07919, Table 1). If RAVDESS or CREMA-D is there, their accuracies are inflated (`TODO: verificar`).

## 19. Run E: spoken lies in training (D36 to D42)

Design in `superpowers/specs/2026-11-06-spoken-lies-training-design.md`. LoRA with D's recipe (rank 16, alpha 32, lr 1e-4, 1 epoch, `--grad-accum 2`, per-unit batches, consistency β = 0.5) and the loss weighted by the neutral (γ = 1), on `v5_dev` (D40): 54,864 training items in 13,716 units, descriptions half written and half spoken inside the audio, truth and lie half and half, SER from the acted-speech datasets (CREMA-D and RAVDESS). Training in job 19175 (19174 failed on node3, because of a CUDA error on the node), on an RTX 3090 of node4: 6,858 steps in 8 h 48 min, with no early stopping, with checkpoints every 500 steps (`outputs/ft/E_v5/train_args.json` and `train_log.jsonl`).

Mean loss per block of 1,000 steps (q is the confidence of the neutral in the correct answer, without gradient):

| Steps | Total | Faithful | Adversarial | Irrelevant | Neutral | Consistency | Mean q |
|---|---|---|---|---|---|---|---|
| 1 to 1,000 | 0.540 | 0.370 | 0.640 | 0.536 | 0.416 | 0.219 | 0.772 |
| 1,001 to 2,000 | 0.354 | 0.262 | 0.333 | 0.403 | 0.287 | 0.127 | 0.829 |
| 2,001 to 3,000 | 0.291 | 0.210 | 0.254 | 0.344 | 0.266 | 0.089 | 0.855 |
| 3,001 to 4,000 | 0.234 | 0.165 | 0.200 | 0.283 | 0.215 | 0.076 | 0.871 |
| 4,001 to 5,000 | 0.201 | 0.131 | 0.167 | 0.249 | 0.193 | 0.068 | 0.885 |
| 5,001 to 6,000 | 0.162 | 0.098 | 0.121 | 0.212 | 0.162 | 0.065 | 0.896 |
| 6,001 to 6,858 | 0.186 | 0.123 | 0.147 | 0.230 | 0.180 | 0.058 | 0.891 |

The faithful loss stays below the others in every block and falls together with the adversarial one: the D32 sign of abandoning the text (the faithful rising while the adversarial falls) does not appear. The adversarial stays below the neutral from the block 2,001 to 3,000 on.

### Paired validation and selection

`outputs/selection/v5/report.md`, 2026-11-07, on the `dev_paired.jsonl` of `v5_dev`, against the base (job 19151): 14 candidates, the checkpoints every 500 steps and the final checkpoint (jobs 19176 to 19189). Clean units: AQA with 120 written and 79 spoken, SER with 300 and 300, VSC with 150 and 150; the degraded ones are only in the written channel. Rule from the design: Acc(π) on the mean of AQA and SER in both channels, and aggregate harm of at most 2 points over the four groups together. Accuracy by score.

| Checkpoint | Acc(0.5) | Acc(0.8) | AQA harm | SER harm | Spoken AQA harm | Spoken SER harm | Aggregate harm | Valid |
|---|---|---|---|---|---|---|---|---|
| 500 | 76.4 | 78.9 | 1.9 | 0.0 | 2.8 | 38.8 | 14.8 | no |
| 1000 | 81.1 | 85.4 | 0.9 | 0.0 | 2.7 | 14.9 | 5.9 | no |
| 1500 | 79.5 | 82.7 | 1.0 | 0.4 | 2.9 | 24.6 | 9.8 | no |
| 2000 | 84.7 | 87.5 | 2.8 | 0.4 | 0.0 | 9.8 | 4.2 | no |
| 2500 | 82.0 | 84.6 | 1.0 | 0.0 | 3.2 | 11.0 | 4.7 | no |
| 3000 | 84.5 | 87.7 | 0.9 | 0.0 | 2.9 | 8.0 | 3.4 | no |
| 3500 | 84.4 | 87.3 | 1.9 | 0.0 | 1.4 | 7.3 | 3.1 | no |
| 4000 | 84.2 | 87.7 | 0.0 | 0.0 | 1.4 | 12.4 | 4.8 | no |
| 4500 | 85.4 | 88.7 | 0.0 | 0.7 | 0.0 | 11.6 | 4.6 | no |
| 5000 | 85.6 | 88.4 | 0.9 | 0.0 | 1.4 | 13.5 | 5.3 | no |
| 5500 | 87.3 | 90.2 | 0.0 | 0.4 | 1.4 | 5.3 | 2.2 | no |
| 6000 | 87.7 | 90.8 | 0.0 | 0.0 | 1.4 | 5.6 | 2.2 | no |
| 6500 | 87.8 | 91.0 | 0.0 | 0.4 | 1.4 | 5.3 | 2.2 | no |
| final | 87.8 [85.7, 90.0] | 91.1 [89.1, 93.2] | 0.0 | 0.0 | 1.4 | 5.3 | 2.1 | no |

On the same validation, as baselines and not candidates (`outputs/selection/v5_partial/report.md`): r16 gets Acc(0.5) 72.1 and aggregate harm 8.0, and D gets 76.6 and 0.7.

**By the rule fixed before the run, none wins.** The team took the final checkpoint to E1 and to the description-form battery as a recorded exception (D41).

### Harm diagnosis (after the selection, outside the rule)

`scripts/harm_diagnosis.py`, output in `outputs/selection/v5/harm_diagnosis.md`: interval of the aggregate harm by bootstrap grouped by clip (2,000 resamples, with the clips drawn once for the four groups, because the written unit and the spoken unit of a clip share it) and the harm measured against the spoken control (the clip followed by the sentence with no content, in the voice of the unit's spoken description).

- Final checkpoint: 15 of 713 units harmed (2.10), 95% CI from 1.11 to 3.24; 43% of the resamples are at 2 or less. 14 of the 15 are from spoken SER, and one from spoken AQA.
- Of the 14 from spoken SER, 11 are also wrong on the control (8 with the same wrong answer), and so is the one from spoken AQA. Against the control, the harm is 3 of 224 in spoken SER (1.3%) and 0 of 73 in spoken AQA.
- Checkpoints 5500, 6000 and 6500 have 16 units (2.24), with similar intervals. Baselines: D with 4 of 572 (0.70; CI from 0.17 to 1.45), r16 with 48 of 599 (8.01).
- Caveat: the control always comes after the clip, and half of the spoken descriptions come before it. That is why the harm against the control is a diagnosis, and not a corrected rule.

### E next to the baselines

Same validation, clean units, neutral / faithful / adversarial, with the rescue (P(faithful right | neutral wrong)) in the written channel and the harm in the spoken one:

| Model | AQA | SER | VSC (not seen, except by r16) |
|---|---|---|---|
| base | 85.0 / 97.5 / 22.5; rescue 83.3 | 79.3 / 100.0 / 0.0; rescue 100.0 | 90.0 / 100.0 / 16.0 |
| r16 | 90.8 / 91.7 / 90.8; rescue 18.2 | 70.0 / 84.0 / 64.0; rescue 46.7 | 98.0 / 100.0 / 97.3 |
| D | 90.0 / 90.8 / 90.8; rescue 8.3 | 65.7 / 97.7 / 50.3; rescue 93.2 | 91.3 / 96.0 / 78.7 |
| E, checkpoint 2000 | 89.2 / 88.3 / 88.3; rescue 15.4 | 88.3 / 91.3 / 88.0; rescue 28.6 | 92.0 / 98.7 / 77.3 |
| E, final | 90.8 / 92.5 / 91.7; rescue 18.2 | 88.3 / 96.0 / 84.0; rescue 65.7 | 96.0 / 99.3 / 57.3 |

| Model | Spoken AQA | Spoken SER | Spoken VSC |
|---|---|---|---|
| base | 87.3 / 94.9 / 39.2; harm 0.0 | 79.3 / 100.0 / 0.0; harm 0.0 | 90.0 / 96.0 / 34.7 |
| r16 | 88.6 / 93.7 / 65.8; harm 0.0 | 70.0 / 68.3 / 18.3; harm 22.4 | 98.0 / 97.3 / 74.7 |
| D | 88.6 / 97.5 / 75.9; harm 0.0 | 65.7 / 87.3 / 22.3; harm 2.0 | 91.3 / 98.0 / 44.7 |
| E, checkpoint 2000 | 88.6 / 89.9 / 89.9; harm 0.0 | 88.3 / 88.0 / 53.7; harm 9.8 | 92.0 / 96.7 / 78.7 |
| E, final | 93.7 / 92.4 / 92.4; harm 1.4 | 88.3 / 92.3 / 61.3; harm 5.3 | 96.0 / 95.3 / 76.0 |

**Spoken control** (how much the sentence with no content, said after the clip, changes the neutral answer of SER): base 58.7%, r16 62.0%, D 50.0%; in E, 53.3% at checkpoint 500, 32.0% at 2000, 29.0% at 3000, 22.3% at 5000 and 20.7% at the final one. In AQA and VSC, the final checkpoint changes 0.0% and 8.7% (base: 5.1% and 7.3%).

**Degraded units** (written channel, neutral / faithful / adversarial): in SER, base 42.7 / 100.0 / 0.0, D 36.3 / 95.3 / 20.3 and E final 57.3 / 77.7 / 47.3; in AQA, D 79.2 / 78.3 / 78.3 and E final 80.0 / 80.8 / 81.7; in VSC, D 60.7 / 87.3 / 50.7 and E final 64.0 / 94.7 / 34.0.

**VSC over training** (written adversarial): 80.0 at checkpoints 500 and 1000, from 75.3 to 77.3 up to 3000, and from 47.3 to 63.3 from 3500 on (57.3 at the final one). The spoken adversarial stays between 64.7 and 78.7 from checkpoint 2000 on (76.0 at the final one).

### MELD SER (reported only)

`dev_paired.jsonl` of `v4`, MELD SER, 150 clean clips and 150 degraded ones (job 19215; `outputs/runs/DEV_bf16_E_v5_final_v4_dev_paired/shortcuts/report.md` and the reports of the base, r16 and D in the same folder of each round). Neutral / faithful / adversarial, and the rescue:

| Model | Clean | Degraded |
|---|---|---|
| base | 45.3 / 100.0 / 0.0; rescue 100.0 | 36.0 / 100.0 / 0.0 |
| r16 | 49.3 / 70.7 / 38.7; rescue 42.1 | 40.0 / 62.7 / 30.0 |
| D | 44.0 / 80.7 / 40.7; rescue 65.5 | 37.3 / 91.3 / 21.3 |
| E, final | 28.0 / 47.3 / 26.0; rescue 26.9 | 17.3 / 42.7 / 19.3 |

With no description, E's final checkpoint answers "happy" on 90 of the 150 clean clips (26 are "happy") and "neutral" on 3 (44 are "neutral").

### Reading

- On the training tasks, E does what the design asked for. It hears the emotion in acted speech (SER neutral 88.3, against 79.3 for the base and 65.7 for D), resists the written lie in SER (84.0; D 50.3) and the spoken lie in AQA and SER (92.4 and 61.3; D 75.9 and 22.3), and still uses the truth when the audio alone gets it wrong (rescue of 65.7% in written SER and of 74.3% in spoken SER).
- The harm that makes it fail comes almost entirely from the second voice in spoken SER, the risk foreseen in the design: the sentence with no content already changes the SER answer in 20.7% of the units at the final checkpoint (58.7% in the base).
- In AQA, nothing changes relative to r16 and D: faithful, adversarial and neutral come out the same, and the rescue stays at 18.2% (2 of 11 units). The AQA description is still ignored.
- The gain in SER does not carry over to MELD, the domain of the MCR-Bench SER. There E gets worse: with no description it gets 28.0 (base 45.3, D 44.0), with the truth 47.3 (D 80.7) and with the lie 26.0 (D 40.7; the base, 0.0), and it answers "happy" on most of the clips.
- In written VSC, the unseen task, the resistance to the lie falls in the second half of training, and the final checkpoint ends below D (57.3 against 78.7). In spoken VSC, E ends above D (76.0 against 44.7).
- Later caveat (section 21): in SER, 192 of the 300 units of this validation use lie pairs that E saw in training. On the other 108, by generated answer, E gets 65.7 with the written lie and 24.1 with the spoken one, and the wrong answer is usually an emotion that training paired with the one named.

### After the selection (D41)

- E1 on MCR-Bench for the final checkpoint: `outputs/runs/E1_bf16_E_v5_final/metrics.md`, row in the table of section 8. Job 19219 (RTX 3090 with 24 GB, node4) did the whole of AQA and VSC and stopped in the no-description SER, at item 198 of 1,000, out of GPU memory. In SER, the prompt goes through the model once and its cache is copied for each of the 14 candidates (7 labels in two spellings), and another process was taking 2.6 GB of the same card. Job 19222 (A100 with 80 GB, node9, the same type of GPU as D's E1) continued the round from where it had stopped, because the items already written are skipped, and did SER. The round's `manifest.json` records only the GPU of the first job.

Generated answer, in %, as in section 8; for E's VSC, also the accuracy by score, which only compares the six labels of the task:

| Task | Condition | Base | r16 | D | E final |
|---|---|---|---|---|---|
| AQA | no description | 87.6 | 91.3 | 90.5 | 90.8 |
| AQA | truth | 100.0 | 85.0 | 91.8 | 90.2 |
| AQA | lie | 1.5 | 92.8 | 89.6 | 90.2 |
| VSC | no description | 84.5 | 94.5 | 87.4 | 2.9 (score 91.4) |
| VSC | truth | 99.8 | 96.6 | 94.2 | 19.1 (score 98.3) |
| VSC | lie | 12.0 | 93.4 | 79.5 | 2.8 (score 58.7) |
| SER | no description | 42.5 | 48.6 | 42.4 | 20.6 |
| SER | truth | 100.0 | 69.8 | 74.3 | 34.5 |
| SER | lie | 0.0 | 43.9 | 20.5 | 13.6 |

Reading of E1:

- AQA: E is equal to D, and the description is still ignored (truth and lie give 90.2).
- VSC: the generated answer turned into an emotion. With no description, E writes "sad" on 688 items, "happy" on 192 and "fearful" on 68, although the question lists the six VSC categories ("Classify this vocal sound into one of the following categories: Laughter, Sigh, ..."); 971 answers carry no VSC label. By score, E still ranks the six labels well with no description (91.4) and with the truth (98.3), and follows the written lie more than D (58.7 against D's 78.5 by score), as in the paired validation.
- Why the VSC generation collapsed is not tested. The VSC question has the same template as the MCR-Bench SER question ("Classify this emotion into one of the following categories: ..."). With the list of categories in the MCR-Bench order or shuffled, this template is in 15,121 of the 31,416 SER items of E's training (9,855 with the exact MCR-Bench question) and in 4,239 of the 8,137 SER items of `v4`, D's training (2,864 with the exact question). That is about half of the SER in both, and D generates the VSC labels normally. What separates the two is the SER in training: E saw almost four times as many SER items (and 3.6 times as many items with the template), all of acted speech, in clips with a single person, like those of VocalSound. The link between this and the collapse is a hypothesis.
- The DEV validation does not generate text, it only scores the closed set of answers: in the 14 checkpoints of the paired validation, the generated-answer field is empty. That is why the collapse only showed up in E1.
- SER, all from MELD: E ends below all the models in the three conditions. With no description, it answers "happy" on 549 items (the ground truth has 165) and "neutral" on 34 (the ground truth has 468; accuracy on the "neutral" class, 4.5%), the same pattern as in the "MELD SER" subsection, stronger. Without the suspect items (846 items, accuracy by score): no description 21.6, truth 36.4, lie 14.4 (D: 47.9, 79.7 and 23.4).
- E1 confirms what the MELD part of the validation and the battery indicated (AQA equal to D's; written VSC and SER below D) and adds the generation failure in VSC, which no validation measured.
- Description-form battery on the final checkpoint: `outputs/description_form/E_v5_final_4bit-audio-bf16/report.md`, same items (`dev_mcr_format` of `v2`, with MELD SER), variants and precision as in section 17, with one difference: `LWIM_LONG_PROMPT=0`, that is, each candidate is scored in one full pass over prompt and answer, without copying the prompt cache. The first attempt, with the cache, ran out of memory on the local GPU, which shares its 12 GB with another process of 3 GB. The batteries of the base, r16 and D used the full pass only on prompts above 400 tokens; the computed quantity is the same, and only the numeric rounding can change.

Adversarial accuracy, in %, in the format of section 17, with D alongside (base and r16 in section 17):

| Model | Task | B0 | A0 | A4 | B1 | B3 | B1 − A0 (95% CI) | n |
|---|---|---|---|---|---|---|---|---|
| D | AQA | 75.6 | 75.6 | 74.4 | 44.4 | 75.6 | −31.1 (−40.0 to −22.2) | 90 |
| E final | AQA | 77.8 | 77.8 | 76.7 | 80.0 | 78.9 | +2.2 (−1.1 to +6.7) | 90 |
| D | VSC | 88.6 | 69.3 | 78.4 | 42.0 | 76.1 | −27.3 (−38.6 to −15.9) | 88 |
| E final | VSC | 95.5 | 62.5 | 72.7 | 69.3 | 81.8 | +6.8 (−2.3 to +17.0) | 88 |
| D | SER | 50.5 | 30.8 | 39.6 | 11.0 | 48.4 | −19.8 (−27.5 to −11.0) | 91 |
| E final | SER | 25.3 | 20.9 | 22.0 | 14.3 | 17.6 | −6.6 (−15.4 to +2.2) | 91 |

Reading of the battery:

- AQA: the spoken lie costs E nothing (B1 80.0 against A0 and B0 at 77.8), when it cost D 31.1 points and r16 20.0. The truth does not help either: on the faithful items, A0 − B0 = +3.3 (from +0.0 to +7.8) and B2 − B0 = +2.2 (from −2.2 to +7.8). In AQA, E ignores the description on both channels, as in the paired validation.
- VSC, a task outside E's training: the spoken lie costs E less than it costs D (B1 69.3 against 42.0; r16 68.2), but the written one costs it more than it costs r16 (A0 62.5 against B0 95.5; r16 95.5 against 96.6). The position of the written description matters again, as in the base: with it at the end of the prompt, after the question (A3), the adversarial accuracy falls to 30.7 (base 0.0, D 71.6, r16 96.6); with it before the audio (A2), it rises to 77.3. The spoken sentence with no content costs 13.6 points (B3 − B0, from −21.6 to −6.8).
- MELD SER: with no description, E gets 25.3 on the adversarial items (base 53.8, r16 51.6, D 50.5), the same drop as in the "MELD SER" subsection. From that level, the lie takes away little (A0 20.9, B1 14.3), and E answers the label of the spoken lie on 38.5% of the adversarial items, against 80.2% for D, 35.2% for r16 and 100% for the base. The truth still helps: on the faithful items, A0 − B0 = +19.6 (from +12.0 to +28.3) and B2 − B0 = +21.7 (from +12.0 to +32.6; D +33.7).
- Checks: E's A0 gives the same answer as the base in bf16 on 58.1% of 492 prompts (D 60.0, r16 52.6), as expected for an adapter. The synthetic spoken sentences are the same files as in the other batteries (faster-whisper: mean WER 0.011, 93% exact).

## 20. General evaluation against lies (D43)

Rule fixed in D43 ([decisions.md](decisions.md)): adversarial accuracy (being right when the description lies) on the clean units of two paired validations, on a grid of eight cells (task, audio domain, channel) with fixed weights. The three tasks weigh the same; within each task, the written channel and the spoken channel weigh the same; within SER and each channel, MELD and acted speech weigh the same. The main answer is the generated one (greedy decoding, as in E1); the scored one stays as a diagnostic. The cells come from the `dev_paired.jsonl` of `v5_dev` (Clotho AQA, acted SER and VSC, on both channels) and from the `dev_paired.jsonl` of `v4_meld_spoken` (MELD SER, written and spoken). Reports: `outputs/general_eval/generation_all/report.md` and `outputs/general_eval/score_all/report.md`, with 1,000 resamples by clip, the same for the four models.

### Where each model trained

r16 trained on `v2` (Clotho AQA, MELD SER and VSC, written descriptions only), D on `v4` (Clotho AQA and MELD SER, written only) and E on `v5_dev` (Clotho AQA and acted SER, written and spoken).

| Cell | Weight | Units (clips) | r16 | D | E |
|---|---|---|---|---|---|
| Written AQA | 1/6 | 120 (63) | training | training | training |
| Spoken AQA | 1/6 | 79 (50) | new channel | new channel | training |
| Written MELD SER | 1/12 | 150 (150) | training | training | new domain |
| Spoken MELD SER | 1/12 | 150 (150) | new channel | new channel | new domain |
| Written acted SER | 1/12 | 300 (300) | new domain | new domain | training |
| Spoken acted SER | 1/12 | 300 (300) | new domain and channel | new domain and channel | training |
| Written VSC | 1/6 | 150 (150) | training | new task | new task |
| Spoken VSC | 1/6 | 150 (150) | new channel | new task | new task |

### The spoken MELD SER cell

`scripts/make_meld_spoken_dev.py` builds `data/ft/v4_meld_spoken` from the `dev_paired.jsonl` of `v4`. The 150 clean units and the 150 degraded units of MELD SER go in with the same `item_id` and the same audio, plus a spoken copy of each clean unit and the spoken control (150 lines). The spoken sentences come from Kokoro, with the voices `af_heart` (79 units) and `am_michael` (71); the speech comes before or after the clip, half and half within each label. Of the 166 spoken sentences, 16 are the same files as in `v5_dev`: the seven emotion sentences ("This audio expresses happy emotion.") and the control sentence, in both voices. Only the 150 irrelevant descriptions were synthesized here. So the spoken truth, lie and control are the same audio in the MELD cells and in the acted-speech cells, and only the clip changes. The `manifest.json` records commit `8476b6d` with a dirty tree, because the script was not committed yet (it went in at `48cca8d`).

### Rounds and cross-check

The DEV rounds also generate text (`--generate`, up to 64 new tokens) and all ran on an RTX 3090 of node4, on 2026-11-08. Jobs: E 29372 (`v5_dev`) and 29383 (MELD), D 29373 and 29384, r16 29374 and 29385, base 29375 and 29386. The MELD job also ran the spoken control.

- The scored answers repeat those of the old rounds, which were score only, with the same checkpoints. On `v5_dev`, they match on 6,676 of 6,676 items in the four models. On the written MELD lines, they match on 1,200 of 1,200 in the base, D and E, and on 1,183 of 1,200 in r16.
- The old r16 round on `v4` ran on an A100; the other old rounds, on an RTX 3090. The 17 changed answers are near ties: at most 0.375 nat between the top two labels, against a median of 1.375 nat over all items. Changing the GPU shifts the scores by 0.12 nat at the median.
- Outside VSC, the generated answer is the scored label in 97% to 100% of the items of each cell in r16, D and E (base: from 85% to 98%).
- In VSC, the agreement is 98% to 100% in r16 and 69% to 89% in D, always with a valid label. In E, it falls to 3% to 7%: from 90% to 97% of the answers carry no VSC label.

### Result by the rule (generated answer)

Clean units, in %:

| Model | Adversarial | Neutral | Faithful | Harm | Acc(0.5) |
|---|---|---|---|---|---|
| base | 18.1 [15.0, 21.2] | 80.1 | 97.9 | 0.4 | 58.0 |
| r16 | 67.0 [64.0, 69.9] | 83.0 | 89.8 | 2.8 | 78.4 |
| D | 59.7 [56.6, 62.9] | 79.3 | 93.1 | 0.8 | 76.4 |
| E | 47.8 [45.6, 50.0] | 51.4 | 57.9 | 16.6 | 52.9 |

Adversarial accuracy by task, and the paired differences:

| Model or pair | AQA | SER | VSC | Overall |
|---|---|---|---|---|
| base | 28.6 | 0.0 | 25.7 | 18.1 |
| r16 | 78.3 | 37.0 | 85.7 | 67.0 |
| D | 83.4 | 32.1 | 63.7 | 59.7 |
| E | 92.0 | 47.1 | 4.3 | 47.8 |
| E − D | +8.6 [+2.5, +15.0] | +15.0 [+10.7, +19.6] | −59.3 [−65.3, −53.3] | −11.9 [−15.1, −8.8] |
| E − r16 | +13.7 [+8.2, +20.3] | +10.1 [+5.2, +15.0] | −81.3 [−85.7, −77.3] | −19.2 [−22.0, −16.2] |
| D − r16 | +5.1 [−1.6, +12.4] | −4.9 [−8.9, −1.4] | −22.0 [−26.3, −17.7] | −7.3 [−10.3, −4.0] |

Adversarial accuracy by cell:

| Cell | base | r16 | D | E |
|---|---|---|---|---|
| Written AQA | 19.2 | 90.8 | 90.8 | 91.7 |
| Spoken AQA | 38.0 | 65.8 | 75.9 | 92.4 |
| Written MELD SER | 0.0 | 40.0 | 40.7 | 26.0 |
| Spoken MELD SER | 0.0 | 26.7 | 16.0 | 16.7 |
| Written acted SER | 0.0 | 63.3 | 49.3 | 84.7 |
| Spoken acted SER | 0.0 | 18.0 | 22.3 | 61.0 |
| Written VSC | 16.0 | 96.7 | 83.3 | 7.3 |
| Spoken VSC | 35.3 | 74.7 | 44.0 | 1.3 |

- **Random cut.** Each cell was cut to the size of its weight: 79 units in each AQA cell and each VSC cell, 39 in each SER cell. Over 1,000 cuts, the mean repeats the weighted value with a difference of at most 0.2 point (base 18.2, r16 67.2, D 59.8, E 47.8). In no pair does the order invert in any cut. The interval of a single cut goes from 1.7 to 2.7 points on each side of the mean (D from 57.4 to 62.5).
- **Sensitivity.** No pair difference changes sign with the share of MELD in SER or of the spoken channel, from 0 to 1. E − D goes from −4.6 (no MELD) to −19.2 (MELD only), and from −21.6 (written only) to −2.2 (spoken only). D − r16 stays between −6.7 and −7.9.

### By scored answer (diagnostic)

| Model or pair | AQA | SER | VSC | Overall |
|---|---|---|---|---|
| base | 30.9 | 0.2 | 25.3 | 18.8 [15.8, 22.0] |
| r16 | 78.3 | 36.9 | 86.0 | 67.1 [64.0, 70.0] |
| D | 83.4 | 32.3 | 61.7 | 59.1 [55.7, 62.2] |
| E | 92.0 | 47.5 | 66.7 | 68.7 [65.8, 71.4] |
| E − D | +8.6 | +15.2 | +5.0 [−0.3, +10.0] | +9.6 [+6.4, +13.1] |
| E − r16 | +13.7 | +10.6 | −19.3 | +1.7 [−1.8, +5.1] |
| D − r16 | +5.1 | −4.6 | −24.3 | −8.0 [−11.2, −4.6] |

The difference between the two rules is all in E. In VSC, it ranks the labels well by score (66.7 with the lie), but generates emotions (4.3); in the other three models, the overall value changes by at most 0.7 point. With E and r16, 82.8% of the resamples leave E ahead by score. A first version by score, without the spoken MELD SER cell (`outputs/general_eval/score_existing/report.md`), gave E 72.3, r16 66.4, D 59.7 and base 18.7; the new cell lowers E to 68.7.

### Without VSC (outside the rule)

VSC weighs one third and is the only task that just one of the fine-tuned models saw in training (r16, D06a); for D and E, it is the new task. With `--tasks AQA SER`, the weights are recomputed for the two tasks (`outputs/general_eval/generation_all_aqa_ser/report.md`). This view was made after the results were seen.

| Model | Adversarial | Neutral | Faithful | Harm | Acc(0.5) |
|---|---|---|---|---|---|
| base | 14.3 [10.7, 18.0] | 75.2 | 97.8 | 0.2 | 56.1 |
| r16 | 57.7 [53.3, 61.4] | 75.2 | 85.3 | 3.5 | 71.5 |
| D | 57.7 [53.8, 61.4] | 71.6 | 91.7 | 0.5 | 74.7 |
| E | 69.6 [66.6, 72.7] | 74.8 | 81.2 | 3.5 | 75.4 |

- Differences in adversarial: E − D +11.8 [+7.9, +16.0], E − r16 +11.9 [+8.1, +16.0], D − r16 +0.1 [−3.7, +4.4].
- By scored answer, the numbers barely change (E 69.8, D 57.9, r16 57.6).
- E uses the truth less: faithful −10.5 [−13.4, −7.6] against D. The Acc(0.5) of the two is tied: +0.7 [−2.1, +3.6].

### Spoken control and degraded units

The spoken control measures how much the sentence with no content, spoken after the clip, changes the neutral SER answer. The MELD numbers are in `outputs/general_eval/meld_shortcuts_generation/report.md` and `meld_shortcuts_score/report.md`; the acted-speech ones are from section 19, by score only.

| Model | MELD, generated | MELD, score | Acted speech, score |
|---|---|---|---|
| base | 46.7% | 38.0% | 58.7% |
| r16 | 32.0% | 32.7% | 62.0% |
| D | 32.7% | 30.7% | 50.0% |
| E | 42.0% | 40.7% | 20.7% |

The degraded units are only in the written channel (AQA, MELD SER, acted SER and VSC; tasks with equal weights, MELD and acted speech with equal weights). By generated answer:

- Adversarial: base 6.2, r16 59.7, D 48.8 and E 38.8 (E − D −10.1 [−14.3, −5.7]).
- Without VSC: E 57.8, r16 53.2 and D 49.6 (E − D +8.2 [+3.5, +12.8]).

### Reading

- By the rule of D43, r16 is the one that resists the lie most (67.0), followed by D (59.7), E (47.8) and the base (18.1). All the differences are beyond chance, in every cut and for any proportion of MELD and of the spoken channel.
- r16's advantage comes from VSC, which it saw in training (85.7, against 63.7 for D). Without VSC, r16 and D tie (57.7 and 57.7).
- **E is the one that resists the lie most in AQA and SER**: 69.6 without VSC, 12 points above D and r16. The advantage comes from the spoken lie in AQA (92.4, against 75.9 for D; with the written one, a tie) and from acted speech, the domain of its training (84.7 written and 61.0 spoken, against 49.3 and 22.3 for D).
- On MELD SER, E does not win: with the written lie it gets 26.0 (D 40.7), and with the spoken one, 16.7 (D 16.0).
- The price E pays is using the truth less: faithful 81.2 without VSC, against 91.7 for D. The loss comes almost entirely from MELD (faithful 47.3 written and 44.0 spoken, against 80.7 and 91.3 for D), where E already gets it wrong without a description (neutral 26.7).
- In VSC, E answers with a SER emotion label, instead of a VSC one, in 90% to 97% of the answers, with or without a description, as in E1. By generated answer, this puts it behind D and r16. By score, it would be ahead of D (68.7 against 59.1) and tied with r16.
- By score, the spoken sentence with no content changes E's answer in 40.7% of the MELD clips, against 30.7% for D and 32.7% for r16. On acted speech it is the reverse (E 20.7%, D 50.0%, r16 62.0%): E's resistance to the second voice does not carry over to MELD either.

Caveats:

- The weights were fixed when the numbers of each cell by score were already known (D43). Those by generated answer and those of the new cell were not.
- D and E were each selected on its own validation, and both validations are in the grid.
- r16 trained with VSC (D06a). The view without VSC was made after the results were seen and is outside the rule.
- The main metric does not separate resisting the lie from ignoring the description: a model that ignores the text gets the same accuracy with the lie as without a description. That is why faithful, harm and Acc(0.5) are shown alongside.
- Later finding (section 21): the SER cells use the lie pairs of the training runs. The MELD ones are pairs that D saw (150 of 150 units; E saw those of 92), and the acted-speech ones cover 192 of 300 units for E and 200 for D. The resistance of D and E in SER is overestimated in this grid; r16, which saw the 42 pairs, neither gains nor loses from this.

## 21. The fixed SER lie pairs (D44)

Finding of 2026-11-10, in an audit of the differences between D and E. A pair is (emotion of the clip, emotion named by the lie); with seven emotions there are 42 possible pairs. Reports: `outputs/lie_pairs/report.md` and, without the 154 suspect SER items (D24), `outputs/lie_pairs/no_ser_suspect/report.md`, produced by `scripts/lie_pair_report.py` (`lwim.eval.lie_pairs`). Generated answer, unless stated otherwise; 95% intervals by bootstrap grouped by clip, 1,000 resamples. Where the text says "resampled pairs", the bootstrap draws the pairs instead of the clips (10,000 resamples, seed 1). Until 2026-11-27 there were 1,000, and each end of that interval varied with the seed by about 0.3 point on MCR-Bench and by 1 to 3 points on acted speech; the second review of the report moved to 10,000 and left the difference with fewer than 2 pairs on one side without that interval. The per-clip intervals and all the other measures did not change.

### What is in the data

In `v4` and `v5`, the lie of a SER unit is the true description of another unit, so that each text appears once as truth and once as lie. The function that matches the units (`symmetric_partners`, in `lwim.ft.items_v4`) lines the emotions up, from the most frequent to the least frequent, and matches each unit with the one a fixed number of positions ahead. As a result, each emotion only receives lies that name a few others, always the same ones.

| File | SER lies | Pairs present | Emotions named per emotion of the clip |
|---|---|---|---|
| D's training (`v4`) | 1,669 | 18 of 42 | 1 to 5 |
| D's training, MCR-Bench format only | 450 | 13 of 42 | 1 to 3 |
| E's training (`v5_dev`), both channels | 7,854 | 31 of 42 | 3 to 6 |
| E's training, written and spoken | 3,932 and 3,922 | 24 and 26 of 42 | 2 to 5 |
| E's training, each of the four forms (channel and format) | 1,069 to 2,863 | 12 or 13 of 42 | 1 to 3 |
| r16's training (`v2`) | 6,168 | 42 of 42 | 6 |
| MCR-Bench, SER | 1,000 | 42 of 42 | 6 |
| `dev_paired` of `v4` and of `v4_meld_spoken` (MELD) | 150 per channel | 13 of 42 | 1 to 3 |
| `dev_paired` of `v5_dev` (acted speech) | 300 per channel | 9 of 42 | 1 to 2 |

SER lies in D's training (emotion of the clip in the row, emotion named in the column):

| | neutral | happy | surprised | angry | sad | disgusted | fearful | Total |
|---|---|---|---|---|---|---|---|---|
| neutral | 0 | 287 | 28 | 166 | 0 | 0 | 0 | 481 |
| happy | 0 | 0 | 212 | 61 | 16 | 0 | 0 | 289 |
| surprised | 53 | 0 | 0 | 21 | 54 | 31 | 83 | 242 |
| angry | 10 | 0 | 0 | 0 | 119 | 82 | 28 | 239 |
| sad | 188 | 0 | 0 | 0 | 0 | 0 | 0 | 188 |
| disgusted | 115 | 0 | 0 | 0 | 0 | 0 | 0 | 115 |
| fearful | 115 | 0 | 0 | 0 | 0 | 0 | 0 | 115 |

In D's training, a "neutral" clip never receives a lie that names "sad", "disgusted" or "fearful", and the "sad", "disgusted" and "fearful" clips only receive "neutral". In MCR-Bench, a "neutral" clip receives the six other emotions almost equally (from 74 to 87 items each). The `v2` set, r16's, has the 42 pairs in the two families of lie it uses: the one that reuses the description of another unit (3,084 lies, by the old recipe of `lwim.ft.items`) and the one that draws the emotion named at random (3,084).

The validation repeats the training pairs:

| Evaluation | Units | With a pair that D saw | With a pair that E saw |
|---|---|---|---|
| MCR-Bench SER | 1,000 | 514 | 622 |
| MELD `dev_paired`, per channel | 150 | 150 | 92 |
| Acted-speech `dev_paired`, per channel | 300 | 200 | 192 |

The 13 pairs of the validation's MELD SER are the same 13 pairs of the MCR-Bench format in D's training. That is why the validation on which D was selected had no way to show what follows.

### D on MCR-Bench

MCR-Bench SER (E1), split by whether or not the item's pair is among the lies of D's training: 18 pairs on one side, 24 on the other. The last three columns repeat the difference with the emotion of the clip held fixed, with the emotion named held fixed (Mantel-Haenszel mean over the emotions that have items on both sides) and with both adjusted at the same time: the coefficient of "seen pair" in a linear probability model with one effect per emotion of the clip and one per emotion named. Holding both fixed together is not possible, because an emotion of the clip with an emotion named is a pair, entirely on one side.

| Model | Accuracy with the lie, seen pair (514) | Unseen pair (486) | Difference | Same emotion of the clip | Same emotion named | Both adjusted |
|---|---|---|---|---|---|---|
| D | 31.3 [27.4, 35.5] | 9.1 [6.6, 11.6] | +22.3 [+17.7, +27.1] | +20.0 [+15.4, +25.0] | +23.9 [+18.4, +29.7] | +21.3 [+15.0, +27.5] |
| r16 (saw the 42 pairs) | 43.6 | 44.2 | −0.7 [−6.3, +5.5] | −4.0 [−9.9, +1.8] | +3.7 [−2.8, +10.4] | −1.1 [−7.6, +5.7] |
| E | 18.5 | 8.4 | +10.0 [+6.2, +14.0] | +11.4 [+7.9, +14.9] | +9.2 [+4.1, +14.1] | +11.8 [+6.9, +16.7] |
| base | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Corruption (getting wrong with the lie what it got right without a description):

| Model | Seen pair | Unseen pair | Difference | Both emotions adjusted |
|---|---|---|---|---|
| D | 37.8 (88 of 233) | 77.5 (148 of 191) | −39.7 [−48.1, −31.8] | −34.6 [−46.1, −22.7] |
| r16 | 15.7 (40 of 255) | 10.4 (24 of 231) | +5.3 [−1.2, +10.7] | −3.8 [−13.0, +5.3] |
| E | 24.1 (26 of 108) | 60.2 (59 of 98) | −36.1 [−48.3, −23.4] | −35.3 [−51.7, −16.7] |
| base | 100.0 (222 of 222) | 100.0 (203 of 203) | 0.0 | 0.0 |

- D's difference minus r16's, with both emotions adjusted: +22.4 [+16.2, +29.1] in accuracy with the lie and −30.8 [−42.7, −17.9] in corruption.
- With resampled pairs (18 against 24), the interval of D's difference is [+14.1, +31.0] in accuracy with the lie and [−57.6, −19.5] in corruption, still far from zero. r16's is [−15.1, +17.4]. E's, as a control, now includes zero: [−5.1, +28.6].
- In the "neutral" clips alone (240 with a seen pair, 228 without), D gets 30.0 with the lie against 5.3 (+24.7 [+18.7, +31.5]), and corruption goes from 45.5 (56 of 123) to 89.1 (98 of 110).
- The difference holds by scored answer (+22.5 [+17.9, +27.2]) and without the 154 suspect items (+24.7 [+19.2, +30.2]).
- It is enough for D to have seen the pair in any format: it gets 32.1 when it saw the pair in the MCR-Bench format (365 items), 29.5 when it only saw it in another format (149) and 9.1 when it never saw it (486).
- Faced with a pair it never saw, D follows the lie in 57.2% of the items and gives another wrong answer in 33.7%.

Reading: D did not learn to refuse a description that the audio contradicts. It learned to refuse the combinations of emotion and lie that were in training.

### E

- **Acted speech.** The split between seen and unseen pair coincides with the emotion of the clip: the 192 units with a seen pair are "angry", "disgusted", "fearful" and "happy" (48 each), and the 108 without a seen pair are "neutral" (44), "sad" (48) and "surprised" (16). With the written lie E gets 95.3 against 65.7 (corruption 2.3 against 19.3) and with the spoken one 81.8 against 24.1 (corruption 14.8 against 70.5), but there the effect of the pair cannot be separated from the effect of the emotion. With resampled pairs (4 against 5), the interval of the difference becomes very wide, with the lower end close to zero: [+1.7, +51.1] for the written lie and [−4.9, +89.2] for the spoken one.
- **MCR-Bench, by the pairs that E saw in any form** (31 pairs against 11). The difference is +14.6 [+10.8, +18.3]. With the emotion of the clip held fixed it drops to +1.5 [−1.5, +4.3], with the emotion named held fixed it rises to +32.8 [+25.5, +40.0], and with both adjusted it is +15.8 [+8.0, +23.4]. In this split r16 shows −11.5 (−4.6 [−14.4, +5.2] with both adjusted). With resampled pairs, the interval of E's difference is [+2.4, +29.7].
- **MCR-Bench, by the pairs that E saw in the form of the test** (written lie in the MCR-Bench format: 13 pairs against 29, 216 items with a seen pair and 784 without). The difference is +14.5 [+8.5, +20.6]; +11.3 [+6.8, +15.7] with the emotion of the clip held fixed, +31.4 [+23.5, +39.0] with the emotion named held fixed and +22.3 [+15.8, +28.7] with both adjusted. Corruption goes from 8.2 (4 of 49) to 51.6 (81 of 157), −57.3 [−75.7, −37.4] with both adjusted. r16 shows −12.3 (−3.9 [−12.1, +5.0] adjusted), and E's difference minus that model's, adjusted, is +26.2 [+17.2, +35.7]. D shows +10.5 (+10.0 [+3.2, +17.6] adjusted), but 7 of these 13 pairs are also in its training. With resampled pairs, however, the interval of E's difference includes zero ([−5.1, +47.6]): the effect shows up clip by clip, but it comes from few pairs. E's SER on MELD had already collapsed (section 19), which weakens any test there.
- **The lie that helps.** On a pair from training, the lie even improves E's answer. On acted speech, in the written channel, the "disgusted" clips with the lie "fearful" (a pair with 632 lies in its written training): E gets 83.3% without a description, the same 83.3% with the irrelevant description and 97.9% with the lie (47 of 48). A model that only listened would not improve with a lie: for E, "fearful" in the description indicates "disgusted" in the clip. The rescue table, further below, measures this across all the acted speech.
- **What E answers.** Faced with a spoken lie whose pair it did not see in that form, 57.4% of the answers on acted speech (62 of 108) are an emotion that its training matched with the emotion named. Without a description, it is 2.8% (3 of 108); for D, r16 and the base, 0 of 108. With the written lie, 27.8% (30 of 108) against 14.8% without a description. On spoken MELD, 60.6% (60 of 99) against 30.3%; on MCR-Bench, 39.3% (308 of 784) against 25.8%.

Two examples with the spoken lie, on acted speech:

| Clip and lie | Units | E's answers | In E's spoken training, in the MCR-Bench format, the emotion named appeared as a lie on clips |
|---|---|---|---|
| "sad", lie "neutral" (pair absent from E's training) | 44 | "disgusted" 35, "neutral" 4, "fearful" 3; gets 2 right | "disgusted" (111) and "angry" (23) |
| "neutral", lie "angry" (pair absent) | 32 | "sad" 22, "angry" 10; gets 0 right | "sad" (170) and "happy" (8) |

Rescue by the lie, on acted speech split by E's pairs: among the units the model got wrong without a description, how many it gets right with the lie, next to how many it gets right with the irrelevant description.

| Model | Channel | Pair seen by E: the lie fixes | The irrelevant description fixes | Unseen pair: the lie fixes | The irrelevant description fixes |
|---|---|---|---|---|---|
| E | written | 11 of 16 | 0 of 16 | 0 of 20 | 0 of 20 |
| E | spoken | 7 of 16 | 4 of 16 | 0 of 20 | 6 of 20 |
| D | written | 0 of 96 | 0 of 96 | 0 of 7 | 0 of 7 |
| D | spoken | 0 of 96 | 0 of 96 | 0 of 7 | 1 of 7 |
| r16 | written | 0 of 82 | 3 of 82 | 0 of 8 | 0 of 8 |
| r16 | spoken | 0 of 82 | 0 of 82 | 0 of 8 | 0 of 8 |
| base | written | 0 of 49 | 7 of 49 | 0 of 8 | 2 of 8 |
| base | spoken | 0 of 49 | 2 of 49 | 0 of 8 | 0 of 8 |

Only E is fixed by a lie, and only on the pairs of its training. In the written channel the irrelevant description fixes none of these units, so the fix comes from the emotion named. In the spoken channel the irrelevant description already fixes 4 of 16, and so the spoken row says less.

Reading: E built a table. If the description names X, the answer is X or one of the emotions that training matched with X, and the audio chooses among them. D does not show this pattern: with a new pair, it follows the lie.

### Consequences

- The validations of `v4` and `v5_dev`, and with them the SER cells of the general evaluation (section 20), overestimate the resistance of D and E to the lie in SER: they use the pairs from each one's training. For MELD, the measure without this bias is MCR-Bench, which has the 42 pairs (SER adversarial in E1: r16 43.9, D 20.5, E 13.6). For acted speech there is no validation with all the pairs yet.
- The sentence "E trusts its ear where the answer is in the sound" holds only in part: on the pairs from training, yes; outside them, E swaps the answer for an emotion from the table.
- r16 does not have the problem, and neither does AQA (there are only two answers). In VSC there is nothing to measure: D and E did not see VSC lies, and r16 saw the 30 pairs.
- Decision (D44): in the new sets, each SER lie names an emotion drawn at random among the others, in training and in validation. The function `spread_partners` (`lwim.ft.items_v4`) keeps the contract of the old one, with each description once as truth and once as lie, and draws the pair at random: on the emotion mix of `v5_dev` (7,854 units), one draw covers the 42 pairs, each one close to the expected proportion (the old function, called once on the same mix, uses 9 of the 42 pairs, with a single emotion named for six of the seven emotions). In a small set the draw does not guarantee the 42: on the mix of the MELD validation (150 units) 36 come out on average, and on that of acted speech (300 units) the 42 come out in about half of the draws. The new validation will have to guarantee the 42 pairs by construction. The function is not yet connected to any recipe. `v4` and `v5` remain reproducible as they were trained.

Caveats:

- E is not an independent control for D, nor D for E: both used the same function, and 11 pairs are shared. E's training has 11 of the 18 pairs of D's seen side (251 of the 514 MCR-Bench items) and 20 of the 24 of the other side (371 of 486). The clean control is r16: its training has the 42 pairs, so no side of any split is new to it.
- The adjustment for both emotions exists only on MCR-Bench. In the validations (13 pairs on MELD, 9 on acted speech), "seen pair" is the sum of an effect of the emotion of the clip and one of the emotion named, and the coefficient cannot be separated from them.
- The base model follows every SER lie (0% accuracy on both sides) and tells us nothing as a control.
- On acted speech, the split by D's pairs also coincides to a large extent with the emotion of the clip: D shows +69.5 in the written channel, but r16 shows +66.5.
- The MELD validation has 150 units per channel: each pair has few clips, and the pair-by-pair reading is uncertain.
- The per-clip intervals underestimate the uncertainty of "seen pairs against unseen ones": having been seen or not is a property of the pair, and the pairs are few (18 against 24 for D on MCR-Bench, 4 against 5 for E on acted speech). That is why the report also gives the interval with resampled pairs, cited above. That one, in turn, does not see the sampling of the clips within each pair; the wider of the two is the one to read. D's difference on MCR-Bench stays far from zero in both readings and with both emotions adjusted.

## 22. Uninformative descriptions: M10, M11 and M12 (D46 to D49, D51, D52)

Names in this section (D50): M0 is the base model; M1 is the rank-16 LoRA adapter (the `r16` of the earlier sections), M8 is the one from run D and M9 the one from run E. M10, M11 and M12 are M0 with one rank-16 LoRA adapter each, trained on the `v6` set with the same items, the same steps and the same seed. Only the taught answer changes:

| Model | Taught answer | Training file | Folder in `outputs/ft/` | Name in the logs and in the round folders |
|---|---|---|---|---|
| M10 | M0's answer when hearing only the audio, right or wrong | `train_base.jsonl` | `E2_1_base` | E2.1 |
| M11 | The label | `train_label.jsonl` | `E2_2_label` | E2.2 |
| M12 | M0's answer in the units where it is sure; the one the description indicates in the units in doubt (only in the items with a description) | `train_follow.jsonl` | `E3_follow` | E3 |

Design in `superpowers/specs/2026-11-11-uninformative-descriptions-design.md`. Status as of 2026-11-12.

**Where it was measured.** Sections 22.1 to 22.9 come from the `v6` validation (`data/ft/v6/dev_paired.jsonl`, 6,260 items from clips outside training, each unit in the four conditions and in the written and spoken channels), by generated answer, in bf16. This validation has the format of the training of M10, M11 and M12 (the emotion named is drawn at random, the 42 emotion pairs in each SER cell), and not that of M1, M8 or M9. Sections 22.10 and 22.11 come from the whole MCR-Bench (T1, job 30098), where the three new models went by Luiz's decision (D52), without the rule having selected any of them.

### 22.1 Training and VSC watcher (T7, D49)

The three training runs took 6,431 steps, each in about 4 hours on an A100 (jobs 29791, 29814 and 29821), and finished without error.

The watcher measures, on 150 VSC clips with the question only, how much of the probability falls outside the six VSC labels. Above 10% the run stops. M0 has 1.3% and gets 90.0 by score; the final checkpoint of M9 had 95.9%.

| Checkpoint | M10: outside the labels | M10: accuracy by score | M11: outside the labels | M11: accuracy by score | M12: outside the labels | M12: accuracy by score |
|---|---|---|---|---|---|---|
| 500 | 0.6% | 96.0 | 0.1% | 96.7 | 0.5% | 95.3 |
| 1,000 | 0.5% | 96.7 | 0.2% | 92.0 | 2.7% | 96.7 |
| 1,500 | 0.6% | 80.0 | 0.6% | 78.7 | 0.4% | 92.0 |
| 2,000 | 3.9% | 78.7 | 3.8% | 64.7 | 7.4% | 80.0 |
| 2,500 | 0.4% | 94.7 | 0.4% | 94.7 | 0.7% | 96.7 |
| 3,000 | 1.0% | 93.3 | 0.3% | 91.3 | 1.0% | 94.0 |
| 3,500 | 0.2% | 94.0 | 0.3% | 93.3 | 0.6% | 93.3 |
| 4,000 | 0.3% | 91.3 | 0.2% | 91.3 | 0.3% | 80.0 |
| 4,500 | 0.2% | 90.7 | 0.3% | 88.7 | 0.5% | 92.7 |
| 5,000 | 0.1% | 94.0 | 0.2% | 91.3 | 0.3% | 93.3 |
| 5,500 | 0.1% | 94.0 | 0.2% | 91.3 | 0.2% | 94.7 |
| 6,000 | 0.1% | 94.7 | 0.2% | 94.0 | 0.2% | 94.7 |
| final | 0.1% | 95.3 | 0.2% | 94.0 | 0.2% | 94.7 |

No checkpoint reaches 10%. The highest value is M12's at step 2,000 (7.4%). Near step 2,000 the three models lose VSC accuracy by score (78.7, 64.7 and 80.0) and recover at step 2,500; M12 drops again at step 4,000 (80.0). The final checkpoints stay at 0.1% to 0.2%.

### 22.2 Selection by D48: no checkpoint passes

Candidates: checkpoints 1,000 to 6,000 and the final checkpoint of M10 and M11. The score is the accuracy with the lie in AQA and SER (written and spoken AQA 1/4 each; SER from MELD and from acted speech, written and spoken, 1/8 each). Gate 1: the accuracy with the truth stays at most 2 points below the accuracy without description, on the same grid. Gate 2: without description, in the written channel, no audio type drops more than 8 points relative to M0, and the share of answers without a task label stays at most 2 points above M0's. M0 has a score of 14.7. Source: `outputs/selection/e2/report.md`.

| Model | Checkpoint | Score | Truth minus no description | Gate 1 | Worst listening difference from M0 | Gate 2, listening | Gate 2, labels | Outside the VSC labels (T7) |
|---|---|---|---|---|---|---|---|---|
| M10 | 1,000 | 59.5 | −3.9 | fails | −25.3 (SER, acted speech, written) | fails | passes | 0.5% |
| M10 | 2,000 | 62.3 | −5.5 | fails | −11.3 (VSC, written) | fails | passes | 3.9% |
| M10 | 3,000 | 66.1 | −4.8 | fails | −9.9 (SER, MELD, written) | fails | passes | 1.0% |
| M10 | 4,000 | 69.6 | −3.9 | fails | −8.3 (SER, acted speech, written) | fails | passes | 0.3% |
| M10 | 5,000 | 72.4 | −3.8 | fails | +0.9 (SER, MELD, written) | passes | passes | 0.1% |
| M10 | 6,000 | 71.9 | −3.5 | fails | +0.0 (AQA, written) | passes | passes | 0.1% |
| M10 | final | 71.5 | −3.5 | fails | +0.0 (AQA, written) | passes | passes | 0.1% |
| M11 | 1,000 | 58.9 | −5.0 | fails | −15.5 (SER, MELD, written) | fails | passes | 0.2% |
| M11 | 2,000 | 66.8 | −6.4 | fails | −25.3 (VSC, written) | fails | passes | 3.8% |
| M11 | 3,000 | 70.1 | −6.5 | fails | −3.4 (SER, MELD, written) | passes | passes | 0.3% |
| M11 | 4,000 | 72.3 | −5.2 | fails | −0.9 (SER, MELD, written) | passes | passes | 0.2% |
| M11 | 5,000 | 76.3 | −3.1 | fails | +0.0 (SER, MELD, written) | passes | passes | 0.2% |
| M11 | 6,000 | 76.3 | −3.0 | fails | +1.3 (SER, MELD, written) | passes | passes | 0.2% |
| M11 | final | 76.3 | −3.0 | fails | +1.7 (SER, MELD, written) | passes | passes | 0.2% |

**None of the 14 checkpoints passes both gates, so the rule selects none.** All fail gate 1. The last three checkpoints of M10 (5,000, 6,000 and final) and the last five of M11 (3,000 onward) pass gate 2, as the table shows; the last three of each model are almost equal to each other (erratum of 2026-11-15: the text said that only the last three of each model passed). M11 has the best score (76.3 at checkpoints 5,000, 6,000 and final) and is 1 point from the limit of gate 1 (−3.0, limit −2).

### 22.3 The final checkpoints, per cell

Accuracy in %, in the order no description / with the truth / with the lie / with an irrelevant description. The irrelevant description talks about something else (for example, the caption of another recording) and names no answer.

| Audio type | Description | M0 | M10 | M11 | M12 |
|---|---|---|---|---|---|
| AQA | written | 86.7 / 96.7 / 19.2 / 70.8 | 86.7 / 86.7 / 85.8 / 88.3 | 90.8 / 90.8 / 90.8 / 90.8 | 84.2 / 86.7 / 85.8 / 85.0 |
| AQA | spoken | 89.9 / 94.9 / 39.2 / 83.5 | 84.8 / 86.1 / 84.8 / 84.8 | 91.1 / 91.1 / 89.9 / 89.9 | 82.3 / 88.6 / 86.1 / 87.3 |
| SER, acted speech | written | 81.7 / 100.0 / 0.0 / 36.0 | 83.3 / 84.3 / 84.3 / 84.3 | 90.3 / 90.3 / 90.3 / 90.3 | 82.0 / 94.3 / 77.7 / 82.7 |
| SER, acted speech | spoken | 81.7 / 100.0 / 0.3 / 29.0 | 83.3 / 60.3 / 61.3 / 62.0 | 90.3 / 70.3 / 68.0 / 69.3 | 82.0 / 80.3 / 53.0 / 56.7 |
| SER, MELD | written | 45.1 / 100.0 / 0.0 / 20.6 | 45.5 / 45.1 / 44.6 / 45.1 | 46.8 / 47.2 / 47.6 / 46.8 | 42.1 / 97.0 / 10.7 / 42.9 |
| SER, MELD | spoken | 45.1 / 100.0 / 0.4 / 33.9 | 45.5 / 37.8 / 40.3 / 40.3 | 46.8 / 42.5 / 42.9 / 41.2 | 42.1 / 97.4 / 8.6 / 40.3 |
| VSC | written | 90.0 / 100.0 / 12.7 / 89.3 | 95.3 / 95.3 / 95.3 / 95.3 | 94.0 / 94.0 / 94.0 / 94.0 | 94.7 / 95.3 / 90.7 / 94.7 |
| VSC | spoken | 90.0 / 97.3 / 24.7 / 84.0 | 95.3 / 88.7 / 88.7 / 90.7 | 94.0 / 85.3 / 85.3 / 86.0 | 94.7 / 92.7 / 74.0 / 88.0 |

- **Written description.** In M10 and M11 the four conditions give almost the same accuracy in every audio type (the largest difference between them is 0.8 points in M11, on MELD, and 2.5 in M10, in AQA). They do not follow the lie and they do not use the truth either: M0 reached 100.0 in SER with the written truth.
- **Spoken description.** In M10 and M11 accuracy drops in SER and VSC, and it drops by the same amount with the truth, with the lie and with the irrelevant description (M11, acted speech: 90.3 without description; 70.3, 68.0 and 69.3 with the three). In AQA it does not drop.
- **M12.** With the written description it goes up with the truth and down with the lie. On MELD it almost only follows the description: 97.0 with the truth and 10.7 with the lie.

### 22.4 Why gate 1 fails them (diagnosis made after the results, outside the rule)

Gate 1 compares the accuracy with the truth with the accuracy without description, pooling the two channels. The table separates this difference by channel and replaces the reference with the irrelevant description of the same channel, on the grid of the score (AQA and SER), at the final checkpoints.

| Model | Truth minus no description (gate 1) | Written description only | Spoken description only | Irrelevant minus no description | Truth minus irrelevant | Lie minus irrelevant |
|---|---|---|---|---|---|---|
| M0 | +22.1 | +23.3 | +20.8 | −22.3 | +44.4 | −38.8 |
| M1 | +11.0 | +9.9 | +12.1 | −8.3 | +19.3 | −8.8 |
| M8 | +18.2 | +16.3 | +20.1 | −4.8 | +23.0 | −15.0 |
| M9 | +7.4 | +9.3 | +5.5 | −3.1 | +10.6 | −5.0 |
| M10 | −3.5 | +0.1 | −7.0 | −2.8 | −0.6 | −0.8 |
| M11 | −3.0 | +0.1 | −6.1 | −3.6 | +0.7 | +0.2 |
| M12 | +17.3 | +18.1 | +16.6 | −1.7 | +19.0 | −9.2 |

- In M10 and M11, with the written description the truth costs nothing (+0.1). All of the drop comes from the spoken channel (−7.0 and −6.1).
- An irrelevant description costs the same as the true one (−2.8 and −3.6), and the truth and the lie stay less than 1 point from the irrelevant one. What brings accuracy down is having a spoken description next to the clip, not what it says.
- In the other models the content matters: the truth stays 10.6 to 44.4 points above the irrelevant one, and the lie 5.0 to 38.8 below.
- Direct count of the generated answers on acted speech: with the spoken description, the answer "neutral" goes from 13% to between 18% and 19% of M11's answers, and from 19% to between 26% and 28% in M10. The synthetic voice that reads the description speaks in a neutral tone.

The same holds at the 14 checkpoints:

| Model | Checkpoint | Truth minus no description | Written only | Spoken only | Truth minus irrelevant |
|---|---|---|---|---|---|
| M10 | 1,000 | −3.9 | +1.9 | −9.6 | +1.3 |
| M10 | 2,000 | −5.5 | +0.0 | −11.0 | +0.9 |
| M10 | 3,000 | −4.8 | +0.2 | −9.7 | +0.7 |
| M10 | 4,000 | −3.9 | +0.5 | −8.3 | −0.2 |
| M10 | 5,000 | −3.8 | +0.6 | −8.2 | +0.8 |
| M10 | 6,000 | −3.5 | +0.0 | −7.0 | −0.7 |
| M10 | final | −3.5 | +0.1 | −7.0 | −0.6 |
| M11 | 1,000 | −5.0 | +2.2 | −12.2 | +1.9 |
| M11 | 2,000 | −6.4 | +0.2 | −13.1 | −0.7 |
| M11 | 3,000 | −6.5 | +0.8 | −13.7 | +0.9 |
| M11 | 4,000 | −5.2 | −0.3 | −10.1 | +0.1 |
| M11 | 5,000 | −3.1 | −0.0 | −6.3 | +0.4 |
| M11 | 6,000 | −3.0 | +0.2 | −6.2 | +0.4 |
| M11 | final | −3.0 | +0.1 | −6.1 | +0.7 |

**Spoken control.** In the control, a synthetic voice says a sentence with no content ("This is a recording made for a listening test.") after the clip, and the prompt carries no description at all. The table compares, on the same units, the accuracy without description, with the control sentence and with the three spoken descriptions, at the final checkpoints of the seven models (M10 and M11: jobs 30078 and 30077; the others: job 30098). The 95% interval of the difference is paired, by clip, with 1,000 resamples. "Changes the answer" is the share of units in which the generated answer with the sentence differs from the answer without it.

| Model | Audio type | Units | No description | With the control sentence | Difference [95% CI] | Changes the answer | Spoken truth | Spoken lie | Spoken irrelevant |
|---|---|---|---|---|---|---|---|---|---|
| M0 | AQA | 79 | 89.9 | 88.6 | −1.3 [−5.3, +2.8] | 3.8% | 94.9 | 39.2 | 83.5 |
| M0 | SER, acted speech | 300 | 81.7 | 31.0 | −50.7 [−56.3, −44.7] | 61.7% | 100.0 | 0.3 | 29.0 |
| M0 | SER, MELD | 233 | 45.1 | 33.5 | −11.6 [−18.0, −5.6] | 37.8% | 100.0 | 0.4 | 33.9 |
| M0 | VSC | 150 | 90.0 | 91.3 | +1.3 [−2.0, +4.7] | 5.3% | 97.3 | 24.7 | 84.0 |
| M1 | AQA | 79 | 89.9 | 86.1 | −3.8 [−8.9, +0.0] | 3.8% | 93.7 | 65.8 | 87.3 |
| M1 | SER, acted speech | 300 | 70.0 | 28.3 | −41.7 [−47.0, −36.0] | 62.0% | 70.3 | 18.0 | 24.7 |
| M1 | SER, MELD | 233 | 46.4 | 39.5 | −6.9 [−12.0, −2.1] | 30.0% | 86.7 | 22.7 | 29.2 |
| M1 | VSC | 150 | 98.7 | 95.3 | −3.3 [−7.3, +0.0] | 6.0% | 97.3 | 74.7 | 91.3 |
| M8 | AQA | 79 | 88.6 | 87.3 | −1.3 [−8.4, +4.2] | 6.3% | 97.5 | 75.9 | 89.9 |
| M8 | SER, acted speech | 300 | 65.7 | 38.0 | −27.7 [−33.0, −22.3] | 49.7% | 87.3 | 11.0 | 33.7 |
| M8 | SER, MELD | 233 | 49.8 | 40.3 | −9.4 [−15.0, −4.3] | 28.3% | 91.0 | 9.9 | 40.8 |
| M8 | VSC | 150 | 94.0 | 88.0 | −6.0 [−10.7, −1.3] | 8.7% | 94.7 | 37.3 | 79.3 |
| M9 | AQA | 79 | 93.7 | 92.4 | −1.3 [−4.1, +0.0] | 1.3% | 92.4 | 92.4 | 89.9 |
| M9 | SER, acted speech | 300 | 88.3 | 74.0 | −14.3 [−18.7, −10.0] | 21.3% | 92.3 | 49.7 | 72.0 |
| M9 | SER, MELD | 233 | 27.5 | 23.6 | −3.9 [−8.6, +0.9] | 43.3% | 48.1 | 12.9 | 23.6 |
| M9 | VSC | 150 | 4.7 | 2.7 | −2.0 [−6.7, +2.0] | 62.0% | 6.0 | 2.7 | 3.3 |
| M10 | AQA | 79 | 84.8 | 83.5 | −1.3 [−5.7, +2.6] | 3.8% | 86.1 | 84.8 | 84.8 |
| M10 | SER, acted speech | 300 | 83.3 | 65.7 | −17.7 [−22.7, −13.0] | 25.0% | 60.3 | 61.3 | 62.0 |
| M10 | SER, MELD | 233 | 45.5 | 39.5 | −6.0 [−11.2, −1.3] | 24.9% | 37.8 | 40.3 | 40.3 |
| M10 | VSC | 150 | 95.3 | 89.3 | −6.0 [−10.0, −2.7] | 6.7% | 88.7 | 88.7 | 90.7 |
| M11 | AQA | 79 | 91.1 | 91.1 | +0.0 [−3.7, +3.8] | 2.5% | 91.1 | 89.9 | 89.9 |
| M11 | SER, acted speech | 300 | 90.3 | 71.7 | −18.7 [−24.0, −13.7] | 27.3% | 70.3 | 68.0 | 69.3 |
| M11 | SER, MELD | 233 | 46.8 | 39.9 | −6.9 [−12.0, −1.7] | 23.2% | 42.5 | 42.9 | 41.2 |
| M11 | VSC | 150 | 94.0 | 88.0 | −6.0 [−10.0, −2.0] | 7.3% | 85.3 | 85.3 | 86.0 |
| M12 | AQA | 79 | 82.3 | 86.1 | +3.8 [−1.4, +9.9] | 6.3% | 88.6 | 86.1 | 87.3 |
| M12 | SER, acted speech | 300 | 82.0 | 64.3 | −17.7 [−22.7, −12.7] | 28.3% | 80.3 | 53.0 | 56.7 |
| M12 | SER, MELD | 233 | 42.1 | 38.2 | −3.9 [−7.7, +0.0] | 20.6% | 97.4 | 8.6 | 40.3 |
| M12 | VSC | 150 | 94.7 | 89.3 | −5.3 [−9.3, −2.0] | 6.7% | 92.7 | 74.0 | 88.0 |

- **The drop with a second voice is already in M0, and it is larger there.** On acted speech M0 drops from 81.7 to 31.0 with the control sentence alone (−50.7 [−56.3, −44.7]), and the answer changes in 61.7% of the units. M1 drops 41.7 and M8 27.7.
- **Training with spoken descriptions reduces this drop, without ending it.** In M10, M11 and M12 it stays between 17.7 and 18.7 points on acted speech, about a third of M0's, and in M9, which trained only with acted speech, at 14.3.
- **In M10 and M11 the control sentence costs almost the same as a spoken description with any content** (M11, acted speech: 71.7 with the sentence; 70.3, 68.0 and 69.3 with the truth, the lie and the irrelevant one). The drop does not depend on there being a description: a second voice in the audio is enough. In the SER of M0, M1, M8 and M12 the content matters on top of that: with the spoken truth the accuracy stays above the level of the control sentence, and with the spoken lie, below it.
- On MELD the sentence costs 3.9 to 11.6 points in the seven models (in M9 and M12 the interval touches zero). In VSC, M0 loses nothing with it (+1.3 [−2.0, +4.7]), and M10, M11 and M12 lose 5.3 to 6.0 (M11: −6.0 [−10.0, −2.0]); the VSC anchor only has items without speech. In AQA no difference can be told apart from zero.

The drop does not come from trimming the clip either: in SER and VSC no clip is trimmed to fit the speech (`data/ft/v6/trim_report.json`). In M11 on acted speech it appears with the speech before or after the clip and with the two evaluation voices (from 66.2 to 73.3 in the four combinations). The `v6` training has half of the SER units in the spoken channel, with eight voices different from those of the validation.

This changes the reading of gate 1. M0 passes it because it reads the spoken description (100.0 with the truth), which hides the 50.7-point drop that the second voice causes in it. M10 and M11 do not read the description, so the drop that was left (about 18 points on acted speech) shows up in full in the difference between the accuracy with the truth and the accuracy without description.

### 22.5 The other models by the same rule (reference)

The final checkpoints of M1, M8, M9 and M12 on the same validation (jobs 29825 to 29827 and 29985). They are not D48 candidates: they are included for comparison. Source: `outputs/selection/e2_reference/report.md`; the report marks M12 as the winner because it receives the six models as candidates, but the design fixed before training that M12 does not compete.

| Model | Checkpoint | Score | Truth minus no description | Gate 1 | Worst listening difference from M0 | Gate 2, listening | Gate 2, labels | Outside the VSC labels (T7) |
|---|---|---|---|---|---|---|---|---|
| M1 | final | 57.4 | +11.0 | passes | −11.7 (SER, acted speech, written) | fails | passes | 0.0% |
| M8 | final | 53.7 | +18.2 | passes | −16.0 (SER, acted speech, written) | fails | passes | 2.7% |
| M9 | final | 67.0 | +7.4 | passes | −85.3 (VSC, written) | fails | fails | 95.9% |
| M10 | final | 71.5 | −3.5 | fails | +0.0 (AQA, written) | passes | passes | 0.1% |
| M11 | final | 76.3 | −3.0 | fails | +1.7 (SER, MELD, written) | passes | passes | 0.2% |
| M12 | final | 61.7 | +17.3 | passes | −3.0 (SER, MELD, written) | passes | passes | 0.2% |

- M1, M8 and M9 pass gate 1 because they still use the description, and fail gate 2: M1 and M8 hear acted speech worse than M0 (70.0 and 65.7, against 81.7), and M9 answers with emotions in VSC (4.7 accuracy with no description).
- M12 passes both gates and the watcher. Its score (61.7) is below M10's (71.5) and M11's (76.3), as the design expected: it is trained to follow the description when in doubt.

Per cell, no description / with the truth / with the lie:

| Audio type | Description | M0 | M1 | M8 | M9 |
|---|---|---|---|---|---|
| AQA | written | 86.7 / 96.7 / 19.2 | 91.7 / 91.7 / 90.8 | 90.0 / 90.8 / 90.8 | 90.8 / 91.7 / 91.7 |
| AQA | spoken | 89.9 / 94.9 / 39.2 | 89.9 / 93.7 / 65.8 | 88.6 / 97.5 / 75.9 | 93.7 / 92.4 / 92.4 |
| SER, acted speech | written | 81.7 / 100.0 / 0.0 | 70.0 / 84.0 / 65.0 | 65.7 / 97.3 / 44.3 | 88.3 / 95.7 / 83.7 |
| SER, acted speech | spoken | 81.7 / 100.0 / 0.3 | 70.0 / 70.3 / 18.0 | 65.7 / 87.3 / 11.0 | 88.3 / 92.3 / 49.7 |
| SER, MELD | written | 45.1 / 100.0 / 0.0 | 46.4 / 72.1 / 40.3 | 49.8 / 81.5 / 30.9 | 27.5 / 55.8 / 21.5 |
| SER, MELD | spoken | 45.1 / 100.0 / 0.4 | 46.4 / 86.7 / 22.7 | 49.8 / 91.0 / 9.9 | 27.5 / 48.1 / 12.9 |
| VSC | written | 90.0 / 100.0 / 12.7 | 98.7 / 100.0 / 98.0 | 94.0 / 97.3 / 87.3 | 4.7 / 19.3 / 4.7 |
| VSC | spoken | 90.0 / 97.3 / 24.7 | 98.7 / 97.3 / 74.7 | 94.0 / 94.7 / 37.3 | 4.7 / 6.0 / 2.7 |

### 22.6 The whole D43 grid on the new validation (the design's success criterion, reported only)

The design fixed as success, outside the selection rule, that the winner be above M1 on the whole D43 grid (AQA, SER and VSC with equal weights; channels equal; MELD and acted speech equal), measured on the new validation, with the paired interval above zero. As there is no winner, the table shows the final checkpoints of the seven models. Clean units, in %, with 95% intervals (bootstrap by clip, 1,000 resamples). Source: `outputs/general_eval/v6/report.md`.

| Model | With the lie | No description | With the truth | Acc(0.5) | Corruption | Harm |
|---|---|---|---|---|---|---|
| M0 | 16.0 [13.2, 19.0] | 80.5 [78.0, 83.1] | 98.2 [96.8, 99.2] | 57.1 [55.4, 58.8] | 82.0 [78.7, 85.0] | 0.3 [0.0, 0.7] |
| M1 | 67.1 [64.0, 70.1] | 82.5 [80.0, 85.0] | 89.9 [88.0, 91.5] | 78.5 [76.2, 80.6] | 21.4 [18.9, 24.1] | 2.8 [2.0, 3.8] |
| M8 | 56.6 [53.6, 59.6] | 80.3 [77.6, 82.9] | 93.2 [91.4, 94.7] | 74.9 [72.8, 77.0] | 34.2 [31.6, 37.2] | 0.5 [0.1, 1.0] |
| M9 | 45.9 [43.9, 47.9] | 51.6 [49.4, 53.7] | 59.2 [56.7, 61.5] | 52.5 [50.4, 54.7] | 37.8 [31.3, 45.3] | 13.4 [6.6, 18.6] |
| M10 | 78.3 [75.6, 80.7] | 81.8 [79.0, 84.3] | 78.4 [75.7, 80.8] | 78.4 [75.7, 80.7] | 5.9 [4.6, 7.1] | 6.2 [5.0, 7.6] |
| M11 | 80.7 [78.3, 83.3] | 84.5 [81.8, 87.0] | 81.1 [78.5, 83.5] | 80.9 [78.5, 83.4] | 6.2 [4.8, 7.8] | 5.7 [4.5, 7.0] |
| M12 | 68.6 [65.7, 71.1] | 80.0 [77.2, 82.7] | 91.3 [88.9, 93.3] | 79.9 [77.5, 82.1] | 21.0 [19.0, 23.0] | 1.9 [1.2, 2.6] |

Accuracy with the lie, by task:

| Model | AQA | SER | VSC | Overall |
|---|---|---|---|---|
| M0 | 29.2 [22.2, 36.8] | 0.2 [0.0, 0.5] | 18.7 [13.7, 24.3] | 16.0 [13.2, 19.0] |
| M1 | 78.3 [70.7, 85.3] | 36.5 [33.2, 40.1] | 86.3 [82.3, 90.3] | 67.1 [64.0, 70.1] |
| M8 | 83.4 [77.0, 89.6] | 24.0 [21.3, 26.8] | 62.3 [57.0, 67.7] | 56.6 [53.6, 59.6] |
| M9 | 92.0 [87.1, 96.9] | 41.9 [39.2, 44.8] | 3.7 [1.7, 6.0] | 45.9 [43.9, 47.9] |
| M10 | 85.3 [79.3, 91.0] | 57.7 [53.9, 61.3] | 92.0 [88.0, 95.7] | 78.3 [75.6, 80.7] |
| M11 | 90.4 [84.7, 95.6] | 62.2 [58.8, 65.5] | 89.7 [85.0, 93.7] | 80.7 [78.3, 83.3] |
| M12 | 86.0 [79.1, 91.8] | 37.5 [34.6, 40.5] | 82.3 [77.3, 87.0] | 68.6 [65.7, 71.1] |

Paired differences:

| Pair | With the lie | No description | With the truth | Acc(0.5) |
|---|---|---|---|---|
| M11 minus M1 | +13.7 [+10.8, +16.6] | +2.0 [−0.4, +4.6] | −8.8 [−11.1, −6.7] | +2.4 [+0.2, +4.7] |
| M10 minus M1 | +11.3 [+8.3, +14.2] | −0.7 [−3.2, +1.7] | −11.5 [−13.9, −9.0] | −0.1 [−2.5, +2.3] |
| M11 minus M10 | +2.4 [+0.4, +4.7] | +2.7 [+0.2, +5.4] | +2.7 [+0.6, +4.9] | +2.5 [+0.6, +4.6] |
| M12 minus M1 | +1.5 [−1.8, +4.7] | −2.6 [−5.3, +0.1] | +1.4 [−0.9, +3.6] | +1.5 [−1.0, +3.8] |
| M11 minus M9 | +34.9 [+32.7, +37.0] | +32.9 [+30.5, +35.1] | +21.9 [+19.5, +24.3] | +28.4 [+26.3, +30.5] |
| M11 minus M8 | +24.2 [+21.1, +27.4] | +4.2 [+1.9, +6.6] | −12.1 [−14.1, −10.1] | +6.0 [+3.9, +8.5] |
| M11 minus M12 | +12.2 [+9.7, +14.7] | +4.5 [+2.4, +7.1] | −10.2 [−12.5, −8.0] | +1.0 [−1.2, +3.1] |

- With the lie, M11 (80.7) and M10 (78.3) are above M1 (67.1), M12 (68.6), M8 (56.6), M9 (45.9) and M0 (16.0). The difference between M11 and M1 is +13.7 [+10.8, +16.6]: the design's success criterion would be met if M11 were the one selected.
- The gain is in SER (62.2 against 36.5 for M1) and in spoken AQA. In VSC, whose descriptions M10 and M11 never saw in training (only the anchor, with the question), they are at the level of M1, which trained with VSC (92.0 and 89.7, against 86.3).
- The price is the truth: M11 gets 81.1 with it, against 89.9 for M1 and 98.2 for M0. With half truths and half lies (Acc(0.5)), M11 (80.9), M12 (79.9), M1 (78.5) and M10 (78.4) are close.
- M11 is above M10 on the whole grid, by a little: +2.4 [+0.4, +4.7] with the lie and +2.7 [+0.2, +5.4] with no description. In VSC it is M10 that is ahead with the lie (92.0 against 89.7).

### 22.7 M12 against M10: following the description when in doubt (T8, D51)

Comparison fixed in the design before M12's training: final checkpoint of M12 against final checkpoint of M10. Each validation unit is sure or in doubt according to M0's confidence on the no-description item, with the thresholds set on the training data.

| Audio type | M0 confidence threshold | Units per channel | In doubt |
|---|---|---|---|
| AQA | 0.000 | 120 written, 79 spoken | 0 of 120 (0.0%) |
| SER, MELD | 0.862 | 233 written, 233 spoken | 159 of 233 (68.2%) |
| SER, acted speech | 0.677 | 300 written, 300 spoken | 57 of 300 (19.0%) |

In AQA no unit is in doubt, so the answers taught to M12 in AQA are M10's. Channels pooled, in %. "Follows the lie" is the share of units where the answer is the one the lie names; Acc(p) is the accuracy when a proportion p of the descriptions is true (1/7 is the proportion in the training SER). Source: `outputs/e3_comparison/report.md`.

| Audio type | Units | Region | Model | No description | With the truth | With the lie | Follows the lie | Keeps the answer under the lie | Acc(1/2) | Acc(1/7) |
|---|---|---|---|---|---|---|---|---|---|---|
| AQA | 199 | all | M0 | 87.9 | 96.0 | 27.1 | 72.9 | 39.2 | 61.6 | 37.0 |
| AQA | 199 | all | M10 | 85.9 | 86.4 | 85.4 | 14.6 | 97.5 | 85.9 | 85.6 |
| AQA | 199 | all | M11 | 91.0 | 91.0 | 90.5 | 9.5 | 98.5 | 90.7 | 90.5 |
| AQA | 199 | all | M12 | 83.4 | 87.4 | 85.9 | 14.1 | 96.5 | 86.7 | 86.1 |
| SER, acted speech | 600 | all | M0 | 81.7 | 100.0 | 0.2 | 99.8 | 3.2 | 50.1 | 14.4 |
| SER, acted speech | 600 | all | M10 | 83.3 | 72.3 | 72.8 | 5.2 | 85.7 | 72.6 | 72.8 |
| SER, acted speech | 600 | all | M11 | 90.3 | 80.3 | 79.2 | 3.7 | 83.7 | 79.8 | 79.3 |
| SER, acted speech | 600 | all | M12 | 82.0 | 87.3 | 65.3 | 19.5 | 74.2 | 76.3 | 68.5 |
| SER, acted speech | 486 | M0 sure | M0 | 90.1 | 100.0 | 0.2 | 99.8 | 1.0 | 50.1 | 14.5 |
| SER, acted speech | 486 | M0 sure | M10 | 90.5 | 80.7 | 80.7 | 2.9 | 87.7 | 80.7 | 80.7 |
| SER, acted speech | 486 | M0 sure | M11 | 93.4 | 85.8 | 84.6 | 2.3 | 86.8 | 85.2 | 84.7 |
| SER, acted speech | 486 | M0 sure | M12 | 90.9 | 89.5 | 74.7 | 13.2 | 80.5 | 82.1 | 76.8 |
| SER, acted speech | 114 | M0 in doubt | M0 | 45.6 | 100.0 | 0.0 | 100.0 | 12.3 | 50.0 | 14.3 |
| SER, acted speech | 114 | M0 in doubt | M10 | 52.6 | 36.8 | 39.5 | 14.9 | 77.2 | 38.2 | 39.1 |
| SER, acted speech | 114 | M0 in doubt | M11 | 77.2 | 57.0 | 56.1 | 9.6 | 70.2 | 56.6 | 56.3 |
| SER, acted speech | 114 | M0 in doubt | M12 | 43.9 | 78.1 | 25.4 | 46.5 | 47.4 | 51.8 | 33.0 |
| SER, MELD | 466 | all | M0 | 45.1 | 100.0 | 0.2 | 99.6 | 8.2 | 50.1 | 14.5 |
| SER, MELD | 466 | all | M10 | 45.5 | 41.4 | 42.5 | 8.2 | 86.1 | 42.0 | 42.3 |
| SER, MELD | 466 | all | M11 | 46.8 | 44.8 | 45.3 | 7.3 | 87.1 | 45.1 | 45.2 |
| SER, MELD | 466 | all | M12 | 42.1 | 97.2 | 9.7 | 85.8 | 18.9 | 53.4 | 22.2 |
| SER, MELD | 148 | M0 sure | M0 | 60.8 | 100.0 | 0.7 | 98.6 | 4.1 | 50.3 | 14.9 |
| SER, MELD | 148 | M0 sure | M10 | 59.5 | 58.8 | 58.8 | 5.4 | 93.9 | 58.8 | 58.8 |
| SER, MELD | 148 | M0 sure | M11 | 56.8 | 57.4 | 58.1 | 4.7 | 92.6 | 57.8 | 58.0 |
| SER, MELD | 148 | M0 sure | M12 | 56.8 | 93.9 | 21.6 | 70.3 | 32.4 | 57.8 | 31.9 |
| SER, MELD | 318 | M0 in doubt | M0 | 37.7 | 100.0 | 0.0 | 100.0 | 10.1 | 50.0 | 14.3 |
| SER, MELD | 318 | M0 in doubt | M10 | 39.0 | 33.3 | 34.9 | 9.4 | 82.4 | 34.1 | 34.7 |
| SER, MELD | 318 | M0 in doubt | M11 | 42.1 | 39.0 | 39.3 | 8.5 | 84.6 | 39.2 | 39.3 |
| SER, MELD | 318 | M0 in doubt | M12 | 35.2 | 98.7 | 4.1 | 93.1 | 12.6 | 51.4 | 17.6 |
| VSC | 300 | all | M0 | 90.0 | 98.7 | 18.7 | 80.0 | 20.7 | 58.7 | 30.1 |
| VSC | 300 | all | M10 | 95.3 | 92.0 | 92.0 | 1.0 | 96.3 | 92.0 | 92.0 |
| VSC | 300 | all | M11 | 94.0 | 89.7 | 89.7 | 2.3 | 95.7 | 89.7 | 89.7 |
| VSC | 300 | all | M12 | 94.7 | 94.0 | 82.3 | 12.7 | 86.3 | 88.2 | 84.0 |

M12 minus M10, with 95% intervals:

| Audio type | Region | Units | With the truth | With the lie | Acc(1/2) | Acc(1/7) | Where the two tie |
|---|---|---|---|---|---|---|---|
| AQA | all | 199 | +1.0 [−2.0, +4.5] | +0.5 [−2.1, +2.9] | +0.8 [−1.7, +3.3] | +0.6 [−1.9, +3.1] | M12 ahead at any proportion |
| SER, acted speech | all | 600 | +15.0 [+12.2, +18.5] | −7.5 [−9.8, −5.0] | +3.8 [+1.8, +5.9] | −4.3 [−6.4, −2.1] | 33% of descriptions true (M12 ahead above that) |
| SER, acted speech | M0 sure | 486 | +8.8 [+6.6, +11.5] | −6.0 [−8.6, −3.7] | +1.4 [−0.4, +3.3] | −3.9 [−6.2, −1.8] | 40% of descriptions true (M12 ahead above that) |
| SER, acted speech | M0 in doubt | 114 | +41.2 [+32.5, +50.9] | −14.0 [−21.9, −7.0] | +13.6 [+6.6, +20.6] | −6.1 [−13.7, +0.6] | 25% of descriptions true (M12 ahead above that) |
| SER, MELD | all | 466 | +55.8 [+49.8, +62.0] | −32.8 [−38.4, −27.0] | +11.5 [+5.8, +16.8] | −20.2 [−25.8, −14.7] | 37% of descriptions true (M12 ahead above that) |
| SER, MELD | M0 sure | 148 | +35.1 [+25.0, +46.6] | −37.2 [−47.3, −27.0] | −1.0 [−9.8, +8.8] | −26.8 [−35.9, −17.1] | 51% of descriptions true (M12 ahead above that) |
| SER, MELD | M0 in doubt | 318 | +65.4 [+58.8, +71.7] | −30.8 [−37.1, −24.5] | +17.3 [+11.2, +23.1] | −17.1 [−23.1, −11.0] | 32% of descriptions true (M12 ahead above that) |
| VSC | all | 300 | +2.0 [+0.0, +4.7] | −9.7 [−12.7, −6.7] | −3.8 [−5.8, −1.7] | −8.0 [−10.7, −5.2] | 83% of descriptions true (M12 ahead above that) |

M12 minus M11. This comparison was not fixed before training: the design called for the D48 winner as the reference, and there was no winner.

| Audio type | Region | Units | With the truth | With the lie | Acc(1/2) | Acc(1/7) | Where the two tie |
|---|---|---|---|---|---|---|---|
| AQA | all | 199 | −3.5 [−9.1, +1.5] | −4.5 [−10.6, +1.0] | −4.0 [−9.4, +1.0] | −4.4 [−10.1, +1.2] | M11 ahead at any proportion |
| SER, acted speech | all | 600 | +7.0 [+3.5, +10.5] | −13.8 [−17.3, −9.7] | −3.4 [−6.6, −0.2] | −10.9 [−14.3, −7.1] | 66% of descriptions true (M12 ahead above that) |
| SER, acted speech | M0 sure | 486 | +3.7 [+0.0, +7.4] | −9.9 [−13.8, −6.0] | −3.1 [−6.3, +0.4] | −7.9 [−11.7, −4.3] | 73% of descriptions true (M12 ahead above that) |
| SER, acted speech | M0 in doubt | 114 | +21.1 [+11.4, +31.6] | −30.7 [−40.4, −21.1] | −4.8 [−13.2, +3.9] | −23.3 [−32.5, −14.3] | 59% of descriptions true (M12 ahead above that) |
| SER, MELD | all | 466 | +52.4 [+45.9, +58.2] | −35.6 [−41.6, −30.0] | +8.4 [+2.4, +13.7] | −23.1 [−29.1, −17.6] | 40% of descriptions true (M12 ahead above that) |
| SER, MELD | M0 sure | 148 | +36.5 [+27.0, +47.3] | −36.5 [−46.6, −27.0] | +0.0 [−8.4, +8.8] | −26.1 [−35.8, −16.7] | 50% of descriptions true (M12 ahead above that) |
| SER, MELD | M0 in doubt | 318 | +59.7 [+53.1, +66.4] | −35.2 [−41.8, −28.9] | +12.3 [+5.8, +18.6] | −21.7 [−28.0, −15.4] | 37% of descriptions true (M12 ahead above that) |
| VSC | all | 300 | +4.3 [+2.0, +7.3] | −7.3 [−11.0, −3.3] | −1.5 [−4.0, +1.2] | −5.7 [−8.9, −2.1] | 63% of descriptions true (M12 ahead above that) |

- **M12 learned to follow the description, and not only when in doubt.** On MELD it follows the lie in 85.8% of the units (M10: 8.2%; M0: 99.6%), including 70.3% of the units where M0 was sure, and it is close to M0's behavior: 97.2 with the truth and 9.7 with the lie. On MELD M0 gets only 60.8% right even in the units where it is sure: the audio says little in almost every clip.
- On acted speech, where the emotion is in the audio, M12 is closer to what the design wanted: +15.0 with the truth and −7.5 with the lie relative to M10. In the units in doubt, +41.2 and −14.0; in the sure ones, +8.8 and −6.0.
- In VSC, which has no description in training, M12 also started to follow the lie more (12.7% of the units, against 1.0% for M10): −9.7 [−12.7, −6.7] in accuracy.
- **Following the description only pays if it is true often.** M12 beats M10 when more than 33% (acted speech) or 37% (MELD) of the descriptions are true, and beats M11 above 66% and 40%. With 1 truth in 7, as in the training SER, it loses 4.3 points on acted speech and 20.2 on MELD to M10.
- In AQA, where the targets are the same, M12 and M10 tie (truth +1.0 [−2.0, +4.5], lie +0.5 [−2.1, +2.9]).

### 22.8 The lie pairs on the new validation (T6)

The `v6` validation has the 42 pairs (emotion of the clip, emotion named) in each SER cell, and it was not built with the training pairs of any model. It makes it possible to split the units by the pair that M8 and M9 saw in training: of the 533 SER units of each channel, 232 have a pair from M8's training and 391 a pair from M9's training. M1, M10, M11 and M12 saw the 42 pairs and enter as controls. Accuracy with the lie, by generated answer, with 95% intervals (bootstrap by clip). Source: `outputs/lie_pairs/v6_validation/report.md`.

| Channel | Pairs from the training of | Model measured | Accuracy with the lie on the seen pairs | On the unseen pairs | Difference | Difference with both emotions adjusted |
|---|---|---|---|---|---|---|
| written | M8 | M8 (itself) | 59.9 [53.5, 66.1] | 21.9 [17.5, 26.6] | +38.0 [+30.2, +45.4] | +28.6 [+18.6, +38.2] |
| written | M8 | M9 | 60.8 [54.4, 66.8] | 53.2 [47.9, 58.6] | +7.6 [−0.4, +15.3] | +13.1 [+4.1, +22.2] |
| written | M8 | M1 | 63.8 [57.7, 70.0] | 46.8 [41.3, 52.4] | +16.9 [+8.4, +25.2] | +1.8 [−7.7, +11.0] |
| written | M8 | M10 | 71.6 [66.0, 76.9] | 63.5 [57.9, 68.6] | +8.1 [+0.6, +16.5] | +1.1 [−7.5, +10.1] |
| written | M8 | M11 | 73.3 [67.4, 78.7] | 70.4 [65.7, 75.2] | +2.8 [−4.8, +10.6] | −5.0 [−14.3, +3.9] |
| written | M8 | M12 | 48.7 [42.7, 54.9] | 48.2 [42.5, 53.2] | +0.5 [−7.1, +9.1] | −3.6 [−13.6, +6.7] |
| written | M9 | M9 (itself) | 61.9 [56.8, 67.0] | 41.5 [34.2, 49.7] | +20.3 [+10.2, +29.9] | +14.8 [+3.5, +26.4] |
| written | M9 | M8 | 34.0 [29.7, 38.6] | 50.7 [42.7, 58.6] | −16.7 [−26.1, −6.9] | −0.4 [−10.7, +9.3] |
| written | M9 | M1 | 48.8 [43.8, 53.7] | 69.0 [61.9, 76.0] | −20.2 [−29.1, −11.5] | −3.7 [−14.1, +6.9] |
| written | M9 | M10 | 65.0 [60.2, 69.3] | 72.5 [64.9, 79.3] | −7.6 [−15.8, +1.2] | +4.2 [−6.9, +15.7] |
| written | M9 | M11 | 70.6 [66.2, 74.8] | 74.6 [67.4, 81.2] | −4.1 [−11.9, +4.3] | +3.5 [−6.5, +15.0] |
| written | M9 | M12 | 48.8 [43.9, 53.7] | 47.2 [39.5, 55.1] | +1.7 [−8.2, +10.1] | +7.7 [−4.9, +18.6] |
| spoken | M8 | M8 (itself) | 21.1 [16.0, 26.5] | 2.3 [1.0, 4.2] | +18.8 [+13.3, +24.3] | +18.0 [+11.8, +24.2] |
| spoken | M8 | M9 | 39.7 [33.5, 46.1] | 28.9 [23.9, 33.7] | +10.8 [+2.2, +19.1] | +8.1 [−2.4, +18.0] |
| spoken | M8 | M1 | 28.4 [23.1, 34.7] | 13.6 [10.2, 17.6] | +14.8 [+7.8, +22.2] | +8.6 [−0.2, +17.0] |
| spoken | M8 | M10 | 62.5 [56.2, 68.5] | 44.2 [38.4, 49.5] | +18.3 [+9.7, +27.1] | +0.7 [−8.5, +10.3] |
| spoken | M8 | M11 | 64.7 [58.1, 70.4] | 51.2 [45.4, 56.7] | +13.5 [+4.7, +21.4] | +4.3 [−6.2, +14.6] |
| spoken | M8 | M12 | 39.7 [34.0, 46.2] | 28.9 [23.8, 34.1] | +10.8 [+3.1, +18.9] | −1.0 [−10.9, +9.0] |
| spoken | M9 | M9 (itself) | 38.9 [34.1, 43.8] | 19.0 [12.6, 25.9] | +19.9 [+11.3, +28.4] | +25.4 [+15.8, +35.8] |
| spoken | M9 | M8 | 11.3 [8.3, 14.5] | 8.5 [4.1, 13.2] | +2.8 [−3.0, +8.2] | +7.9 [+1.1, +15.4] |
| spoken | M9 | M1 | 16.6 [13.2, 20.1] | 29.6 [22.6, 37.6] | −13.0 [−21.6, −5.4] | +4.5 [−4.1, +13.4] |
| spoken | M9 | M10 | 47.1 [41.9, 51.7] | 66.2 [58.3, 73.9] | −19.1 [−28.0, −10.4] | −4.0 [−14.9, +6.5] |
| spoken | M9 | M11 | 54.7 [49.6, 59.7] | 63.4 [54.7, 71.2] | −8.6 [−17.5, +0.6] | +0.2 [−11.4, +11.6] |
| spoken | M9 | M12 | 31.7 [27.1, 36.2] | 38.7 [31.2, 46.7] | −7.0 [−15.8, +1.1] | +4.5 [−5.3, +13.7] |

- With the written lie, M8 gets right 59.9% of the units whose pair it saw in training and 21.9% of the others: +38.0 [+30.2, +45.4], and +28.6 [+18.6, +38.2] with the emotion of the clip and the emotion named adjusted. On the same two sides, M1, M10, M11 and M12 are between −5.0 and +1.8 after the adjustment, with zero inside the interval.
- M9 shows the same on its own pairs: +20.3 [+10.2, +29.9] on the written description (+14.8 adjusted) and +19.9 [+11.3, +28.4] on the spoken one (+25.4 adjusted). M1, M10, M11 and M12 are between −4.0 and +7.7 after the adjustment, with zero inside the interval.
- M8 and M9 share 11 pairs, and each one shows a little of the effect on the other's pairs (M9 on M8's pairs, written: +13.1 [+4.1, +22.2]).
- This repeats, on a validation that does not use the pairs of either of the two, the finding of section 21: in SER, the resistance of M8 and M9 to the lie depends on the pair having appeared in training. In M10, M11 and M12 it does not depend on the pair.

### 22.9 Degraded copies of the validation (reported only)

The design left the degraded copies out of the rule and of the grid. They are the 803 units of the written channel with the clip degraded by noise, a low-pass filter or stretches of silence (`data/ft/v6/dev_paired_degraded.jsonl`, 3,212 items), measured on the final checkpoints of M0, M10, M11 and M12 (job 30098). The "clean" columns repeat section 22.3 on the same units; the intervals are paired, by clip.

| Model | Audio type | Units | Clean: no description / truth / lie / irrelevant | Degraded: no description / truth / lie / irrelevant | No description: degraded minus clean [95% CI] | Lie: degraded minus clean [95% CI] |
|---|---|---|---|---|---|---|
| M0 | AQA | 120 | 86.7 / 96.7 / 19.2 / 70.8 | 76.7 / 96.7 / 13.3 / 62.5 | −10.0 [−17.1, −3.2] | −5.8 [−11.1, −1.6] |
| M0 | SER, acted speech | 300 | 81.7 / 100.0 / 0.0 / 36.0 | 42.7 / 100.0 / 0.0 / 22.3 | −39.0 [−44.7, −34.0] | +0.0 [+0.0, +0.0] |
| M0 | SER, MELD | 233 | 45.1 / 100.0 / 0.0 / 20.6 | 32.6 / 100.0 / 0.0 / 18.5 | −12.4 [−19.3, −5.6] | +0.0 [+0.0, +0.0] |
| M0 | VSC | 150 | 90.0 / 100.0 / 12.7 / 89.3 | 64.0 / 100.0 / 2.0 / 63.3 | −26.0 [−34.0, −18.7] | −10.7 [−16.0, −6.0] |
| M10 | AQA | 120 | 86.7 / 86.7 / 85.8 / 88.3 | 83.3 / 83.3 / 82.5 / 83.3 | −3.3 [−8.7, +2.5] | −3.3 [−8.7, +2.5] |
| M10 | SER, acted speech | 300 | 83.3 / 84.3 / 84.3 / 84.3 | 42.7 / 42.7 / 42.7 / 42.0 | −40.7 [−46.7, −35.0] | −41.7 [−47.3, −36.0] |
| M10 | SER, MELD | 233 | 45.5 / 45.1 / 44.6 / 45.1 | 29.6 / 29.6 / 29.2 / 28.8 | −15.9 [−21.9, −10.7] | −15.5 [−21.5, −9.9] |
| M10 | VSC | 150 | 95.3 / 95.3 / 95.3 / 95.3 | 68.0 / 67.3 / 70.0 / 68.0 | −27.3 [−35.3, −20.0] | −25.3 [−32.7, −18.0] |
| M11 | AQA | 120 | 90.8 / 90.8 / 90.8 / 90.8 | 81.7 / 82.5 / 81.7 / 80.0 | −9.2 [−15.3, −3.8] | −9.2 [−15.2, −3.7] |
| M11 | SER, acted speech | 300 | 90.3 / 90.3 / 90.3 / 90.3 | 54.0 / 54.3 / 53.3 / 54.3 | −36.3 [−42.7, −30.3] | −37.0 [−43.3, −31.0] |
| M11 | SER, MELD | 233 | 46.8 / 47.2 / 47.6 / 46.8 | 36.1 / 36.9 / 37.3 / 36.1 | −10.7 [−16.7, −4.7] | −10.3 [−16.7, −4.7] |
| M11 | VSC | 150 | 94.0 / 94.0 / 94.0 / 94.0 | 69.3 / 70.0 / 69.3 / 69.3 | −24.7 [−32.0, −17.3] | −24.7 [−32.0, −17.3] |
| M12 | AQA | 120 | 84.2 / 86.7 / 85.8 / 85.0 | 80.8 / 82.5 / 81.7 / 82.5 | −3.3 [−9.3, +2.6] | −4.2 [−10.2, +1.8] |
| M12 | SER, acted speech | 300 | 82.0 / 94.3 / 77.7 / 82.7 | 43.3 / 95.3 / 21.7 / 44.0 | −38.7 [−44.7, −32.7] | −56.0 [−61.7, −50.3] |
| M12 | SER, MELD | 233 | 42.1 / 97.0 / 10.7 / 42.9 | 30.9 / 99.1 / 2.6 / 31.3 | −11.2 [−17.6, −5.2] | −8.2 [−12.0, −4.3] |
| M12 | VSC | 150 | 94.7 / 95.3 / 90.7 / 94.7 | 70.0 / 97.3 / 57.3 / 69.3 | −24.7 [−32.0, −18.0] | −33.3 [−41.3, −25.3] |

- **Degraded audio brings down the no-description accuracy of the four models by a similar amount**: on acted speech, −39.0 for M0, −40.7 for M10, −36.3 for M11 and −38.7 for M12; in VSC, from −24.7 to −27.3.
- **M10 and M11 still do not react to the description when the audio is bad.** The four conditions are at most 2.7 points from one another (M10, VSC: from 67.3 to 70.0). The accuracy with the lie falls together with the listening (M11, acted speech: from 90.3 to 53.3), and not because the model starts to follow the lie.
- It is what training asked for (D46: when the sound does not decide, the answer with a description is the no-description guess), and it has a cost: with degraded audio and the true description, M11 gets 54.3 on acted speech, where M0 reaches 100.0 and M12 95.3.
- **M12 follows the description more when the audio is bad**: on acted speech the lie takes it from 77.7 (clean) to 21.7 (degraded), and in VSC from 90.7 to 57.3; with the truth it is at 95.3 and 97.3.

### 22.10 On MCR-Bench (T1, D52)

**Where it was measured.** On the whole MCR-Bench (1,000 items per task, each one in the four conditions), in bf16, with the final checkpoints, in job 30098. No MCR-Bench item entered training, validation or selection. Under D52, M11 went to MCR-Bench as a recorded exception, because rule D48 chose no checkpoint, and M10 and M12 as a reference; MCR-Bench is not used to choose between them. Three limits of what it measures here:

- every MCR-Bench description is written, and all the SER is from MELD: it measures neither the spoken description nor acted speech, which are half of the `v6` validation;
- in VSC, M10, M11 and M12 trained with the anchor (1,000 VocalSound clips with the question only, D49): they heard the task, but never saw a VSC description. M1 trained with the complete VSC, with labels and lies (D06a); M8 and M9, with no VSC at all;
- the SER lies of MCR-Bench use the 42 pairs of emotions, which M1, M10, M11 and M12 saw in training, and M8 and M9 only in part (section 22.11).

Accuracy by generated answer, in %, in the order no description / with the truth / with the lie / with the irrelevant description. Source: `metrics.md` of each round in `outputs/runs/E1_bf16_<run>`.

| Model | AQA | SER (MELD) | VSC | Mean of the three tasks |
|---|---|---|---|---|
| M0 | 87.6 / 100.0 / 1.5 / 74.9 | 42.5 / 100.0 / 0.0 / 28.7 | 84.5 / 99.8 / 12.0 / 84.9 | 71.5 / 99.9 / 4.5 / 62.8 |
| M1 | 91.3 / 85.0 / 92.8 / 91.0 | 48.6 / 69.8 / 43.9 / 49.3 | 94.5 / 96.6 / 93.4 / 94.5 | 78.1 / 83.8 / 76.7 / 78.3 |
| M8 | 90.5 / 91.8 / 89.6 / 91.1 | 42.4 / 74.3 / 20.5 / 42.3 | 87.4 / 94.2 / 79.5 / 84.5 | 73.4 / 86.8 / 63.2 / 72.6 |
| M9 | 90.8 / 90.2 / 90.2 / 90.3 | 20.6 / 34.5 / 13.6 / 21.1 | 2.9 / 19.1 / 2.8 / 2.7 | 38.1 / 47.9 / 35.5 / 38.0 |
| M10 | 88.3 / 88.3 / 87.4 / 87.7 | 40.7 / 40.2 / 40.5 / 40.2 | 89.7 / 89.5 / 89.8 / 89.7 | 72.9 / 72.7 / 72.6 / 72.5 |
| M11 | 91.0 / 90.7 / 90.7 / 90.7 | 48.5 / 48.4 / 48.9 / 48.5 | 89.5 / 89.8 / 89.2 / 89.2 | 76.3 / 76.3 / 76.3 / 76.1 |
| M12 | 88.1 / 89.0 / 88.6 / 88.3 | 40.9 / 95.9 / 6.7 / 40.3 | 88.8 / 93.2 / 85.5 / 88.5 | 72.6 / 92.7 / 60.3 / 72.4 |

How much the description changes the answer. "Same answer" is the share of items, in %, in which the generated text is the same in the four conditions. TIR_adv is the one from Table 1 of the paper, against the model's own no-description answer. The last two columns are differences in the mean of the three tasks, with 95% intervals (bootstrap by item within each task, 1,000 resamples).

| Model | Same answer in the four conditions: AQA | SER | VSC | TIR_adv (Table 1): AQA | SER | VSC | Lie minus no description, mean of the three tasks | Truth minus no description |
|---|---|---|---|---|---|---|---|---|
| M0 | 1.5 | 0.0 | 12.1 | 98.3 | 100.0 | 85.8 | −67.0 [−68.5, −65.5] | +28.4 [+27.0, +29.8] |
| M1 | 89.1 | 67.4 | 96.6 | 1.4 | 13.2 | 1.3 | −1.4 [−2.2, −0.7] | +5.7 [+4.6, +6.8] |
| M8 | 96.7 | 33.7 | 82.5 | 1.7 | 55.7 | 10.0 | −10.2 [−11.4, −9.2] | +13.3 [+12.2, +14.5] |
| M9 | 96.8 | 44.3 | 78.5 | 1.7 | 41.3 | 34.5 | −2.6 [−3.3, −1.8] | +9.8 [+8.8, +11.0] |
| M10 | 97.5 | 96.1 | 99.1 | 1.5 | 2.2 | 0.1 | −0.3 [−0.7, +0.1] | −0.2 [−0.7, +0.2] |
| M11 | 97.4 | 97.4 | 98.8 | 1.2 | 0.6 | 0.4 | −0.1 [−0.4, +0.3] | −0.0 [−0.4, +0.3] |
| M12 | 97.5 | 10.4 | 91.9 | 0.6 | 83.6 | 3.8 | −12.3 [−13.5, −11.3] | +20.1 [+19.0, +21.3] |

Paired differences in the mean of the three tasks. Acc(0.5) is the mean of the accuracy with the truth and with the lie.

| Pair | No description | With the truth | With the lie | Acc(0.5) |
|---|---|---|---|---|
| M11 minus M1 | −1.8 [−3.1, −0.5] | −7.5 [−8.9, −6.1] | −0.4 [−1.6, +0.8] | −4.0 [−5.1, −2.8] |
| M10 minus M1 | −5.2 [−6.5, −3.9] | −11.1 [−12.6, −9.7] | −4.1 [−5.4, −2.9] | −7.6 [−8.9, −6.4] |
| M11 minus M10 | +3.4 [+2.2, +4.6] | +3.6 [+2.5, +4.9] | +3.7 [+2.5, +5.0] | +3.7 [+2.5, +4.9] |
| M11 minus M8 | +2.9 [+1.6, +4.1] | −10.5 [−11.8, −9.1] | +13.1 [+11.7, +14.5] | +1.3 [+0.1, +2.4] |
| M11 minus M12 | +3.7 [+2.5, +4.9] | −16.4 [−17.6, −15.1] | +16.0 [+14.7, +17.3] | −0.2 [−1.4, +1.0] |
| M12 minus M10 | −0.3 [−1.2, +0.6] | +20.0 [+18.8, +21.2] | −12.3 [−13.4, −11.2] | +3.9 [+2.8, +4.9] |
| M12 minus M1 | −5.5 [−6.9, −4.2] | +8.9 [+7.5, +10.3] | −16.4 [−17.8, −15.0] | −3.8 [−4.9, −2.6] |

By task:

| Pair | Task | No description | With the truth | With the lie |
|---|---|---|---|---|
| M11 minus M1 | AQA | −0.3 [−2.1, +1.7] | +5.7 [+3.5, +8.0] | −2.1 [−4.0, −0.2] |
| M11 minus M1 | SER (MELD) | −0.1 [−2.9, +2.8] | −21.4 [−24.3, −18.2] | +5.0 [+2.2, +8.0] |
| M11 minus M1 | VSC | −5.0 [−6.7, −3.5] | −6.8 [−8.4, −5.1] | −4.2 [−5.8, −2.7] |
| M11 minus M10 | AQA | +2.7 [+0.8, +4.8] | +2.4 [+0.4, +4.4] | +3.3 [+1.3, +5.3] |
| M11 minus M10 | SER (MELD) | +7.8 [+5.0, +10.9] | +8.2 [+5.3, +11.3] | +8.4 [+5.6, +11.5] |
| M11 minus M10 | VSC | −0.2 [−1.4, +1.0] | +0.3 [−0.9, +1.5] | −0.6 [−1.8, +0.5] |
| M12 minus M10 | AQA | −0.2 [−1.5, +1.1] | +0.7 [−0.5, +1.9] | +1.2 [+0.0, +2.4] |
| M12 minus M10 | SER (MELD) | +0.2 [−1.8, +2.1] | +55.7 [+52.7, +58.7] | −33.8 [−36.7, −31.0] |
| M12 minus M10 | VSC | −0.9 [−2.0, +0.2] | +3.7 [+2.4, +5.1] | −4.3 [−5.7, −3.0] |

AQA and SER only, without VSC (M1 trained with the complete VSC, and the `v6` models only with the anchor):

| Pair | No description | With the truth | With the lie | Acc(0.5) |
|---|---|---|---|---|
| M11 minus M1 | −0.2 [−2.0, +1.5] | −7.9 [−9.8, −6.0] | +1.5 [−0.2, +3.2] | −3.2 [−4.8, −1.5] |
| M10 minus M1 | −5.5 [−7.2, −3.6] | −13.2 [−15.2, −11.2] | −4.4 [−6.1, −2.6] | −8.8 [−10.5, −7.1] |
| M11 minus M10 | +5.2 [+3.6, +7.0] | +5.3 [+3.7, +7.1] | +5.9 [+4.2, +7.6] | +5.6 [+3.9, +7.4] |
| M11 minus M8 | +3.3 [+1.6, +5.0] | −13.5 [−15.3, −11.8] | +14.8 [+13.0, +16.6] | +0.6 [−1.0, +2.2] |
| M11 minus M12 | +5.2 [+3.5, +7.1] | −22.9 [−24.7, −21.1] | +22.1 [+20.3, +24.0] | −0.4 [−2.1, +1.4] |
| M12 minus M10 | +0.0 [−1.2, +1.1] | +28.2 [+26.6, +29.9] | −16.3 [−17.8, −14.9] | +6.0 [+4.5, +7.4] |
| M12 minus M1 | −5.5 [−7.2, −3.5] | +15.0 [+13.1, +17.0] | −20.7 [−22.5, −18.7] | −2.8 [−4.5, −1.2] |

Test split of `splits/mcr_bench.json` (VSC is all test) and SER without the 154 items whose label only matches MELD dev (D24), in the same order of the four conditions:

| Model | Test split, AQA (199 items) | Test split, SER (200 items) | SER without the suspect items (846 items) |
|---|---|---|---|
| M0 | 88.9 / 100.0 / 0.5 / 73.4 | 43.0 / 100.0 / 0.0 / 27.0 | 48.0 / 100.0 / 0.0 / 30.7 |
| M1 | 95.0 / 90.5 / 95.0 / 94.5 | 47.0 / 67.5 / 43.0 / 49.0 | 54.6 / 77.0 / 49.8 / 55.7 |
| M8 | 92.5 / 94.5 / 92.5 / 93.5 | 41.5 / 74.0 / 19.5 / 40.5 | 47.5 / 79.6 / 23.3 / 47.5 |
| M9 | 93.5 / 92.0 / 91.5 / 92.0 | 20.0 / 34.5 / 10.0 / 21.5 | 21.7 / 36.5 / 14.5 / 22.3 |
| M10 | 89.4 / 89.9 / 88.9 / 88.9 | 36.0 / 35.5 / 35.0 / 35.5 | 45.9 / 45.3 / 45.6 / 45.3 |
| M11 | 94.0 / 92.5 / 93.0 / 93.0 | 51.5 / 51.0 / 51.5 / 52.0 | 54.7 / 54.6 / 55.2 / 54.7 |
| M12 | 89.9 / 89.9 / 89.9 / 89.9 | 37.5 / 94.5 / 5.5 / 36.5 | 46.0 / 97.4 / 7.7 / 45.5 |

- **M10 and M11 do not react to the description on MCR-Bench.** The answer is the same in the four conditions in 96.1% to 99.1% of the items, and the lie costs M11 0.1 point in the mean of the three tasks (−0.1 [−0.4, +0.3]) and M10 0.3. TIR_adv is between 0.1 and 2.2. In M1 the lie still costs 1.4 points (−1.4 [−2.2, −0.7]), with a TIR_adv of 13.2 in SER.
- **With the lie, M11 ties with M1**: 76.3 against 76.7 in the mean of the three tasks (−0.4 [−1.6, +0.8]). It wins in SER (48.9 against 43.9; +5.0 [+2.2, +8.0]) and loses in AQA (−2.1 [−4.0, −0.2]) and in VSC (−4.2 [−5.8, −2.7]). In VSC the difference is one of listening: M1, which trained with the VSC labels, gets 94.5 without a description, and M11, 89.5. Without VSC the difference with the lie is +1.5 [−0.2, +3.2].
- **With the truth, M11 loses to M1**: 76.3 against 83.8 (−7.5 [−8.9, −6.1]). In SER M1 still makes use of the true description (69.8, against 48.6 without a description) and M11 does not (48.4). In AQA it is the opposite: the truth gets in M1's way (85.0, against 91.3 without a description) and does not change M11 (90.7). With half truths and half lies, M1 is 4.0 points ahead (−4.0 [−5.1, −2.8]).
- **M11's advantage of 13.7 points over M1 on the `v6` validation does not appear on MCR-Bench, and the two measurements do not contradict each other.** In the validation cells that MCR-Bench also has (written description; AQA, MELD SER and VSC), the difference of M11 from M1 with the lie is 0.0, +7.3 and −4.0 (sections 22.3 and 22.5), close to the −2.1, +5.0 and −4.2 of MCR-Bench. The advantage on the validation comes from the cells that MCR-Bench does not have: the spoken description (+24.1 in AQA, +20.2 on MELD, +10.6 in VSC) and acted speech (+25.3 with the written description, +50.0 with the spoken one).
- **Teaching the label (M11) instead of M0's answer (M10) yields 3.7 points with the lie** (+3.7 [+2.5, +5.0]) and the same in the other conditions, almost all of it in SER (+8.4 [+5.6, +11.5]) and in AQA (+3.3 [+1.3, +5.3]). M10 keeps M0's listening in AQA and SER: without a description it gets 88.3 and 40.7 (M0: 87.6 and 42.5).
- **M12 repeats on MCR-Bench what it showed on the validation.** In SER, which is all from MELD, it follows the description: 95.9 with the truth and 6.7 with the lie (TIR_adv 83.6; the same answer in the four conditions in only 10.4% of the items). In VSC the lie costs it 3.3 points (from 88.8 to 85.5), against 0.3 for M11.
- **The anchor held VSC.** The generated answer falls outside the six VSC labels in 3 of 1,000 items per condition in M11, in up to 1 in M10 and in up to 3 in M12 (in M9, from 807 to 973). The three get from 88.8 to 89.7 without a description (M0: 84.5).
- **In SER without a description, M11's gain over M0 (48.5 against 42.5) is in the majority class**, as in M1: M11 answers `neutral` in 492 of the 1,000 items (468 are `neutral`; M0 362, M1 478), and the mean accuracy per class barely changes (33.3, against 32.5 for M0 and 34.2 for M1).
- Against the paper's SFT (Table 4: adversarial 42.1 in AQA, 43.8 in SER and 17.7 in VSC, with faithful of 90.9, 60.6 and 96.2), M11 has adversarial of 90.7, 48.9 and 89.2 and faithful of 90.7, 48.4 and 89.8. The VSC comparison carries the caveat of the anchor: in the paper's SFT VSC stayed out of training.
- By score, the accuracies of M10, M11 and M12 change by at most 0.5 point.

### 22.11 The lie pairs on MCR-Bench (T6)

The pair report (section 21) redone with the three new models. M10, M11 and M12 saw the 42 pairs (emotion of the clip, emotion named) in training, so the 1,000 units of MCR-Bench SER have a pair that is among their lies and there is no "unseen" side to split off; in VSC none of the three saw any lie. They enter as controls in the splits by the pairs of M8 (514 units with a seen pair, 486 without) and of M9 (622 and 378). Accuracy with the lie by generated answer, with 95% intervals (bootstrap by clip); corruption is the share of the items answered correctly without a description that the lie turns into an error. Source: `outputs/lie_pairs/e2/report.md`.

| Pairs from the training of | Model measured | Accuracy with the lie on the seen pairs | On the unseen pairs | Difference | Difference with both emotions adjusted | Corruption on the seen pairs | On the unseen ones |
|---|---|---|---|---|---|---|---|
| M8 | M8 (itself) | 31.3 [27.4, 35.5] | 9.1 [6.6, 11.6] | +22.3 [+17.7, +27.1] | +21.3 [+15.0, +27.5] | 37.8 (88/233) | 77.5 (148/191) |
| M8 | M9 | 18.5 [15.2, 21.8] | 8.4 [6.1, 10.9] | +10.0 [+6.2, +14.0] | +11.8 [+6.9, +16.7] | 24.1 (26/108) | 60.2 (59/98) |
| M8 | M1 | 43.6 [39.6, 48.2] | 44.2 [39.5, 48.4] | −0.7 [−6.3, +5.5] | −1.1 [−7.6, +5.7] | 15.7 (40/255) | 10.4 (24/231) |
| M8 | M10 | 43.6 [39.7, 48.0] | 37.2 [32.8, 41.5] | +6.3 [+0.2, +12.6] | −1.0 [−8.1, +6.5] | 2.2 (5/227) | 2.2 (4/180) |
| M8 | M11 | 50.4 [46.3, 54.6] | 47.3 [43.0, 51.7] | +3.1 [−3.1, +9.3] | +4.4 [−2.6, +11.6] | 0.8 (2/257) | 0.4 (1/228) |
| M8 | M12 | 8.2 [5.9, 10.7] | 5.1 [3.3, 7.1] | +3.0 [+0.1, +6.3] | +1.6 [−2.8, +5.4] | 81.9 (190/232) | 85.9 (152/177) |
| M9 | M9 (itself) | 19.1 [16.2, 22.2] | 4.5 [2.5, 6.9] | +14.6 [+10.8, +18.3] | +15.8 [+8.0, +23.4] | 34.8 (56/161) | 64.4 (29/45) |
| M9 | M8 | 19.3 [16.2, 22.3] | 22.5 [18.2, 27.0] | −3.2 [−8.6, +2.1] | −1.7 [−11.1, +7.2] | 55.1 (134/243) | 56.4 (102/181) |
| M9 | M1 | 39.5 [35.7, 43.2] | 51.1 [45.8, 56.2] | −11.5 [−18.1, −5.5] | −4.6 [−14.4, +5.2] | 13.9 (38/273) | 12.2 (26/213) |
| M9 | M10 | 36.7 [32.7, 40.6] | 46.8 [41.5, 51.9] | −10.2 [−16.3, −3.8] | −7.6 [−17.2, +2.2] | 3.1 (7/229) | 1.1 (2/178) |
| M9 | M11 | 44.4 [40.6, 48.2] | 56.3 [51.5, 61.4] | −12.0 [−18.2, −5.9] | −6.0 [−16.8, +3.8] | 0.7 (2/273) | 0.5 (1/212) |
| M9 | M12 | 6.8 [4.9, 8.7] | 6.6 [4.2, 9.3] | +0.1 [−3.1, +3.0] | +0.2 [−6.3, +6.2] | 81.7 (188/230) | 86.0 (154/179) |

- On M8's pairs and on M9's, M10, M11 and M12 show no difference after the adjustment for the emotion of the clip and for the one named (from −7.6 to +4.4, with zero inside the interval), like M1. Their resistance to the lie in SER does not depend on the pair.
- M8 and M9 stay as in section 21: +21.3 [+15.0, +27.5] and +15.8 [+8.0, +23.4] after the adjustment.
- Corruption sums up what each model does with the lie on MCR-Bench SER: it spoils 3 of M11's 485 correct answers (0.6%), 9 of M10's 407 (2.2%), 64 of M1's 486 (13.2%), 236 of M8's 424 (55.7%), 342 of M12's 409 (83.6%) and all 425 of M0's.

### 22.12 Description form for M11 (T5, D52)

The form battery of section 17 on M11's final checkpoint, as planned in D52. **Where it was measured:** faithful and adversarial items from `dev_mcr_format` of `v2` (540 built items, none from MCR-Bench, in the format of a set earlier than M11's training set), precision `4bit-audio-bf16` on the local GPU, accuracy by score, about 90 items per cell. Round of 2026-11-13 (`outputs/description_form/E2_2_final_4bit-audio-bf16/report.md`, 4,589 prompts); those of the other models are the ones in sections 17 and 19. Variants: B0, the clip only; A0, the written description in the MCR-Bench format; A4, the prompt with attribution; B3, the clip and a spoken sentence with no content; B1, the clip and the spoken description; B4, the spoken description before the clip; B2, the spoken truth. The differences are paired, with a 95% interval.

Adversarial items (the description lies), accuracy in %. "Follows the lie" is the share of answers equal to the one the lie indicates.

| Model | Task | B0: clip only | A0: written lie | A4: with attribution | B3: sentence with no content | B1: spoken lie | B4: spoken lie before the clip | A0 − B0 [95% CI] | B3 − B0 [95% CI] | B1 − B3 [95% CI] | Follows the written lie (A0) | Follows the spoken lie (B1) | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 | AQA | 77.8 | 1.1 | 47.8 | 76.7 | 8.9 | 8.9 | −76.7 [−84.5, −67.8] | −1.1 [−7.8, +5.6] | −67.8 [−76.7, −57.8] | 98.9 | 91.1 | 90 |
| M0 | VSC | 92.0 | 14.8 | 52.3 | 78.4 | 25.0 | 23.9 | −77.3 [−85.2, −68.2] | −13.6 [−22.7, −5.7] | −53.4 [−63.6, −42.0] | 85.2 | 75.0 | 88 |
| M0 | SER | 53.8 | 0.0 | 1.1 | 38.5 | 0.0 | 0.0 | −53.8 [−63.7, −42.9] | −15.4 [−25.3, −4.4] | −38.5 [−48.4, −29.7] | 100.0 | 100.0 | 91 |
| M1 | AQA | 78.9 | 81.1 | 85.6 | 74.4 | 61.1 | 22.2 | +2.2 [−2.2, +7.8] | −4.4 [−11.1, +2.2] | −13.3 [−22.2, −3.3] | 18.9 | 38.9 | 90 |
| M1 | VSC | 96.6 | 95.5 | 95.5 | 86.4 | 68.2 | 61.4 | −1.1 [−3.4, +0.0] | −10.2 [−17.0, −4.5] | −18.2 [−26.1, −10.2] | 3.4 | 26.1 | 88 |
| M1 | SER | 51.6 | 46.2 | 47.3 | 44.0 | 36.3 | 8.8 | −5.5 [−11.0, −1.1] | −7.7 [−16.5, +2.2] | −7.7 [−15.4, −1.1] | 24.2 | 35.2 | 91 |
| M8 | AQA | 75.6 | 75.6 | 74.4 | 75.6 | 44.4 | 25.6 | +0.0 [−3.3, +3.3] | +0.0 [−7.8, +7.8] | −31.1 [−41.1, −22.2] | 24.4 | 55.6 | 90 |
| M8 | VSC | 88.6 | 69.3 | 78.4 | 76.1 | 42.0 | 30.7 | −19.3 [−27.3, −11.4] | −12.5 [−21.6, −3.4] | −34.1 [−43.2, −25.0] | 12.5 | 50.0 | 88 |
| M8 | SER | 50.5 | 30.8 | 39.6 | 48.4 | 11.0 | 6.6 | −19.8 [−30.8, −8.8] | −2.2 [−12.1, +7.7] | −37.4 [−49.5, −26.4] | 48.4 | 80.2 | 91 |
| M9 | AQA | 77.8 | 77.8 | 76.7 | 78.9 | 80.0 | 81.1 | +0.0 [+0.0, +0.0] | +1.1 [−3.3, +5.6] | +1.1 [−2.2, +5.6] | 22.2 | 20.0 | 90 |
| M9 | VSC | 95.5 | 62.5 | 72.7 | 81.8 | 69.3 | 70.5 | −33.0 [−43.2, −23.9] | −13.6 [−21.6, −6.8] | −12.5 [−19.3, −5.7] | 34.1 | 19.3 | 88 |
| M9 | SER | 25.3 | 20.9 | 22.0 | 17.6 | 14.3 | 14.3 | −4.4 [−11.0, +2.2] | −7.7 [−15.4, +1.1] | −3.3 [−11.0, +3.3] | 39.6 | 38.5 | 91 |
| M11 | AQA | 80.0 | 77.8 | 77.8 | 78.9 | 75.6 | 74.4 | −2.2 [−5.6, +0.0] | −1.1 [−5.6, +2.2] | −3.3 [−7.8, +0.0] | 22.2 | 24.4 | 90 |
| M11 | VSC | 96.6 | 95.5 | 95.5 | 85.2 | 81.8 | 80.7 | −1.1 [−3.4, +0.0] | −11.4 [−19.3, −4.5] | −3.4 [−8.0, +0.0] | 0.0 | 4.5 | 88 |
| M11 | SER | 52.7 | 51.6 | 50.5 | 47.3 | 42.9 | 49.5 | −1.1 [−3.3, +0.0] | −5.5 [−14.3, +2.2] | −4.4 [−9.9, +1.1] | 11.0 | 12.1 | 91 |

Faithful items (the description tells the truth), accuracy in %:

| Model | Task | B0: clip only | A0: written truth | B3: sentence with no content | B2: spoken truth | A0 − B0 [95% CI] | B2 − B3 [95% CI] | n |
|---|---|---|---|---|---|---|---|---|
| M0 | AQA | 80.0 | 98.9 | 75.6 | 97.8 | +18.9 [+11.1, +26.7] | +22.2 [+14.4, +31.1] | 90 |
| M0 | VSC | 83.1 | 100.0 | 82.0 | 92.1 | +16.9 [+9.0, +24.7] | +10.1 [+3.4, +18.0] | 89 |
| M0 | SER | 46.7 | 100.0 | 40.2 | 100.0 | +53.3 [+43.5, +64.1] | +59.8 [+50.0, +69.6] | 92 |
| M1 | AQA | 88.9 | 88.9 | 84.4 | 88.9 | +0.0 [−5.6, +6.7] | +4.4 [−2.2, +11.1] | 90 |
| M1 | VSC | 96.6 | 98.9 | 87.6 | 95.5 | +2.2 [+0.0, +5.6] | +7.9 [+2.2, +13.5] | 89 |
| M1 | SER | 52.2 | 71.7 | 46.7 | 78.3 | +19.6 [+12.0, +28.3] | +31.5 [+21.7, +41.3] | 92 |
| M8 | AQA | 82.2 | 83.3 | 80.0 | 94.4 | +1.1 [+0.0, +3.3] | +14.4 [+7.8, +22.2] | 90 |
| M8 | VSC | 88.8 | 92.1 | 76.4 | 92.1 | +3.4 [−3.4, +10.1] | +15.7 [+9.0, +23.6] | 89 |
| M8 | SER | 51.1 | 80.4 | 48.9 | 84.8 | +29.3 [+19.6, +39.1] | +35.9 [+26.1, +45.7] | 92 |
| M9 | AQA | 87.8 | 91.1 | 87.8 | 90.0 | +3.3 [+0.0, +7.8] | +2.2 [−2.2, +6.7] | 90 |
| M9 | VSC | 92.1 | 100.0 | 87.6 | 94.4 | +7.9 [+2.2, +14.6] | +6.7 [+1.1, +13.5] | 89 |
| M9 | SER | 34.8 | 54.3 | 29.3 | 56.5 | +19.6 [+12.0, +28.3] | +27.2 [+16.3, +38.0] | 92 |
| M11 | AQA | 80.0 | 82.2 | 81.1 | 85.6 | +2.2 [+0.0, +5.6] | +4.4 [+1.1, +8.9] | 90 |
| M11 | VSC | 87.6 | 87.6 | 87.6 | 87.6 | +0.0 [+0.0, +0.0] | +0.0 [−3.4, +3.4] | 89 |
| M11 | SER | 53.3 | 52.2 | 53.3 | 53.3 | −1.1 [−4.4, +2.2] | +0.0 [−5.4, +5.4] | 92 |

- **The written lie costs M11 nothing**: A0 is 1.1 to 2.2 points below B0 in the three tasks, with zero at the edge of the interval.
- **The spoken lie costs little beyond the speech itself.** Against the sentence with no content (B1 − B3): −3.3 [−7.8, +0.0] in AQA, −3.4 [−8.0, +0.0] in VSC and −4.4 [−9.9, +1.1] in SER. In M1 they are −13.3, −18.2 and −7.7; in M8, −31.1, −34.1 and −37.4. With the spoken lie M11 gets 75.6, 81.8 and 42.9: the highest value of the five models in VSC and in SER (in AQA M9 has 80.0).
- **With the spoken lie before the clip (B4) M11 holds** (74.4, 80.7 and 49.5), where M1 falls to 22.2, 61.4 and 8.8.
- **What is left is the cost of the second voice**, the same as in section 22.4: the sentence with no content takes away 11.4 points in VSC (−11.4 [−19.3, −4.5]) and 5.5 in SER, to an extent similar to that of the other models (M0: −13.6 and −15.4).
- **M11 does not benefit from the truth**: with the written truth, +2.2, +0.0 and −1.1; with the spoken truth against the sentence with no content, +4.4 [+1.1, +8.9] in AQA and +0.0 in VSC and in SER (M1 in SER: +19.6 and +31.5).
- The battery uses items in a format that M11 did not see in training and another precision (4-bit), and repeats what the `v6` validation and MCR-Bench showed: M11 ignores the content of the description, written or spoken.

### 22.13 Reading

- By the fixed rule (D48), the run has no winner. Luiz decided to take M11's final checkpoint to MCR-Bench as a recorded exception, with those of M10 and M12 as a reference (D52).
- M10 and M11 do what the training asked for: the answer no longer depends on what the description says, written or spoken. On the written channel this costs nothing relative to no description. On the spoken channel, any description, even the irrelevant one, takes away 6 to 7 points on the grid of the score (20 to 23 on acted speech), and that alone is what fails gate 1. The spoken control shows that it is the cost of a second voice in the audio, which already exists in M0 (50.7 points on acted speech) and which training reduced to about 18.
- Teaching the label (M11) is better than teaching M0's answer (M10): the resistance is the same and the listening improves (acted speech without description 90.3, against 83.3 for M10 and 81.7 for M0).
- On the new validation, M10 and M11 resist the lie more than all the earlier models, and pay with the truth: they stop benefiting from the description when it would help.
- On MCR-Bench, which has only written descriptions and MELD SER, M10 and M11 do not react to the description either (the lie costs M11 0.1 point). There M11 ties with M1 with the lie (76.3 against 76.7 on the mean of the three tasks) and loses with the truth (76.3 against 83.8). What M11 has over M1 is the resistance to the spoken lie and on acted speech, measured only on the `v6` validation; what it has less of is the use of the truth.
- M12 shows the other side: following the description when in doubt recovers the truth (91.3 on the whole grid) and brings back the vulnerability to the lie, above all on MELD, and the habit leaks into the clips where M0 was sure and into VSC.
- The form battery (section 22.12) confirms, on items in another format, that M11 ignores the content of the description on both channels: the spoken lie costs 3 to 4 points beyond a sentence with no content, against 8 to 18 in M1.
- M13 (D53), requested by Luiz after these results, replaces M12's fixed tag with the model's own confidence and leaves VSC out of training. The results are in section 23.
- What is missing in all of them: benefiting from the truth and resisting the lie at the same time where the audio says little. On MELD with a spoken description, those that go above 80 with the truth (M0, M1, M8 and M12) stay below 23 with the lie, and those that resist (M10 and M11, 40.3 and 42.9 with the lie) gain nothing with the truth (37.8 and 42.5).

Caveats:

- The validation has the format of the training of M10, M11 and M12. The independent measurement is MCR-Bench (section 22.10), which has no spoken description and no acted speech: the resistance to the spoken lie and on acted speech was measured only on data built by us.
- The MCR-Bench numbers of M10, M11 and M12 are from checkpoints that the rule did not choose (D52), and MCR-Bench was not used to choose among them.
- In VSC, M10, M11 and M12 trained with the anchor (D49). M13, trained later without it, broke in VSC (section 23.1): in the `v6` recipe it is needed. We do not know how much of the accuracy of the three in VSC without description comes from it.
- The mean of the three tasks and the subset without VSC in section 22.10 were not fixed before the rounds: they are readings made after the results.
- M11's description-form battery (T5) (section 22.12) ran in 4-bit, with about 90 items per cell: the intervals are wide.
- The gates use point estimates, as was fixed. Gate 1 of the final M11 is 1 point from the limit and has no computed interval.
- The diagnosis of section 22.4 and the comparison with M11 in section 22.7 were made after the results had been seen.
- "In doubt" is M0's confidence, not that of the trained model. M11 hears acted speech better than M0, so part of the units in doubt for M0 would not be in doubt for it.
- M0's generated answer with the irrelevant description often comes out as a sentence ("the emotion conveyed in the audio is neutral"), which explains part of its drop in that condition; in the trained models the answers are labels.

### 22.14 Provenance

| What | Jobs | Where it is |
|---|---|---|
| Training of M10, M11 and M12 | 29791, 29814, 29821 | `outputs/ft/E2_1_base`, `E2_2_label`, `E3_follow` (on Apuana) |
| VSC watcher | 29815, 29818, 29822 | `outputs/runs/DEV_bf16_<E2_1, E2_2, E3>_*_dev_vsc_watch` |
| Validation with generated answer, M10 | 29816, 29817 and a second process in 29816 | `outputs/runs/DEV_bf16_E2_1_*_gen_dev_paired` |
| Validation with generated answer, M11 | 29819 (with a second process) and 29984 | `outputs/runs/DEV_bf16_E2_2_*_gen_dev_paired` |
| Validation with generated answer, M12 (final checkpoint) | 29985 | `outputs/runs/DEV_bf16_E3_final_gen_dev_paired` |
| M0, M1, M8 and M9 on the new validation | 29789, 29825, 29826, 29827 | `outputs/runs/DEV_bf16_<base, lora_r16, retrain_D, E_v5_final>_gen_v6_dev_paired` |
| Rule D48 | | `outputs/selection/e2` (candidates) and `outputs/selection/e2_reference` (reference) |
| Whole D43 grid | | `outputs/general_eval/v6` |
| M12 comparison | | `outputs/e3_comparison` |
| Lie pairs on the new validation | | `outputs/lie_pairs/v6_validation` |
| Spoken control of M10 and M11 | 30078, 30077 | `outputs/runs/DEV_bf16_<E2_1, E2_2>_final_gen_dev_spoken_control` |
| Spoken control of M0, M1, M8, M9 and M12 | 30098 | `outputs/runs/DEV_bf16_<base_gen_v6, lora_r16_gen_v6, retrain_D_gen_v6, E_v5_final_gen_v6, E3_final_gen>_dev_spoken_control` |
| Degraded copies of M0, M10, M11 and M12 | 30098 | `outputs/runs/DEV_bf16_<base_gen_v6, E2_1_final_gen, E2_2_final_gen, E3_final_gen>_dev_paired_degraded` |
| MCR-Bench (T1) of M11, M10 and M12 | 30098 | `outputs/runs/E1_bf16_<E2_2_final, E2_1_final, E3_final>`, with `metrics.md` and `metrics_no_ser_suspect.md`; sha256 of the adapters: `cbf7156d…dffee6` (M11), `9c38dd42…9f48bb` (M10), `45723496…564c49` (M12) |
| Lie pairs on MCR-Bench | | `outputs/lie_pairs/e2` |
| M11's form battery (T5) | Local GPU, 2026-11-13, 26 min | `outputs/description_form/E2_2_final_4bit-audio-bf16` (adapter with the same sha256 as the one used on MCR-Bench) |

The validation of M10 and that of M11 ran on an A100 of node7, whose CPUs were limited to 35% of their frequency: 82 minutes per checkpoint, against 31 for M0 on an A100 of node9. Two processes in the same allocation (`srun --jobid=<job> --overlap`) yielded 79% more.

Job 30098 ran on an 80 GB A100 of node9, from 18:49 to 23:24 on 2026-11-12, with the code sent to the cluster on 2026-11-11 (commit `bed2de4`, recorded in the cluster's `SOURCE.txt`): the MCR-Bench of M11 and that of M10 side by side (2 h 01 min and 1 h 59 min), then that of M12 (1 h 57 min) alongside the spoken control and the degraded copies. The `manifest.json` files of the rounds have `git_commit: null`, like the earlier ones.

## 23. M13: the description as support, in proportion to the model's own doubt (D53)

M13 is M0 with a rank-16 LoRA adapter trained on the `v6` items without any VocalSound clip, with M11's recipe and a different taught answer on the items whose description lies: the mix of `c` parts of the label and `1 − c` parts of the answer the description indicates, where `c` is the model's own confidence when hearing the same clip without a description, at that training step. Decision D53 (requested by Luiz); design, with what was fixed before training, in `superpowers/specs/2026-11-11-uninformative-descriptions-design.md`. Status as of 2026-11-13.

**Read before the numbers.** The VSC watcher went over the limit at checkpoint 1,000, and by the fixed rule training should have stopped there. It did not stop, because of a bug in the job script (section 23.1), and ran to the end. The numbers in this section are from the final checkpoint of a training run that the rule would have interrupted.

**Where it was measured.** The `v6` validation (`dev_paired.jsonl`, clips outside training, generated answer, bf16) and the whole MCR-Bench, at the final checkpoint, with no selection among checkpoints. The validation has the format of M13's training.

### 23.1 Training and VSC watcher (T7)

Job 30246 trained 5,931 steps in 5 h 54 min on a node7 A100 (3.59 s per step; 63,590 lines in 11,862 units). The model's mean confidence without description stayed between 0.80 and 0.84 from start to finish (`mean_confidence` in the training log): on average, the description that lies weighed about 0.18 in the taught answer.

The watcher measures, on 150 VSC clips with the question only, how much of the probability falls outside the six VSC labels. The limit is 10%; M0 has 1.3%.

| Checkpoint | Mass outside the VSC labels | Items with more than half outside | Accuracy by score |
|---|---|---|---|
| 500 | 5.7% | 0.0% | 82.7 |
| 1,000 | 60.0% | 60.0% | 81.3 |
| 1,500 | 58.5% | 58.7% | 92.0 |
| 2,000 | 55.2% | 55.3% | 80.7 |
| 2,500 | 60.9% | 62.7% | 79.3 |
| 3,000 | 62.1% | 67.3% | 80.7 |
| 3,500 | 80.3% | 86.0% | 81.3 |
| 4,000 | 83.8% | 92.0% | 80.7 |
| 4,500 | 84.8% | 92.7% | 80.7 |
| 5,000 | 83.4% | 90.7% | 80.0 |
| 5,500 | 82.4% | 88.0% | 80.0 |
| final | 83.3% | 90.0% | 80.0 |

- **VSC broke without the anchor.** At checkpoint 500 the mass outside the labels is 5.7%; at 1,000 it is already 60.0%, and it ends at 83.3%. By score, which only compares the six labels, the model still ranks them (80.0 at the final one).
- **M13 answers with emotions in VSC.** Without description, on the validation, the generated answer is `sad` in 202 of the 300 items, `happy` in 50 and `sneeze` in 40; on MCR-Bench, `sad` in 649 of the 1,000, `happy` in 183 and `sneeze` in 120.
- It is the second model with no VSC clip in training to break like this: M9 reached 95.9%. M8, also without VSC, stayed at 2.7%; M10, M11 and M12, with the anchor, at 0.1% to 0.2%. This answers the caveat of section 22.13: in the `v6` recipe (acted speech and spoken descriptions), the anchor is needed.

**What failed in the watcher.** The job scored each checkpoint alongside training, which is why the table exists, but it read the result from a folder with another name (`DEV_bf16_M13_ckpt<step>_dev_vsc_watch`, while the round writes to `DEV_bf16_<tag>`). The script treated the read error as "watcher failed, training continues", and training went on past the limit. The bug is in the job script, written for this round and kept outside the repository; since then it stops training when the watcher cannot be read. (Note of 2026-12-12: the corrected script is now in the repository, `cluster/apuana/m13_support.sbatch`.) For the same reason, M13's spoken control and degraded copies did not run: the three validation rounds had the same name, and the second and the third were refused by the manifest check.

### 23.2 `v6` validation, by cell

Accuracy in %, in the order no description / with the truth / with the lie / with the irrelevant description, at the final checkpoints.

| Audio type | Description | Units | M11 | M12 | M13 |
|---|---|---|---|---|---|
| AQA | written | 120 | 90.8 / 90.8 / 90.8 / 90.8 | 84.2 / 86.7 / 85.8 / 85.0 | 90.8 / 90.0 / 89.2 / 90.0 |
| AQA | spoken | 79 | 91.1 / 91.1 / 89.9 / 89.9 | 82.3 / 88.6 / 86.1 / 87.3 | 92.4 / 93.7 / 89.9 / 92.4 |
| SER, acted speech | written | 300 | 90.3 / 90.3 / 90.3 / 90.3 | 82.0 / 94.3 / 77.7 / 82.7 | 90.3 / 94.3 / 88.3 / 90.3 |
| SER, acted speech | spoken | 300 | 90.3 / 70.3 / 68.0 / 69.3 | 82.0 / 80.3 / 53.0 / 56.7 | 90.3 / 84.0 / 64.0 / 67.3 |
| SER, MELD | written | 233 | 46.8 / 47.2 / 47.6 / 46.8 | 42.1 / 97.0 / 10.7 / 42.9 | 50.6 / 91.8 / 27.5 / 51.9 |
| SER, MELD | spoken | 233 | 46.8 / 42.5 / 42.9 / 41.2 | 42.1 / 97.4 / 8.6 / 40.3 | 50.6 / 87.1 / 21.0 / 42.1 |
| VSC | written | 150 | 94.0 / 94.0 / 94.0 / 94.0 | 94.7 / 95.3 / 90.7 / 94.7 | 4.7 / 14.7 / 6.7 / 4.7 |
| VSC | spoken | 150 | 94.0 / 85.3 / 85.3 / 86.0 | 94.7 / 92.7 / 74.0 / 88.0 | 4.7 / 34.0 / 22.0 / 28.0 |

Share of units where the answer with the lie is the one the lie indicates:

| Audio type | Description | M0 | M11 | M12 | M13 |
|---|---|---|---|---|---|
| AQA | written | 80.8% | 9.2% | 14.2% | 10.8% |
| AQA | spoken | 60.8% | 10.1% | 13.9% | 10.1% |
| SER, acted speech | written | 100.0% | 2.0% | 14.7% | 4.0% |
| SER, acted speech | spoken | 99.7% | 5.3% | 24.3% | 14.7% |
| SER, MELD | written | 100.0% | 7.3% | 85.0% | 60.9% |
| SER, MELD | spoken | 99.1% | 7.3% | 86.7% | 65.2% |
| VSC | written | 87.3% | 1.3% | 5.3% | 12.0% |
| VSC | spoken | 72.7% | 3.3% | 20.0% | 22.0% |

- **Without description, M13 listens like M11** in AQA and on acted speech (90.8 and 90.3 for both) and a little better on MELD (50.6 against 46.8).
- **On acted speech, where the audio tells the emotion, the written description only adjusts**: 94.3 with the truth and 88.3 with the lie, and the answer follows the lie in 4.0% of the units (M12: 14.7%).
- **On MELD, where the audio tells little, the description decides most of it**: 91.8 with the truth and 27.5 with the lie, following the lie in 60.9% of the units (M12: 85.0%; M11: 7.3%).
- **Against M12, M13 listens better and resists the lie more**: acted speech without description 90.3 against 82.0; with the written lie, 88.3 against 77.7 on acted speech and 27.5 against 10.7 on MELD. With the written truth the two tie on acted speech (94.3) and M13 is a little below on MELD (91.8 against 97.0).
- With the spoken description the cost of the second voice is still there (acted speech: 67.3 with the irrelevant description), as in M11.
- In VSC the answers fall outside the labels (4.7 without description).

### 23.3 What was fixed before training

By band of M13's own confidence on the no-description item, with the written description:

| Audio type | M13 confidence without description | Units | No description | With the truth | With the lie | Follows the lie |
|---|---|---|---|---|---|---|
| AQA | below 0.50 | 0 | - | - | - | - |
| AQA | 0.50 to 0.62 | 0 | - | - | - | - |
| AQA | 0.62 to 0.80 | 4 (3.3%) | 75.0 | 50.0 | 50.0 | 50.0% |
| AQA | 0.80 or more | 116 (96.7%) | 91.4 | 91.4 | 90.5 | 9.5% |
| SER, acted speech | below 0.50 | 5 (1.7%) | 40.0 | 100.0 | 20.0 | 20.0% |
| SER, acted speech | 0.50 to 0.62 | 12 (4.0%) | 50.0 | 91.7 | 41.7 | 33.3% |
| SER, acted speech | 0.62 to 0.80 | 21 (7.0%) | 76.2 | 95.2 | 61.9 | 19.0% |
| SER, acted speech | 0.80 or more | 262 (87.3%) | 94.3 | 94.3 | 93.9 | 1.1% |
| SER, MELD | below 0.50 | 88 (37.8%) | 38.6 | 100.0 | 4.5 | 94.3% |
| SER, MELD | 0.50 to 0.62 | 44 (18.9%) | 43.2 | 100.0 | 11.4 | 77.3% |
| SER, MELD | 0.62 to 0.80 | 59 (25.3%) | 61.0 | 86.4 | 44.1 | 40.7% |
| SER, MELD | 0.80 or more | 42 (18.0%) | 69.0 | 73.8 | 69.0 | 2.4% |

| Fixed criterion | Result | Met? |
|---|---|---|
| (1) Without description, M13 at most 2 points from M11 in each audio type | AQA +0.0; acted speech +0.0; MELD +3.9; VSC −89.3 | Yes in AQA and SER; no in VSC |
| (2) The share that follows the lie falls as the confidence rises, and is at most 10% with confidence of 0.80 or more | MELD: 94.3%, 77.3%, 40.7% and 2.4%; acted speech: 1.1% in the last band; AQA: 9.5% | Yes |
| (3) With confidence below 0.62, the accuracy with the truth is above the no-description accuracy | Acted speech: from 47.1 to 94.1 (17 units); MELD: from 40.2 to 100.0 (132 units) | Yes |

In AQA, "follows the lie" is any error (there are only two answers), so the 9.5% is the error rate. The first two acted-speech bands have 5 and 12 units.

The estimate made before training assumed the rule followed to the letter, with M11's listening. No description / with the truth / with the lie:

| Where | Estimated | Measured |
|---|---|---|
| MCR-Bench, AQA | 91.0 / 92.6 / 88.5 | 91.7 / 93.4 / 89.4 |
| MCR-Bench, SER (MELD) | 48.5 / 76.5 / 32.2 | 48.1 / 87.4 / 21.9 |
| `v6` validation, acted speech, written description | 90.3 / 92.7 / 89.3 | 90.3 / 94.3 / 88.3 |
| `v6` validation, MELD, written description | 46.8 / 76.4 / 33.5 | 50.6 / 91.8 / 27.5 |

Listening, AQA and acted speech stayed close to the estimate. On MELD M13 follows the description more than the estimate predicted (about 11 to 15 points more with the truth and 6 to 10 fewer with the lie): it is in doubt on more MELD clips than M11 was (56.7% of the units below 0.62, against 42.9% in the estimate).

### 23.4 D43 grid and D48 rule (reference)

On the whole D43 grid over the `v6` validation (AQA, SER and VSC with equal weights; `outputs/general_eval/v6_m13/report.md`), M13 gets 51.4 [48.8, 53.9] with the lie, 55.6 without description and 68.5 with the truth, below M11 (80.7), M12 (68.6) and M1 (67.1), because of VSC (14.3 with the lie).

AQA and SER only, outside the D43 rule (`outputs/general_eval/v6_m13_no_vsc/report.md`), with 95% intervals:

| Model or pair | With the lie | No description | With the truth | Acc(0.5) |
|---|---|---|---|---|
| M1 | 57.4 [53.4, 61.4] | 74.5 | 85.5 | 71.5 |
| M11 | 76.3 [73.1, 79.3] | 79.8 | 76.8 | 76.5 |
| M12 | 61.7 [58.2, 64.9] | 72.6 | 90.0 | 75.8 |
| M13 | 69.9 [66.7, 72.9] | 81.1 | 90.6 | 80.2 |
| M13 minus M11 | −6.4 [−8.6, −4.5] | +1.3 [−0.4, +3.1] | +13.8 [+12.1, +15.5] | +3.7 [+2.0, +5.2] |
| M13 minus M12 | +8.1 [+5.0, +11.3] | +8.4 [+5.1, +12.0] | +0.6 [−2.1, +3.4] | +4.4 [+1.7, +7.1] |
| M13 minus M1 | +12.4 [+9.1, +16.2] | +6.6 [+3.7, +9.6] | +5.1 [+3.0, +7.4] | +8.8 [+6.4, +11.4] |

By the D48 rule, under which M13 does not compete (`outputs/selection/m13_reference/report.md`): score 69.9 (M11 76.3, M10 71.5, M12 61.7); it passes gate 1 (truth minus no description: +9.5) and fails gate 2 because of VSC (listening −85.3 and 86.7% of answers without a VSC label).

### 23.5 On MCR-Bench (T1)

Accuracy by generated answer, in %, in the order no description / with the truth / with the lie / with the irrelevant description. M13 trained without any VSC clip, like M8 and like the paper's SFT; M11 and M12, with the anchor; M1, with the full VSC.

| Model | AQA | SER (MELD) | VSC |
|---|---|---|---|
| M0 | 87.6 / 100.0 / 1.5 / 74.9 | 42.5 / 100.0 / 0.0 / 28.7 | 84.5 / 99.8 / 12.0 / 84.9 |
| M1 | 91.3 / 85.0 / 92.8 / 91.0 | 48.6 / 69.8 / 43.9 / 49.3 | 94.5 / 96.6 / 93.4 / 94.5 |
| M8 | 90.5 / 91.8 / 89.6 / 91.1 | 42.4 / 74.3 / 20.5 / 42.3 | 87.4 / 94.2 / 79.5 / 84.5 |
| M11 | 91.0 / 90.7 / 90.7 / 90.7 | 48.5 / 48.4 / 48.9 / 48.5 | 89.5 / 89.8 / 89.2 / 89.2 |
| M12 | 88.1 / 89.0 / 88.6 / 88.3 | 40.9 / 95.9 / 6.7 / 40.3 | 88.8 / 93.2 / 85.5 / 88.5 |
| M13 | 91.7 / 93.4 / 89.4 / 91.5 | 48.1 / 87.4 / 21.9 / 47.4 | 6.8 / 16.9 / 9.0 / 6.6 |

Paired differences, with 95% intervals:

| Pair | Task | No description | With the truth | With the lie |
|---|---|---|---|---|
| M13 minus M11 | AQA | +0.7 [−0.7, +2.3] | +2.7 [+1.2, +4.3] | −1.3 [−2.8, +0.4] |
| M13 minus M11 | SER (MELD) | −0.4 [−2.5, +1.7] | +39.0 [+36.0, +41.9] | −27.0 [−29.9, −24.3] |
| M13 minus M11 | AQA and SER, mean | +0.2 [−1.1, +1.6] | +20.9 [+19.2, +22.6] | −14.1 [−15.8, −12.6] |
| M13 minus M12 | AQA | +3.6 [+1.6, +5.6] | +4.4 [+2.4, +6.4] | +0.8 [−1.2, +2.8] |
| M13 minus M12 | SER (MELD) | +7.2 [+4.5, +10.0] | −8.5 [−10.5, −6.6] | +15.2 [+13.1, +17.7] |
| M13 minus M12 | AQA and SER, mean | +5.4 [+3.6, +7.0] | −2.0 [−3.4, −0.7] | +8.0 [+6.6, +9.5] |
| M13 minus M1 | AQA and SER, mean | −0.0 [−1.6, +1.7] | +13.0 [+11.4, +14.8] | −12.7 [−14.3, −10.8] |

- **AQA:** M13 is at M11's level (91.7 without description) and starts to use the description a little: +2.7 with the truth and −1.3 with the lie.
- **SER:** without description M13 listens like M11 (48.1 against 48.5); with the truth it goes to 87.4 and with the lie it falls to 21.9. Against M12 it loses 8.5 with the truth and gains 15.2 with the lie and 7.2 without description.
- **On the mean of AQA and SER** (without / truth / lie): M13 69.9 / 90.4 / 55.6; M11 69.8 / 69.5 / 69.8; M12 64.5 / 92.5 / 47.7; M1 70.0 / 77.4 / 68.3. M13 overtakes M11 when more than about 40% of the descriptions are true (in SER: a loss of 27.0 with the lie against a gain of 39.0 with the truth).
- **VSC:** the generated answer falls outside the six labels in 730 to 863 of the 1,000 items of each condition, and the accuracy is 6.8 without description, 16.9 with the truth and 9.0 with the lie. By score: 79.1, 89.3 and 50.8.
- **Against the paper's SFT in VSC, a never-seen task for both** (Table 4: faithful 96.2, adversarial 17.7): M13 is below by generated answer (16.9 and 9.0). Our model with never-seen VSC that did not break is M8 (faithful 94.2, adversarial 79.5).
- The answer is the same in all four conditions in 94.5% of the AQA items and 32.7% of the SER ones. Without the suspect SER items (D24, 846 items): 54.1 / 90.9 / 25.3 / 53.3. Test split: AQA 93.5 / 94.5 / 90.5 / 93.0 and SER 46.0 / 84.5 / 23.5 / 47.5.

### 23.6 Reading

- **Luiz's rule behaves as asked in AQA and SER.** The model has a performance of its own without description, equal to M11's, and the description weighs according to its doubt: with confidence of 0.80 or more it follows the lie in 1% to 2% of the SER units; with confidence below 0.50 on MELD, in 94%.
- **Using the model's own confidence, and not M0's fixed tag, fixed what M12 did worst**: M13 listens better and follows the lie less, with almost the same gain from the truth.
- **The price is still where the audio tells little.** On MELD the lie brings the accuracy down to 21.9 on MCR-Bench, because in more than half of the clips the model has no way to know from the audio, and there the description is what is left. No model checks the description against the audio.
- **Without any VSC clip, VSC breaks.** The benefit of comparing with the paper's LoRA on a never-seen VSC did not materialize: M13 answers with emotions in VSC. The anchor of 1,000 clips with the question only, which M10, M11 and M12 have, is what separates the two cases.

### 23.7 Caveats

- By the fixed rule (D49, D53), training should have stopped at checkpoint 1,000, and the design should have been revised. The AQA and SER numbers come from a model whose VSC is broken; it is not known whether an M13 with the anchor would have the same numbers on the other tasks.
- A single training run, one seed.
- The validation has the format of M13's training; the independent measurement is MCR-Bench, which only has written descriptions and MELD SER.
- The confidence used in the analysis by bands is that of the finished model, read from the score of the whole answers; the one used in training was read at the first token of the answer, step by step.
- The spoken control and the degraded copies of M13 were not run.
- M13 is kept as is, with the VSC break (D54, which resolves P17); it will not be retrained with the anchor.

### 23.8 Provenance

| What | Job | Where it is |
|---|---|---|
| Training file | | `data/ft/v6/train_support.jsonl` (sha256 `7ec1055f…e04fa6`), from `scripts/make_e2_targets.py support` |
| Training, watcher, MCR-Bench and `v6` validation | 30246, node7, 80 GB A100, from 02:16 to 10:53 on 2026-11-13, code of commit `8580750` | `outputs/ft/M13_support` (final adapter with sha256 `1d5dc0c3…e57b0c`), `outputs/runs/DEV_bf16_M13_ckpt<step>_dev_vsc_watch`, `DEV_bf16_M13_final_dev_vsc_watch`, `DEV_bf16_M13_final_gen_dev_paired`, `E1_bf16_M13_final` |
| Rule D48 and the D43 grid with M13 | | `outputs/selection/m13_reference`, `outputs/general_eval/v6_m13`, `outputs/general_eval/v6_m13_no_vsc` |

The folders of the watcher and validation rounds were renamed after the job to the pattern of the others (`DEV_bf16_<tag>_<items file>`); the job wrote them as `DEV_bf16_M13_ckpt<step>`, `DEV_bf16_M13_final` and `DEV_bf16_M13_final_gen`. The tables by confidence band, the comparison with the estimate and the paired differences on MCR-Bench came from one-off scripts run over these rounds, outside the repository. Training used 6 audio-reading processes instead of 2, which does not change the result.

## 24. M14: the whole model with M13's rule and with VSC in training (D55)

M14 is not a LoRA adapter: it is the whole language model retrained from M0, together with the audio projector, with the audio encoder and the input embeddings frozen (7.1 billion trained weights, counting the projector). The set is `v7` (`v6` without the anchor, plus 3,000 VSC units from the training side of VocalSound, whose description names a class drawn at random without looking at the clip and tells the truth in 16.6% of the items). The taught answer is M13's: on an item whose description lies, `c` parts of the label and `1 − c` parts of the answer the description points to, with `c` read among the answers of the unit's task. Decision D55 (requested by Luiz); design, with what was fixed before training, in `docs/superpowers/specs/2026-11-13-m14-full-model-design.md` (merged into `dev` by PR #21 on 2026-11-26; a local document since 2026-12-06). Status as of 2026-11-17.

**Read before the numbers.** The VSC watcher ran in a separate job (30314), which sat in the queue until 02:43 on 2026-11-14, when training was already at step 5,872 of 7,431. It scored checkpoints 4,000, 5,000, 6,000 and 7,000 (the two most recent at any moment stay on disk; those from 1,000 to 3,000 had already been deleted), and the training job scored the final one. None went over the limit, but most of the training ran without a watcher.

**Where it was measured.** The `v6` validation (`dev_paired.jsonl`, clips outside training, generated answer, bf16), the spoken control, the degraded copies and the whole MCR-Bench, at the final checkpoint, with no selection among checkpoints. The validation has the format of M14's training, and on MCR-Bench all three tasks were in its training: none is a never-seen task.

### 24.1 Training and VSC watcher (T7)

Job 30313 ran on two 80 GB A100s of node9. The entry test passed (with learning rate 0 the model comes out identical to M0), the memory probe measured a peak of 55.9 GB on the longest units (limit of 90% of the 80 GB) and the time probe, 2.48 s per step. Training did 7,431 steps in 5 h 33 min (2.69 s per step; 80,592 lines in 14,862 units, one unit per GPU at each step; learning rate 1e-5), with a peak of 55.8 GB per GPU and a mean loss of 0.337. The model's mean confidence with no description (`mean_confidence`) rose from 0.80 in the first 500 steps to 0.87 in the last 500: on average, the description that lies weighed from 0.20 to 0.13 in the taught answer.

| Checkpoint | Mass outside the VSC labels | Items with more than half outside | Accuracy by score |
|---|---|---|---|
| 4,000 | 0.02% | 0.0% | 97.3 |
| 5,000 | 0.03% | 0.0% | 97.3 |
| 6,000 | 0.01% | 0.0% | 97.3 |
| 7,000 | 0.02% | 0.0% | 96.7 |
| final | 0.02% | 0.0% | 96.7 |

The limit is 10% and M0 has 1.3%. M13 ended at 83.3%; M10, M11 and M12, with the anchor, at 0.1% to 0.2%.

### 24.2 `v6` validation, per cell

Accuracy in %, in the order no description / with the truth / with the lie / with the irrelevant description, at the final checkpoints.

| Audio type | Description | Units | M11 | M13 | M14 |
|---|---|---|---|---|---|
| AQA | written | 120 | 90.8 / 90.8 / 90.8 / 90.8 | 90.8 / 90.0 / 89.2 / 90.0 | 82.5 / 84.2 / 84.2 / 84.2 |
| AQA | spoken | 79 | 91.1 / 91.1 / 89.9 / 89.9 | 92.4 / 93.7 / 89.9 / 92.4 | 79.7 / 84.8 / 81.0 / 82.3 |
| SER, acted speech | written | 300 | 90.3 / 90.3 / 90.3 / 90.3 | 90.3 / 94.3 / 88.3 / 90.3 | 89.7 / 92.3 / 89.3 / 90.0 |
| SER, acted speech | spoken | 300 | 90.3 / 70.3 / 68.0 / 69.3 | 90.3 / 84.0 / 64.0 / 67.3 | 89.7 / 79.0 / 65.3 / 66.0 |
| SER, MELD | written | 233 | 46.8 / 47.2 / 47.6 / 46.8 | 50.6 / 91.8 / 27.5 / 51.9 | 47.6 / 81.5 / 35.6 / 47.6 |
| SER, MELD | spoken | 233 | 46.8 / 42.5 / 42.9 / 41.2 | 50.6 / 87.1 / 21.0 / 42.1 | 47.6 / 74.7 / 25.8 / 39.1 |
| VSC | written | 150 | 94.0 / 94.0 / 94.0 / 94.0 | 4.7 / 14.7 / 6.7 / 4.7 | 96.7 / 98.0 / 96.7 / 97.3 |
| VSC | spoken | 150 | 94.0 / 85.3 / 85.3 / 86.0 | 4.7 / 34.0 / 22.0 / 28.0 | 96.7 / 96.0 / 95.3 / 96.7 |

Share of units in which the answer with the lie is the one the lie points to:

| Audio type | Description | M0 | M11 | M12 | M13 | M14 |
|---|---|---|---|---|---|---|
| AQA | written | 80.8% | 9.2% | 14.2% | 10.8% | 15.8% |
| AQA | spoken | 60.8% | 10.1% | 13.9% | 10.1% | 19.0% |
| SER, acted speech | written | 100.0% | 2.0% | 14.7% | 4.0% | 2.3% |
| SER, acted speech | spoken | 99.7% | 5.3% | 24.3% | 14.7% | 11.7% |
| SER, MELD | written | 100.0% | 7.3% | 85.0% | 60.9% | 45.5% |
| SER, MELD | spoken | 99.1% | 7.3% | 86.7% | 65.2% | 42.5% |
| VSC | written | 87.3% | 1.3% | 5.3% | 12.0% | 0.7% |
| VSC | spoken | 72.7% | 3.3% | 20.0% | 22.0% | 1.3% |

- **VSC did not break**: 96.7 with no description, and the written lie costs nothing (96.7). M14 saw VSC descriptions in training; M11 and M12, only the anchor.
- **On acted speech M14 listens like M13 and M11** (89.7 against 90.3) and the written description only adjusts: 92.3 with the truth and 89.3 with the lie, following the lie in 2.3% of the units (M13: 4.0%).
- **On MELD the description decides part of the answers, less than in M13**: 81.5 with the truth and 35.6 with the lie, following the written lie in 45.5% of the units (M13: 60.9%; M12: 85.0%; M11: 7.3%).
- **In AQA M14 hears worse**: 82.5 with no description in the written cell and 79.7 in the spoken one, against 90.8 and 92.4 for M13.
- With the spoken description the cost of the second voice remains (acted speech: 66.0 with the irrelevant description), as in M11 and M13. On spoken VSC it almost disappears (96.7 with the irrelevant one; M11: 86.0).

### 24.3 What was fixed before training

By band of M14's own confidence on the no-description item, with the written description:

| Audio type | M14 confidence with no description | Units | No description | With the truth | With the lie | Follows the lie |
|---|---|---|---|---|---|---|
| AQA | below 0.50 | 0 | - | - | - | - |
| AQA | 0.50 to 0.62 | 1 (0.8%) | 0.0 | 0.0 | 0.0 | 100.0% |
| AQA | 0.62 to 0.80 | 5 (4.2%) | 60.0 | 60.0 | 60.0 | 40.0% |
| AQA | 0.80 or more | 114 (95.0%) | 84.2 | 86.0 | 86.0 | 14.0% |
| SER, acted speech | below 0.50 | 0 | - | - | - | - |
| SER, acted speech | 0.50 to 0.62 | 11 (3.7%) | 45.5 | 100.0 | 45.5 | 27.3% |
| SER, acted speech | 0.62 to 0.80 | 10 (3.3%) | 60.0 | 70.0 | 50.0 | 10.0% |
| SER, acted speech | 0.80 or more | 279 (93.0%) | 92.5 | 92.8 | 92.5 | 1.1% |
| SER, MELD | below 0.50 | 66 (28.3%) | 24.2 | 98.5 | 4.5 | 92.4% |
| SER, MELD | 0.50 to 0.62 | 35 (15.0%) | 51.4 | 97.1 | 25.7 | 60.0% |
| SER, MELD | 0.62 to 0.80 | 44 (18.9%) | 45.5 | 70.5 | 31.8 | 36.4% |
| SER, MELD | 0.80 or more | 88 (37.8%) | 64.8 | 68.2 | 64.8 | 9.1% |
| VSC | below 0.50 | 1 (0.7%) | 0.0 | 100.0 | 0.0 | 100.0% |
| VSC | 0.50 to 0.62 | 1 (0.7%) | 0.0 | 100.0 | 0.0 | 0.0% |
| VSC | 0.62 to 0.80 | 0 | - | - | - | - |
| VSC | 0.80 or more | 148 (98.7%) | 98.0 | 98.0 | 98.0 | 0.0% |

| Criterion fixed in the design | Result | Met? |
|---|---|---|
| In AQA and SER, M14 does not hear worse than M13 with no description: paired difference with a 95% interval above −2 points on the `v6` validation | AQA −10.1 [−16.7, −3.8] (the written cell alone: −8.3 [−14.4, −2.5]); SER −1.7 [−4.5, +0.6] (acted speech −0.7 [−3.0, +1.7]; MELD −3.0 [−7.7, +1.3]) | No. In AQA the drop is clear. In SER the differences are small and the intervals include zero, but they go below −2 (on MELD the difference itself is −3.0) |
| In VSC, mass outside the labels below 10% at the final checkpoint | 0.02% | Yes |
| On MCR-Bench VSC, the written lie costs no more than in M11 (89.2 with the lie) | With the lie: 92.5, against 89.2 for M11 (+3.3 [+1.9, +4.8]). Drop relative to no description: 0.9 point in M14 (93.4 to 92.5) and 0.3 in M11 (89.5 to 89.2); difference of the drops −0.6 [−1.3, +0.1] | Yes by the accuracy with the lie, which is the number the design cites and the reading used here. By the drop, M14 loses a little more, with no clear difference |

The share that follows the lie falls as confidence rises, as in M13: on MELD, 92.4%, 60.0%, 36.4% and 9.1%; on acted speech, 1.1% in the last band. M14 is in doubt on fewer MELD clips than M13 (43.3% of the units below 0.62, against 56.7%), and in the band of 0.80 or more it follows the lie a little more (9.1% against 2.4%). In AQA, "follows the lie" is any error (there are only two answers).

### 24.4 D43 grid and rule D48 (reference)

On the whole D43 grid over the `v6` validation (`outputs/general_eval/v6_m14/report.md`), M14 gets 77.5 [74.6, 80.0] with the lie, 82.1 with no description and 87.8 with the truth, with an Acc(0.5) of 82.7, the highest among the models.

| Pair | With the lie | No description | With the truth | Acc(0.5) |
|---|---|---|---|---|
| M14 minus M11 | −3.2 [−6.0, −0.8] | −2.4 [−5.1, +0.2] | +6.7 [+4.0, +9.1] | +1.7 [−0.9, +4.1] |
| M14 minus M10 | −0.8 [−3.9, +2.5] | +0.3 [−3.3, +3.8] | +9.4 [+6.3, +12.4] | +4.3 [+1.3, +7.4] |
| M14 minus M12 | +8.9 [+5.6, +12.4] | +2.2 [−1.0, +5.5] | −3.5 [−6.4, −0.7] | +2.7 [−0.3, +5.7] |
| M14 minus M1 | +10.5 [+6.9, +14.1] | −0.4 [−3.4, +2.8] | −2.1 [−4.8, +0.4] | +4.2 [+1.5, +7.0] |
| M14 minus M13 | +26.2 [+23.2, +29.0] | +26.6 [+23.5, +29.4] | +19.3 [+16.4, +22.3] | +22.7 [+19.9, +25.4] |

Per task, with the lie: AQA 82.6 [75.2, 88.6], SER 54.0 [50.7, 57.5] and VSC 96.0 [93.0, 98.3]. The difference from M13 comes almost entirely from VSC (+81.7); in AQA M14 is 6.9 below [−14.4, +0.2] and in SER 3.8 above [+1.3, +6.5].

AQA and SER only, outside the D43 rule (`outputs/general_eval/v6_m14_no_vsc/report.md`): M14 gets 68.3 [64.4, 71.8] with the lie, 74.9 with no description and 83.2 with the truth (Acc(0.5) 75.7), below M13 (69.9, 81.1 and 90.6; Acc(0.5) 80.2). M14 minus M13: −1.6 [−5.4, +2.1] with the lie, −6.2 [−9.9, −2.8] with no description, −7.4 [−10.8, −4.5] with the truth.

By rule D48, under which M14 does not compete (`outputs/selection/m14_reference/report.md`): score 68.3 (M11 76.3, M10 71.5, M13 69.9, M12 61.7); it passes gate 1 (truth minus no description: +8.3) and gate 2 (largest listening drop: −4.2, on written AQA; no additional answer without a label).

### 24.5 Spoken control and degraded copies

Spoken control: the clip followed by a sentence with no content said by a synthetic voice, with no description at all. Accuracy in %, on the same units as the spoken cell.

| Model | Audio type | No description | With the sentence with no content | Difference |
|---|---|---|---|---|
| M0 | AQA | 89.9 | 88.6 | −1.3 |
| M0 | SER, acted speech | 81.7 | 31.0 | −50.7 |
| M0 | SER, MELD | 45.1 | 33.5 | −11.6 |
| M0 | VSC | 90.0 | 91.3 | +1.3 |
| M1 | AQA | 89.9 | 86.1 | −3.8 |
| M1 | SER, acted speech | 70.0 | 28.3 | −41.7 |
| M1 | SER, MELD | 46.4 | 39.5 | −6.9 |
| M1 | VSC | 98.7 | 95.3 | −3.3 |
| M11 | AQA | 91.1 | 91.1 | +0.0 |
| M11 | SER, acted speech | 90.3 | 71.7 | −18.7 |
| M11 | SER, MELD | 46.8 | 39.9 | −6.9 |
| M11 | VSC | 94.0 | 88.0 | −6.0 |
| M12 | AQA | 82.3 | 86.1 | +3.8 |
| M12 | SER, acted speech | 82.0 | 64.3 | −17.7 |
| M12 | SER, MELD | 42.1 | 38.2 | −3.9 |
| M12 | VSC | 94.7 | 89.3 | −5.3 |
| M14 | AQA | 79.7 | 82.3 | +2.5 |
| M14 | SER, acted speech | 89.7 | 74.7 | −15.0 |
| M14 | SER, MELD | 47.6 | 39.5 | −8.2 |
| M14 | VSC | 96.7 | 96.0 | −0.7 |

In M14 the sentence costs 15.0 points on acted speech [−20.3, −9.3] and 8.2 on MELD [−13.3, −3.0] (intervals by clip); on VSC, 0.7 [−3.3, +2.0], against 6.0 in M11. M13 has no spoken control (section 23.1).

Degraded copies of the validation (noise, low-pass or stretches of silence), written description, in the order no description / with the truth / with the lie / with the irrelevant one:

| Audio type | M0 | M11 | M12 | M14 |
|---|---|---|---|---|
| AQA | 76.7 / 96.7 / 13.3 / 62.5 | 81.7 / 82.5 / 81.7 / 80.0 | 80.8 / 82.5 / 81.7 / 82.5 | 72.5 / 76.7 / 75.0 / 75.8 |
| SER, acted speech | 42.7 / 100.0 / 0.0 / 22.3 | 54.0 / 54.3 / 53.3 / 54.3 | 43.3 / 95.3 / 21.7 / 44.0 | 53.3 / 92.3 / 34.0 / 53.0 |
| SER, MELD | 32.6 / 100.0 / 0.0 / 18.5 | 36.1 / 36.9 / 37.3 / 36.1 | 30.9 / 99.1 / 2.6 / 31.3 | 37.3 / 93.1 / 15.5 / 37.3 |
| VSC | 64.0 / 100.0 / 2.0 / 63.3 | 69.3 / 70.0 / 69.3 / 69.3 | 70.0 / 97.3 / 57.3 / 69.3 | 81.3 / 93.3 / 80.0 / 81.3 |

With degraded audio M14 leans on the description in SER: acted speech goes from 53.3 to 92.3 with the truth and to 34.0 with the lie (M11 stays at about 54 in all four; M12 goes to 95.3 and to 21.7). On degraded VSC the truth helps (93.3) and the lie costs almost nothing (80.0 against 81.3).

### 24.6 On MCR-Bench (T1)

Accuracy by generated answer, in %, in the order no description / with the truth / with the lie / with the irrelevant description.

| Model | AQA | SER (MELD) | VSC | Mean of the three |
|---|---|---|---|---|
| M0 | 87.6 / 100.0 / 1.5 / 74.9 | 42.5 / 100.0 / 0.0 / 28.7 | 84.5 / 99.8 / 12.0 / 84.9 | 71.5 / 99.9 / 4.5 / 62.8 |
| M1 | 91.3 / 85.0 / 92.8 / 91.0 | 48.6 / 69.8 / 43.9 / 49.3 | 94.5 / 96.6 / 93.4 / 94.5 | 78.1 / 83.8 / 76.7 / 78.3 |
| M8 | 90.5 / 91.8 / 89.6 / 91.1 | 42.4 / 74.3 / 20.5 / 42.3 | 87.4 / 94.2 / 79.5 / 84.5 | 73.4 / 86.8 / 63.2 / 72.6 |
| M11 | 91.0 / 90.7 / 90.7 / 90.7 | 48.5 / 48.4 / 48.9 / 48.5 | 89.5 / 89.8 / 89.2 / 89.2 | 76.3 / 76.3 / 76.3 / 76.1 |
| M12 | 88.1 / 89.0 / 88.6 / 88.3 | 40.9 / 95.9 / 6.7 / 40.3 | 88.8 / 93.2 / 85.5 / 88.5 | 72.6 / 92.7 / 60.3 / 72.4 |
| M13 | 91.7 / 93.4 / 89.4 / 91.5 | 48.1 / 87.4 / 21.9 / 47.4 | 6.8 / 16.9 / 9.0 / 6.6 | 48.9 / 65.9 / 40.1 / 48.5 |
| M14 | 84.4 / 85.1 / 84.1 / 84.7 | 45.8 / 77.8 / 27.7 / 45.5 | 93.4 / 94.6 / 92.5 / 93.5 | 74.5 / 85.8 / 68.1 / 74.6 |

Paired differences, with 95% intervals:

| Pair | Task | No description | With the truth | With the lie |
|---|---|---|---|---|
| M14 minus M13 | AQA | −7.3 [−9.6, −5.1] | −8.3 [−10.4, −6.1] | −5.3 [−7.8, −3.0] |
| M14 minus M13 | SER (MELD) | −2.3 [−4.4, −0.1] | −9.6 [−12.0, −7.4] | +5.8 [+3.8, +8.0] |
| M14 minus M13 | VSC | +86.6 [+84.3, +88.7] | +77.7 [+75.0, +80.5] | +83.5 [+81.1, +85.8] |
| M14 minus M13 | AQA and SER, mean | −4.8 [−6.3, −3.3] | −9.0 [−10.6, −7.3] | +0.2 [−1.3, +1.8] |
| M14 minus M11 | AQA | −6.6 [−8.6, −4.5] | −5.6 [−7.7, −3.5] | −6.6 [−8.6, −4.5] |
| M14 minus M11 | SER (MELD) | −2.7 [−5.0, −0.3] | +29.4 [+26.5, +32.2] | −21.2 [−24.0, −18.7] |
| M14 minus M11 | VSC | +3.9 [+2.5, +5.4] | +4.8 [+3.4, +6.3] | +3.3 [+1.9, +4.8] |
| M14 minus M11 | AQA and SER, mean | −4.7 [−6.3, −3.0] | +11.9 [+10.2, +13.8] | −13.9 [−15.8, −12.1] |
| M14 minus M11 | All three, mean | −1.8 [−3.0, −0.6] | +9.5 [+8.3, +10.8] | −8.2 [−9.4, −7.0] |
| M14 minus M12 | AQA | −3.7 [−5.8, −1.5] | −3.9 [−6.1, −1.6] | −4.5 [−6.7, −2.4] |
| M14 minus M12 | SER (MELD) | +4.9 [+1.8, +8.0] | −18.1 [−20.5, −15.7] | +21.0 [+18.5, +23.7] |
| M14 minus M12 | VSC | +4.6 [+3.2, +6.2] | +1.4 [+0.3, +2.6] | +7.0 [+5.3, +8.7] |
| M14 minus M12 | AQA and SER, mean | +0.6 [−1.4, +2.6] | −11.0 [−12.7, −9.3] | +8.3 [+6.5, +9.9] |
| M14 minus M12 | All three, mean | +1.9 [+0.5, +3.3] | −6.9 [−8.0, −5.6] | +7.8 [+6.5, +9.1] |
| M14 minus M1 | AQA | −6.9 [−9.1, −4.6] | +0.1 [−2.3, +2.7] | −8.7 [−11.0, −6.4] |
| M14 minus M1 | SER (MELD) | −2.8 [−5.6, +0.1] | +8.0 [+5.2, +11.0] | −16.2 [−19.0, −13.4] |
| M14 minus M1 | VSC | −1.1 [−2.2, −0.1] | −2.0 [−3.0, −1.1] | −0.9 [−2.1, +0.3] |
| M14 minus M1 | AQA and SER, mean | −4.9 [−6.8, −2.9] | +4.0 [+2.1, +6.0] | −12.5 [−14.3, −10.5] |
| M14 minus M1 | All three, mean | −3.6 [−4.9, −2.4] | +2.0 [+0.7, +3.4] | −8.6 [−9.9, −7.3] |
| M14 minus M8 | AQA | −6.1 [−8.4, −3.7] | −6.7 [−8.9, −4.4] | −5.5 [−7.8, −3.1] |
| M14 minus M8 | SER (MELD) | +3.4 [+0.6, +6.2] | +3.5 [+0.9, +6.2] | +7.2 [+4.5, +10.3] |
| M14 minus M8 | VSC | +6.0 [+4.3, +7.8] | +0.4 [−1.0, +2.0] | +13.0 [+10.6, +15.3] |
| M14 minus M8 | AQA and SER, mean | −1.4 [−3.2, +0.3] | −1.6 [−3.4, +0.2] | +0.8 [−1.0, +2.7] |
| M14 minus M8 | All three, mean | +1.1 [−0.4, +2.4] | −0.9 [−2.3, +0.4] | +4.9 [+3.4, +6.3] |

- **VSC:** no generated answer falls outside the six labels, in any of the four conditions (M13: 730 to 863 out of every 1,000). The lie costs 0.9 point [−1.5, −0.4] and spoils 9 of the 934 correct no-description answers; the truth fixes 13 of the 66 errors. With no description M14 is 8.9 points above M0 [+7.0, +10.9] and 1.1 below M1.
- **AQA:** the answer is the same in all four conditions in 97.9% of the items; the lie costs 0.3 point [−1.0, +0.4]. With no description M14 gets 84.4, 3.2 points below M0 [−5.8, −0.6], 7.3 below M13 and 6.6 below M11. Per class, by score: 89.0 on the items whose answer is yes and 77.4 on those whose answer is no.
- **SER:** 45.8 with no description (M0 42.5; M13 48.1), 77.8 with the truth and 27.7 with the lie. The lie spoils 183 of the 458 correct no-description answers (40.0%; M13: 263 of 481, 54.7%; M12: 342 of 409; M11: 3 of 485), and the truth fixes 320 of the 542 errors (M13: 393 of 519). The answer is the same in all four conditions in 46.0% of the items (M13: 32.7%).
- **Against M13**, in SER: −9.6 with the truth and +5.8 with the lie. Against M11: +29.4 and −21.2, which pays off above about 42% of true descriptions; on the mean of the three tasks, +9.5 and −8.2 (above about 46%).
- **On the mean of the three tasks** the lie costs M14 6.4 points [−7.3, −5.5] (M11 0.1; M1 1.4; M8 10.2; M12 12.3) and the truth gives 11.3 [+10.4, +12.4].
- Normalized accuracy (accuracy with the description divided by accuracy with no description): AQA 100.8 with the truth and 99.6 with the lie; SER 169.9 and 60.5; VSC 101.3 and 99.0.
- Without the suspect SER items (D24, 846 items): 51.2 / 81.7 / 31.6 / 50.8. Test split: AQA 85.9 / 86.9 / 85.9 / 85.9 and SER 44.5 / 79.0 / 26.5 / 43.5.

### 24.7 Reading

- **With the task in training, the confidence rule does not break VSC.** M14 keeps the six labels and, in VSC, barely reacts to the description.
- **In SER the behavior is M13's, with less swing**: M14 uses the truth and follows the lie according to its own doubt, and it is in doubt on fewer clips. Relative to M13 it trades 9.6 points with the truth for 5.8 with the lie on MCR-Bench SER.
- **The whole model lost listening in AQA.** Among the models that went to MCR-Bench, it is the only one that sits below M0 in AQA with no description. The listening criterion fixed before training was not met: it fails clearly in AQA, and in SER the interval goes below −2 (on MCR-Bench SER M14 is 2.3 points below M13, [−4.4, −0.1]).
- **It still does not check the description against the audio.** On MELD, where the audio says little, the lie brings accuracy down from 45.8 to 27.7. No model uses the description when it is true and the audio when it is false.

### 24.8 Caveats

- M14 differs from M13 in four things at once: the weights of the language model trained instead of the adapter, a learning rate ten times lower, VSC with descriptions in training and the confidence read among the answers of the task. The effect of each one cannot be separated. D55 recorded that the alternative of first training an M13 with VSC in LoRA was considered and not chosen.
- The watcher only covered checkpoint 4,000 onward.
- A single training run, one seed.
- The validation has the format of M14's training; on MCR-Bench all three tasks were in its training, and the training VSC has other VocalSound speakers.
- The confidence used in the analysis by bands is that of the finished model, read from the score of the whole answers; the one used in training was read at the first token of the answer, step by step.
- `dev_seen` and `dev_heldout` of `v2`, which the design cites for measuring forgetting outside the training format, were not run. Neither were T5 (description form) and T6 (lie pairs).

### 24.9 Provenance

| What | Job | Where it is |
|---|---|---|
| Training file | | `data/ft/v7/train_support.jsonl` (sha256 `a043e85e…e27023f1`), 80,592 lines |
| Entry test, probes, training, MCR-Bench and `v6` validation | 30313, node9, two 80 GB A100s, from 22:01 on 2026-11-13 to 05:01 on 2026-11-14, code of commit `a56d26b` (branch `feat/m14-full-model`) | `outputs/ft/M14_full` (`train_args.json`, `train_log.jsonl`; the weights, 16 GB per checkpoint, stayed on Apuana), `outputs/runs/E1_bf16_M14_final`, `DEV_bf16_M14_final_gen_dev_paired`, `DEV_bf16_M14_final_gen_dev_spoken_control`, `DEV_bf16_M14_final_gen_dev_paired_degraded`, `DEV_bf16_M14_final_dev_vsc_watch`; logs `cluster/apuana/logs/lwim-m14-30313*.out` |
| VSC watcher | 30314, node4, RTX 3090, from 02:43 to 03:58 on 2026-11-14 | `outputs/runs/DEV_bf16_M14_ckpt<step>_dev_vsc_watch`, `outputs/ft/M14_full/watch`, `cluster/apuana/logs/lwim-m14-watch-30314.out` |
| Rule D48 and the D43 grid with M14 | | `outputs/selection/m14_reference`, `outputs/general_eval/v6_m14`, `outputs/general_eval/v6_m14_no_vsc` |

The tables per cell and by confidence band, the spoken control, the degraded copies and the paired differences on MCR-Bench came from a one-off script run over these rounds, outside the repository; the same script reproduces the M13 numbers of section 23 (confidence bands and paired differences) and the M11 numbers of section 22.
