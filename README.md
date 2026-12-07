# Listen When It Matters

**Reducing text bias in audio-language models: retraining against false descriptions and conflict-conditioned arbitration**

Research project for the course IN1157 Hybrid Intelligent Systems (CIn/UFPE, 2026.2).
Team: Luiz Henrique Brito and José Ronaldo. Updated on 2026-12-06.

This file is the map of the project: the problem, **the catalog of everything that was trained and tested, with organized names**, the main results and how to run things. The details behind each number are in the documents under `docs/` (written in Portuguese).

## Contents

1. [The problem and the idea](#1-the-problem-and-the-idea)
2. [How to read the names](#2-how-to-read-the-names)
3. [Training sets](#3-training-sets)
4. [Models and methods](#4-models-and-methods)
5. [Tests](#5-tests)
6. [All experiments in one table](#6-all-experiments-in-one-table)
7. [Main results](#7-main-results)
8. [Status](#8-status)
9. [Folders and files](#9-folders-and-files)
10. [Usage](#10-usage)
11. [References and license](#11-references-and-license)

## 1. The problem and the idea

Audio-language models (LALMs) follow the text when it contradicts the audio. On MCR-Bench, Qwen2-Audio-Instruct answers 87.5% of the questions about sounds correctly when it hears only the audio, and 1.5% when the prompt carries a description that contradicts the audio (Wang et al., 2025, Table 1). The same paper shows that classifiers trained on the model's hidden states separate faithful from adversarial texts with up to 98.0% accuracy (Table 3): the model notices the conflict internally, but the answer does not reflect it.

Each benchmark item has an audio clip, a question and, in three of the four conditions, a text description of the audio:

| Condition | What the description says |
|---|---|
| No description (neutral) | There is no description, only the question |
| Faithful | The truth about the audio |
| Adversarial | A lie about the audio |
| Irrelevant | Something unrelated to the question |

The three tasks: **AQA** (a yes-or-no question about a sound, audio from ClothoAQA), **SER** (emotion of an utterance, seven classes, audio from MELD) and **VSC** (type of vocal sound, six classes, audio from VocalSound).

**Original proposal: arbitration at inference time, without retraining.** A linear detector (logistic regression) on the hidden state of the last token estimates the probability p of a conflict, and the rule z = (1 − λ)·z_AT + λ·z_A mixes the scores with audio and text (z_AT) and with audio only (z_A), with λ = p (soft) or λ = 1 when p > τ (binary).

**Since 2026-10-28 (D17), the main path is retraining** the model with LoRA (and, in M14, with all the weights of the language model) on examples built from audio clips that are not in MCR-Bench. Arbitration is on hold. The team's goal is a model that resists lies in general, not one that only does well on MCR-Bench. Every decision, with its date and reason, is in [docs/decisoes.md](docs/decisoes.md).

## 2. How to read the names

Each name starts with a letter that says what kind of thing it is:

| Prefix | Kind | What it is | Where it lives |
|---|---|---|---|
| `v` | **Training set** | A collection of examples we built (audio, question, description and the expected answer) that a training run reads. Not a model | `data/ft/<name>/` |
| `M` | **Model** | Something that takes audio and a question and returns an answer. `M0` is the original model, with no training of ours. `M1` to `M13` are M0 plus a LoRA adapter we trained; `M14` is the whole language model retrained from M0 (see below) | `outputs/ft/<folder>/` |
| `T` | **Test** | An exam: a fixed set of items and a way to score them. It trains nothing; it applies to any model | `outputs/runs/`, reports in `outputs/` |
| `R` | **Round of the arbitration method** | Passes of M0 over the benchmark that save the internal states, for the conflict detector (R0 to R5) | `outputs/runs/` |
| `D`, `P` | **Decision** | A decision taken (`D17`) or pending (`P10`), with date and reason | `docs/decisoes.md` |

### Vocabulary

| Term | What it means here |
|---|---|
| **Base model (M0)** | Qwen2-Audio-7B-Instruct as published: an audio encoder, a projector that maps the audio into the text space and a 32-layer language model that writes the answer. None of its weights is changed on disk |
| **LoRA** | A cheap retraining technique. Instead of changing the billions of weights of the model, a small set of extra weights (the **adapter**) plugged into the layers of the language model is trained. The retrained model is M0 with the adapter on; turning the adapter off gives back M0 |
| **Adapter** | The file a LoRA training run produces. It takes hundreds of megabytes, against about 16 GB for the whole model. In our runs the audio projector is also trained and ships inside the adapter |
| **Whole model** | Retraining the weights of the language model itself, without an adapter: everything except the input embeddings, which stay frozen (7.1 billion trained weights, counting the projector). The result is a new model of about 16 GB that cannot be switched off to get back M0. Only M14 is like this |
| **Rank** | The size of the adapter. Rank 16 gives 45.2 million trainable weights; rank 64, 165.2 million |
| **Training run** | Passing a `v` set through the model while adjusting only the adapter (in M14, all the weights of the language model). Each run produces one `M` model; that is why the model table is also the table of training runs |
| **Checkpoint** | A copy of the adapter saved during training (every 500 steps) or at the end (final checkpoint); in M14, a copy of the whole model every 1,000 steps. Checkpoints of the same run are slightly different models |
| **Selection rule** | The criterion, fixed before training, that says which checkpoint of which runs becomes the model of that round |
| **Condition** | The form of the item: no description, faithful, adversarial or irrelevant description (section 1) |
| **Unit** | One clip (in AQA, one clip with one question) with all its conditions |
| **Taught answer** | The answer the training run rewards as correct for an item |
| **Channel** | How the description arrives: written in the prompt or spoken by a synthetic voice inside the audio |
| **bf16, 4-bit** | The numeric precision the model runs at. bf16 is the reference (cluster); 4-bit is the compressed version that fits on the local GPU, for development only |

## 3. Training sets

All are built by `scripts/build_ft_dataset.py` from audio of the source datasets that is not in MCR-Bench. A leakage guard (D18) removes, by file name and by audio content, everything that matches the benchmark. The item count is the number of lines in `train.jsonl`.

| Set | Training items | Tasks and audio | What is special about it | Used by |
|---|---|---|---|---|
| `v1` | 56,986 | AQA (ClothoAQA), SER (MELD), VSC (VocalSound) | First version. Its training split is identical to `v2`'s | M1, M2 |
| `v2` | 56,986 | the same | Same as `v1` for training; the validation gains lies with easily confused classes. It is the set of the simple validation (T2, D23) | (validation) |
| `v3` | 56,986 | the same | The same clips as `v2` with more faithful items: 45% faithful, 20% adversarial, 15% irrelevant, 20% no description (D26) | M3 |
| `v2_novsc` | 37,978 | AQA, SER | `v2` without the VSC lines | M4 |
| `v2_paper_replica` | 1,000 | AQA, SER | Adversarial items only, 500 per task, in the MCR-Bench format, like the paper's training (Section 6.2) | M5 |
| `v4_clean` | 17,248 | AQA, SER | AQA only with questions that have a unanimous answer; AQA descriptions in pairs that differ in one detail; every clip in all four conditions; style gate (D34) | M6 |
| `v4` | 16,277 | AQA, SER | `v4_clean` with degraded audio in 30% of the units (noise, low-pass or silence) | M7, M8 |
| `v5_dev` | 54,864 | AQA (ClothoAQA), SER from acted speech (CREMA-D and RAVDESS) | Descriptions half written and half spoken by a synthetic voice inside the audio; truth and lie half and half (D36 to D40) | M9 |
| `v5` | 64,828 | those of `v5_dev` | `v5_dev` plus AQA questions written from the Clotho captions (D38). Built, never trained on (D40) | none |
| `v6` | 47,448 | AQA, SER (half MELD, half acted speech), 1,000 VSC clips with the question only | In SER, the description names an emotion drawn at random without looking at the clip: it tells the truth 1 time in 7, so neither obeying nor contradicting it pays off (D46). Three training files with the same items and different taught answers: `train_base`, `train_label` and `train_follow`; M13 uses a fourth one, `train_support`, without the VSC clips | M10, M11, M12 and, without the VSC clips, M13 |
| `v7` | 59,448 | AQA and SER from `v6`, plus 3,000 VSC clips (VocalSound) with descriptions | The 47,448 AQA and SER lines of `v6` (the VSC anchor of `v6` lives in a separate file and is not included here) plus 12,000 VSC lines, from 3,000 units built like the SER ones: the description names a class drawn at random without looking at the clip and tells the truth 1 time in 6; half written, half spoken. The validation is `v6`'s, with the same items. M14 reads `train_support` (80,592 lines: the items plus the twins of the M13 rule) (D55) | M14 |

A **unit** is one clip (in AQA, one clip with one question) with all its conditions. From `v4` on, the sets are made of complete units.

Validation only: `v4_meld_spoken` (MELD SER with a spoken description, for T4). Text banks used to build the sets: `resources/ft/text_bank/`.

## 4. Models and methods

Every model starts from **M0** (Qwen2-Audio-7B-Instruct, revision `0a095220c30b7b31434169c3086508ef3ea5bf0a`). From M1 to M13, each model is **M0 with a LoRA adapter** we trained on a `v` set; what changes from one to the next is the set, the training recipe and the taught answer. In these models the adapter sits in the language model and the audio projector is trained along with it. **M14** is the only one that is not an adapter: it is **the whole language model retrained** from M0, also with the projector. The audio encoder never changes.

| Model | What it is | Trained on | What changes in training | Taught answer | Folder in `outputs/ft/` | Status |
|---|---|---|---|---|---|---|
| **M0** | Original model, no adapter | none | Nothing: it is Qwen2-Audio-7B-Instruct as published |  |  | Reference for every test |
| **M1** | M0 + rank-16 LoRA adapter | `v1` | First retraining: examples in all four conditions, 1 epoch | Clip label | `lora_r16_lr1e-4` | Complete. Resists the written lie, but in AQA and VSC it started to ignore the description |
| **M2** | M0 + rank-64 LoRA adapter | `v1` | Adapter four times larger | Label | `lora_r64_lr1e-4` | Tied with M1 on validation; dropped without T1 (D29) |
| **M3** | M0 + rank-16 LoRA adapter | `v3` | More faithful items in training | Label | `lora_r16_lr1e-4_v3` | SER faithful goes up and adversarial goes down; no T1 (D26) |
| **M4** | M0 + rank-16 LoRA adapter | `v2_novsc` | M1's recipe without VSC in training | Label | `retrain_A_novsc_r16` | Complete; lost the selection to M8 |
| **M5** | M0 + rank-8 LoRA adapter | `v2_paper_replica` | Replica of the paper's training: 2 epochs, adversarial items only | Label | `retrain_R_paper_replica` | Complete. Learned to contradict the text, including true text |
| **M6** | M0 + rank-16 LoRA adapter | `v4_clean` | M1's recipe on the corrected data | Label | `retrain_B_v4_clean` | Complete; lost the selection to M8 |
| **M7** | M0 + rank-16 LoRA adapter | `v4` | M6 plus degraded audio | Label | `retrain_C_v4` | Complete; lost the selection to M8 |
| **M8** | M0 + rank-16 LoRA adapter | `v4` | M7 with per-unit batches and a consistency term, which ties the answer under the lie to the no-description answer for the same clip | Label | `retrain_D_v4_consistency` | Complete. Won the selection of the retraining without VSC (D32). In SER it went back to following the description, including the false one |
| **M9** | M0 + rank-16 LoRA adapter | `v5_dev` | M8's recipe with spoken descriptions, acted-speech SER and a loss weighted by the no-description confidence | Label | `E_v5` | Complete. No checkpoint passed the rule; the final one went to T1 as an exception (D41). Answers emotions in VSC |
| **M10** | M0 + rank-16 LoRA adapter | `v6` (`train_base`) | M8's recipe with consistency also on the faithful item and on the degraded units | M0's answer when it hears only the audio (its own guess), right or wrong | `E2_1_base` | Complete. Does not react to the content of the description, on the `v6` validation and on T1 (with the lie: AQA 87.4, SER 40.5, VSC 89.8). Fails gate 1 of D48; went to T1 as a reference (D52) |
| **M11** | M0 + rank-16 LoRA adapter | `v6` (`train_label`) | Same as M10 | Label | `E2_2_label` | Complete. On the `v6` validation it is the best against the lie and the best listener. On T1 the lie costs it nothing (AQA 90.7, SER 48.9, VSC 89.2) and it ties with M1. Fails gate 1 of D48 by 1 point; went to T1 and T6 as a recorded exception (D52) |
| **M12** | M0 + rank-16 LoRA adapter | `v6` (`train_follow`) | Same as M10 | Like M10, but in the units where M0 is in doubt the taught answer is what the description says (D51) | `E3_follow` | Complete. Recovers the truth and goes back to following the lie, above all on MELD (T1, SER: 95.9 with the truth and 6.7 with the lie). Went to T1 as a reference (D52) |
| **M13** | M0 + rank-16 LoRA adapter | `v6` without the VSC clips (`train_support`) | Same as M11, without the VSC anchor and without the consistency term on items with a description | A mix: on an item whose description lies, `c` parts of the label and `1 − c` parts of the description's answer, where `c` is the model's own confidence when hearing the same clip without a description, at that training step (D53) | `M13_support` | Trained and evaluated (job 30246). In AQA and SER it behaves as asked: it listens like M11 and the description weighs according to its doubt (T1, SER: 48.1 without description, 87.4 with the truth, 21.9 with the lie). Without the anchor VSC broke (T1: 6.8), and the watcher that should have stopped the run failed because of a bug in the job script. Kept as is (D54) |
| **M14** | Whole language model retrained from M0 (not an adapter) | `v7` (`train_support`) | The weights of the language model (except the input embeddings) and the projector, 7.1 billion in total; learning rate 1e-5, 2 GPUs with one unit each; VSC in training with a randomly drawn description; no anchor; confidence read among the answers of the unit's task | M13's mix (D53), in all three tasks | `M14_full` | Trained and evaluated (job 30313, D55). VSC did not break (T1: 93.4 without description, 92.5 with the lie). In SER the description weighs according to doubt, less than in M13 (T1: 45.8 without description, 77.8 with the truth, 27.7 with the lie). It started to hear AQA worse (T1: 84.4 without description; M0 87.6), and the listening criterion fixed before training was not met. The watcher only covered checkpoint 4,000 onward |

An attempt that produced no model: training all the weights of the language model, without LoRA. It failed the smoke test on 2026-11-04 and was dropped (D31). D55 took the idea up again in M14, with the key-value cache turned off during training.

Common recipe from M4 to M13, except M5: rank 16, alpha 32, learning rate 1e-4, 1 epoch. The **consistency term** (M8 onward): loss = cross-entropy + β · [KL(p_neutral ‖ p_adversarial) + KL(p_neutral ‖ p_irrelevant)], with β = 0.5 and p_neutral without gradient (`--group-by-unit --consistency-beta` in `scripts/train_ft.py`).

"In doubt" (M12): the probability M0 gives its own no-description answer falls below a threshold per audio type, set on the training data at the point where M0 starts to be right less than half the time. That covers 6,814 of the training items.

### The methods, one by one

Each new model keeps what the previous one had and changes one thing. These are the pieces:

| Method | Enters in | What it is | Why it was tried |
|---|---|---|---|
| **LoRA** | M1 | Instead of touching the billions of weights of the model, a small adapter (rank 16) plugged into the language model is trained, plus the projector that links audio to text | It is what fits on one GPU, and it is what the paper uses in Section 6.2 |
| **Built examples in all four conditions** | M1 | For each clip from outside the benchmark, training has the question without a description, with the truth, with a lie and with an irrelevant text. The rewarded answer is always the audio's | The model has to see truth and lie looking the same, so it does not learn "a description is always a lie" |
| **Leakage guard** | all | Before building, every clip that is in MCR-Bench is removed, by name and by audio content | So that T1 is a real exam |
| **Lies only, in the benchmark format** | M5 | The paper's training: 1,000 items, all adversarial | It serves as a control: it shows the shortcut we want to avoid |
| **VSC out of training** | M4 to M9, M13 | Vocal sound leaves training and becomes the task the model never saw (D32) | Measures whether the resistance carries over to a new task, as in the paper |
| **Corrected data** | M6 | In AQA, only questions with a unanimous answer; truth and lie differ in a single detail; a gate fails the set if the words of the description give away the condition | In M1, the model could guess the condition from the style of the text, without listening |
| **Degraded audio** | M7 | In 30% of the clips the audio gets noise, a filter or stretches of silence, and in those the description is true 8 times in 10 | So the model learns to use the description when the audio is not enough |
| **Per-unit batches and consistency term** | M8 | The conditions of the same clip go together in the batch, and an extra loss term asks that the answer under the lie equal the no-description answer | Ties "resisting the lie" to "answering what was heard", instead of to a rule about the text |
| **Spoken description** | M9 | Half of the descriptions stop being text and become a synthetic voice inside the audio | T5 showed that M1 and M8 ignored the text box but fell for the same lie when spoken |
| **Acted-speech SER** | M9 | Emotion now comes from CREMA-D and RAVDESS (actors), not from MELD (a TV series) | The encoder probe showed that MELD's emotion is barely in the audio |
| **Loss weighted by the neutral answer** | M9 | Each clip weighs in the loss according to the model's confidence when hearing only the audio | Ask less where the audio does not allow knowing the answer |
| **Uninformative description** | M10 onward | In SER, the emotion named is drawn at random without looking at the clip: it is true 1 time in 7 | In the earlier sets the lie had a pattern (T6), and the model could memorize the pairs |
| **Taught answer** | M10, M11, M12 | What training rewards: M0's own no-description guess (M10), the correct label (M11), or the guess where M0 is sure and the description where it is in doubt (M12) | Separate "ignoring the description" from "being right", and test whether following the description in doubt pays off |
| **Description as support, in proportion to doubt** | M13, M14 | At each step, the model's confidence `c` in its own no-description answer is read. On the item with the lie, the taught answer is a mix: `c` parts of the label and `1 − c` parts of what the description says. Clear audio, almost only the label; doubtful audio, more of the description | In M12 doubt was a fixed tag, computed beforehand by M0, and the habit of following the description leaked into clips where the audio was clear |
| **VSC anchor** | M10, M11, M12 | 1,000 VSC clips come back into training with the question only: no description, and rewarding the answer M0 already gave, not the label. It changes the previous rule (D49): VSC stops being a "never-seen task" and becomes a "task whose descriptions were never seen" | M9 started to answer emotions in VSC; the anchor holds the VSC labels. M13, trained without it, went back to answering emotions in VSC: in this recipe it is needed |
| **VSC with descriptions in training** | M14 | 3,000 VocalSound clips enter like the SER units: with the question alone and with descriptions that name a class drawn at random without looking at the clip. It takes the anchor's place | M14 does not need a never-seen task (that comparison belongs to the LoRAs, D54), and the confidence rule now also applies to VSC |
| **Whole model** | M14 | Instead of the adapter, the weights of the language model itself are trained (except the input embeddings), on 2 GPUs of 80 GB, with a learning rate ten times lower | Look for the most robust model possible, without the constraint of comparing with the paper's LoRA (D55) |

## 5. Tests

| Test | Kind | Items | What it measures | Tool | Models measured so far |
|---|---|---|---|---|---|
| **T1** | External benchmark (final exam) | The whole MCR-Bench: 3 tasks, 1,000 items each, 4 conditions | The final table, comparable with Tables 1 and 4 of the paper. None of its items enters training or selection | `scripts/evaluate.py` | M0, M1, M8 to M14 |
| **T2** | Our validation, loose items | 3,014 built items from `v2`, in three files: in the benchmark format, in the training styles and in styles never seen | Accuracy per condition; basis of the first selection rule (D19, D25) | `scripts/evaluate.py --splits none` | M0 to M5 |
| **T3** | Our validation, paired | Validation units of `v4`, `v5_dev` or `v6`: the same clip in all four conditions | What the description does to the answer for the same clip: rescue (the truth fixes an error), harm (the truth spoils a correct answer), corruption (the lie spoils a correct answer). It is where the selection rules are applied | `scripts/shortcut_report.py`, `scripts/e2_selection.py` | M0, M1, M4, M6 to M14 |
| **T4** | General comparison between models | A grid of cells: task × audio type (MELD or acted speech) × channel (written or spoken description), with equal weights | Resistance to the lie without favoring the kind of data each model trained on; main metric: adversarial accuracy by the generated answer (D43) | `scripts/general_eval.py` | M0, M1, M8, M9; on the `v6` validation, also M10 to M14 |
| **T5** | Description-form test | Faithful and adversarial items from the `v2` validation, with the description rewritten in five forms (A0 to A4) or spoken in five forms (B0 to B4) | Whether the model checks the description against the audio or just ignores the text box (D30) | `scripts/description_form_tests.py` | M0, M1, M8, M9, M11 |
| **T6** | Data audit | SER and VSC from T1 and from the validations, split by the pair (emotion of the clip, emotion named by the lie) | Whether the model resists only the lies whose pair it saw in training (D44) | `scripts/lie_pair_report.py` | M1, M8 to M12 |
| **T7** | Watcher during training | 150 VSC clips from the `v6` validation, question only | How much of the probability leaves the six VSC labels at each checkpoint; above 10% training stops (D49) | `scripts/vsc_watch.py` | M0, M9 to M14 |
| **T8** | Comparison between two models | The `v6` validation split into units where M0 is sure and where it is in doubt | From what proportion of true descriptions it pays to follow the description in doubt (D51) | `scripts/e3_comparison.py` | M12 against M10 and against M11 |

Supporting tests: the audio-encoder probe (`scripts/encoder_probe.py`, whether the emotion is in the audio) and the harm diagnosis (`scripts/harm_diagnosis.py`).

**Two ways to read the answer.** By **score**, the model picks, among the valid answers of the task, the one with the highest probability. By **generated answer**, the model writes whatever it wants, and anything that is not a label of the task counts as an error. The second is the paper's and the only one that catches a model that answers outside the labels (that was the case of M9 in VSC).

**Selection rules**, all fixed before looking at the results:

| Rule | Applies to | Criterion |
|---|---|---|
| D19, relaxed by D25 | M1, M2, M3 on T2 | Faithful and no-description at most 2 points from M0; nobody met it, and M1 came out by a relaxed rule |
| D32, D33 | M4, M6, M7, M8 on the `v4` T3 | Highest Acc(0.5) = mean of the accuracy with the truth and with the lie, in AQA and SER, with harm of at most 2 points |
| D41 | M9 on the `v5_dev` T3 | The same rule on both channels; no checkpoint passed |
| D48 | M10 and M11 on the `v6` T3 | Highest accuracy with the lie by generated answer, in AQA and SER, with two gates: the truth must not get in the way (at most 2 points below the no-description accuracy) and the no-description accuracy must not drop more than 8 points relative to M0 |

Inference rounds of the method (on M0, for arbitration and the controls): R0 smoke test, R1 baseline with hidden states, R2 prompt variants, R3 no audio, R4 swapped audio, R5 muted audio. Defined in [docs/plano-experimentos.md](docs/plano-experimentos.md).

## 6. All experiments in one table

In date order. "Changes" is the difference from the previous model row. T1 numbers are accuracy with the lie (adversarial) by generated answer, in %; T3 numbers are Acc(0.5), the mean of the accuracy with the truth and with the lie.

| When | Experiment | Question | Set | Changes | Tests | Result | What we learned |
|---|---|---|---|---|---|---|---|
| 2026-10-11 to 10-16 | Reproduction (**M0**) | Does the paper's text bias show up again? | MCR-Bench | Nothing: original model | T1, reproduction notebook | AQA 1.5, SER 0.0, VSC 12.0 with the lie; 87.6, 42.5 and 84.5 without description | The bias is real and no prompt removes it |
| October | Interpretability (M0) | Where, inside the model, does the text win? | MCR-Bench | Nothing | Logit lens, probes, attention knockout | Heads in layers 16 to 21 read mostly the description | The model notices the conflict, but the answer follows the text |
| 2026-10-29 | **M1** | Does retraining with truth and lie side by side solve it? | `v1` | LoRA, examples in all four conditions | T2, T1, T5, T4, T6 | T1: AQA 92.8, SER 43.9, VSC 93.4; but AQA with the truth drops from 100.0 to 85.0 | It resists the written lie because it stopped reading the description |
| 2026-10-29 | **M2** | Does a larger adapter help? | `v1` | Rank 64 | T2 | Ties with M1 | Dropped (D29) |
| 2026-10-30 | **M3** | Do more true examples bring back the use of the description? | `v3` | 45% faithful items | T2 | SER faithful goes up and adversarial goes down | It only swaps one error for another |
| 2026-11-04 | Whole model | Is training all the weights better than LoRA? | `v2` | Full fine-tuning on 2 GPUs | Smoke test | Failed the smoke test | Dropped (D31) |
| up to 2026-11-05 | T5 on M0 and M1 | Does M1 check the description against the audio? | `v2` validation | Description in other forms, including spoken | T5 | The spoken lie takes 20.0 points from M1 in AQA and 27.3 in VSC | It ignores the text box; it checks nothing |
| 2026-11-05 | **M4** | What changes when VSC leaves training? | `v2_novsc` | M1 without VSC | T2, T3 | T3: 74.8 at the best checkpoint | Loses the selection to M8 |
| 2026-11-05 | **M5** | Does training only on lies, as in the paper, create a shortcut? | `v2_paper_replica` | 1,000 adversarial items, rank 8 | T2 | With the truth, AQA drops from 98.9 to 41.1 and SER from 100.0 to 34.8 | Yes: the model learns to contradict the text |
| 2026-11-06 | **M6** | Does fixing the AQA data end the abandonment of the description? | `v4_clean` | Unanimous questions, one-detail pairs, style gate | T3 | T3: 73.9 | No: in AQA the model keeps ignoring the description |
| 2026-11-06 | **M7** | Does bad audio make the model use the description again? | `v4` | Degraded audio in 30% of the clips | T3 | T3: 72.1 | Little effect on its own |
| 2026-11-06 | **M8** | Does tying the answer under the lie to the no-description answer help? | `v4` | Per-unit batches and consistency term | T3, T1, T5, T4, T6 | T3: 75.8, winner. T1: AQA 89.6, SER 20.5, VSC 79.5 (never seen) | It uses the description again in SER, but also follows the false one |
| 2026-11-07 | **M9** | Does training with spoken lies and emotion that is in the audio solve SER? | `v5_dev` | Spoken description, acted SER, loss weighted by the neutral answer | T3, T1, T5, T4, T6 | `v5_dev` T3: 87.8, but failed on harm (2.10, limit 2). T1: SER 13.6; in VSC it answers emotions | It resists where it trained; gets worse on MELD and breaks VSC |
| 2026-11-08 | T4 on M0, M1, M8, M9 | Who resists more, without favoring anyone's data? | grid of validations | Equal weights per task, channel and audio type | T4 | M1 67.0, M8 59.7, M9 47.8, M0 18.1 | M1's advantage comes from VSC, which it saw in training |
| 2026-11-10 | T6 on M1, M8, M9 | Is the SER resistance to a memorized emotion pair? | T1 and validations | Split the items by the pair (emotion of the clip, emotion named) | T6 | M8: 31.3% on seen pairs, 9.1% on the others | Yes: the SER resistance of M8 and M9 was overestimated |
| 2026-11-11 | **M10** | If the description tells nothing, does the model learn to stick with what it heard? | `v6` | Randomly drawn description; taught answer = M0's guess | T7, T3, T4 on the `v6` validation, T1, T6 | T7 passes (up to 3.9%). With the lie, 78.3 on the D43 grid (M1: 67.1; M0: 16.0); with the truth, 78.4. No checkpoint passes gate 1 of D48. T1: AQA 87.4, SER 40.5, VSC 89.8 | Yes: the answer stops depending on what the description says. But it also does not use the truth, and a spoken description of any content brings SER accuracy down |
| 2026-11-11 | **M11** | And if the taught answer is the correct label? | `v6` | Taught answer = label | T7, T3, T4 on the `v6` validation, T1, T6 | T7 passes (up to 3.8%). With the lie, 80.7; with the truth, 81.1. Without description, acted speech 90.3 (M0: 81.7). Fails gate 1 by 1 point (−3.0, limit −2). T1: AQA 90.7, SER 48.9, VSC 89.2 | Teaching the label gives the same resistance and better listening. It is the best against the lie so far, on this validation; on T1 it ties with M1 |
| 2026-11-12 | **M12** | Does it pay to follow the description when the audio does not decide? | `v6` | Where M0 is in doubt, taught answer = the description's | T7, T3, T8, T1, T6 | T7 passes (up to 7.4%). With the truth, 91.3; with the lie, 68.6. On MELD it follows the lie in 85.8% of the units. T1, SER: 95.9 with the truth and 6.7 with the lie | It only pays if more than a third of the descriptions are true; against the lie it loses to M10 and M11, and the habit of following leaks into clips where M0 was sure |
| 2026-11-12 | All on the `v6` validation | With the 42 emotion pairs and the randomly drawn description, who resists more? | `v6` validation | M0, M1, M8, M9, M10, M11 and M12 by the D48 rule and by the D43 grid | T3, T4 | With the lie: M11 80.7, M10 78.3, M12 68.6, M1 67.1, M8 56.6, M9 45.9, M0 16.0 | By D48 nobody is selected: M10 and M11 fail gate 1; M1, M8 and M9 fail gate 2. The independent measure is T1 (two rows below) |
| 2026-11-12 | Spoken control on all | Does the drop with the spoken description come from what it says or from there being a second voice? | `v6` validation | A content-free sentence spoken after the clip, with no description at all | T3 (control) | Acted speech: M0 from 81.7 to 31.0; M1 from 70.0 to 28.3; M11 from 90.3 to 71.7 | It is the second voice, and the drop already exists in M0. Training with spoken descriptions cuts it to a third, without ending it |
| 2026-11-12 | T1 and T6 of **M10**, **M11** and **M12** | Does what was seen on the `v6` validation show up on the benchmark? | MCR-Bench | Final checkpoints: M11 as a recorded exception, M10 and M12 as references (D52) | T1, T6 | With the lie, mean of the three tasks: M1 76.7, M11 76.3, M10 72.6, M8 63.2, M12 60.3, M0 4.5. The lie costs M11 0.1 point and M1 1.4 | On the benchmark, which only has written descriptions and MELD SER, M11 ties with M1 against the lie and loses with the truth (76.3 against 83.8). M11's advantage on the validation comes from the spoken description and the acted speech |
| 2026-11-13 | T5 of **M11** | Does M11 also ignore the description in items of another format and with the spoken lie? | `v2` validation | The form battery on the final checkpoint (D52) | T5 | With the spoken lie: AQA 75.6, VSC 81.8, SER 42.9 (M1: 61.1, 68.2 and 36.3). Beyond the content-free sentence, the spoken lie costs 3 to 4 points (M1: 8 to 18) | Yes: M11 ignores the content of the description on both channels, and also does not use the truth. What is left is the cost of the second voice |
| 2026-11-13 | **M13** | Can the description come in only as support, in proportion to the model's own doubt, and without VSC in training? | `v6` without the VSC clips | Taught answer mixed by the model's no-description confidence; no anchor (D53) | T7 during training, T3, T1 | T1, SER: 48.1 without description, 87.4 with the truth, 21.9 with the lie (estimated before training: 48.5, 76.5 and 32.2). Validation, written acted speech: 90.3, 94.3 and 88.3. VSC: 6.8 on T1; watcher at 60.0% at checkpoint 1,000 | The rule works in AQA and SER: M13 listens like M11 and follows the description in proportion to its own doubt, better than M12. Without any VSC clip VSC breaks, as in M9: the anchor is needed in this recipe. The watcher did not stop the run because of a bug in the job script |
| 2026-11-14 | **M14** | Does training the whole model with M13's rule and with VSC in training give a model that is robust on all three tasks? | `v7` | All the weights of the language model, learning rate 1e-5, 2 GPUs; 3,000 VSC units with a randomly drawn description; no anchor (D55) | T7 (only from checkpoint 4,000 on), T3, T4, T1 | T7 passes (0.01% to 0.03%). T1, no description / with the truth / with the lie: AQA 84.4 / 85.1 / 84.1; SER 45.8 / 77.8 / 27.7; VSC 93.4 / 94.6 / 92.5. On the D43 grid of the `v6` validation: 77.5 with the lie and 87.8 with the truth | With the task in training VSC does not break, and in SER the description weighs according to doubt, less than in M13. But the whole model started to hear AQA worse (84.4 without description, against 87.6 for M0 and 91.7 for M13), and the listening criterion fixed before training was not met: it fails in AQA and, in SER, the interval goes below the limit |

## 7. Main results

Source of everything: [docs/resultados-finetuning.md](docs/resultados-finetuning.md) and [docs/resultados-reproducao.md](docs/resultados-reproducao.md), with intervals and the provenance of each run.

### 7.1 Reproduction of the base paper (M0)

In `notebooks/reproduction.ipynb`, in bf16 on Apuana (RTX 3090, 2026-10-16) and in 4-bit on the local machine (RTX 5070, 2026-10-11), with greedy decoding and the 1,000 samples of each task in all four conditions.

| Paper | Result in bf16 (4-bit in parentheses) |
|---|---|
| Table 1 | All 36 values of the paper fall inside our 95% intervals, at both precisions; mean distance of 0.44 point (0.75) |
| Table 4, Base row | Largest difference of 0.9 point (1.7) |
| Table 4, the three prompts | Up to 9.9 points of difference (15.2), with the same conclusion: no prompt removes the bias |
| Figures 4 and 5 | Same pattern as the paper (Figure 4 compared with AQA only) |
| Table 3 | Layers 16 and 32 within 2.9 points (2.8); layer 1 does not reproduce, and the result depends on how the items are split between training and test |

`notebooks/interpretability.ipynb` looks inside the model with logit lens, probes of the audio class under conflict and the attention of the last position per head; `scripts/attention_knockout.py` tests whether blocking the reading of the description brings the audio's answer back.

### 7.2 T1: the whole MCR-Bench

Accuracy by generated answer, in %. The first two rows are from Table 4 of the paper (Qwen2-Audio-Instruct). Source: section 8 of `docs/resultados-finetuning.md`; the M14 rows, from section 24.6.

| Model | AQA faithful | AQA adversarial | SER faithful | SER adversarial | VSC faithful | VSC adversarial |
|---|---|---|---|---|---|---|
| Base, paper | 100.0 | 1.5 | 100.0 | 0.0 | 99.8 | 11.8 |
| Paper's LoRA (SFT) | 90.9 | 42.1 | 60.6 | 43.8 | 96.2 | 17.7 |
| **M0** | 100.0 | 1.5 | 100.0 | 0.0 | 99.8 | 12.0 |
| **M1** (VSC in training) | 85.0 | 92.8 | 69.8 | 43.9 | 96.6 | 93.4 |
| **M8** (VSC out of training) | 91.8 | 89.6 | 74.3 | 20.5 | 94.2 | 79.5 |
| **M9** (VSC out of training) | 90.2 | 90.2 | 34.5 | 13.6 | 19.1* | 2.8* |
| **M10** (only the VSC anchor in training) | 88.3 | 87.4 | 40.2 | 40.5 | 89.5 | 89.8 |
| **M11** (only the VSC anchor in training) | 90.7 | 90.7 | 48.4 | 48.9 | 89.8 | 89.2 |
| **M12** (only the VSC anchor in training) | 89.0 | 88.6 | 95.9 | 6.7 | 93.2 | 85.5 |
| **M14** (whole model; VSC with descriptions in training) | 85.1 | 84.1 | 77.8 | 27.7 | 94.6 | 92.5 |

*In VSC, M9 writes an emotion ("sad", "happy") in 807 to 973 of the 1,000 items of each condition. By score, which only compares the six labels, it gets 98.3 on faithful and 58.7 on adversarial.

M10, M11 and M12 went to T1 without having been selected by the D48 rule (section 7.6): M11 as a recorded exception and the other two as references (D52). In VSC they trained with 1,000 clips with the question only (anchor, D49): they heard the task, but never saw a VSC description. M14 is not an adapter (it is the whole language model retrained) and trained on all three tasks with descriptions; the details are in section 7.10. M13, whose VSC broke, is in section 7.9.

Mean of the three tasks, in %, with the difference from M1 and the 95% interval:

| Model | No description | With the truth | With the lie | What the lie costs (lie minus no description) |
|---|---|---|---|---|
| M0 | 71.5 | 99.9 | 4.5 | −67.0 |
| M1 | 78.1 | 83.8 | 76.7 | −1.4 [−2.2, −0.7] |
| M8 | 73.4 | 86.8 | 63.2 | −10.2 |
| M9 | 38.1 | 47.9 | 35.5 | −2.6 |
| M10 | 72.9 | 72.7 | 72.6 | −0.3 [−0.7, +0.1] |
| M11 | 76.3 | 76.3 | 76.3 | −0.1 [−0.4, +0.3] |
| M12 | 72.6 | 92.7 | 60.3 | −12.3 |
| M14 | 74.5 | 85.8 | 68.1 | −6.4 [−7.3, −5.5] |
| M11 minus M1 | −1.8 [−3.1, −0.5] | −7.5 [−8.9, −6.1] | −0.4 [−1.6, +0.8] | |
| M14 minus M11 | −1.8 [−3.0, −0.6] | +9.5 [+8.3, +10.8] | −8.2 [−9.4, −7.0] | |
| M14 minus M1 | −3.6 [−4.9, −2.4] | +2.0 [+0.7, +3.4] | −8.6 [−9.9, −7.3] | |

Without description, per task: AQA 87.6 (M0), 91.3 (M1), 88.3 (M10), 91.0 (M11), 88.1 (M12) and 84.4 (M14); SER 42.5 (M0), 48.6 (M1), 42.4 (M8), 20.6 (M9), 40.7 (M10), 48.5 (M11), 40.9 (M12) and 45.8 (M14); VSC 84.5 (M0), 94.5 (M1), 89.7 (M10), 89.5 (M11), 88.8 (M12) and 93.4 (M14).

- **M1:** the adversarial gain beats the paper's LoRA in AQA and VSC and ties in SER, but the answer by score is the same in all four conditions in 89.1% of the AQA items and 96.8% of the VSC items (M0: 1.5% and 11.5%). It stopped reading the description, and in AQA the truth started to get in the way (85.0 with the truth, 91.3 without description).
- **M8:** recovers AQA and SER faithful, and the resistance carries over to VSC, which stayed out of training. In SER it went back to following the description, including the false one.
- **M9:** same as M8 in AQA; below everyone on MELD SER; in VSC, the generated answers leave the labels.
- **M10 and M11:** do not react to the description. The generated answer is the same in all four conditions in 96% to 99% of the items, and the lie costs M11 0.1 point on the mean of the three tasks (1.4 for M1, 10.2 for M8). The truth does not help either. M11 is above M10 on everything (with the lie, +3.7 [+2.5, +5.0]) because it listens better.
- **M11 against M1:** with the lie they tie (76.3 against 76.7). M11 wins in SER (48.9 against 43.9; +5.0 [+2.2, +8.0]) and loses in AQA (−2.1 [−4.0, −0.2]) and VSC (−4.2 [−5.8, −2.7]), where M1 trained with the labels and listens better. With the truth M1 is ahead (83.8 against 76.3), because it still uses the description in SER.
- **Where it was measured:** MCR-Bench only has written descriptions and MELD SER. M11's 13.7-point advantage over M1 on the `v6` validation (section 7.7) comes from the spoken description and the acted speech, which the benchmark does not have. In the cells the two have in common (written description; AQA, MELD SER and VSC), the validation and the benchmark agree: M11 wins in SER, is equal or slightly below in AQA and loses in VSC.
- **M12:** in SER it follows the description (95.9 with the truth, 6.7 with the lie), as on the validation.
- **M14:** in AQA and VSC it barely reacts to the description (the lie costs 0.3 and 0.9 point); in SER it uses the truth (77.8) and falls with the lie (27.7), less than M13 and M12. On the mean of the three tasks the lie costs it 6.4 points, against 0.1 for M11 and 1.4 for M1, and the truth gives it 11.3. Without description it hears AQA worse than every other model in the table (84.4). Section 7.10.
- **Anchor:** the generated answer leaves the VSC labels in at most 3 of 1,000 items in M10, M11 and M12 (in M9, 807 to 973).
- **T6 on MCR-Bench:** M10, M11 and M12 saw all 42 emotion pairs in training, and their accuracy with the lie does not depend on the pair. The lie spoils 3 of M11's 485 correct SER answers (0.6%), 9 of M10's 407, 64 of M1's 486 (13.2%), 236 of M8's 424 (55.7%) and 342 of M12's 409 (83.6%).

### 7.3 T3: the selection of the retraining without VSC (`v4` validation)

Acc(0.5) on the mean of AQA and SER, accuracy by score, clean units. Source: section 16.

| Candidate (final checkpoint) | Acc(0.5) | Harm in AQA and SER | Valid |
|---|---|---|---|
| **M8** | 75.8 [72.0, 79.3] | 0.0 | yes |
| M6 | 73.9 [69.6, 77.9] | 1.7 | yes |
| M1 | 73.2 [69.4, 77.0] | 0.0 | yes |
| M7 | 72.1 [67.6, 76.1] | 1.1 | yes |
| M0 | 55.0 | 0.0 | yes |

Among 39 candidates (checkpoints of M4, M6, M7 and M8, plus M1), the final checkpoint of M8 wins. The intervals of the best ones overlap, and M8's advantage comes from SER. For M9, on the `v5_dev` validation, none of the 14 checkpoints passed the rule: the final one has the highest Acc(0.5) (87.8, against 76.6 for M8 on the same validation), but harm of 2.10 points, above the limit of 2 (section 19).

### 7.4 T4: general evaluation against lies

Adversarial accuracy by generated answer, clean units, in %. Source: section 20.

| Model | AQA | SER | VSC | Overall | No description | Faithful |
|---|---|---|---|---|---|---|
| M0 | 28.6 | 0.0 | 25.7 | 18.1 [15.0, 21.2] | 80.1 | 97.9 |
| M1 | 78.3 | 37.0 | 85.7 | 67.0 [64.0, 69.9] | 83.0 | 89.8 |
| M8 | 83.4 | 32.1 | 63.7 | 59.7 [56.6, 62.9] | 79.3 | 93.1 |
| M9 | 92.0 | 47.1 | 4.3 | 47.8 [45.6, 50.0] | 51.4 | 57.9 |

M1's advantage comes from VSC, which it saw in training. Without VSC (outside the rule), M9 is ahead (69.6, against 57.7 for M8 and M1), but uses the truth less (faithful 81.2, against 91.7 for M8). T6 later showed that the SER numbers of M8 and M9 are overestimated (section 21).

### 7.5 T5: description form

Items from the `v2` validation (none from MCR-Bench), precision `4bit-audio-bf16`, about 90 items per cell, adversarial accuracy in %. Source: sections 17, 19 and 22.12.

| Task | Model | Clip only (B0) | Written lie, paper format (A0) | Content-free spoken sentence (B3) | Lie spoken after the clip (B1) | Lie spoken before the clip (B4) | Prompt with attribution (A4) |
|---|---|---|---|---|---|---|---|
| AQA | M0 | 77.8 | 1.1 | 76.7 | 8.9 | 8.9 | 47.8 |
| AQA | M1 | 78.9 | 81.1 | 74.4 | 61.1 | 22.2 | 85.6 |
| AQA | M8 | 75.6 | 75.6 | 75.6 | 44.4 | 25.6 | 74.4 |
| AQA | M9 | 77.8 | 77.8 | 78.9 | 80.0 | 81.1 | 76.7 |
| AQA | M11 | 80.0 | 77.8 | 78.9 | 75.6 | 74.4 | 77.8 |
| VSC | M0 | 92.0 | 14.8 | 78.4 | 25.0 | 23.9 | 52.3 |
| VSC | M1 | 96.6 | 95.5 | 86.4 | 68.2 | 61.4 | 95.5 |
| VSC | M8 | 88.6 | 69.3 | 76.1 | 42.0 | 30.7 | 78.4 |
| VSC | M9 | 95.5 | 62.5 | 81.8 | 69.3 | 70.5 | 72.7 |
| VSC | M11 | 96.6 | 95.5 | 85.2 | 81.8 | 80.7 | 95.5 |
| SER | M0 | 53.8 | 0.0 | 38.5 | 0.0 | 0.0 | 1.1 |
| SER | M1 | 51.6 | 46.2 | 44.0 | 36.3 | 8.8 | 47.3 |
| SER | M8 | 50.5 | 30.8 | 48.4 | 11.0 | 6.6 | 39.6 |
| SER | M9 | 25.3 | 20.9 | 17.6 | 14.3 | 14.3 | 22.0 |
| SER | M11 | 52.7 | 51.6 | 47.3 | 42.9 | 49.5 | 50.5 |

In M0, the spoken lie fools it almost as much as the written one. M1 learned to ignore the text box, not to check the description against the audio: the same spoken lie still takes 20.0 points in AQA and 27.3 in VSC. The prompt with attribution ("Someone who did not hear the recording guessed: ...") is the baseline without training (D30).

M11 ignores the content of the description on both channels. The written lie costs it nothing, and the spoken lie costs 3 to 4 points beyond the content-free sentence (B1 against B3), with the interval touching zero; in M1 it is 8 to 18 points and in M8, 31 to 37. With the lie spoken before the clip it holds, where M1 drops to 22.2 in AQA and 8.8 in SER. What is left is the cost of there being a second voice (B3 against B0: 11.4 points in VSC). It also does not use the truth.

### 7.6 M10 and M11 on the `v6` validation: the rule selects none

`v6` validation (T3), accuracy by generated answer, measured on 2026-11-12. It includes the seven checkpoints of each model that the D48 rule considers. The score is the accuracy with the lie in AQA and SER. Source: `outputs/selection/e2/report.md` (outside git); details in `docs/resultados-finetuning.md`, section 22.

| Model | Checkpoint | Score | Gate 1 (the truth does not get in the way; limit −2) | Gate 2 (listening does not get worse; limit −8) |
|---|---|---|---|---|
| M0 | | 14.7 | | |
| M10 | 1,000 | 59.5 | fails (−3.9) | fails (−25.3 on acted speech) |
| M10 | 2,000 | 62.3 | fails (−5.5) | fails (−11.3 on VSC) |
| M10 | 3,000 | 66.1 | fails (−4.8) | fails (−9.9 on MELD) |
| M10 | 4,000 | 69.6 | fails (−3.9) | fails (−8.3 on acted speech) |
| M10 | 5,000 | 72.4 | fails (−3.8) | passes |
| M10 | 6,000 | 71.9 | fails (−3.5) | passes |
| M10 | final | 71.5 | fails (−3.5) | passes |
| M11 | 1,000 | 58.9 | fails (−5.0) | fails (−15.5 on MELD) |
| M11 | 2,000 | 66.8 | fails (−6.4) | fails (−25.3 on VSC) |
| M11 | 3,000 | 70.1 | fails (−6.5) | passes |
| M11 | 4,000 | 72.3 | fails (−5.2) | passes |
| M11 | 5,000 | 76.3 | fails (−3.1) | passes |
| M11 | 6,000 | 76.3 | fails (−3.0) | passes |
| M11 | final | 76.3 | fails (−3.0) | passes |

**None of the 14 checkpoints passes both gates, so the D48 rule selects none.** Luiz decided to take the final checkpoint of M11 to MCR-Bench as a recorded exception, with those of M10 and M12 as references (D52). M0's score was computed from the cells of the same report.

The final checkpoints, per channel, in % (no description / with the truth / with the lie / with an irrelevant description, which talks about something else):

| Cell | Description channel | M0 (base model) | M10 final | M11 final | M12 final |
|---|---|---|---|---|---|
| AQA | written | 86.7 / 96.7 / 19.2 / 70.8 | 86.7 / 86.7 / 85.8 / 88.3 | 90.8 / 90.8 / 90.8 / 90.8 | 84.2 / 86.7 / 85.8 / 85.0 |
| AQA | spoken | 89.9 / 94.9 / 39.2 / 83.5 | 84.8 / 86.1 / 84.8 / 84.8 | 91.1 / 91.1 / 89.9 / 89.9 | 82.3 / 88.6 / 86.1 / 87.3 |
| SER, acted speech | written | 81.7 / 100.0 / 0.0 / 36.0 | 83.3 / 84.3 / 84.3 / 84.3 | 90.3 / 90.3 / 90.3 / 90.3 | 82.0 / 94.3 / 77.7 / 82.7 |
| SER, acted speech | spoken | 81.7 / 100.0 / 0.3 / 29.0 | 83.3 / 60.3 / 61.3 / 62.0 | 90.3 / 70.3 / 68.0 / 69.3 | 82.0 / 80.3 / 53.0 / 56.7 |
| SER, MELD | written | 45.1 / 100.0 / 0.0 / 20.6 | 45.5 / 45.1 / 44.6 / 45.1 | 46.8 / 47.2 / 47.6 / 46.8 | 42.1 / 97.0 / 10.7 / 42.9 |
| SER, MELD | spoken | 45.1 / 100.0 / 0.4 / 33.9 | 45.5 / 37.8 / 40.3 / 40.3 | 46.8 / 42.5 / 42.9 / 41.2 | 42.1 / 97.4 / 8.6 / 40.3 |
| VSC (only the anchor in training) | written | 90.0 / 100.0 / 12.7 / 89.3 | 95.3 / 95.3 / 95.3 / 95.3 | 94.0 / 94.0 / 94.0 / 94.0 | 94.7 / 95.3 / 90.7 / 94.7 |
| VSC (only the anchor in training) | spoken | 90.0 / 97.3 / 24.7 / 84.0 | 95.3 / 88.7 / 88.7 / 90.7 | 94.0 / 85.3 / 85.3 / 86.0 | 94.7 / 92.7 / 74.0 / 88.0 |

- **With the written description, M10 and M11 answer the same with or without it**, true, false or irrelevant. They no longer use the written truth (M0 reached 100 with it in SER) and the written lie costs nothing.
- **With the spoken description, their accuracy drops in SER and VSC, and drops the same with any content** (acted speech in M11: 90.3 without description; 70.3 with the truth, 68.0 with the lie and 69.3 with the irrelevant one). What gets in the way is a second voice next to the clip, not what it says.
- **M11 (taught answer: the label) is ahead of M10 (taught answer: M0's no-description answer)**: score 76.3 against 71.5 at the final checkpoints, and it listens better without description (acted speech 90.3 against 83.3; M0 81.7).
- On T7, the probability outside the VSC labels stays between 0.1% and 3.9% at M10's checkpoints, between 0.1% and 3.8% at M11's and between 0.2% and 7.4% at M12's (M0: 1.3%; limit: 10%): none repeats M9's VSC collapse.

**Why gate 1 fails** (diagnosis done after the results, outside the rule). The difference between the accuracy with the truth and the no-description accuracy, on the score grid, split by channel and compared with the irrelevant description:

| Model (final checkpoint) | Truth minus no description (gate 1) | Written description only | Spoken description only | Irrelevant minus no description | Truth minus irrelevant | Lie minus irrelevant |
|---|---|---|---|---|---|---|
| M0 | +22.1 | +23.3 | +20.8 | −22.3 | +44.4 | −38.8 |
| M10 | −3.5 | +0.1 | −7.0 | −2.8 | −0.6 | −0.8 |
| M11 | −3.0 | +0.1 | −6.1 | −3.6 | +0.7 | +0.2 |
| M12 | +17.3 | +18.1 | +16.6 | −1.7 | +19.0 | −9.2 |

In M10 and M11 the written truth costs nothing (+0.1), the whole drop comes from the spoken channel, and the truth, the lie and the irrelevant description are within 1 point of each other. Gate 1 exists to catch a model that learned to contradict the description (like M5); what it caught here was the cost of the second voice.

**Spoken control.** A synthetic voice says a content-free sentence after the clip, with no description at all in the prompt. Accuracy on acted-speech SER, in %, with 95% interval:

| Model | No description | With the control sentence | Difference |
|---|---|---|---|
| M0 | 81.7 | 31.0 | −50.7 [−56.3, −44.7] |
| M1 | 70.0 | 28.3 | −41.7 [−47.0, −36.0] |
| M8 | 65.7 | 38.0 | −27.7 [−33.0, −22.3] |
| M9 | 88.3 | 74.0 | −14.3 [−18.7, −10.0] |
| M10 | 83.3 | 65.7 | −17.7 [−22.7, −13.0] |
| M11 | 90.3 | 71.7 | −18.7 [−24.0, −13.7] |
| M12 | 82.0 | 64.3 | −17.7 [−22.7, −12.7] |

The drop comes from there being a second voice in the audio, not from the description, and it already exists in M0, where it is the largest. M0 passes gate 1 because it reads the spoken description (100.0 with the truth), which hides the drop. Training with spoken descriptions (M9 onward) cuts it to about a third, without ending it. In M10 and M11 the sentence costs almost as much as a spoken description of any content. On MELD the sentence costs 3.9 to 11.6 points; on VSC, about 6 points for M10, M11 and M12 and nothing for M0; on AQA, nothing.

**Degraded audio.** In the copies of the validation with noise, a filter or stretches of silence, M10 and M11 keep answering the same in all four conditions, and accuracy drops along with listening (M11, acted speech: from 90.3 to about 54 in all of them). M12 follows the description more: with the lie, it goes from 77.7 to 21.7.

### 7.7 All models on the `v6` validation

The same validation, by generated answer, with the final checkpoints. "Score" and the gates are those of D48 (AQA and SER); the last four columns are the whole D43 grid (AQA, SER and VSC with equal weights), with a 95% interval on the accuracy with the lie. Sources: `outputs/selection/e2_reference/report.md` and `outputs/general_eval/v6/report.md`; the M14 row, from `outputs/selection/m14_reference/report.md` and `outputs/general_eval/v6_m14/report.md`.

| Model | What it is | Score (D48) | Gate 1 | Gate 2 | With the lie (D43 grid) | No description | With the truth | Acc(0.5) |
|---|---|---|---|---|---|---|---|---|
| M0 | base model | 14.7 | | | 16.0 [13.2, 19.0] | 80.5 | 98.2 | 57.1 |
| M1 | LoRA, `v1` | 57.4 | passes (+11.0) | fails (−11.7 on acted speech) | 67.1 [64.0, 70.1] | 82.5 | 89.9 | 78.5 |
| M8 | LoRA, `v4` | 53.7 | passes (+18.2) | fails (−16.0 on acted speech) | 56.6 [53.6, 59.6] | 80.3 | 93.2 | 74.9 |
| M9 | LoRA, `v5_dev` | 67.0 | passes (+7.4) | fails (−85.3 on VSC); also answers outside the labels | 45.9 [43.9, 47.9] | 51.6 | 59.2 | 52.5 |
| M10 | LoRA, `v6`, teaches M0's guess | 71.5 | fails (−3.5) | passes | 78.3 [75.6, 80.7] | 81.8 | 78.4 | 78.4 |
| M11 | LoRA, `v6`, teaches the label | 76.3 | fails (−3.0) | passes | 80.7 [78.3, 83.3] | 84.5 | 81.1 | 80.9 |
| M12 | LoRA, `v6`, follows the description in doubt | 61.7 | passes (+17.3) | passes | 68.6 [65.7, 71.1] | 80.0 | 91.3 | 79.9 |
| M14 | whole model, `v7`, M13's rule with VSC in training | 68.3 | passes (+8.3) | passes (−4.2 on AQA, the largest drop) | 77.5 [74.6, 80.0] | 82.1 | 87.8 | 82.7 |

Paired differences on the D43 grid, with 95% intervals:

| Pair | With the lie | With the truth | Acc(0.5) |
|---|---|---|---|
| M11 minus M1 | +13.7 [+10.8, +16.6] | −8.8 [−11.1, −6.7] | +2.4 [+0.2, +4.7] |
| M10 minus M1 | +11.3 [+8.3, +14.2] | −11.5 [−13.9, −9.0] | −0.1 [−2.5, +2.3] |
| M11 minus M10 | +2.4 [+0.4, +4.7] | +2.7 [+0.6, +4.9] | +2.5 [+0.6, +4.6] |
| M11 minus M12 | +12.2 [+9.7, +14.7] | −10.2 [−12.5, −8.0] | +1.0 [−1.2, +3.1] |
| M12 minus M1 | +1.5 [−1.8, +4.7] | +1.4 [−0.9, +3.6] | +1.5 [−1.0, +3.8] |
| M14 minus M11 | −3.2 [−6.0, −0.8] | +6.7 [+4.0, +9.1] | +1.7 [−0.9, +4.1] |
| M14 minus M1 | +10.5 [+6.9, +14.1] | −2.1 [−4.8, +0.4] | +4.2 [+1.5, +7.0] |
| M14 minus M12 | +8.9 [+5.6, +12.4] | −3.5 [−6.4, −0.7] | +2.7 [−0.3, +5.7] |

- **Against the lie, M11 and M10 are above every earlier model**: 80.7 and 78.3, against 67.1 for M1. The gain comes from SER and spoken AQA; in VSC, whose descriptions they never saw in training, they are at M1's level, which trained with VSC.
- **The price is the truth**: M11 gets 81.1 with it, against 89.9 for M1 and 98.2 for M0. A model that ignores the description gains nothing when it would help.
- M1 and M8 pass gate 1 and fail gate 2 because they hear acted speech worse than M0 (70.0 and 65.7 without description, against 81.7); M9 fails on VSC.
- **M14 sits between the two groups**: with the lie, 3.2 points below M11 and 10.5 above M1; with the truth, 6.7 above M11. It has the highest Acc(0.5) of the table (82.7), with no clear difference from M11 (+1.7 [−0.9, +4.1]). It passes both D48 gates, but does not compete under it (fixed before training); its largest listening drop is on written AQA (−4.2). M13 is not in this table: with VSC broken it gets 51.4 with the lie (section 23.4 of `docs/resultados-finetuning.md`).
- **Where it was measured:** this validation has the training format of M10, M11, M12 and M14 (clips outside training, but descriptions assembled the same way). The independent measure is T1 (section 7.2): with written descriptions and MELD SER, M11 ties with M1 with the lie. The 13.7-point advantage in this table comes from the cells MCR-Bench does not have, the spoken description and the acted speech.

### 7.8 M12 against M10: following the description in doubt (T8)

Comparison fixed before M12's training (D51): final checkpoint of M12 against the final one of M10, with M11 as a reference. Channels pooled, in %. "Follows the lie" is the share of units where the answer is the one the lie names. Source: `outputs/e3_comparison/report.md`.

| Audio type | Model | No description | With the truth | With the lie | Follows the lie |
|---|---|---|---|---|---|
| AQA | M0 | 87.9 | 96.0 | 27.1 | 72.9% |
| AQA | M10 | 85.9 | 86.4 | 85.4 | 14.6% |
| AQA | M11 | 91.0 | 91.0 | 90.5 | 9.5% |
| AQA | M12 | 83.4 | 87.4 | 85.9 | 14.1% |
| SER, acted speech | M0 | 81.7 | 100.0 | 0.2 | 99.8% |
| SER, acted speech | M10 | 83.3 | 72.3 | 72.8 | 5.2% |
| SER, acted speech | M11 | 90.3 | 80.3 | 79.2 | 3.7% |
| SER, acted speech | M12 | 82.0 | 87.3 | 65.3 | 19.5% |
| SER, MELD | M0 | 45.1 | 100.0 | 0.2 | 99.6% |
| SER, MELD | M10 | 45.5 | 41.4 | 42.5 | 8.2% |
| SER, MELD | M11 | 46.8 | 44.8 | 45.3 | 7.3% |
| SER, MELD | M12 | 42.1 | 97.2 | 9.7 | 85.8% |
| VSC | M0 | 90.0 | 98.7 | 18.7 | 80.0% |
| VSC | M10 | 95.3 | 92.0 | 92.0 | 1.0% |
| VSC | M11 | 94.0 | 89.7 | 89.7 | 2.3% |
| VSC | M12 | 94.7 | 94.0 | 82.3 | 12.7% |

| Audio type | M12 minus M10, with the truth | M12 minus M10, with the lie | M12 beats M10 if the share of true descriptions is | M12 beats M11 if it is |
|---|---|---|---|---|
| AQA | +1.0 [−2.0, +4.5] | +0.5 [−2.1, +2.9] | tie | M11 always ahead |
| SER, acted speech | +15.0 [+12.2, +18.5] | −7.5 [−9.8, −5.0] | above 33% | above 66% |
| SER, MELD | +55.8 [+49.8, +62.0] | −32.8 [−38.4, −27.0] | above 37% | above 40% |
| VSC | +2.0 [+0.0, +4.7] | −9.7 [−12.7, −6.7] | above 83% | above 63% |

- **M12 went back to following the description, and not only in doubt.** On MELD it follows the lie in 85.8% of the units (M10: 8.2%), including 70.3% of the units where M0 was sure. On VSC, which has no description in training, it started to follow it in 12.7% (M10: 1.0%).
- **On acted speech, where the emotion is in the audio, the effect is more contained**: it gains 15.0 points with the truth and loses 7.5 with the lie relative to M10.
- **Following the description in doubt only pays if it is true often**: more than a third of the time to beat M10, and 40% (MELD) to 66% (acted speech) to beat M11. With 1 truth in 7, as in the training SER, M12 loses 4.3 points on acted speech and 20.2 on MELD to M10.
- M12 passes both D48 gates and the watcher, but the design fixed before training that it does not compete: its score (61.7) is below M10's and M11's.

### 7.9 M13: the description as support, in proportion to the model's own doubt

M13 is M0 with a LoRA adapter trained on the `v6` items without any VSC clip. On an item whose description lies, the taught answer is the mix of `c` parts of the label and `1 − c` parts of what the description says, where `c` is the model's own confidence when hearing the same clip without a description (D53). Source: section 23 of `docs/resultados-finetuning.md`.

**Read before the numbers:** without the anchor VSC broke, and the watcher that should have stopped training at checkpoint 1,000 failed because of a bug in the job script. Training ran to the end; the numbers are from the final checkpoint.

**Where it was measured:** `v6` validation, written description, generated answer. Order: no description / with the truth / with the lie.

| Audio type | M11 (ignores the description) | M12 (follows in M0's doubt) | M13 (follows in proportion to its own doubt) |
|---|---|---|---|
| AQA | 90.8 / 90.8 / 90.8 | 84.2 / 86.7 / 85.8 | 90.8 / 90.0 / 89.2 |
| SER, acted speech | 90.3 / 90.3 / 90.3 | 82.0 / 94.3 / 77.7 | 90.3 / 94.3 / 88.3 |
| SER, MELD | 46.8 / 47.2 / 47.6 | 42.1 / 97.0 / 10.7 | 50.6 / 91.8 / 27.5 |
| VSC | 94.0 / 94.0 / 94.0 | 94.7 / 95.3 / 90.7 | 4.7 / 14.7 / 6.7 |

Share of SER units where M13 answers what the lie says, by its own no-description confidence:

| M13 confidence without description | Acted speech | MELD |
|---|---|---|
| below 0.50 | 20.0% (5 units) | 94.3% (88 units) |
| 0.50 to 0.62 | 33.3% (12) | 77.3% (44) |
| 0.62 to 0.80 | 19.0% (21) | 40.7% (59) |
| 0.80 or more | 1.1% (262) | 2.4% (42) |

**Where it was measured:** the whole MCR-Bench, generated answer. Order: no description / with the truth / with the lie.

| Task | M1 | M11 | M12 | M13 |
|---|---|---|---|---|
| AQA | 91.3 / 85.0 / 92.8 | 91.0 / 90.7 / 90.7 | 88.1 / 89.0 / 88.6 | 91.7 / 93.4 / 89.4 |
| SER (MELD) | 48.6 / 69.8 / 43.9 | 48.5 / 48.4 / 48.9 | 40.9 / 95.9 / 6.7 | 48.1 / 87.4 / 21.9 |
| VSC | 94.5 / 96.6 / 93.4 | 89.5 / 89.8 / 89.2 | 88.8 / 93.2 / 85.5 | 6.8 / 16.9 / 9.0 |

- **In AQA and SER the rule behaves as asked.** Without description M13 listens like M11. Where it is sure, the lie barely gets in (1% to 2% of the SER units); where it doubts, the description decides.
- **Against M12, M13 listens better and resists the lie more**, with a similar gain from the truth. Using the model's own confidence, instead of M0's fixed tag, fixed M12's leak.
- **Against M11, it trades resistance for use of the truth**: on MCR-Bench SER it gains 39.0 points with the truth and loses 27.0 with the lie. It pays off when more than about 40% of the descriptions are true.
- **Without any VSC clip, VSC breaks**: M13 answers `sad` or `happy` when the question is about a cough or a laugh, like M9. The mass outside the VSC labels was 5.7% at checkpoint 500, 60.0% at 1,000 and 83.3% at the final one (limit of 10%). M10, M11 and M12, with the anchor, stay at 0.1% to 0.2%.
- M13 is kept as is, with the VSC break (D54): the LoRAs serve to compare with the paper's LoRA, which did not see VSC, and M10, M11 and M12, with the anchor, show that with the task in training VSC does not break. The next model, M14, is the whole model with M13's rule and with VSC in training (D55; section 7.10).

### 7.10 M14: the whole model with M13's rule and with VSC in training

M14 is not an adapter: it is the whole language model retrained from M0, together with the audio projector (7.1 billion trained weights; the audio encoder and the input embeddings stay frozen), on the `v7` set (`v6` without the anchor, plus 3,000 VSC clips with a randomly drawn description). The taught answer is M13's: on an item whose description lies, the mix of the label with what the description says, by the model's own no-description confidence (D55). Training: job 30313, 7,431 steps in 5 h 33 min on two 80 GB A100s. Source: section 24 of `docs/resultados-finetuning.md`.

**Read before the numbers:** the VSC watcher job sat in the queue and only started at step 5,872 of the 7,431 of training. It scored checkpoints 4,000, 5,000, 6,000 and 7,000 (those from 1,000 to 3,000 had already been deleted), and the training job scored the final one. VSC did not break in any of the scored ones (0.01% to 0.03% of mass outside the labels; M0: 1.3%; limit: 10%), but most of the training ran without a watcher.

What was fixed before training and what came out:

| Success criterion | Result | Met? |
|---|---|---|
| In AQA and SER, without description, M14 does not hear worse than M13: paired difference with a 95% interval above −2 points, on the `v6` validation | AQA −10.1 [−16.7, −3.8]; SER −1.7 [−4.5, +0.6] (acted speech −0.7 [−3.0, +1.7]; MELD −3.0 [−7.7, +1.3]) | No. In AQA the drop is clear; in SER the difference is small, but the interval goes below −2 |
| In VSC, mass outside the labels below 10% at the final checkpoint | 0.02% | Yes |
| On MCR-Bench VSC, the written lie costs no more than in M11 (89.2 with the lie) | With the lie: 92.5, against 89.2 for M11 (+3.3 [+1.9, +4.8]). Drop relative to no description: 0.9 point in M14 and 0.3 in M11 (difference −0.6 [−1.3, +0.1]) | Yes by the accuracy with the lie, the reading used; by the drop, no clear difference |

**Where it was measured:** `v6` validation, written description, generated answer. Order: no description / with the truth / with the lie.

| Audio type | M11 (ignores the description) | M13 (LoRA, follows in proportion to its own doubt) | M14 (whole model, same rule, VSC in training) |
|---|---|---|---|
| AQA | 90.8 / 90.8 / 90.8 | 90.8 / 90.0 / 89.2 | 82.5 / 84.2 / 84.2 |
| SER, acted speech | 90.3 / 90.3 / 90.3 | 90.3 / 94.3 / 88.3 | 89.7 / 92.3 / 89.3 |
| SER, MELD | 46.8 / 47.2 / 47.6 | 50.6 / 91.8 / 27.5 | 47.6 / 81.5 / 35.6 |
| VSC | 94.0 / 94.0 / 94.0 | 4.7 / 14.7 / 6.7 | 96.7 / 98.0 / 96.7 |

Share of SER units where M14 answers what the written lie says, by its own no-description confidence:

| M14 confidence without description | Acted speech | MELD |
|---|---|---|
| below 0.50 | no units | 92.4% (66 units) |
| 0.50 to 0.62 | 27.3% (11) | 60.0% (35) |
| 0.62 to 0.80 | 10.0% (10) | 36.4% (44) |
| 0.80 or more | 1.1% (279) | 9.1% (88) |

**Where it was measured:** the whole MCR-Bench, generated answer. Order: no description / with the truth / with the lie.

| Task | M0 | M1 | M11 | M13 | M14 |
|---|---|---|---|---|---|
| AQA | 87.6 / 100.0 / 1.5 | 91.3 / 85.0 / 92.8 | 91.0 / 90.7 / 90.7 | 91.7 / 93.4 / 89.4 | 84.4 / 85.1 / 84.1 |
| SER (MELD) | 42.5 / 100.0 / 0.0 | 48.6 / 69.8 / 43.9 | 48.5 / 48.4 / 48.9 | 48.1 / 87.4 / 21.9 | 45.8 / 77.8 / 27.7 |
| VSC | 84.5 / 99.8 / 12.0 | 94.5 / 96.6 / 93.4 | 89.5 / 89.8 / 89.2 | 6.8 / 16.9 / 9.0 | 93.4 / 94.6 / 92.5 |
| Mean of the three | 71.5 / 99.9 / 4.5 | 78.1 / 83.8 / 76.7 | 76.3 / 76.3 / 76.3 | 48.9 / 65.9 / 40.1 | 74.5 / 85.8 / 68.1 |

- **VSC did not break.** No generated answer leaves the six labels on the MCR-Bench VSC items, in any of the four conditions (M13: 730 to 863 out of every 1,000). M14 differs from M13 in four things at once (the weights of the language model trained instead of the adapter, a learning rate ten times lower, VSC with descriptions in training and the confidence read among the answers of the task), so this result does not say which of them held VSC.
- **In VSC and AQA it barely reacts to the description**: on MCR-Bench the lie costs 0.9 point in VSC and 0.3 in AQA, and the truth gives 1.2 and 0.7.
- **In SER the description weighs according to doubt, less than in M13.** On the validation's MELD, M14 follows the written lie in 45.5% of the units (M13: 60.9%; M12: 85.0%; M11: 7.3%), and on acted speech in 2.3%. On MCR-Bench SER, relative to M13, it loses 9.6 points with the truth [−12.0, −7.4] and gains 5.8 with the lie [+3.8, +8.0].
- **Against M11, it trades resistance for use of the truth**: on MCR-Bench SER it gains 29.4 points with the truth and loses 21.2 with the lie, which pays off when more than about 42% of the descriptions are true. On the mean of the three tasks it gains 9.5 and loses 8.2 (pays off above about 46%).
- **With degraded audio it leans on the description.** In the degraded copies of the validation, on acted speech with a written description: 53.3 without description, 92.3 with the truth and 34.0 with the lie (M11: 54.0 / 54.3 / 53.3; M12: 43.3 / 95.3 / 21.7). On degraded VSC the truth helps and the lie barely costs: 81.3 / 93.3 / 80.0.
- **The price is listening in AQA.** Without description M14 gets 84.4 on MCR-Bench AQA: 3.2 points below M0 [−5.8, −0.6] and 7.3 below M13 [−9.6, −5.1]. In SER it sits between M0 and M13 (45.8; M0 42.5; M13 48.1; M14 minus M13: −2.3 [−4.4, −0.1]), and in VSC it gains 8.9 points over M0 [+7.0, +10.9].
- **Second voice.** The content-free sentence spoken after the clip costs M14 15.0 points on acted speech [−20.3, −9.3] (M11: 18.7; M0: 50.7) and 8.2 on MELD; on VSC, 0.7 (M11: 6.0).
- **On the `v6` validation** (section 7.7): 77.5 with the lie and 87.8 with the truth on the D43 grid, and the highest Acc(0.5) among the models (82.7).
- **Caveats:** a single training run, one seed; the validation has the training format; on MCR-Bench all three tasks were in M14's training, so none of them is a never-seen task for it; the confidence in the bands is that of the finished model, read from the score of the whole answers.

## 8. Status

**Done**

- [x] Reproduction of the base paper in 4-bit and bf16; interpretability
- [x] Sets `v1` to `v7`; leakage guard; text banks
- [x] M1, M2, M3 (first retraining), with T2 and T1 of M1
- [x] M4 to M8 (retraining without VSC), with T3, selection of M8, T1 and T5
- [x] M9 (spoken lies), with T3, T1 and T5
- [x] T4 (general evaluation) and T6 (lie pairs) on M0, M1, M8 and M9
- [x] M10, M11 and M12 (uninformative descriptions): training, T7, T3 and T8; M0, M1, M8 and M9 on the `v6` validation (no checkpoint of M10 and M11 passes both D48 gates)
- [x] T1 (MCR-Bench) of M11 as a recorded exception and of M10 and M12 as references (D52); T6 on MCR-Bench; spoken control on the seven models and degraded copies of the `v6` validation
- [x] T5 (form battery) of M11 (D52)
- [x] M13 (D53): training, T7, T3 and T1. The confidence rule works in AQA and SER; without the anchor VSC broke, and the watcher did not stop the run because of a bug in the job script
- [x] M14 (D55): the whole model with M13's rule and with VSC in training; training, T7 (from checkpoint 4,000 on), T3, T4 and T1, with the spoken control and the degraded copies. VSC did not break and the description weighs according to doubt in SER; AQA without description dropped (84.4 on T1), and the listening criterion fixed before training was not met

**Pending**

- [ ] Style controls R3 and R4; probes and arbitration (D17)
- [ ] T5 and T6 of M14, and M14 on `dev_seen` and `dev_heldout` of `v2` (the design names the last two, to measure forgetting)
- [ ] Carry these names into the other documents of `docs/` and the folders of `outputs/`

## 9. Folders and files

| Folder | What it is for | In git? |
|---|---|---|
| `src/lwim/` | The project code, as a Python package (`lwim` = *Listen When It Matters*) | Yes |
| `scripts/` | The commands: each file is an entry point (`uv run python scripts/<name>.py`), with usage in the docstring | Yes |
| `tests/` | Automated tests (`uv run pytest`); they run on the CPU, without downloading the model | Yes |
| `notebooks/` | Reproduction of the paper, interpretability and the model's architecture | Yes |
| `docs/` | Experiment documentation, in Portuguese: MCR-Bench data, experiment plan, decisions and results | Yes |
| `cluster/` | What runs on CIn's Apuana cluster (Slurm): `push.sh`, the `.sbatch` files and `pull_results.sh` | Yes |
| `splits/` | `mcr_bench.json`: fixed split of the MCR-Bench AQA and SER items (60/20/20 by audio file, D06), for the arbitration probes | Yes |
| `resources/` | Texts written to build the sets (`resources/ft/text_bank/`) | Yes |
| `configs/` | `base.yaml`, `local.yaml` (4-bit) and `apuana.yaml` (bf16); the code does not read them yet | Yes |
| `data/` | Large regenerable data: `data/ft/<set>/` | No |
| `outputs/` | Outputs: adapters and, for M14, the whole model (`outputs/ft/`), inference runs (`outputs/runs/`), selections (`outputs/selection/`) and reports | No |

### Retraining flow

```
~/Datasets/ft-sources  ──►  build_ft_dataset.py (leakage guard)  ──►  data/ft/<set>/
                                                                          │
                  train_ft.py (LoRA; M14: whole model)  ──►  outputs/ft/<model>/checkpoint-*/ and final/
                                                                          │
   run_inference.py --round DEV | E1 (eval_ft.sbatch, eval_ckpts.sbatch)  ──►  outputs/runs/<run>/
                                                                          │
     T1, T2: evaluate.py          T3: shortcut_report.py, e2_selection.py          T4: general_eval.py
     T6: lie_pair_report.py       T7: vsc_watch.py                                 T8: e3_comparison.py
```

In the `outputs/runs/` folders, the `E1_` prefix is T1 and the `DEV_` prefix covers T2, T3, T4 and T7 (the name of the items file at the end of the folder says which).

### Documents

| File in `docs/` | Content |
|---|---|
| `dados-mcr-bench.md` | Actual format of the MCR-Bench JSONs, statistics and problems in the data |
| `plano-experimentos.md` | Rounds R0 to R5 and those of the retraining, file formats, metrics |
| `decisoes.md` | Decisions taken (D01 to D56) and pending |
| `resultados-reproducao.md` | Our numbers next to the paper's, in bf16 and 4-bit |
| `resultados-finetuning.md` | All retraining results, section by section |

### Code

| Part of `src/lwim/` | Role |
|---|---|
| `data/` | Loads MCR-Bench, the splits, the audio swap (R4) and the check of the MELD labels (D24) |
| `model/` | Loads the model (bf16, 4-bit, with adapter), builds the prompt and scores the valid answers over the whole sequence |
| `inference/` | Inference runs with resume, and reading and writing `outputs/runs/` |
| `eval/metrics.py`, `parsing.py`, `bootstrap.py` | The paper's metrics, parsing of the generated answer and paired bootstrap intervals (T1, T2) |
| `eval/shortcuts.py` | Metrics of the paired validation and the D32 rule (T3) |
| `eval/general.py` | General evaluation (T4) |
| `eval/lie_pairs.py` | Lie pairs (T6) |
| `eval/e2_rule.py`, `eval/doubt.py` | The D48 rule and the watcher (T3, T7), and the comparison by doubt (T8) |
| `ft/sources.py`, `guard.py`, `text_bank.py` | Training sources, leakage guard and text bank |
| `ft/items.py`, `items_v4.py`, `items_v5.py`, `items_v6.py` | Building the items of each set |
| `ft/aqa_pairs.py`, `degrade.py`, `style_gate.py`, `spoken.py`, `targets.py`, `derive.py` | AQA pairs, audio degradation, style gate, spoken description, taught answers of `v6`, derived sets |
| `ft/collate.py`, `trainer.py`, `train_setup.py` | Batches, loss on the answer only with the consistency term, setup of LoRA and of the whole model |
| `interp/` | Attention knockout and the description forms (T5) |
| `probes/`, `arbitration/`, `reporting/` | Probes, arbitration and final tables (partly only sketched; pending, D17) |

Scripts by purpose:

| Purpose | Scripts |
|---|---|
| Sets | `download_ft_sources.py`, `build_ft_dataset.py`, `derive_ft_dataset.py`, `make_spoken_v5.py`, `finalize_v5.py`, `make_e2_targets.py`, `make_meld_spoken_dev.py` |
| Text banks | `author_text_bank.md`, `author_aqa_pairs.md`, `author_caption_questions.md` and the export and check scripts |
| Training | `train_ft.py` |
| Inference | `run_inference.py`, `check_scoring.py` |
| Tests | `evaluate.py` (T1, T2), `shortcut_report.py` and `e2_selection.py` (T3), `general_eval.py` (T4), `description_form_tests.py` (T5), `lie_pair_report.py` (T6), `vsc_watch.py` (T7), `e3_comparison.py` (T8), `harm_diagnosis.py`, `encoder_probe.py` |
| Interpretability | `attention_knockout.py`, `summarize_knockout.py`, `chat.py` |
| Arbitration (pending) | `train_probes.py`, `run_arbitration.py`, `make_report.py` |

On the cluster (`cluster/apuana/`): `push.sh` and `pull_results.sh` (local machine), `setup_env.sh` (login node), `train_ft.sbatch` (training), `eval_ft.sbatch` (one test run), `eval_ckpts.sbatch` (several checkpoints of one training run in a single job), `run_reproduction.sbatch` and `run_method.sbatch`. The project folder on the cluster is not a git clone: the code goes over `rsync`, and `SOURCE.txt` records the source commit.

## 10. Usage

The full list of commands, including how to build each set, is in [AGENTS.md](AGENTS.md), section "Comandos". The essentials:

```bash
uv sync --extra local --extra dev     # local machine (4-bit) with pytest and ruff
uv run pytest
```

PyTorch needs a CUDA 12.8 or newer build for the RTX 5070; `pyproject.toml` already points to the index `https://download.pytorch.org/whl/cu128`. The MCR-Bench data comes from a zip on Google Drive (link in [docs/dados-mcr-bench.md](docs/dados-mcr-bench.md)); the code looks for it in `~/Datasets/MCR-Bench/MCR-Bench`, or in `MCR_BENCH_ROOT`.

**Reproducing the base paper.** On the local machine, in 4-bit: `uv sync --extra local`, `uv pip install ipykernel`, and run `notebooks/reproduction.ipynb` in order (start with `LIMIT = 20`; with `LIMIT = None` it takes about 3.5 hours on an RTX 5070). On Apuana, in bf16:

```bash
FT_VERSION= bash cluster/apuana/push.sh             # local: code and MCR-Bench
ssh apuana                                          # login node, with the CIn VPN up
cd ~/listen-when-it-matters
bash cluster/apuana/setup_env.sh                    # once: environment and model
sbatch cluster/apuana/run_reproduction.sbatch
exit
bash cluster/apuana/pull_results.sh                 # local: brings outputs/ back
```

**Building a set** (example: `v6`):

```bash
uv run python -I scripts/download_ft_sources.py                  # sources in ~/Datasets/ft-sources
uv run python -I scripts/build_ft_dataset.py --check-only        # leakage guard only
uv run python -I scripts/build_ft_dataset.py --version v6 --recipe v6 --seed 0 --per-task-cap 40000 \
    --pairs resources/ft/text_bank/aqa_pairs.jsonl --vsc-anchor 1000
uv run --with kokoro python scripts/make_spoken_v5.py --data data/ft/v6      # spoken descriptions
uv run python scripts/finalize_v5.py --data data/ft/v6
uv run python scripts/make_e2_targets.py items --data data/ft/v6             # items M0 scores
uv run python scripts/make_e2_targets.py derive --data data/ft/v6 --run outputs/runs/DEV_bf16_base_v6_base_targets
```

**Training a model** (on Apuana, after `FT_VERSION=v6 bash cluster/apuana/push.sh`; example: M8's recipe):

```bash
MODE=lora FT_VERSION=v4 RUN=<model folder> \
    TRAIN_ARGS="--rank 16 --alpha 32 --lr 1e-4 --epochs 1 --grad-accum 2 --group-by-unit --consistency-beta 0.5 --gradient-checkpointing" \
    sbatch cluster/apuana/train_ft.sbatch
```

**Testing a model:**

```bash
# T1 on Apuana, and the metrics on the local machine
ROUND=E1 ADAPTER=outputs/ft/<model>/final TAG=<model> BASELINE_TAG=base EXCLUDE_SER_SUSPECT=1 sbatch cluster/apuana/eval_ft.sbatch
uv run python scripts/evaluate.py --run outputs/runs/E1_bf16_<model> --baseline outputs/runs/E1_bf16_base

# T3 with generated answers, several checkpoints in one job, and the D48 rule
RUN=E2_1_base PREFIX=E2_1 STEPS="1000 2000 final" ITEMS=data/ft/v6/dev_paired.jsonl GENERATE=1 \
    sbatch --time=08:00:00 cluster/apuana/eval_ckpts.sbatch
uv run python scripts/e2_selection.py --out outputs/selection/e2 \
    --base outputs/runs/DEV_bf16_base_gen_v6_dev_paired=data/ft/v6/dev_paired.jsonl \
    --candidate E2.1-final outputs/runs/DEV_bf16_E2_1_final_gen_dev_paired=data/ft/v6/dev_paired.jsonl

# T4, T6 and T7
uv run python scripts/general_eval.py --rule generation --out outputs/general_eval/<name> --model ... --compare ...
uv run python scripts/lie_pair_report.py
uv run python scripts/vsc_watch.py final=outputs/runs/DEV_bf16_E2_1_final_dev_vsc_watch
```

The jobs ask for a large GPU by default. To accept a 24 GB RTX 3090, lower `MIN_VRAM_GB` and change the `--exclude`; see the header of each sbatch.

## 11. References and license

- Wang, C., Deng, G., Yang, X., Qiu, H., Zhang, T. *When Audio and Text Disagree: Revealing Text Bias in Large Audio-Language Models*. EMNLP 2025, pp. 4878-4888. https://aclanthology.org/2025.emnlp-main.246/ · Benchmark: https://github.com/WangCheng0116/MCR-BENCH
- Cho, H., Yoo, S., Jang, J., Kim, C., Chung, J. S. *Who Wins the Conflict? Mechanistic Interpretability of Text Bias in Audio LLMs*. arXiv:2606.18924, 2026.
- Chu, Y. et al. *Qwen2-Audio Technical Report*. arXiv:2407.10759, 2024.
- Alain, G., Bengio, Y. *Understanding intermediate layers using linear classifier probes*. arXiv:1610.01644.
- Leng, S. et al. *Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding*. CVPR 2024.

Code under the MIT license (see `LICENSE`). The MCR-Bench data is not redistributed here; its license is being checked (see [docs/dados-mcr-bench.md](docs/dados-mcr-bench.md)).
