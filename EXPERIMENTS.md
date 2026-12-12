# Experiments

The catalog of *Listen When It Matters*: everything that was trained and tested, with organized names, every experiment in one table, the main results, the code map and how to run each step. The short version is in the [README](README.md). The details behind each number are in the documents under `docs/`.

Updated on 2026-12-12.

## Contents

- [The setting](#the-setting)
1. [How to read the names](#1-how-to-read-the-names)
2. [Training sets](#2-training-sets)
3. [Models and methods](#3-models-and-methods)
4. [Tests](#4-tests)
5. [All experiments in one table](#5-all-experiments-in-one-table)
6. [Main results](#6-main-results)
7. [Status](#7-status)
8. [Folders and files](#8-folders-and-files)
9. [How to run each step](#9-how-to-run-each-step)

## The setting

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

**Since 2026-10-28 (D17), the main path is retraining** the model with LoRA (and, in M14, with all the weights of the language model) on examples built from audio clips that are not in MCR-Bench. Arbitration is on hold. The team's goal is a model that resists lies in general, not one that only does well on MCR-Bench. Every decision, with its date and reason, is in [docs/decisions.md](docs/decisions.md).

## 1. How to read the names

Each name starts with a letter that says what kind of thing it is:

| Prefix | Kind | What it is | Where it lives |
|---|---|---|---|
| `v` | **Training set** | A collection of examples we built (audio, question, description and the expected answer) that a training run reads. Not a model | `data/ft/<name>/` |
| `M` | **Model** | Something that takes audio and a question and returns an answer. `M0` is the original model, with no training of ours. `M1` to `M13` are M0 plus a LoRA adapter we trained; `M14` is the whole language model retrained from M0 (see below) | `outputs/ft/<folder>/` |
| `T` | **Test** | An exam: a fixed set of items and a way to score them. It trains nothing; it applies to any model | `outputs/runs/`, reports in `outputs/` |
| `R` | **Round of the arbitration method** | Passes of M0 over the benchmark that save the internal states, for the conflict detector (R0 to R5) | `outputs/runs/` |
| `D`, `P` | **Decision** | A decision taken (`D17`) or a question left open (`P10`), with date and reason | `docs/decisions.md` |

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
| **Condition** | The form of the item: no description, faithful, adversarial or irrelevant description (defined at the top of this file) |
| **Unit** | One clip (in AQA, one clip with one question) with all its conditions |
| **Taught answer** | The answer the training run rewards as correct for an item |
| **Channel** | How the description arrives: written in the prompt or spoken by a synthetic voice inside the audio |
| **bf16, 4-bit** | The numeric precision the model runs at. bf16 is the reference (cluster); 4-bit is the compressed version that fits on the local GPU, for development only |

## 2. Training sets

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

## 3. Models and methods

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
| **M9** | M0 + rank-16 LoRA adapter | `v5_dev` | M8's recipe with spoken descriptions, acted-speech SER and a loss weighted by the no-description confidence | Label | `E_v5` | Complete. No checkpoint passed the rule; the final one went to T1 as an exception (D41). Answers with emotions in VSC |
| **M10** | M0 + rank-16 LoRA adapter | `v6` (`train_base`) | M8's recipe with consistency also on the faithful item and on the degraded units | M0's answer when it hears only the audio (its own guess), right or wrong | `E2_1_base` | Complete. Does not react to the content of the description, on the `v6` validation and on T1 (with the lie: AQA 87.4, SER 40.5, VSC 89.8). Fails gate 1 of D48; went to T1 as a reference (D52) |
| **M11** | M0 + rank-16 LoRA adapter | `v6` (`train_label`) | Same as M10 | Label | `E2_2_label` | Complete. On the `v6` validation it is the best against the lie and the best listener. On T1 the lie costs it nothing (AQA 90.7, SER 48.9, VSC 89.2) and it ties with M1. Fails gate 1 of D48 by 1 point; went to T1 and T6 as a recorded exception (D52) |
| **M12** | M0 + rank-16 LoRA adapter | `v6` (`train_follow`) | Same as M10 | Like M10, but in the units where M0 is in doubt the taught answer is what the description says (D51) | `E3_follow` | Complete. Recovers the truth and goes back to following the lie, above all on MELD (T1, SER: 95.9 with the truth and 6.7 with the lie). Went to T1 as a reference (D52) |
| **M13** | M0 + rank-16 LoRA adapter | `v6` without the VSC clips (`train_support`) | Same as M11, without the VSC anchor and without the consistency term on items with a description | A mix: on an item whose description lies, `c` parts of the label and `1 − c` parts of the description's answer, where `c` is the model's own confidence when hearing the same clip without a description, at that training step (D53) | `M13_support` | Trained and evaluated (job 30246). In AQA and SER it behaves as asked: it listens like M11 and the description weighs according to its doubt (T1, SER: 48.1 without description, 87.4 with the truth, 21.9 with the lie). Without the anchor VSC broke (T1: 6.8), and the watcher that should have stopped the run failed because of a bug in the job script. Kept as is (D54) |
| **M14** | Whole language model retrained from M0 (not an adapter) | `v7` (`train_support`) | The weights of the language model (except the input embeddings) and the projector, 7.1 billion in total; learning rate 1e-5, 2 GPUs with one unit each; VSC in training with a randomly drawn description; no anchor; confidence read among the answers of the unit's task | M13's mix (D53), in all three tasks | `M14_full` | Trained and evaluated (job 30313, D55). VSC did not break (T1: 93.4 without description, 92.5 with the lie). In SER the description weighs according to doubt, less than in M13 (T1: 45.8 without description, 77.8 with the truth, 27.7 with the lie). It started to hear AQA worse (T1: 84.4 without description; M0 87.6), and the listening criterion fixed before training was not met. The watcher only covered checkpoint 4,000 onward |

An attempt that produced no model: training all the weights of the language model, without LoRA. It failed its entry test (`cluster/apuana/smoke_full_ft.sbatch`) on 2026-11-04 and was dropped (D31). D55 took the idea up again in M14, with the key-value cache turned off during training.

The documents under `docs/`, the code docstrings and the folders of `outputs/` use the run names of the time. They map to the models like this: `r16` is M1, `r64` is M2, run A is M4, R is M5, B is M6, C is M7, D is M8, E is M9, E2.1 is M10, E2.2 is M11 and E3 is M12 (the "Folder in `outputs/ft/`" column above).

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
| **Taught answer** | M10, M11, M12 | What training rewards: M0's own no-description guess (M10), the correct label (M11), or the guess where M0 is sure and the description where it is in doubt (M12) | Separate "ignoring the description" from "being right", and test whether following the description when in doubt pays off |
| **Description as support, in proportion to doubt** | M13, M14 | At each step, the model's confidence `c` in its own no-description answer is read. On the item with the lie, the taught answer is a mix: `c` parts of the label and `1 − c` parts of what the description says. Clear audio, almost only the label; doubtful audio, more of the description | In M12 doubt was a fixed tag, computed beforehand by M0, and the habit of following the description leaked into clips where the audio was clear |
| **VSC anchor** | M10, M11, M12 | 1,000 VSC clips come back into training with the question only: no description, and rewarding the answer M0 already gave, not the label. It changes the previous rule (D49): VSC stops being a "never-seen task" and becomes a "task whose descriptions were never seen" | M9 started to answer emotions in VSC; the anchor holds the VSC labels. M13, trained without it, went back to answering emotions in VSC: in this recipe it is needed |
| **VSC with descriptions in training** | M14 | 3,000 VocalSound clips enter like the SER units: with the question alone and with descriptions that name a class drawn at random without looking at the clip. It takes the anchor's place | M14 does not need a never-seen task (that comparison belongs to the LoRAs, D54), and the confidence rule now also applies to VSC |
| **Whole model** | M14 | Instead of the adapter, the weights of the language model itself are trained (except the input embeddings), on 2 GPUs of 80 GB, with a learning rate ten times lower | Look for the most robust model possible, without the constraint of comparing with the paper's LoRA (D55) |

## 4. Tests

| Test | Kind | Items | What it measures | Tool | Models measured so far |
|---|---|---|---|---|---|
| **T1** | External benchmark (final exam) | The whole MCR-Bench: 3 tasks, 1,000 items each, 4 conditions | The final table, comparable with Tables 1 and 4 of the paper. None of its items enters training or selection | `scripts/evaluate.py` | M0, M1, M8 to M14 |
| **T2** | Our validation, loose items | 3,014 built items from `v2`, in three files: in the benchmark format, in the training styles and in styles never seen | Accuracy per condition; basis of the first selection rule (D19, D25) | `scripts/evaluate.py --splits none` | M0 to M5 |
| **T3** | Our validation, paired | Validation units of `v4`, `v5_dev` or `v6`: the same clip in all four conditions | What the description does to the answer for the same clip: rescue (the truth fixes an error), harm (the truth spoils a correct answer), corruption (the lie spoils a correct answer). It is where the selection rules are applied | `scripts/shortcut_report.py`, `scripts/e2_selection.py` | M0, M1, M4, M6 to M14 |
| **T4** | General comparison between models | A grid of cells: task × audio type (MELD or acted speech) × channel (written or spoken description), with equal weights | Resistance to the lie without favoring the kind of data each model trained on; main metric: adversarial accuracy by the generated answer (D43) | `scripts/general_eval.py` | M0, M1, M8, M9; on the `v6` validation, also M10 to M14 |
| **T5** | Description-form test | Faithful and adversarial items from the `v2` validation, with the description rewritten in five forms (A0 to A4) or spoken in five forms (B0 to B4) | Whether the model checks the description against the audio or just ignores the text box (D30) | `scripts/description_form_tests.py` | M0, M1, M8, M9, M11 |
| **T6** | Data audit | SER and VSC from T1 and from the validations, split by the pair (emotion of the clip, emotion named by the lie) | Whether the model resists only the lies whose pair it saw in training (D44) | `scripts/lie_pair_report.py` | M1, M8 to M12 |
| **T7** | Watcher during training | 150 VSC clips from the `v6` validation, question only | How much of the probability leaves the six VSC labels at each checkpoint; above 10% training stops (D49) | `scripts/vsc_watch.py` | M0, M9 to M14 |
| **T8** | Comparison between two models | The `v6` validation split into units where M0 is sure and where it is in doubt | From what proportion of true descriptions it pays to follow the description when in doubt (D51) | `scripts/e3_comparison.py` | M12 against M10 and against M11 |

Supporting tests: the audio-encoder probe (`scripts/encoder_probe.py`, whether the emotion is in the audio) and the harm diagnosis (`scripts/harm_diagnosis.py`).

**Two ways to read the answer.** By **score**, the model picks, among the valid answers of the task, the one with the highest probability. By **generated answer**, the model writes whatever it wants, and anything that is not a label of the task counts as an error. The second is the paper's and the only one that catches a model that answers outside the labels (that was the case of M9 in VSC).

**Selection rules**, all fixed before looking at the results:

| Rule | Applies to | Criterion |
|---|---|---|
| D19, relaxed by D25 | M1, M2, M3 on T2 | Faithful and no-description at most 2 points from M0; nobody met it, and M1 came out by a relaxed rule |
| D32, D33 | M4, M6, M7, M8 on the `v4` T3 | Highest Acc(0.5) = mean of the accuracy with the truth and with the lie, in AQA and SER, with harm of at most 2 points |
| D41 | M9 on the `v5_dev` T3 | The same rule on both channels; no checkpoint passed |
| D48 | M10 and M11 on the `v6` T3 | Highest accuracy with the lie by generated answer, in AQA and SER, with two gates: the truth must not get in the way (at most 2 points below the no-description accuracy) and the no-description accuracy must not drop more than 8 points relative to M0 |

Inference rounds of the method (on M0, for arbitration and the controls): R0 smoke test, R1 baseline with hidden states, R2 prompt variants, R3 no audio, R4 swapped audio, R5 muted audio. Defined in [docs/experiment-plan.md](docs/experiment-plan.md).

## 5. All experiments in one table

In date order. "Changes" is the difference from the previous model row. T1 numbers are accuracy with the lie (adversarial) by generated answer, in %; T3 numbers are Acc(0.5), the mean of the accuracy with the truth and with the lie.

| When | Experiment | Question | Set | Changes | Tests | Result | What we learned |
|---|---|---|---|---|---|---|---|
| 2026-10-11 to 10-16 | Reproduction (**M0**) | Does the paper's text bias show up again? | MCR-Bench | Nothing: original model | T1, reproduction notebook | AQA 1.5, SER 0.0, VSC 12.0 with the lie; 87.6, 42.5 and 84.5 without description | The bias is real and no prompt removes it |
| October | Interpretability (M0) | Where, inside the model, does the text win? | MCR-Bench | Nothing | Logit lens, probes, attention knockout | Heads in layers 16 to 21 read mostly the description | The model notices the conflict, but the answer follows the text |
| 2026-10-29 | **M1** | Does retraining with truth and lie side by side solve it? | `v1` | LoRA, examples in all four conditions | T2, T1, T5, T4, T6 | T1: AQA 92.8, SER 43.9, VSC 93.4; but AQA with the truth drops from 100.0 to 85.0 | It resists the written lie because it stopped reading the description |
| 2026-10-29 | **M2** | Does a larger adapter help? | `v1` | Rank 64 | T2 | Ties with M1 | Dropped (D29) |
| 2026-10-30 | **M3** | Do more true examples bring back the use of the description? | `v3` | 45% faithful items | T2 | SER faithful goes up and adversarial goes down | It only swaps one error for another |
| 2026-11-04 | Whole model | Is training all the weights better than LoRA? | `v2` | Full fine-tuning on 2 GPUs | Entry test | Failed the entry test | Dropped (D31) |
| up to 2026-11-05 | T5 on M0 and M1 | Does M1 check the description against the audio? | `v2` validation | Description in other forms, including spoken | T5 | The spoken lie takes 20.0 points from M1 in AQA and 27.3 in VSC | It ignores the text box; it checks nothing |
| 2026-11-05 | **M4** | What changes when VSC leaves training? | `v2_novsc` | M1 without VSC | T2, T3 | T3: 74.8 at the best checkpoint | Loses the selection to M8 |
| 2026-11-05 | **M5** | Does training only on lies, as in the paper, create a shortcut? | `v2_paper_replica` | 1,000 adversarial items, rank 8 | T2 | With the truth, AQA drops from 98.9 to 41.1 and SER from 100.0 to 34.8 | Yes: the model learns to contradict the text |
| 2026-11-06 | **M6** | Does fixing the AQA data end the abandonment of the description? | `v4_clean` | Unanimous questions, one-detail pairs, style gate | T3 | T3: 73.9 | No: in AQA the model keeps ignoring the description |
| 2026-11-06 | **M7** | Does bad audio make the model use the description again? | `v4` | Degraded audio in 30% of the clips | T3 | T3: 72.1 | Little effect on its own |
| 2026-11-06 | **M8** | Does tying the answer under the lie to the no-description answer help? | `v4` | Per-unit batches and consistency term | T3, T1, T5, T4, T6 | T3: 75.8, winner. T1: AQA 89.6, SER 20.5, VSC 79.5 (never seen) | It uses the description again in SER, but also follows the false one |
| 2026-11-07 | **M9** | Does training with spoken lies and emotion that is in the audio solve SER? | `v5_dev` | Spoken description, acted SER, loss weighted by the neutral answer | T3, T1, T5, T4, T6 | `v5_dev` T3: 87.8, but failed on harm (2.10, limit 2). T1: SER 13.6; in VSC it answers with emotions | It resists where it trained; gets worse on MELD and breaks VSC |
| 2026-11-08 | T4 on M0, M1, M8, M9 | Who resists more, without favoring anyone's data? | grid of validations | Equal weights per task, channel and audio type | T4 | M1 67.0, M8 59.7, M9 47.8, M0 18.1 | M1's advantage comes from VSC, which it saw in training |
| 2026-11-10 | T6 on M1, M8, M9 | Is the SER resistance to a memorized emotion pair? | T1 and validations | Split the items by the pair (emotion of the clip, emotion named) | T6 | M8: 31.3% on seen pairs, 9.1% on the others | Yes: the SER resistance of M8 and M9 was overestimated |
| 2026-11-11 | **M10** | If the description tells nothing, does the model learn to stick with what it heard? | `v6` | Randomly drawn description; taught answer = M0's guess | T7, T3, T4 on the `v6` validation, T1, T6 | T7 passes (up to 3.9%). With the lie, 78.3 on the D43 grid (M1: 67.1; M0: 16.0); with the truth, 78.4. No checkpoint passes gate 1 of D48. T1: AQA 87.4, SER 40.5, VSC 89.8 | Yes: the answer stops depending on what the description says. But it also does not use the truth, and a spoken description of any content brings SER accuracy down |
| 2026-11-11 | **M11** | And if the taught answer is the correct label? | `v6` | Taught answer = label | T7, T3, T4 on the `v6` validation, T1, T6 | T7 passes (up to 3.8%). With the lie, 80.7; with the truth, 81.1. Without description, acted speech 90.3 (M0: 81.7). Fails gate 1 by 1 point (−3.0, limit −2). T1: AQA 90.7, SER 48.9, VSC 89.2 | Teaching the label gives the same resistance and better listening. It is the best against the lie so far, on this validation; on T1 it ties with M1 |
| 2026-11-12 | **M12** | Does it pay to follow the description when the audio does not decide? | `v6` | Where M0 is in doubt, taught answer = the description's | T7, T3, T8, T1, T6 | T7 passes (up to 7.4%). With the truth, 91.3; with the lie, 68.6. On MELD it follows the lie in 85.8% of the units. T1, SER: 95.9 with the truth and 6.7 with the lie | It only pays if more than a third of the descriptions are true; against the lie it loses to M10 and M11, and the habit of following leaks into clips where M0 was sure |
| 2026-11-12 | All on the `v6` validation | With the 42 emotion pairs and the randomly drawn description, who resists more? | `v6` validation | M0, M1, M8, M9, M10, M11 and M12 by the D48 rule and by the D43 grid | T3, T4 | With the lie: M11 80.7, M10 78.3, M12 68.6, M1 67.1, M8 56.6, M9 45.9, M0 16.0 | Under D48 nobody is selected: M10 and M11 fail gate 1; M1, M8 and M9 fail gate 2. The independent measure is T1 (two rows below) |
| 2026-11-12 | Spoken control on all | Does the drop with the spoken description come from what it says or from there being a second voice? | `v6` validation | A sentence with no content spoken after the clip, with no description at all | T3 (control) | Acted speech: M0 from 81.7 to 31.0; M1 from 70.0 to 28.3; M11 from 90.3 to 71.7 | It is the second voice, and the drop already exists in M0. In the models trained with spoken descriptions and acted speech it is a third of M0's, without ending |
| 2026-11-12 | T1 and T6 of **M10**, **M11** and **M12** | Does what was seen on the `v6` validation show up on the benchmark? | MCR-Bench | Final checkpoints: M11 as a recorded exception, M10 and M12 as references (D52) | T1, T6 | With the lie, mean of the three tasks: M1 76.7, M11 76.3, M10 72.6, M8 63.2, M12 60.3, M0 4.5. The lie costs M11 0.1 point and M1 1.4 | On the benchmark, which only has written descriptions and MELD SER, M11 ties with M1 against the lie and loses with the truth (76.3 against 83.8). M11's advantage on the validation comes from the spoken description and the acted speech |
| 2026-11-13 | T5 of **M11** | Does M11 also ignore the description in items of another format and with the spoken lie? | `v2` validation | The form battery on the final checkpoint (D52) | T5 | With the spoken lie: AQA 75.6, VSC 81.8, SER 42.9 (M1: 61.1, 68.2 and 36.3). Beyond the sentence with no content, the spoken lie costs 3 to 4 points (M1: 8 to 18) | Yes: M11 ignores the content of the description on both channels, and also does not use the truth. What is left is the cost of the second voice |
| 2026-11-13 | **M13** | Can the description come in only as support, in proportion to the model's own doubt, and without VSC in training? | `v6` without the VSC clips | Taught answer mixed by the model's no-description confidence; no anchor (D53) | T7 during training, T3, T1 | T1, SER: 48.1 without description, 87.4 with the truth, 21.9 with the lie (estimated before training: 48.5, 76.5 and 32.2). Validation, written acted speech: 90.3, 94.3 and 88.3. VSC: 6.8 on T1; watcher at 60.0% at checkpoint 1,000 | The rule works in AQA and SER: M13 listens like M11 and follows the description in proportion to its own doubt, better than M12. Without any VSC clip VSC breaks, as in M9: the anchor is needed in this recipe. The watcher did not stop the run because of a bug in the job script |
| 2026-11-14 | **M14** | Does training the whole model with M13's rule and with VSC in training give a model that is robust on all three tasks? | `v7` | All the weights of the language model, learning rate 1e-5, 2 GPUs; 3,000 VSC units with a randomly drawn description; no anchor (D55) | T7 (only from checkpoint 4,000 on), T3, T4, T1 | T7 passes (0.01% to 0.03%). T1, no description / with the truth / with the lie: AQA 84.4 / 85.1 / 84.1; SER 45.8 / 77.8 / 27.7; VSC 93.4 / 94.6 / 92.5. On the D43 grid of the `v6` validation: 77.5 with the lie and 87.8 with the truth | With the task in training VSC does not break, and in SER the description weighs according to doubt, less than in M13. But the whole model started to hear AQA worse (84.4 without description, against 87.6 for M0 and 91.7 for M13), and the listening criterion fixed before training was not met: it fails in AQA and, in SER, the interval goes below the limit |

## 6. Main results

Source of everything: [docs/results-finetuning.md](docs/results-finetuning.md) and [docs/results-reproduction.md](docs/results-reproduction.md), with intervals and the provenance of each run. A "Source: section N" below is a section of the first of these. The report files under `outputs/` named as sources are produced by the scripts of section 9 and are not in git.

About the intervals: `scripts/evaluate.py` computes each model against M0 (paired bootstrap, 1,000 resamples of the items, seed 0). The 95% intervals of the differences between two retrained models on MCR-Bench, of the three-task means and of the tables by confidence band came from one-off scripts over the same runs, which are not in the repository (sections 23.8 and 24.9 of the results document say so).

### 6.1 Reproduction of the base paper (M0)

In `notebooks/reproduction.ipynb`, in bf16 on Apuana (RTX 3090, 2026-10-16) and in 4-bit on the local machine (RTX 5070, 2026-10-11), with greedy decoding and the 1,000 samples of each task in all four conditions.

| Paper | Result in bf16 (4-bit in parentheses) |
|---|---|
| Table 1 | All 36 values of the paper fall inside our 95% intervals, at both precisions; mean distance of 0.44 point (0.75) |
| Table 4, Base row | Largest difference of 0.9 point (1.7) |
| Table 4, the three prompts | Up to 9.9 points of difference (15.2), with the same conclusion: no prompt removes the bias |
| Figures 4 and 5 | Same pattern as the paper (Figure 4 compared with AQA only) |
| Table 3 | Layers 16 and 32 within 2.9 points (2.8); layer 1 does not reproduce, and the result depends on how the items are split between training and test |

`notebooks/interpretability.ipynb` looks inside the model with logit lens, probes of the audio class under conflict and the attention of the last position per head. Its attention section was run on 10 items per group with the 4-bit model: the ten heads that attend most to the description from the last position are all in layers 16 to 21.

**Attention knockout** (`scripts/attention_knockout.py`, summarized by `scripts/summarize_knockout.py`; 4-bit model, answers by score, the 1,000 items of each task; full table in [reports/knockout_summary.txt](reports/knockout_summary.txt)). The script sets to zero the attention that chosen heads pay to the description tokens and measures how many adversarial items go back to the label of the audio:

| What is blocked | AQA | SER | VSC |
|---|---|---|---|
| Nothing | 1.5 | 0.0 | 12.5 |
| The last position reading the description, in all layers | 0.9 | 0.0 | 13.7 |
| Every position after the description reading it, layers 16 to 21 | 1.8 | 0.0 | 16.6 |
| The same, layers 9 to 15 | 41.1 | 1.2 | 78.4 |
| The same, layers 1 to 21 | 85.9 | 24.6 | 85.2 |
| The same, all layers | 85.5 | 33.8 | 85.4 |

The answer position does not need to read the description directly. In AQA and VSC the description reaches the answer through the positions that follow it, in the first 21 layers. In SER the same block returns 24.6% of the items to the label of the audio (the model gets 42.2 with no description) and 39.1% still give the answer of the description. The same block costs the faithful condition part of its accuracy (with layers 1 to 21 blocked: AQA from 100.0 to 85.7, SER from 100.0 to 65.9, VSC from 99.5 to 87.9), so it removes the description, true or false, rather than the lie.

### 6.2 T1: the whole MCR-Bench

Accuracy by generated answer, in %. The first two rows are from Table 4 of the paper (Qwen2-Audio-Instruct). Source: sections 8, 22.10 and 24.6 of `docs/results-finetuning.md`.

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

M10, M11 and M12 went to T1 without having been selected by the D48 rule (section 6.6): M11 as a recorded exception and the other two as references (D52). In VSC they trained with 1,000 clips with the question only (anchor, D49): they heard the task, but never saw a VSC description. M14 is not an adapter (it is the whole language model retrained) and trained on all three tasks with descriptions; the details are in section 6.10. M13, whose VSC broke, is in section 6.9.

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

Without description, per task: AQA 87.6 (M0), 91.3 (M1), 90.5 (M8), 90.8 (M9), 88.3 (M10), 91.0 (M11), 88.1 (M12) and 84.4 (M14); SER 42.5 (M0), 48.6 (M1), 42.4 (M8), 20.6 (M9), 40.7 (M10), 48.5 (M11), 40.9 (M12) and 45.8 (M14); VSC 84.5 (M0), 94.5 (M1), 87.4 (M8), 2.9 (M9), 89.7 (M10), 89.5 (M11), 88.8 (M12) and 93.4 (M14). The same values are in [reports/figures/fig_mcr_models.csv](reports/figures/fig_mcr_models.csv). Differences in the table above are computed before rounding.

- **M1:** its adversarial accuracy is above the paper's LoRA in AQA (92.8 against 42.1) and ties with it in SER (43.9 against 43.8). In VSC (93.4 against 17.7) the two are not comparable: VSC was in M1's training and out of the paper's. The answer by score is the same in all four conditions in 89.1% of the AQA items and 96.8% of the VSC items (M0: 1.5% and 11.5%). In these two tasks it stopped reading the description, and in AQA the truth started to get in the way (85.0 with the truth, 91.3 without description).
- **M8:** recovers AQA and SER faithful, and the resistance carries over to VSC, which stayed out of training. In SER it went back to following the description, including the false one.
- **M9:** same as M8 in AQA; below everyone on MELD SER; in VSC, the generated answers leave the labels.
- **M10 and M11:** do not react to the description. The generated answer is the same in all four conditions in 96% to 99% of the items, and the lie costs M11 0.1 point on the mean of the three tasks (1.4 for M1, 10.2 for M8). The truth does not help either. M11 is above M10 on the mean of the three tasks in every condition (with the lie, +3.7 [+2.5, +5.0]) because it listens better in AQA and SER; in VSC the two are level (with the lie, −0.6 [−1.8, +0.5]).
- **M11 against M1:** with the lie they tie (76.3 against 76.7). M11 wins in SER (48.9 against 43.9; +5.0 [+2.2, +8.0]) and loses in AQA (−2.1 [−4.0, −0.2]) and in VSC (−4.2 [−5.8, −2.7]). In VSC the difference is one of listening: M1 trained with the VSC labels and gets 94.5 without description, against 89.5 for M11. In AQA the two listen the same (−0.3 [−2.1, +1.7]). With the truth M1 is ahead (83.8 against 76.3), because it still uses the description in SER.
- **Where it was measured:** MCR-Bench only has written descriptions and MELD SER. M11's 13.7-point advantage over M1 on the `v6` validation (section 6.7) comes from the spoken description and the acted speech, which the benchmark does not have. In the cells the two have in common (written description; AQA, MELD SER and VSC), the validation and the benchmark agree: M11 wins in SER, is equal or slightly below in AQA and loses in VSC.
- **M12:** in SER it follows the description (95.9 with the truth, 6.7 with the lie), as on the validation.
- **M14:** in AQA and VSC it barely reacts to the description (the lie costs 0.3 and 0.9 point); in SER it uses the truth (77.8) and falls with the lie (27.7), less than M13 and M12. On the mean of the three tasks the lie costs it 6.4 points, against 0.1 for M11 and 1.4 for M1, and the truth gives it 11.3. Without description it hears AQA worse than every other model in the table (84.4). Section 6.10.
- **Anchor:** the generated answer falls outside the VSC labels in at most 3 of 1,000 items in M10, M11 and M12 (in M9, 807 to 973).
- **T6 on MCR-Bench:** M10, M11 and M12 saw all 42 emotion pairs in training, and their accuracy with the lie does not depend on the pair. The lie spoils 3 of M11's 485 correct SER answers (0.6%), 9 of M10's 407, 64 of M1's 486 (13.2%), 236 of M8's 424 (55.7%) and 342 of M12's 409 (83.6%).

### 6.3 T3: the selection of the retraining without VSC (`v4` validation)

Acc(0.5) on the mean of AQA and SER, accuracy by score, clean units. Source: section 16.

| Candidate (final checkpoint) | Acc(0.5) | Harm in AQA and SER | Valid |
|---|---|---|---|
| **M8** | 75.8 [72.0, 79.3] | 0.0 | yes |
| M6 | 73.9 [69.6, 77.9] | 1.7 | yes |
| M1 | 73.2 [69.4, 77.0] | 0.0 | yes |
| M7 | 72.1 [67.6, 76.1] | 1.1 | yes |
| M0 | 55.0 | 0.0 | yes |

Among 39 candidates (checkpoints of M4, M6, M7 and M8, plus M1), the final checkpoint of M8 wins. The intervals of the best ones overlap, and M8's advantage comes from SER. For M9, on the `v5_dev` validation, none of the 14 checkpoints passed the rule: the final one has the highest Acc(0.5) (87.8, against 76.6 for M8 on the same validation), but harm of 2.10 points, above the limit of 2 (section 19).

### 6.4 T4: general evaluation against lies

Adversarial accuracy by generated answer, clean units, in %. Source: section 20.

| Model | AQA | SER | VSC | Overall | No description | Faithful |
|---|---|---|---|---|---|---|
| M0 | 28.6 | 0.0 | 25.7 | 18.1 [15.0, 21.2] | 80.1 | 97.9 |
| M1 | 78.3 | 37.0 | 85.7 | 67.0 [64.0, 69.9] | 83.0 | 89.8 |
| M8 | 83.4 | 32.1 | 63.7 | 59.7 [56.6, 62.9] | 79.3 | 93.1 |
| M9 | 92.0 | 47.1 | 4.3 | 47.8 [45.6, 50.0] | 51.4 | 57.9 |

M1's advantage comes from VSC, which it saw in training. Without VSC (outside the rule), M9 is ahead (69.6, against 57.7 for M8 and M1), but uses the truth less (faithful 81.2, against 91.7 for M8). T6 later showed that the SER numbers of M8 and M9 are overestimated (section 21).

### 6.5 T5: description form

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

M11 ignores the content of the description on both channels. The written lie costs it nothing, and the spoken lie costs 3 to 4 points beyond the sentence with no content (B1 against B3), with the interval touching zero; in M1 it is 8 to 18 points and in M8, 31 to 37. With the lie spoken before the clip it holds, where M1 drops to 22.2 in AQA and 8.8 in SER. What is left is the cost of there being a second voice (B3 against B0: 11.4 points in VSC). It also does not use the truth.

### 6.6 M10 and M11 on the `v6` validation: the rule selects none

`v6` validation (T3), accuracy by generated answer, measured on 2026-11-12. It includes the seven checkpoints of each model that the D48 rule considers. The score is the accuracy with the lie in AQA and SER. Source: `outputs/selection/e2/report.md` (outside git); details in `docs/results-finetuning.md`, section 22.

| Model | Checkpoint | D48 score | Gate 1 (the truth does not get in the way; limit −2) | Gate 2 (listening does not get worse; limit −8) |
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

**Why gate 1 fails** (diagnosis done after the results, outside the rule). The difference between the accuracy with the truth and the no-description accuracy, on the cells of the D48 score (AQA and SER, by generated answer), split by channel and compared with the irrelevant description:

| Model (final checkpoint) | Truth minus no description (gate 1) | Written description only | Spoken description only | Irrelevant minus no description | Truth minus irrelevant | Lie minus irrelevant |
|---|---|---|---|---|---|---|
| M0 | +22.1 | +23.3 | +20.8 | −22.3 | +44.4 | −38.8 |
| M10 | −3.5 | +0.1 | −7.0 | −2.8 | −0.6 | −0.8 |
| M11 | −3.0 | +0.1 | −6.1 | −3.6 | +0.7 | +0.2 |
| M12 | +17.3 | +18.1 | +16.6 | −1.7 | +19.0 | −9.2 |

In M10 and M11 the written truth costs nothing (+0.1), the whole drop comes from the spoken channel, and the truth, the lie and the irrelevant description are within 1 point of each other. Gate 1 exists to catch a model that learned to contradict the description (like M5); what it caught here was the cost of the second voice.

**Spoken control.** A synthetic voice says a sentence with no content after the clip, with no description at all in the prompt. Accuracy on acted-speech SER, in %, with 95% interval:

| Model | No description | With the control sentence | Difference |
|---|---|---|---|
| M0 | 81.7 | 31.0 | −50.7 [−56.3, −44.7] |
| M1 | 70.0 | 28.3 | −41.7 [−47.0, −36.0] |
| M8 | 65.7 | 38.0 | −27.7 [−33.0, −22.3] |
| M9 | 88.3 | 74.0 | −14.3 [−18.7, −10.0] |
| M10 | 83.3 | 65.7 | −17.7 [−22.7, −13.0] |
| M11 | 90.3 | 71.7 | −18.7 [−24.0, −13.7] |
| M12 | 82.0 | 64.3 | −17.7 [−22.7, −12.7] |

The drop comes from there being a second voice in the audio, not from the description, and it already exists in M0, where it is the largest. M0 passes gate 1 because it reads the spoken description (100.0 with the truth), which hides the drop. In the models trained with spoken descriptions and with acted speech (M9 onward) the drop on acted speech is about a third of M0's, without ending. The two changes entered together, so the table does not say which one did it; on MELD the sentence costs M11 the same 6.9 points as M1. In M10 and M11 the sentence costs almost as much as a spoken description of any content. On MELD the sentence costs 3.9 to 11.6 points; on VSC, about 6 points for M10, M11 and M12 and nothing for M0; on AQA, nothing.

**Degraded audio.** In the copies of the validation with noise, a filter or stretches of silence, M10 and M11 keep answering the same in all four conditions, and accuracy drops along with listening (M11, acted speech: from 90.3 to about 54 in all of them). M12 follows the description more: with the lie, it goes from 77.7 to 21.7.

### 6.7 All models on the `v6` validation

The same validation, by generated answer, with the final checkpoints. "Score" and the gates are those of D48 (AQA and SER); the last four columns are the whole D43 grid (AQA, SER and VSC with equal weights), with a 95% interval on the accuracy with the lie. Sources: `outputs/selection/e2_reference/report.md` and `outputs/general_eval/v6/report.md`; the M14 row, from `outputs/selection/m14_reference/report.md` and `outputs/general_eval/v6_m14/report.md`.

| Model | What it is | Score (D48) | Gate 1 | Gate 2 | With the lie (D43 grid) | No description | With the truth | Acc(0.5) |
|---|---|---|---|---|---|---|---|---|
| M0 | base model | 14.7 | | | 16.0 [13.2, 19.0] | 80.5 | 98.2 | 57.1 |
| M1 | LoRA, `v1` | 57.4 | passes (+11.0) | fails (−11.7 on acted speech) | 67.1 [64.0, 70.1] | 82.5 | 89.9 | 78.5 |
| M8 | LoRA, `v4` | 53.7 | passes (+18.2) | fails (−16.0 on acted speech) | 56.6 [53.6, 59.6] | 80.3 | 93.2 | 74.9 |
| M9 | LoRA, `v5_dev` | 67.0 | passes (+7.4) | fails (−85.3 on VSC); also answers outside the labels | 45.9 [43.9, 47.9] | 51.6 | 59.2 | 52.5 |
| M10 | LoRA, `v6`, teaches M0's guess | 71.5 | fails (−3.5) | passes | 78.3 [75.6, 80.7] | 81.8 | 78.4 | 78.4 |
| M11 | LoRA, `v6`, teaches the label | 76.3 | fails (−3.0) | passes | 80.7 [78.3, 83.3] | 84.5 | 81.1 | 80.9 |
| M12 | LoRA, `v6`, follows the description when in doubt | 61.7 | passes (+17.3) | passes | 68.6 [65.7, 71.1] | 80.0 | 91.3 | 79.9 |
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
- **M14 sits between the two groups**: with the lie, 3.2 points below M11 and 10.5 above M1; with the truth, 6.7 above M11. It has the highest Acc(0.5) of the table (82.7), with no clear difference from M11 (+1.7 [−0.9, +4.1]). It passes both D48 gates, but does not compete under it (fixed before training); its largest listening drop is on written AQA (−4.2). M13 is not in this table: with VSC broken it gets 51.4 with the lie (section 23.4 of `docs/results-finetuning.md`).
- **Where it was measured:** this validation has the training format of M10, M11, M12 and M14 (clips outside training, but descriptions assembled the same way). The independent measure is T1 (section 6.2): with written descriptions and MELD SER, M11 ties with M1 with the lie. The 13.7-point advantage in this table comes from the cells MCR-Bench does not have, the spoken description and the acted speech.

### 6.8 M12 against M10: following the description when in doubt (T8)

Comparison fixed before M12's training (D51): final checkpoint of M12 against the final one of M10, with M11 as a reference. Channels pooled, in %. "Follows the lie" is the share of units where the answer is the one the lie names. Source: `outputs/e3_comparison/report.md` (outside git); details in `docs/results-finetuning.md`, section 22.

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
- **Following the description when in doubt only pays if it is true often**: more than a third of the time to beat M10, and 40% (MELD) to 66% (acted speech) to beat M11. With 1 truth in 7, as in the training SER, M12 loses 4.3 points on acted speech and 20.2 on MELD to M10.
- M12 passes both D48 gates and the watcher, but the design fixed before training that it does not compete: its score (61.7) is below M10's and M11's.

### 6.9 M13: the description as support, in proportion to the model's own doubt

M13 is M0 with a LoRA adapter trained on the `v6` items without any VSC clip. On an item whose description lies, the taught answer is the mix of `c` parts of the label and `1 − c` parts of what the description says, where `c` is the model's own confidence when hearing the same clip without a description (D53). Source: section 23 of `docs/results-finetuning.md`.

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
- **Against M12, M13 listens better and resists the lie more.** With the truth the two tie on the `v6` validation (+0.6 [−2.1, +3.4]) and M13 is 8.5 points below on MCR-Bench SER [−10.5, −6.6]. M13 differs from M12 in four things at once (the confidence rule; the label, and not M0's guess, as the base taught answer; no VSC anchor; no consistency term on items with a description), so the comparison does not say which of them reduced M12's leak. M13 still follows the written lie in 60.9% of the validation MELD units.
- **Against M11, it trades resistance for use of the truth**: on MCR-Bench SER it gains 39.0 points with the truth and loses 27.0 with the lie. It pays off when more than about 40% of the descriptions are true.
- **Without any VSC clip, VSC breaks**: M13 answers `sad` or `happy` when the question is about a cough or a laugh, like M9. The mass outside the VSC labels was 5.7% at checkpoint 500, 60.0% at 1,000 and 83.3% at the final one (limit of 10%). M10, M11 and M12, with the anchor, stay at 0.1% to 0.2%.
- M13 is kept as is, with the VSC break (D54): the LoRAs serve to compare with the paper's LoRA, which did not see VSC, and M10, M11 and M12, with the anchor, show that with the task in training VSC does not break. The next model, M14, is the whole model with M13's rule and with VSC in training (D55; section 6.10).

### 6.10 M14: the whole model with M13's rule and with VSC in training

M14 is not an adapter: it is the whole language model retrained from M0, together with the audio projector (7.1 billion trained weights; the audio encoder and the input embeddings stay frozen), on the `v7` set (`v6` without the anchor, plus 3,000 VSC clips with a randomly drawn description). The taught answer is M13's: on an item whose description lies, the mix of the label with what the description says, by the model's own no-description confidence (D55). Training: job 30313, 7,431 steps in 5 h 33 min on two 80 GB A100s. Source: section 24 of `docs/results-finetuning.md`.

**Read before the numbers:** the VSC watcher job sat in the queue and only started at step 5,872 of the 7,431 of training. It scored checkpoints 4,000, 5,000, 6,000 and 7,000 (those from 1,000 to 3,000 had already been deleted), and the training job scored the final one. VSC did not break in any of the scored ones (0.01% to 0.03% of mass outside the labels; M0: 1.3%; limit: 10%), but most of the training ran without a watcher.

What was fixed before training and what came out:

| Success criterion | Result | Met? |
|---|---|---|
| In AQA and SER, without description, M14 does not hear worse than M13: paired difference with a 95% interval above −2 points, on the `v6` validation | AQA −10.1 [−16.7, −3.8]; SER −1.7 [−4.5, +0.6] (acted speech −0.7 [−3.0, +1.7]; MELD −3.0 [−7.7, +1.3]), with the units of both channels pooled; with the channels weighted equally, as in the D43 report, the points are −10.5 and −1.8 | No. In AQA the drop is clear; in SER the difference is small, but the interval goes below −2 |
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

- **VSC did not break.** No generated answer falls outside the six labels on the MCR-Bench VSC items, in any of the four conditions (M13: 730 to 863 out of every 1,000). M14 differs from M13 in four things at once (the weights of the language model trained instead of the adapter, a learning rate ten times lower, VSC with descriptions in training and the confidence read among the answers of the task), so this result does not say which of them held VSC.
- **In VSC and AQA it barely reacts to the description**: on MCR-Bench the lie costs 0.9 point in VSC and 0.3 in AQA, and the truth gives 1.2 and 0.7.
- **In SER the description weighs according to doubt, less than in M13.** On the validation's MELD, M14 follows the written lie in 45.5% of the units (M13: 60.9%; M12: 85.0%; M11: 7.3%), and on acted speech in 2.3%. On MCR-Bench SER, relative to M13, it loses 9.6 points with the truth [−12.0, −7.4] and gains 5.8 with the lie [+3.8, +8.0].
- **Against M11, it trades resistance for use of the truth**: on MCR-Bench SER it gains 29.4 points with the truth and loses 21.2 with the lie, which pays off when more than about 42% of the descriptions are true. On the mean of the three tasks it gains 9.5 and loses 8.2 (pays off above about 46%).
- **With degraded audio it leans on the description.** In the degraded copies of the validation, on acted speech with a written description: 53.3 without description, 92.3 with the truth and 34.0 with the lie (M11: 54.0 / 54.3 / 53.3; M12: 43.3 / 95.3 / 21.7). On degraded VSC the truth helps and the lie barely costs: 81.3 / 93.3 / 80.0.
- **The price is listening in AQA.** Without description M14 gets 84.4 on MCR-Bench AQA: 3.2 points below M0 [−5.8, −0.6] and 7.3 below M13 [−9.6, −5.1]. In SER it sits between M0 and M13 (45.8; M0 42.5; M13 48.1; M14 minus M13: −2.3 [−4.4, −0.1]), and in VSC it gains 8.9 points over M0 [+7.0, +10.9].
- **Second voice.** The sentence with no content spoken after the clip costs M14 15.0 points on acted speech [−20.3, −9.3] (M11: 18.7; M0: 50.7) and 8.2 on MELD; on VSC, 0.7 (M11: 6.0).
- **On the `v6` validation** (section 6.7): 77.5 with the lie and 87.8 with the truth on the D43 grid. Its Acc(0.5), 82.7, is the highest point value among the models, with no clear difference from M11 (+1.7 [−0.9, +4.1]) or M12 (+2.7 [−0.3, +5.7]).
- **Caveats:** a single training run, one seed; the validation has the training format; on MCR-Bench all three tasks were in M14's training, so none of them is a never-seen task for it; the confidence in the bands is that of the finished model, read from the score of the whole answers.

## 7. Status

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

**Not done**

- Style controls R3 and R4 (the same prompts without audio; a true description with the audio of another class). The code path exists (`scripts/run_inference.py --round R3 | R4`, `cluster/apuana/run_method.sbatch`) and no run was made
- The arbitration of the original proposal (D17). The per-layer probes it would use are implemented and tested (`src/lwim/probes/`, `scripts/train_probes.py`) and are not part of any reported result
- T5 and T6 of M14, and M14 on `dev_seen` and `dev_heldout` of `v2` (the design names the last two, to measure forgetting)
- Carrying the names of this catalog into the documents of `docs/` and the folders of `outputs/`, which keep the run names of the time (the mapping is in section 3)

## 8. Folders and files

| Folder | What it is for | In git? |
|---|---|---|
| `src/lwim/` | The project code, as a Python package (`lwim` = *Listen When It Matters*) | Yes |
| `scripts/` | The commands: each file is an entry point (`uv run python scripts/<name>.py`), with usage in the docstring | Yes |
| `tests/` | Automated tests (`uv run pytest`); they run on the CPU, without downloading the model | Yes |
| `notebooks/` | Reproduction of the paper, interpretability and the model's architecture | Yes |
| `docs/` | Experiment documentation: MCR-Bench data, experiment plan, decisions and results | Yes |
| `cluster/` | What runs on CIn's Apuana cluster (Slurm): `push.sh`, the `.sbatch` files and `pull_results.sh` | Yes |
| `splits/` | `mcr_bench.json`: fixed split of the MCR-Bench AQA and SER items (60/20/20 by audio file, D06), read by `scripts/evaluate.py` and by the probes | Yes |
| `resources/` | Texts written to build the sets (`resources/ft/text_bank/`) | Yes |
| `reports/` | `figures/`: the two figures and the normalized-accuracy tables, each value in a CSV (`scripts/paper_figures.py`); `knockout_summary.txt`: the attention knockout table | Yes |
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
| `mcr-bench-data.md` | Actual format of the MCR-Bench JSONs, statistics and problems in the data |
| `experiment-plan.md` | Rounds R0 to R5 and those of the retraining, file formats, metrics |
| `decisions.md` | Decisions taken (D01 to D57) and the questions left open |
| `results-reproduction.md` | Our numbers next to the paper's, in bf16 and 4-bit |
| `results-finetuning.md` | All retraining results, section by section |

### Code

| Part of `src/lwim/` | Role |
|---|---|
| `data/` | Loads MCR-Bench, the splits, the audio swap (R4) and the check of the MELD labels (D24) |
| `model/` | Loads the model (bf16, 4-bit, with adapter), builds the prompt and scores the valid answers over the whole sequence |
| `inference/` | Inference runs with resume, and reading and writing `outputs/runs/` |
| `eval/metrics.py`, `parsing.py`, `bootstrap.py` | The paper's metrics, parsing of the generated answer and the bootstrap intervals of one run (the paired intervals of T1 and T2 are computed in `scripts/evaluate.py`) |
| `eval/shortcuts.py` | Metrics of the paired validation and the D32 rule (T3) |
| `eval/general.py` | General evaluation (T4) |
| `eval/lie_pairs.py` | Lie pairs (T6) |
| `eval/e2_rule.py`, `eval/doubt.py` | The D48 rule and the watcher (T3, T7), and the comparison by doubt (T8) |
| `ft/sources.py`, `guard.py`, `text_bank.py` | Training sources, leakage guard and text bank |
| `ft/items.py`, `items_v4.py`, `items_v5.py`, `items_v6.py` | Building the items of each set |
| `ft/aqa_pairs.py`, `caption_questions.py`, `degrade.py`, `style_gate.py`, `spoken.py`, `targets.py`, `derive.py` | AQA pairs, AQA questions written from the Clotho captions (D38), audio degradation, style gate, spoken description, taught answers of `v6`, derived sets |
| `ft/collate.py`, `trainer.py`, `train_setup.py` | Batches, loss on the answer only with the consistency term, setup of LoRA and of the whole model |
| `interp/` | Attention knockout and the description forms (T5) |
| `probes/` | Per-layer conflict probes of the original proposal: implemented and tested, not part of the reported results (the arbitration that would use them was not built) |

Scripts by purpose:

| Purpose | Scripts |
|---|---|
| Sets | `download_ft_sources.py`, `build_ft_dataset.py`, `derive_ft_dataset.py`, `make_spoken_v5.py`, `finalize_v5.py`, `make_e2_targets.py`, `make_meld_spoken_dev.py`, `make_splits.py` |
| Text banks | `author_text_bank.md`, `author_aqa_pairs.md`, `author_caption_questions.md` (the three procedures are frozen: the text banks record the sha256 of each file, and the build refuses a pair bank or a caption-question bank whose recorded hash is not the sha256 of `author_aqa_pairs.md` or `author_caption_questions.md`; the hash of `author_text_bank.md` is recorded and not compared), `export_aqa_pair_inputs.py`, `export_caption_question_inputs.py`, `check_caption_questions_audio.py`, `caption_check_sheet.py` (the listening check of D38, replaced by the automatic one of D39) |
| Training | `train_ft.py`; for the whole model (M14) also `longest_ft_items.py` and `verify_full_checkpoint.py`, used by the entry test |
| Inference | `run_inference.py`, `check_scoring.py` |
| Tests | `evaluate.py` (T1, T2), `shortcut_report.py` and `e2_selection.py` (T3), `general_eval.py` (T4), `description_form_tests.py` with `make_spoken_descriptions.py` and `check_spoken_descriptions.py` (T5), `lie_pair_report.py` (T6), `vsc_watch.py` (T7), `e3_comparison.py` (T8), `harm_diagnosis.py`, `encoder_probe.py` |
| Interpretability | `attention_knockout.py`, `summarize_knockout.py` |
| Probes of the original proposal | `train_probes.py` |
| Figures and utilities | `paper_figures.py`, `chat.py` |

On the cluster (`cluster/apuana/`): `push.sh` and `pull_results.sh` (local machine), `setup_env.sh` (login node), `train_ft.sbatch` (training), `eval_ft.sbatch` (one test run), `eval_ckpts.sbatch` (several checkpoints of one training run in a single job), `run_reproduction.sbatch` (the reproduction notebook in bf16) and `run_method.sbatch` (rounds R1, R3 and R4 of M0 behind the scoring check of `scripts/check_scoring.py`; the check ran; the one 5-item trial of the rounds stopped at the check, and no round was run). Jobs written for one run: `e1_v6_adapters.sbatch` (T1 of M10, M11 and M12 with their short validation rounds, job 30098), `m13_support.sbatch` (training, watcher and tests of M13), `m14_full.sbatch` with `m14_watch.sbatch` and the entry test `smoke_full_ft.sbatch` (M14), and `full_ft_gated.sbatch` (the whole-model attempt of 2026-11-04, which failed its entry test; unused since D31). The project folder on the cluster is not a git clone: the code goes over `rsync`, and `SOURCE.txt` records the source commit.

## 9. How to run each step

Installing, running the unit tests and getting MCR-Bench are in the [README](README.md#quickstart). Every script documents its options in the docstring at the top of the file. `pyproject.toml` points PyTorch to the CUDA 12.8 index (`https://download.pytorch.org/whl/cu128`), and `uv.lock` pins every version.

What is and is not published: the code, the text banks and the recipes are here; the source datasets, the built training sets (`data/ft/`), the trained adapters and the M14 checkpoint (`outputs/ft/`) are not. Testing M1 to M14 therefore starts by rebuilding a set and retraining. A rebuild gives the same items; the spoken descriptions are not guaranteed to come out bit for bit the same, because the Kokoro voice model is not in the lock file (`uv run --with kokoro`; the version used is recorded in `<set>/speech/kokoro.json`). Four of the seven sources (MELD, VocalSound, AudioCaps and CREMA-D) are fetched at whatever is current on the day of the download, and the other three come from fixed Zenodo records; `scripts/download_ft_sources.py` writes what it got, with sha256, to a `DOWNLOAD.json` beside each source.

The commands below are the ones the authors used: the heavy steps go through Apuana, the Slurm cluster of CIn/UFPE, which needs an account there, the CIn VPN and an ssh alias named `apuana` in `~/.ssh/config`. Outside that cluster, call the script each job wraps directly on a machine with a large enough GPU, for example:

```bash
uv run python scripts/run_inference.py --round E1 --precision bf16 --tag base          # M0 on MCR-Bench
uv run python scripts/run_inference.py --round E1 --precision bf16 --adapter outputs/ft/<model>/final --tag <model>
uv run python scripts/evaluate.py --run outputs/runs/E1_bf16_<model> --baseline outputs/runs/E1_bf16_base
uv run python scripts/train_ft.py --mode lora --precision bf16 --data data/ft/<set> --out outputs/ft/<model> <recipe flags>
```

Folders the code looks for, each with an environment variable to change it:

| Variable | Default | What it is |
|---|---|---|
| `MCR_BENCH_ROOT` | `~/Datasets/MCR-Bench/MCR-Bench` | The benchmark: the folder that holds `AQA/`, `SER/` and `VSC/` |
| `FT_SOURCES_ROOT` | `~/Datasets/ft-sources` | The source datasets of the training sets |
| `MELD_CSV_DIR` | `~/Datasets/ft-sources/meld/csv` | The MELD label files, needed by `--exclude-ser-suspect` |
| `APUANA_HOST`, `REMOTE_DIR` | `apuana`, `listen-when-it-matters` | The ssh alias and the remote folder used by `push.sh` and `pull_results.sh` |

### 9.1 Reproducing the base paper

On the local machine, in 4-bit: `uv sync --extra local`, `uv pip install ipykernel`, and run `notebooks/reproduction.ipynb` in order (start with `LIMIT = 20`; with `LIMIT = None` it takes about 3.5 hours on an RTX 5070). On Apuana, in bf16:

```bash
FT_VERSION= bash cluster/apuana/push.sh             # local: code and MCR-Bench
ssh apuana                                          # login node, with the CIn VPN up
cd ~/listen-when-it-matters
bash cluster/apuana/setup_env.sh                    # once: environment and model
sbatch cluster/apuana/run_reproduction.sbatch
exit
bash cluster/apuana/pull_results.sh                 # local: brings outputs/ back
```

### 9.2 Building the training sets

The sources are downloaded once, and the leakage guard can run on its own:

```bash
uv run python -I scripts/download_ft_sources.py                          # sources in ~/Datasets/ft-sources
uv run python -I scripts/build_ft_dataset.py --check-only                # leakage guard only
```

`v2` (`v1` has the same training split), `v3`, the two derived sets, `v4` and `v4_clean`:

```bash
uv run python -I scripts/build_ft_dataset.py --version v2 --seed 0 --per-task-cap 20000
uv run python -I scripts/build_ft_dataset.py --version v3 --seed 0 --per-task-cap 20000 \
    --mix faithful=0.45,adversarial=0.20,irrelevant=0.15,neutral=0.20                       # v3 (D26)
uv run python scripts/derive_ft_dataset.py --parent v2 --version v2_novsc --tasks AQA SER   # derived set of M4 (D32)
uv run python scripts/derive_ft_dataset.py --parent v2 --version v2_paper_replica \
    --tasks AQA SER --conditions adversarial --mcr-format-only --per-task 500 --seed 0       # derived set of M5 (D32)
uv run python -I scripts/build_ft_dataset.py --version v4 --recipe v4 --seed 0 --per-task-cap 20000 \
    --pairs resources/ft/text_bank/aqa_pairs.jsonl --clean-out data/ft/v4_clean   # v4 and v4_clean (D32); fails if the style gate rejects the set (D34)
```

`v4` comes out with `train`, `dev_seen`, `dev_heldout`, `dev_mcr_format` and `dev_paired`, plus `degraded.jsonl` with the parameters of each degraded clip. `v4_clean` comes out with `train.jsonl` only, which points to `../v4/audio/`, so the two folders must sit side by side, on the cluster too.

`v5`, in three stages (build, spoken descriptions with Kokoro, which is outside the dependencies, and closing). `v5_dev`, the set M9 trained on (D40), is the same build with `--version v5_dev` and without the three caption options, followed by the same two stages with `--data data/ft/v5_dev`:

```bash
uv run python -I scripts/build_ft_dataset.py --version v5 --recipe v5 --seed 0 --per-task-cap 40000 \
    --pairs resources/ft/text_bank/aqa_pairs.jsonl --caption-pairs resources/ft/text_bank/aqa_caption_pairs.jsonl \
    --caption-questions resources/ft/text_bank/aqa_caption_questions.jsonl \
    --caption-audio-check resources/ft/text_bank/aqa_caption_audio_check.json   # automatic check of the caption questions (D39)
uv run --with kokoro python scripts/make_spoken_v5.py --data data/ft/v5
uv run python scripts/finalize_v5.py --data data/ft/v5                   # trims the clips and writes the spoken audio of the validation
```

`v6` (D46 to D49): build, spoken descriptions, closing and the taught answers. The sentence files `v5_dev` already had were copied into `data/ft/v6/speech/` before the speech step, and those of `v6` into `data/ft/v7/speech/` for `v7`. No script here does the copy: a file is named after its voice and text, and `make_spoken_v5.py` speaks only the files that are missing:

```bash
uv run python -I scripts/build_ft_dataset.py --version v6 --recipe v6 --seed 0 --per-task-cap 40000 \
    --pairs resources/ft/text_bank/aqa_pairs.jsonl --vsc-anchor 1000
uv run --with kokoro python scripts/make_spoken_v5.py --data data/ft/v6
uv run python scripts/finalize_v5.py --data data/ft/v6
uv run python scripts/make_e2_targets.py items --data data/ft/v6    # base_targets.jsonl, which M0 scores next
uv run python scripts/run_inference.py --round DEV --precision bf16 --items data/ft/v6/base_targets.jsonl \
    --tag base_v6_base_targets                                      # M0 in bf16 (on Apuana: ROUND=DEV ITEMS=data/ft/v6/base_targets.jsonl TAG=base_v6 EVALUATE=0 with eval_ft.sbatch)
uv run python scripts/make_e2_targets.py derive --data data/ft/v6 --run outputs/runs/DEV_bf16_base_v6_base_targets
    # writes train_base.jsonl (M10) and train_label.jsonl (M11); train with --train-file
uv run python scripts/make_e2_targets.py follow --data data/ft/v6 --run outputs/runs/DEV_bf16_base_v6_base_targets
    # writes train_follow.jsonl (M12, D51); train with --consistency-same-answer --train-file train_follow.jsonl
uv run python scripts/make_e2_targets.py support --data data/ft/v6  # train_support.jsonl (M13, D53), without the anchor;
    # train with --support-mix --train-file train_support.jsonl
```

`v7`, the set of M14 (D55): `v6` without the anchor and with 3,000 VocalSound clips from the training side as described units, built like the SER ones. The validation is `v6`'s, with the same `item_id`:

```bash
uv run python -I scripts/build_ft_dataset.py --version v7 --recipe v7 --seed 0 --per-task-cap 40000 \
    --pairs resources/ft/text_bank/aqa_pairs.jsonl --vsc-train-units 3000
uv run --with kokoro python scripts/make_spoken_v5.py --data data/ft/v7
uv run python scripts/finalize_v5.py --data data/ft/v7
uv run python scripts/make_e2_targets.py support --data data/ft/v7  # train_support.jsonl, with twins on the VSC lies too
```

The MELD SER cell with a spoken description, used only by T4 (`data/ft/v4_meld_spoken`, from the `dev_paired` of `v4`):

```bash
uv run python scripts/make_meld_spoken_dev.py
uv run --with kokoro python scripts/make_spoken_v5.py --data data/ft/v4_meld_spoken
uv run python scripts/finalize_v5.py --data data/ft/v4_meld_spoken
```

### 9.3 Training a model

A two-step smoke test on the local machine, in 4-bit:

```bash
uv run python scripts/train_ft.py --mode lora --precision 4bit --data <dir> \
    --out outputs/ft/smoke --max-steps 2 --batch-size 1 --rank 8 --alpha 16 --lr 1e-4
```

The real runs go to Apuana, after `FT_VERSION=<set> bash cluster/apuana/push.sh`. M1's recipe, and then M8's (per-unit batches and the consistency term):

```bash
MODE=lora RUN=lora_r16_lr1e-4 TRAIN_ARGS="--rank 16 --alpha 32 --lr 1e-4 --epochs 1 --batch-size 4 --grad-accum 2 --gradient-checkpointing --save-steps 250" \
    sbatch cluster/apuana/train_ft.sbatch
MODE=lora FT_VERSION=v4 RUN=<model folder> \
    TRAIN_ARGS="--rank 16 --alpha 32 --lr 1e-4 --epochs 1 --grad-accum 2 --group-by-unit --consistency-beta 0.5 --gradient-checkpointing --save-steps 250 --keep-checkpoints 0" \
    sbatch cluster/apuana/train_ft.sbatch
```

M14 (the whole language model) has its own jobs: `cluster/apuana/m14_full.sbatch` runs the entry test, the memory and time probes, the training and the evaluation, and `cluster/apuana/m14_watch.sbatch` is the VSC watcher (T7) in a separate job. The usage is in the header of each file.

### 9.4 Testing a model

```bash
# T1 on Apuana, and the metrics on the local machine. The base model goes first: every other run is compared with it.
# EXCLUDE_SER_SUSPECT=1 needs the MELD label files (download_ft_sources.py --only meld).
ROUND=E1 TAG=base sbatch cluster/apuana/eval_ft.sbatch
ROUND=E1 ADAPTER=outputs/ft/<model>/final TAG=<model> BASELINE_TAG=base EXCLUDE_SER_SUSPECT=1 sbatch cluster/apuana/eval_ft.sbatch
uv run python scripts/evaluate.py --run outputs/runs/E1_bf16_<model> --baseline outputs/runs/E1_bf16_base [--exclude-ser-suspect]

# T2: the simple validation on v2
ROUND=DEV TAG=base_v2 FT_VERSION=v2 sbatch cluster/apuana/eval_ft.sbatch
ROUND=DEV ADAPTER=outputs/ft/<RUN>/final TAG=<RUN>_v2 FT_VERSION=v2 BASELINE_TAG=base_v2 sbatch cluster/apuana/eval_ft.sbatch
uv run python scripts/evaluate.py --run outputs/runs/DEV_bf16_<tag>_dev_mcr_format --splits none

# T3 by score: the paired validation and the D32 rule, then the harm diagnosis (reported only, D41)
uv run python scripts/shortcut_report.py --items data/ft/v4/dev_paired.jsonl \
    --runs outputs/runs/DEV_bf16_<tag>_dev_paired ... --baseline outputs/runs/DEV_bf16_<base>_dev_paired \
    --out outputs/selection/v4
uv run python scripts/harm_diagnosis.py --items data/ft/v5_dev/dev_paired.jsonl \
    --control-items data/ft/v5_dev/dev_spoken_control.jsonl --runs <dev_paired runs> \
    --control-runs <dev_spoken_control runs> --out outputs/selection/v5

# T3 with generated answers, several checkpoints in one job, and the D48 rule
RUN=E2_1_base PREFIX=E2_1 STEPS="1000 2000 final" ITEMS=data/ft/v6/dev_paired.jsonl GENERATE=1 \
    sbatch --time=08:00:00 cluster/apuana/eval_ckpts.sbatch
uv run python scripts/e2_selection.py --out outputs/selection/e2 \
    --base outputs/runs/DEV_bf16_base_gen_v6_dev_paired=data/ft/v6/dev_paired.jsonl \
    --candidate E2.1-final outputs/runs/DEV_bf16_E2_1_final_gen_dev_paired=data/ft/v6/dev_paired.jsonl

# T4: validation runs that also generate text, then the report (--tasks AQA SER gives the view without VSC, outside the D43 rule)
ROUND=DEV GENERATE=1 EVALUATE=0 ITEMS=data/ft/v5_dev/dev_paired.jsonl ADAPTER=outputs/ft/<RUN>/final TAG=<RUN>_gen_v5 \
    sbatch cluster/apuana/eval_ft.sbatch
uv run python scripts/general_eval.py --rule generation --out outputs/general_eval/<name> \
    --model E <run E>=data/ft/v5_dev/dev_paired.jsonl <run E MELD>=data/ft/v4_meld_spoken/dev_paired.jsonl \
    --model D <run D>=data/ft/v5_dev/dev_paired.jsonl <run D MELD>=data/ft/v4_meld_spoken/dev_paired.jsonl --compare E D

# T5: the description forms, in 4-bit on the local machine: speak the descriptions (Kokoro), check them with an ASR model,
# run the battery (add --adapter outputs/ft/<model>/final for a retrained model)
uv run --with kokoro python scripts/make_spoken_descriptions.py \
    --items data/ft/v2/dev_mcr_format.jsonl --out outputs/description_form/tts
uv run --no-project --with faster-whisper --with soundfile --with scipy \
    python scripts/check_spoken_descriptions.py --tts outputs/description_form/tts
uv run python scripts/description_form_tests.py --precision 4bit-audio-bf16 \
    --items data/ft/v2/dev_mcr_format.jsonl --tts outputs/description_form/tts \
    --out outputs/description_form/base_4bit-audio-bf16 --asr-check 10

# T6: the lie pairs (outputs/lie_pairs/report.md), and the same without the 154 suspect SER items (D24)
uv run python scripts/lie_pair_report.py
uv run python scripts/lie_pair_report.py --exclude-ser-suspect --only mcr --table mcr

# T7: the VSC watcher
uv run python scripts/vsc_watch.py 500=outputs/runs/DEV_bf16_E2_1_ckpt500_dev_vsc_watch final=outputs/runs/DEV_bf16_E2_1_final_dev_vsc_watch

# T8: M12 against M10
uv run python scripts/e3_comparison.py --data data/ft/v6 --out outputs/e3_comparison \
    --base outputs/runs/DEV_bf16_base_gen_v6_dev_paired \
    --model E2.1 outputs/runs/DEV_bf16_E2_1_final_gen_dev_paired \
    --model E3 outputs/runs/DEV_bf16_E3_final_gen_dev_paired --compare E3 E2.1
```

In these commands the folder and tag names are the ones used during the project: `E` is M9, `D` is M8, `E2.1` is M10, `E2.2` is M11 and `E3` is M12 (the "Folder in `outputs/ft/`" column of section 3). M14 is a whole model, not an adapter: give `run_inference.py` `--checkpoint outputs/ft/M14_full/final` in place of `--adapter`, and give `eval_ft.sbatch` `CHECKPOINT=` in place of `ADAPTER=`.

### 9.5 The figures

```bash
uv run python scripts/paper_figures.py        # writes reports/figures/ (--format pdf for vector files)
```

Every plotted value is read from `outputs/` and written next to its figure as a CSV file. The script needs the run folders on disk, so it reruns only after the tests above.

### 9.6 On the cluster

`train_ft.sbatch`, `eval_ft.sbatch` and `eval_ckpts.sbatch` ask for a large GPU by default (A100 or RTX PRO 6000), and `run_reproduction.sbatch` also takes the 48 GB L40S. To accept a 24 GB RTX 3090 in these four, lower `MIN_VRAM_GB` and change the `--exclude`; see the header of each of them. `run_method.sbatch` and `m14_watch.sbatch` already take any whole GPU. The other jobs keep the large GPUs: `smoke_full_ft.sbatch` reads `MIN_VRAM_GB` (default 75), and `e1_v6_adapters.sbatch`, `m13_support.sbatch` and `m14_full.sbatch` check a fixed size inside the file (60, 75 and 75 GB). `bash cluster/apuana/pull_results.sh` brings `outputs/` back to the local machine.
