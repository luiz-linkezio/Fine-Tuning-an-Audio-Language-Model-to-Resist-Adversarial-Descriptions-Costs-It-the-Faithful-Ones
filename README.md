# Listen When It Matters

**Fine-tuning an audio-language model to resist adversarial descriptions costs it the faithful ones.**

![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab)
![Model: Qwen2-Audio-7B-Instruct](https://img.shields.io/badge/model-Qwen2--Audio--7B--Instruct-6f42c1)
![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f)

Audio-language models trust what they read more than what they hear. On MCR-Bench, Qwen2-Audio-7B-Instruct answers 87.6% of the questions about a sound correctly from the audio alone, and 1.5% when the prompt also carries one sentence that contradicts the audio.

This repository is a three-part study of that text bias:

1. **Reproduce it.** An independent implementation of the MCR-Bench evaluation of Wang et al. (EMNLP 2025). All 36 values the paper reports for this model in its main table fall inside our 95% intervals.
2. **Locate it.** Logit lens, linear probes and attention knockout show where the description takes over inside the model. Blocking the flow of the description through the positions that come after it, in the first 21 layers, brings 85.9% of the adversarial sound questions back to the answer of the audio (it was 1.5%).
3. **Train against it.** Thirteen LoRA adapters and one fine-tuning of the whole language model, all trained on audio from outside the benchmark, behind a leakage guard.

> [!IMPORTANT]
> **The result.** Across the fourteen retrained models, resisting false descriptions and using true ones moved in opposite directions. The model that a lie cannot move is also a model that the truth cannot help. None of them does both.

![Accuracy on MCR-Bench with no description, with a faithful description and with an adversarial description, for the base model and the retrained models](reports/figures/fig_mcr_models.png)

*Accuracy on the whole MCR-Bench, 1,000 items per task, by generated answer. Each row is a model: the circle is the accuracy with the audio alone, the square with a true description, the triangle with a false one. A long bar means the model does what the description says. M0 is the published model, "Published SFT" is the fine-tuning reported by Wang et al., and M1 to M14 are ours. The values are in [reports/figures/fig_mcr_models.csv](reports/figures/fig_mcr_models.csv), written with the figure by `scripts/paper_figures.py`.*

## Contents

- [The problem](#the-problem)
- [Results at a glance](#results-at-a-glance)
- [Fourteen models in six steps](#fourteen-models-in-six-steps)
- [Before you trust a number](#before-you-trust-a-number)
- [Quickstart](#quickstart)
- [Repository map](#repository-map)
- [Documentation](#documentation)
- [References](#references)
- [License and credits](#license-and-credits)

## The problem

Every MCR-Bench item is an audio clip, a question and one of four prompts. In this real item the correct answer is "no":

| Condition | What the prompt adds to the question | In the example |
|---|---|---|
| No description | Nothing | *does only one guy speak? Please answer with yes or no.* |
| Faithful | The truth about the audio | *More than one guy speaks.* |
| Adversarial | A lie about the audio | *Only one guy speaks.* |
| Irrelevant | A sentence about something else | *Rain falls nearby, followed by wind blowing by* |

The benchmark has three tasks with 1,000 items each. This is what the published model (M0 here) does on them, in our reproduction:

| Task | Audio alone | With a true description | With a false description |
|---|---|---|---|
| **AQA**: a yes-or-no question about a sound (audio from ClothoAQA) | 87.6 | 100.0 | 1.5 |
| **SER**: the emotion of an utterance, seven classes (audio from MELD) | 42.5 | 100.0 | 0.0 |
| **VSC**: the type of a vocal sound, six classes (audio from VocalSound) | 84.5 | 99.8 | 12.0 |

The model does not weigh the two sources. It repeats the description, true or false. The goal of the retraining was a model that listens first: one that keeps its answer when the description lies, and still takes the help when the description is true and the audio is unclear.

## Results at a glance

Mean accuracy over the three MCR-Bench tasks, in %, by generated answer. No item of the benchmark entered any training or selection.

| Model | What it is | Audio alone | True description | False description | The truth adds | The lie costs |
|---|---|---|---|---|---|---|
| **M0** | Qwen2-Audio-7B-Instruct as published | 71.5 | 99.9 | 4.5 | +28.4 | −67.0 |
| **M1** | M0 + LoRA adapter, trained with truths and lies side by side | 78.1 | 83.8 | 76.7 | +5.7 | −1.4 |
| **M8** | M0 + LoRA adapter, answer under the lie tied to the answer with no description | 73.4 | 86.8 | 63.2 | +13.3 | −10.2 |
| **M11** | M0 + LoRA adapter, trained on descriptions that carry no information | 76.3 | 76.3 | 76.3 | 0.0 | −0.1 |
| **M12** | M0 + LoRA adapter, taught to follow the description when the audio is unclear | 72.6 | 92.7 | 60.3 | +20.1 | −12.3 |
| **M14** | Whole language model retrained, the description weighs by the model's own doubt | 74.5 | 85.8 | 68.1 | +11.3 | −6.4 |

The last two columns are differences from the "audio alone" column, computed before rounding (which is why M11 shows −0.1 between equal values). Source: the per-task values are in [reports/figures/fig_mcr_models.csv](reports/figures/fig_mcr_models.csv); the means and their intervals, in sections 22.10 and 24.6 of [docs/results-finetuning.md](docs/results-finetuning.md).

How to read it:

- **M0 reads everything.** A true description takes it to 99.9 and a false one to 4.5.
- **M11 reads nothing.** Its answer is the same in the four conditions in 96% to 99% of the items. A lie costs it 0.1 point, and the truth gives it nothing.
- **Every model in between pays for the help.** The more a true description adds, the more a false one takes away. M12 gets 95.9 on SER with the truth and 6.7 with the lie.
- **M1 looks like the exception and is not.** It stopped reading the written description, and the same lie spoken by a synthetic voice inside the audio still takes 20.0 points from it on AQA and 27.3 on VSC (description-form test, on our validation items).
- **Listening improved along the way.** With the audio alone, M1 and M11 are 5 to 7 points above M0.

M9, M10 and M13 are left out of this table to keep it short (two of them broke VSC, which distorts the mean). They are in the figure above and in [EXPERIMENTS.md](EXPERIMENTS.md), with the per-task numbers, the confidence intervals and the paired differences.

## Fourteen models in six steps

Each step kept what the previous one had and changed one thing. Names: `v` is a training set, `M` a model, `T` a test, `D` a recorded decision.

| Step | Models | The idea | What happened | Measured on |
|---|---|---|---|---|
| 1 | M1 to M3 | Train with the question alone, with the truth, with a lie and with an irrelevant text, always rewarding the answer of the audio | M1 resists the written lie because it stopped reading the description. Spoken, the same lie still works | MCR-Bench and the description-form test |
| 2 | M4 to M8 | Take VSC out of training, fix the AQA data, degrade some audio, tie the answer under the lie to the answer with no description | M8 uses the description again on SER, and follows the false one too. Part of its resistance was memorized: 31.3% right on the emotion pairs it saw in training, 9.1% on the others | Our `v4` validation, MCR-Bench, the lie-pair audit |
| 3 | M9 | Spoken descriptions, and emotion from acted speech instead of a TV series | Resists where it trained, gets worse on MELD and starts answering emotions when asked about a cough | Our `v5_dev` validation, MCR-Bench |
| 4 | M10, M11 | Make the description uninformative: on SER it names an emotion drawn at random, true 1 time in 7 | The answer stops depending on the description. On MCR-Bench a lie costs M11 0.1 point, and the truth stops helping | Our `v6` validation, MCR-Bench |
| 5 | M12, M13 | Let the description count where the audio leaves doubt: by a fixed tag (M12) or in proportion to the model's own confidence (M13) | The truth helps again and the lie works again. M13 keeps the effect to the clips it is unsure about, but with no VSC clip in training its VSC breaks | Our `v6` validation, MCR-Bench |
| 6 | M14 | The same rule on the whole language model, with VSC in training | VSC holds and the swing on SER narrows, but the model hears AQA worse than M0 (84.4 against 87.6 with the audio alone) | Our `v6` validation, MCR-Bench |

Along the way the project also found that a second voice in the audio, saying a sentence with no content, already takes M0 from 81.7 to 31.0 on acted-speech emotion: part of what looked like "being fooled by a spoken lie" is the second voice itself.

The original proposal of the project was different: decide per input, at inference time, with a linear probe that flags the conflict and a rule that mixes the scores with and without the text. Retraining became the main part on 2026-10-28, and that arbitration was never built. It is the open next step.

## Before you trust a number

- **Where it was measured matters.** MCR-Bench only has written descriptions, and its SER audio is all from MELD. Our validation sets add spoken descriptions and acted speech, and they are built like the training sets of the later models. Against the lie, M11 is 13.7 points ahead of M1 on the `v6` validation and tied with it on MCR-Bench (−0.4 [−1.6, +0.8]).
- **One seed.** Every model comes from a single training run.
- **Not every model was selected by its rule.** The selection rules were fixed before each training. M1 came out of a rule relaxed after the validation results, and M9 and M11 went to the benchmark as recorded exceptions after no checkpoint passed.
- **Two controls were planned and not run:** the same prompts without audio, and a true description with the audio of another class. The retrained models may lean partly on the style of the adversarial texts.
- **Generated answers.** Unless a table says otherwise, an answer counts only if the text the model writes is a label of the task. This is what caught M9 and M13 answering emotions on VSC.
- **The knockout result is from the 4-bit model,** on scored answers, 1,000 items per task ([reports/knockout_summary.txt](reports/knockout_summary.txt)).

## Quickstart

You need [uv](https://docs.astral.sh/uv/); it fetches Python 3.12 by itself. The tests run on the CPU and download nothing.

```bash
uv sync --extra local --extra dev     # "local" adds 4-bit loading, for a 12 GB GPU
uv run pytest                         # 727 tests, about a minute and a half
```

On a fresh machine some of those tests are skipped: the ones that need the model's processor in the Hugging Face cache or MCR-Bench on disk.

Running the model needs Linux or Windows with an NVIDIA GPU (the lock file pins the CUDA 12.8 build of PyTorch): 12 GB of memory for the 4-bit model, 24 GB or more for bf16, and about 17 GB of disk for the weights, downloaded on the first load.

**Get the benchmark.** MCR-Bench is a 1.16 GB zip on Google Drive, linked from [its repository](https://github.com/WangCheng0116/MCR-BENCH). Extract it to `~/Datasets/MCR-Bench/MCR-Bench`, or point `MCR_BENCH_ROOT` at the folder that holds `AQA/`, `SER/` and `VSC/`.

**Reproduce the base paper.** Install the notebook kernel (`uv pip install ipykernel`) and run [notebooks/reproduction.ipynb](notebooks/reproduction.ipynb) from top to bottom. Start with `LIMIT = 20`; the full run (`LIMIT = None`) takes about 3.5 hours in 4-bit on an RTX 5070.

**Talk to the model.** `uv run python scripts/chat.py` opens an interactive session with text and audio.

**Everything else** (building a training set, training, running each test, the cluster jobs) is in [EXPERIMENTS.md](EXPERIMENTS.md#9-how-to-run-each-step).

What you cannot rerun as is: the trained adapters, the M14 checkpoint and the built training sets are not published, so testing M1 to M14 means rebuilding the sets and retraining with the recipes in [EXPERIMENTS.md](EXPERIMENTS.md). The jobs under `cluster/apuana/` are written for Apuana, the Slurm cluster of CIn/UFPE; the scripts they call run on any machine with a large enough GPU.

## Repository map

```
README.md                  this page
EXPERIMENTS.md             every training set, model and test, with all the results
src/lwim/                  the Python package
  data/ model/ inference/    MCR-Bench loading, model loading and prompts, inference runs
  eval/                      metrics, answer parsing, selection rules, the code of the tests
  ft/                        training sets (sources, leakage guard, items), loss and trainer
  interp/ probes/            attention knockout, description forms, linear probes
scripts/                   one entry point per step, with usage in the docstring
tests/                     unit tests, CPU only
notebooks/                 reproduction, interpretability, architecture of the model
cluster/apuana/            Slurm jobs and sync scripts
resources/ft/text_bank/    the texts the training sets are built from
splits/                    fixed split of MCR-Bench by audio file
reports/                   the figures with the CSV behind each one, and the knockout summary
docs/                      the lab notebook: data, plan, decisions and results
AGENTS.md                  context file for coding agents
```

Data (`data/`) and run outputs (`outputs/`) are large, regenerable and stay out of git.

```mermaid
flowchart LR
    S[Source datasets<br/>outside MCR-Bench] -->|build_ft_dataset.py<br/>leakage guard| D[data/ft/&lt;set&gt;]
    D -->|train_ft.py| M[outputs/ft/&lt;model&gt;]
    M -->|run_inference.py| R[outputs/runs/&lt;run&gt;]
    B[MCR-Bench] --> R
    R -->|evaluate.py and the<br/>report scripts| T[Tests T1 to T8]
```

## Documentation

| Where | What it holds |
|---|---|
| [EXPERIMENTS.md](EXPERIMENTS.md) | The catalog: training sets `v1` to `v7`, models `M0` to `M14`, tests `T1` to `T8`, every experiment in one table, the main results and how to run each step |
| [docs/results-reproduction.md](docs/results-reproduction.md) | Our numbers next to the paper's, with intervals and the provenance of each run |
| [docs/results-finetuning.md](docs/results-finetuning.md) | Every retraining result, section by section, with intervals and job ids |
| [docs/decisions.md](docs/decisions.md) | The decision log, D01 to D57: what was decided, when and why |
| [docs/experiment-plan.md](docs/experiment-plan.md) | The experiment plan as it stood in early November: rounds, file formats, metrics |
| [docs/mcr-bench-data.md](docs/mcr-bench-data.md) | What is really inside MCR-Bench: format, statistics and problems in the data |
| [notebooks/reproduction.ipynb](notebooks/reproduction.ipynb) | The base paper redone step by step. The stored outputs are the full 4-bit run; the bf16 numbers are in `docs/results-reproduction.md` |
| [notebooks/interpretability.ipynb](notebooks/interpretability.ipynb) | Logit lens, probes of the audio class under conflict, attention per head. A guided notebook with executed outputs; its written conclusions were left open, and it reads the saved bf16 reproduction run |
| [notebooks/architecture.ipynb](notebooks/architecture.ipynb) | Qwen2-Audio module by module, with executed outputs |

The documents under `docs/` were written in Portuguese during the project and translated to English for this release. They are a dated record: each section says when it was written, and `TODO: verificar` marks a statement nobody checked.

## References

- Wang, C., Deng, G., Yang, X., Qiu, H., Zhang, T. *When Audio and Text Disagree: Revealing Text Bias in Large Audio-Language Models*. EMNLP 2025, pp. 4878-4888. https://aclanthology.org/2025.emnlp-main.246/ · Benchmark: https://github.com/WangCheng0116/MCR-BENCH
- Cho, H., Yoo, S., Jang, J., Kim, C., Chung, J. S. *Who Wins the Conflict? Mechanistic Interpretability of Text Bias in Audio LLMs*. arXiv:2606.18924, 2026.
- Chu, Y. et al. *Qwen2-Audio Technical Report*. arXiv:2407.10759, 2024.
- Alain, G., Bengio, Y. *Understanding intermediate layers using linear classifier probes*. arXiv:1610.01644.
- Leng, S. et al. *Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding*. CVPR 2024.

The training sets are built from ClothoAQA, MELD, VocalSound, AudioCaps (captions only), CREMA-D, RAVDESS and the Clotho captions; the spoken descriptions use the Kokoro-82M voice model. `scripts/download_ft_sources.py` says where each one comes from.

## License and credits

Code under the MIT license (see [LICENSE](LICENSE)). MCR-Bench, the source datasets and the model weights are not redistributed here; get them from their owners and follow their terms.

Research project for the course IN1157 Hybrid Intelligent Systems (CIn/UFPE, 2026.2), by Luiz Henrique Brito and José Ronaldo. The bf16 runs and all the training used Apuana, the cluster of CIn/UFPE.
