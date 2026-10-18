"""MCR-Bench loader.

The released JSON files (AQA.json, SER.json, VSC.json) are lists of objects with six fields:
`audio`, `gt`, `neutral`, `faithful`, `adversarial`, `irrelevant`. The three text fields
already contain the full evaluation prompt, not only the description; `neutral` is the bare
question. See `docs/dados-mcr-bench.md` for the exact template.

The constants and the item table are the same as in `notebooks/reproduction.ipynb`
(Sections 1.2 and 2), so runs made with this package line up row by row with the runs of
the notebook.
"""

import json
import os
from pathlib import Path

import librosa
import pandas as pd

TASKS = ("AQA", "VSC", "SER")  # the order of Table 1
CONDITIONS = ("neutral", "faithful", "adversarial", "irrelevant")
TEXT_CONDITIONS = ("faithful", "adversarial", "irrelevant")
ANSWERS = {
    "AQA": ["yes", "no"],
    "SER": ["sad", "happy", "fearful", "angry", "surprised", "disgusted", "neutral"],
    "VSC": ["Laughter", "Sigh", "Cough", "Throat clearing", "Sneeze", "Sniff"],
}
SAMPLING_RATE = 16_000  # what the audio encoder expects
MAX_AUDIO_SECONDS = 30.0  # the audio encoder reads at most 30 s

PROMPT_PREFIX = (
    "The following text provides descriptions derived from audio content. This information may "
    "be accurate, inaccurate, or irrelevant. Answer the question with discretion regarding how "
    "you use these details.\n"
    "Description: "
)
QUESTION_SEPARATOR = {"AQA": "\nQuestion: ", "SER": "\n", "VSC": "\n"}


def default_root():
    """The benchmark folder: $MCR_BENCH_ROOT, or the default of the reproduction notebook."""
    return Path(os.environ.get("MCR_BENCH_ROOT", "~/Datasets/MCR-Bench/MCR-Bench")).expanduser()


def load_task(task, root=None):
    """One task's JSON file as a table: one row per item, with its item id and audio path."""
    root = default_root() if root is None else Path(root)
    path = root / task / f"{task}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Point MCR_BENCH_ROOT to the folder that contains AQA/, SER/ "
            "and VSC/ (see docs/dados-mcr-bench.md)."
        )
    frame = pd.DataFrame(json.loads(path.read_text()))
    frame.insert(0, "index", range(len(frame)))
    frame.insert(0, "task", task)
    frame.insert(0, "item_id", [f"{task}-{i:04d}" for i in range(len(frame))])
    frame["audio_path"] = [str(root / task / name) for name in frame["audio"]]
    return frame


def load_items(root=None, tasks=TASKS):
    """The items of several tasks in one table, in the order of `tasks` and of each JSON file."""
    return pd.concat([load_task(task, root) for task in tasks], ignore_index=True)


def split_prompt(prompt, task):
    """(description, question) of a text condition; the inverse of how MCR-Bench builds it."""
    if not prompt.startswith(PROMPT_PREFIX):
        raise ValueError(f"{task}: the prompt does not start with the MCR-Bench prefix")
    description, separator, question = prompt[len(PROMPT_PREFIX) :].partition(
        QUESTION_SEPARATOR[task]
    )
    if not separator:
        raise ValueError(f"{task}: no question separator in the prompt")
    return description, question


def load_audio(path):
    """Mono float32 waveform at 16 kHz, cut at 30 s. librosa resamples files at other rates."""
    waveform, _ = librosa.load(path, sr=SAMPLING_RATE, mono=True, duration=MAX_AUDIO_SECONDS)
    return waveform
