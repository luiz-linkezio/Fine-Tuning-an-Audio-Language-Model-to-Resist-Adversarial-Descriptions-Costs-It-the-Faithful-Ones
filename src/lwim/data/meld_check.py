"""Consistency check for the SER subset against the original MELD annotations.

The SER audio files are named `diaX_uttY.wav`. Dialogue ids span 0-279 (MELD test), every
label matches the label of the same (dialogue, utterance) in MELD test or in MELD dev, and
154 items match dev but not test (`docs/dados-mcr-bench.md`, Section 5.1). MELD reuses the
`diaX_uttY` names in every split, so those items probably carry the audio of the MELD test
utterance with the label of the MELD dev one. The design resolves decision P03 by reporting
SER with all items and without these suspect items (design, Section 8).

The MELD CSVs (`test_sent_emo.csv`, `dev_sent_emo.csv`) are read from $MELD_CSV_DIR or from
`~/Datasets/ft-sources/meld/csv`, where the MELD download of the fine-tuning sources puts them.
"""

import os
import re
from pathlib import Path

import pandas as pd

from lwim.data.mcr_bench import load_task

# MELD emotion -> SER answer (src/lwim/data/mcr_bench.py, ANSWERS["SER"]).
MELD_TO_SER = {
    "neutral": "neutral",
    "joy": "happy",
    "sadness": "sad",
    "anger": "angry",
    "surprise": "surprised",
    "fear": "fearful",
    "disgust": "disgusted",
}
AUDIO_NAME = re.compile(r"(?:.*/)?dia(\d+)_utt(\d+)\.wav")


def default_csv_dir():
    """The folder with the MELD CSVs: $MELD_CSV_DIR, or the fine-tuning sources folder."""
    return Path(os.environ.get("MELD_CSV_DIR", "~/Datasets/ft-sources/meld/csv")).expanduser()


def meld_labels(split, csv_dir=None):
    """{(dialogue id, utterance id): SER answer} of one MELD split ("test", "dev" or "train")."""
    csv_dir = default_csv_dir() if csv_dir is None else Path(csv_dir)
    path = csv_dir / f"{split}_sent_emo.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Point MELD_CSV_DIR to the folder with the MELD *_sent_emo.csv files."
        )
    frame = pd.read_csv(path, usecols=["Dialogue_ID", "Utterance_ID", "Emotion"])
    return {
        (int(dialogue), int(utterance)): MELD_TO_SER[emotion]
        for dialogue, utterance, emotion in zip(
            frame["Dialogue_ID"], frame["Utterance_ID"], frame["Emotion"], strict=True
        )
    }


def audio_key(audio):
    """(dialogue id, utterance id) of an SER audio name such as "audio/dia7_utt5.wav"."""
    match = AUDIO_NAME.fullmatch(audio)
    if match is None:
        raise ValueError(f"not a MELD audio name: {audio!r}")
    return int(match.group(1)), int(match.group(2))


def suspect_item_ids(root=None, csv_dir=None):
    """Item ids of the SER items whose label differs from MELD test for the same utterance (P03).

    On the released SER.json these are the 154 items whose label matches only MELD dev; an
    item with no MELD test row, or a label found in neither split, is flagged too.
    """
    test = meld_labels("test", csv_dir)
    items = load_task("SER", root)
    return sorted(
        item_id
        for item_id, audio, gt in zip(items["item_id"], items["audio"], items["gt"], strict=True)
        if test.get(audio_key(audio)) != gt
    )
