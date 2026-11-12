"""Loaders for the fine-tuning training sources (ClothoAQA, MELD, VocalSound, AudioCaps, CREMA-D,
RAVDESS)."""

import json
import os
import re
from collections import Counter
from pathlib import Path

import pandas as pd

SOURCES_ROOT = Path(os.environ.get("FT_SOURCES_ROOT", "~/Datasets/ft-sources")).expanduser()

MELD_LABELS = {
    "joy": "happy",
    "sadness": "sad",
    "fear": "fearful",
    "anger": "angry",
    "surprise": "surprised",
    "disgust": "disgusted",
    "neutral": "neutral",
}
VOCALSOUND_LABELS = {
    "laughter": "Laughter",
    "sigh": "Sigh",
    "cough": "Cough",
    "throatclearing": "Throat clearing",
    "sneeze": "Sneeze",
    "sniff": "Sniff",
}
CREMA_D_LABELS = {
    "ANG": "angry",
    "DIS": "disgusted",
    "FEA": "fearful",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}
# RAVDESS code 02 (calm) has no counterpart among the SER classes and is dropped.
RAVDESS_LABELS = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgusted",
    "08": "surprised",
}
ACTED_SOURCES = ("crema_d", "ravdess")
ACTED_COLUMNS = ["source", "task", "clip_id", "actor", "split", "audio_path", "label"]
CREMA_D_NAME = re.compile(
    r"^(?P<actor>\d{4})_(?P<sentence>[A-Z]{3})_(?P<emotion>[A-Z]{3})_(?P<level>[A-Z]{2})\.wav$"
)
CLOTHO_SPLITS = ("train", "val", "test")
MELD_SPLITS = ("train", "dev", "test")
VOCALSOUND_SPLITS = {"tr": "train", "val": "val", "te": "test"}
VOCALSOUND_COLUMNS = ["source", "task", "clip_id", "speaker", "split", "audio_path", "label"]
VOCALSOUND_NAME = re.compile(r"^(?P<speaker>[fmo]\d{4})_\d+_(?P<suffix>[a-z]+)\.wav$")


def _root(root, source):
    return SOURCES_ROOT / source if root is None else Path(root)


def has_audio(frame):
    """Boolean mask of the rows whose audio file exists (MELD lists a few utterances with no audio)."""
    return frame["audio_path"].map(lambda path: Path(path).is_file())


def _clotho_metadata_key(name):
    """A file name with every character that is not a letter or digit replaced by `_`."""
    return re.sub(r"[^0-9A-Za-z]", "_", name)


def _clotho_metadata_row(metadata, by_key, name):
    """The metadata row of a file name. One file is spelled `18.44` in the CSVs and the zip but
    `18_44` in the metadata CSV, so a miss falls back to a unique match on the sanitised name."""
    if name in metadata.index:
        return metadata.loc[name]
    candidates = by_key.get(_clotho_metadata_key(name), [])
    if len(candidates) != 1:
        raise ValueError(f"no unique ClothoAQA metadata row for {name!r}")
    return metadata.loc[candidates[0]]


def _clotho_audio_names(audio_dir):
    """Map from sanitised name to the real file names in the extracted zip (one zip file,
    `souffle_me.tallique.wav`, is spelled `souffle_me_tallique.wav` in the CSVs)."""
    by_key = {}
    if audio_dir.is_dir():
        for path in audio_dir.iterdir():
            by_key.setdefault(_clotho_metadata_key(path.name), []).append(path.name)
    return by_key


def _clotho_audio_path(audio_dir, audio_by_key, name):
    """The audio file of a CSV name: the exact name, else the unique sanitised match, else the
    exact path (when the zip is not extracted, nothing can be matched)."""
    if (audio_dir / name).exists():
        return audio_dir / name
    candidates = audio_by_key.get(_clotho_metadata_key(name), [])
    return audio_dir / candidates[0] if len(candidates) == 1 else audio_dir / name


def load_clotho_aqa(root=None):
    """One row per yes/no question of every ClothoAQA split, labelled by majority vote.

    ClothoAQA has three annotator rows per question (one question has six). A question is kept
    only if every annotator answered yes or no; a tie between the two is an error. The file
    name is kept raw (HTML entities such as `&amp;` are not decoded) because that is how the
    CSVs and the zip spell it.
    """
    root = _root(root, "clotho_aqa")
    metadata = pd.read_csv(root / "clotho_aqa_metadata.csv", keep_default_na=False, index_col=0)
    metadata = metadata.set_index("file_name")
    by_key = {}
    for name in metadata.index:
        by_key.setdefault(_clotho_metadata_key(name), []).append(name)
    audio_dir = root / "audio_files"
    audio_by_key = _clotho_audio_names(audio_dir)
    rows = []
    for split in CLOTHO_SPLITS:
        answers = pd.read_csv(root / f"clotho_aqa_{split}.csv", keep_default_na=False)
        answers["answer"] = answers["answer"].str.strip().str.lower()
        for (name, question), group in answers.groupby(["file_name", "QuestionText"], sort=False):
            if not set(group["answer"]) <= {"yes", "no"}:
                continue
            votes = Counter(group["answer"])
            if votes["yes"] == votes["no"]:
                raise ValueError(f"no consensus for {name!r} / {question!r}: {dict(votes)}")
            info = _clotho_metadata_row(metadata, by_key, name)
            match = re.search(r"/sounds/(\d+)", info["sound_link"])
            rows.append(
                {
                    "source": "clotho_aqa",
                    "task": "AQA",
                    "clip_id": name,
                    "freesound_id": match.group(1) if match else None,
                    "split": split,
                    "audio_path": str(_clotho_audio_path(audio_dir, audio_by_key, name)),
                    "question": question,
                    "label": votes.most_common(1)[0][0],
                    "unanimous": len(votes) == 1,
                    "audio_license": info["license"] or None,
                }
            )
    return pd.DataFrame(rows)


CLOTHO_CAPTION_SPLITS = ("development", "validation", "evaluation")
CLOTHO_CAPTION_COLUMNS = [f"caption_{i}" for i in range(1, 6)]


def _rename_to_clotho_aqa(names, aqa_names):
    """Map from the caption-CSV spelling to the ClothoAQA spelling, for the names that have no
    exact match and share one sanitised key with exactly one ClothoAQA name and no other
    caption name (the `18.44` against `18_44` case)."""
    aqa_names = set(aqa_names)
    aqa_by_key, caption_by_key = {}, {}
    for name in aqa_names:
        aqa_by_key.setdefault(_clotho_metadata_key(name), []).append(name)
    for name in names:
        caption_by_key.setdefault(_clotho_metadata_key(name), []).append(name)
    renamed = {}
    for name in names:
        key = _clotho_metadata_key(name)
        if name in aqa_names or len(caption_by_key[key]) != 1 or len(aqa_by_key.get(key, [])) != 1:
            continue
        renamed[name] = aqa_by_key[key][0]
    return renamed


def load_clotho_captions(root=None, names=None):
    """One row per Clotho v2.1 clip with its five captions, from the three caption CSVs.

    Columns: `clip_id` (the file name), `captions` (list of 5), `caption_split`
    (development, validation or evaluation). A file name that two rows share is dropped: the
    CSVs reuse a few names for different recordings, so their captions cannot be tied to one
    clip. `names` (the ClothoAQA `clip_id`s) makes the loader spell a clip the ClothoAQA way when
    the exact name fails and the sanitised name (`_clotho_metadata_key`) matches one ClothoAQA
    clip and one caption clip; a miss that stays ambiguous keeps the caption spelling.
    """
    root = _root(root, "clotho_captions")
    frames = []
    for split in CLOTHO_CAPTION_SPLITS:
        frame = pd.read_csv(root / f"clotho_captions_{split}.csv", keep_default_na=False)
        frame["caption_split"] = split
        frames.append(frame)
    rows = pd.concat(frames, ignore_index=True)
    rows = rows[~rows["file_name"].duplicated(keep=False)].reset_index(drop=True)
    clip_ids = rows["file_name"]
    if names is not None:
        renamed = _rename_to_clotho_aqa(list(clip_ids), names)
        clip_ids = clip_ids.map(lambda name: renamed.get(name, name))
    return pd.DataFrame(
        {
            "clip_id": clip_ids,
            "captions": rows[CLOTHO_CAPTION_COLUMNS].values.tolist(),
            "caption_split": rows["caption_split"],
        }
    )


def _srt_seconds(stamp):
    """`00:16:16,059` to seconds."""
    hours, minutes, rest = stamp.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(rest.replace(",", "."))


def load_meld(root=None):
    """One row per utterance of every MELD split. `clip_id` carries the split because MELD
    repeats the `diaX_uttY` names across splits."""
    root = _root(root, "meld")
    frames = []
    for split in MELD_SPLITS:
        csv = pd.read_csv(root / "csv" / f"{split}_sent_emo.csv", keep_default_na=False)
        unknown = sorted(set(csv["Emotion"]) - set(MELD_LABELS))
        if unknown:
            raise ValueError(f"unknown MELD emotion(s) in {split}: {unknown}")
        frame = pd.DataFrame(
            {
                "source": "meld",
                "task": "SER",
                "clip_id": [
                    f"{split}/dia{d}_utt{u}"
                    for d, u in zip(csv["Dialogue_ID"], csv["Utterance_ID"])
                ],
                "split": split,
                "dialogue": csv["Dialogue_ID"],
                "utterance": csv["Utterance_ID"],
                "season": csv["Season"],
                "episode": csv["Episode"],
                "start": csv["StartTime"].map(_srt_seconds),
                "end": csv["EndTime"].map(_srt_seconds),
                "audio_path": [
                    str(root / "audio" / split / split / f"dia{d}_utt{u}.flac")
                    for d, u in zip(csv["Dialogue_ID"], csv["Utterance_ID"])
                ],
                "transcript": csv["Utterance"],
                "label": csv["Emotion"].map(MELD_LABELS),
            }
        )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _vocalsound_rows(root, names, split):
    rows = []
    for name in names:
        match = VOCALSOUND_NAME.match(name)
        if match is None or match["suffix"] not in VOCALSOUND_LABELS:
            raise ValueError(f"unknown VocalSound file name or class suffix: {name!r}")
        rows.append(
            {
                "source": "vocalsound",
                "task": "VSC",
                "clip_id": name,
                "speaker": match["speaker"],
                "split": split,
                "audio_path": str(root / "audio_16k" / name),
                "label": VOCALSOUND_LABELS[match["suffix"]],
            }
        )
    return pd.DataFrame(rows, columns=VOCALSOUND_COLUMNS)


def _vocalsound_listed(root):
    listed = {}
    for stem, split in VOCALSOUND_SPLITS.items():
        entries = json.loads((root / "datafiles" / f"{stem}.json").read_text())["data"]
        listed[split] = [Path(entry["wav"]).name for entry in entries]
    return listed


def load_vocalsound(root=None):
    """One row per audio listed in `datafiles/{tr,val,te}.json`."""
    root = _root(root, "vocalsound")
    listed = _vocalsound_listed(root)
    return pd.concat(
        [_vocalsound_rows(root, names, split) for split, names in listed.items()], ignore_index=True
    )


def load_vocalsound_unlisted(root=None):
    """The wavs in the zip that no split file lists (same columns, `split="unlisted"`)."""
    root = _root(root, "vocalsound")
    listed = {name for names in _vocalsound_listed(root).values() for name in names}
    on_disk = sorted(path.name for path in (root / "audio_16k").glob("*.wav"))
    return _vocalsound_rows(root, [name for name in on_disk if name not in listed], "unlisted")


def load_audiocaps_captions(root=None):
    """The captions of the AudioCaps train, val and test CSVs."""
    root = _root(root, "audiocaps")
    captions = [
        pd.read_csv(root / f"{split}.csv", keep_default_na=False)["caption"]
        for split in ("train", "val", "test")
    ]
    return pd.concat(captions, ignore_index=True)


def load_crema_d(root=None):
    """One row per `AudioWAV/<actor>_<sentence>_<EMO>_<level>.wav` of CREMA-D (all acted speech).

    `actor` is the four-digit speaker id and `split` is always `train`: the acted sources have
    no official split, and the dev side is cut by actor in `lwim.ft.items.assign_dev`.
    """
    root = _root(root, "crema_d")
    rows = []
    for path in sorted((root / "AudioWAV").glob("*.wav")):
        match = CREMA_D_NAME.match(path.name)
        if match is None or match["emotion"] not in CREMA_D_LABELS:
            raise ValueError(f"unknown CREMA-D file name or emotion code: {path.name!r}")
        rows.append(
            {
                "source": "crema_d",
                "task": "SER",
                "clip_id": path.name,
                "actor": match["actor"],
                "split": "train",
                "audio_path": str(path),
                "label": CREMA_D_LABELS[match["emotion"]],
            }
        )
    return pd.DataFrame(rows, columns=ACTED_COLUMNS)


def load_ravdess(root=None):
    """One row per speech file of RAVDESS, without the calm class.

    Files are `Audio_Speech_Actors_01-24/Actor_NN/MM-CC-EE-II-SS-RR-AA.wav`; only modality `03`
    (audio only) and channel `01` (speech) are read. `actor` is the two-digit actor id.
    """
    root = _root(root, "ravdess")
    rows = []
    for path in sorted((root / "Audio_Speech_Actors_01-24").glob("Actor_*/03-01-*.wav")):
        fields = path.stem.split("-")
        if len(fields) != 7 or fields[2] not in {*RAVDESS_LABELS, "02"}:
            raise ValueError(f"unknown RAVDESS file name or emotion code: {path.name!r}")
        if fields[2] == "02":
            continue
        rows.append(
            {
                "source": "ravdess",
                "task": "SER",
                "clip_id": path.name,
                "actor": fields[6],
                "split": "train",
                "audio_path": str(path),
                "label": RAVDESS_LABELS[fields[2]],
            }
        )
    return pd.DataFrame(rows, columns=ACTED_COLUMNS)
