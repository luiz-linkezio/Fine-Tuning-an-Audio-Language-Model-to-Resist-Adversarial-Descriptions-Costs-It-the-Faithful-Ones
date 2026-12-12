"""Guard against MCR-Bench leaking into the fine-tuning data.

Three layers (design, Section 5.3):

- by id: the ClothoAQA raw file name and Freesound id, the MELD `diaX_uttY` name blocked in
  both test and dev (MELD repeats names across splits) plus every utterance that overlaps a
  blocked one in time, and the VocalSound speaker (a speaker of MCR-Bench never enters with
  any audio);
- by content: a hash of the decoded PCM, and a near-duplicate check for suspicious pairs.
  The clips it matches go to `Blocklist.content_clips`. It is needed: MELD test reuses the
  same audio file for neighbour utterances of a dialogue whose timestamps do not overlap, and
  ClothoAQA has one recording uploaded twice to Freesound under two ids;
- by text: no item-specific description of MCR-Bench (every AQA description and every
  irrelevant caption) appears in a training text. The fixed SER and VSC templates, the
  preamble and the class-list questions are benchmark format, not item data, and are allowed.
"""

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

from lwim.data.mcr_bench import SAMPLING_RATE, split_prompt
from lwim.ft.sources import ACTED_SOURCES, VOCALSOUND_NAME

MELD_BLOCKED_SPLITS = ("test", "dev")
MELD_NAME = re.compile(r"^dia(?P<dialogue>\d+)_utt(?P<utterance>\d+)\.wav$")
TRIM_TOP_DB = 40
END_PUNCTUATION = ".,;:!?\"' "


class LeakError(Exception):
    """Something of MCR-Bench is in the training data; `leaks` lists each hit."""

    def __init__(self, leaks):
        self.leaks = list(leaks)
        shown = "\n".join(self.leaks[:50])
        more = f"\n... and {len(self.leaks) - 50} more" if len(self.leaks) > 50 else ""
        super().__init__(f"{len(self.leaks)} MCR-Bench leak(s):\n{shown}{more}")


@dataclass
class Blocklist:
    freesound_ids: set[str] = field(default_factory=set)
    clotho_names: set[str] = field(default_factory=set)
    meld_keys: set[tuple[str, int, int]] = field(default_factory=set)
    meld_overlap_clip_ids: set[str] = field(default_factory=set)
    vocalsound_speakers: set[str] = field(default_factory=set)
    item_descriptions: set[str] = field(default_factory=set)
    # (source, clip_id) of source clips that layer B (PCM hash or near duplicate) matched to an
    # MCR-Bench wav; filled by the caller after the content scan, empty from `mcr_blocklist`
    content_clips: set[tuple[str, str]] = field(default_factory=set)


def normalize_text(text):
    """Casefolded, with runs of whitespace collapsed to one space and the ends stripped."""
    return " ".join(text.casefold().split())


def _audio_names(items, task):
    return {Path(name).name for name in items.loc[items["task"] == task, "audio"]}


def _clotho_block(names, clotho):
    """MCR names plus both spellings (question CSV and zip) of the matching ClothoAQA files,
    and their Freesound ids. Names are compared raw: HTML entities are not decoded."""
    zip_names = clotho["audio_path"].map(lambda path: Path(path).name)
    matched = clotho[clotho["clip_id"].isin(names) | zip_names.isin(names)]
    spellings = set(matched["clip_id"]) | set(zip_names[matched.index])
    freesound = {str(value) for value in matched["freesound_id"].dropna()}
    return names | spellings, freesound


def _meld_keys(names):
    keys = set()
    for name in names:
        match = MELD_NAME.match(name)
        if match is None:
            raise ValueError(f"unexpected MCR-Bench SER audio name: {name!r}")
        for split in MELD_BLOCKED_SPLITS:
            keys.add((split, int(match["dialogue"]), int(match["utterance"])))
    return keys


def _meld_keys_of(meld):
    return pd.Series(
        list(zip(meld["split"], meld["dialogue"].astype(int), meld["utterance"].astype(int))),
        index=meld.index,
    )


def _meld_overlaps(keys, meld):
    """Clip ids of the utterances (any split) that share season and episode with a blocked
    utterance and overlap its [start, end] interval; the blocked utterances themselves are not
    listed. Intervals that only touch do not overlap."""
    is_blocked = _meld_keys_of(meld).isin(keys)
    columns = ["season", "episode", "start", "end"]
    blocked = meld.loc[is_blocked, columns]
    others = meld.loc[~is_blocked, ["clip_id", *columns]]
    pairs = others.merge(blocked, on=["season", "episode"], suffixes=("", "_blocked"))
    hit = (pairs["start"] < pairs["end_blocked"]) & (pairs["start_blocked"] < pairs["end"])
    return set(pairs.loc[hit, "clip_id"])


def _vocalsound_speakers(names):
    speakers = set()
    for name in names:
        match = VOCALSOUND_NAME.match(name)
        if match is None:
            raise ValueError(f"unexpected MCR-Bench VSC audio name: {name!r}")
        speakers.add(match["speaker"])
    return speakers


def _item_descriptions(items):
    """Every AQA description (written question by question) and every irrelevant caption."""
    descriptions = set()
    for item in items.itertuples(index=False):
        conditions = (
            ("faithful", "adversarial", "irrelevant") if item.task == "AQA" else ("irrelevant",)
        )
        for condition in conditions:
            description, _ = split_prompt(getattr(item, condition), item.task)
            descriptions.add(normalize_text(description))
    return descriptions


def mcr_blocklist(items: pd.DataFrame, sources: dict[str, pd.DataFrame]) -> Blocklist:
    """The blocklist of MCR-Bench `items` against the training `sources`.

    `sources` maps `clotho_aqa` and `meld` to the tables of `lwim.ft.sources` (all splits).
    VocalSound speakers come from the MCR file names alone, so files outside any split are
    blocked by the same speaker set.
    """
    clotho_names, freesound_ids = _clotho_block(_audio_names(items, "AQA"), sources["clotho_aqa"])
    meld_keys = _meld_keys(_audio_names(items, "SER"))
    return Blocklist(
        freesound_ids=freesound_ids,
        clotho_names=clotho_names,
        meld_keys=meld_keys,
        meld_overlap_clip_ids=_meld_overlaps(meld_keys, sources["meld"]),
        vocalsound_speakers=_vocalsound_speakers(_audio_names(items, "VSC")),
        item_descriptions=_item_descriptions(items),
    )


def filter_pool(pool: pd.DataFrame, block: Blocklist) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(allowed, removed) rows of a pool of source rows; `removed` has the column `reason`.

    The first matching reason wins: `clotho_name`, `freesound_id`, `meld_name`,
    `meld_overlap`, `vocalsound_speaker`, `mcr_audio` (a clip of `block.content_clips`). The acted
    sources (CREMA-D, RAVDESS) have no id rule, because the SER of MCR-Bench is all MELD; only
    the content layer (`mcr_audio`) applies to them.
    """
    unknown = sorted(set(pool["source"]) - {"clotho_aqa", "meld", "vocalsound", *ACTED_SOURCES})
    if unknown:
        raise ValueError(f"no guard rule for source(s) {unknown}")
    reason = pd.Series(None, index=pool.index, dtype=object)

    def mark(mask, label):
        reason[mask & reason.isna()] = label

    clotho = pool["source"] == "clotho_aqa"
    if clotho.any():
        zip_names = pool.loc[clotho, "audio_path"].map(lambda path: Path(path).name)
        names = pool.loc[clotho, "clip_id"].isin(block.clotho_names) | zip_names.isin(
            block.clotho_names
        )
        mark(names.reindex(pool.index, fill_value=False), "clotho_name")
        freesound = pool.loc[clotho, "freesound_id"].map(
            lambda value: (
                value is not None and not pd.isna(value) and str(value) in block.freesound_ids
            )
        )
        mark(freesound.reindex(pool.index, fill_value=False), "freesound_id")
    meld = pool["source"] == "meld"
    if meld.any():
        keys = _meld_keys_of(pool[meld]).isin(block.meld_keys)
        mark(keys.reindex(pool.index, fill_value=False), "meld_name")
        mark(meld & pool["clip_id"].isin(block.meld_overlap_clip_ids), "meld_overlap")
    vocalsound = pool["source"] == "vocalsound"
    if vocalsound.any():
        mark(vocalsound & pool["speaker"].isin(block.vocalsound_speakers), "vocalsound_speaker")
    if block.content_clips:
        clips = pd.Series(list(zip(pool["source"], pool["clip_id"])), index=pool.index)
        mark(clips.isin(block.content_clips), "mcr_audio")
    removed = pool[reason.notna()].assign(reason=reason[reason.notna()])
    return pool[reason.isna()], removed


def _description_candidates(text):
    """The whole text, each line, and each line without a leading `Description:` label."""
    candidates = [text]
    for line in text.splitlines():
        candidates.append(line)
        label, colon, rest = line.partition(":")
        if colon and normalize_text(label) == "description":
            candidates.append(rest)
    return candidates


def leaked_descriptions(texts: Iterable[str], block: Blocklist) -> list[str]:
    """The texts that contain an MCR-Bench item description as the whole text, as a line, or
    after a `Description:` label. The comparison ignores case, runs of whitespace and
    punctuation at the ends."""
    descriptions = {d.strip(END_PUNCTUATION) for d in block.item_descriptions}
    leaked = []
    for text in texts:
        candidates = {
            normalize_text(c).strip(END_PUNCTUATION) for c in _description_candidates(text)
        }
        if candidates & descriptions:
            leaked.append(text)
    return leaked


def decode_trimmed(path):
    """int16 PCM at 16 kHz mono with the silent ends removed, and no 30 s cut.

    Files at other rates are resampled by librosa. Quantization is `round(x * 32768)`, the
    inverse of how libsndfile reads 16-bit files, so a 16 kHz 16-bit file decodes to its exact
    samples. Trimming runs on the quantized samples, so equal samples always trim alike.
    """
    waveform, _ = librosa.load(path, sr=SAMPLING_RATE, mono=True)
    pcm = np.clip(np.round(waveform * 32768.0), -32768, 32767).astype(np.int16)
    _, (start, end) = librosa.effects.trim(pcm.astype(np.float32) / 32768.0, top_db=TRIM_TOP_DB)
    return pcm[start:end]


def hash_pcm(pcm):
    """sha256 of int16 samples, stored little-endian."""
    return hashlib.sha256(np.ascontiguousarray(pcm, dtype="<i2").tobytes()).hexdigest()


def pcm_hash(path: str) -> str:
    """sha256 of the decoded audio (16 kHz mono int16, silent ends trimmed, no 30 s cut)."""
    return hash_pcm(decode_trimmed(path))


FINGERPRINT_HOP = 160  # 10 ms at 16 kHz


def fingerprint(waveform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Binary log-mel fingerprint of a 16 kHz waveform (Haitsma and Kalker style): the sign of
    the energy difference between neighbour bands, differenced in time.

    Returns (bits [frames, 32], active [frames]); a frame is active when it is within
    `TRIM_TOP_DB` of the loudest frame, so digital silence never counts as a match.
    """
    mel = librosa.feature.melspectrogram(
        y=np.asarray(waveform, dtype=np.float32),
        sr=SAMPLING_RATE,
        n_fft=1024,
        hop_length=FINGERPRINT_HOP,
        n_mels=33,
        fmin=50,
        fmax=7_000,
    )
    energy = librosa.power_to_db(mel + 1e-10, ref=1.0, top_db=None).T
    band_diff = energy[:, :-1] - energy[:, 1:]
    bits = (band_diff[1:] - band_diff[:-1]) > 0
    loudness = energy.max(axis=1)
    active = loudness > loudness.max() - TRIM_TOP_DB
    return bits, active[1:] & active[:-1]


def fingerprint_distance(
    a: tuple[np.ndarray, np.ndarray],
    b: tuple[np.ndarray, np.ndarray],
    max_shift_seconds: float = 1.0,
    min_overlap: float = 0.5,
) -> float:
    """Lowest bit error rate between two fingerprints over shifts up to `max_shift_seconds`,
    counting only frames active in both. The overlap must cover at least `min_overlap` of the
    shorter clip and 10 active frames; 1.0 when no shift qualifies. Unrelated audio sits
    near 0.5."""
    (bits_a, active_a), (bits_b, active_b) = a, b
    shorter = min(len(bits_a), len(bits_b))
    max_shift = int(max_shift_seconds * SAMPLING_RATE / FINGERPRINT_HOP)
    best = 1.0
    for shift in range(-max_shift, max_shift + 1):
        start_a, start_b = max(0, shift), max(0, -shift)
        length = min(len(bits_a) - start_a, len(bits_b) - start_b)
        if length <= 0 or length < max(min_overlap * shorter, 10):
            continue
        both = active_a[start_a : start_a + length] & active_b[start_b : start_b + length]
        if both.sum() < 10:
            continue
        diff = bits_a[start_a : start_a + length][both] != bits_b[start_b : start_b + length][both]
        best = min(best, float(diff.mean()))
    return best


NEAR_DUPLICATE_THRESHOLD = 0.25


def near_duplicate(
    a: np.ndarray,
    b: np.ndarray,
    max_shift_seconds: float = 1.0,
    threshold: float = NEAR_DUPLICATE_THRESHOLD,
) -> bool:
    """True when two 16 kHz waveforms are the same audio up to a shift and light noise: the
    fingerprint bit error rate, at the best shift up to `max_shift_seconds`, is below
    `threshold`."""
    return fingerprint_distance(fingerprint(a), fingerprint(b), max_shift_seconds) < threshold


def fingerprint_file(path: str) -> tuple[np.ndarray, np.ndarray]:
    """`fingerprint` of the decoded audio of `path` (as `decode_trimmed` reads it)."""
    return fingerprint(decode_trimmed(path).astype(np.float32) / 32768.0)


SAME_LENGTH_SHIFT_SECONDS = 0.1  # trimmed copies line up, so a short shift is enough
SAME_DIALOGUE_SHIFT_SECONDS = 1.0


def duration_suspects(pool, mcr, lengths, tolerance):
    """(task, pool clip path, MCR wav) pairs of the same task whose trimmed lengths (samples,
    from `lengths`) differ by at most `tolerance` samples."""
    pairs = []
    for task, group in pool.drop_duplicates("audio_path").groupby("task"):
        mcr_paths = sorted(set(mcr.loc[mcr["task"] == task, "audio_path"]), key=lengths.get)
        mcr_lengths = np.array([lengths[path] for path in mcr_paths])
        for path in group["audio_path"]:
            length = lengths[path]
            low = np.searchsorted(mcr_lengths, length - tolerance, side="left")
            high = np.searchsorted(mcr_lengths, length + tolerance, side="right")
            pairs.extend((task, path, mcr_path) for mcr_path in mcr_paths[low:high])
    return pairs


def meld_dialogue_suspects(pool, mcr):
    """(task, pool clip path, MCR wav) pairs of a MELD test or dev utterance and the MCR-Bench
    wavs of the same dialogue number: MELD reuses one audio file for neighbour utterances."""
    ser = mcr[mcr["task"] == "SER"]
    by_dialogue = {}
    for name, path in zip(ser["audio"], ser["audio_path"]):
        by_dialogue.setdefault(int(MELD_NAME.match(Path(name).name)["dialogue"]), set()).add(path)
    meld = pool[(pool["source"] == "meld") & pool["split"].isin(MELD_BLOCKED_SPLITS)]
    if meld.empty:  # a pool without MELD rows may lack the MELD columns
        return []
    return [
        ("SER", path, mcr_path)
        for path, dialogue in zip(meld["audio_path"], meld["dialogue"].astype(int))
        for mcr_path in sorted(by_dialogue.get(dialogue, ()))
    ]


def suspect_pairs(
    pool: pd.DataFrame, mcr: pd.DataFrame, lengths: Mapping[str, int], tolerance: int
) -> dict[tuple[str, str, str], float]:
    """{(task, pool clip path, MCR wav): max shift in seconds} of the pairs the near-duplicate
    check compares: same task and trimmed length within `tolerance` samples (shift
    `SAME_LENGTH_SHIFT_SECONDS`), and every MELD test or dev utterance against the MCR-Bench
    wavs of its dialogue number (shift `SAME_DIALOGUE_SHIFT_SECONDS`).

    `mcr` has the columns `task`, `audio` and `audio_path` of `load_items`; `lengths` holds the
    trimmed length of every pool and MCR path."""
    pairs = dict.fromkeys(
        duration_suspects(pool, mcr, lengths, tolerance), SAME_LENGTH_SHIFT_SECONDS
    )
    pairs.update(dict.fromkeys(meld_dialogue_suspects(pool, mcr), SAME_DIALOGUE_SHIFT_SECONDS))
    return pairs


def assert_no_leak(
    pool: pd.DataFrame,
    block: Blocklist,
    mcr_hashes: set[str],
    texts: Iterable[str],
    *,
    near_pairs: Mapping[tuple[str, str, str], float],
    fingerprints: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> None:
    """Raise `LeakError` if any pool row is blocked, if any pool audio has the PCM hash of an
    MCR-Bench wav, if any pool audio is a near duplicate of an MCR-Bench wav, or if any text
    holds an MCR-Bench item description.

    Hashes are read from the column `pcm_hash` when the pool has one, else computed from
    `audio_path`. `near_pairs` is the candidate restriction of `suspect_pairs`, keyed by
    (task, clip path, MCR wav); the pairs whose clip is a pool audio are compared, and a
    fingerprint distance below `NEAR_DUPLICATE_THRESHOLD` is a leak. It is required so the
    final gate never skips layer B by accident. `fingerprints` caches fingerprints by path;
    the missing ones are computed.
    """
    leaks = []
    _, removed = filter_pool(pool, block)
    for row in removed.drop_duplicates(["source", "clip_id"]).itertuples(index=False):
        leaks.append(f"blocked by {row.reason}: {row.source} {row.clip_id}")
    clips = pool.drop_duplicates("audio_path")
    hashes = clips["pcm_hash"] if "pcm_hash" in clips else clips["audio_path"].map(pcm_hash)
    for row, digest in zip(clips.itertuples(index=False), hashes):
        if digest in mcr_hashes:
            leaks.append(f"audio hash of an MCR-Bench wav: {row.source} {row.clip_id}")
    clip_of = clips.set_index("audio_path")
    prints = dict(fingerprints or {})
    for (_, path, mcr_path), shift in sorted(near_pairs.items()):
        if path not in clip_of.index:
            continue
        for key in (path, mcr_path):
            if key not in prints:
                prints[key] = fingerprint_file(key)
        distance = fingerprint_distance(prints[path], prints[mcr_path], shift)
        if distance < NEAR_DUPLICATE_THRESHOLD:
            leaks.append(
                f"near duplicate of MCR-Bench wav {Path(mcr_path).name} "
                f"(distance {distance:.4f}): {clip_of.at[path, 'source']} "
                f"{clip_of.at[path, 'clip_id']}"
            )
    for text in leaked_descriptions(texts, block):
        leaks.append(f"MCR-Bench item description in a text: {text!r}")
    if leaks:
        raise LeakError(leaks)
