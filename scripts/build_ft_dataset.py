"""Build the fine-tuning dataset from the training sources, guarded against MCR-Bench.

Both modes run the leakage guard of `lwim.ft.guard` on every source audio of every split.
`--check-only` prints its JSON report and builds nothing. The build (`--version`) then
validates the text bank, drops the AudioCaps captions that hold an MCR-Bench item
description, fabricates the items (`lwim.ft.items.make_items`), runs `assert_no_leak` on the
clips and texts it uses and writes `data/ft/<version>/`:

- `{train,dev_seen,dev_heldout,dev_mcr_format}.jsonl`, one item per line with the columns of
  `lwim.ft.items.COLUMNS`; `audio_path` is relative to the folder of the jsonl;
- `audio/<clip>.flac`, 16 kHz mono 16-bit, each used clip decoded once (no 30 s cut: the
  consumers read it with `load_audio`). Files of an earlier build are reused, and files no
  item uses are deleted;
- `removed.csv`: what the guard removed and why (source rows and captions);
- `manifest.json`: counts by task, condition, style and split, the sha256 of each jsonl, the
  seed, the commit, the sha256 of the text bank files, the sha256 of each source's
  `DOWNLOAD.json` and of the files it lists, and the guard report.

The guard:

- layer A, by id: blocklist of the MCR-Bench items, then `filter_pool` on the whole pool;
- layer B, by content, on the clips that passed layer A: the PCM hash against the 2,564
  MCR-Bench wavs, and a near-duplicate check of suspect pairs (trimmed length within
  `--suspect-seconds` of an MCR-Bench wav of the same task, and every MELD test or dev
  utterance of a dialogue that MCR-Bench uses). The clips it matches are removed too
  (reason `mcr_audio`);
- calibration: the same hash and fingerprint distance on the known copies (each MCR-Bench wav
  against the blocked source file of the same name), to show that layer B finds copies;
- the final gate (`LayerB.final_gate`, `assert_no_leak`) on the final pool: the id layer, the
  PCM hash and the near-duplicate search again (suspect pairs recomputed on that pool). Any
  hit raises `LeakError`.

`--check-only` exits with status 1 when the final allowed pool leaks; the build raises
`LeakError` before writing anything.

Recipes (`--recipe`):

- `v2` (default): the items of `make_items`, as `v1`, `v2` and `v3` were built (`v3` with
  `--mix`). The output above;
- `v4`: the retrain set of the design of 2026-11-05 ("Conjunto v4"), `make_items_v4`. Same
  guard, captions, text bank and seed; the AQA texts come from the pair bank `--pairs`
  (checked with `validate_pair_rows`), and the ClothoAQA rows need the `unanimous` column.
  Train has AQA (unanimous questions only, as many "yes" as "no") and SER, no VSC; at most
  `--per-task-cap // 4` units per task. A clean unit (an AQA question or a SER clip) appears
  in the four conditions with the same audio; 30% of the units get a degraded clip
  (`lwim.ft.degrade`, seeded by the build seed and the unit id) and appear as faithful,
  irrelevant and neutral, plus adversarial in 25% of them. The jsonl files gain `unit_id` and
  `degraded` (the degradation kind, or null). Before writing, the style gate
  (`lwim.ft.style_gate`) must pass on the train files of `v4` and `v4_clean`: a logistic
  regression on the descriptions alone, grouped by unit, may not tell faithful from
  adversarial with a balanced accuracy above 0.55, in AQA or in SER. It writes:
  - `data/ft/<version>/`: `{train,dev_seen,dev_heldout,dev_mcr_format,dev_paired}.jsonl`,
    `audio/` (clean clips, and degraded clips named `<clip>-<kind>-<hash>.flac`),
    `degraded.jsonl` (one row per degraded clip with the parameters used), `removed.csv` and
    `manifest.json` (recipe, unit counts, counts by task, condition and degradation, the
    style gate scores, the pair bank sha256, and the provenance of the `v2` recipe).
    `dev_seen`, `dev_heldout` and `dev_mcr_format` are the `v2` dev items of the same
    arguments without the AQA items of non-unanimous questions; `dev_paired` has up to 150
    dev units per task (AQA, SER, VSC), each in the four conditions in MCR format, clean and
    degraded;
  - `--clean-out` (default `data/ft/<version>_clean/`): `train.jsonl` of `v4_clean`, the same
    units all clean, with `audio_path` pointing at `../<version>/audio/` (the folders must
    sit side by side, as the derived sets of `lwim.ft.derive`), and `manifest.json`.
    Validation uses the dev files of `<version>`.

Usage:
    uv run python -I scripts/build_ft_dataset.py --check-only [--report guard.json]
    uv run python -I scripts/build_ft_dataset.py --version v1 --seed 0 --per-task-cap 20000
    uv run python -I scripts/build_ft_dataset.py --version v4 --recipe v4 --seed 0 \\
        --per-task-cap 20000 [--pairs resources/ft/text_bank/aqa_pairs.jsonl] \\
        [--clean-out data/ft/v4_clean]
"""

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from lwim.data.mcr_bench import SAMPLING_RATE, default_root, load_items
from lwim.ft import sources as ft_sources
from lwim.ft.aqa_pairs import load_aqa_pairs, validate_pair_rows
from lwim.ft.degrade import degrade_file
from lwim.ft.derive import rebased_path
from lwim.ft.guard import (
    NEAR_DUPLICATE_THRESHOLD,
    LeakError,
    assert_no_leak,
    decode_trimmed,
    filter_pool,
    fingerprint_distance,
    fingerprint_file,
    hash_pcm,
    leaked_descriptions,
    mcr_blocklist,
    suspect_pairs,
)
from lwim.ft.items import (
    COLUMNS,
    MCR_FORMAT_SHARE,
    MIX,
    SPLITS,
    clip_audio_path,
    make_items,
)
from lwim.ft.items_v4 import (
    DEGRADED_ADVERSARIAL_SHARE,
    DEGRADED_SHARE,
    DEV_PAIRED_UNITS,
    V4_COLUMNS,
    V4_SPLITS,
    degraded_files,
    make_items_v4,
)
from lwim.ft.style_gate import assert_style_gate, run_style_gate
from lwim.ft.text_bank import load_text_bank, prompt_sha256, validate_text_bank

REPO = Path(__file__).resolve().parents[1]


def log(message, started):
    print(f"[{time.monotonic() - started:7.1f} s] {message}", file=sys.stderr, flush=True)


def load_sources(root):
    """Every split of every audio source, keyed as `filter_pool` expects."""
    vocalsound = pd.concat(
        [
            ft_sources.load_vocalsound(root / "vocalsound"),
            ft_sources.load_vocalsound_unlisted(root / "vocalsound"),
        ],
        ignore_index=True,
    )
    return {
        "clotho_aqa": ft_sources.load_clotho_aqa(root / "clotho_aqa"),
        "meld": ft_sources.load_meld(root / "meld"),
        "vocalsound": vocalsound,
    }


def source_pool(sources):
    """All source rows whose audio file exists, in one table."""
    frames = [frame[ft_sources.has_audio(frame)] for frame in sources.values()]
    return pd.concat(frames, ignore_index=True)


def _hash_entry(path):
    pcm = decode_trimmed(path)
    return hash_pcm(pcm), len(pcm)


SINGLE_THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def run_parallel(function, paths, workers):
    """{path: function(path)} over fresh worker processes with one BLAS/OpenMP thread each
    (inherited thread pools make the workers fight over the cores). With one worker, runs in
    this process."""
    if workers <= 1:
        return {path: function(path) for path in paths}
    saved = {name: os.environ.get(name) for name in SINGLE_THREAD_ENV}
    os.environ.update(dict.fromkeys(SINGLE_THREAD_ENV, "1"))
    try:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            return dict(zip(paths, pool.map(function, paths, chunksize=32)))
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def counts(frame, *columns):
    """Nested {value: count} of a frame grouped by `columns`, with plain keys for JSON."""
    if frame.empty:
        return {}
    if len(columns) == 1:
        return {str(k): int(v) for k, v in frame.groupby(columns[0]).size().items()}
    return {
        str(key): counts(group, *columns[1:]) for key, group in frame.groupby(columns[0], sort=True)
    }


def id_layer_report(items, sources, block, pool, allowed, removed):
    """The layer A numbers of the survey (design, Section 5.1)."""
    clotho = sources["clotho_aqa"]
    zip_names = clotho["audio_path"].map(lambda path: Path(path).name)
    aqa_names = {Path(a).name for a in items.loc[items["task"] == "AQA", "audio"]}
    matched = clotho[clotho["clip_id"].isin(aqa_names) | zip_names.isin(aqa_names)]
    matched_clips = matched.drop_duplicates("audio_path")
    found = set(matched["clip_id"]) | set(zip_names[matched.index])

    meld = sources["meld"]
    meld_keys = pd.Series(
        list(zip(meld["split"], meld["dialogue"], meld["utterance"])), index=meld.index
    )
    blocked_meld = meld[meld_keys.isin(block.meld_keys)]
    ser_names = {Path(a).name for a in items.loc[items["task"] == "SER", "audio"]}
    with_row = {f"dia{d}_utt{u}.wav" for d, u in zip(blocked_meld.dialogue, blocked_meld.utterance)}
    overlap = meld[meld["clip_id"].isin(block.meld_overlap_clip_ids)]
    blocked_times = blocked_meld[["season", "episode", "start", "end"]]
    train_overlap = overlap[overlap["split"] == "train"].merge(
        blocked_times, on=["season", "episode"], suffixes=("", "_blocked")
    )
    train_overlap = train_overlap[
        (train_overlap["start"] < train_overlap["end_blocked"])
        & (train_overlap["start_blocked"] < train_overlap["end"])
    ]
    same_start = train_overlap.loc[train_overlap["start"] == train_overlap["start_blocked"]]
    same_interval = same_start.loc[same_start["end"] == same_start["end_blocked"]]

    vocalsound = sources["vocalsound"]
    speakers_by_split = {
        split: len(block.vocalsound_speakers & set(group["speaker"]))
        for split, group in vocalsound.groupby("split")
    }
    return {
        "clotho_aqa": {
            "mcr_audio_names": len(aqa_names),
            "found_in_clotho_aqa": len(aqa_names & found),
            "found_by_split": counts(matched_clips, "split"),
            "not_found": sorted(aqa_names - found),
            "blocked_names_both_spellings": len(block.clotho_names),
            "blocked_freesound_ids": len(block.freesound_ids),
        },
        "meld": {
            "mcr_audio_names": len(ser_names),
            "blocked_keys_test_and_dev": len(block.meld_keys),
            "blocked_keys_with_csv_row": counts(blocked_meld, "split"),
            "mcr_names_without_csv_row": sorted(ser_names - with_row),
            "overlap_rows_by_split": counts(overlap, "split"),
            "train_overlap_rows": int(train_overlap["clip_id"].nunique()),
            "train_overlap_same_start": int(same_start["clip_id"].nunique()),
            "train_overlap_same_interval": int(same_interval["clip_id"].nunique()),
        },
        "vocalsound": {
            "mcr_speakers": len(block.vocalsound_speakers),
            "mcr_speakers_by_split": speakers_by_split,
        },
        "pool_rows": counts(pool, "source", "split"),
        "removed_rows": counts(removed, "source", "reason"),
        "removed_clips": counts(removed.drop_duplicates("audio_path"), "source", "reason"),
        "allowed_rows": counts(allowed, "source", "split"),
        "allowed_clips": counts(allowed.drop_duplicates("audio_path"), "source", "split"),
    }


def known_copies(items, sources):
    """(task, MCR wav, source file) for each MCR wav and the source file of the same name."""
    by_name = {}
    for task, source in (("AQA", "clotho_aqa"), ("SER", "meld"), ("VSC", "vocalsound")):
        frame = sources[source]
        frame = frame[ft_sources.has_audio(frame)].drop_duplicates("audio_path")
        if source == "meld":
            frame = frame[frame["split"].isin(["test", "dev"])]
        for path in frame["audio_path"]:
            name = Path(path).with_suffix(".wav").name
            by_name.setdefault((task, name), []).append(path)
    pairs = []
    for task, mcr_path in zip(items["task"], items["audio_path"]):
        for path in by_name.get((task, Path(mcr_path).name), []):
            pairs.append((task, mcr_path, path))
    return sorted(set(pairs))


@dataclass
class LayerB:
    """What layer B computed, kept for the final gate: the PCM hash of every source path, the
    MCR-Bench hashes, the trimmed lengths, the fingerprints already computed, the MCR-Bench
    items and the length tolerance (samples) of the suspect pairs."""

    hashes: dict
    mcr_hashes: set
    lengths: dict
    fingerprints: dict
    mcr: pd.DataFrame
    tolerance: int

    def final_gate(self, pool, block, texts):
        """`assert_no_leak` on a final pool: the id layer, the PCM hash and the near-duplicate
        search again (the suspect pairs of `suspect_pairs`, recomputed on this pool), and the
        texts. Raises `LeakError` on any hit."""
        assert_no_leak(
            pool.assign(pcm_hash=pool["audio_path"].map(self.hashes)),
            block,
            self.mcr_hashes,
            texts,
            near_pairs=suspect_pairs(pool, self.mcr, self.lengths, self.tolerance),
            fingerprints=self.fingerprints,
        )


def content_scan(items, sources, allowed, removed, workers, suspect_seconds):
    """Layer B on the clips that passed layer A, plus calibration on the known copies.

    Returns (content clips as (source, clip_id), report, `LayerB` cache for the final gate).
    """
    started = time.monotonic()
    mcr_paths = sorted(set(items["audio_path"]))
    source_paths = sorted(set(allowed["audio_path"]) | set(removed["audio_path"]))
    hashed = run_parallel(_hash_entry, mcr_paths + source_paths, workers)
    log(f"hashed {len(hashed)} files", started)
    mcr_hashes = {hashed[path][0] for path in mcr_paths}

    def hash_hits(frame):
        clips = frame.drop_duplicates("audio_path")
        return clips[clips["audio_path"].map(lambda path: hashed[path][0] in mcr_hashes)]

    allowed_hits, removed_hits = hash_hits(allowed), hash_hits(removed)
    lengths = {path: entry[1] for path, entry in hashed.items()}
    shifts = suspect_pairs(allowed, items, lengths, tolerance=int(suspect_seconds * SAMPLING_RATE))
    copies = known_copies(items, sources)
    needed = sorted({path for _, a, b in [*shifts, *copies] for path in (a, b)})
    prints = run_parallel(fingerprint_file, needed, workers)
    log(f"fingerprinted {len(prints)} files", started)

    distances = {
        pair: fingerprint_distance(prints[pair[1]], prints[pair[2]], shift)
        for pair, shift in shifts.items()
    }
    log(f"compared {len(distances)} suspect pairs", started)
    clip_of = allowed.drop_duplicates("audio_path").set_index("audio_path")
    near = [
        {
            "task": task,
            "source": clip_of.at[path, "source"],
            "clip_id": clip_of.at[path, "clip_id"],
            "mcr_wav": Path(mcr_path).name,
            "distance": round(distance, 4),
        }
        for (task, path, mcr_path), distance in sorted(distances.items())
        if distance < NEAR_DUPLICATE_THRESHOLD
    ]
    content_clips = set(zip(allowed_hits["source"], allowed_hits["clip_id"]))
    content_clips |= {(hit["source"], hit["clip_id"]) for hit in near}

    calibration = {}
    for task in sorted({task for task, _, _ in copies}):
        pairs = [(a, b) for t, a, b in copies if t == task]
        copy_distances = np.array([fingerprint_distance(prints[a], prints[b]) for a, b in pairs])
        calibration[task] = {
            "pairs": len(pairs),
            "same_hash": int(sum(hashed[a][0] == hashed[b][0] for a, b in pairs)),
            "near_duplicate": int((copy_distances < NEAR_DUPLICATE_THRESHOLD).sum()),
            "distance_quantiles_10_50_90": [
                round(float(q), 4) for q in np.quantile(copy_distances, [0.1, 0.5, 0.9])
            ],
        }
    suspect_distances = list(distances.values())
    report = {
        "mcr_wavs": len(mcr_paths),
        "mcr_distinct_hashes": len(mcr_hashes),
        "source_files_hashed": len(source_paths),
        "hash_hits_after_id_layer": sorted(allowed_hits["clip_id"]),
        "hash_hits_in_id_removed_by_reason": dict(Counter(removed_hits["reason"])),
        "suspect_pairs_by_task": dict(Counter(task for task, _, _ in shifts)),
        "suspect_distance_min": round(min(suspect_distances), 4) if suspect_distances else None,
        "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD,
        "near_duplicates_after_id_layer": near,
        "content_clips_removed": len(content_clips),
        "calibration_known_copies": calibration,
    }
    cache = LayerB(
        hashes={path: hashed[path][0] for path in source_paths},
        mcr_hashes=mcr_hashes,
        lengths=lengths,
        fingerprints=prints,
        mcr=items,
        tolerance=int(suspect_seconds * SAMPLING_RATE),
    )
    return content_clips, report, cache


def guard_pool(items, sources, workers, suspect_seconds):
    """Run layers A and B on the whole source pool.

    Returns (blocklist with its content clips, allowed rows, removed rows with `reason`,
    report, `LayerB` cache for the final gate).
    """
    block = mcr_blocklist(items, sources)
    pool = source_pool(sources)
    allowed, removed = filter_pool(pool, block)
    report = {"id_layer": id_layer_report(items, sources, block, pool, allowed, removed)}
    block.content_clips, report["content_layer"], layer_b = content_scan(
        items, sources, allowed, removed, workers, suspect_seconds
    )
    allowed, removed = filter_pool(pool, block)
    report["final"] = {
        "removed_clips": counts(removed.drop_duplicates("audio_path"), "source", "reason"),
        "allowed_rows": counts(allowed, "source", "split"),
        "allowed_clips": counts(allowed.drop_duplicates("audio_path"), "source", "split"),
    }
    return block, allowed, removed, report, layer_b


def check_only(args):
    items = load_items(args.mcr_root)
    sources = load_sources(args.sources_root)
    block, allowed, _, report, layer_b = guard_pool(
        items, sources, args.workers, args.suspect_seconds
    )
    captions = ft_sources.load_audiocaps_captions(args.sources_root / "audiocaps")
    report["text_layer"] = {
        "item_descriptions": len(block.item_descriptions),
        "audiocaps_captions": len(captions),
        "audiocaps_captions_matching_mcr_descriptions": len(leaked_descriptions(captions, block)),
    }
    try:
        layer_b.final_gate(allowed, block, [])
        report["leaks"] = []
    except LeakError as error:
        report["leaks"] = error.leaks
    report["clean"] = not report["leaks"]
    return report


def filter_captions(captions, block):
    """(kept captions, removed rows): captions that hold an MCR-Bench item description go."""
    leaked = set(leaked_descriptions(captions, block))
    kept = [caption for caption in captions if caption not in leaked]
    removed = pd.DataFrame(
        {
            "source": "audiocaps",
            "reason": "mcr_item_description",
            "text": sorted(leaked),
        },
        columns=REMOVED_COLUMNS,
    )
    return kept, removed


MIN_TRIMMED_SAMPLES = SAMPLING_RATE // 10  # 0.1 s of sound after trimming silent ends


def drop_short_clips(allowed, lengths, min_samples):
    """(kept rows, removed rows with reason `short_audio`): clips whose trimmed audio is
    shorter than `min_samples`. Some VocalSound files are a bare WAV header."""
    short = allowed["audio_path"].map(lambda path: lengths.get(path, 0) < min_samples)
    return allowed[~short], allowed[short].assign(reason="short_audio")


REMOVED_COLUMNS = ["source", "task", "clip_id", "split", "question", "reason", "text"]


def _write_clip(job):
    """Decode `source` once to 16 kHz mono and write it as 16-bit FLAC at `target` (through a
    temporary file, so an interrupted build leaves no partial file under the final name)."""
    source, target = job
    waveform, _ = librosa.load(source, sr=SAMPLING_RATE, mono=True)
    pcm = np.clip(np.round(waveform * 32768.0), -32768, 32767).astype(np.int16)
    if len(pcm) == 0:
        raise ValueError(f"{source} has no samples")
    partial = f"{target}.part"
    sf.write(partial, pcm, SAMPLING_RATE, format="FLAC", subtype="PCM_16")
    os.replace(partial, target)
    return len(pcm)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _plain(value):
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_jsonl(path, frame, columns=COLUMNS):
    lines = [
        json.dumps({column: _plain(row[column]) for column in columns}, ensure_ascii=False)
        for row in frame.to_dict("records")
    ]
    Path(path).write_text("".join(line + "\n" for line in lines))


def write_dataset(out_dir, items, pool, removed, manifest, workers):
    """Write the jsonl files, the audio of the clips the items use, `removed.csv` and
    `manifest.json` (the given `manifest` plus counts, hashes and sizes) in `out_dir`.

    `pool` maps each `(source, clip_id)` of the items to its source `audio_path`. Returns the
    manifest."""
    out_dir = Path(out_dir)
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    source_of = dict(zip(zip(pool["source"], pool["clip_id"]), pool["audio_path"]))
    clips = items.drop_duplicates("audio_path")
    jobs = sorted(
        (source_of[(source, clip)], str(out_dir / audio))
        for source, clip, audio in zip(clips["source"], clips["clip_id"], clips["audio_path"])
    )
    wanted = {Path(target).name for _, target in jobs}
    for path in audio_dir.iterdir():
        if path.name not in wanted:
            path.unlink()
    run_parallel(_write_clip, [job for job in jobs if not Path(job[1]).exists()], workers)
    for split in SPLITS:
        write_jsonl(out_dir / f"{split}.jsonl", items[items["split"] == split])
    removed.reindex(columns=REMOVED_COLUMNS).to_csv(out_dir / "removed.csv", index=False)
    infos = [sf.info(target) for _, target in jobs]
    labelled = items.fillna({"style": "none", "adv_kind": "none"})
    manifest = {
        **manifest,
        "items": len(items),
        "counts": {
            "split": counts(items, "split"),
            "task_split": counts(items, "task", "split"),
            "task_condition": counts(items, "task", "condition"),
            "split_task_condition": counts(items, "split", "task", "condition"),
            "task_style": counts(labelled, "task", "style"),
            "task_adv_kind": counts(
                labelled[labelled["condition"] == "adversarial"], "task", "adv_kind"
            ),
            "task_answer": counts(items, "task", "answer"),
            "task_mcr_format": counts(items, "task", "mcr_format"),
        },
        "jsonl_sha256": {f"{s}.jsonl": _sha256(out_dir / f"{s}.jsonl") for s in SPLITS},
        "audio": {
            "files": len(jobs),
            "seconds": round(sum(info.frames for info in infos) / SAMPLING_RATE, 1),
            "bytes": sum(Path(target).stat().st_size for _, target in jobs),
        },
        "removed_csv_rows": len(removed),
    }
    manifest["dataset_bytes"] = manifest["audio"]["bytes"] + sum(
        (out_dir / name).stat().st_size for name in [*manifest["jsonl_sha256"], "removed.csv"]
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    return manifest


def _write_degraded(job):
    """Degrade `source` with `kind` and `seed` (`lwim.ft.degrade.degrade_file`) into `target`;
    returns the parameters used."""
    source, target, kind, seed = job
    return degrade_file(source, target, kind, seed)


def v4_counts(items):
    """Counts of a `v4` file by task, condition and degradation (`clean` when none), and the
    answers and AQA pair kinds of the conflict items."""
    labelled = items.fillna({"degraded": "clean", "family": "none"})
    conflict = labelled[labelled["condition"].isin(["faithful", "adversarial"])]
    return {
        "items": len(items),
        "task_condition_degraded": counts(labelled, "task", "condition", "degraded"),
        "task_condition_answer": counts(labelled, "task", "condition", "answer"),
        "aqa_condition_pair_family": counts(
            conflict[conflict["task"] == "AQA"], "condition", "family"
        ),
        "task_adv_kind": counts(
            labelled[labelled["condition"] == "adversarial"].fillna({"adv_kind": "none"}),
            "task",
            "adv_kind",
        ),
        "task_mcr_format": counts(items, "task", "mcr_format"),
        "units": int(items["unit_id"].nunique()),
    }


def write_dataset_v4(out_dir, clean_dir, v4, pool, removed, manifest, workers, seed):
    """Write a `v4` build: in `out_dir` the jsonl files of `V4_SPLITS` (`V4_COLUMNS`), the clean
    audio of every clip any item uses (the clean clips of the degraded units too, for
    `clean_dir`), the degraded clips, `degraded.jsonl` (one row per degraded clip with the
    parameters `degrade_file` returned), `removed.csv` and `manifest.json`; in `clean_dir`,
    `train.jsonl` of `v4.train_clean` with `audio_path` rebased to the clips of `out_dir`, and
    its `manifest.json`.

    Clean clips of an earlier build are reused; degraded clips are always written again.
    Returns the manifest of `out_dir`."""
    out_dir, clean_dir = Path(out_dir), Path(clean_dir)
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)
    source_of = dict(zip(zip(pool["source"], pool["clip_id"]), pool["audio_path"]))
    everything = pd.concat([v4.train, v4.train_clean, v4.dev], ignore_index=True)
    clean_clips = everything.drop_duplicates(["source", "clip_id"])
    clean_jobs = sorted(
        (source_of[(source, clip)], str(out_dir / clip_audio_path(source, clip)))
        for source, clip in zip(clean_clips["source"], clean_clips["clip_id"])
    )
    degraded = degraded_files(everything, seed)
    degraded_jobs = [
        (source_of[(row.source, row.clip_id)], str(out_dir / row.audio_path), row.kind, row.seed)
        for row in degraded.itertuples(index=False)
    ]
    wanted = {Path(job[1]).name for job in [*clean_jobs, *degraded_jobs]}
    for path in audio_dir.iterdir():
        if path.name not in wanted:
            path.unlink()
    run_parallel(_write_clip, [job for job in clean_jobs if not Path(job[1]).exists()], workers)
    params = run_parallel(_write_degraded, degraded_jobs, workers)
    with open(out_dir / "degraded.jsonl", "w") as handle:
        for row, job in zip(degraded.to_dict("records"), degraded_jobs):
            record = {key: _plain(value) for key, value in row.items()}
            handle.write(json.dumps({**record, "params": params[job]}) + "\n")
    files = {"train": v4.train}
    files.update({split: v4.dev[v4.dev["split"] == split] for split in V4_SPLITS[1:]})
    for split in V4_SPLITS:
        write_jsonl(out_dir / f"{split}.jsonl", files[split], V4_COLUMNS)
    clean_train = v4.train_clean.assign(
        audio_path=[rebased_path(path, out_dir, clean_dir) for path in v4.train_clean["audio_path"]]
    )
    write_jsonl(clean_dir / "train.jsonl", clean_train, V4_COLUMNS)
    removed.reindex(columns=REMOVED_COLUMNS).to_csv(out_dir / "removed.csv", index=False)
    targets = [job[1] for job in [*clean_jobs, *degraded_jobs]]
    infos = [sf.info(target) for target in targets]
    clipped = sum(bool(p["clipped"]) for p in params.values())
    manifest = {
        **manifest,
        "items": {split: len(files[split]) for split in V4_SPLITS},
        "counts": {
            "train": v4_counts(v4.train),
            "train_clean": v4_counts(v4.train_clean),
            "dev_paired": v4_counts(files["dev_paired"]),
            "split_task_condition": counts(v4.dev, "split", "task", "condition"),
        },
        "jsonl_sha256": {f"{s}.jsonl": _sha256(out_dir / f"{s}.jsonl") for s in V4_SPLITS},
        "audio": {
            "files": len(targets),
            "clean_files": len(clean_jobs),
            "degraded_files": len(degraded_jobs),
            "degraded_kinds": dict(Counter(degraded["kind"])),
            "degraded_clipped": clipped,
            "seconds": round(sum(info.frames for info in infos) / SAMPLING_RATE, 1),
            "bytes": sum(Path(target).stat().st_size for target in targets),
        },
        "degraded_jsonl_sha256": _sha256(out_dir / "degraded.jsonl"),
        "removed_csv_rows": len(removed),
        "clean_out": str(clean_dir),
    }
    manifest["dataset_bytes"] = manifest["audio"]["bytes"] + sum(
        (out_dir / name).stat().st_size
        for name in [*manifest["jsonl_sha256"], "removed.csv", "degraded.jsonl"]
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    clean_manifest = {
        "version": clean_dir.name,
        "recipe": "v4_clean",
        "built_with": out_dir.name,
        "seed": manifest.get("seed"),
        "commit": manifest.get("commit"),
        "worktree_dirty": manifest.get("worktree_dirty"),
        "counts": manifest["counts"]["train_clean"],
        "train_jsonl_sha256": _sha256(clean_dir / "train.jsonl"),
        "audio": f"the clean clips of {out_dir.name}/audio (paths relative to this folder)",
        "validation": f"use the dev files of {out_dir.name}",
        "style_gate": manifest.get("style_gate", {}).get("v4_clean"),
        "units": manifest.get("units", {}).get("train"),
        "parent_manifest_sha256": _sha256(out_dir / "manifest.json"),
    }
    (clean_dir / "manifest.json").write_text(
        json.dumps(clean_manifest, indent=2, ensure_ascii=False) + "\n"
    )
    return manifest


SOURCE_DIRS = ("clotho_aqa", "meld", "vocalsound", "audiocaps")


def source_downloads(sources_root):
    """{source: {sha256 of its DOWNLOAD.json, sha256 of each downloaded file}} of the folders
    of `scripts/download_ft_sources.py`; None for a source without DOWNLOAD.json."""
    found = {}
    for name in SOURCE_DIRS:
        path = Path(sources_root) / name / "DOWNLOAD.json"
        if not path.exists():
            found[name] = None
            continue
        record = json.loads(path.read_text())
        found[name] = {
            "download_json_sha256": _sha256(path),
            "files_sha256": {entry["file"]: entry.get("sha256") for entry in record["files"]},
        }
    return found


def git_commit():
    """(HEAD commit, True when the working tree has changes), or (None, None) without git."""
    try:
        head = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(REPO), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return head, bool(status.strip())


def parse_mix(text):
    """`faithful=0.45,adversarial=0.2,...` -> dict of condition shares."""
    pairs = (part.split("=") for part in text.split(",") if part.strip())
    return {name.strip(): float(value) for name, value in pairs}


@dataclass
class Prepared:
    """What both recipes share: the guarded pool, the validated text bank and captions."""

    block: object
    allowed: pd.DataFrame
    removed_rows: pd.DataFrame
    guard_report: dict
    layer_b: LayerB
    bank: object
    captions: list
    removed_captions: pd.DataFrame


def prepare(args, started):
    """The guard (layers A and B), the short-clip filter, the text bank check and the caption
    filter, as every recipe starts."""
    items_mcr = load_items(args.mcr_root)
    sources = load_sources(args.sources_root)
    block, allowed, removed, guard_report, layer_b = guard_pool(
        items_mcr, sources, args.workers, args.suspect_seconds
    )
    allowed, removed_short = drop_short_clips(allowed, layer_b.lengths, MIN_TRIMMED_SAMPLES)
    guard_report["short_audio_rows"] = len(removed_short)
    log(f"guard done; {len(removed_short)} rows with under 0.1 s of audio dropped", started)
    bank = load_text_bank(args.text_bank)
    problems = validate_text_bank(bank, block)
    if problems:
        shown = "\n".join(problems[:50])
        sys.exit(f"the text bank has {len(problems)} problem(s):\n{shown}")
    captions = ft_sources.load_audiocaps_captions(args.sources_root / "audiocaps")
    captions, removed_captions = filter_captions(list(captions), block)
    removed_rows = pd.concat(
        [
            removed.reindex(columns=REMOVED_COLUMNS),
            removed_short.reindex(columns=REMOVED_COLUMNS),
            removed_captions,
        ],
        ignore_index=True,
    )
    return Prepared(
        block, allowed, removed_rows, guard_report, layer_b, bank, captions, removed_captions
    )


def provenance(args, prepared):
    """The manifest fields that do not depend on the recipe."""
    commit, dirty = git_commit()
    return {
        "commit": commit,
        "worktree_dirty": dirty,
        "text_bank_sha256": {
            str(path.relative_to(args.text_bank)): _sha256(path)
            for path in sorted(Path(args.text_bank).rglob("*"))
            if path.is_file()
        },
        "source_downloads": source_downloads(args.sources_root),
        "captions": {"kept": len(prepared.captions), "removed": len(prepared.removed_captions)},
        "guard": {**prepared.guard_report, "assert_no_leak": "clean"},
    }


def build(args):
    started = time.monotonic()
    prepared = prepare(args, started)
    allowed, block, layer_b = prepared.allowed, prepared.block, prepared.layer_b
    items = make_items(
        allowed,
        prepared.bank,
        args.seed,
        args.per_task_cap,
        captions=prepared.captions,
        mix=args.mix,
    )
    log(f"made {len(items)} items", started)
    used_keys = set(zip(items["source"], items["clip_id"]))
    used = allowed[[key in used_keys for key in zip(allowed["source"], allowed["clip_id"])]]
    layer_b.final_gate(used, block, items["text"].unique())
    log("final gate passed (ids, PCM hash, near duplicates, texts)", started)
    info = provenance(args, prepared)
    manifest = {
        "version": args.version,
        "seed": args.seed,
        "per_task_cap": args.per_task_cap,
        "mix": args.mix or MIX,
        "mcr_format_share": MCR_FORMAT_SHARE,
        "commit": info.pop("commit"),
        "worktree_dirty": info.pop("worktree_dirty"),
        **info,
    }
    manifest = write_dataset(
        args.out_root / args.version,
        items,
        allowed,
        prepared.removed_rows,
        manifest,
        args.workers,
    )
    log(f"wrote {args.out_root / args.version}", started)
    return manifest


MAX_MISSING_PAIRS = 0.05  # share of unanimous AQA questions the pair bank may lack


def build_v4(args):
    """The `v4` recipe: `make_items_v4`, the style gate, the final leak gate, then
    `write_dataset_v4` into `<out-root>/<version>` and `--clean-out`."""
    started = time.monotonic()
    prepared = prepare(args, started)
    allowed, block, layer_b = prepared.allowed, prepared.block, prepared.layer_b
    pairs = load_aqa_pairs(args.pairs)
    expected = prompt_sha256(REPO / "scripts" / "author_aqa_pairs.md")
    problems = validate_pair_rows(pairs, block, expected_sha256=expected)
    if problems:
        shown = "\n".join(problems[:50])
        sys.exit(f"the AQA pair bank has {len(problems)} problem(s):\n{shown}")
    v4 = make_items_v4(
        allowed, prepared.bank, pairs, args.seed, args.per_task_cap, captions=prepared.captions
    )
    log(
        f"made {len(v4.train)} v4, {len(v4.train_clean)} v4_clean, {len(v4.dev)} dev items", started
    )
    coverage = v4.report.get("aqa_pair_coverage", {"with_pairs": 0, "without_pairs": 0})
    total = coverage["with_pairs"] + coverage["without_pairs"]
    if total and coverage["without_pairs"] > MAX_MISSING_PAIRS * total:
        sys.exit(
            f"the AQA pair bank covers {coverage['with_pairs']} of {total} unanimous questions; "
            f"more than {MAX_MISSING_PAIRS:.0%} are missing (re-author them or drop them on purpose)"
        )
    gate = {"v4": run_style_gate(v4.train), "v4_clean": run_style_gate(v4.train_clean)}
    log(f"style gate: {json.dumps(gate)}", started)
    assert_style_gate(gate)
    frames = pd.concat([v4.train, v4.train_clean, v4.dev], ignore_index=True)
    used_keys = set(zip(frames["source"], frames["clip_id"]))
    used = allowed[[key in used_keys for key in zip(allowed["source"], allowed["clip_id"])]]
    layer_b.final_gate(used, block, frames["text"].unique())
    log("final gate passed (ids, PCM hash, near duplicates, texts)", started)
    manifest = {
        "version": args.version,
        "recipe": "v4",
        "seed": args.seed,
        "per_task_cap": args.per_task_cap,
        "mcr_format_share": MCR_FORMAT_SHARE,
        "degraded_share": DEGRADED_SHARE,
        "degraded_adversarial_share": DEGRADED_ADVERSARIAL_SHARE,
        "dev_paired_units": DEV_PAIRED_UNITS,
        **provenance(args, prepared),
        "pairs": {
            "path": str(args.pairs),
            "sha256": _sha256(args.pairs),
            "rows": len(pairs),
        },
        "units": v4.report,
        "style_gate": gate,
    }
    clean_out = args.clean_out or args.out_root / f"{args.version}_clean"
    manifest = write_dataset_v4(
        args.out_root / args.version,
        clean_out,
        v4,
        allowed,
        prepared.removed_rows,
        manifest,
        args.workers,
        args.seed,
    )
    log(f"wrote {args.out_root / args.version} and {clean_out}", started)
    return manifest


RECIPES = ("v2", "v4")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check-only", action="store_true", help="run the guard, build nothing")
    parser.add_argument("--version", help="build data/ft/<version>/ (e.g. v1)")
    parser.add_argument(
        "--recipe",
        choices=RECIPES,
        default="v2",
        help="v2: the items of v1, v2 and v3 (make_items); v4: the retrain set (make_items_v4)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per-task-cap", type=int, default=20_000)
    parser.add_argument(
        "--mix",
        type=parse_mix,
        default=None,
        help="condition shares, e.g. faithful=0.45,adversarial=0.20,irrelevant=0.15,neutral=0.20",
    )
    parser.add_argument("--out-root", type=Path, default=REPO / "data" / "ft")
    parser.add_argument("--text-bank", type=Path, default=REPO / "resources" / "ft" / "text_bank")
    parser.add_argument("--mcr-root", type=Path, default=default_root())
    parser.add_argument("--sources-root", type=Path, default=ft_sources.SOURCES_ROOT)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument(
        "--suspect-seconds",
        type=float,
        default=0.02,
        help="trimmed-length window that makes a pair suspect for the near-duplicate check",
    )
    parser.add_argument(
        "--pairs",
        type=Path,
        default=REPO / "resources" / "ft" / "text_bank" / "aqa_pairs.jsonl",
        help="v4: the AQA pair bank",
    )
    parser.add_argument(
        "--clean-out",
        type=Path,
        default=None,
        help="v4: folder of the v4_clean train set (default <out-root>/<version>_clean)",
    )
    parser.add_argument("--report", type=Path, help="also write the JSON report here")
    args = parser.parse_args(argv)
    if args.check_only == bool(args.version):
        parser.error("give exactly one of --check-only and --version")
    if args.recipe == "v4" and args.mix is not None:
        parser.error("--mix does not apply to the v4 recipe (its units fix the mix)")
    if args.recipe != "v4" and args.clean_out is not None:
        parser.error("--clean-out only applies to the v4 recipe")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.check_only:
        report = check_only(args)
    else:
        report = build_v4(args) if args.recipe == "v4" else build(args)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n")
    if args.check_only:
        sys.exit(0 if report["clean"] else 1)


if __name__ == "__main__":
    main()
