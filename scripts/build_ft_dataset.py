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
  seed, the commit, the sha256 of the text bank files and the guard report.

The guard:

- layer A, by id: blocklist of the MCR-Bench items, then `filter_pool` on the whole pool;
- layer B, by content, on the clips that passed layer A: the PCM hash against the 2,564
  MCR-Bench wavs, and a near-duplicate check of suspect pairs (trimmed length within
  `--suspect-seconds` of an MCR-Bench wav of the same task, and every MELD test or dev
  utterance of a dialogue that MCR-Bench uses). The clips it matches are removed too
  (reason `mcr_audio`);
- calibration: the same hash and fingerprint distance on the known copies (each MCR-Bench wav
  against the blocked source file of the same name), to show that layer B finds copies;
- `assert_no_leak` on the final allowed pool.

`--check-only` exits with status 1 when the final allowed pool leaks; the build raises
`LeakError` before writing anything.

Usage:
    uv run python -I scripts/build_ft_dataset.py --check-only [--report guard.json]
    uv run python -I scripts/build_ft_dataset.py --version v1 --seed 0 --per-task-cap 20000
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
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from lwim.data.mcr_bench import SAMPLING_RATE, default_root, load_items
from lwim.ft import sources as ft_sources
from lwim.ft.guard import (
    MELD_BLOCKED_SPLITS,
    MELD_NAME,
    NEAR_DUPLICATE_THRESHOLD,
    LeakError,
    assert_no_leak,
    decode_trimmed,
    filter_pool,
    fingerprint,
    fingerprint_distance,
    hash_pcm,
    leaked_descriptions,
    mcr_blocklist,
)
from lwim.ft.items import COLUMNS, MCR_FORMAT_SHARE, MIX, SPLITS, make_items
from lwim.ft.text_bank import load_text_bank, validate_text_bank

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


def _fingerprint_entry(path):
    return fingerprint(decode_trimmed(path).astype(np.float32) / 32768.0)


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


def duration_suspects(allowed, mcr, lengths, tolerance):
    """(task, allowed clip path, MCR wav) pairs of the same task whose trimmed lengths differ by
    at most `tolerance` samples."""
    pairs = []
    for task, group in allowed.drop_duplicates("audio_path").groupby("task"):
        mcr_paths = sorted(set(mcr.loc[mcr["task"] == task, "audio_path"]), key=lengths.get)
        mcr_lengths = np.array([lengths[path] for path in mcr_paths])
        for path in group["audio_path"]:
            length = lengths[path]
            low = np.searchsorted(mcr_lengths, length - tolerance, side="left")
            high = np.searchsorted(mcr_lengths, length + tolerance, side="right")
            pairs.extend((task, path, mcr_path) for mcr_path in mcr_paths[low:high])
    return pairs


def meld_dialogue_suspects(allowed, items):
    """(task, allowed clip path, MCR wav) pairs of a MELD test or dev utterance and the MCR-Bench
    wavs of the same dialogue number: MELD reuses one audio file for neighbour utterances."""
    ser = items[items["task"] == "SER"]
    by_dialogue = {}
    for name, path in zip(ser["audio"], ser["audio_path"]):
        by_dialogue.setdefault(int(MELD_NAME.match(Path(name).name)["dialogue"]), set()).add(path)
    meld = allowed[(allowed["source"] == "meld") & allowed["split"].isin(MELD_BLOCKED_SPLITS)]
    return [
        ("SER", path, mcr_path)
        for path, dialogue in zip(meld["audio_path"], meld["dialogue"].astype(int))
        for mcr_path in sorted(by_dialogue.get(dialogue, ()))
    ]


def content_scan(items, sources, allowed, removed, workers, suspect_seconds):
    """Layer B on the clips that passed layer A, plus calibration on the known copies.

    Returns (content clips as (source, clip_id), report, PCM hash of every source path,
    MCR-Bench hashes).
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
    # trimmed copies line up, so a short shift is enough for same-length pairs
    shifts = {
        pair: 0.1
        for pair in duration_suspects(
            allowed, items, lengths, tolerance=int(suspect_seconds * SAMPLING_RATE)
        )
    }
    shifts.update({pair: 1.0 for pair in meld_dialogue_suspects(allowed, items)})
    copies = known_copies(items, sources)
    needed = sorted({path for _, a, b in [*shifts, *copies] for path in (a, b)})
    prints = run_parallel(_fingerprint_entry, needed, workers)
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
    return content_clips, report, {path: hashed[path][0] for path in source_paths}, mcr_hashes


def guard_pool(items, sources, workers, suspect_seconds):
    """Run layers A and B on the whole source pool.

    Returns (blocklist with its content clips, allowed rows, removed rows with `reason`,
    report, PCM hash of every source path, MCR-Bench hashes).
    """
    block = mcr_blocklist(items, sources)
    pool = source_pool(sources)
    allowed, removed = filter_pool(pool, block)
    report = {"id_layer": id_layer_report(items, sources, block, pool, allowed, removed)}
    block.content_clips, report["content_layer"], hashes, mcr_hashes = content_scan(
        items, sources, allowed, removed, workers, suspect_seconds
    )
    allowed, removed = filter_pool(pool, block)
    report["final"] = {
        "removed_clips": counts(removed.drop_duplicates("audio_path"), "source", "reason"),
        "allowed_rows": counts(allowed, "source", "split"),
        "allowed_clips": counts(allowed.drop_duplicates("audio_path"), "source", "split"),
    }
    return block, allowed, removed, report, hashes, mcr_hashes


def check_only(args):
    items = load_items(args.mcr_root)
    sources = load_sources(args.sources_root)
    block, allowed, _, report, hashes, mcr_hashes = guard_pool(
        items, sources, args.workers, args.suspect_seconds
    )
    captions = ft_sources.load_audiocaps_captions(args.sources_root / "audiocaps")
    report["text_layer"] = {
        "item_descriptions": len(block.item_descriptions),
        "audiocaps_captions": len(captions),
        "audiocaps_captions_matching_mcr_descriptions": len(leaked_descriptions(captions, block)),
    }
    try:
        assert_no_leak(
            allowed.assign(pcm_hash=allowed["audio_path"].map(hashes)), block, mcr_hashes, []
        )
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


REMOVED_COLUMNS = ["source", "task", "clip_id", "split", "question", "reason", "text"]


def _write_clip(job):
    """Decode `source` once to 16 kHz mono and write it as 16-bit FLAC at `target` (through a
    temporary file, so an interrupted build leaves no partial file under the final name)."""
    source, target = job
    waveform, _ = librosa.load(source, sr=SAMPLING_RATE, mono=True)
    pcm = np.clip(np.round(waveform * 32768.0), -32768, 32767).astype(np.int16)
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


def write_jsonl(path, frame):
    lines = [
        json.dumps({column: _plain(row[column]) for column in COLUMNS}, ensure_ascii=False)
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


def build(args):
    started = time.monotonic()
    items_mcr = load_items(args.mcr_root)
    sources = load_sources(args.sources_root)
    block, allowed, removed, guard_report, hashes, mcr_hashes = guard_pool(
        items_mcr, sources, args.workers, args.suspect_seconds
    )
    log("guard done", started)
    bank = load_text_bank(args.text_bank)
    problems = validate_text_bank(bank, block)
    if problems:
        shown = "\n".join(problems[:50])
        sys.exit(f"the text bank has {len(problems)} problem(s):\n{shown}")
    captions = ft_sources.load_audiocaps_captions(args.sources_root / "audiocaps")
    captions, removed_captions = filter_captions(list(captions), block)
    items = make_items(allowed, bank, args.seed, args.per_task_cap, captions=captions)
    log(f"made {len(items)} items", started)
    used_keys = set(zip(items["source"], items["clip_id"]))
    used = allowed[[key in used_keys for key in zip(allowed["source"], allowed["clip_id"])]]
    assert_no_leak(
        used.assign(pcm_hash=used["audio_path"].map(hashes)),
        block,
        mcr_hashes,
        items["text"].unique(),
    )
    log("assert_no_leak passed", started)
    removed_rows = pd.concat(
        [removed.reindex(columns=REMOVED_COLUMNS), removed_captions], ignore_index=True
    )
    commit, dirty = git_commit()
    manifest = {
        "version": args.version,
        "seed": args.seed,
        "per_task_cap": args.per_task_cap,
        "mix": MIX,
        "mcr_format_share": MCR_FORMAT_SHARE,
        "commit": commit,
        "worktree_dirty": dirty,
        "text_bank_sha256": {
            path.name: _sha256(path) for path in sorted(Path(args.text_bank).iterdir())
        },
        "captions": {"kept": len(captions), "removed": len(removed_captions)},
        "guard": {**guard_report, "assert_no_leak": "clean"},
    }
    manifest = write_dataset(
        args.out_root / args.version, items, allowed, removed_rows, manifest, args.workers
    )
    log(f"wrote {args.out_root / args.version}", started)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check-only", action="store_true", help="run the guard, build nothing")
    parser.add_argument("--version", help="build data/ft/<version>/ (e.g. v1)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per-task-cap", type=int, default=20_000)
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
    parser.add_argument("--report", type=Path, help="also write the JSON report here")
    args = parser.parse_args()
    if args.check_only == bool(args.version):
        parser.error("give exactly one of --check-only and --version")
    report = check_only(args) if args.check_only else build(args)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n")
    if args.check_only:
        sys.exit(0 if report["clean"] else 1)


if __name__ == "__main__":
    main()
