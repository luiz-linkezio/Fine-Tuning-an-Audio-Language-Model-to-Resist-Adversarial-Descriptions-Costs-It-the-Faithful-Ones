"""Training sets derived from a built one by filtering and sampling its train items.

A derived set reuses the parent's audio: its `train.jsonl` keeps the parent's rows as they are,
except `audio_path`, which is rewritten to point at the parent's file from the new folder (for
example `../v2/audio/<clip>.flac`). The parent folder must therefore sit next to the derived one,
locally and on the cluster. Validation stays in the parent: evaluate with its dev files.
"""

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from lwim.ft.collate import CONDITIONS


def filter_items(items, tasks=None, conditions=None, mcr_format_only=False):
    """The rows of the given tasks and conditions (all when None), in their original order."""
    keep = pd.Series(True, index=items.index)
    if tasks:
        unknown = set(tasks) - set(items["task"])
        if unknown:
            raise ValueError(f"tasks {sorted(unknown)} not in the parent set")
        keep &= items["task"].isin(tasks)
    if conditions:
        unknown = set(conditions) - set(CONDITIONS)
        if unknown:
            raise ValueError(f"unknown conditions {sorted(unknown)}")
        keep &= items["condition"].isin(conditions)
    if mcr_format_only:
        keep &= items["mcr_format"].astype(bool)
    return items[keep]


def sample_per_task(items, per_task, seed):
    """`per_task` rows of each task, drawn without replacement, in their original order."""
    parts = []
    for task, rows in items.groupby("task", sort=True):
        if len(rows) < per_task:
            raise ValueError(f"{task}: {len(rows)} rows, fewer than the {per_task} asked for")
        parts.append(rows.sample(n=per_task, random_state=seed))
    return pd.concat(parts).sort_index()


def rebased_path(audio_path, parent_dir, out_dir):
    """A parent's `audio_path` made relative to `out_dir`."""
    parent_dir, out_dir = Path(parent_dir).resolve(), Path(out_dir).resolve()
    return os.path.relpath(parent_dir / audio_path, out_dir)


def read_records(path):
    """The rows of a jsonl file as dicts, and a frame of them indexed by line number."""
    records = [json.loads(line) for line in Path(path).read_text().splitlines()]
    return records, pd.DataFrame.from_records(records)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_derived(parent_dir, out_dir, records, kept, recipe):
    """Writes `train.jsonl` and `manifest.json`.

    `records` are the parent's rows as dicts and `kept` the frame of the rows to keep (indexed by
    line number). Each kept row is written as in the parent, key order included, with only
    `audio_path` rebased. Returns the manifest.
    """
    parent_dir, out_dir = Path(parent_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "train.jsonl", "w") as handle:
        for index in kept.index:
            row = dict(records[index])
            row["audio_path"] = rebased_path(row["audio_path"], parent_dir, out_dir)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = kept.groupby(["task", "condition"]).size()
    manifest = {
        "derived_from": parent_dir.name,
        "parent_train_sha256": sha256(parent_dir / "train.jsonl"),
        "parent_manifest_sha256": sha256(parent_dir / "manifest.json"),
        "recipe": recipe,
        "items": len(kept),
        "task_condition": {f"{t}/{c}": int(n) for (t, c), n in counts.items()},
        "train_jsonl_sha256": sha256(out_dir / "train.jsonl"),
        "validation": f"use the dev files of {parent_dir.name}",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
