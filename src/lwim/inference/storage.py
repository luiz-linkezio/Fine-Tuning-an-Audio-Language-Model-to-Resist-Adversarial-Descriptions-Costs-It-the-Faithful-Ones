"""Run storage layout.

    outputs/runs/<run_id>/manifest.json
    outputs/runs/<run_id>/<task>/<condition>/records.jsonl   one JSON object per item
    outputs/runs/<run_id>/<task>/<condition>/scores.npy      float32 [n_items, n_answers, 2, 2]
    outputs/runs/<run_id>/<task>/<condition>/hidden.npy      float16 [n_items, n_layers + 1, d]

`row` in each record is the item's row in the arrays. The arrays are memory-mapped and
written one row at a time, and the records are appended and flushed one line at a time, so
an interrupted run loses at most the item in progress and resumes from where it stopped.
The layout and the resume logic follow Section 6 of `notebooks/reproduction.ipynb`; the
score layout is described in `lwim.model.answer_space`.
"""

import json
from pathlib import Path

import numpy as np


def read_jsonl(path):
    """The records of a file and the number of lines that are not valid JSON."""
    # A crash while writing can cut the last line in half; that line is counted as broken.
    records, broken = [], 0
    path = Path(path)
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                broken += 1
    return records, broken


def open_array(path, shape, dtype):
    """Memory-mapped .npy file of a fixed shape, created on first use and reopened afterwards."""
    path = Path(path)
    if path.exists():
        array = np.load(path, mmap_mode="r+")
        assert array.shape == tuple(shape), f"{path} has shape {array.shape}, expected {shape}"
        assert array.dtype == dtype, f"{path} has dtype {array.dtype}, expected {dtype}"
        return array
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=tuple(shape))


class ConditionWriter:
    """Records and arrays of one task and condition of a run, opened for resuming."""

    def __init__(self, folder, n_items):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.n_items = n_items
        records_path = self.folder / "records.jsonl"
        records, broken = read_jsonl(records_path)
        if broken:  # keep only the complete lines
            records_path.write_text("".join(json.dumps(record) + "\n" for record in records))
        self.done = {record["item_id"] for record in records}
        self._records = records_path.open("a")
        self._arrays = {}

    def write_array(self, name, row, values, dtype):
        """Write one row of `<name>.npy`, creating the file at the first row."""
        if name not in self._arrays:
            self._arrays[name] = open_array(
                self.folder / f"{name}.npy", (self.n_items, *values.shape), dtype
            )
        converted = np.asarray(values).astype(dtype)
        if not np.isfinite(converted).all():
            print(f"warning: {self.folder} row {row} has values outside the {dtype} range")
        self._arrays[name][row] = converted
        self._arrays[name].flush()

    def write_record(self, record):
        """Append one record and flush it; call after its arrays, so a record means a full row."""
        self._records.write(json.dumps(record) + "\n")
        self._records.flush()
        self.done.add(record["item_id"])

    def close(self):
        self._records.close()


def check_manifest(run_dir, settings, item_ids, environment):
    """Create the manifest of a new run, or stop if an existing run has other settings."""
    path = Path(run_dir) / "manifest.json"
    # The round trip through JSON gives the settings the types they have when read from disk.
    settings = json.loads(json.dumps(settings))
    if path.exists():
        manifest = json.loads(path.read_text())
        changed = [key for key in settings if manifest["settings"].get(key) != settings[key]]
        changed += [
            f"items of {task}"
            for task in item_ids
            if manifest["item_ids"].get(task) != item_ids[task]
        ]
        if changed:
            raise RuntimeError(
                f"{run_dir} was started with other settings (different: {', '.join(changed)}). "
                "Restore them to continue that run, or move the folder away to start again."
            )
        return manifest
    manifest = {"settings": settings, "item_ids": item_ids, "environment": environment}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2))
    return manifest
