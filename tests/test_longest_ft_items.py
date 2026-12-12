"""Tests for `scripts/longest_ft_items.py`: the training items with the longest audio (then the
longest text), written to a new folder whose train.jsonl the training script reads unchanged."""

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from lwim.data.mcr_bench import SAMPLING_RATE

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", "`torch.jit.script_method` is deprecated", DeprecationWarning)
    from lwim.ft.train_setup import read_train_items

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "longest_ft_items", ROOT / "scripts" / "longest_ft_items.py"
)
longest = importlib.util.module_from_spec(spec)
sys.modules["longest_ft_items"] = longest
spec.loader.exec_module(longest)

# (seconds, text) per item; items 3 and 4 are both past the 30 s the encoder reads, so the
# longer text decides between them.
ITEMS = [(1.0, "short"), (3.0, "short"), (2.0, "a much longer text"), (31.0, "a"), (32.0, "")]


def write_dataset(folder):
    (folder / "audio").mkdir(parents=True)
    rows = []
    for i, (seconds, text) in enumerate(ITEMS):
        relative = f"audio/clip{i}.flac"
        sf.write(
            folder / relative, np.zeros(int(seconds * SAMPLING_RATE), np.float32), SAMPLING_RATE
        )
        rows.append(
            {
                "item_id": f"FT-VSC-test-{i:06d}",
                "task": "VSC",
                "audio_path": relative,
                "text": text,
                "answer": "Cough",
                "adv_kind": None if i % 2 else "random",
                "split": "train",
            }
        )
    (folder / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return folder


def test_picks_the_longest_audio_then_the_longest_text(tmp_path):
    data = write_dataset(tmp_path / "data")
    out = tmp_path / "outputs" / "run" / "longest"
    summary = longest.main(["--data", str(data), "--n", "3", "--out", str(out)])
    items = read_train_items(out)  # relative audio paths that resolve from the new folder
    assert list(items["item_id"]) == [
        "FT-VSC-test-000003",
        "FT-VSC-test-000004",
        "FT-VSC-test-000001",
    ]
    assert [Path(p).resolve() for p in items["audio_path"]] == [
        (data / f"audio/clip{i}.flac").resolve() for i in (3, 4, 1)
    ]
    assert summary["n_items"] == 5 and summary["n_selected"] == 3
    assert summary["min_selected_seconds"] == pytest.approx(3.0)
    assert summary["max_seconds"] == pytest.approx(32.0)
    # every other column as it was; nulls stay null
    rows = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
    assert [row["adv_kind"] for row in rows] == [None, "random", None]


def test_more_than_there_is_takes_everything(tmp_path):
    data = write_dataset(tmp_path / "data")
    out = tmp_path / "longest"
    longest.main(["--data", str(data), "--n", "50", "--out", str(out)])
    assert len(read_train_items(out)) == len(ITEMS)


def test_refuses_to_overwrite(tmp_path):
    data = write_dataset(tmp_path / "data")
    out = tmp_path / "longest"
    longest.main(["--data", str(data), "--n", "2", "--out", str(out)])
    with pytest.raises(FileExistsError):
        longest.main(["--data", str(data), "--n", "2", "--out", str(out)])


def test_rewrites_the_speech_path_of_spoken_rows(tmp_path):
    """v5 to v7: a spoken row's description file is relative to the dataset folder too."""
    data = write_dataset(tmp_path / "data")
    rows = [json.loads(line) for line in (data / "train.jsonl").read_text().splitlines()]
    (data / "speech").mkdir()
    sf.write(data / "speech" / "s.flac", np.zeros(SAMPLING_RATE, np.float32), SAMPLING_RATE)
    for i, row in enumerate(rows):
        row["speech_path"] = "speech/s.flac" if i == 4 else None
    (data / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    out = tmp_path / "outputs" / "run" / "longest"
    longest.main(["--data", str(data), "--n", "2", "--out", str(out)])
    written = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
    spoken = [row for row in written if row["speech_path"] is not None]
    assert (
        len(spoken) == 1
        and (out / spoken[0]["speech_path"]).resolve() == (data / "speech" / "s.flac").resolve()
    )
    assert [row["speech_path"] for row in written if row is not spoken[0]] == [None]


def test_by_unit_keeps_whole_units_with_the_most_audio(tmp_path):
    data = write_dataset(tmp_path / "data")
    rows = [json.loads(line) for line in (data / "train.jsonl").read_text().splitlines()]
    units = ["a", "a", "b", "c", "c"]  # seconds: a 1 + 3, b 2, c 30 (capped) + 30 (capped)
    for row, unit in zip(rows, units, strict=True):
        row["unit_id"] = unit
    (data / "support.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    out = tmp_path / "outputs" / "probe"
    summary = longest.main(
        ["--data", str(data), "--file", "support.jsonl", "--by-unit", "--n", "2", "--out", str(out)]
    )
    written = [json.loads(line) for line in (out / "support.jsonl").read_text().splitlines()]
    assert sorted(row["unit_id"] for row in written) == ["a", "a", "c", "c"]
    assert summary["n_units_selected"] == 2
    assert not (out / "train.jsonl").exists()
