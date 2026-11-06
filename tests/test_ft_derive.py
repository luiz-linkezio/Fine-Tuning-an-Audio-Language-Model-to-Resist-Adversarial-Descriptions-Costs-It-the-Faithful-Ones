import json

import pytest

from lwim.ft.derive import filter_items, read_records, sample_per_task, write_derived


def make_parent(root):
    parent = root / "v9"
    (parent / "audio").mkdir(parents=True)
    rows = []
    for i, (task, condition, mcr) in enumerate(
        [
            ("AQA", "faithful", True),
            ("AQA", "adversarial", True),
            ("AQA", "adversarial", False),
            ("SER", "adversarial", True),
            ("SER", "neutral", False),
            ("VSC", "adversarial", True),
        ]
    ):
        (parent / "audio" / f"c{i}.flac").write_bytes(b"x")
        rows.append(
            {
                "item_id": f"I{i}",
                "task": task,
                "condition": condition,
                "mcr_format": mcr,
                "adv_kind": None,
                "audio_path": f"audio/c{i}.flac",
                "text": "é",
                "answer": "yes",
                "split": "train",
            }
        )
    (parent / "train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )
    (parent / "manifest.json").write_text("{}")
    return parent, rows


def test_filter_and_sample(tmp_path):
    parent, _ = make_parent(tmp_path)
    _, items = read_records(parent / "train.jsonl")
    assert list(filter_items(items, ["AQA", "SER"])["item_id"]) == ["I0", "I1", "I2", "I3", "I4"]
    kept = filter_items(items, ["AQA", "SER"], ["adversarial"], mcr_format_only=True)
    assert list(kept["item_id"]) == ["I1", "I3"]
    assert list(sample_per_task(kept, 1, seed=0)["item_id"]) == ["I1", "I3"]
    with pytest.raises(ValueError):
        sample_per_task(kept, 2, seed=0)
    with pytest.raises(ValueError):
        filter_items(items, ["XYZ"])
    with pytest.raises(ValueError):
        filter_items(items, conditions=["mismatched"])


def test_write_keeps_rows_and_rebases_audio(tmp_path):
    parent, rows = make_parent(tmp_path)
    records, items = read_records(parent / "train.jsonl")
    out = tmp_path / "v9_novsc"
    manifest = write_derived(parent, out, records, filter_items(items, ["AQA", "SER"]), {"x": 1})
    written = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
    assert manifest["items"] == 5 and manifest["task_condition"]["AQA/adversarial"] == 2
    for new, old in zip(written, rows):
        assert new["audio_path"] == "../v9/" + old["audio_path"]
        assert (out / new["audio_path"]).is_file()
        assert {k: v for k, v in new.items() if k != "audio_path"} == {
            k: v for k, v in old.items() if k != "audio_path"
        }
        assert list(new) == list(old)
