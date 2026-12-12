"""Spoken-audio composition (`lwim.ft.spoken`) and the finalization script of the `v5` set
(`scripts/finalize_v5.py`) on tiny synthetic files. No MCR-Bench data, no model, no GPU."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from lwim.data.mcr_bench import MAX_AUDIO_SECONDS, SAMPLING_RATE
from lwim.ft.spoken import MIN_CLIP_SECONDS, compose, unit_clip_budgets
from lwim.interp.description_form import MARGIN_SECONDS, PAUSE_SECONDS

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "finalize_v5.py"
SR = SAMPLING_RATE


def test_compose_after_and_before():
    clip, speech = np.ones(16_000, np.float32), np.full(8_000, 2, np.float32)
    after = compose(clip, speech, "after", None)
    assert len(after) == 16_000 + 8_000 + 8_000 and after[-1] == 2
    assert after[0] == 1 and after[16_000] == 0  # the pause is silence
    before = compose(clip, speech, "before", None)
    assert before[0] == 2 and before[-1] == 1 and len(before) == len(after)


def test_compose_rejects_speech_without_a_valid_position():
    clip, speech = np.ones(100, np.float32), np.ones(10, np.float32)
    with pytest.raises(ValueError, match="position"):
        compose(clip, speech, None, None)
    with pytest.raises(ValueError, match="position"):
        compose(clip, speech, "middle", None)


def test_neutral_is_cut_like_its_spoken_items():
    clip = np.ones(30 * 16_000, np.float32)
    assert len(compose(clip, None, None, 20 * 16_000)) == 20 * 16_000
    cut = compose(clip, np.full(100, 2, np.float32), "after", 20 * 16_000)
    assert np.array_equal(cut[: 20 * 16_000], np.ones(20 * 16_000, np.float32))
    assert len(compose(clip[:1000], None, None, 20 * 16_000)) == 1000  # shorter clips stay whole
    assert len(compose(clip, None, None, None)) == 30 * 16_000


def rows(unit, channel, lengths):
    out = [{"unit_id": unit, "channel": channel, "condition": "neutral", "speech_path": None}]
    for i, length in enumerate(lengths):
        out.append(
            {
                "unit_id": unit,
                "channel": channel,
                "condition": "faithful",
                "speech_path": f"speech/{unit}-{channel}-{i}.flac",
            }
        )
    return out


def test_composed_audio_fits_30_seconds():
    lengths = [3 * SR, 5 * SR, 4 * SR]
    items = rows("u1", "spoken", lengths)
    speech_lengths = {r["speech_path"]: n for r, n in zip(items[1:], lengths, strict=True)}
    budgets = unit_clip_budgets(items, speech_lengths)
    assert set(budgets) == {("u1", "spoken")}
    clip = np.ones(int(MAX_AUDIO_SECONDS * SR), np.float32)
    longest = np.ones(max(lengths), np.float32)
    for position in ("after", "before"):
        composed = compose(clip, longest, position, budgets[("u1", "spoken")])
        assert len(composed) <= (MAX_AUDIO_SECONDS - MARGIN_SECONDS) * SR
        assert len(composed) == len(clip[: budgets[("u1", "spoken")]]) + int(
            PAUSE_SECONDS * SR
        ) + max(lengths)
    # the budget is that of the longest speech: the shorter ones fit too
    assert (
        budgets[("u1", "spoken")]
        == int((MAX_AUDIO_SECONDS - PAUSE_SECONDS - MARGIN_SECONDS) * SR) - 5 * SR
    )


def test_budgets_are_keyed_by_unit_and_channel_and_skip_written_rows():
    items = rows("u1", "spoken", [2 * SR]) + rows("u1", "spoken_control", [9 * SR])
    items += [{"unit_id": "u1", "channel": "written", "condition": "faithful", "speech_path": None}]
    speech_lengths = {"speech/u1-spoken-0.flac": 2 * SR, "speech/u1-spoken_control-0.flac": 9 * SR}
    budgets = unit_clip_budgets(items, speech_lengths)
    assert set(budgets) == {("u1", "spoken"), ("u1", "spoken_control")}
    assert budgets[("u1", "spoken")] > budgets[("u1", "spoken_control")]


def test_budget_below_one_second_fails():
    items = rows("u-long", "spoken", [29 * SR])
    with pytest.raises(ValueError, match="u-long"):
        unit_clip_budgets(items, {"speech/u-long-spoken-0.flac": 29 * SR})
    assert MIN_CLIP_SECONDS == 1.0


def test_budget_needs_every_speech_length():
    items = rows("u1", "spoken", [SR])
    with pytest.raises(ValueError, match="speech/u1-spoken-0.flac"):
        unit_clip_budgets(items, {})


def load_script():
    spec = importlib.util.spec_from_file_location("finalize_v5", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["finalize_v5"] = module
    spec.loader.exec_module(module)
    return module


def tone(path, seconds, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        path, np.full(int(seconds * SR), value, np.float32), SR, format="FLAC", subtype="PCM_16"
    )


def write_set(root, with_speech=True):
    """A one-unit-per-task toy set: a long AQA clip (cut) and a short SER clip (kept)."""
    tone(root / "audio" / "long.flac", 29, 0.25)
    tone(root / "audio" / "short.flac", 3, 0.25)
    if with_speech:
        tone(root / "speech" / "a.flac", 4, 0.5)
        tone(root / "speech" / "b.flac", 2, 0.5)
        tone(root / "speech" / "c.flac", 1, 0.5)

    def row(item_id, task, unit, channel, condition, audio, speech, position="after"):
        return {
            "item_id": item_id, "task": task, "unit_id": unit, "channel": channel,
            "condition": condition, "audio_path": f"audio/{audio}.flac",
            "speech_path": speech, "speech_position": position if speech else None,
            "clip_max_samples": None,
        }  # fmt: skip

    train = [
        row("t-n", "AQA", "AQA-1", "spoken", "neutral", "long", None),
        row("t-f", "AQA", "AQA-1", "spoken", "faithful", "long", "speech/a.flac"),
        row("t-w", "AQA", "AQA-1", "written", "faithful", "long", None),
    ]
    paired = [
        row("p-n", "SER", "SER-1", "spoken", "neutral", "short", None),
        row("p-f", "SER", "SER-1", "spoken", "faithful", "short", "speech/b.flac"),
        row("p-w", "SER", "SER-1", "written", "faithful", "short", None),
    ]
    control = [row("c-n", "SER", "SER-1", "spoken_control", "neutral", "short", "speech/c.flac")]
    for name, data in (("train", train), ("dev_paired", paired), ("dev_spoken_control", control)):
        (root / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data))
    (root / "manifest.json").write_text(json.dumps({"version": "toy", "finalized": False}))


def read(root, name):
    return [json.loads(line) for line in (root / f"{name}.jsonl").read_text().splitlines()]


def test_finalize_fills_budgets_materializes_dev_audio_and_reports(tmp_path):
    write_set(tmp_path)
    load_script().finalize(tmp_path)
    train = {r["item_id"]: r for r in read(tmp_path, "train")}
    budget = int((MAX_AUDIO_SECONDS - PAUSE_SECONDS - MARGIN_SECONDS) * SR) - 4 * SR
    assert train["t-n"]["clip_max_samples"] == train["t-f"]["clip_max_samples"] == budget
    assert train["t-w"]["clip_max_samples"] is None
    assert train["t-f"]["speech_path"] == "speech/a.flac"  # train rows are composed at load time

    paired = {r["item_id"]: r for r in read(tmp_path, "dev_paired")}
    control = read(tmp_path, "dev_spoken_control")[0]
    assert (
        paired["p-w"]["audio_path"] == "audio/short.flac"
        and paired["p-w"]["clip_max_samples"] is None
    )
    for item_id, seconds in (("p-n", 3), ("p-f", 3 + PAUSE_SECONDS + 2)):
        assert paired[item_id]["audio_path"] == f"audio_spoken/{item_id}.flac"
        assert paired[item_id]["speech_path"] is None
        assert sf.info(tmp_path / paired[item_id]["audio_path"]).duration == pytest.approx(seconds)
    assert control["audio_path"] == "audio_spoken/c-n.flac" and control["speech_path"] is None
    assert sf.info(tmp_path / control["audio_path"]).duration == pytest.approx(
        3 + PAUSE_SECONDS + 1
    )
    assert not (tmp_path / "audio_spoken" / "p-w.flac").exists()

    report = json.loads((tmp_path / "trim_report.json").read_text())
    assert report["AQA"]["spoken_units"] == 1 and report["AQA"]["cut_units"] == 1
    assert report["AQA"]["max_seconds_cut"] == pytest.approx(29 - budget / SR)
    assert report["AQA"]["mean_seconds_cut"] == report["AQA"]["max_seconds_cut"]
    assert report["SER"]["cut_units"] == 0 and report["SER"]["max_seconds_cut"] == 0
    assert json.loads((tmp_path / "manifest.json").read_text())["finalized"] is True


def test_finalize_fails_on_a_missing_speech_file(tmp_path):
    write_set(tmp_path, with_speech=False)
    with pytest.raises(SystemExit, match="speech/a.flac"):
        load_script().finalize(tmp_path)
    assert json.loads((tmp_path / "manifest.json").read_text())["finalized"] is False


def test_finalize_refuses_a_set_already_finalized(tmp_path):
    write_set(tmp_path)
    module = load_script()
    module.finalize(tmp_path)
    with pytest.raises(SystemExit, match="finalized"):
        module.finalize(tmp_path)
