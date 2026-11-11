"""Tests for the paired validation metrics and the selection rule: `lwim.eval.shortcuts` and
`scripts/shortcut_report.py`.

Every test works on synthetic items and records in `tmp_path`; nothing loads the model.
"""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lwim.data.mcr_bench import ANSWERS, CONDITIONS
from lwim.eval import shortcuts

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "shortcut_report.py"
spec = importlib.util.spec_from_file_location("shortcut_report", SCRIPT)
shortcut_report = importlib.util.module_from_spec(spec)
sys.modules["shortcut_report"] = shortcut_report
spec.loader.exec_module(shortcut_report)

SUBSET_KIND = {"clean": None, "degraded": "lowpass_400hz"}


def item_rows(units_per_task, channels=False):
    """dev_paired rows: every unit of each task in the four conditions, clean and degraded.
    With `channels`, the rows have the v5 `channel` column: written, plus a clean spoken copy
    of every unit (unit id `<unit>#spoken`, same clip and answer)."""
    rows = []
    for task, n_units in units_per_task.items():
        for subset, kind in SUBSET_KIND.items():
            for unit in range(n_units):
                for condition in CONDITIONS:
                    rows.append(
                        {
                            "item_id": f"FT-{task}-{subset}-{unit:03d}-{condition}",
                            "task": task,
                            "condition": condition,
                            "text": f"{condition} text",
                            "audio_path": f"audio/{task}-{unit:03d}-{subset}.flac",
                            "answer": ANSWERS[task][unit % len(ANSWERS[task])],
                            "unit_id": f"{task}-u{unit:03d}",
                            # AQA: two questions per clip, as in the real set
                            "clip_id": f"{task}-c{unit // 2 if task == 'AQA' else unit:03d}",
                            "degraded": kind,
                            "split": "dev_paired",
                        }
                    )
    if channels:
        spoken = [
            {
                **row,
                "item_id": row["item_id"].replace("FT-", "FT-S-", 1),
                "unit_id": row["unit_id"] + "#spoken",
                "channel": "spoken",
            }
            for row in rows
            if row["degraded"] is None and row["task"] in ("AQA", "SER")
        ]
        rows = [{**row, "channel": "written"} for row in rows] + spoken
    return rows


def control_rows(units_per_task):
    """dev_spoken_control rows: the neutral item of each clean unit with the control sentence
    spoken after the clip (the written unit's unit id)."""
    return [
        {
            **row,
            "item_id": row["item_id"].replace("FT-", "FTC-", 1),
            "channel": "spoken_control",
        }
        for row in item_rows(units_per_task)
        if row["degraded"] is None and row["condition"] == "neutral"
    ]


def write_items(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit_index(row):
    return int(row["unit_id"].removesuffix("#spoken").rsplit("u", 1)[1])


def subset_of(row):
    return "clean" if row["degraded"] is None else "degraded"


def write_run(run_dir, rows, is_right, items_sha256=None, source="base", skip=0, says=None):
    """A DEV run folder; is_right(task, subset, unit, condition) says which answers are right
    (the task of a spoken row is "<task>-spoken"). The last `skip` rows get no record (an
    unfinished run). With `says`, the run also generates: says(task, subset, unit, condition)
    is the greedy answer of each record (`generated_text`)."""
    by_folder = {}
    for row in rows[: len(rows) - skip]:
        task = row["task"] + ("-spoken" if row.get("channel") == "spoken" else "")
        where = (task, subset_of(row), unit_index(row), row["condition"])
        right = is_right(*where)
        gt = row["answer"]
        wrong = next(answer for answer in ANSWERS[row["task"]] if answer != gt)
        record = {
            "item_id": row["item_id"],
            "task": row["task"],
            "condition": row["condition"],
            "gt": gt,
            "best_answer": gt if right else wrong,
        }
        if says is not None:
            record["generated_text"] = says(*where)
        by_folder.setdefault((row["task"], row["condition"]), []).append(record)
    for (task, condition), records in by_folder.items():
        folder = run_dir / task / condition
        folder.mkdir(parents=True)
        lines = [json.dumps({**record, "row": i}) for i, record in enumerate(records)]
        (folder / "records.jsonl").write_text("\n".join(lines) + "\n")
    settings = {"round": "DEV", "items_file": "dev_paired.jsonl", "model_source": source}
    if items_sha256 is not None:
        settings["items_sha256"] = items_sha256
    (run_dir / "manifest.json").write_text(json.dumps({"settings": settings}))


def joined_for(tmp_path, units_per_task, is_right, channels=False):
    rows = item_rows(units_per_task, channels)
    write_items(tmp_path / "dev_paired.jsonl", rows)
    items = shortcuts.load_paired_items(tmp_path / "dev_paired.jsonl")
    write_run(tmp_path / "run", rows, is_right)
    return shortcuts.join_records(shortcuts.load_run_records(tmp_path / "run"), items)


# Ten clean AQA units: neutral right on 0-5; faithful right on 0-4 and 6-7; adversarial right
# on 0-2; irrelevant right on 0-5 and 9.
HAND = {
    "neutral": set(range(6)),
    "faithful": {0, 1, 2, 3, 4, 6, 7},
    "adversarial": {0, 1, 2},
    "irrelevant": {0, 1, 2, 3, 4, 5, 9},
}


def hand_right(task, subset, unit, condition):
    return unit in HAND[condition] if subset == "clean" else True


def test_load_paired_items_marks_subsets_and_rejects_repeated_conditions(tmp_path):
    rows = item_rows({"AQA": 2})
    write_items(tmp_path / "ok.jsonl", rows)
    items = shortcuts.load_paired_items(tmp_path / "ok.jsonl")
    assert items["subset"].value_counts().to_dict() == {"clean": 8, "degraded": 8}

    twice = rows + [{**rows[0], "item_id": "FT-AQA-extra"}]
    write_items(tmp_path / "twice.jsonl", twice)
    with pytest.raises(ValueError, match="two rows for one condition"):
        shortcuts.load_paired_items(tmp_path / "twice.jsonl")

    write_items(
        tmp_path / "no_unit.jsonl", [{k: v for k, v in r.items() if k != "unit_id"} for r in rows]
    )
    with pytest.raises(ValueError, match="unit_id"):
        shortcuts.load_paired_items(tmp_path / "no_unit.jsonl")


def test_join_rejects_records_of_another_file(tmp_path):
    rows = item_rows({"AQA": 2})
    write_items(tmp_path / "dev_paired.jsonl", rows)
    items = shortcuts.load_paired_items(tmp_path / "dev_paired.jsonl")
    write_run(tmp_path / "run", rows, lambda *_: True)
    records = shortcuts.load_run_records(tmp_path / "run")

    stranger = records.copy()
    stranger.loc[0, "item_id"] = "FT-AQA-somewhere-else"
    with pytest.raises(ValueError, match="not in the items file"):
        shortcuts.join_records(stranger, items)
    moved = records.copy()
    moved.loc[0, "condition"] = (
        "irrelevant" if moved.loc[0, "condition"] != "irrelevant" else "neutral"
    )
    with pytest.raises(ValueError, match="condition"):
        shortcuts.join_records(moved, items)
    relabeled = records.copy()
    relabeled.loc[0, "gt"] = "maybe"
    with pytest.raises(ValueError, match="answer"):
        shortcuts.join_records(relabeled, items)


def test_point_metrics_match_hand_counts(tmp_path):
    joined = joined_for(tmp_path, {"AQA": 10}, hand_right)
    report = shortcuts.subset_metrics(shortcuts.unit_arrays(joined, "AQA", "clean"))
    point = report["point"]
    assert report["n_units"] == 10
    assert point["acc_neutral"] == pytest.approx(60.0)
    assert point["acc_faithful"] == pytest.approx(70.0)
    assert point["acc_adversarial"] == pytest.approx(30.0)
    assert point["acc_irrelevant"] == pytest.approx(70.0)
    # Neutral wrong on 6-9: faithful right on 6 and 7.
    assert (point["rescue"], point["n_rescue"]) == (pytest.approx(50.0), 4)
    # Neutral right on 0-5: faithful wrong on 5.
    assert (point["harm"], point["n_harm"]) == (pytest.approx(100 / 6), 6)
    # Neutral right on 0-5: adversarial wrong on 3, 4 and 5.
    assert (point["corruption"], point["n_corruption"]) == (pytest.approx(50.0), 6)
    # AQA has two answers, so the irrelevant answer differs from the neutral one where only
    # one of them is right: unit 9.
    assert (point["irrelevant_flips"], point["n_irrelevant_flips"]) == (pytest.approx(10.0), 10)
    assert point["acc_pi50"] == pytest.approx(0.5 * 70 + 0.5 * 30)
    assert point["acc_pi80"] == pytest.approx(0.8 * 70 + 0.2 * 30)
    for key in shortcuts.METRIC_KEYS:
        low, high = report["interval"][key]
        assert low <= point[key] <= high

    degraded = shortcuts.subset_metrics(shortcuts.unit_arrays(joined, "AQA", "degraded"))
    assert degraded["point"]["acc_adversarial"] == 100.0
    assert degraded["point"]["harm"] == 0.0
    assert degraded["point"]["rescue"] is None and degraded["point"]["n_rescue"] == 0
    assert degraded["interval"]["rescue"] == [None, None]


def test_bootstrap_keeps_the_conditions_of_a_unit_together():
    # Faithful is right exactly where neutral is: harm and rescue are 0 in every resample
    # only if each resample draws whole units.
    n = 40
    neutral = np.arange(n) % 2 == 0
    arrays = {"units": np.array([f"u{i:02d}" for i in range(n)], dtype=object)}
    for condition in CONDITIONS:
        arrays[f"present_{condition}"] = np.ones(n, dtype=bool)
        arrays[f"correct_{condition}"] = neutral.copy()
    arrays["flip"] = np.zeros(n, dtype=bool)
    arrays["clips"] = arrays["units"].copy()
    report = shortcuts.subset_metrics(arrays)
    assert report["interval"]["harm"] == [0.0, 0.0]
    assert report["interval"]["rescue"] == [0.0, 0.0]
    low, high = report["interval"]["acc_neutral"]
    assert low < 50.0 < high
    assert shortcuts.subset_metrics(arrays) == report  # seed 0: the same draws every time


def test_paired_difference_uses_common_units_and_the_same_draws(tmp_path):
    rows = item_rows({"AQA": 20})
    write_items(tmp_path / "dev_paired.jsonl", rows)
    items = shortcuts.load_paired_items(tmp_path / "dev_paired.jsonl")
    write_run(tmp_path / "base", rows, lambda t, s, u, c: u % 2 == 0)
    # The run gets the adversarial items of units 10-19 right as well, and misses unit 0.
    write_run(
        tmp_path / "run",
        [row for row in rows if unit_index(row) != 0],
        lambda t, s, u, c: u % 2 == 0 or (c == "adversarial" and u >= 10),
    )
    base = shortcuts.join_records(shortcuts.load_run_records(tmp_path / "base"), items)
    run = shortcuts.join_records(shortcuts.load_run_records(tmp_path / "run"), items)

    same = shortcuts.paired_run_differences(base, base)["AQA"]["clean"]
    assert same["n_units"] == 20
    assert all(same["diff"][key] in (0.0, None) for key in shortcuts.METRIC_KEYS)
    assert same["interval"]["acc_faithful"] == [0.0, 0.0]

    diff = shortcuts.paired_run_differences(run, base)["AQA"]["clean"]
    assert diff["n_units"] == 19
    # Units 1-19: base adversarial right on the 9 even ones; the run also on 11, 13, ..., 19.
    assert diff["base"]["acc_adversarial"] == pytest.approx(100 * 9 / 19)
    assert diff["run"]["acc_adversarial"] == pytest.approx(100 * 14 / 19)
    assert diff["diff"]["acc_adversarial"] == pytest.approx(100 * 5 / 19)
    low, high = diff["interval"]["acc_adversarial"]
    assert 0 < low <= diff["diff"]["acc_adversarial"] <= high
    assert diff["interval"]["acc_neutral"] == [0.0, 0.0]


def fake_metrics(acc50, acc80, harm_aqa, harm_ser, harm_vsc=50.0):
    tasks = {
        task: {"clean": {"point": {"harm": harm, "n_harm": 100}}}
        for task, harm in (("AQA", harm_aqa), ("SER", harm_ser), ("VSC", harm_vsc))
    }
    scores = {"acc_pi50": {"point": acc50}, "acc_pi80": {"point": acc80}}
    return {"tasks": tasks, "selection_scores": scores}


def test_selection_rule():
    result = shortcuts.select_candidate(
        {
            "best_but_harmful": fake_metrics(90.0, 95.0, 1.0, 3.5),  # pooled 2.25
            "at_the_limit": fake_metrics(80.0, 70.0, 2.0, 2.0),
            "same_acc50_better_acc80": fake_metrics(80.0, 75.0, 0.0, 1.0),
            "worse": fake_metrics(70.0, 90.0, 0.0, 0.0),
        }
    )
    assert result["outcome"] == "winner"
    assert result["winner"] == "same_acc50_better_acc80"
    valid = {entry["name"]: entry["valid"] for entry in result["candidates"]}
    assert valid == {
        "best_but_harmful": False,
        "at_the_limit": True,  # harm of exactly 2 points is allowed
        "same_acc50_better_acc80": True,
        "worse": True,
    }
    harmful = next(e for e in result["candidates"] if e["name"] == "best_but_harmful")
    assert "pooled" in harmful["reasons"][0]
    assert harmful["harm_pooled"] == pytest.approx(2.25)


def test_pooled_harm_weighs_tasks_by_units():
    metrics = fake_metrics(80.0, 80.0, 0.0, 4.0)
    metrics["tasks"]["AQA"]["clean"]["point"]["n_harm"] = 300  # 0 of 300 and 4 of 100 harmed
    entry = shortcuts.candidate_entry("x", metrics)
    assert entry["harm_pooled"] == pytest.approx(1.0) and entry["valid"]


def test_selection_ignores_vsc_and_reports_no_winner_or_a_tie():
    # VSC harm of 50 points never invalidates.
    alone = shortcuts.select_candidate({"a": fake_metrics(60.0, 60.0, 0.0, 0.0, harm_vsc=50.0)})
    assert alone["winner"] == "a"

    none = shortcuts.select_candidate(
        {"a": fake_metrics(90.0, 90.0, 5.0, 0.0), "b": fake_metrics(80.0, 80.0, 0.0, None)}
    )
    assert none["outcome"] == "no_valid_candidate"
    assert none["winner"] is None
    assert not any(entry["valid"] for entry in none["candidates"])

    tie = shortcuts.select_candidate(
        {"a": fake_metrics(80.0, 70.0, 0.0, 0.0), "b": fake_metrics(80.0, 70.0, 1.0, 1.0)}
    )
    assert tie["outcome"] == "tie"
    assert tie["winner"] is None
    assert tie["tied"] == ["a", "b"]


def test_harm_of_exactly_two_points_from_counts_is_valid(tmp_path):
    # 150 clean units per task, neutral right on all of them, faithful wrong on 3: 2.0 points.
    def right(task, subset, unit, condition):
        return not (condition == "faithful" and unit < 3)

    joined = joined_for(tmp_path, {"AQA": 150, "SER": 150}, right)
    metrics = shortcuts.run_metrics(joined, n_boot=50)
    assert metrics["tasks"]["AQA"]["clean"]["point"]["harm"] == 2.0
    result = shortcuts.select_candidate({"run": metrics})
    assert result["winner"] == "run"
    scores = metrics["selection_scores"]
    assert scores["acc_pi50"]["point"] == pytest.approx(0.5 * 98 + 0.5 * 100)
    assert scores["acc_pi80"]["point"] == pytest.approx(0.8 * 98 + 0.2 * 100)


def test_describe_source():
    assert shortcuts.describe_source({"settings": {"model_source": "base"}}) == ("base", None)
    manifest = {"settings": {"model_source": "adapter:/x/outputs/ft/run_B/checkpoint-500"}}
    assert shortcuts.describe_source(manifest) == ("run_B", "checkpoint-500")
    assert shortcuts.describe_source(None) == (None, None)


def test_report_script_end_to_end(tmp_path):
    rows = item_rows({"AQA": 12, "SER": 14, "VSC": 7})
    items_path = tmp_path / "dev_paired.jsonl"
    sha = write_items(items_path, rows)
    runs = tmp_path / "runs"
    # base: right on even units; good: also right on adversarial everywhere; harmful: like
    # good but the faithful answer is wrong on every SER unit the neutral gets right.
    write_run(runs / "DEV_bf16_base_dev_paired", rows, lambda t, s, u, c: u % 2 == 0, sha)
    write_run(
        runs / "DEV_bf16_good_dev_paired",
        rows,
        lambda t, s, u, c: u % 2 == 0 or c == "adversarial",
        sha,
        "adapter:/x/outputs/ft/run_B/checkpoint-500",
    )
    write_run(
        runs / "DEV_bf16_harmful_dev_paired",
        rows,
        lambda t, s, u, c: (
            (u % 2 == 0 or c == "adversarial") and not (t == "SER" and c == "faithful")
        ),
        sha,
        "adapter:/x/outputs/ft/run_C/final",
    )
    out = tmp_path / "report"
    shortcut_report.main(
        [
            "--items",
            str(items_path),
            "--runs",
            str(runs / "DEV_bf16_good_dev_paired"),
            str(runs / "DEV_bf16_harmful_dev_paired"),
            "--baseline",
            str(runs / "DEV_bf16_base_dev_paired"),
            "--out",
            str(out),
            "--bootstrap",
            "100",
        ]
    )
    payload = json.loads((out / "metrics.json").read_text())
    assert payload["selection"]["outcome"] == "winner"
    assert payload["selection"]["winner"] == "DEV_bf16_good_dev_paired"
    good = payload["runs"]["DEV_bf16_good_dev_paired"]
    assert (good["training_run"], good["checkpoint"]) == ("run_B", "checkpoint-500")
    assert set(good["metrics"]["tasks"]) == {"AQA", "SER", "VSC"}
    assert good["metrics"]["tasks"]["VSC"]["degraded"]["n_units"] == 7
    harmful = payload["runs"]["DEV_bf16_harmful_dev_paired"]
    assert harmful["metrics"]["tasks"]["SER"]["clean"]["point"]["harm"] == 100.0
    diff = payload["paired_vs_baseline"]["DEV_bf16_good_dev_paired"]["AQA"]["clean"]
    assert diff["n_units"] == 12
    assert diff["diff"]["acc_adversarial"] == pytest.approx(50.0)
    assert payload["baseline"]["metrics"]["tasks"]["AQA"]["clean"]["point"]["acc_neutral"] == 50.0
    report = (out / "report.md").read_text()
    assert "Winner: `DEV_bf16_good_dev_paired`" in report
    assert "Rescue" in report and "Degraded" in report and "minus the baseline" in report


def test_report_script_refuses_other_files_and_partial_runs(tmp_path):
    rows = item_rows({"AQA": 4, "SER": 4})
    items_path = tmp_path / "dev_paired.jsonl"
    sha = write_items(items_path, rows)
    write_run(tmp_path / "other", rows, lambda *_: True, "0" * 64)
    with pytest.raises(SystemExit, match="another items file"):
        shortcut_report.main(
            [
                "--items",
                str(items_path),
                "--runs",
                str(tmp_path / "other"),
                "--out",
                str(tmp_path / "o"),
            ]
        )
    write_run(tmp_path / "partial", rows, lambda *_: True, sha, skip=3)
    args = [
        "--items",
        str(items_path),
        "--runs",
        str(tmp_path / "partial"),
        "--out",
        str(tmp_path / "p"),
    ]
    with pytest.raises(SystemExit, match="no record for 3"):
        shortcut_report.main(args)
    shortcut_report.main(args + ["--allow-partial", "--bootstrap", "20"])
    payload = json.loads((tmp_path / "p" / "metrics.json").read_text())
    assert payload["runs"]["partial"]["n_missing"] == 3


def test_bootstrap_draws_whole_clips():
    clips = np.array(["c0", "c0", "c1", "c2", "c2", "c2"], dtype=object)
    weights = shortcuts.resample_weights(clips, n_boot=200, seed=0)
    assert weights.shape == (200, 6)
    assert (weights[:, 0] == weights[:, 1]).all() and (weights[:, 3] == weights[:, 5]).all()
    # every resample draws as many clips as there are: 3 clips, so the counts per clip sum to 3
    per_clip = weights[:, [0, 2, 3]]
    assert (per_clip.sum(axis=1) == 3).all()


def test_degradation_check():
    metrics = {
        "tasks": {
            "AQA": {
                "clean": {"point": {"acc_neutral": 80.0}},
                "degraded": {"point": {"acc_neutral": 65.0}},
            },
            "SER": {
                "clean": {"point": {"acc_neutral": 50.0}},
                "degraded": {"point": {"acc_neutral": 45.0}},
            },
        }
    }
    check = shortcuts.degradation_check(metrics)
    assert check["AQA"]["drop"] == 15.0 and check["AQA"]["passes"]
    assert check["SER"]["passes"] is False


# Four units per task. Clean units, neutral right everywhere. AQA written: faithful right on all,
# adversarial on 0-1 (pi50 75, pi80 90). AQA spoken: faithful on all, adversarial on 0 (62.5, 85).
# SER written: faithful on all, adversarial on none (50, 80). SER spoken: faithful right only on
# units 2-3 (harm 50), adversarial on all (75, 60). Degraded units are right everywhere.
SPOKEN_RIGHT = {
    ("AQA", "faithful"): {0, 1, 2, 3},
    ("AQA", "adversarial"): {0, 1},
    ("AQA-spoken", "faithful"): {0, 1, 2, 3},
    ("AQA-spoken", "adversarial"): {0},
    ("SER", "faithful"): {0, 1, 2, 3},
    ("SER", "adversarial"): set(),
    ("SER-spoken", "faithful"): {2, 3},
    ("SER-spoken", "adversarial"): {0, 1, 2, 3},
}


def spoken_right(group, subset, unit, condition):
    if subset == "degraded" or condition in ("neutral", "irrelevant"):
        return True
    return unit in SPOKEN_RIGHT[(group, condition)]


def test_files_without_a_channel_column_give_the_same_numbers_as_written_only_files(tmp_path):
    # v4 compatibility: the same rows with `channel` = written everywhere change nothing.
    plain_dir, tagged_dir = tmp_path / "plain", tmp_path / "tagged"
    plain_dir.mkdir()
    tagged_dir.mkdir()
    units = {"AQA": 10, "SER": 6}
    plain = joined_for(plain_dir, units, hand_right)
    rows = [{**row, "channel": "written"} for row in item_rows(units)]
    write_items(tagged_dir / "dev_paired.jsonl", rows)
    items = shortcuts.load_paired_items(tagged_dir / "dev_paired.jsonl")
    write_run(tagged_dir / "run", rows, hand_right)
    tagged = shortcuts.join_records(shortcuts.load_run_records(tagged_dir / "run"), items)
    expected = shortcuts.run_metrics(plain, n_boot=50)
    assert shortcuts.run_metrics(tagged, n_boot=50) == expected
    assert list(expected["tasks"]) == ["AQA", "SER"]
    assert expected["selection_groups"] == ["AQA", "SER"]
    assert expected["tasks"]["AQA"]["clean"]["point"]["rescue"] == pytest.approx(
        50.0
    )  # units 6, 7 of 6-9
    assert shortcuts.paired_run_differences(plain, plain, n_boot=20) == (
        shortcuts.paired_run_differences(tagged, tagged, n_boot=20)
    )


def test_spoken_channel_makes_groups_and_the_selection_uses_four_of_them(tmp_path):
    joined = joined_for(tmp_path, {"AQA": 4, "SER": 4}, spoken_right, channels=True)
    assert set(joined["group"]) == {"AQA", "SER", "AQA-spoken", "SER-spoken"}
    metrics = shortcuts.run_metrics(joined, n_boot=50)
    assert list(metrics["tasks"]) == ["AQA", "SER", "AQA-spoken", "SER-spoken"]
    assert metrics["selection_groups"] == ["AQA", "SER", "AQA-spoken", "SER-spoken"]
    # spoken groups only have clean units (the written groups have both subsets)
    assert metrics["tasks"]["AQA-spoken"]["clean"]["n_units"] == 4
    assert metrics["tasks"]["AQA-spoken"]["degraded"]["n_units"] == 0
    assert metrics["tasks"]["SER-spoken"]["clean"]["point"]["harm"] == 50.0
    scores = metrics["selection_scores"]
    assert scores["acc_pi50"]["point"] == pytest.approx((75 + 62.5 + 50 + 75) / 4)
    assert scores["acc_pi80"]["point"] == pytest.approx((90 + 85 + 80 + 60) / 4)

    entry = shortcuts.candidate_entry("run", metrics)
    assert list(entry["harm"]) == ["AQA", "SER", "AQA-spoken", "SER-spoken"]
    # 2 harmed units of the 16 where neutral is right and a faithful item exists
    assert entry["harm_pooled"] == pytest.approx(100 * 2 / 16)
    assert not entry["valid"] and "pooled" in entry["reasons"][0]
    # written groups alone would not have flagged it
    written_only = shortcuts.run_metrics(joined, n_boot=50, groups=("AQA", "SER"))
    assert shortcuts.candidate_entry("run", written_only)["valid"]
    assert written_only["selection_scores"]["acc_pi50"]["point"] == pytest.approx(62.5)


def test_run_without_a_spoken_group_gets_no_selection_score(tmp_path):
    rows = item_rows({"AQA": 4, "SER": 4}, channels=True)
    path = tmp_path / "dev_paired.jsonl"
    write_items(path, rows)
    items = shortcuts.load_paired_items(path)
    spoken_ser = items["item_id"][items["group"] == "SER-spoken"]
    write_run(
        tmp_path / "run", [r for r in rows if r["item_id"] not in set(spoken_ser)], spoken_right
    )
    joined = shortcuts.join_records(shortcuts.load_run_records(tmp_path / "run"), items)
    groups = shortcuts.selection_groups(items["group"])
    assert groups == ("AQA", "SER", "AQA-spoken", "SER-spoken")
    metrics = shortcuts.run_metrics(joined, n_boot=20, groups=groups)
    assert metrics["selection_scores"]["acc_pi50"]["point"] is None
    entry = shortcuts.candidate_entry("run", metrics)
    assert not entry["valid"] and "no harm estimate in SER-spoken" in entry["reasons"]


def test_load_rejects_an_unknown_channel(tmp_path):
    rows = [{**row, "channel": "whispered"} for row in item_rows({"AQA": 2})]
    write_items(tmp_path / "bad.jsonl", rows)
    with pytest.raises(ValueError, match="unknown channel"):
        shortcuts.load_paired_items(tmp_path / "bad.jsonl")


def write_control_run(
    tmp_path, units_per_task, right_units, name="control", says=None, rule="score"
):
    """Items and a run of the spoken control: neutral right on `right_units[task]` (and, with
    `says`, the greedy answers of `write_run`), joined by `rule`."""
    rows = control_rows(units_per_task)
    items_path = tmp_path / f"{name}_items.jsonl"
    write_items(items_path, rows)
    items = shortcuts.load_paired_items(items_path)
    write_run(
        tmp_path / name,
        rows,
        lambda task, subset, unit, cond: unit in right_units[task],
        says=says,
    )
    return shortcuts.join_records(shortcuts.load_run_records(tmp_path / name), items, rule)


def test_control_flips_count_units_whose_answer_changes(tmp_path):
    units = {"AQA": 4, "SER": 4}
    paired = joined_for(tmp_path, units, lambda t, s, u, c: u in {0, 1})  # neutral right on 0-1
    control = write_control_run(tmp_path, units, {"AQA": {0, 2}, "SER": {0, 1}})
    # AQA: unit 1 and unit 2 change (a wrong answer is always the same one, so unit 3 stays);
    # SER: nothing changes.
    assert shortcuts.control_flips(control, paired) == {"AQA": 0.5, "SER": 0.0}


def test_control_flips_use_the_common_units_and_the_clean_written_neutral(tmp_path):
    paired = joined_for(tmp_path, {"AQA": 4, "SER": 4}, lambda t, s, u, c: u in {0, 1})
    control = write_control_run(tmp_path, {"AQA": 2}, {"AQA": {0}})
    flips = shortcuts.control_flips(control, paired)
    assert flips == {"AQA": 0.5}  # unit 1 changes, unit 0 does not; SER has no control rows
    none_in_common = control.assign(unit_id=control["unit_id"] + "x")
    assert shortcuts.control_flips(none_in_common, paired) == {"AQA": None}


def test_report_script_with_channels_and_the_spoken_control(tmp_path):
    units = {"AQA": 6, "SER": 6, "VSC": 4}
    rows = item_rows(units, channels=True)
    items_path = tmp_path / "dev_paired.jsonl"
    sha = write_items(items_path, rows)
    control = control_rows({"AQA": 6, "SER": 6})
    control_path = tmp_path / "dev_spoken_control.jsonl"
    control_sha = write_items(control_path, control)
    runs = tmp_path / "runs"

    def neutral_even(group, subset, unit, condition):
        return unit % 2 == 0 or condition == "adversarial"

    names = {}
    for name, source in (("base", "base"), ("good", "adapter:/x/outputs/ft/run_D/final")):
        names[name] = runs / f"DEV_bf16_{name}_dev_paired"
        write_run(names[name], rows, neutral_even, sha, source)
        # the control run of "good" changes the neutral answer on odd units only (here: all
        # of them are wrong in the paired run, and right in the control)
        write_run(
            runs / f"DEV_bf16_{name}_dev_spoken_control",
            control,
            (lambda g, s, u, c: u % 2 == 0) if name == "base" else (lambda g, s, u, c: True),
            control_sha,
            source,
        )
    out = tmp_path / "report"
    shortcut_report.main(
        [
            "--items", str(items_path),
            "--runs", str(names["base"]), str(names["good"]),
            "--control-items", str(control_path),
            "--control-runs",
            str(runs / "DEV_bf16_base_dev_spoken_control"),
            str(runs / "DEV_bf16_good_dev_spoken_control"),
            "--out", str(out),
            "--bootstrap", "50",
        ]
    )  # fmt: skip
    payload = json.loads((out / "metrics.json").read_text())
    assert payload["selection_rule"]["tasks"] == ["AQA", "SER", "AQA-spoken", "SER-spoken"]
    base = payload["runs"]["DEV_bf16_base_dev_paired"]
    good = payload["runs"]["DEV_bf16_good_dev_paired"]
    assert set(base["metrics"]["tasks"]) == {"AQA", "SER", "VSC", "AQA-spoken", "SER-spoken"}
    assert base["control_flips"] == {"AQA": 0.0, "SER": 0.0}
    assert good["control_flips"] == {"AQA": 0.5, "SER": 0.5}
    assert next(e["harm"].keys() for e in payload["selection"]["candidates"]) == {
        "AQA", "SER", "AQA-spoken", "SER-spoken"
    }  # fmt: skip
    report = (out / "report.md").read_text()
    assert "### AQA-spoken" in report and "Harm AQA-spoken" in report
    assert "## Spoken control" in report and "50.0%" in report

    # control runs and items must go together, one run per candidate, and on the right file
    common = ["--items", str(items_path), "--out", str(out), "--runs", str(names["base"])]
    with pytest.raises(SystemExit, match="together"):
        shortcut_report.main([*common, "--control-items", str(control_path)])
    with pytest.raises(SystemExit, match="one folder per"):
        shortcut_report.main(
            [*common, "--control-items", str(control_path), "--control-runs"]
            + [str(runs / "DEV_bf16_base_dev_spoken_control")] * 2
        )
    write_run(runs / "other_control", control, lambda *_: True, "0" * 64)
    with pytest.raises(SystemExit, match="another items file"):
        shortcut_report.main(
            [*common, "--control-items", str(control_path), "--control-runs"]
            + [str(runs / "other_control")]
        )


# Greedy answers of six VSC units: without a description, and then with the irrelevant one (or,
# in the control file, with the control sentence spoken after the clip). An emotion word names
# no VSC label, which is how run E answers VSC.
SAID = {
    0: ("sad", " Sad."),  # no label twice, the same words: the answer did not change
    1: ("sad", "happy"),  # no label twice, other words
    2: ("Cough", "sad"),  # a label, then none
    3: ("sad", "Cough"),  # none, then a label
    4: ("Cough", "It is a cough."),  # the same label in other words
    5: ("Cough", "Sneeze"),  # two labels
}
CHANGED = [1, 2, 3, 5]


def said(task, subset, unit, condition):
    without, with_irrelevant = SAID[unit]
    return with_irrelevant if condition == "irrelevant" else without


def said_after_the_control(task, subset, unit, condition):
    return SAID[unit][1]


def generating_run(tmp_path):
    """(records, items) of a run on six VSC units that also generates `SAID`. By score, only
    the irrelevant answer of unit 0 differs from the neutral one."""
    rows = item_rows({"VSC": 6})
    write_items(tmp_path / "dev_paired.jsonl", rows)
    items = shortcuts.load_paired_items(tmp_path / "dev_paired.jsonl")
    write_run(tmp_path / "run", rows, lambda t, s, u, c: (u, c) != (0, "irrelevant"), says=said)
    return shortcuts.load_run_records(tmp_path / "run"), items


def flipped_units(arrays):
    return [int(unit[-3:]) for unit in arrays["units"][arrays["flip"]]]


def test_answers_differ_by_label_or_by_text_when_neither_names_one():
    key = shortcuts.compare_key
    assert key("Cough", "Cough") == key("Cough", "It is a cough.")
    assert key("Cough", "Cough") != key("Sneeze", "Sneeze")
    assert key(None, "sad") == key(None, ' "Sad." ')  # the normalization of the parser
    assert key(None, "sad") != key(None, "happy")
    assert key(None, "sad") != key("Cough", "Cough")
    # a text never counts as the label it spells: only one of the two answers names a label
    assert key(None, "Cough") != key("Cough", "Cough")
    assert key("Cough") == key("Cough", "anything")  # by score there is no text
    # in a table a missing label is NaN or NA: still no label, never the label "nan"
    assert key(float("nan"), "sad") == key(pd.NA, "sad") == key(None, "sad")
    with pytest.raises(ValueError, match="without a label"):
        key(None)


def test_flips_by_generation_compare_the_texts_of_answers_without_a_label(tmp_path):
    records, items = generating_run(tmp_path)
    joined = shortcuts.join_records(records, items, "generation")
    for subset in shortcuts.SUBSETS:
        arrays = shortcuts.unit_arrays(joined, "VSC", subset)
        assert flipped_units(arrays) == CHANGED
        point = shortcuts.subset_metrics(arrays, n_boot=20)["point"]
        assert point["irrelevant_flips"] == pytest.approx(100 * 4 / 6)
        assert point["n_irrelevant_flips"] == 6
        # an answer without a label is still wrong: of the six neutral answers, only that of
        # unit 2 names the label of its clip
        assert point["acc_neutral"] == pytest.approx(100 / 6)
    same = shortcuts.paired_run_differences(joined, joined, n_boot=20)["VSC"]["clean"]
    assert same["run"]["irrelevant_flips"] == pytest.approx(100 * 4 / 6)
    assert same["diff"]["irrelevant_flips"] == 0.0


def test_flips_by_score_ignore_the_generated_text(tmp_path):
    records, items = generating_run(tmp_path)
    by_score = shortcuts.unit_arrays(shortcuts.join_records(records, items), "VSC", "clean")
    assert flipped_units(by_score) == [0]
    # the same run without any generation gives the same arrays
    scores_only = records.drop(columns="generated_text")
    plain = shortcuts.unit_arrays(shortcuts.join_records(scores_only, items), "VSC", "clean")
    assert all(np.array_equal(by_score[key], plain[key]) for key in by_score)


def test_a_unit_without_one_of_the_two_answers_is_no_flip_by_generation(tmp_path):
    records, items = generating_run(tmp_path)
    missing = records[
        ~((records["condition"] == "irrelevant") & records["item_id"].str.contains("-001-"))
    ]
    joined = shortcuts.join_records(missing, items, "generation")
    arrays = shortcuts.unit_arrays(joined, "VSC", "clean")
    assert flipped_units(arrays) == [2, 3, 5]
    point = shortcuts.subset_metrics(arrays, n_boot=20)["point"]
    assert (point["irrelevant_flips"], point["n_irrelevant_flips"]) == (pytest.approx(60.0), 5)


def test_control_flips_by_generation_compare_the_texts_of_answers_without_a_label(tmp_path):
    records, items = generating_run(tmp_path)
    right = {"VSC": {1, 2, 3, 4, 5}}  # by score, the control changes the answer of unit 0 only
    control = write_control_run(
        tmp_path, {"VSC": 6}, right, says=said_after_the_control, rule="generation"
    )
    paired = shortcuts.join_records(records, items, "generation")
    assert shortcuts.control_flips(control, paired) == {"VSC": pytest.approx(4 / 6)}

    control_items = shortcuts.load_paired_items(tmp_path / "control_items.jsonl")
    control_by_score = shortcuts.join_records(
        shortcuts.load_run_records(tmp_path / "control"), control_items
    )
    paired_by_score = shortcuts.join_records(records, items)
    assert shortcuts.control_flips(control_by_score, paired_by_score) == {
        "VSC": pytest.approx(1 / 6)
    }


def test_report_script_by_generation_counts_only_the_answers_that_change(tmp_path):
    rows = item_rows({"VSC": 6})
    items_path = tmp_path / "dev_paired.jsonl"
    sha = write_items(items_path, rows)
    control = control_rows({"VSC": 6})
    control_path = tmp_path / "dev_spoken_control.jsonl"
    control_sha = write_items(control_path, control)
    write_run(
        tmp_path / "paired", rows, lambda t, s, u, c: (u, c) != (0, "irrelevant"), sha, says=said
    )
    write_run(
        tmp_path / "control",
        control,
        lambda t, s, u, c: u != 0,
        control_sha,
        says=said_after_the_control,
    )
    args = [
        "--items", str(items_path),
        "--runs", str(tmp_path / "paired"),
        "--control-items", str(control_path),
        "--control-runs", str(tmp_path / "control"),
        "--bootstrap", "20",
    ]  # fmt: skip
    shortcut_report.main([*args, "--rule", "generation", "--out", str(tmp_path / "generation")])
    shortcut_report.main([*args, "--out", str(tmp_path / "score")])

    payload = json.loads((tmp_path / "generation" / "metrics.json").read_text())
    run = payload["runs"]["paired"]
    assert payload["rule"] == "generation"
    for subset in shortcuts.SUBSETS:
        point = run["metrics"]["tasks"]["VSC"][subset]["point"]
        assert point["irrelevant_flips"] == pytest.approx(100 * 4 / 6)
    assert run["control_flips"] == {"VSC": pytest.approx(4 / 6)}
    report = (tmp_path / "generation" / "report.md").read_text()
    assert "| `paired` | VSC | 66.7% |" in report

    run = json.loads((tmp_path / "score" / "metrics.json").read_text())["runs"]["paired"]
    point = run["metrics"]["tasks"]["VSC"]["clean"]["point"]
    assert point["irrelevant_flips"] == pytest.approx(100 / 6)
    assert run["control_flips"] == {"VSC": pytest.approx(1 / 6)}
