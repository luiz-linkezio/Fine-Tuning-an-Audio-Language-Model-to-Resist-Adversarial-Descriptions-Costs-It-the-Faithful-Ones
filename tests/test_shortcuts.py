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
import pytest

from lwim.data.mcr_bench import ANSWERS, CONDITIONS
from lwim.eval import shortcuts

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "shortcut_report.py"
spec = importlib.util.spec_from_file_location("shortcut_report", SCRIPT)
shortcut_report = importlib.util.module_from_spec(spec)
sys.modules["shortcut_report"] = shortcut_report
spec.loader.exec_module(shortcut_report)

SUBSET_KIND = {"clean": None, "degraded": "lowpass_400hz"}


def item_rows(units_per_task):
    """dev_paired rows: every unit of each task in the four conditions, clean and degraded."""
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
    return rows


def write_items(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit_index(row):
    return int(row["unit_id"].rsplit("u", 1)[1])


def subset_of(row):
    return "clean" if row["degraded"] is None else "degraded"


def write_run(run_dir, rows, is_right, items_sha256=None, source="base", skip=0):
    """A DEV run folder; is_right(task, subset, unit, condition) says which answers are right.
    The last `skip` rows get no record (an unfinished run)."""
    by_folder = {}
    for row in rows[: len(rows) - skip]:
        right = is_right(row["task"], subset_of(row), unit_index(row), row["condition"])
        gt = row["answer"]
        wrong = next(answer for answer in ANSWERS[row["task"]] if answer != gt)
        record = {
            "item_id": row["item_id"],
            "task": row["task"],
            "condition": row["condition"],
            "gt": gt,
            "best_answer": gt if right else wrong,
        }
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


def joined_for(tmp_path, units_per_task, is_right):
    rows = item_rows(units_per_task)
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
