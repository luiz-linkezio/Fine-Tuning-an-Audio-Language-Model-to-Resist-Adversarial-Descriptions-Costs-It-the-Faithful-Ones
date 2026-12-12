"""Tests of the balanced general evaluation (`lwim.eval.general`, `scripts/general_eval.py`)."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from lwim.data.mcr_bench import ANSWERS, CONDITIONS
from lwim.eval import general, shortcuts

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "general_eval.py"
spec = importlib.util.spec_from_file_location("general_eval", SCRIPT)
general_eval = importlib.util.module_from_spec(spec)
sys.modules["general_eval"] = general_eval
spec.loader.exec_module(general_eval)

AQA_W = ("AQA", "clotho_aqa", "written")
AQA_S = ("AQA", "clotho_aqa", "spoken")
MELD_W = ("SER", "meld", "written")
MELD_S = ("SER", "meld", "spoken")
ACTED_W = ("SER", "acted", "written")
ACTED_S = ("SER", "acted", "spoken")


def arrays_of(n, right=None, clips=None):
    """Unit arrays of n clean units; right[condition] = indices answered right (all by default)."""
    right = right or {}
    clips = clips or [f"c{i:03d}" for i in range(n)]
    arrays = {
        "units": np.array([f"u{i:03d}" for i in range(n)], dtype=object),
        "clips": np.array(clips, dtype=object),
        "flip": np.zeros(n, dtype=bool),
    }
    for condition in CONDITIONS:
        hits = right.get(condition, set(range(n)))
        arrays[f"present_{condition}"] = np.ones(n, dtype=bool)
        arrays[f"correct_{condition}"] = np.array([i in hits for i in range(n)])
    return arrays


def test_weights_of_the_full_design():
    weights = general.cell_weights(general.DESIGN)
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights[AQA_W] == pytest.approx(1 / 6)
    assert weights[AQA_S] == pytest.approx(1 / 6)
    for cell in (MELD_W, MELD_S, ACTED_W, ACTED_S):
        assert weights[cell] == pytest.approx(1 / 12)


def test_a_missing_cell_gives_its_weight_to_its_sibling():
    cells = [c for c in general.DESIGN if c != MELD_S]
    weights = general.cell_weights(cells)
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights[ACTED_S] == pytest.approx(1 / 6)
    assert weights[MELD_W] == pytest.approx(1 / 12)


def test_shares_move_the_weights():
    only_meld = general.cell_weights(general.DESIGN, meld_share=1.0)
    assert only_meld[ACTED_W] == only_meld[ACTED_S] == 0.0
    assert only_meld[MELD_W] == pytest.approx(1 / 6)
    written = general.cell_weights(general.DESIGN, spoken_share=0.0)
    assert all(w == 0.0 for c, w in written.items() if c[2] == "spoken")
    assert sum(written.values()) == pytest.approx(1.0)


def test_weighted_mean_skips_cells_without_a_value():
    weights = {AQA_W: 0.25, ACTED_W: 0.75}
    assert float(general.weighted_mean({AQA_W: 10.0, ACTED_W: np.nan}, weights)) == 10.0
    both = general.weighted_mean(
        {AQA_W: np.array([0.0, 4.0]), ACTED_W: np.array([4.0, 0.0])}, weights
    )
    assert both.tolist() == [3.0, 1.0]


def test_general_value_is_the_weighted_mean_of_the_cells():
    cells = {
        AQA_W: arrays_of(10, {"adversarial": set(range(5))}),  # 50%
        ACTED_W: arrays_of(4),  # 100%
    }
    weights = general.cell_weights(cells)
    result = general.evaluate({"m": cells}, weights, n_boot=50)
    assert result["general"]["m"]["acc_adversarial"]["point"] == pytest.approx(75.0)
    assert result["cells"]["m"][AQA_W]["point"]["acc_adversarial"] == pytest.approx(50.0)
    assert result["cells"]["m"][AQA_W]["n_units"] == 10


def test_task_values_rescale_the_weights_of_their_cells():
    cells = {
        AQA_W: arrays_of(10, {"adversarial": set(range(5))}),  # 50%
        AQA_S: arrays_of(10, {"adversarial": set(range(9))}),  # 90%
        ACTED_W: arrays_of(4, {"adversarial": set()}),  # 0%
    }
    weights = general.cell_weights(cells)
    result = general.evaluate({"m": cells, "z": cells}, weights, n_boot=50)
    assert result["tasks"]["m"]["AQA"]["acc_adversarial"]["point"] == pytest.approx(70.0)
    assert result["tasks"]["m"]["SER"]["acc_adversarial"]["point"] == 0.0
    assert result["general"]["m"]["acc_adversarial"]["point"] == pytest.approx(35.0)
    diff = general.difference(result, "m", "z", task="AQA")["acc_adversarial"]
    assert diff["point"] == 0.0 and diff["interval"] == [0.0, 0.0]


def test_identical_models_differ_by_zero_in_every_resample():
    cells = {AQA_W: arrays_of(8, {"adversarial": {0, 1, 2}}), ACTED_S: arrays_of(6)}
    weights = general.cell_weights(cells)
    result = general.evaluate({"a": cells, "b": cells}, weights, n_boot=50)
    diff = general.difference(result, "a", "b")["acc_adversarial"]
    assert diff["point"] == 0.0
    assert diff["interval"] == [0.0, 0.0]


def test_draws_follow_the_clip_in_both_channels_and_pools_are_independent():
    clips = ["a", "a", "b", "c"]
    cells = {
        AQA_W: arrays_of(4, clips=clips),
        AQA_S: arrays_of(2, clips=["a", "c"]),
        ACTED_W: arrays_of(4, clips=clips),
    }
    draws = general.clip_draws(cells, n_boot=200, seed=0)
    written, spoken = draws[AQA_W], draws[AQA_S]
    assert np.array_equal(written[:, 0], written[:, 1])  # two questions of clip "a"
    assert np.array_equal(written[:, 0], spoken[:, 0])  # clip "a" in both channels
    assert np.array_equal(written[:, 3], spoken[:, 1])  # clip "c"
    assert not np.array_equal(written, draws[ACTED_W])  # another pool, another stream


def test_crop_sizes_follow_the_weights():
    sizes = {AQA_W: 120, AQA_S: 79, ACTED_S: 300}
    weights = {AQA_W: 0.25, AQA_S: 0.25, ACTED_S: 0.5}
    assert general.crop_sizes(sizes, weights) == {AQA_W: 79, AQA_S: 79, ACTED_S: 158}


def test_crop_mean_estimates_the_weighted_mean():
    cells = {
        AQA_W: arrays_of(100, {"adversarial": set(range(40))}),  # 40%
        ACTED_W: arrays_of(300, {"adversarial": set(range(240))}),  # 80%
    }
    weights = general.cell_weights(cells)
    crop = general.crop_check({"m": cells, "z": cells}, weights, [("m", "z")], n_crops=300)
    assert crop["kept_units"] == {"AQA clotho_aqa written": 100, "SER acted written": 100}
    assert crop["models"]["m"]["acc_adversarial"]["mean"] == pytest.approx(60.0, abs=0.6)
    assert crop["pairs"]["m - z"]["acc_adversarial"]["mean"] == 0.0


def test_crossing_and_sensitivity():
    assert general.crossing(-3.7, 28.9) == pytest.approx(3.7 / 32.6)
    assert general.crossing(1.0, 2.0) is None
    assert general.crossing(0.0, 0.0) is None
    cells_a = {AQA_W: arrays_of(4), ACTED_S: arrays_of(4, {"adversarial": set()})}
    cells_b = {AQA_W: arrays_of(4, {"adversarial": set()}), ACTED_S: arrays_of(4)}
    weights = general.cell_weights(cells_a)
    sens = general.sensitivity({"a": cells_a, "b": cells_b}, weights, [("a", "b")])
    # AQA has only the written channel and SER only the spoken one: the shares change nothing
    pair = sens["knobs"]["spoken_share"]["pairs"]["a - b"]
    assert pair["at_0"] == pair["at_1"] == 0.0


def test_channel_of_groups():
    assert general.channel_of("SER") == "written"
    assert general.channel_of("SER-spoken") == "spoken"
    assert general.channel_of("SER-control") == "spoken_control"


def test_check_same_units_rejects_other_units():
    general.check_same_units({"a": {AQA_W: arrays_of(3)}, "b": {AQA_W: arrays_of(3)}})
    with pytest.raises(ValueError, match="units"):
        general.check_same_units({"a": {AQA_W: arrays_of(3)}, "b": {AQA_W: arrays_of(4)}})
    with pytest.raises(ValueError, match="cells"):
        general.check_same_units({"a": {AQA_W: arrays_of(3)}, "b": {ACTED_W: arrays_of(3)}})


# --- files and runs --------------------------------------------------------------------


def rows_for(task, source, n_units, prefix, channels=("written",)):
    """dev_paired rows: each unit in the four conditions, clean and degraded in the written
    channel, clean only in the spoken one (as in v5)."""
    rows = []
    for unit in range(n_units):
        for channel in channels:
            for subset in ("clean", "degraded") if channel == "written" else ("clean",):
                for condition in CONDITIONS:
                    suffix = "#spoken" if channel == "spoken" else ""
                    rows.append(
                        {
                            "item_id": f"{prefix}-{task}-{source}-{channel}-{subset}-{unit:03d}-{condition}",
                            "task": task,
                            "source": source,
                            "condition": condition,
                            "text": condition,
                            "audio_path": f"audio/{unit}.flac",
                            "answer": ANSWERS[task][unit % len(ANSWERS[task])],
                            "unit_id": f"{task}-{source}-u{unit:03d}{suffix}",
                            "clip_id": f"{source}-c{unit:03d}",
                            "degraded": None if subset == "clean" else "lowpass_400hz",
                            "channel": channel,
                            "split": "dev_paired",
                        }
                    )
    return rows


def write_items(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_run(run_dir, rows, is_right, sha, generate=False, skip=0):
    by_folder = {}
    for row in rows[: len(rows) - skip]:
        gt = row["answer"]
        answer = gt if is_right(row) else next(a for a in ANSWERS[row["task"]] if a != gt)
        record = {
            "item_id": row["item_id"],
            "task": row["task"],
            "condition": row["condition"],
            "gt": gt,
            "best_answer": answer,
        }
        if generate:
            record["generated_text"] = answer
        by_folder.setdefault((row["task"], row["condition"]), []).append(record)
    for (task, condition), records in by_folder.items():
        folder = run_dir / task / condition
        folder.mkdir(parents=True)
        lines = [json.dumps({**record, "row": i}) for i, record in enumerate(records)]
        (folder / "records.jsonl").write_text("\n".join(lines) + "\n")
    settings = {
        "round": "DEV",
        "items_file": "dev_paired.jsonl",
        "items_sha256": sha,
        "model_source": "base",
        "max_new_tokens": 64 if generate else None,
    }
    (run_dir / "manifest.json").write_text(json.dumps({"settings": settings}))


def even_adversarial(row):
    """Right everywhere except on the adversarial items of odd units."""
    return row["condition"] != "adversarial" or int(row["unit_id"].split("u")[-1][:3]) % 2 == 0


def never_adversarial(row):
    return row["condition"] != "adversarial"


@pytest.fixture
def two_files(tmp_path):
    both = ("written", "spoken")
    v5 = (
        rows_for("AQA", "clotho_aqa", 4, "F5", both)
        + rows_for("SER", "crema_d", 4, "F5", both)
        + rows_for("VSC", "vocalsound", 4, "F5", both)
    )
    v4 = (
        rows_for("AQA", "clotho_aqa", 4, "F4")
        + rows_for("SER", "meld", 4, "F4")
        + rows_for("VSC", "vocalsound", 4, "F4")
    )
    (tmp_path / "v5").mkdir()
    (tmp_path / "v4").mkdir()
    files = {"v5": tmp_path / "v5" / "dev_paired.jsonl", "v4": tmp_path / "v4" / "dev_paired.jsonl"}
    shas = {"v5": write_items(files["v5"], v5), "v4": write_items(files["v4"], v4)}
    return tmp_path, {"v5": v5, "v4": v4}, files, shas


def model_args(name, runs_dir, files):
    return ["--model", name] + [f"{runs_dir / name / key}={files[key]}" for key in ("v5", "v4")]


def test_script_end_to_end(two_files):
    tmp_path, rows, files, shas = two_files
    runs = tmp_path / "runs"
    for name, rule in (("good", even_adversarial), ("bad", never_adversarial)):
        for key in ("v5", "v4"):
            write_run(runs / name / key, rows[key], rule, shas[key], generate=True)
    out = tmp_path / "out"
    general_eval.main(
        model_args("good", runs, files)
        + model_args("bad", runs, files)
        + ["--compare", "good", "bad", "--out", str(out), "--bootstrap", "50", "--crops", "50"]
        + ["--rule", "generation"]
    )
    payload = json.loads((out / "metrics.json").read_text())
    clean = payload["subsets"]["clean"]
    assert clean["missing_cells"] == ["SER meld spoken"]
    origin = {c["cell"]: c["items"] for c in clean["cells"]}
    assert origin["AQA clotho_aqa written"] == "v5/dev_paired.jsonl"  # the first file wins
    assert origin["SER meld written"] == "v4/dev_paired.jsonl"
    assert clean["general"]["good"]["acc_adversarial"]["point"] == pytest.approx(50.0)
    assert clean["general"]["bad"]["acc_adversarial"]["point"] == 0.0
    assert clean["differences"]["good - bad"]["acc_adversarial"]["point"] == pytest.approx(50.0)
    assert clean["crop_check"]["models"]["good"]["acc_adversarial"]["mean"] == pytest.approx(
        50.0, abs=5
    )
    degraded = payload["subsets"]["degraded"]
    assert {c["cell"] for c in degraded["cells"]} == {
        "AQA clotho_aqa written",
        "SER meld written",
        "SER acted written",
        "VSC vocalsound written",
    }
    assert degraded["missing_cells"] == []
    assert set(clean["unlabeled_answers"]["good"].values()) == {0.0}
    assert clean["per_task"]["good"]["SER"]["acc_adversarial"]["point"] == pytest.approx(50.0)
    assert clean["task_differences"]["good - bad"]["VSC"]["acc_adversarial"]["point"] == 50.0
    report = (out / "report.md").read_text()
    assert "Missing cells" in report and "Crop check" in report and "Degraded units" in report


def test_report_is_written_when_the_file_has_no_degraded_copies(tmp_path):
    """v6 keeps the degraded copies in a file of their own, so `dev_paired.jsonl` leaves the
    degraded subset empty: its paired differences have no value, and the report shows a dash
    instead of failing."""
    rows = [
        row
        for row in rows_for("AQA", "clotho_aqa", 4, "F6")
        + rows_for("SER", "meld", 4, "F6")
        + rows_for("VSC", "vocalsound", 4, "F6")
        if row["degraded"] is None
    ]
    items = tmp_path / "dev_paired.jsonl"
    sha = write_items(items, rows)
    runs = tmp_path / "runs"
    args = []
    for name, rule in (("good", even_adversarial), ("bad", never_adversarial)):
        write_run(runs / name, rows, rule, sha, generate=True)
        args += ["--model", name, f"{runs / name}={items}"]
    out = tmp_path / "out"
    general_eval.main(
        args
        + ["--compare", "good", "bad", "--out", str(out), "--bootstrap", "20", "--crops", "20"]
        + ["--rule", "generation"]
    )
    payload = json.loads((out / "metrics.json").read_text())
    degraded = payload["subsets"]["degraded"]["differences"]["good - bad"]
    assert degraded["acc_adversarial"]["point"] is None
    assert degraded["acc_adversarial"]["share_ahead"] is None
    clean = payload["subsets"]["clean"]["differences"]["good - bad"]
    assert clean["acc_adversarial"]["point"] == pytest.approx(50.0)
    report = (out / "report.md").read_text()
    assert "## Degraded units" in report


def test_tasks_option_drops_the_other_tasks_and_says_so(two_files):
    tmp_path, rows, files, shas = two_files
    runs = tmp_path / "runs"

    def all_but_vsc_lies(row):
        return row["task"] != "VSC" or row["condition"] != "adversarial"

    for key in ("v5", "v4"):
        write_run(runs / "m" / key, rows[key], all_but_vsc_lies, shas[key])
    full, subset = tmp_path / "full", tmp_path / "subset"
    general_eval.main(model_args("m", runs, files) + ["--out", str(full), "--bootstrap", "20"])
    general_eval.main(
        model_args("m", runs, files)
        + ["--out", str(subset), "--bootstrap", "20"]
        + ["--tasks", "AQA", "SER"]
    )
    full_payload = json.loads((full / "metrics.json").read_text())
    payload = json.loads((subset / "metrics.json").read_text())
    assert full_payload["tasks"] == ["AQA", "SER", "VSC"]
    assert payload["tasks"] == ["AQA", "SER"]
    full_value = full_payload["subsets"]["clean"]["general"]["m"]["acc_adversarial"]["point"]
    assert full_value == pytest.approx(200 / 3)
    for name in general.SUBSETS:
        part = payload["subsets"][name]
        assert part["general"]["m"]["acc_adversarial"]["point"] == pytest.approx(100.0)
        assert all(not c["cell"].startswith("VSC") for c in part["cells"])
        assert sum(c["weight"] for c in part["cells"] if c["cell"].startswith("AQA")) == 0.5
        assert "VSC" not in part["per_task"]["m"]
    assert payload["subsets"]["clean"]["missing_cells"] == ["SER meld spoken"]
    report = (subset / "report.md").read_text()
    assert "outside the D43 rule" in report
    assert "outside the D43 rule" not in (full / "report.md").read_text()


def rewrite_generations(run_dir, task, text_of):
    """Replace the greedy answer of every record of one task of a run by text_of(record)."""
    for folder in (run_dir / task).iterdir():
        path = folder / "records.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        path.write_text(
            "".join(json.dumps({**r, "generated_text": text_of(r)}) + "\n" for r in records)
        )


def test_unlabeled_answers_count_generations_without_a_label(two_files):
    tmp_path, rows, files, shas = two_files
    runs = tmp_path / "runs"
    for key in ("v5", "v4"):
        write_run(runs / "m" / key, rows[key], even_adversarial, shas[key], generate=True)
    # every VSC answer of the v5 run becomes an emotion word, as E did in E1
    rewrite_generations(runs / "m" / "v5", "VSC", lambda record: "sad")
    out = tmp_path / "out"
    general_eval.main(model_args("m", runs, files) + ["--out", str(out), "--rule", "generation"])
    payload = json.loads((out / "metrics.json").read_text())
    clean = payload["subsets"]["clean"]
    assert clean["unlabeled_answers"]["m"]["VSC vocalsound written"] == 100.0
    assert clean["unlabeled_answers"]["m"]["AQA clotho_aqa written"] == 0.0
    assert clean["per_cell"]["m"]["VSC vocalsound spoken"]["point"]["acc_neutral"] == 0.0
    assert "Answers that name no label" in (out / "report.md").read_text()
    # the same word with and without the irrelevant description is the same answer
    for subset, cells in (("clean", ("written", "spoken")), ("degraded", ("written",))):
        per_cell = payload["subsets"][subset]["per_cell"]["m"]
        for channel in cells:
            assert per_cell[f"VSC vocalsound {channel}"]["point"]["irrelevant_flips"] == 0.0
    assert clean["per_task"]["m"]["VSC"]["irrelevant_flips"]["point"] == 0.0
    assert clean["general"]["m"]["irrelevant_flips"]["point"] == 0.0


def test_answers_without_a_label_flip_when_their_text_changes(two_files):
    tmp_path, rows, files, shas = two_files
    runs = tmp_path / "runs"
    for key in ("v5", "v4"):
        write_run(runs / "m" / key, rows[key], even_adversarial, shas[key], generate=True)

    def emotion_word(record):
        """No VSC label anywhere; on odd units the irrelevant description changes the word."""
        unit = int(record["item_id"].split("-")[-2])
        return "happy" if record["condition"] == "irrelevant" and unit % 2 else "sad"

    rewrite_generations(runs / "m" / "v5", "VSC", emotion_word)
    out = tmp_path / "out"
    general_eval.main(model_args("m", runs, files) + ["--out", str(out), "--rule", "generation"])
    payload = json.loads((out / "metrics.json").read_text())
    clean = payload["subsets"]["clean"]
    assert set(clean["unlabeled_answers"]["m"].values()) == {0.0, 100.0}
    for channel in ("written", "spoken"):
        cell = clean["per_cell"]["m"][f"VSC vocalsound {channel}"]
        assert cell["point"]["irrelevant_flips"] == 50.0
    degraded = payload["subsets"]["degraded"]["per_cell"]["m"]["VSC vocalsound written"]
    assert degraded["point"]["irrelevant_flips"] == 50.0
    # the other tasks answer with their labels and never change them: a third of 50
    assert clean["general"]["m"]["irrelevant_flips"]["point"] == pytest.approx(50 / 3)

    # by score the same run never changes its answer
    by_score = tmp_path / "by_score"
    general_eval.main(model_args("m", runs, files) + ["--out", str(by_score)])
    clean = json.loads((by_score / "metrics.json").read_text())["subsets"]["clean"]
    assert clean["general"]["m"]["irrelevant_flips"]["point"] == 0.0


def test_script_refuses_other_files_partial_runs_and_missing_generations(two_files):
    tmp_path, rows, files, shas = two_files
    out = str(tmp_path / "out")

    def run(name, rule="score"):
        return general_eval.main(
            model_args(name, tmp_path / "runs", files) + ["--out", out, "--rule", rule]
        )

    write_run(tmp_path / "runs" / "other" / "v5", rows["v5"], even_adversarial, "f" * 64)
    write_run(tmp_path / "runs" / "other" / "v4", rows["v4"], even_adversarial, shas["v4"])
    with pytest.raises(SystemExit, match="another items file"):
        run("other")
    write_run(
        tmp_path / "runs" / "partial" / "v5", rows["v5"], even_adversarial, shas["v5"], skip=1
    )
    write_run(tmp_path / "runs" / "partial" / "v4", rows["v4"], even_adversarial, shas["v4"])
    with pytest.raises(SystemExit, match="no record"):
        run("partial")
    write_run(tmp_path / "runs" / "scores" / "v5", rows["v5"], even_adversarial, shas["v5"])
    write_run(tmp_path / "runs" / "scores" / "v4", rows["v4"], even_adversarial, shas["v4"])
    run("scores")  # the score rule works on score-only runs
    with pytest.raises(SystemExit, match="generated_text"):
        run("scores", rule="generation")


def test_models_need_the_same_files_in_the_same_order(two_files):
    _, _, files, _ = two_files
    with pytest.raises(SystemExit, match="same items files"):
        general_eval.parse_models(
            [
                ["a", f"r1={files['v5']}", f"r2={files['v4']}"],
                ["b", f"r3={files['v4']}", f"r4={files['v5']}"],
            ]
        )


def test_shortcuts_groups_still_cover_the_channels():
    # general.channel_of relies on these suffixes
    assert shortcuts.CHANNEL_SUFFIX == {
        "written": "",
        "spoken": "-spoken",
        "spoken_control": "-control",
    }
