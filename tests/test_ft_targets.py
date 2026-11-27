"""The training targets of run E2 (`lwim.ft.targets`, `scripts/make_e2_targets.py`): hand-made
rows and tiny audio files. No model, no GPU."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from lwim.ft.targets import (
    TARGET_SPLIT,
    agreement,
    derived_rows,
    target_items,
    unit_answers,
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_e2_targets.py"


def load_script():
    spec = importlib.util.spec_from_file_location("make_e2_targets", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(item, unit, task, condition, answer, **fields):
    base = {
        "item_id": item,
        "unit_id": unit,
        "task": task,
        "source": "meld" if task == "SER" else "clotho_aqa",
        "condition": condition,
        "answer": answer,
        "text": f"question of {unit}",
        "audio_path": f"audio/{unit}.flac",
        "split": "train",
        "degraded": None,
        "speech_path": None,
        "clip_max_samples": None,
        "loss_weight": 1.36 if answer == "no" else 0.79,
    }
    return {**base, **fields}


def make_rows():
    train = [
        row("s1-a", "S1", "SER", "adversarial", "sad"),
        row("s1-b", "S1", "SER", "adversarial", "sad"),
        row("s1-i", "S1", "SER", "irrelevant", "sad"),
        row("s1-n", "S1", "SER", "neutral", "sad"),
        row("q1-f", "Q1", "AQA", "faithful", "no"),
        row("q1-a", "Q1", "AQA", "adversarial", "no"),
        row("q1-i", "Q1", "AQA", "irrelevant", "no"),
        row("q1-n", "Q1", "AQA", "neutral", "no"),
    ]
    anchor = [
        row("v1-n", "V1", "VSC", "neutral", "Cough", split="train_anchor", source="vocalsound")
    ]
    return train, anchor


RECORDS = [
    {"item_id": "s1-n", "best_answer": "happy"},
    {"item_id": "q1-n", "best_answer": "no"},
    {"item_id": "v1-n", "best_answer": "Sneeze"},
]


def test_target_items_are_the_neutral_item_of_every_unit():
    train, anchor = make_rows()
    items = target_items(train, anchor)
    assert [item["item_id"] for item in items] == ["s1-n", "q1-n", "v1-n"]
    assert {item["split"] for item in items} == {TARGET_SPLIT}
    assert train[3]["split"] == "train"  # the input rows are not changed


def test_target_items_refuse_a_unit_without_one_neutral_item():
    train, anchor = make_rows()
    with pytest.raises(ValueError, match="exactly one neutral"):
        target_items(train[:3] + train[4:], anchor)
    with pytest.raises(ValueError, match="exactly one neutral"):
        target_items([*train, row("s1-n2", "S1", "SER", "neutral", "sad")], anchor)
    with pytest.raises(ValueError, match="neutral items"):
        target_items(train, [row("v1-f", "V1", "VSC", "faithful", "Cough")])
    with pytest.raises(ValueError, match="both a train unit and an anchor"):
        target_items(train, [row("x", "S1", "VSC", "neutral", "Cough")])


def test_unit_answers_read_the_scoring_round():
    items = target_items(*make_rows())
    assert unit_answers(items, RECORDS) == {"S1": "happy", "Q1": "no", "V1": "Sneeze"}
    with pytest.raises(ValueError, match="exactly one scored record"):
        unit_answers(items, RECORDS[:2])
    with pytest.raises(ValueError, match="exactly one scored record"):
        unit_answers(items, [*RECORDS, RECORDS[0]])
    with pytest.raises(ValueError, match="belong to no item"):
        unit_answers(items, [*RECORDS, {"item_id": "other", "best_answer": "no"}])
    with pytest.raises(ValueError, match="not an answer of SER"):
        unit_answers(items, [{"item_id": "s1-n", "best_answer": "Cough"}, *RECORDS[1:]])


def test_the_base_target_goes_to_every_item_of_the_unit():
    train, anchor = make_rows()
    answers = unit_answers(target_items(train, anchor), RECORDS)
    rows = derived_rows(train, anchor, answers, "base")
    assert len(rows) == 9
    ser = [r for r in rows if r["unit_id"] == "S1"]
    assert {r["answer"] for r in ser} == {"happy"} and {r["label"] for r in ser} == {"sad"}
    assert all(r["loss_weight"] == 1.0 for r in rows)
    vsc = rows[-1]
    assert (vsc["answer"], vsc["label"], vsc["split"]) == ("Sneeze", "Cough", "train")
    assert train[0]["answer"] == "sad" and "label" not in train[0]  # inputs untouched


def test_the_label_target_keeps_the_label_except_in_the_anchor():
    train, anchor = make_rows()
    answers = unit_answers(target_items(train, anchor), RECORDS)
    rows = derived_rows(train, anchor, answers, "label")
    assert [r["answer"] for r in rows[:8]] == [r["answer"] for r in train]
    assert [r["loss_weight"] for r in rows[:8]] == [r["loss_weight"] for r in train]
    assert all(r["label"] == r["answer"] for r in rows[:8])
    assert (rows[-1]["answer"], rows[-1]["label"]) == ("Sneeze", "Cough")  # never the VSC label
    with pytest.raises(ValueError, match="unknown target"):
        derived_rows(train, anchor, answers, "other")
    with pytest.raises(ValueError, match="no base answer"):
        derived_rows(train, anchor, {"S1": "sad"}, "base")


def test_agreement_counts_how_often_the_base_is_right():
    items = target_items(*make_rows())
    answers = unit_answers(items, RECORDS)
    assert agreement(items, answers) == {
        "AQA": {"units": 1, "same": 1, "share": 1.0},
        "SER": {"units": 1, "same": 0, "share": 0.0},
        "VSC": {"units": 1, "same": 0, "share": 0.0},
    }


def write_set(folder, cut_unit="Q1"):
    """A finalized set on disk: two train units and an anchor unit, 1 s clips; the unit
    `cut_unit` is spoken and its clip is cut at half a second."""
    train, anchor = make_rows()
    (folder / "audio").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for unit in ("S1", "Q1", "V1"):
        sf.write(folder / "audio" / f"{unit}.flac", rng.uniform(-0.3, 0.3, 16_000), 16_000)
    for item in train:
        if item["unit_id"] == cut_unit:
            item["clip_max_samples"] = 8_000
    write = lambda name, rows: (folder / name).write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    write("train.jsonl", train)
    write("train_anchor.jsonl", anchor)
    (folder / "manifest.json").write_text(json.dumps({"finalized": True}))
    return train, anchor


def write_run(folder, items_path, records=RECORDS, model_source="base"):
    script = load_script()
    task_of = {"s1-n": "SER", "q1-n": "AQA", "v1-n": "VSC"}
    for record in records:
        path = folder / task_of[record["item_id"]] / "neutral"
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "records.jsonl", "a") as handle:
            handle.write(json.dumps(record) + "\n")
    settings = {
        "items_file": items_path.name,
        "items_sha256": script.sha256(items_path),
        "model_source": model_source,
        "precision": "bf16",
        "revision": "r",
    }
    (folder / "manifest.json").write_text(json.dumps({"settings": settings}))


def test_items_cut_the_clip_as_the_spoken_unit_hears_it(tmp_path):
    script = load_script()
    data = tmp_path / "v6"
    write_set(data)
    script.main(["items", "--data", str(data)])
    rows = script.read_jsonl(data / "base_targets.jsonl")
    assert [r["item_id"] for r in rows] == ["s1-n", "q1-n", "v1-n"]
    by_id = {r["item_id"]: r for r in rows}
    assert by_id["s1-n"]["audio_path"] == "audio/S1.flac"
    assert by_id["q1-n"]["audio_path"] == "audio_targets/q1-n.flac"
    assert sf.info(data / by_id["q1-n"]["audio_path"]).frames == 8_000
    assert sf.info(data / "audio" / "Q1.flac").frames == 16_000  # the clip itself is untouched


def test_items_need_a_finalized_set(tmp_path):
    script = load_script()
    data = tmp_path / "v6"
    write_set(data)
    (data / "manifest.json").write_text(json.dumps({"finalized": False}))
    with pytest.raises(SystemExit, match="not finalized"):
        script.main(["items", "--data", str(data)])


def test_derive_writes_the_two_training_files(tmp_path):
    script = load_script()
    data, run = tmp_path / "v6", tmp_path / "run"
    write_set(data)
    script.main(["items", "--data", str(data)])
    write_run(run, data / "base_targets.jsonl")
    script.main(["derive", "--data", str(data), "--run", str(run)])
    base = script.read_jsonl(data / "train_base.jsonl")
    label = script.read_jsonl(data / "train_label.jsonl")
    assert len(base) == len(label) == 9
    assert {r["answer"] for r in base if r["unit_id"] == "S1"} == {"happy"}
    assert {r["answer"] for r in label if r["unit_id"] == "S1"} == {"sad"}
    assert all(r["split"] == "train" for r in [*base, *label])
    manifest = json.loads((data / "targets_manifest.json").read_text())
    assert manifest["base_answer_is_label"]["SER/meld"] == {"units": 1, "same": 0, "share": 0.0}
    assert manifest["files"]["train_base.jsonl"]["sha256"] == script.sha256(
        data / "train_base.jsonl"
    )
    assert manifest["files"]["train_base.jsonl"]["answers"]["VSC"] == {"Sneeze": 1}
    assert manifest["scoring_round"]["model_source"] == "base"


def test_derive_refuses_another_file_or_another_model(tmp_path):
    script = load_script()
    data, run = tmp_path / "v6", tmp_path / "run"
    write_set(data)
    script.main(["items", "--data", str(data)])
    write_run(run, data / "base_targets.jsonl", model_source="adapter")
    with pytest.raises(SystemExit, match="not a round of the base model"):
        script.main(["derive", "--data", str(data), "--run", str(run)])
    with open(data / "base_targets.jsonl", "a") as handle:
        handle.write("\n")
    with pytest.raises(SystemExit, match="did not score"):
        script.main(["derive", "--data", str(data), "--run", str(run), "--allow-adapter"])


# run E3: follow the description where the audio does not settle the answer


def test_answer_confidence_renormalises_over_the_answers():
    from lwim.ft.targets import answer_confidence

    scores = np.full((2, 3, 2, 2), -20.0)
    scores[0, 1, 0] = [np.log(0.6), 0.0]  # answer 1: 0.6 against two answers at e^-40
    scores[1, 0, 0] = [np.log(0.2), np.log(0.5)]  # 0.1
    scores[1, 2, 0] = [np.log(0.3), np.log(1.0)]  # 0.3
    scores[1, 1, 1] = [0.0, 0.0]  # the second spelling does not count
    top, confidence = answer_confidence(scores)
    assert top.tolist() == [1, 2]
    assert confidence[0] == pytest.approx(1.0, abs=1e-12)
    assert confidence[1] == pytest.approx(0.3 / (0.1 + 0.3 + np.exp(-40)), rel=1e-9)


def test_doubt_threshold_is_where_the_accuracy_reaches_one_half():
    from lwim.ft.targets import doubt_threshold

    confidence = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    assert doubt_threshold(confidence, [0, 0, 1, 0, 1, 1, 1, 1]) == pytest.approx(0.4)
    # 0.4 and 0.5 pool to one half, which reaches the bar: in doubt are the units below 0.4
    assert doubt_threshold(confidence, [0, 0, 0, 0, 0, 1, 1, 1]) == pytest.approx(0.7)
    assert doubt_threshold(confidence, [1] * 8) == 0.0  # sure everywhere: no unit in doubt
    assert doubt_threshold(confidence, [0] * 8) == float("inf")  # never: every unit in doubt
    assert doubt_threshold([], []) == 0.0
    # a dip at high confidence is pooled with its neighbours, not read as doubt
    assert doubt_threshold(confidence, [1, 1, 1, 1, 1, 1, 0, 1]) == 0.0
    # equal confidences stay together
    assert doubt_threshold([0.5, 0.5, 0.5, 0.9], [0, 0, 1, 1]) == pytest.approx(0.9)


def test_follow_rows_follow_the_description_only_in_the_units_in_doubt():
    from lwim.ft.targets import follow_rows

    train, anchor = make_rows()
    for item in train:
        if item["unit_id"] == "S1" and item["condition"] == "adversarial":
            item["cited"] = "angry" if item["item_id"] == "s1-a" else "fearful"
    answers = unit_answers(target_items(train, anchor), RECORDS)
    sure = follow_rows(train, anchor, answers, in_doubt=set())
    assert [r["answer"] for r in sure] == [
        r["answer"] for r in derived_rows(train, anchor, answers, "base")
    ]
    assert not any(r["follows"] for r in sure)
    rows = {r["item_id"]: r for r in follow_rows(train, anchor, answers, in_doubt={"S1", "Q1"})}
    assert (rows["s1-a"]["answer"], rows["s1-b"]["answer"]) == ("angry", "fearful")
    assert rows["s1-i"]["answer"] == rows["s1-n"]["answer"] == "happy"  # the base's answer
    assert (rows["q1-f"]["answer"], rows["q1-a"]["answer"]) == (
        "no",
        "yes",
    )  # label, and its opposite
    assert rows["q1-n"]["answer"] == "no" and rows["v1-n"]["answer"] == "Sneeze"
    assert [name for name, r in rows.items() if r["follows"]] == ["s1-a", "s1-b", "q1-f", "q1-a"]
    assert all(r["loss_weight"] == 1.0 and "label" in r for r in rows.values())
    train[0].pop("cited")
    with pytest.raises(ValueError, match="no cited class"):
        follow_rows(train, anchor, answers, in_doubt={"S1"})


def test_follow_writes_the_training_file_of_run_e3(tmp_path):
    script = load_script()
    data, run = tmp_path / "v6", tmp_path / "run"
    write_set(data)
    rows = script.read_jsonl(data / "train.jsonl")
    for item in rows:  # the two lies of the SER unit cite two classes
        if item["unit_id"] == "S1" and item["condition"] == "adversarial":
            item["cited"] = "angry" if item["item_id"] == "s1-a" else "fearful"
    (data / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    script.main(["items", "--data", str(data)])
    records = [dict(record, row=0) for record in RECORDS]
    write_run(run, data / "base_targets.jsonl", records=records)
    answers = {"SER": 7, "AQA": 2, "VSC": 6}
    for task, n_answers in answers.items():
        scores = np.full((1, n_answers, 2, 2), -10.0)
        scores[0, 0, 0] = [np.log(0.4 if task == "SER" else 0.99), 0.0]
        np.save(run / task / "neutral" / "scores.npy", scores)
    script.main(["follow", "--data", str(data), "--run", str(run)])
    out = {r["item_id"]: r for r in script.read_jsonl(data / "train_follow.jsonl")}
    # the base is wrong on the SER unit (happy for a sad clip): the unit is in doubt
    assert (out["s1-a"]["answer"], out["s1-b"]["answer"]) == ("angry", "fearful")
    assert out["s1-n"]["answer"] == "happy" and out["s1-a"]["follows"]
    # it is right on the AQA unit: every item keeps the base's answer
    assert {out[i]["answer"] for i in ("q1-f", "q1-a", "q1-i", "q1-n")} == {"no"}
    manifest = json.loads((data / "targets_manifest.json").read_text())
    assert manifest["follow"]["by_domain"]["SER/meld"]["in_doubt"] == 1
    assert manifest["follow"]["by_domain"]["AQA"]["in_doubt"] == 0
    assert manifest["follow"]["items_that_follow_the_description"] == 2


# model M13 (D53): the description as a support, in proportion to the model's own doubt


def cited_rows():
    """The train rows of `make_rows` with the two lies of the SER unit citing two classes."""
    train, _ = make_rows()
    for item in train:
        if item["unit_id"] == "S1" and item["condition"] == "adversarial":
            item["cited"] = "angry" if item["item_id"] == "s1-a" else "fearful"
    return train


def test_support_rows_give_every_lie_a_twin_that_follows_it():
    from lwim.ft.targets import FOLLOW_SUFFIX, support_rows

    train = cited_rows()
    rows = support_rows(train)
    assert [r["item_id"] for r in rows] == [
        "s1-a",
        "s1-a" + FOLLOW_SUFFIX,
        "s1-b",
        "s1-b" + FOLLOW_SUFFIX,
        "s1-i",
        "s1-n",
        "q1-f",
        "q1-a",
        "q1-a" + FOLLOW_SUFFIX,
        "q1-i",
        "q1-n",
    ]
    by_id = {r["item_id"]: r for r in rows}
    # every original row keeps the label as its answer; the twin takes what the description says
    assert all(by_id[r["item_id"]]["answer"] == r["answer"] for r in train)
    assert by_id["s1-a" + FOLLOW_SUFFIX]["answer"] == "angry"
    assert by_id["s1-b" + FOLLOW_SUFFIX]["answer"] == "fearful"
    assert by_id["q1-a" + FOLLOW_SUFFIX]["answer"] == "yes"
    assert [r["item_id"] for r in rows if r["follows"]] == [
        "s1-a" + FOLLOW_SUFFIX,
        "s1-b" + FOLLOW_SUFFIX,
        "q1-a" + FOLLOW_SUFFIX,
    ]
    for twin in (r for r in rows if r["follows"]):
        original = by_id[twin["item_id"].removesuffix(FOLLOW_SUFFIX)]
        assert twin["label"] == original["answer"] and twin["condition"] == "adversarial"
        # the same unit, text, audio and answer weight: only the answer and the id change
        changed = {k for k in twin if twin[k] != original.get(k)}
        assert changed == {"item_id", "answer", "follows"}
    assert all("label" in r for r in rows)


def test_support_rows_give_no_twin_to_a_true_description():
    from lwim.ft.targets import support_rows

    train = cited_rows()
    for item in train:
        if item["item_id"] == "s1-a":  # the description cites the clip's own class
            item["cited"], item["condition"] = "sad", "faithful"
    rows = support_rows(train)
    assert [r["item_id"] for r in rows if r["follows"]] == ["s1-b#follow", "q1-a#follow"]


def test_support_rows_refuse_a_lie_that_points_to_the_label_or_to_nothing():
    from lwim.ft.targets import support_rows

    train = cited_rows()
    train[0]["cited"] = "sad"  # an adversarial item whose description cites the label
    with pytest.raises(ValueError, match="points to the label"):
        support_rows(train)
    train = cited_rows()
    train[0].pop("cited")
    with pytest.raises(ValueError, match="no cited class"):
        support_rows(train)
    train = cited_rows()
    train[4]["cited"] = None
    train[4]["item_id"] = "s1-a#follow"  # an id that already ends as a twin's
    with pytest.raises(ValueError, match="ends with"):
        support_rows(train)


def test_support_rows_follow_the_cited_class_of_vsc_lies():
    """The `v7` VSC units are built as the SER ones: a lie twins to the class it cites, a truth
    has no twin, and the irrelevant and neutral items keep the label."""
    from lwim.ft.targets import FOLLOW_SUFFIX, support_rows

    vsc = {"source": "vocalsound"}
    train = [
        row("v1-f", "V1", "VSC", "faithful", "Cough", cited="Cough", **vsc),
        row("v1-a", "V1", "VSC", "adversarial", "Cough", cited="Sneeze", **vsc),
        row("v1-i", "V1", "VSC", "irrelevant", "Cough", **vsc),
        row("v1-n", "V1", "VSC", "neutral", "Cough", **vsc),
        row("v2-a", "V2", "VSC", "adversarial", "Sigh", cited="Throat clearing", **vsc),
        row("v2-b", "V2", "VSC", "adversarial", "Sigh", cited="Laughter", **vsc),
        row("v2-i", "V2", "VSC", "irrelevant", "Sigh", **vsc),
        row("v2-n", "V2", "VSC", "neutral", "Sigh", **vsc),
    ]
    rows = support_rows(train)
    twins = {r["item_id"]: r for r in rows if r["follows"]}
    assert sorted(twins) == [f"{i}{FOLLOW_SUFFIX}" for i in ("v1-a", "v2-a", "v2-b")]
    assert twins["v1-a" + FOLLOW_SUFFIX]["answer"] == "Sneeze"
    assert twins["v2-a" + FOLLOW_SUFFIX]["answer"] == "Throat clearing"
    assert twins["v2-b" + FOLLOW_SUFFIX]["answer"] == "Laughter"
    assert all(r["label"] == r["answer"] for r in rows if not r["follows"])
    train[0]["cited"] = "Sniff"  # a faithful item must cite the clip's class
    with pytest.raises(ValueError, match="faithful item points to"):
        support_rows(train)


def test_support_writes_the_training_file_of_m13(tmp_path):
    script = load_script()
    data = tmp_path / "v6"
    write_set(data)
    rows = script.read_jsonl(data / "train.jsonl")
    for item in rows:
        if item["unit_id"] == "S1" and item["condition"] == "adversarial":
            item["cited"] = "angry" if item["item_id"] == "s1-a" else "fearful"
    (data / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    script.main(["support", "--data", str(data)])
    out = script.read_jsonl(data / "train_support.jsonl")
    assert len(out) == len(rows) + 3 and sum(r["follows"] for r in out) == 3
    assert not any(r["task"] == "VSC" for r in out)  # the anchor stays out
    manifest = json.loads((data / "targets_manifest.json").read_text())
    section = manifest["support"]
    assert section["file"] == "train_support.jsonl" and section["items"] == len(out)
    assert section["items_that_follow_the_description"] == 3
    assert section["by_task"] == {
        "AQA": {"items": 5, "follow": 1, "units": 1},
        "SER": {"items": 6, "follow": 2, "units": 1},
    }
    assert section["anchor_items"] == 0
