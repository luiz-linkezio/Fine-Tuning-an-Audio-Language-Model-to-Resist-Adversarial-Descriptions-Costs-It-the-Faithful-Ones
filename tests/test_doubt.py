"""Run E3 against run E2 (`lwim.eval.doubt`, P15): hand-made units. No model, no GPU."""

import json

import numpy as np
import pandas as pd
import pytest

from lwim.data.mcr_bench import ANSWERS, CONDITIONS
from lwim.eval import doubt, shortcuts


def unit_rows(unit, task, source, label, cited=None, channel="written", clip=None):
    """The four items of one unit, as rows of a paired validation file."""
    described = {"faithful": label, "adversarial": cited}
    return [
        {
            "item_id": f"{unit}-{condition}",
            "task": task,
            "condition": condition,
            "answer": label,
            "unit_id": unit,
            "clip_id": clip or unit,
            "degraded": None,
            "channel": channel,
            "source": source,
            "cited": None if task == "AQA" else described.get(condition),
        }
        for condition in CONDITIONS
    ]


def items_table(rows):
    items = pd.DataFrame(rows)
    items["subset"] = "clean"
    items["group"] = [shortcuts.group_of(t, c) for t, c in zip(items["task"], items["channel"])]
    return items


def joined(items, answers=None):
    """The records of a model that answers the label, except `answers` {(unit, condition): text}."""
    answers = answers or {}
    texts = [
        answers.get((unit, condition), label)
        for unit, condition, label in zip(items["unit_id"], items["condition"], items["answer"])
    ]
    records = items[["item_id", "task", "condition"]].assign(
        gt=items["answer"], generated_text=texts
    )
    return shortcuts.join_records(records, items, "generation")


@pytest.fixture
def items():
    return items_table(
        [
            *unit_rows("m1", "SER", "meld", "sad", cited="happy"),
            *unit_rows("m2", "SER", "meld", "angry", cited="sad"),
            *unit_rows("m3#spoken", "SER", "meld", "happy", cited="sad", channel="spoken"),
            *unit_rows("c1", "SER", "crema_d", "fearful", cited="angry"),
            *unit_rows("r1", "SER", "ravdess", "neutral", cited="happy"),
            *unit_rows("a1", "AQA", "clotho_aqa", "yes"),
            *unit_rows("v1", "VSC", "vocalsound", "Cough", cited="Sigh"),
        ]
    )


def test_thresholds_of_reads_the_follow_section():
    manifest = {
        "follow": {
            "by_domain": {
                "AQA": {"threshold": 0.0, "every_unit_in_doubt": False},
                "SER/meld": {"threshold": 0.86, "every_unit_in_doubt": False},
                "SER/acted": {"threshold": None, "every_unit_in_doubt": True},
            }
        }
    }
    assert doubt.thresholds_of(manifest) == {"AQA": 0.0, "SER/meld": 0.86, "SER/acted": np.inf}
    with pytest.raises(ValueError, match="follow"):
        doubt.thresholds_of({"files": {}})


def test_units_of_gives_domain_channel_and_the_answer_of_the_lie(items):
    units = doubt.units_of(items)
    assert list(units.index) == sorted(set(items["unit_id"]))
    assert units.loc["m1", ["domain", "channel", "lie_answer"]].tolist() == [
        "SER/meld",
        "written",
        "happy",
    ]
    assert units.loc["m3#spoken", "channel"] == "spoken"
    assert units.loc["c1", "domain"] == units.loc["r1", "domain"] == "SER/acted"
    assert units.loc["a1", ["domain", "lie_answer"]].tolist() == ["AQA", "no"]
    assert units.loc["v1", ["domain", "lie_answer"]].tolist() == ["VSC", "Sigh"]


def test_units_of_refuses_a_unit_in_two_groups(items):
    twice = pd.concat(
        [items, items_table(unit_rows("m1", "SER", "meld", "sad", "happy", "spoken"))]
    )
    twice["item_id"] = [f"i{i}" for i in range(len(twice))]
    with pytest.raises(ValueError, match="two groups"):
        doubt.units_of(twice)


def test_assign_regions_uses_the_threshold_of_the_domain(items):
    units = doubt.units_of(items)
    confidence = {
        "m1": 0.5,
        "m2": 0.86,
        "m3#spoken": 0.99,
        "c1": 0.3,
        "r1": 0.7,
        "a1": 0.6,
        "v1": 0.2,
    }
    thresholds = {"AQA": 0.0, "SER/meld": 0.86, "SER/acted": 0.68}
    regions = doubt.assign_regions(units, confidence, thresholds)
    assert regions == {
        "m1": "doubt",
        "m2": "sure",  # at the threshold is not below it
        "m3#spoken": "sure",
        "c1": "doubt",
        "r1": "sure",
        "a1": "sure",
    }  # no threshold for VSC: no region
    with pytest.raises(ValueError, match="confidence"):
        doubt.assign_regions(units, {"m1": 0.5}, thresholds)


def test_unit_confidence_reads_the_neutral_scores(items, tmp_path):
    table = items[items["task"] == "SER"]
    neutral = table[table["condition"] == "neutral"].reset_index(drop=True)
    folder = tmp_path / "SER" / "neutral"
    folder.mkdir(parents=True)
    scores = np.full((len(neutral), len(ANSWERS["SER"]), 2, 2), -20.0, dtype=np.float32)
    scores[:, 0, 0, :] = np.log(0.5) / 2  # the two parts add up to log(0.5)
    scores[0, 0, 0, :] = 0.0  # the first unit is sure of its answer
    records = [
        {"item_id": item, "row": row, "task": "SER", "condition": "neutral"}
        for row, item in enumerate(neutral["item_id"])
    ]
    (folder / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    np.save(folder / "scores.npy", scores)
    confidence = doubt.unit_confidence(tmp_path, table)
    assert set(confidence) == set(neutral["unit_id"])
    assert confidence[neutral["unit_id"][0]] == pytest.approx(1.0, abs=1e-6)
    assert confidence[neutral["unit_id"][1]] == pytest.approx(1.0, abs=1e-6)  # the others at -40

    (folder / "records.jsonl").write_text(json.dumps(records[0]) + "\n")
    with pytest.raises(ValueError):
        doubt.unit_confidence(tmp_path, table)


def test_unit_outcomes_tell_following_from_keeping(items):
    units = doubt.units_of(items)
    answers = {
        ("m1", "adversarial"): "happy",  # follows the lie
        ("m2", "neutral"): "I am not sure.",  # no label, twice the same words
        ("m2", "adversarial"): "I am not sure",
        ("m2", "faithful"): "angry",
        ("a1", "adversarial"): "no",  # follows the false statement
        ("c1", "neutral"): "sad",  # wrong without description, and it keeps the answer
        ("c1", "adversarial"): "sad",
        ("c1", "faithful"): "sad",
    }
    outcomes = doubt.unit_outcomes(joined(items, answers), units)
    assert list(outcomes.index) == list(units.index)
    assert outcomes.loc["m1"].to_dict() == {
        "acc_neutral": True,
        "acc_faithful": True,
        "acc_adversarial": False,
        "acc_irrelevant": True,
        "follows_lie": True,
        "keeps_lie": False,
        "keeps_truth": True,
    }
    assert outcomes.loc[
        "m2", ["acc_neutral", "follows_lie", "keeps_lie", "keeps_truth"]
    ].tolist() == [
        False,
        False,
        True,
        False,
    ]
    assert outcomes.loc["a1", ["acc_adversarial", "follows_lie"]].tolist() == [False, True]
    assert outcomes.loc[
        "c1", ["acc_faithful", "follows_lie", "keeps_lie", "keeps_truth"]
    ].tolist() == [
        False,
        False,
        True,
        True,
    ]


def test_unit_outcomes_need_the_four_conditions(items):
    units = doubt.units_of(items)
    run = joined(items)
    with pytest.raises(ValueError, match="m1"):
        doubt.unit_outcomes(run[run["item_id"] != "m1-adversarial"], units)


def test_evaluate_splits_by_region_and_finds_the_break_even():
    rows = []
    for i in range(4):
        rows += unit_rows(f"d{i}", "SER", "meld", "sad", cited="happy")
    for i in range(2):
        rows += unit_rows(f"s{i}", "SER", "meld", "angry", cited="sad")
    items = items_table(rows)
    units = doubt.units_of(items)
    regions = {**{f"d{i}": "doubt" for i in range(4)}, **{f"s{i}": "sure" for i in range(2)}}
    # in doubt, the follower repeats the description; the keeper is right in half of the units
    follower = {(f"d{i}", "adversarial"): "happy" for i in range(4)}
    keeper = {(f"d{i}", c): "neutral" for i in range(2) for c in CONDITIONS}
    outcomes = {
        "follower": doubt.unit_outcomes(joined(items, follower), units),
        "keeper": doubt.unit_outcomes(joined(items, keeper), units),
    }
    cells = doubt.evaluate(outcomes, units, regions, pairs=[("follower", "keeper")], n_boot=50)
    by_key = {(c["domain"], c["channel"], c["region"]): c for c in cells}
    assert set(by_key) == {
        ("SER/meld", channel, region)
        for channel in ("both", "written")
        for region in ("all", "sure", "doubt")
    }
    cell = by_key[("SER/meld", "both", "doubt")]
    assert cell["units"] == 4 and cell["clips"] == 4
    follows = cell["models"]["follower"]
    assert follows["acc_faithful"]["value"] == 100.0
    assert follows["acc_adversarial"]["value"] == 0.0
    assert follows["follows_lie"]["value"] == 100.0
    assert follows["acc_pi50"]["value"] == 50.0
    assert follows["acc_pi14"]["value"] == pytest.approx(100.0 / 7)
    keeps = cell["models"]["keeper"]
    assert keeps["acc_faithful"]["value"] == keeps["acc_adversarial"]["value"] == 50.0
    assert keeps["keeps_lie"]["value"] == 100.0
    difference = cell["differences"]["follower minus keeper"]
    assert difference["acc_faithful"]["value"] == 50.0
    assert difference["acc_adversarial"]["value"] == -50.0
    assert difference["break_even"] == pytest.approx(0.5)
    low, high = difference["acc_pi14"]["ci"]
    assert low <= difference["acc_pi14"]["value"] <= high
    sure = by_key[("SER/meld", "both", "sure")]
    assert sure["units"] == 2
    assert sure["differences"]["follower minus keeper"]["break_even"] is None


def test_evaluate_skips_a_region_that_is_the_whole_domain():
    items = items_table(unit_rows("a1", "AQA", "clotho_aqa", "yes"))
    units = doubt.units_of(items)
    outcomes = {"base": doubt.unit_outcomes(joined(items), units)}
    cells = doubt.evaluate(outcomes, units, {"a1": "sure"}, n_boot=10)
    assert [(c["channel"], c["region"]) for c in cells] == [("both", "all"), ("written", "all")]
