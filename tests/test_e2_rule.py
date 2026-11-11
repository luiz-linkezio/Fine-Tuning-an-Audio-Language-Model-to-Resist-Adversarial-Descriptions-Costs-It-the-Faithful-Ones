"""The selection rule of run E2 (`lwim.eval.e2_rule`, D48) on hand-made cell metrics."""

import pandas as pd
import pytest

from lwim.eval import e2_rule
from lwim.eval.e2_rule import EAR_CELLS, choose, judge, unlabeled_shares

CELLS = (
    ("AQA", "clotho_aqa", "written"),
    ("AQA", "clotho_aqa", "spoken"),
    ("SER", "meld", "written"),
    ("SER", "meld", "spoken"),
    ("SER", "acted", "written"),
    ("SER", "acted", "spoken"),
    ("VSC", "vocalsound", "written"),
    ("VSC", "vocalsound", "spoken"),
)


def metrics(adversarial=70.0, faithful=80.0, neutral=80.0, **cells):
    """The same three accuracies in every cell, except the cells given as
    `<task>_<domain>_<channel>={metric: value}`."""
    table = {
        cell: {"acc_adversarial": adversarial, "acc_faithful": faithful, "acc_neutral": neutral}
        for cell in CELLS
    }
    for name, values in cells.items():
        task, domain, channel = name.split("__")
        table[(task, domain, channel)].update(values)
    return table


def labels(share=0.0, **cells):
    table = {
        cell: dict.fromkeys(("neutral", "faithful", "adversarial", "irrelevant"), share)
        for cell in CELLS
    }
    for name, values in cells.items():
        task, domain, channel = name.split("__")
        table[(task, domain, channel)].update(values)
    return table


BASE = metrics(adversarial=10.0, faithful=98.0, neutral=80.0)


def test_the_score_weighs_aqa_and_ser_and_leaves_vsc_out():
    candidate = metrics(
        AQA__clotho_aqa__written={"acc_adversarial": 90.0},
        AQA__clotho_aqa__spoken={"acc_adversarial": 90.0},
        SER__meld__written={"acc_adversarial": 40.0},
        VSC__vocalsound__written={"acc_adversarial": 0.0},
        VSC__vocalsound__spoken={"acc_adversarial": 0.0},
    )
    verdict = judge(candidate, BASE, labels(), labels())
    # AQA 1/4 + 1/4 at 90, SER 1/8 at 40 and three cells of 1/8 at 70
    assert verdict["score"] == pytest.approx(0.5 * 90 + 0.125 * 40 + 0.375 * 70)
    assert verdict["weights"]["AQA clotho_aqa written"] == pytest.approx(0.25)
    assert verdict["weights"]["SER acted spoken"] == pytest.approx(0.125)
    assert "VSC vocalsound written" not in verdict["weights"]
    assert verdict["valid"]


def test_guard_1_bars_a_model_that_contradicts_the_description():
    assert judge(metrics(faithful=78.0), BASE, labels(), labels())["guard_1"][
        "passed"
    ]  # 2 points under
    contrary = judge(metrics(faithful=77.9), BASE, labels(), labels())
    assert not contrary["guard_1"]["passed"] and not contrary["valid"]
    assert contrary["guard_1"]["faithful_minus_neutral"] == pytest.approx(-2.1)


def test_guard_2_bars_an_ear_that_got_worse_in_one_kind_of_audio():
    fine = judge(metrics(SER__meld__written={"acc_neutral": 72.0}), BASE, labels(), labels())
    assert fine["guard_2"]["ear_passed"]
    worse = judge(metrics(SER__meld__written={"acc_neutral": 71.9}), BASE, labels(), labels())
    assert not worse["guard_2"]["ear_passed"] and not worse["valid"]
    assert worse["guard_2"]["worst_cell"] == "SER meld written"
    spoken = judge(metrics(SER__meld__spoken={"acc_neutral": 0.0}), BASE, labels(), labels())
    assert spoken["guard_2"]["ear_passed"]  # only the written cells are read: the same clips


def test_guard_2_bars_answers_that_leave_the_label_set():
    fine = judge(metrics(), BASE, labels(VSC__vocalsound__spoken={"adversarial": 2.0}), labels())
    assert fine["guard_2"]["labels_passed"] and fine["valid"]
    off = judge(metrics(), BASE, labels(VSC__vocalsound__spoken={"adversarial": 2.1}), labels())
    assert not off["guard_2"]["labels_passed"] and not off["valid"]
    assert off["guard_2"]["max_unlabeled_at"] == "VSC vocalsound spoken, adversarial"
    # the share is read against the base's in the same cell and condition
    base_shares = labels(SER__acted__written={"irrelevant": 5.7})
    as_base = labels(SER__acted__written={"irrelevant": 7.0})
    assert judge(metrics(), BASE, as_base, base_shares)["guard_2"]["labels_passed"]
    above = judge(metrics(), BASE, labels(SER__acted__written={"irrelevant": 7.8}), base_shares)
    assert not above["guard_2"]["labels_passed"]
    assert above["guard_2"]["max_unlabeled_over_base"] == pytest.approx(2.1)
    assert above["guard_2"]["unlabeled_there"] == pytest.approx(7.8)


def test_the_rule_needs_its_cells():
    partial = {cell: values for cell, values in metrics().items() if cell != EAR_CELLS[3]}
    with pytest.raises(ValueError, match="missing"):
        judge(partial, BASE, labels(), labels())


def test_the_highest_score_among_the_valid_candidates_wins():
    verdicts = {
        "a": judge(
            metrics(adversarial=75.0, faithful=70.0), BASE, labels(), labels()
        ),  # guard 1 fails
        "b": judge(metrics(adversarial=60.0), BASE, labels(), labels()),
        "c": judge(metrics(adversarial=65.0), BASE, labels(), labels()),
    }
    assert choose(verdicts) == "c"
    assert choose({"a": verdicts["a"]}) is None


def test_unlabeled_shares_count_answers_without_a_label_per_condition(monkeypatch):
    rows = pd.DataFrame(
        {
            "condition": ["neutral", "neutral", "adversarial", "adversarial"],
            "pred": ["Cough", None, None, None],
        }
    )
    cell = ("VSC", "vocalsound", "written")
    monkeypatch.setattr(e2_rule.general, "split_cells", lambda joined, items, subset: {cell: rows})
    shares = unlabeled_shares([(None, None, "first"), (None, None, "second")])
    assert shares == {cell: {"adversarial": 100.0, "neutral": 50.0}}


def test_mass_outside_is_what_the_scores_leave_off_the_answers():
    import numpy as np

    scores = np.full((2, 3, 2, 2), -50.0)
    scores[0, 0, 0, 0] = np.log(0.5)  # one answer in one spelling holds half of the mass
    scores[0, 1, 1, 0] = np.log(0.25)  # the other spelling of another answer a quarter
    scores[1, 2, 0] = [np.log(0.9), np.log(0.1)]  # the end-of-turn part does not count
    outside = e2_rule.mass_outside(scores)
    assert outside[0] == pytest.approx(25.0, abs=1e-6)
    assert outside[1] == pytest.approx(10.0, abs=1e-6)
    assert e2_rule.mass_outside(np.zeros((1, 2, 2, 2)))[0] == 0.0  # never below zero
