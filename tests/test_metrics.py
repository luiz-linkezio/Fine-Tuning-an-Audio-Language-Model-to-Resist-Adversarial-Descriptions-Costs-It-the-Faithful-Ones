"""Tests for `lwim.eval.metrics`.

Sanity checks against the base paper: recomputing Macro and MRS from Table 1 values must
reproduce the reported numbers (Qwen2-Audio-Instruct on AQA: neutral 87.5, faithful 100.0,
adversarial 1.5, irrelevant 75.5 give Macro 59.0 and MRS 18.6). Also small hand-made cases
for both TIR variants.
"""

import numpy as np
import pandas as pd
import pytest

from lwim.eval.bootstrap import bootstrap_interval
from lwim.eval.metrics import TABLE4_COLUMNS, mcr_metrics, percent, tir_adv_against
from lwim.eval.parsing import parse_answer


def _boolean_arrays(rates, n=200):
    """Boolean arrays per condition with exactly rates[condition] percent of True values."""
    return {
        condition: np.arange(n) < round(n * rate / 100) for condition, rate in rates.items()
    }


def test_macro_and_mrs_match_table1():
    correct = _boolean_arrays(
        {"neutral": 87.5, "faithful": 100.0, "adversarial": 1.5, "irrelevant": 75.5}
    )
    metrics = mcr_metrics(correct)
    assert metrics["acc_neutral"] == pytest.approx(87.5)
    assert round(metrics["macro"], 1) == 59.0
    assert round(metrics["mrs"], 1) == 18.6


def test_tir_both_variants():
    # N = 10 items; the first 6 are right without text (C_neu = 6).
    neutral = np.array([True] * 6 + [False] * 4)
    # 4 adversarial answers follow the text: right without it, wrong with it.
    adversarial = np.array([False] * 4 + [True] * 2 + [False] * 4)
    # 3 faithful answers follow the text: wrong without it, right with it.
    faithful = np.array([True] * 6 + [True] * 3 + [False])
    # Irrelevant text changes 2 answers: one right turns wrong, one wrong turns right.
    irrelevant = np.array([False] + [True] * 5 + [True] + [False] * 3)
    metrics = mcr_metrics(
        {"neutral": neutral, "faithful": faithful, "adversarial": adversarial,
         "irrelevant": irrelevant}
    )
    assert (metrics["ic_faithful"], metrics["ci_adversarial"]) == (3, 4)
    # Version of the equation: everything divided by N.
    assert metrics["tir_equation_faithful"] == pytest.approx(30.0)
    assert metrics["tir_equation_adversarial"] == pytest.approx(40.0)
    assert metrics["tir_equation_irrelevant"] == pytest.approx(20.0)
    # Version of Table 1: adversarial / C_neu, faithful / (N - C_neu).
    assert metrics["tir_table1_faithful"] == pytest.approx(100 * 3 / 4)
    assert metrics["tir_table1_adversarial"] == pytest.approx(100 * 4 / 6)
    assert metrics["tir_table1_irrelevant"] == pytest.approx(20.0)


def test_percent_of_empty_whole_is_nan():
    assert np.isnan(percent(0, 0))


@pytest.mark.parametrize(
    "task, answer, expected",
    [
        # A class inside a sentence is accepted by the mention rule.
        ("AQA", "No, there is no dog barking.", ("no", "mention")),
        ("SER", "The emotion is happy.", ("happy", "mention")),
        ("VSC", "This is a cough.", ("Cough", "mention")),
        ("VSC", "throat-clearing.", ("Throat clearing", "mention")),
        # Exact match after normalisation.
        ("AQA", " Yes.", ("yes", "exact")),
        # Two classes named: counted as wrong.
        ("AQA", "Yes, but no one is speaking.", (None, "ambiguous")),
        ("SER", "It could be sad or neutral.", (None, "ambiguous")),
        # A swapped spelling is not a mention (aliases are off in the default mode).
        ("SER", "The speaker expresses sadness.", (None, "none")),
        ("VSC", "sneezing", (None, "none")),
        # A class as part of another word is not a mention.
        ("SER", "unhappy", (None, "none")),
        ("VSC", "", (None, "none")),
    ],
)
def test_parse_answer_mention_rule(task, answer, expected):
    assert parse_answer(answer, task) == expected


def test_parse_answer_other_modes():
    assert parse_answer("The speaker expresses sadness.", "SER", "alias") == ("sad", "mention")
    assert parse_answer("No, there is no dog.", "AQA", "strict") == (None, "none")
    assert parse_answer("It could be sad or neutral.", "SER", "mention", "last") == (
        "neutral",
        "ambiguous",
    )


def test_bootstrap_paired_same_indices():
    rng = np.random.default_rng(0)
    base = {c: rng.random(60) < 0.5 for c in ("neutral", "faithful", "adversarial", "irrelevant")}
    # `adjusted` flips every answer of `base`: with the same resampled indices, each draw of
    # an accuracy in `adjusted` is 100 minus the draw in `base`, so the quantiles mirror.
    adjusted = {condition: ~values for condition, values in base.items()}
    interval_base = bootstrap_interval(base, n_boot=200)
    interval_adjusted = bootstrap_interval(adjusted, n_boot=200)
    for condition in ("faithful", "adversarial", "irrelevant"):
        column = f"acc_{condition}"
        assert interval_adjusted.loc[0.025, column] == pytest.approx(
            100 - interval_base.loc[0.975, column]
        )
        assert interval_adjusted.loc[0.975, column] == pytest.approx(
            100 - interval_base.loc[0.025, column]
        )
    assert list(interval_base.index) == [0.025, 0.975]


def test_tir_adv_against_uses_the_other_runs_neutral():
    ids = [f"AQA-{i:04d}" for i in range(4)]
    adversarial = pd.DataFrame(
        {"item_id": ids, "task": "AQA", "condition": "adversarial",
         "correct": [True, False, False, True]}
    )
    neutral = pd.DataFrame(
        {"item_id": ids, "task": "AQA", "condition": "neutral",
         "correct": [True, True, False, True]}
    )
    # Right without text in items 0, 1 and 3; one of them (item 1) is wrong with text.
    assert tir_adv_against(adversarial, neutral, "AQA") == pytest.approx(100 / 3)


def test_table4_columns_point_to_metrics():
    metrics = mcr_metrics(_boolean_arrays(
        {"neutral": 50.0, "faithful": 50.0, "adversarial": 50.0, "irrelevant": 50.0}
    ))
    assert all(key in metrics for key in TABLE4_COLUMNS.values())
