"""The `v5` additions to the style gate (`lwim.ft.style_gate`): the spoken-channel items the gate
reads, and the question-prior report by question origin. On the small hand-made `v5` set of
`test_ft_items_v5`. No MCR-Bench data, no model, no GPU."""

import pandas as pd
import pytest
from test_ft_items_v5 import build, make_v5_pool

from lwim.data.mcr_bench import QUESTION_SEPARATOR
from lwim.ft.style_gate import (
    description_of,
    question_of,
    question_prior_report,
    run_style_gate,
    spoken_gate_items,
)


@pytest.fixture(scope="module")
def train():
    return build(make_v5_pool()).train


def test_spoken_gate_items_put_the_speech_where_the_gate_reads_the_description(train):
    gated = spoken_gate_items(train)
    spoken = train[(train["channel"] == "spoken") & train["speech_text"].notna()]
    assert len(gated) == len(spoken) > 0
    assert set(gated["channel"]) == {"spoken"}
    assert set(gated["condition"]) == {"faithful", "adversarial", "irrelevant"}
    original = spoken.set_index("item_id")
    for row in gated.to_dict("records"):
        source = original.loc[row["item_id"]]
        assert description_of(row["text"], row["task"]) == source["speech_text"]
        assert row["text"].endswith(QUESTION_SEPARATOR[row["task"]] + source["text"])
        if row["task"] == "AQA":
            assert question_of(row["text"], "AQA") == source["text"]
    assert list(train.columns) == list(gated.columns)


def test_spoken_gate_items_leave_the_input_untouched(train):
    before = train.copy()
    spoken_gate_items(train)
    pd.testing.assert_frame_equal(train, before)


def test_style_gate_runs_on_the_spoken_items(train):
    results = run_style_gate(spoken_gate_items(train))
    assert set(results) == {"AQA", "SER"}
    spoken = train[(train["channel"] == "spoken") & (train["condition"] == "faithful")]
    for task, scores in results.items():
        assert scores["faithful"] == scores["adversarial"] == (spoken["task"] == task).sum()


def test_question_prior_report_is_keyed_by_question_origin(train):
    report = question_prior_report(train)
    assert set(report) == {"clotho_aqa", "caption"}
    neutral = train[(train["task"] == "AQA") & (train["condition"] == "neutral")]
    for origin, scores in report.items():
        rows = neutral[neutral["question_origin"] == origin]
        assert scores["items"] == len(rows) == rows["unit_id"].nunique()
        assert scores["yes"] == (rows["answer"] == "yes").sum()
        assert scores["no"] == (rows["answer"] == "no").sum()
        assert scores["clips"] == rows["clip_id"].nunique()
        assert 0.0 <= scores["balanced_accuracy"] <= 1.0


def _aqa_neutral(questions, answers, clips, origin="clotho_aqa"):
    return pd.DataFrame(
        {
            "task": "AQA",
            "condition": "neutral",
            "text": questions,
            "answer": answers,
            "clip_id": clips,
            "unit_id": [f"u{i}" for i in range(len(questions))],
            "question_origin": origin,
        }
    )


def test_question_prior_report_sees_a_question_that_gives_the_answer_away():
    questions, answers, clips = [], [], []
    for i in range(200):
        topic, answer = (("water", "yes"), ("silence", "no"))[i % 2]
        questions.append(f"Is there {topic} in recording {i}?")
        answers.append(answer)
        clips.append(f"clip{i // 2}")
    report = question_prior_report(_aqa_neutral(questions, answers, clips))
    assert report["clotho_aqa"]["balanced_accuracy"] > 0.95


def test_question_prior_report_skips_an_origin_it_cannot_score():
    one_answer = _aqa_neutral(["Is it loud?", "Is it soft?"], ["yes", "yes"], ["a", "b"], "caption")
    scored = _aqa_neutral(
        [f"Is there {t} {i}?" for i in range(20) for t in ("rain", "wind")],
        [a for _ in range(20) for a in ("yes", "no")],
        [f"c{i}" for i in range(20) for _ in range(2)],
    )
    report = question_prior_report(pd.concat([one_answer, scored], ignore_index=True))
    assert "balanced_accuracy" in report["clotho_aqa"]
    assert report["caption"]["items"] == 2 and "skipped" in report["caption"]
    assert "balanced_accuracy" not in report["caption"]
