"""The automatic audio check of the caption questions (D39), `scripts/check_caption_questions_audio.py`:
windowing, score aggregation, the class map, the threshold rule and the bank filtering, on
hand-made arrays and rows (no model)."""

import importlib.util
import json
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "check_caption_questions_audio.py"
LABELS = ["Speech", "Dog", "Bark", "Siren", "Rain", "Music"]


def load():
    spec = importlib.util.spec_from_file_location("check_caption_questions_audio", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_caption_questions_audio"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def check():
    return load()


def row(clip, question, label):
    return {"clip_id": clip, "question": question, "label": label}


def test_map_key_lowers_and_drops_the_question_mark(check):
    assert check.map_key("Is a Dog barking?") == "is a dog barking"
    assert check.map_key("  Is it raining ? ") == "is it raining"


def test_window_starts_cover_the_whole_clip(check):
    assert check.window_starts(5, window=10, hop=4) == [0]
    assert check.window_starts(10, window=10, hop=4) == [0]
    assert check.window_starts(18, window=10, hop=4) == [0, 4, 8]
    # the last window ends at the clip end when the hop does not land there
    assert check.window_starts(19, window=10, hop=4) == [0, 4, 8, 9]
    with pytest.raises(ValueError):
        check.window_starts(0, window=10, hop=4)


def test_window_starts_end_at_the_clip_end(check):
    for n in range(1, 200):
        starts = check.window_starts(n, window=37, hop=13)
        assert starts[0] == 0 and starts == sorted(set(starts))
        assert starts[-1] + 37 >= n
        assert all(b - a <= 13 for a, b in pairwise(starts))


def test_max_over_windows(check):
    probs = np.array([[0.1, 0.9, 0.2], [0.5, 0.3, 0.4]], dtype=np.float32)
    np.testing.assert_allclose(check.max_over_windows(probs), [0.5, 0.9, 0.4])
    with pytest.raises(ValueError):
        check.max_over_windows(np.zeros((0, 3)))


def test_map_problems_need_known_names_and_every_no_question(check):
    rows = [
        row("a.wav", "Is a dog barking?", "no"),
        row("a.wav", "Is someone writing?", "yes"),
        row("b.wav", "Is a siren wailing?", "no"),
    ]
    good = {"is a dog barking": ["Dog", "Bark"], "is a siren wailing": ["Siren"]}
    assert check.map_problems(good, LABELS, rows) == []
    problems = check.map_problems({"is a dog barking": ["Dog", "Woof"]}, LABELS, rows)
    assert any("Woof" in p for p in problems)
    assert any("is a siren wailing" in p for p in problems)
    # an empty list is not a mapping: null says "no class", [] is a mistake
    assert check.map_problems({**good, "is a siren wailing": []}, LABELS, rows)
    # a "yes" question may be missing or null
    assert check.map_problems({**good, "is someone writing": None}, LABELS, rows) == []


def test_question_scores_take_the_max_over_mapped_classes(check):
    rows = [
        row("a.wav", "Is a dog barking?", "no"),
        row("b.wav", "Is a dog barking?", "no"),
        row("a.wav", "Is someone writing?", "yes"),
        row("b.wav", "Is it raining?", "yes"),
    ]
    class_map = {"is a dog barking": ["Dog", "Bark"], "is it raining": ["Rain"]}
    scores = np.array(
        [[0.0, 0.2, 0.7, 0.0, 0.1, 0.0], [0.0, 0.05, 0.01, 0.0, 0.8, 0.0]], dtype=np.float32
    )
    got = check.question_scores(rows, class_map, LABELS, ["a.wav", "b.wav"], scores)
    assert got[0] == pytest.approx(0.7)
    assert got[1] == pytest.approx(0.05)
    assert got[2] is None
    assert got[3] == pytest.approx(0.8)
    with pytest.raises(KeyError):
        check.question_scores(
            [row("c.wav", "Is it raining?", "yes")], class_map, LABELS, ["a.wav", "b.wav"], scores
        )


def test_threshold_is_the_10th_percentile_of_mapped_yes_scores(check):
    rows = [row(f"{i}.wav", "q?", "yes") for i in range(11)] + [
        row("x.wav", "q?", "no"),
        row("y.wav", "w?", "yes"),
    ]
    scores = [i / 10 for i in range(11)] + [0.99, None]
    assert check.yes_threshold(rows, scores) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        check.yes_threshold([row("a.wav", "q?", "no")], [0.5])


def test_verdicts_drop_only_no_questions_at_or_above_the_threshold(check):
    rows = [
        row("a.wav", "Is a dog barking?", "no"),
        row("b.wav", "Is a dog barking?", "no"),
        row("c.wav", "Is a dog barking?", "no"),
        row("d.wav", "Is a donkey braying?", "no"),
        row("e.wav", "Is it raining?", "yes"),
    ]
    scores = [0.3, 0.29999, 0.9, None, 0.0001]
    kept = [v["kept"] for v in check.verdicts(rows, scores, threshold=0.3)]
    assert kept == [False, True, False, True, True]
    first = check.verdicts(rows, scores, threshold=0.3)[0]
    assert first == {
        "clip_id": "a.wav",
        "question": "Is a dog barking?",
        "label": "no",
        "score": pytest.approx(0.3),
        "kept": False,
    }


def test_filter_lines_keeps_order_and_bytes(check):
    lines = [
        json.dumps({"clip_id": "a.wav", "question": "Q1?", "label": "no", "x": 1}) + "\n",
        json.dumps({"clip_id": "a.wav", "question": "Q2?", "label": "yes", "x": 2}) + "\n",
        json.dumps({"clip_id": "b.wav", "question": "Q1?", "label": "no", "x": 3}) + "\n",
    ]
    out = check.filter_lines(lines, {("a.wav", "Q1?")})
    assert out == [lines[1], lines[2]]
    assert check.filter_lines(lines, set()) == lines


def test_summary_counts(check):
    verdicts = [
        {"label": "no", "kept": False, "score": 0.9},
        {"label": "no", "kept": True, "score": 0.1},
        {"label": "no", "kept": True, "score": None},
        {"label": "yes", "kept": True, "score": 0.5},
        {"label": "yes", "kept": True, "score": None},
    ]
    assert check.summary_counts(verdicts) == {
        "yes": {"total": 2, "mapped": 1, "kept": 2, "dropped": 0},
        "no": {"total": 3, "mapped": 2, "kept": 2, "dropped": 1},
    }
