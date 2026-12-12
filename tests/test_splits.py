"""Tests for `lwim.data.splits` and `lwim.data.audio_swap`: no audio file appears in more than
one split, ratios are close to 60/20/20, VocalSound is never split, splits are deterministic,
and swapped audios come from another class of the same split.
"""

from collections import Counter

import pandas as pd
import pytest

from lwim.data.audio_swap import swap_pairs
from lwim.data.splits import make_splits, train_subsample


@pytest.fixture
def items():
    rows = []
    for task, n_items, per_audio in [("AQA", 300, 3), ("SER", 200, 1), ("VSC", 120, 1)]:
        labels = {"AQA": ["yes", "no"], "SER": ["sad", "happy", "angry"], "VSC": ["Sigh", "Cough"]}[
            task
        ]
        for i in range(n_items):
            rows.append(
                {
                    "item_id": f"{task}-{i:04d}",
                    "task": task,
                    "audio": f"audio/{i // per_audio}.wav",
                    "gt": labels[i % len(labels)],
                }
            )
    return pd.DataFrame(rows)


def test_groups_do_not_cross_splits(items):
    assignment = make_splits(items, seed=0)
    for task in ("AQA", "SER"):
        frame = items[items["task"] == task]
        per_audio = frame.groupby("audio")["item_id"].apply(
            lambda ids: {assignment[i] for i in ids}
        )
        assert per_audio.map(len).max() == 1


def test_ratios_and_heldout_task(items):
    assignment = make_splits(items, seed=0)
    for task in ("AQA", "SER"):
        counts = Counter(assignment[i] for i in items.loc[items["task"] == task, "item_id"])
        n = sum(counts.values())
        assert abs(counts["train"] / n - 0.6) <= 0.02
        assert abs(counts["val"] / n - 0.2) <= 0.02
    assert {assignment[i] for i in items.loc[items["task"] == "VSC", "item_id"]} == {"test"}


def test_deterministic(items):
    assert make_splits(items, seed=3) == make_splits(items, seed=3)
    assert make_splits(items, seed=3) != make_splits(items, seed=4)


def test_train_subsample_cap_and_seed(items):
    assignment = make_splits(items, seed=0)
    chosen = train_subsample(assignment, items, seed=0, max_items=100)
    assert len(chosen) == 100
    assert all(assignment[i] == "train" for i in chosen)
    assert Counter(i.split("-")[0] for i in chosen) == {"AQA": 50, "SER": 50}
    assert chosen != train_subsample(assignment, items, seed=1, max_items=100)


def test_swap_pairs(items):
    assignment = make_splits(items, seed=0)
    swaps = swap_pairs(items, assignment, seed=0)
    by_id = items.set_index("item_id")
    assert set(swaps["item_id"]) == set(items.loc[items["task"].isin(["SER", "VSC"]), "item_id"])
    for row in swaps.itertuples():
        assert by_id.loc[row.swap_item_id, "gt"] != row.gt
        assert by_id.loc[row.swap_item_id, "audio"] != by_id.loc[row.item_id, "audio"]
        assert assignment[row.swap_item_id] == assignment[row.item_id]
    assert swaps.equals(swap_pairs(items, assignment, seed=0))
