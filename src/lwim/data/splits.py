"""Audio-grouped train/validation/test splits (decision D06).

AQA and SER are split 60/20/20 grouped by audio file, so that items sharing an audio file
(several AQA questions per clip, the 53 repeated SER files) never cross splits. VocalSound
is never split: all its items are test items of the unseen task.

Groups are shuffled with a fixed seed and assigned in that order until each split reaches
its share of items, so the ratios hold for items, not only for audio files. The split file
is committed (`splits/`), so every analysis uses the same partition. The seeds of the
probes only change the training subsample (`train_subsample`), never the split.
"""

import json
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")


def make_splits(items, ratios=(0.6, 0.2, 0.2), seed=0, split_tasks=("AQA", "SER")):
    """A dict item_id -> split. Tasks outside `split_tasks` go entirely to "test"."""
    assert abs(sum(ratios) - 1) < 1e-9, ratios
    assignment = {}
    for task, frame in items.groupby("task", sort=False):
        if task not in split_tasks:
            assignment.update(dict.fromkeys(frame["item_id"], "test"))
            continue
        # Groups in their order of first appearance, then shuffled: deterministic for a seed.
        sizes = frame.groupby("audio", sort=False).size()
        order = np.random.default_rng(seed).permutation(len(sizes))
        bounds = np.cumsum(ratios)[:-1] * len(frame)
        done = 0
        group_split = {}
        for position in order:
            split = SPLITS[int(np.searchsorted(bounds, done, side="right"))]
            group_split[sizes.index[position]] = split
            done += int(sizes.iloc[position])
        assignment.update(zip(frame["item_id"], frame["audio"].map(group_split)))
    return assignment


def save_splits(assignment, path, **settings):
    """Write the split file: the settings that made it and the split of every item."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"settings": settings, "items": assignment}
    path.write_text(json.dumps(payload, indent=1, sort_keys=False) + "\n")


def load_splits(path):
    """The dict item_id -> split stored in a split file."""
    return json.loads(Path(path).read_text())["items"]


def train_subsample(assignment, items, seed, max_items=1000, tasks=("AQA", "SER")):
    """Item ids for training a probe: up to `max_items` train items, the same number per task.

    This is the only place where the seed of a probe enters (pending decision P09, option a).
    """
    per_task = max_items // len(tasks)
    rng = np.random.default_rng(seed)
    chosen = []
    for task in tasks:
        ids = [i for i in items.loc[items["task"] == task, "item_id"] if assignment[i] == "train"]
        if len(ids) > per_task:
            ids = sorted(rng.choice(ids, size=per_task, replace=False).tolist())
        chosen += ids
    return chosen
