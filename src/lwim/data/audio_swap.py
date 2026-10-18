"""Audio-swap style control (run R4, decision D08).

For SER and VSC, keeps the faithful prompt of item i (its description names the true
class of i) and pairs it with the audio of an item j of a different class, drawn with a
fixed seed inside the same split. The original pair (text i, audio i) is label 0 and the
swapped pair (text i, audio j) is label 1, so the text distribution is identical across
labels and a probe can only succeed by relating audio and text.
"""

import numpy as np
import pandas as pd


def swap_pairs(items, assignment, tasks=("SER", "VSC"), seed=0):
    """One row per item of `tasks`: its id and the id of the item whose audio replaces its own.

    The donor j has another label than i, another audio file and the same split as i.
    """
    rows = []
    for task in tasks:
        frame = items[items["task"] == task]
        split = frame["item_id"].map(assignment)
        # One generator per task, consumed in item order: the pairs depend only on the seed.
        rng = np.random.default_rng([seed, sum(map(ord, task))])
        for item, item_split in zip(frame.itertuples(), split):
            donors = frame[
                (split == item_split) & (frame["gt"] != item.gt) & (frame["audio"] != item.audio)
            ]
            donor = donors.iloc[int(rng.integers(len(donors)))]
            rows.append(
                {
                    "item_id": item.item_id,
                    "swap_item_id": donor["item_id"],
                    "gt": item.gt,
                    "swap_gt": donor["gt"],
                    "split": item_split,
                }
            )
    return pd.DataFrame(rows)
