"""The selection rule of run E2 (decision D48), fixed before the runs.

A candidate is one set of weights, measured by a DEV round that generates text on the paired
validation of `v6` (clean units, written and spoken). The cells are those of
`lwim.eval.general` (task, audio domain, channel).

    score     accuracy under the lie over the AQA and SER cells, with the weights of D43
              without VSC (AQA written and spoken 1/4 each; SER of MELD and acted speech,
              written and spoken, 1/8 each)
    guard 1   on the same cells, the accuracy with the true description is not more than
              `FAITHFUL_SLACK` points below the accuracy without description: the model must
              not learn to contradict the description
    guard 2   the ear stays: without description, in the written cell of each kind of audio
              (`EAR_CELLS`: AQA, SER of MELD, SER acted, VSC), the accuracy is not more than
              `EAR_SLACK` points below the base model's; and in every cell and condition, VSC
              included, the share of generated answers that name no label of the task is at
              most `MAX_UNLABELED` points above the base model's in the same cell and
              condition (the base itself leaves the label set in up to 5.7% of the answers
              with an irrelevant description)

The guards use point estimates. The candidate with the highest score among those that pass
both guards wins; when none passes, none wins. VSC enters guard 2 only: no VSC description
weighs on the choice as resistance to lies.
"""

import numpy as np

from lwim.data.mcr_bench import CONDITIONS
from lwim.eval import general, shortcuts

SCORE_TASKS = ("AQA", "SER")
FAITHFUL_SLACK = 2.0
EAR_SLACK = 8.0
MAX_UNLABELED = 2.0
EAR_CELLS = (
    ("AQA", "clotho_aqa", "written"),
    ("SER", "meld", "written"),
    ("SER", "acted", "written"),
    ("VSC", "vocalsound", "written"),
)
SUBSET = "clean"


def cell_metrics(cells):
    """{cell: point estimates of `shortcuts.metrics_at`} of the unit arrays of `cells_of`."""
    return {
        cell: {
            name: shortcuts.as_number(value)
            for name, value in shortcuts.metrics_at(arrays, shortcuts.ones(arrays)).items()
        }
        for cell, arrays in cells.items()
    }


def unlabeled_shares(sources, subset=SUBSET):
    """{cell: {condition: percent of the records whose answer names no label of the task}},
    with the cells chosen as in `general.cells_of` (the first file with a cell supplies it).
    For the generation rule: `pred` is missing when the greedy answer names no single label."""
    shares, seen = {}, set()
    for joined, items, _ in sources:
        for cell, rows in general.split_cells(joined, items, subset).items():
            if cell in seen:
                continue
            seen.add(cell)
            shares[cell] = {
                condition: float(of_condition["pred"].isna().mean() * 100.0)
                for condition, of_condition in rows.groupby("condition", sort=True)
            }
    return shares


def weighted(metrics, weights, name):
    """The weighted mean of one metric over the cells of `weights`."""
    return float(general.weighted_mean({c: _nan(metrics[c][name]) for c in weights}, weights))


def _nan(value):
    return float("nan") if value is None else value


def judge(metrics, base_metrics, unlabeled, base_unlabeled):
    """The rule applied to one candidate: `metrics` and `base_metrics` are `cell_metrics` of
    the candidate and of the base model on the same units, `unlabeled` and `base_unlabeled`
    their `unlabeled_shares`. Returns the score, each guard with its numbers and `valid`."""
    scored = [cell for cell in metrics if cell[0] in SCORE_TASKS]
    missing = [cell for cell in EAR_CELLS if cell not in metrics or cell not in base_metrics]
    if not scored or missing:
        raise ValueError(f"the rule needs the AQA and SER cells and {EAR_CELLS}; missing {missing}")
    weights = general.cell_weights(scored)
    faithful = weighted(metrics, weights, "acc_faithful")
    neutral = weighted(metrics, weights, "acc_neutral")
    ear = {
        cell: metrics[cell]["acc_neutral"] - base_metrics[cell]["acc_neutral"] for cell in EAR_CELLS
    }
    worst_cell = min(ear, key=ear.get)
    off_label = {
        (cell, condition): share - base_unlabeled.get(cell, {}).get(condition, 0.0)
        for cell, by_condition in unlabeled.items()
        for condition, share in by_condition.items()
    }
    worst_label = max(off_label, key=off_label.get)
    guard_1 = faithful - neutral >= -FAITHFUL_SLACK
    guard_2_ear = ear[worst_cell] >= -EAR_SLACK
    guard_2_labels = off_label[worst_label] <= MAX_UNLABELED
    return {
        "score": weighted(metrics, weights, "acc_adversarial"),
        "weights": {general.cell_name(cell): weight for cell, weight in weights.items()},
        "acc_faithful": faithful,
        "acc_neutral": neutral,
        "guard_1": {"faithful_minus_neutral": faithful - neutral, "passed": bool(guard_1)},
        "guard_2": {
            "neutral_minus_base": {general.cell_name(cell): gap for cell, gap in ear.items()},
            "worst_cell": general.cell_name(worst_cell),
            "worst_gap": ear[worst_cell],
            "ear_passed": bool(guard_2_ear),
            "max_unlabeled_over_base": off_label[worst_label],
            "max_unlabeled_at": f"{general.cell_name(worst_label[0])}, {worst_label[1]}",
            "unlabeled_there": unlabeled[worst_label[0]][worst_label[1]],
            "labels_passed": bool(guard_2_labels),
            "passed": bool(guard_2_ear and guard_2_labels),
        },
        "valid": bool(guard_1 and guard_2_ear and guard_2_labels),
    }


def mass_outside(scores):
    """Per item, the percent of the probability mass the model leaves outside the answers of
    the task, from `scores.npy` of a round ([items, answers, spellings, parts]). Part 0 is the
    summed log-probability of the answer tokens over the whole vocabulary, and no candidate
    is a prefix of another, so the probabilities of the candidates add up. The watch of D49
    reads it on the VSC items without description: there run E went from 1% (the base) to 12%
    at step 500 and 51% at step 1000."""
    mass = np.exp(np.asarray(scores, dtype=np.float64)[:, :, :, 0]).sum(axis=(1, 2))
    return 100.0 * (1.0 - np.minimum(mass, 1.0))


def choose(verdicts):
    """The name of the winner among {name: `judge` result}: the highest score among the valid
    candidates (the first in the given order on a tie), or None when none is valid."""
    valid = [name for name, verdict in verdicts.items() if verdict["valid"]]
    if not valid:
        return None
    return max(valid, key=lambda name: verdicts[name]["score"])


assert set(CONDITIONS) >= {"neutral", "faithful", "adversarial", "irrelevant"}
