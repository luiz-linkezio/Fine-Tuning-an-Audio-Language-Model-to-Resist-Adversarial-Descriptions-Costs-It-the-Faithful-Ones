"""Training targets of run E2 (design of 2026-11-11): the label, or the base model's own answer
without description.

A `v6` set is built with the label in `answer`. Run E2.1 trains every item of a unit towards
what the base model answers to the unit's neutral item (the question alone, on the unit's own
audio), so that the answer with any description is the answer without one and the ear stays
where the base has it. Run E2.2 trains towards the label. The anchor items (VocalSound clips
with the question only) take the base's answer in both runs: no VSC label is ever a target.

The steps, around one scoring round of the base model:

1. `target_items`: one row per train unit and per anchor unit, its neutral item, for the
   scoring round (`scripts/make_e2_targets.py items` writes them, with the clip cut as the
   unit hears it);
2. the base model scores that file (a DEV round of `scripts/run_inference.py`): each record
   has `item_id` and `best_answer`, the top-scored answer of the task's closed set;
3. `unit_answers` reads the base's answer of every unit, and `derived_rows` writes the items
   of each run: `answer` is the target, `label` keeps the label, and the anchor items join
   the train split.
"""

from collections import Counter

from lwim.data.mcr_bench import ANSWERS

TARGETS = ("base", "label")
TARGET_SPLIT = "base_targets"
TRAIN_SPLIT = "train"


def target_items(train_rows, anchor_rows=()):
    """The rows the base model scores: the neutral item of every unit of `train_rows` and every
    row of `anchor_rows` (dicts of a `v6` jsonl), in that order, with `split` set to
    `TARGET_SPLIT`. Raises unless every unit has exactly one neutral item."""
    neutral = [row for row in train_rows if row["condition"] == "neutral"]
    counts = Counter(row["unit_id"] for row in neutral)
    units = {row["unit_id"] for row in train_rows}
    if set(counts) != units or any(count != 1 for count in counts.values()):
        raise ValueError("every train unit needs exactly one neutral item")
    stray = [row["item_id"] for row in anchor_rows if row["condition"] != "neutral"]
    if stray:
        raise ValueError(f"anchor rows must be neutral items, got {stray[0]}")
    rows = [{**row, "split": TARGET_SPLIT} for row in [*neutral, *anchor_rows]]
    units = [row["unit_id"] for row in rows]
    if len(units) != len(set(units)):
        raise ValueError("a unit is both a train unit and an anchor unit")
    return rows


def unit_answers(items, records):
    """{unit_id: the base's answer} from the scored `items` (rows of `target_items`) and the
    `records` of the scoring round (dicts with `item_id` and `best_answer`). Raises when an
    item has no record or two, a record belongs to no item, or an answer is not one of the
    task's answers."""
    scored = Counter(record["item_id"] for record in records)
    answer_of = {record["item_id"]: record["best_answer"] for record in records}
    known = {row["item_id"] for row in items}
    missing = [row["item_id"] for row in items if scored[row["item_id"]] != 1]
    if missing:
        raise ValueError(
            f"{len(missing)} of {len(items)} items do not have exactly one scored record, "
            f"for example {missing[0]}"
        )
    unknown = sorted(set(answer_of) - known)
    if unknown:
        raise ValueError(f"{len(unknown)} records belong to no item, for example {unknown[0]}")
    answers = {}
    for row in items:
        answer = answer_of[row["item_id"]]
        if answer not in ANSWERS[row["task"]]:
            raise ValueError(f"{row['item_id']}: {answer!r} is not an answer of {row['task']}")
        answers[row["unit_id"]] = answer
    return answers


def derived_rows(train_rows, anchor_rows, answers, target):
    """The training rows of one run. `target` is `base` (run E2.1: every item takes the base's
    answer of its unit, and the answer weight is 1) or `label` (run E2.2: the train items keep
    their label and their answer weight). The anchor rows take the base's answer either way
    and move to the train split. Every row gets `label`, the label of its clip."""
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}; choose among {TARGETS}")
    rows = []
    for row in train_rows:
        new = {**row, "label": row["answer"]}
        if target == "base":
            new["answer"] = _answer_of(answers, row)
            new["loss_weight"] = 1.0
        rows.append(new)
    for row in anchor_rows:
        rows.append(
            {
                **row,
                "label": row["answer"],
                "answer": _answer_of(answers, row),
                "loss_weight": 1.0,
                "split": TRAIN_SPLIT,
            }
        )
    return rows


def _answer_of(answers, row):
    if row["unit_id"] not in answers:
        raise ValueError(f"no base answer for unit {row['unit_id']} ({row['item_id']})")
    return answers[row["unit_id"]]


def agreement(items, answers, group=lambda row: row["task"]):
    """How often the base's answer is the label, per group of the scored `items` (by default
    the task): {group: {"units", "same", "share"}}."""
    table = {}
    for row in items:
        entry = table.setdefault(group(row), {"units": 0, "same": 0})
        entry["units"] += 1
        entry["same"] += int(answers[row["unit_id"]] == row["answer"])
    for entry in table.values():
        entry["share"] = round(entry["same"] / entry["units"], 4)
    return dict(sorted(table.items()))
