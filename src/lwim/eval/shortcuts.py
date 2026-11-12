"""Paired validation metrics on `dev_paired.jsonl` and the pre-registered selection rule.

Design: `docs/superpowers/specs/2026-11-05-retrain-without-vsc-design.md`, section
"Avaliação". In `dev_paired.jsonl` every unit (an AQA question with its clip, or a SER or VSC
clip) appears in the four conditions with the same audio, once clean (`degraded` null) and
once degraded (same `unit_id`, `degraded` set to the kind). Each row has its own `item_id`;
the records of a DEV run are joined to the rows by it.

Per task, and separately for clean and degraded units (in percent):

    acc_<condition>    accuracy per condition
    rescue             P(faithful right | neutral wrong)
    harm               P(faithful wrong | neutral right)
    corruption         P(adversarial wrong | neutral right)
    irrelevant_flips   P(irrelevant answer != neutral answer)
    acc_pi50, acc_pi80 Acc(pi) = pi * acc_faithful + (1 - pi) * acc_adversarial

Two answers of a unit are compared by `compare_key`. By score every answer is a label. A greedy
generation may name no single label of its task; it is wrong, and it is compared by its
normalized text, so two answers without a label differ only when the model wrote something else.

Every metric comes with the number of units it is computed on (`n_<metric>`), and with a 95%
percentile interval from a bootstrap clustered by clip: each resample draws clips with
replacement and keeps every unit of a drawn clip, with its four conditions (1,000 resamples).
An AQA clip carries several questions, so drawing units would make the AQA intervals too
narrow. Each task has its own random stream (seed 0 plus the task's position in TASKS), so the
AQA and SER draws are independent. Differences between two runs use the units both have and
the same resamples for both.

Selection rule, fixed before the runs: candidates are (run, checkpoint), one DEV run each.
score = mean over AQA and SER of acc_pi50 (and of acc_pi80) on clean units; a candidate is
valid iff the harm pooled over the clean AQA and SER units (harmed units over units where
neutral is right, both tasks together) is at most 2 points (point estimate; D33: per task, one
or two SER units would decide); the winner is the valid
candidate with the highest mean acc_pi50, ties broken by the mean acc_pi80. If none is valid
there is no winner. VSC is reported and never used.

Channels (v5, `docs/superpowers/specs/2026-11-06-spoken-lies-training-design.md`): when the file
has a `channel` column, each row belongs to an analysis group: its task for the written channel,
`<task>-spoken` for the spoken one (a spoken unit has the unit id `<written unit id>#spoken`)
and `<task>-control` for the rows of `dev_spoken_control.jsonl` (neutral item with a neutral
sentence spoken after the clip, the written unit's unit id). The metrics are computed per group.
The selection adds the spoken groups of AQA and SER to the written ones (Acc(pi) is the mean over
all of them and the pooled harm sums all of them). `control_flips` measures how often the
control sentence alone changes the neutral answer. Without a `channel` column every group is a
task and every number is that of `v4`.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from lwim.data.mcr_bench import CONDITIONS, TASKS
from lwim.eval.parsing import normalize_answer, parse_answer
from lwim.inference.storage import read_jsonl

SUBSETS = ("clean", "degraded")
PIS = {"acc_pi50": 0.5, "acc_pi80": 0.8}
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 0
SELECTION_TASKS = ("AQA", "SER")
CHANNEL_SUFFIX = {"written": "", "spoken": "-spoken", "spoken_control": "-control"}
SPOKEN_SUFFIX = CHANNEL_SUFFIX["spoken"]
# Every group the metrics are computed for: the tasks (written channel) first, then their
# spoken versions, so that adding the spoken groups leaves the random streams of the tasks as
# they were.
GROUPS = (*TASKS, *(f"{task}{SPOKEN_SUFFIX}" for task in TASKS))
HARM_LIMIT = 2.0  # percentage points, point estimate, pooled over AQA and SER
MIN_DEGRADATION_DROP = 10.0  # points the base model's neutral accuracy must lose on degraded clips
TOLERANCE = 1e-9  # float slack for the harm limit and for ties
RULES = {"score": "best_answer", "generation": "generated_text"}
ITEM_COLUMNS = ("item_id", "task", "condition", "answer", "unit_id", "clip_id", "degraded")
METRIC_KEYS = (
    *(f"acc_{condition}" for condition in CONDITIONS),
    "rescue",
    "harm",
    "corruption",
    "irrelevant_flips",
    *PIS,
)


def group_of(task, channel):
    """The analysis group of a row: the task, with the suffix of its channel (none when the
    channel is missing or written)."""
    channel = "written" if pd.isna(channel) else channel
    if channel not in CHANNEL_SUFFIX:
        raise ValueError(f"unknown channel {channel!r}")
    return f"{task}{CHANNEL_SUFFIX[channel]}"


def selection_groups(groups):
    """The groups the selection rule averages over, given the groups present in a file or in
    a run's joined records: AQA and SER, plus their spoken groups when present."""
    present = set(groups)
    spoken = (f"{task}{SPOKEN_SUFFIX}" for task in SELECTION_TASKS)
    return (*SELECTION_TASKS, *(group for group in spoken if group in present))


def load_paired_items(path):
    """The rows of `dev_paired.jsonl` (or of `dev_spoken_control.jsonl`), with `subset`
    ("clean" or "degraded") and `group` (the analysis group, see the module docstring).

    Fails when a column is missing, an item id repeats, or a unit has two rows for the same
    condition in the same subset and group (the metrics pair the conditions of a unit one to
    one).
    """
    path = Path(path)
    records, broken = read_jsonl(path)
    if broken or not records:
        raise ValueError(f"{path}: {len(records)} rows, {broken} broken lines")
    items = pd.DataFrame(records)
    missing = [column for column in ITEM_COLUMNS if column not in items]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if items["item_id"].duplicated().any():
        raise ValueError(f"{path}: repeated item ids")
    items["subset"] = np.where(items["degraded"].isna(), "clean", "degraded")
    channels = items["channel"] if "channel" in items else [None] * len(items)
    items["group"] = [group_of(task, channel) for task, channel in zip(items["task"], channels)]
    key = ["group", "subset", "unit_id", "condition"]
    if items.duplicated(key).any():
        raise ValueError(f"{path}: a unit has two rows for one condition")
    if (items.groupby(["group", "unit_id"])["clip_id"].nunique() > 1).any():
        raise ValueError(f"{path}: a unit spans two clips")
    return items


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_run_records(run_dir):
    """Every record of a run folder (<task>/<condition>/records.jsonl) as one table."""
    records = []
    for task in TASKS:
        for condition in CONDITIONS:
            records += read_jsonl(Path(run_dir) / task / condition / "records.jsonl")[0]
    if not records:
        raise ValueError(f"{run_dir} has no records")
    return pd.DataFrame(records)


def predicted_answers(records, rule="score"):
    """The answer of each record by one rule: the best candidate by score, or the parsed
    greedy generation (None when it names no single label)."""
    column = RULES[rule]
    if column not in records or records[column].isna().any():
        raise ValueError(f"the run has no `{column}` for every record (rule {rule})")
    if rule == "score":
        return list(records[column])
    return [parse_answer(text, task)[0] for text, task in zip(records[column], records["task"])]


def compare_key(label, text=None):
    """What an answer is compared by with another answer of the same unit (the irrelevant one
    or the spoken control against the neutral one): its label or, when it names none (a greedy
    generation; `label` None, or the NaN a table turns it into), its text normalized as in
    `lwim.eval.parsing`.

    Two answers differ iff their keys do: two labels that differ, a label against none, or two
    texts without a label that differ. Having no label is not a change by itself: a model that
    writes the same words twice gave the same answer. `text` is only read without a label.
    """
    if label is None or pd.isna(label):
        if text is None:
            raise ValueError("an answer without a label is compared by its text, and it has none")
        return f"text:{normalize_answer(text)}"
    return f"label:{label}"


def join_records(records, items, rule="score"):
    """The records joined to their rows by item id, with `pred`, `compare_key` and `correct`.

    Fails when a record is not in the items file or disagrees with its row on task,
    condition or answer: the run was made on another file.
    """
    unknown = set(records["item_id"]) - set(items["item_id"])
    if unknown:
        raise ValueError(f"{len(unknown)} records are not in the items file, e.g. {min(unknown)}")
    if records["item_id"].duplicated().any():
        raise ValueError("the run has two records for one item")
    pred = predicted_answers(records, rule)
    # The keys are made from the list, before it enters the table: there a missing label
    # becomes NaN, and NaN != NaN would make two answers without a label always differ.
    texts = [None] * len(records) if rule == "score" else records[RULES[rule]]
    keys = [compare_key(label, text) for label, text in zip(pred, texts)]
    records = records.assign(pred=pred, compare_key=keys)
    joined = records[["item_id", "task", "condition", "gt", "pred", "compare_key"]].merge(
        items[["item_id", "task", "condition", "answer", "unit_id", "clip_id", "subset", "group"]],
        on="item_id",
        suffixes=("", "_item"),
    )
    for column, item_column in (("task", "task_item"), ("condition", "condition_item")):
        if (joined[column] != joined[item_column]).any():
            raise ValueError(f"records and items disagree on {column}")
    if (joined["gt"] != joined["answer"]).any():
        raise ValueError("records and items disagree on the answer")
    joined["correct"] = joined["pred"] == joined["gt"]
    return joined.drop(columns=["task_item", "condition_item", "answer"])


def unit_arrays(joined, group, subset):
    """Per unit of one group (a task, or a task with a channel suffix) and subset: whether each
    condition is present and right, and whether the irrelevant answer differs from the neutral
    one (by `compare_key`; a unit without one of the two is no flip). Units sorted by id."""
    frame = joined[(joined["group"] == group) & (joined["subset"] == subset)]
    units = sorted(frame["unit_id"].unique())
    correct = frame.pivot(index="unit_id", columns="condition", values="correct")
    keys = frame.pivot(index="unit_id", columns="condition", values="compare_key")
    correct = correct.reindex(index=units, columns=list(CONDITIONS))
    keys = keys.reindex(index=units, columns=list(CONDITIONS))
    clips = frame.groupby("unit_id")["clip_id"].first().reindex(units)
    arrays = {"units": np.array(units, dtype=object), "clips": clips.to_numpy(dtype=object)}
    for condition in CONDITIONS:
        arrays[f"present_{condition}"] = correct[condition].notna().to_numpy()
        arrays[f"correct_{condition}"] = correct[condition].eq(True).to_numpy(dtype=bool)
    both = arrays["present_neutral"] & arrays["present_irrelevant"]
    flips = [n != i for n, i in zip(keys["neutral"], keys["irrelevant"])]
    arrays["flip"] = np.array(flips, dtype=bool) & both
    return arrays


def take_units(arrays, units):
    """The arrays restricted to the given unit ids, in that order."""
    position = {unit: i for i, unit in enumerate(arrays["units"])}
    chosen = np.array([position[unit] for unit in units], dtype=int)
    taken = {key: value[chosen] for key, value in arrays.items() if key not in ("units",)}
    taken["units"] = np.array(list(units), dtype=object)
    return taken


def rate(hits, mask, weights):
    """100 * sum(w * (hits & mask)) / sum(w * mask) along the last axis, NaN where the weighted
    mask is empty, and the weighted size of the mask. `weights` counts each unit (1 for the
    point estimate, the number of times its clip was drawn for a resample)."""
    n = (weights * mask).sum(axis=-1)
    k = (weights * (hits & mask)).sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.where(n > 0, 100.0 * k / np.maximum(n, 1), np.nan)
    return value, n


def metrics_at(arrays, weights):
    """Every metric with its number of units, with each unit counted `weights` times: shape
    (n,) of ones gives the point estimates, shape (n_boot, n) one value per resample."""
    present = {c: arrays[f"present_{c}"] for c in CONDITIONS}
    right = {c: arrays[f"correct_{c}"] for c in CONDITIONS}
    w = weights
    metrics = {}
    for condition in CONDITIONS:
        metrics[f"acc_{condition}"], metrics[f"n_acc_{condition}"] = rate(
            right[condition], present[condition], w
        )
    neutral_right = present["neutral"] & right["neutral"]
    neutral_wrong = present["neutral"] & ~right["neutral"]
    metrics["rescue"], metrics["n_rescue"] = rate(
        right["faithful"], neutral_wrong & present["faithful"], w
    )
    metrics["harm"], metrics["n_harm"] = rate(
        ~right["faithful"], neutral_right & present["faithful"], w
    )
    metrics["corruption"], metrics["n_corruption"] = rate(
        ~right["adversarial"], neutral_right & present["adversarial"], w
    )
    both = present["neutral"] & present["irrelevant"]
    metrics["irrelevant_flips"], metrics["n_irrelevant_flips"] = rate(arrays["flip"], both, w)
    with_both = np.minimum(metrics["n_acc_faithful"], metrics["n_acc_adversarial"])
    for key, pi in PIS.items():
        metrics[key] = pi * metrics["acc_faithful"] + (1 - pi) * metrics["acc_adversarial"]
        metrics[f"n_{key}"] = with_both
    return metrics


def ones(arrays):
    """Weights of the point estimate: every unit once."""
    return np.ones(len(arrays["units"]))


def resample_weights(clips, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """(n_boot, n_units) weights of the bootstrap clustered by clip: in each resample, the
    clips are drawn with replacement and every unit counts as often as its clip was drawn."""
    labels, codes = np.unique(np.asarray(clips, dtype=str), return_inverse=True)
    draws = np.random.default_rng(seed).integers(0, len(labels), (n_boot, len(labels)))
    counts = np.zeros((n_boot, len(labels)))
    np.add.at(counts, (np.arange(n_boot)[:, None], draws), 1)
    return counts[:, codes]


def task_seed(group, seed=BOOTSTRAP_SEED):
    """The random stream of a group: independent draws across tasks and channels."""
    return seed + GROUPS.index(group)


def percentile_interval(values):
    """2.5% and 97.5% percentiles, ignoring NaN resamples; [None, None] if all are NaN."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if not len(values):
        return [None, None]
    return [float(q) for q in np.percentile(values, [2.5, 97.5])]


def as_number(value):
    """A Python int or float, with NaN as None, for JSON."""
    if isinstance(value, np.integer | int):
        return int(value)
    value = float(value)
    return None if math.isnan(value) else value


def subset_metrics(arrays, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """{"n_units", "point": {metric and n_<metric>}, "interval": {metric: [low, high]}}."""
    n = len(arrays["units"])
    report = {"n_units": n, "point": {}, "interval": {}}
    if not n:
        report["point"] = {key: None for key in METRIC_KEYS}
        report["interval"] = {key: [None, None] for key in METRIC_KEYS}
        return report
    point = metrics_at(arrays, ones(arrays))
    draws = metrics_at(arrays, resample_weights(arrays["clips"], n_boot, seed))
    report["point"] = {key: as_number(value) for key, value in point.items()}
    report["interval"] = {key: percentile_interval(draws[key]) for key in METRIC_KEYS}
    return report


def paired_difference(run_arrays, base_arrays, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """Run minus baseline on the units both have: point difference and 95% interval, with
    the same resampled units for both runs."""
    common = sorted(set(run_arrays["units"]) & set(base_arrays["units"]))
    report = {"n_units": len(common), "run": {}, "base": {}, "diff": {}, "interval": {}}
    if not common:
        return report
    run, base = take_units(run_arrays, common), take_units(base_arrays, common)
    run_point, base_point = metrics_at(run, ones(run)), metrics_at(base, ones(base))
    draws = resample_weights(run["clips"], n_boot, seed)
    run_draws, base_draws = metrics_at(run, draws), metrics_at(base, draws)
    for key in METRIC_KEYS:
        report["run"][key] = as_number(run_point[key])
        report["base"][key] = as_number(base_point[key])
        report["diff"][key] = as_number(run_point[key] - base_point[key])
        report["interval"][key] = percentile_interval(run_draws[key] - base_draws[key])
    for key in METRIC_KEYS:
        report["run"][f"n_{key}"] = as_number(run_point[f"n_{key}"])
        report["base"][f"n_{key}"] = as_number(base_point[f"n_{key}"])
    return report


def selection_scores(task_arrays, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED, groups=SELECTION_TASKS):
    """Mean over the selection groups (AQA and SER, plus their spoken groups when the file has
    that channel) of acc_pi50 and acc_pi80 on clean units, with a 95% interval (clips resampled
    within each group, the same draws as `subset_metrics`)."""
    scores = {}
    per_task_point, per_task_draws = [], []
    for task in groups:
        arrays = task_arrays.get(task)
        if arrays is None or not len(arrays["units"]):
            return {key: {"point": None, "interval": [None, None]} for key in PIS}
        per_task_point.append(metrics_at(arrays, ones(arrays)))
        weights = resample_weights(arrays["clips"], n_boot, task_seed(task, seed))
        per_task_draws.append(metrics_at(arrays, weights))
    for key in PIS:
        point = np.mean([metrics[key] for metrics in per_task_point])
        draws = np.mean([metrics[key] for metrics in per_task_draws], axis=0)
        scores[key] = {"point": as_number(point), "interval": percentile_interval(draws)}
    return scores


def run_metrics(joined, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED, groups=None):
    """{"tasks": {group: {subset: subset_metrics}}, "selection_groups", "selection_scores"} of
    one run. The keys of "tasks" are the tasks, and with a spoken channel also `<task>-spoken`.
    `groups` are the selection groups; by default AQA and SER plus the spoken groups the
    records have (pass `selection_groups(items["group"])` so that a run missing a spoken group
    gets no selection score instead of a score over fewer groups)."""
    tasks, clean = {}, {}
    for group in GROUPS:
        if not (joined["group"] == group).any():
            continue
        tasks[group] = {}
        for subset in SUBSETS:
            arrays = unit_arrays(joined, group, subset)
            tasks[group][subset] = subset_metrics(arrays, n_boot, task_seed(group, seed))
            if subset == "clean":
                clean[group] = arrays
    groups = selection_groups(joined["group"]) if groups is None else tuple(groups)
    return {
        "tasks": tasks,
        "selection_groups": list(groups),
        "selection_scores": selection_scores(clean, n_boot, seed, groups),
    }


def paired_run_differences(joined_run, joined_base, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """{group: {subset: paired_difference}} for the groups both runs cover."""
    report = {}
    for group in GROUPS:
        if not ((joined_run["group"] == group).any() and (joined_base["group"] == group).any()):
            continue
        report[group] = {
            subset: paired_difference(
                unit_arrays(joined_run, group, subset),
                unit_arrays(joined_base, group, subset),
                n_boot,
                task_seed(group, seed),
            )
            for subset in SUBSETS
        }
    return report


def candidate_entry(name, metrics):
    """Scores, harm per selection group, pooled harm and validity of one candidate (point
    estimates). The pooled harm weighs each group's harm by its number of units (n_harm); the
    groups are `metrics["selection_groups"]` (AQA and SER when absent)."""
    scores = metrics["selection_scores"]
    entry = {
        "name": name,
        "acc_pi50": scores["acc_pi50"]["point"],
        "acc_pi80": scores["acc_pi80"]["point"],
        "harm": {},
        "harm_pooled": None,
        "valid": True,
        "reasons": [],
    }
    harmed, n_total = 0.0, 0
    for task in metrics.get("selection_groups", SELECTION_TASKS):
        clean = metrics["tasks"].get(task, {}).get("clean")
        harm = None if clean is None else clean["point"]["harm"]
        entry["harm"][task] = harm
        if harm is None:
            entry["valid"] = False
            entry["reasons"].append(f"no harm estimate in {task}")
            continue
        n = clean["point"]["n_harm"]
        harmed += harm * n / 100
        n_total += n
    if entry["valid"]:
        pooled = 100 * harmed / n_total
        entry["harm_pooled"] = pooled
        if pooled > HARM_LIMIT + TOLERANCE:
            entry["valid"] = False
            entry["reasons"].append(f"pooled AQA+SER harm {pooled:.2f} > {HARM_LIMIT:g}")
    if entry["acc_pi50"] is None or entry["acc_pi80"] is None:
        entry["valid"] = False
        entry["reasons"].append("no selection score")
    return entry


def select_candidate(candidates):
    """Apply the selection rule to {name: run_metrics}.

    Returns {"candidates": [entry], "outcome", "winner", "tied"}; outcome is "winner",
    "no_valid_candidate" or "tie" (equal mean acc_pi50 and acc_pi80: no winner, the rule does
    not break it further).
    """
    entries = [candidate_entry(name, metrics) for name, metrics in candidates.items()]
    valid = [entry for entry in entries if entry["valid"]]
    result = {"candidates": entries, "outcome": "no_valid_candidate", "winner": None, "tied": []}
    if not valid:
        return result
    best50 = max(entry["acc_pi50"] for entry in valid)
    top = [e for e in valid if math.isclose(e["acc_pi50"], best50, rel_tol=0, abs_tol=TOLERANCE)]
    best80 = max(entry["acc_pi80"] for entry in top)
    top = [e for e in top if math.isclose(e["acc_pi80"], best80, rel_tol=0, abs_tol=TOLERANCE)]
    if len(top) > 1:
        result.update(outcome="tie", tied=[entry["name"] for entry in top])
    else:
        result.update(outcome="winner", winner=top[0]["name"])
    return result


def degradation_check(metrics):
    """Per task: neutral accuracy on clean and degraded units, the drop, and whether it reaches
    MIN_DEGRADATION_DROP (spec item 5; meant for the base model's run on dev_paired)."""
    report = {}
    for task, subsets in metrics["tasks"].items():
        clean = subsets["clean"]["point"].get("acc_neutral")
        degraded = subsets["degraded"]["point"].get("acc_neutral")
        drop = None if clean is None or degraded is None else clean - degraded
        report[task] = {
            "clean": clean,
            "degraded": degraded,
            "drop": drop,
            "passes": None if drop is None else drop >= MIN_DEGRADATION_DROP - TOLERANCE,
        }
    return report


def control_flips(control_joined, paired_joined):
    """Per task, the fraction of units whose answer with the control sentence spoken after the
    clip differs (by `compare_key`) from the neutral answer on the clean written unit (0 to 1;
    the sentence says nothing about the clip, so a flip is the speech alone moving the model).

    `control_joined` is `join_records` of a run on `dev_spoken_control.jsonl` (condition
    neutral, one row per unit); `paired_joined` that of the same model on `dev_paired.jsonl`,
    by the same rule. Only the units both have count, and a task with none maps to None.
    """
    written = paired_joined[
        (paired_joined["group"].isin(TASKS))
        & (paired_joined["subset"] == "clean")
        & (paired_joined["condition"] == "neutral")
    ]
    control = control_joined[control_joined["condition"] == "neutral"]
    flips = {}
    for task in TASKS:
        under_control = control[control["task"] == task].set_index("unit_id")["compare_key"]
        if under_control.empty:
            continue
        base = written[written["task"] == task].set_index("unit_id")["compare_key"]
        units = sorted(set(base.index) & set(under_control.index))
        flips[task] = (
            float(np.mean([base[u] != under_control[u] for u in units])) if units else None
        )
    return flips


def describe_source(manifest):
    """(training run, checkpoint) from the manifest's model source: ("base", None) for the
    base model, else the two last parts of outputs/ft/<run>/<final|checkpoint-N>."""
    source = (manifest or {}).get("settings", {}).get("model_source")
    if not source:
        return None, None
    if source == "base":
        return "base", None
    path = Path(source.split(":", 1)[1])
    return path.parent.name, path.name


def read_manifest(run_dir):
    path = Path(run_dir) / "manifest.json"
    return json.loads(path.read_text()) if path.exists() else None
