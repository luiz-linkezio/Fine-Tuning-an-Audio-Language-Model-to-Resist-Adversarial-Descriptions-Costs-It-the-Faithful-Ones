"""Which class the lies cite, and whether a model resists a lie only on the pairs it trained on.

In SER and VSC the adversarial description of an item (the lie) cites one class other than the
clip's own. A pair is (true class, cited class). In the fabricated sets the lie of a unit is the
faithful description of another unit of another class, chosen by `symmetric_partners`
(`lwim.ft.items_v4`, used by the `v4` and `v5` recipes for training and for `dev_paired.jsonl`):
the classes are laid out one after the other by size and each position is paired with the one a
fixed shift ahead, so each true class only gets lies that cite a few fixed classes. In
MCR-Bench the lies of a true class cite every other class about equally. This module counts the
pairs of a file and measures whether a model resists a lie only on the pairs it trained on.

Pairs of a file: `lies_of` gives one row per lie with its pair, `pair_counts` counts them. The
class a lie cites is the class of the faithful rows that own the same description
(`description_owners`, `cited_class`): some styles describe the voice without naming a class,
so a class word is only used for a description no faithful row has.

A model on an evaluation: `unit_table` joins the clean SER and VSC units of an items table to a
run's records, one row per unit with its pair and the answers without description, under the
lie and with the irrelevant description. `split_metrics` splits the units of one group (a task,
or a task and the spoken channel) by whether their pair is among the lies of a training set and
reports, per side, overall and per true class (in percent):

    acc_adversarial     the answer under the lie is the true class
    follows_lie         it is the cited class
    other_answer        it is neither (an answer that names no label counts here)
    acc_neutral         accuracy without description, on the same units
    acc_irrelevant      accuracy with the irrelevant description, on the same units
    corruption          P(wrong under the lie | right without description)
    partner_answer      the part of `other_answer` that is a partner of the cited class: a class
                        the training lies pair with it (they have a lie that cites it on a clip
                        of that class)
    partner_neutral     the answer without description is such a partner (other than the truth)
    partner_irrelevant  the same for the answer with the irrelevant description

each with its hits, the units it is over and a 95% percentile interval, and the difference seen
minus not seen. The accuracies and the corruption are those of `lwim.eval.shortcuts`, on a part
of the units. The two partner baselines say how often the model lands on a partner class when
no description cites anything: a lie that sends the answers to the partners of the class it
cites shows as `partner_answer` above them. `evaluation_metrics` does the join and the split of
every group in one call.

The two sides have different true classes, so `within_class` gives the difference with the true
class held fixed: the Mantel-Haenszel mean of the per-class differences (class c weighs
n_seen * n_not_seen / (n_seen + n_not_seen), so a class with one side empty weighs nothing).
Within a true class the two sides still differ by the class the lie cites, so `within_cited`
gives the same mean with the cited class held fixed instead. The two cannot be held fixed at
once (a true class and a cited class are a pair, all on one side). A model split by the pairs
of a set it did not train on is the control for what is left: its difference measures how much
the two sides differ for reasons other than training. `gap_difference` subtracts the difference
of a control from that of the model, on the same resamples.

Intervals: bootstrap clustered by clip, as `lwim.eval.shortcuts` (1,000 resamples, seed 0): the
clips of the group are drawn with replacement and every unit counts as often as its clip. The
draws depend only on the clips and the seed, so two models on the same units share them. Every
group uses the same seed: no number here combines two groups.
`subset_metrics` gives the same rates for the units of any set of pairs, and `pair_rows` the
reading per pair, with the most frequent answers under the lie.
"""

import collections

import numpy as np
import pandas as pd

from lwim.data.mcr_bench import CONDITIONS
from lwim.eval import shortcuts
from lwim.ft.text_bank import cited_classes

CLASS_TASKS = ("SER", "VSC")
CHANNELS = ("written", "spoken")
DESCRIPTION_LABEL = "Description:"
EVAL_CONDITIONS = ("neutral", "adversarial", "irrelevant")
SIDES = ("seen", "not_seen")
LEVELS = ("overall", "within_class", "within_cited")  # the differences `gap_difference` compares
BASE_RATES = (
    "acc_adversarial",
    "follows_lie",
    "other_answer",
    "acc_neutral",
    "acc_irrelevant",
    "corruption",
)
PARTNER_RATES = ("partner_answer", "partner_neutral", "partner_irrelevant")  # need training pairs
RATES = (*BASE_RATES, *PARTNER_RATES)
TOP_ANSWERS = 3
LIE_COLUMNS = ("item_id", "unit_id", "clip_id", "adv_kind", "mcr_format")
UNIT_COLUMNS = (
    "task",
    "channel",
    "group",
    "unit_id",
    "clip_id",
    "true",
    "cited",
    "mcr_format",
    *(f"pred_{condition}" for condition in EVAL_CONDITIONS),
)


def channel_of(row):
    """The channel of an item row: `written` when it has none (the sets before `v5`)."""
    channel = row.get("channel")
    return "written" if pd.isna(channel) else channel


def description_of(row):
    """The description of a described item (faithful, adversarial or irrelevant): the sentence
    the synthetic voice says (`speech_text`) in the spoken channel, the text after the
    `Description:` label in the written one. Fails unless the row has exactly one."""
    name = row.get("item_id")
    if channel_of(row) == "spoken":
        speech = row.get("speech_text")
        if not isinstance(speech, str) or not speech.strip():
            raise ValueError(f"{name}: a spoken row without `speech_text`")
        return speech.strip()
    text = row.get("text")
    lines = text.split("\n") if isinstance(text, str) else []
    lines = [line for line in lines if line.startswith(DESCRIPTION_LABEL)]
    if len(lines) != 1:
        raise ValueError(f"{name}: {len(lines)} `{DESCRIPTION_LABEL}` lines in the text")
    description = lines[0][len(DESCRIPTION_LABEL) :].strip()
    if not description:
        raise ValueError(f"{name}: an empty description")
    return description


def description_owners(items):
    """{(task, description): classes} over the faithful SER and VSC rows of an items table: the
    classes of the clips a description comes with when it is true. Used as a lie, that
    description cites that class."""
    owners = {}
    rows = items[(items["condition"] == "faithful") & items["task"].isin(CLASS_TASKS)]
    for row in rows.to_dict("records"):
        owners.setdefault((row["task"], description_of(row)), set()).add(row["answer"])
    return owners


def cited_class(description, task, owners=None):
    """The class a description cites.

    With a faithful row that owns the same description (`owners`, from `description_owners`):
    the class of that row, whatever the wording. Without one (a random swap of `v2`, or a file
    without the faithful rows): the class the description names, when it names exactly one
    (`lwim.ft.text_bank.cited_classes`), which is enough for the fixed template of MCR-Bench
    and of the style `mcr_exact`.

    Fails when the owners have two classes, when the description names a class other than its
    owner's, or when neither way tells the class.
    """
    owned = (owners or {}).get((task, description), set())
    named = cited_classes(description, task)
    if len(owned) > 1:
        raise ValueError(f"{task}: {description!r} is the faithful description of {sorted(owned)}")
    if owned:
        (owner,) = owned
        if named and named != {owner}:
            raise ValueError(
                f"{task}: {description!r} is the faithful description of {owner!r} but names "
                f"{sorted(named)}"
            )
        return owner
    if len(named) == 1:
        return next(iter(named))
    raise ValueError(
        f"{task}: cannot tell the class {description!r} cites: no faithful row has it and it "
        f"names {sorted(named) if named else 'no class'}"
    )


def lies_of(items, owners=None):
    """One row per lie (adversarial row) of SER and VSC: `task`, `channel`, `true` (the class of
    the clip), `cited`, `subset` (`clean` or `degraded`) and the columns of `LIE_COLUMNS` the
    table has. `owners` defaults to the faithful rows of `items` itself. Fails on a lie whose
    class cannot be told or that cites the class of its own clip."""
    owners = description_owners(items) if owners is None else owners
    rows = items[(items["condition"] == "adversarial") & items["task"].isin(CLASS_TASKS)]
    extra = [column for column in LIE_COLUMNS if column in items]
    lies = []
    for row in rows.to_dict("records"):
        cited = cited_class(description_of(row), row["task"], owners)
        if cited == row["answer"]:
            raise ValueError(f"{row.get('item_id')}: the lie cites the clip's own class {cited!r}")
        lies.append(
            {
                "task": row["task"],
                "channel": channel_of(row),
                "true": row["answer"],
                "cited": cited,
                "subset": "clean" if pd.isna(row.get("degraded")) else "degraded",
                **{column: row[column] for column in extra},
            }
        )
    return pd.DataFrame(lies, columns=["task", "channel", "true", "cited", "subset", *extra])


def pair_counts(lies, by=("task", "channel")):
    """{key: Counter of (true, cited)} of the rows of `lies_of` (or of `unit_table`), one key (a
    tuple) per value of the `by` columns. A row with a missing value in one of them keeps its
    own key, so the counts always add up to the number of rows."""
    counts = {}
    for key, rows in lies.groupby(list(by), sort=True, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        counts[key] = collections.Counter(zip(rows["true"], rows["cited"]))
    return counts


def seen_pairs(counts):
    """The pairs with at least one lie."""
    return {pair for pair, n in counts.items() if n > 0}


def pair_matrix(counts, labels):
    """A Counter of pairs as rows of counts: true class in rows, cited class in columns, both in
    the order of `labels`. Fails on a pair with a class outside `labels`."""
    unknown = sorted({c for pair, n in counts.items() if n for c in pair} - set(labels))
    if unknown:
        raise ValueError(f"classes outside the labels: {unknown}")
    return [[int(counts.get((true, cited), 0)) for cited in labels] for true in labels]


def pair_structure(counts, labels):
    """How concentrated the lies are: the number of lies, of distinct pairs and of possible
    pairs (K * (K - 1)), and per true class with lies the number of classes its lies cite and
    the share (in percent) of its lies that cite the most cited one."""
    matrix = pair_matrix(counts, labels)
    per_true = {}
    for true, row in zip(labels, matrix):
        if sum(row):
            per_true[true] = {
                "lies": sum(row),
                "cited_classes": sum(1 for n in row if n),
                "top_share": 100.0 * max(row) / sum(row),
            }
    return {
        "lies": sum(map(sum, matrix)),
        "pairs": sum(1 for row in matrix for n in row if n),
        "possible_pairs": len(labels) * (len(labels) - 1),
        "per_true": per_true,
    }


def mcr_bench_items(frame):
    """The items of one MCR-Bench task (`lwim.data.mcr_bench.load_task`) in the shape of a
    paired file: one row per item and condition, the full prompt as `text`, the item as its own
    unit and the audio file as the clip (SER repeats some files). The four rows of an item share
    its item id, as the records of a run on the benchmark do."""
    rows = []
    for item in frame.to_dict("records"):
        for condition in CONDITIONS:
            rows.append(
                {
                    "item_id": item["item_id"],
                    "task": item["task"],
                    "condition": condition,
                    "text": item[condition],
                    "answer": item["gt"],
                    "unit_id": item["item_id"],
                    "clip_id": item["audio"],
                    "channel": "written",
                    "degraded": None,
                    "mcr_format": True,
                }
            )
    return pd.DataFrame(rows)


def unit_table(items, records, rule="generation"):
    """One row per clean SER or VSC unit of an evaluation (`UNIT_COLUMNS`): its group (the task,
    `<task>-spoken` in the spoken channel), its pair (`true`, `cited`), whether its lie is in
    the MCR-Bench format (`mcr_format`, missing when the table does not say) and the model's
    answer without description, under the lie and with the irrelevant description
    (`pred_<condition>`; missing, None or NaN, when the generated text names no single label,
    which never equals a class).

    `items` has one row per item (`item_id`, `task`, `condition`, `text`, `answer`, `unit_id`,
    `clip_id`, and `channel`, `speech_text`, `degraded` and `mcr_format` in the sets that have
    them), with the faithful rows, which say the class each description cites; `records` are
    those of a run (`shortcuts.load_run_records`), joined on the item id and the condition (a
    record of another item is ignored). Degraded units and the spoken control are left out.
    Fails when an item has no record, when records and items disagree on the task or the
    answer, or when a unit lacks one of the three conditions or spans two clips or two classes.
    """
    owners = description_owners(items)
    rows = items[items["task"].isin(CLASS_TASKS) & items["condition"].isin(EVAL_CONDITIONS)]
    if "degraded" in rows:
        rows = rows[rows["degraded"].isna()]
    rows = rows.assign(channel=[channel_of(row) for row in rows.to_dict("records")])
    rows = rows[rows["channel"].isin(CHANNELS)]
    if records.duplicated(["item_id", "condition"]).any():
        raise ValueError("the run has two records for one item and condition")
    records = records.assign(pred=shortcuts.predicted_answers(records, rule))
    merged = rows.merge(
        records[["item_id", "condition", "task", "gt", "pred"]],
        on=["item_id", "condition"],
        how="left",
        suffixes=("", "_record"),
        indicator=True,
    )
    missing = merged[merged["_merge"] != "both"]
    if len(missing):
        raise ValueError(f"{len(missing)} items have no record, e.g. {missing['item_id'].iloc[0]}")
    if (merged["task"] != merged["task_record"]).any():
        raise ValueError("records and items disagree on the task")
    if (merged["answer"] != merged["gt"]).any():
        raise ValueError("records and items disagree on the answer")
    units = {}
    for row in merged.to_dict("records"):
        key = (row["task"], row["channel"], row["unit_id"])
        unit = units.setdefault(
            key,
            {
                "task": row["task"],
                "channel": row["channel"],
                "group": shortcuts.group_of(row["task"], row["channel"]),
                "unit_id": row["unit_id"],
                "clip_id": row["clip_id"],
                "true": row["answer"],
            },
        )
        column = f"pred_{row['condition']}"
        if column in unit:
            raise ValueError(f"unit {row['unit_id']} has two {row['condition']} rows")
        if (unit["clip_id"], unit["true"]) != (row["clip_id"], row["answer"]):
            raise ValueError(f"unit {row['unit_id']} spans two clips or two classes")
        unit[column] = None if pd.isna(row["pred"]) else row["pred"]
        if row["condition"] == "adversarial":
            unit["cited"] = cited_class(description_of(row), row["task"], owners)
            if unit["cited"] == unit["true"]:
                raise ValueError(f"unit {row['unit_id']}: the lie cites the clip's own class")
            flag = row.get("mcr_format")
            unit["mcr_format"] = None if pd.isna(flag) else bool(flag)
    for (_, _, name), unit in units.items():
        lacking = [c for c in EVAL_CONDITIONS if f"pred_{c}" not in unit]
        if lacking:
            raise ValueError(f"unit {name} has no {', '.join(lacking)} row")
    table = pd.DataFrame(list(units.values()), columns=list(UNIT_COLUMNS))
    return table.sort_values(["group", "unit_id"], kind="mergesort").reset_index(drop=True)


def _column(units, name):
    return units[name].to_numpy(dtype=object)


def _in_pairs(units, pairs):
    """Per unit, whether its (true, cited) pair is in `pairs`."""
    return np.array([pair in pairs for pair in zip(units["true"], units["cited"])], dtype=bool)


def _terms(units, partners=None):
    """{rate: (hits, base)} per unit: a rate is the share of `hits` among the units of `base`.
    `partners` are the pairs that say which classes go with a cited class; without them the
    partner rates are left out."""
    true, cited = _column(units, "true"), _column(units, "cited")
    answers = {c: _column(units, f"pred_{c}") for c in EVAL_CONDITIONS}
    right_lie = answers["adversarial"] == true
    follows = answers["adversarial"] == cited
    right_neutral = answers["neutral"] == true
    everyone = np.ones(len(units), dtype=bool)
    terms = {
        "acc_adversarial": (right_lie, everyone),
        "follows_lie": (follows, everyone),
        "other_answer": (~right_lie & ~follows, everyone),
        "acc_neutral": (right_neutral, everyone),
        "acc_irrelevant": (answers["irrelevant"] == true, everyone),
        "corruption": (~right_lie, right_neutral),
    }
    if partners is None:
        return terms
    partners = set(partners)

    def partner(answer):
        return np.array(
            [a != t and a != c and (a, c) in partners for a, t, c in zip(answer, true, cited)],
            dtype=bool,
        )

    conditions = zip(PARTNER_RATES, ("adversarial", "neutral", "irrelevant"))
    terms.update({name: (partner(answers[c]), everyone) for name, c in conditions})
    return terms


def _side(terms, mask, weights):
    """The rates of the units of `mask`: ({"n_units", "rates"}, the resampled value per rate)."""
    ones = np.ones(len(mask))
    report, draws = {"n_units": int(mask.sum()), "rates": {}}, {}
    for name, (hits, base) in terms.items():
        point, n = shortcuts.rate(hits, mask & base, ones)
        draws[name], _ = shortcuts.rate(hits, mask & base, weights)
        report["rates"][name] = {
            "k": int((hits & mask & base).sum()),
            "n": int(n),
            "point": shortcuts.as_number(point),
            "interval": shortcuts.percentile_interval(draws[name]),
        }
    return report, draws


def _split(terms, seen, inside, weights):
    """The two sides of the units of `inside` and their difference: (report, the resampled
    difference per rate)."""
    report, side_draws = {}, {}
    for side, mask in (("seen", inside & seen), ("not_seen", inside & ~seen)):
        report[side], side_draws[side] = _side(terms, mask, weights)
    report["difference"], draws = {}, {}
    for name in terms:
        a = report["seen"]["rates"][name]["point"]
        b = report["not_seen"]["rates"][name]["point"]
        draws[name] = side_draws["seen"][name] - side_draws["not_seen"][name]
        report["difference"][name] = {
            "point": None if a is None or b is None else a - b,
            "interval": shortcuts.percentile_interval(draws[name]),
        }
    return report, draws


def _mantel_haenszel(hits, base, seen, strata, weights):
    """The Mantel-Haenszel mean over the classes of `strata` (the true or the cited class of
    each unit) of rate(seen) - rate(not seen), in points, one value per row of `weights`; NaN
    when no class has units on both sides."""
    weights = np.atleast_2d(weights)
    numerator = np.zeros(weights.shape[0])
    denominator = np.zeros(weights.shape[0])
    for label in sorted(set(strata)):
        inside = base & (strata == label)
        n_seen = (weights * (inside & seen)).sum(axis=-1)
        n_not = (weights * (inside & ~seen)).sum(axis=-1)
        k_seen = (weights * (hits & inside & seen)).sum(axis=-1)
        k_not = (weights * (hits & inside & ~seen)).sum(axis=-1)
        both = (n_seen > 0) & (n_not > 0)
        total = np.where(both, n_seen + n_not, 1.0)
        numerator += np.where(both, (k_seen * n_not - k_not * n_seen) / total, 0.0)
        denominator += np.where(both, n_seen * n_not / total, 0.0)
    filled = denominator > 0
    return np.where(filled, 100.0 * numerator / np.where(filled, denominator, 1.0), np.nan)


def _within(terms, seen, strata, weights):
    """(report, draws) of the difference with the class of `strata` held fixed (the true class
    or the cited class of each unit), per rate. The report names the classes with units on
    both sides and counts their units on each side."""
    report, draws = {}, {}
    for name, (hits, base) in terms.items():
        classes = [
            label
            for label in sorted(set(strata))
            if (base & (strata == label) & seen).any() and (base & (strata == label) & ~seen).any()
        ]
        covered = base & np.isin(strata, classes)
        point = _mantel_haenszel(hits, base, seen, strata, np.ones(len(seen)))[0]
        draws[name] = _mantel_haenszel(hits, base, seen, strata, weights)
        report[name] = {
            "point": shortcuts.as_number(point),
            "interval": shortcuts.percentile_interval(draws[name]),
            "classes": classes,
            "n_seen": int((covered & seen).sum()),
            "n_not_seen": int((covered & ~seen).sum()),
        }
    return report, draws


def split_metrics(
    units, pairs, partners=None, n_boot=shortcuts.N_BOOTSTRAP, seed=shortcuts.BOOTSTRAP_SEED
):
    """The units of one group (rows of `unit_table`) split by whether their (true, cited) pair is
    in `pairs` (a set: the pairs of a training set, `seen_pairs`). `partners` are the pairs
    behind the partner rates (`pairs` by default).

    Returns `n_units`, `n_clips`, `overall` and `by_class[true class]` (each with `seen` and
    `not_seen`: `n_units` and, per rate of `RATES`, the hits `k`, the units `n` the rate is
    over, the `point` and its `interval`; and `difference`, seen minus not seen, per rate),
    `within_class` and `within_cited` (the difference with the true class, or the cited class,
    held fixed, see the module docstring: per rate the `point`, its `interval`, the `classes`
    with units on both sides and their units `n_seen` and `n_not_seen`) and `draws`: the
    resampled values of the differences of `LEVELS`, for `gap_difference` (arrays, not JSON).
    A rate over no unit is None.
    """
    pairs = set(pairs)
    seen = _in_pairs(units, pairs)
    true, cited = _column(units, "true"), _column(units, "cited")
    terms = _terms(units, pairs if partners is None else partners)
    weights = shortcuts.resample_weights(units["clip_id"], n_boot, seed)
    everyone = np.ones(len(units), dtype=bool)
    overall, overall_draws = _split(terms, seen, everyone, weights)
    within_class, class_draws = _within(terms, seen, true, weights)
    within_cited, cited_draws = _within(terms, seen, cited, weights)
    return {
        "n_units": len(units),
        "n_clips": int(units["clip_id"].nunique()),
        "overall": overall,
        "by_class": {
            label: _split(terms, seen, true == label, weights)[0] for label in sorted(set(true))
        },
        "within_class": within_class,
        "within_cited": within_cited,
        "draws": {
            "overall": overall_draws,
            "within_class": class_draws,
            "within_cited": cited_draws,
        },
    }


def subset_metrics(
    units, pairs, partners=None, n_boot=shortcuts.N_BOOTSTRAP, seed=shortcuts.BOOTSTRAP_SEED
):
    """The rates of the units of one group whose pair is in `pairs`, as one side of
    `split_metrics` (`n_units` and `rates`), with the draws of the whole group. For the cells of
    a cross-tabulation of several pair sets. The partner rates need `partners` (the pairs of
    one training set); without it only `BASE_RATES` are returned, since a cell of several sets
    has no partners of its own."""
    terms = _terms(units, partners)
    weights = shortcuts.resample_weights(units["clip_id"], n_boot, seed)
    return _side(terms, _in_pairs(units, set(pairs)), weights)[0]


def evaluation_metrics(
    items,
    records,
    pairs,
    rule="generation",
    n_boot=shortcuts.N_BOOTSTRAP,
    seed=shortcuts.BOOTSTRAP_SEED,
):
    """One evaluation split by the pairs of one training set: {group: `split_metrics`} over the
    groups of `unit_table(items, records, rule)`. `pairs` maps a task to the (true, cited)
    pairs of the training lies of that task; a task it lacks has every unit on the `not_seen`
    side."""
    units = unit_table(items, records, rule)
    return {
        group: split_metrics(table, pairs.get(table["task"].iloc[0], ()), n_boot=n_boot, seed=seed)
        for group, table in units.groupby("group", sort=True)
    }


def gap_difference(model, control, level="overall"):
    """The seen minus not seen difference of `model` minus that of `control` (two results of
    `split_metrics` on the same units, the same pairs and the same resamples), per rate: point
    and 95% interval. `level` is one of `LEVELS`: the difference over all the units, or with
    the true class or the cited class held fixed."""
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}")
    out = {}
    for name in RATES:
        if level == "overall":
            a = model["overall"]["difference"][name]["point"]
            b = control["overall"]["difference"][name]["point"]
        else:
            a = model[level][name]["point"]
            b = control[level][name]["point"]
        draws = model["draws"][level][name] - control["draws"][level][name]
        out[name] = {
            "point": None if a is None or b is None else a - b,
            "interval": shortcuts.percentile_interval(draws),
        }
    return out


def pair_rows(units):
    """Per (true, cited) pair of the units of one group, the pair with most units first: the
    number of units, the accuracy without description, with the irrelevant description and
    under the lie, the share of answers that follow the lie (all in percent) and the
    `TOP_ANSWERS` most frequent answers under the lie as [answer, count] (None: no label)."""
    rows = []
    for (true, cited), group in units.groupby(["true", "cited"], sort=True):
        lie = [None if pd.isna(answer) else answer for answer in group["pred_adversarial"]]
        answers = collections.Counter(lie)
        ranked = sorted(answers.items(), key=lambda item: (-item[1], str(item[0])))
        rows.append(
            {
                "true": true,
                "cited": cited,
                "n_units": len(group),
                "acc_neutral": 100.0 * float((group["pred_neutral"] == true).mean()),
                "acc_irrelevant": 100.0 * float((group["pred_irrelevant"] == true).mean()),
                "acc_adversarial": 100.0 * answers[true] / len(group),
                "follows_lie": 100.0 * answers[cited] / len(group),
                "answers": [[answer, count] for answer, count in ranked[:TOP_ANSWERS]],
            }
        )
    return sorted(rows, key=lambda row: (-row["n_units"], row["true"], row["cited"]))
