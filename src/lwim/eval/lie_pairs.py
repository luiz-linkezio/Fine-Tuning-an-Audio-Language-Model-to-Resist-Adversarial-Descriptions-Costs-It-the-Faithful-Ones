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

    acc_adversarial        the answer under the lie is the true class
    follows_lie            it is the cited class
    other_answer           it is neither (an answer that names no label counts here)
    acc_neutral            accuracy without description, on the same units
    acc_irrelevant         accuracy with the irrelevant description, on the same units
    corruption             P(wrong under the lie | right without description)
    rescued_by_lie         P(right under the lie | wrong without description)
    rescued_by_irrelevant  P(right with the irrelevant description | wrong without description),
                           the baseline of the rescue by the lie
    partner_answer         the part of `other_answer` that is a partner of the cited class: a
                           class the training lies pair with it (they have a lie that cites it
                           on a clip of that class)
    partner_neutral        the answer without description is such a partner (other than the
                           truth)
    partner_irrelevant     the same for the answer with the irrelevant description

each with its hits, the units it is over and a 95% percentile interval, and the difference seen
minus not seen. The accuracies and the corruption are those of `lwim.eval.shortcuts`, on a part
of the units (its `rescue` is another one, by the faithful description). A model that only
listened to the audio could not be rescued by a lie: a rescue by the lie above its baseline
means that the class the lie cites tells the model the class of the clip. The two partner
baselines say how often the model lands on a partner class when no description cites anything:
a lie that sends the answers to the partners of the class it cites shows as `partner_answer`
above them. `evaluation_metrics` does the join and the split of every group in one call.

The two sides have different true classes, so `within_class` gives the difference with the true
class held fixed: the Mantel-Haenszel mean of the per-class differences (class c weighs
n_seen * n_not_seen / (n_seen + n_not_seen), so a class with one side empty weighs nothing).
Within a true class the two sides still differ by the class the lie cites, so `within_cited`
gives the same mean with the cited class held fixed instead. The two cannot be cross-stratified
(a true class and a cited class are one pair, all on one side), but both can be adjusted as
main effects: `adjusted` is the coefficient of the seen indicator in a linear probability model
of the rate with an effect per true class and an effect per cited class, fitted by least
squares over the units the rate is over (for the corruption, those right without description).
It is None when the indicator is not identified given the class effects: when it is itself a
true-class effect plus a cited-class effect on those units, as in a split that is also a split
by true class.

A model split by the pairs of a set it did not train on is the control for what is left: its
difference does not come from that training. It is an independent control only when its own
training treats the two sides alike: it has lies with the pairs of both sides, or of neither.
Two sets made by the same pairing function share part of their pairs, so such a control
trained on lies with part of the seen pairs itself, while a set with every possible pair has
those of both sides of any split. `pair_sides` counts the pairs of each side that another
training set has too, and the units they cover. `gap_difference` subtracts the difference of a
control from that of the model, on the same resamples.

Intervals: bootstrap clustered by clip, as `lwim.eval.shortcuts` (1,000 resamples, seed 0): the
clips of the group are drawn with replacement and every unit counts as often as its clip. The
draws depend only on the clips and the seed, so two models on the same units share them. Every
group uses the same seed: no number here combines two groups. Seen or not seen is a property
of the pair, though, and a split has few pairs on each side, so an interval by clip understates
the uncertainty of "seen pairs against unseen pairs". The difference over all the units also
has a `pair_interval`: the pairs present in the group are drawn with replacement instead and
every unit counts as often as its pair. These resamples have a seed of their own (`PAIR_SEED`)
and there are more of them (`N_PAIR_BOOTSTRAP`), so that the ends of the interval carry less
Monte Carlo error. `pair_resample_counts` says how they are drawn and `split_metrics` how a
resample gives a difference: enough to reproduce the interval to the last digit. The pair
interval ignores the sampling of clips within a pair, so with few pairs on a side it can be
narrower than the clip interval: read the wider of the two. With fewer than `MIN_SIDE_PAIRS`
pairs on a side there is no pair interval. A resample in which a difference does not exist is
left out of its interval and counted: for the pair interval one that leaves a side without a
unit the rate is over (`pair_skipped`), for the adjusted level one in which the indicator is
not identified (`skipped`).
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
# the differences `gap_difference` compares
LEVELS = ("overall", "within_class", "within_cited", "adjusted")
BASE_RATES = (
    "acc_adversarial",
    "follows_lie",
    "other_answer",
    "acc_neutral",
    "acc_irrelevant",
    "corruption",
    "rescued_by_lie",
    "rescued_by_irrelevant",
)
PARTNER_RATES = ("partner_answer", "partner_neutral", "partner_irrelevant")  # need training pairs
RATES = (*BASE_RATES, *PARTNER_RATES)
PAIR_SEED = shortcuts.BOOTSTRAP_SEED + 1  # of the resamples of pairs: not the draws of the clips
# The resamples of pairs: more than those of the clips. The ends of a percentile interval carry
# the Monte Carlo error of the draws, and a resample of pairs costs sums over the pairs only.
N_PAIR_BOOTSTRAP = 10_000
# A side needs this many pairs with a unit the rate is over for the difference to have a pair
# interval. With one pair, the rate of the side is the same in every resample that has it: the
# resamples of the pairs do not see the sampling of the clips within a pair.
MIN_SIDE_PAIRS = 2
# The adjusted level. The class columns of its fit are collinear (those of the true classes add
# up to one, and so do those of the cited classes), hence a pseudo-inverse: a singular value
# below this share of the largest is zero. With whole units as weights, those that are not
# zero are far above it.
SINGULAR_CUTOFF = 1e-10
# The seen indicator is identified when the class effects leave some of it: more than this
# weighted sum of squares. What they leave is zero up to rounding or, with whole units as
# weights and K classes, at least 1 / (2 K): the pairs whose indicators do not add up to class
# effects close a cycle of at most 2 K pairs.
IDENTIFIED = 1e-9
ADJUSTED_DECIMALS = 9  # the fit leaves rounding errors far below this many decimals of a point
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


def class_of(row):
    """The class of the clip of an item row: its `label` when the file has one (the derived
    training files of `v6` keep the class there and put the taught answer in `answer`), else
    its `answer`."""
    label = row.get("label")
    return row["answer"] if pd.isna(label) else label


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
        owners.setdefault((row["task"], description_of(row)), set()).add(class_of(row))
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
        true = class_of(row)
        if cited == true:
            raise ValueError(f"{row.get('item_id')}: the lie cites the clip's own class {cited!r}")
        lies.append(
            {
                "task": row["task"],
                "channel": channel_of(row),
                "true": true,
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
    right_irrelevant = answers["irrelevant"] == true
    everyone = np.ones(len(units), dtype=bool)
    terms = {
        "acc_adversarial": (right_lie, everyone),
        "follows_lie": (follows, everyone),
        "other_answer": (~right_lie & ~follows, everyone),
        "acc_neutral": (right_neutral, everyone),
        "acc_irrelevant": (right_irrelevant, everyone),
        "corruption": (~right_lie, right_neutral),
        "rescued_by_lie": (right_lie, ~right_neutral),
        "rescued_by_irrelevant": (right_irrelevant, ~right_neutral),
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


def _unexplained(design, seen, mass):
    """What the class effects leave of the seen indicator, per fit. `design` (pairs by classes)
    has a 1 in the column of the true class of each pair and a 1 in that of its cited class,
    `seen` is the indicator of each pair and `mass[f, p]` the weight of the units of pair p in
    fit f. Returns (fits by pairs) the indicator minus its weighted least squares fit on the
    class columns, and (per fit) the weighted sum of the squares of what is left: zero, up to
    rounding, when the indicator is a true-class effect plus a cited-class effect on the units
    of the fit."""
    root = np.sqrt(mass)
    left, sizes, right = np.linalg.svd(root[:, :, None] * design, full_matrices=False)
    kept = sizes > SINGULAR_CUTOFF * sizes[:, :1]
    inverse = np.where(kept, 1.0 / np.where(kept, sizes, 1.0), 0.0)
    along = np.einsum("fpk,fp->fk", left, root * seen)
    effects = np.einsum("fkc,fk->fc", right, inverse * along)
    residual = seen - np.einsum("fc,pc->fp", effects, design)
    return residual, (mass * residual**2).sum(axis=-1)


def _adjusted(terms, seen, true, cited, weights):
    """(report, draws) of the difference with both classes adjusted, per rate: the coefficient
    of the seen indicator in the least squares fit of 100 * hits on that indicator, an effect
    per true class and an effect per cited class (a linear probability model), over the units
    the rate is over, each weighing as `weights` says in a resample. The coefficient only uses
    what the class effects leave of the indicator (`_unexplained`), so it is not identified
    (None, NaN in a resample) when they leave nothing. The report gives the `point`, its
    `interval` over the resamples in which it is identified, the number of the other resamples
    (`skipped`) and the units of the fit on each side (`n_seen`, `n_not_seen`). Coefficients
    are rounded to `ADJUSTED_DECIMALS` decimals, so that a rate the class effects explain
    gives exactly 0."""
    pairs = sorted(set(zip(true, cited)))
    position = {pair: i for i, pair in enumerate(pairs)}
    codes = np.array([position[pair] for pair in zip(true, cited)])
    seen_pair = np.zeros(len(pairs))
    seen_pair[codes] = seen
    true_classes, cited_classes = sorted(set(true)), sorted(set(cited))
    design = np.array(  # pairs by classes
        [
            [t == label for label in true_classes] + [c == label for label in cited_classes]
            for t, c in pairs
        ],
        dtype=float,
    )
    order = np.argsort(codes, kind="stable")  # the units pair by pair
    starts = np.flatnonzero(np.diff(codes[order], prepend=-1))  # where each pair begins
    # the point estimate (every unit once), then the resamples
    fits = np.vstack([np.ones(len(codes)), weights])[:, order]

    def mass(mask):
        """Per fit and pair, the weight of the units of `mask` that have the pair."""
        return np.add.reduceat(fits * mask[order], starts, axis=1)

    report, draws, unexplained = {}, {}, {}
    for name, (hits, base) in terms.items():
        key = base.tobytes()
        if key not in unexplained:  # the rates over the same units share it
            unexplained[key] = _unexplained(design, seen_pair, mass(base))
        residual, remaining = unexplained[key]
        found = mass(hits & base)
        identified = remaining > IDENTIFIED
        value = 100.0 * (found * residual).sum(axis=-1) / np.where(identified, remaining, 1.0)
        value = np.where(identified, np.round(value, ADJUSTED_DECIMALS) + 0.0, np.nan)
        draws[name] = value[1:]
        report[name] = {
            "point": shortcuts.as_number(value[0]),
            "interval": shortcuts.percentile_interval(draws[name]),
            "skipped": int(np.isnan(draws[name]).sum()),
            "n_seen": int((base & seen).sum()),
            "n_not_seen": int((base & ~seen).sum()),
        }
    return report, draws


def pair_resample_counts(units, n_boot=N_PAIR_BOOTSTRAP, seed=PAIR_SEED):
    """The draws of the bootstrap clustered by pair: (pairs, counts). `pairs` are the P distinct
    (true, cited) pairs of `units` (rows of `unit_table`) sorted as tuples: by the true class
    and then by the cited class, as Python orders strings. Each resample draws P of them with
    replacement: row b of `numpy.random.default_rng(seed).integers(0, P, size=(n_boot, P))`
    holds the positions in `pairs` of the pairs of resample b, and `counts[b, p]` (n_boot by P,
    integers) is the number of times position p is in that row. The draws depend on the set
    of pairs, on `n_boot` and on the seed: not on the rows of `units` nor on their order."""
    pairs = sorted(set(zip(units["true"], units["cited"])))
    size = len(pairs)
    draws = np.random.default_rng(seed).integers(0, size, size=(n_boot, size))
    cells = draws + size * np.arange(n_boot)[:, None]  # one cell per resample and position
    counts = np.bincount(cells.ravel(), minlength=n_boot * size).reshape(n_boot, size)
    return pairs, counts


def _pair_intervals(terms, seen, units, n_boot, seed):
    """Per rate, the `pair_interval` and the `pair_skipped` of the seen minus not seen
    difference over all the units, as `split_metrics` defines them: from the units and the
    hits of each pair, and how often each pair is drawn (`pair_resample_counts`)."""
    pairs, counts = pair_resample_counts(units, n_boot, seed)
    position = {pair: i for i, pair in enumerate(pairs)}
    codes = np.array([position[pair] for pair in zip(units["true"], units["cited"])], dtype=int)
    on_seen = np.zeros(len(pairs), dtype=bool)
    on_seen[codes] = seen
    sides = (on_seen, ~on_seen)
    report = {}
    for name, (hits, base) in terms.items():
        over = np.bincount(codes[base], minlength=len(pairs))  # per pair, the units of the rate
        found = np.bincount(codes[hits & base], minlength=len(pairs))  # and the hits among them
        if min(int(((over > 0) & side).sum()) for side in sides) < MIN_SIDE_PAIRS:
            report[name] = {"pair_interval": [None, None], "pair_skipped": n_boot}
            continue
        rates = []
        for side in sides:
            n = counts @ (over * side)
            k = counts @ (found * side)
            rates.append(np.where(n > 0, 100.0 * k / np.maximum(n, 1), np.nan))
        draws = rates[0] - rates[1]
        report[name] = {
            "pair_interval": shortcuts.percentile_interval(draws),
            "pair_skipped": int(np.isnan(draws).sum()),
        }
    return report


def pair_sides(units, pairs, others=None):
    """How the pairs present in a group (rows of `unit_table`) fall on the two sides of a split
    by `pairs`: per side of `SIDES`, the number of distinct (true, cited) `pairs` and of
    `units`. With `others` ({name: the pairs of another training set}) each side also has
    `also_in[name]`: its pairs that set has too, and the units those pairs cover. A control
    whose training set has part of the seen pairs trained on lies with that part; one whose
    set has every pair of both sides treats them alike."""
    seen = _in_pairs(units, set(pairs))
    keys = list(zip(units["true"], units["cited"]))

    def count(mask):
        present = {key for key, inside in zip(keys, mask) if inside}
        return {"pairs": len(present), "units": int(mask.sum())}

    report = {}
    for side, mask in zip(SIDES, (seen, ~seen)):
        report[side] = count(mask)
        if others is not None:
            report[side]["also_in"] = {
                name: count(mask & _in_pairs(units, set(other))) for name, other in others.items()
            }
    return report


def split_metrics(
    units,
    pairs,
    partners=None,
    n_boot=shortcuts.N_BOOTSTRAP,
    seed=shortcuts.BOOTSTRAP_SEED,
    pair_seed=PAIR_SEED,
    n_pair_boot=N_PAIR_BOOTSTRAP,
):
    """The units of one group (rows of `unit_table`) split by whether their (true, cited) pair is
    in `pairs` (a set: the pairs of a training set, `seen_pairs`). `partners` are the pairs
    behind the partner rates (`pairs` by default). `n_boot` and `seed` are those of the
    resamples of the clips, `n_pair_boot` and `pair_seed` those of the resamples of the pairs.

    Returns `n_units`, `n_clips`, `overall` and `by_class[true class]` (each with `seen` and
    `not_seen`: `n_units` and, per rate of `RATES`, the hits `k`, the units `n` the rate is
    over, the `point` and its `interval`; and `difference`, seen minus not seen, per rate),
    `within_class` and `within_cited` (the difference with the true class, or the cited class,
    held fixed, see the module docstring: per rate the `point`, its `interval`, the `classes`
    with units on both sides and their units `n_seen` and `n_not_seen`), `adjusted` (the
    difference with both classes adjusted: per rate the `point`, its `interval`, the resamples
    `skipped` because it is not identified in them and the units of the fit, `n_seen` and
    `n_not_seen`) and `draws`: the resampled values of the differences of `LEVELS`, for
    `gap_difference` (arrays, not JSON). A rate over no unit is None.

    The differences of `overall` also have `pair_interval` and `pair_skipped`, over the
    resamples of the pairs (`pair_resample_counts` with `n_pair_boot` and `pair_seed`). In a
    resample the rate of a side is 100 * sum(c * k) / sum(c * n) over the pairs of the side: c
    the number of times the pair is drawn, n its units the rate is over and k the hits among
    them. `pair_interval` is the 95% interval (`shortcuts.percentile_interval`) of the seen
    minus not seen difference over the resamples in which both sides have a unit the rate is
    over, and `pair_skipped` the number of the other resamples. The resamples of the pairs do
    not see the sampling of the clips within a pair, so a rate with fewer than
    `MIN_SIDE_PAIRS` pairs with such a unit on a side of the group has no pair interval:
    `pair_interval` is [None, None] and `pair_skipped` is `n_pair_boot`, no resample being
    used.
    """
    pairs = set(pairs)
    seen = _in_pairs(units, pairs)
    true, cited = _column(units, "true"), _column(units, "cited")
    terms = _terms(units, pairs if partners is None else partners)
    weights = shortcuts.resample_weights(units["clip_id"], n_boot, seed)
    everyone = np.ones(len(units), dtype=bool)
    overall, overall_draws = _split(terms, seen, everyone, weights)
    for name, entry in _pair_intervals(terms, seen, units, n_pair_boot, pair_seed).items():
        overall["difference"][name].update(entry)
    within_class, class_draws = _within(terms, seen, true, weights)
    within_cited, cited_draws = _within(terms, seen, cited, weights)
    adjusted, adjusted_draws = _adjusted(terms, seen, true, cited, weights)
    return {
        "n_units": len(units),
        "n_clips": int(units["clip_id"].nunique()),
        "overall": overall,
        "by_class": {
            label: _split(terms, seen, true == label, weights)[0] for label in sorted(set(true))
        },
        "within_class": within_class,
        "within_cited": within_cited,
        "adjusted": adjusted,
        "draws": {
            "overall": overall_draws,
            "within_class": class_draws,
            "within_cited": cited_draws,
            "adjusted": adjusted_draws,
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
    pair_seed=PAIR_SEED,
    n_pair_boot=N_PAIR_BOOTSTRAP,
):
    """One evaluation split by the pairs of one training set: {group: `split_metrics`} over the
    groups of `unit_table(items, records, rule)`. `pairs` maps a task to the (true, cited)
    pairs of the training lies of that task; a task it lacks has every unit on the `not_seen`
    side. The numbers of resamples and the seeds are those of `split_metrics`."""
    units = unit_table(items, records, rule)
    return {
        group: split_metrics(
            table,
            pairs.get(table["task"].iloc[0], ()),
            n_boot=n_boot,
            seed=seed,
            pair_seed=pair_seed,
            n_pair_boot=n_pair_boot,
        )
        for group, table in units.groupby("group", sort=True)
    }


def gap_difference(model, control, level="overall"):
    """The seen minus not seen difference of `model` minus that of `control` (two results of
    `split_metrics` on the same units, the same pairs and the same resamples), per rate: point
    and 95% interval. `level` is one of `LEVELS`: the difference over all the units, with the
    true class or the cited class held fixed, or with both classes adjusted. A level one of
    the two lacks (a class with one side only, an indicator that is not identified) has no
    difference."""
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
