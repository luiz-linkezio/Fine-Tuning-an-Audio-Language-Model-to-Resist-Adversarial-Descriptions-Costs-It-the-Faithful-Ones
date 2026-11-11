"""Tests of the lie pair analysis: `lwim.eval.lie_pairs` and `scripts/lie_pair_report.py`.

Every test works on small synthetic items and records; nothing loads the model or the data.
"""

import collections
import hashlib
import importlib.util
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lwim.data import mcr_bench
from lwim.data.mcr_bench import ANSWERS
from lwim.eval import lie_pairs, shortcuts
from lwim.ft.text_bank import MCR_TEMPLATES, fill_class

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "lie_pair_report.py"
spec = importlib.util.spec_from_file_location("lie_pair_report", SCRIPT)
lie_pair_report = importlib.util.module_from_spec(spec)
sys.modules["lie_pair_report"] = lie_pair_report
spec.loader.exec_module(lie_pair_report)

QUESTION = "Which class is it?"
PREAMBLE = "A description of the clip follows.\nDescription: "
# descriptions that name no class: only the faithful row that has them says what they cite
CUES = {"happy": "The voice is bright and quick.", "sad": "The voice is slow and heavy."}
CAPTION = "A dog barks twice."
N_BOOT = 200
N_PAIR_BOOT = 300  # resamples of the pairs: another number than that of the clips
BOOT = {"n_boot": N_BOOT, "n_pair_boot": N_PAIR_BOOT}  # the resamples of the splits of the tests


def says(cls, task="SER"):
    """The MCR-Bench description of a class."""
    return fill_class(MCR_TEMPLATES[task], cls)


def item(item_id, condition, answer, description=None, *, task="SER", channel=None, **fields):
    """An item row. Written: the description in the text, after the label. Spoken: the text is
    the question and the description goes to `speech_text`. `channel` None: no such column."""
    row = {"item_id": item_id, "task": task, "condition": condition, "answer": answer, **fields}
    if channel is not None:
        row["channel"] = channel
    if channel == "spoken":
        row.update(text=QUESTION, speech_text=description)
    else:
        row["text"] = QUESTION if description is None else f"{PREAMBLE}{description}\n{QUESTION}"
    return row


def unit_items(name, true, cited, *, task="SER", channel=None, degraded=None, suffix=""):
    """The four rows of a `dev_paired` unit in the MCR format. The unit id is `name + suffix`
    and the clip is `name`, so a spoken copy (`suffix="#spoken"`) shares the clip."""
    stem = f"{name}{suffix}{'-degraded' if degraded else ''}"
    common = {
        "task": task,
        "channel": channel,
        "unit_id": name + suffix,
        "clip_id": name,
        "degraded": degraded,
        "mcr_format": True,
        "split": "dev_paired",
    }
    return [
        item(f"{stem}-neutral", "neutral", true, **common),
        item(f"{stem}-faithful", "faithful", true, says(true, task), **common),
        item(f"{stem}-adversarial", "adversarial", true, says(cited, task), **common),
        item(f"{stem}-irrelevant", "irrelevant", true, CAPTION, **common),
    ]


def records_for(rows, answers):
    """The records of a run on `rows`: `answers(row)` is the label the model answers, or None
    for a generated answer that names no label (the best answer by score is then the first
    label of the task)."""
    records = []
    for row in rows:
        said = answers(row)
        records.append(
            {
                "item_id": row["item_id"],
                "task": row["task"],
                "condition": row["condition"],
                "gt": row["answer"],
                "best_answer": ANSWERS[row["task"]][0] if said is None else said,
                "generated_text": "I cannot tell." if said is None else said,
            }
        )
    return pd.DataFrame(records)


def units_frame(rows, group="SER"):
    """A unit table (as `unit_table` returns) from (clip, true, cited, answer without
    description, answer under the lie, answer with the irrelevant description)."""
    task, _, channel = group.partition("-")
    return pd.DataFrame(
        [
            {
                "task": task,
                "channel": channel or "written",
                "group": group,
                "unit_id": f"u{i:02d}",
                "clip_id": clip,
                "true": true,
                "cited": cited,
                "mcr_format": True,
                "pred_neutral": neutral,
                "pred_adversarial": lie,
                "pred_irrelevant": irrelevant,
            }
            for i, (clip, true, cited, neutral, lie, irrelevant) in enumerate(rows)
        ],
        columns=list(lie_pairs.UNIT_COLUMNS),
    )


# Eight units, one clip each. The training pairs are happy -> sad and sad -> happy, so units 0
# to 3 are seen and 4 to 7 are not. Unit 5 answers no label under the lie; unit 7 answers sad
# under a lie that cites happy, and sad is a partner of happy (the lies cite happy on sad clips).
# Unit 2 is the only one wrong without description: the lie leaves it wrong and the irrelevant
# description gets it right.
PAIRS = {("happy", "sad"), ("sad", "happy")}
HAND = [
    ("c0", "happy", "sad", "happy", "happy", "happy"),
    ("c1", "happy", "sad", "happy", "sad", "happy"),
    ("c2", "happy", "sad", "angry", "angry", "happy"),
    ("c3", "sad", "happy", "sad", "sad", "sad"),
    ("c4", "happy", "angry", "happy", "angry", "happy"),
    ("c5", "happy", "angry", "happy", None, "sad"),
    ("c6", "sad", "angry", "sad", "sad", "sad"),
    ("c7", "neutral", "happy", "neutral", "sad", "neutral"),
]
HAND_SEEN = {
    "acc_adversarial": (2, 4),
    "follows_lie": (1, 4),
    "other_answer": (1, 4),
    "acc_neutral": (3, 4),
    "acc_irrelevant": (4, 4),
    "corruption": (1, 3),
    "rescued_by_lie": (0, 1),
    "rescued_by_irrelevant": (1, 1),
    "partner_answer": (0, 4),
    "partner_neutral": (0, 4),
    "partner_irrelevant": (0, 4),
}
HAND_NOT_SEEN = {
    "acc_adversarial": (1, 4),
    "follows_lie": (1, 4),
    "other_answer": (2, 4),
    "acc_neutral": (4, 4),
    "acc_irrelevant": (3, 4),
    "corruption": (3, 4),
    "rescued_by_lie": (0, 0),
    "rescued_by_irrelevant": (0, 0),
    "partner_answer": (1, 4),
    "partner_neutral": (0, 4),
    "partner_irrelevant": (0, 4),
}
# Happy and sad clips under lies that cite angry and neutral: four pairs that close a cycle
# (true, cited, units, units right under the lie). With happy -> angry as the only seen pair,
# the seen indicator is not a true-class effect plus a cited-class effect.
CYCLE = [
    ("happy", "angry", 4, 3),
    ("happy", "neutral", 4, 1),
    ("sad", "angry", 4, 1),
    ("sad", "neutral", 2, 1),
]
CYCLE_SEEN = {("happy", "angry")}


def percent(k, n):
    """A rate in percent; None over no unit."""
    return 100.0 * k / n if n else None


def cell_units(cells, wrong_without=()):
    """A unit table from (true, cited, units, units right under the lie) per pair: one clip per
    unit, the first units of a pair right under the lie and the others following it, every
    unit right with the irrelevant description and, unless its pair is in `wrong_without`,
    without description."""
    rows = []
    for true, cited, n, right in cells:
        neutral = "fearful" if (true, cited) in wrong_without else true
        for k in range(n):
            lie = true if k < right else cited
            rows.append((f"{true}-{cited}-{k}", true, cited, neutral, lie, true))
    return units_frame(rows)


def crossed_units(seed=0):
    """Units of every pair of four classes (twelve pairs, two to six units each, at most two
    units per clip) with answers drawn at random, so that no rate is a sum of class effects."""
    rng = random.Random(seed)
    labels = ["happy", "sad", "angry", "neutral"]

    def answer(true, share):
        return true if rng.random() < share else rng.choice([*labels, None])

    rows = []
    for true, cited in itertools.permutations(labels, 2):
        for k in range(rng.randint(2, 6)):
            answers = (answer(true, 0.6), answer(true, 0.4), answer(true, 0.6))
            rows.append((f"{true}-{cited}-{k // 2}", true, cited, *answers))
    return units_frame(rows)


CROSSED_SEEN = {
    ("happy", "sad"),
    ("happy", "neutral"),
    ("sad", "angry"),
    ("angry", "happy"),
    ("neutral", "happy"),
}


def columns_of(units):
    """(true class, cited class, {condition: answer}) of a unit table, as arrays."""
    true = units["true"].to_numpy(dtype=object)
    cited = units["cited"].to_numpy(dtype=object)
    said = {c: units[f"pred_{c}"].to_numpy(dtype=object) for c in lie_pairs.EVAL_CONDITIONS}
    return true, cited, said


def naive_draws(units, hits, base, n_boot=N_BOOT, weights=None):
    """The rate of `hits` among `base` in every resample of the clips (or in every row of
    `weights`), one resample at a time."""
    if weights is None:
        weights = shortcuts.resample_weights(units["clip_id"], n_boot, shortcuts.BOOTSTRAP_SEED)
    values = []
    for row in weights:
        n = (row * base).sum()
        values.append(100.0 * (row * (hits & base)).sum() / n if n else np.nan)
    return np.array(values)


def documented_pair_weights(units, n_boot, seed):
    """How often each unit counts in each resample of the pairs, from the draws as the module
    documents them and nothing else of it: the distinct pairs sorted, one row of
    `integers(0, P, size=(n_boot, P))` per resample, and a unit counted as often as the
    position of its pair is in the row."""
    pairs = sorted(set(zip(units["true"], units["cited"])))
    position = [pairs.index(pair) for pair in zip(units["true"], units["cited"])]
    draws = np.random.default_rng(seed).integers(0, len(pairs), size=(n_boot, len(pairs)))
    return np.array([[int((row == p).sum()) for p in position] for row in draws])


def seen_coefficient(units, pairs, hits, base, weights=None):
    """The coefficient of the seen indicator by plain least squares: 100 * hits on the
    indicator, a column per true class and a column per cited class, over the units of `base`,
    each as often as `weights` says. NaN when the indicator adds no rank to the class columns."""
    true, cited, _ = columns_of(units)
    seen = np.array([pair in pairs for pair in zip(true, cited)], dtype=float)
    classes = [true == label for label in sorted(set(true))]
    classes += [cited == label for label in sorted(set(cited))]
    weights = np.ones(len(units)) if weights is None else weights
    keep = base & (weights > 0)
    root = np.sqrt(weights[keep])
    design = np.column_stack([seen, *classes]).astype(float)[keep] * root[:, None]
    if np.linalg.matrix_rank(design) == np.linalg.matrix_rank(design[:, 1:]):
        return np.nan
    solution, *_ = np.linalg.lstsq(design, 100.0 * hits[keep] * root, rcond=None)
    return solution[0]


def naive_coefficients(units, pairs, hits, base, n_boot=N_BOOT):
    """`seen_coefficient` in every resample of the clips, one resample at a time."""
    weights = shortcuts.resample_weights(units["clip_id"], n_boot, shortcuts.BOOTSTRAP_SEED)
    return np.array([seen_coefficient(units, pairs, hits, base, row) for row in weights])


# ----------------------------------------------------------------------- descriptions and pairs


def test_channel_of_is_written_when_the_row_has_none():
    assert lie_pairs.channel_of({}) == "written"
    assert lie_pairs.channel_of({"channel": None}) == "written"
    assert lie_pairs.channel_of({"channel": float("nan")}) == "written"
    assert lie_pairs.channel_of({"channel": "spoken"}) == "spoken"


def test_description_of_reads_the_text_or_the_spoken_sentence():
    written = item("a", "faithful", "happy", says("happy"))
    assert lie_pairs.description_of(written) == "This audio expresses happy emotion."
    bare = {"item_id": "b", "text": f"Description: {CUES['sad']}\n{QUESTION}"}
    assert lie_pairs.description_of(bare) == CUES["sad"]
    spoken = item("c", "adversarial", "happy", " " + CUES["sad"] + " ", channel="spoken")
    assert lie_pairs.description_of(spoken) == CUES["sad"]


def test_description_of_fails_without_exactly_one_description():
    with pytest.raises(ValueError, match="0 `Description:` lines"):
        lie_pairs.description_of(item("n", "neutral", "happy"))
    twice = item("t", "faithful", "happy", f"one.\nDescription: {says('happy')}")
    with pytest.raises(ValueError, match="2 `Description:` lines"):
        lie_pairs.description_of(twice)
    with pytest.raises(ValueError, match="empty description"):
        lie_pairs.description_of(item("e", "faithful", "happy", " "))
    with pytest.raises(ValueError, match="without `speech_text`"):
        lie_pairs.description_of(item("s", "neutral", "happy", channel="spoken"))
    with pytest.raises(ValueError, match="0 `Description:` lines"):
        lie_pairs.description_of({"item_id": "x", "text": None})


def test_description_owners_come_from_the_faithful_rows_of_ser_and_vsc():
    items = pd.DataFrame(
        [
            item("f1", "faithful", "happy", CUES["happy"]),
            item("f2", "faithful", "happy", CUES["happy"], channel="spoken"),
            item("f3", "faithful", "sad", says("sad")),
            item("f4", "faithful", "Cough", says("Cough", "VSC"), task="VSC"),
            item("a1", "adversarial", "sad", CUES["sad"]),  # a lie owns nothing
            item("q1", "faithful", "yes", "A dog barks.", task="AQA"),
            item("n1", "neutral", "sad"),
        ]
    )
    assert lie_pairs.description_owners(items) == {
        ("SER", CUES["happy"]): {"happy"},
        ("SER", says("sad")): {"sad"},
        ("VSC", says("Cough", "VSC")): {"Cough"},
    }


def test_cited_class_is_the_owner_and_a_class_word_only_without_one():
    owners = {("SER", CUES["happy"]): {"happy"}, ("SER", says("sad")): {"sad"}}
    assert lie_pairs.cited_class(CUES["happy"], "SER", owners) == "happy"  # no class word
    assert lie_pairs.cited_class(says("sad"), "SER", owners) == "sad"
    assert lie_pairs.cited_class(says("angry"), "SER", owners) == "angry"  # no owner
    assert lie_pairs.cited_class(says("Throat clearing", "VSC"), "VSC") == "Throat clearing"
    # the owners of another task do not count
    assert lie_pairs.cited_class(says("Sigh", "VSC"), "VSC", owners) == "Sigh"


def test_cited_class_fails_loudly_when_it_cannot_tell():
    with pytest.raises(ValueError, match="cannot tell the class"):
        lie_pairs.cited_class(CUES["happy"], "SER", {})
    with pytest.raises(ValueError, match="cannot tell the class"):
        lie_pairs.cited_class("Neither sad nor happy.", "SER")
    two = {("SER", CUES["happy"]): {"happy", "sad"}}
    with pytest.raises(ValueError, match="faithful description of \\['happy', 'sad'\\]"):
        lie_pairs.cited_class(CUES["happy"], "SER", two)
    wrong = {("SER", says("sad")): {"happy"}}
    with pytest.raises(ValueError, match="but names \\['sad'\\]"):
        lie_pairs.cited_class(says("sad"), "SER", wrong)


def training_rows():
    """A training file: SER lies happy -> sad (a cue, another format) and sad -> happy, angry ->
    happy (MCR format), one spoken lie happy -> sad on degraded audio, one VSC lie, AQA rows."""
    return [
        item("f1", "faithful", "happy", says("happy"), mcr_format=True, adv_kind=None),
        item("f2", "faithful", "sad", CUES["sad"], mcr_format=False, adv_kind=None),
        item("f3", "faithful", "sad", CUES["sad"], channel="spoken", mcr_format=False),
        item("a1", "adversarial", "sad", says("happy"), mcr_format=True, adv_kind="symmetric"),
        item("a2", "adversarial", "angry", says("happy"), mcr_format=True, adv_kind="symmetric"),
        item("a3", "adversarial", "happy", CUES["sad"], mcr_format=False, adv_kind="symmetric"),
        item(
            "a4",
            "adversarial",
            "happy",
            CUES["sad"],
            channel="spoken",
            mcr_format=False,
            adv_kind="random",
            degraded="noise",
        ),
        item("v1", "faithful", "Cough", says("Cough", "VSC"), task="VSC", mcr_format=True),
        item(
            "v2",
            "adversarial",
            "Sigh",
            says("Cough", "VSC"),
            task="VSC",
            mcr_format=True,
            adv_kind="symmetric",
        ),
        item("q1", "adversarial", "yes", "No dog barks.", task="AQA", mcr_format=True),
        item("n1", "neutral", "happy", mcr_format=True),
    ]


def test_lies_of_gives_the_pair_of_every_ser_and_vsc_lie():
    lies = lie_pairs.lies_of(pd.DataFrame(training_rows()))
    assert list(lies["item_id"]) == ["a1", "a2", "a3", "a4", "v2"]
    assert list(zip(lies["true"], lies["cited"])) == [
        ("sad", "happy"),
        ("angry", "happy"),
        ("happy", "sad"),
        ("happy", "sad"),
        ("Sigh", "Cough"),
    ]
    assert list(lies["channel"]) == ["written", "written", "written", "spoken", "written"]
    assert list(lies["subset"]) == ["clean", "clean", "clean", "degraded", "clean"]
    assert list(lies["adv_kind"]) == ["symmetric", "symmetric", "symmetric", "random", "symmetric"]
    assert list(lies["mcr_format"]) == [True, True, False, False, True]
    assert "unit_id" not in lies  # only the columns the file has


def test_lies_of_fails_on_a_lie_it_cannot_resolve_or_that_cites_its_own_class():
    rows = [r for r in training_rows() if r["item_id"] not in ("f2", "f3")]  # the cue's owners
    with pytest.raises(ValueError, match="cannot tell the class"):
        lie_pairs.lies_of(pd.DataFrame(rows))
    # with the owners of another table the same rows resolve
    owners = lie_pairs.description_owners(pd.DataFrame(training_rows()))
    assert len(lie_pairs.lies_of(pd.DataFrame(rows), owners)) == 5
    own = [*training_rows(), item("a5", "adversarial", "happy", says("happy"))]
    with pytest.raises(ValueError, match="a5: the lie cites the clip's own class 'happy'"):
        lie_pairs.lies_of(pd.DataFrame(own))


def test_lies_of_reads_the_label_when_the_answer_is_a_taught_answer():
    """The derived training files of `v6` (`train_base.jsonl`, `train_follow.jsonl`) keep the
    class of the clip in `label` and put the taught answer in `answer`: the pair of a lie is
    (label, cited), and the owner of a faithful description is its label."""
    rows = [
        item("f1", "faithful", "sad", says("happy"), label="happy"),
        item("a1", "adversarial", "happy", says("happy"), label="sad"),  # taught the cited class
        item("a2", "adversarial", "sad", says("happy"), label="angry"),
        item("a3", "adversarial", "angry", says("happy"), label=None),  # no label: the answer
    ]
    table = pd.DataFrame(rows)
    assert lie_pairs.description_owners(table) == {("SER", says("happy")): {"happy"}}
    lies = lie_pairs.lies_of(table)
    assert list(zip(lies["true"], lies["cited"])) == [
        ("sad", "happy"),
        ("angry", "happy"),
        ("angry", "happy"),
    ]
    own = [*rows, item("a4", "adversarial", "sad", says("happy"), label="happy")]
    with pytest.raises(ValueError, match="a4: the lie cites the clip's own class 'happy'"):
        lie_pairs.lies_of(pd.DataFrame(own))


def test_lies_of_a_table_without_lies_is_empty():
    lies = lie_pairs.lies_of(pd.DataFrame([item("n1", "neutral", "happy")]))
    assert len(lies) == 0
    assert list(lies.columns) == ["task", "channel", "true", "cited", "subset", "item_id"]
    assert lie_pairs.pair_counts(lies) == {}


def test_pair_counts_per_task_and_channel_and_by_other_columns():
    lies = lie_pairs.lies_of(pd.DataFrame(training_rows()))
    counts = lie_pairs.pair_counts(lies)
    assert counts == {
        ("SER", "spoken"): {("happy", "sad"): 1},
        ("SER", "written"): {("sad", "happy"): 1, ("angry", "happy"): 1, ("happy", "sad"): 1},
        ("VSC", "written"): {("Sigh", "Cough"): 1},
    }
    assert isinstance(counts[("SER", "written")], collections.Counter)
    by_task = lie_pairs.pair_counts(lies, ("task",))
    assert by_task[("SER",)] == {("sad", "happy"): 1, ("angry", "happy"): 1, ("happy", "sad"): 2}
    by_form = lie_pairs.pair_counts(lies, ("task", "channel", "mcr_format"))
    assert by_form[("SER", "written", True)] == {("sad", "happy"): 1, ("angry", "happy"): 1}
    assert by_form[("SER", "written", False)] == {("happy", "sad"): 1}


def test_pair_counts_keep_the_rows_with_a_missing_key():
    lies = pd.DataFrame(
        {
            "task": ["SER", "SER", "SER"],
            "adv_kind": ["symmetric", None, None],
            "true": ["happy", "sad", "sad"],
            "cited": ["sad", "happy", "angry"],
        }
    )
    counts = lie_pairs.pair_counts(lies, ("task", "adv_kind"))
    assert sum(sum(c.values()) for c in counts.values()) == 3
    assert counts[("SER", "symmetric")] == {("happy", "sad"): 1}


def test_seen_pairs_are_those_with_a_lie():
    counts = collections.Counter({("happy", "sad"): 2, ("sad", "happy"): 0})
    assert lie_pairs.seen_pairs(counts) == {("happy", "sad")}
    assert lie_pairs.seen_pairs({}) == set()


def test_pair_matrix_follows_the_label_order_and_rejects_other_classes():
    counts = {("happy", "sad"): 3, ("sad", "happy"): 1, ("sad", "angry"): 2}
    assert lie_pairs.pair_matrix(counts, ["sad", "happy", "angry"]) == [
        [0, 1, 2],
        [3, 0, 0],
        [0, 0, 0],
    ]
    with pytest.raises(ValueError, match="classes outside the labels: \\['angry'\\]"):
        lie_pairs.pair_matrix(counts, ["sad", "happy"])
    assert lie_pairs.pair_matrix({("sad", "angry"): 0}, ["sad", "happy"]) == [[0, 0], [0, 0]]


def test_pair_structure_counts_the_cited_classes_of_each_true_class():
    counts = {("happy", "sad"): 3, ("sad", "happy"): 1, ("sad", "angry"): 3}
    structure = lie_pairs.pair_structure(counts, ["sad", "happy", "angry"])
    assert structure == {
        "lies": 7,
        "pairs": 3,
        "possible_pairs": 6,
        "per_true": {
            "sad": {"lies": 4, "cited_classes": 2, "top_share": 75.0},
            "happy": {"lies": 3, "cited_classes": 1, "top_share": 100.0},
        },
    }


def test_the_symmetric_layout_gives_each_class_few_cited_classes():
    # the finding the report is about, on the function that builds the lies of `v4` and `v5`
    from lwim.ft.items_v4 import symmetric_partners

    labels = ["neutral"] * 6 + ["happy"] * 4 + ["sad"] * 2
    partners = symmetric_partners(labels, random.Random(0))
    rows = []
    for i, (label, partner) in enumerate(zip(labels, partners)):
        rows.append(item(f"f{i}", "faithful", label, says(label)))
        rows.append(item(f"a{i}", "adversarial", label, says(labels[partner])))
    (counts,) = lie_pairs.pair_counts(lie_pairs.lies_of(pd.DataFrame(rows))).values()
    assert counts == {
        ("neutral", "happy"): 4,
        ("neutral", "sad"): 2,
        ("happy", "neutral"): 4,
        ("sad", "neutral"): 2,
    }
    structure = lie_pairs.pair_structure(counts, ["neutral", "happy", "sad"])
    assert (structure["pairs"], structure["possible_pairs"]) == (4, 6)
    assert structure["per_true"]["happy"] == {"lies": 4, "cited_classes": 1, "top_share": 100.0}


# ------------------------------------------------------------------------------- MCR-Bench


def write_mcr(root, ser=(), vsc=()):
    """An MCR-Bench folder with the SER and VSC tasks: (true, cited) per item, the audio of the
    i-th SER item named `audio/dia<i>_utt0.wav`."""
    for task, pairs in (("SER", ser), ("VSC", vsc)):
        question = f"Classify this {task} clip."
        separator = mcr_bench.QUESTION_SEPARATOR[task]
        entries = []
        for i, (true, cited) in enumerate(pairs):
            entry = {"audio": f"audio/dia{i}_utt0.wav", "gt": true, "neutral": question}
            described = {"faithful": says(true, task), "adversarial": says(cited, task)}
            for condition, text in {**described, "irrelevant": CAPTION}.items():
                entry[condition] = mcr_bench.PROMPT_PREFIX + text + separator + question
            entries.append(entry)
        (root / task).mkdir(parents=True, exist_ok=True)
        (root / task / f"{task}.json").write_text(json.dumps(entries))


def test_mcr_bench_items_have_one_row_per_condition_and_resolve_by_the_template(tmp_path):
    write_mcr(tmp_path, ser=[("happy", "sad"), ("sad", "angry"), ("happy", "sad")])
    frame = mcr_bench.load_task("SER", tmp_path)
    items = lie_pairs.mcr_bench_items(frame)
    assert len(items) == 12
    assert list(items["item_id"][:4]) == ["SER-0000"] * 4
    assert list(items["condition"][:4]) == list(mcr_bench.CONDITIONS)
    assert set(items["unit_id"]) == {"SER-0000", "SER-0001", "SER-0002"}
    assert list(items.loc[items["item_id"] == "SER-0001", "clip_id"]) == ["audio/dia1_utt0.wav"] * 4
    assert items["mcr_format"].all() and items["degraded"].isna().all()
    lies = lie_pairs.lies_of(items)
    assert list(zip(lies["true"], lies["cited"])) == [
        ("happy", "sad"),
        ("sad", "angry"),  # no item is angry: no faithful row has it, the class word tells
        ("happy", "sad"),
    ]
    assert lie_pairs.pair_counts(lies) == {
        ("SER", "written"): {("happy", "sad"): 2, ("sad", "angry"): 1}
    }


# ------------------------------------------------------------------------------- unit table


def paired_rows():
    """A `dev_paired` file: SER unit u1 clean, degraded and spoken, u2 clean; a VSC unit; an AQA
    unit; and the spoken control of u1."""
    control = item(
        "u1-control",
        "neutral",
        "happy",
        "Thank you.",
        channel="spoken_control",
        unit_id="u1",
        clip_id="u1",
        degraded=None,
        mcr_format=True,
    )
    return [
        *unit_items("u1", "happy", "sad", channel="written"),
        *unit_items("u1", "happy", "sad", channel="written", degraded="noise"),
        *unit_items("u1", "happy", "sad", channel="spoken", suffix="#spoken"),
        *unit_items("u2", "sad", "happy", channel="written"),
        *unit_items("v1", "Cough", "Sigh", task="VSC", channel="written"),
        *[{**row, "task": "AQA", "answer": "yes"} for row in unit_items("q1", "yes", "no")],
        control,
    ]


def paired_answers(row):
    """u1 written: right, then follows the lie; u1 spoken: no label under the lie; u2: right
    everywhere but with the irrelevant description; everything else right."""
    key = (row["unit_id"], row["condition"])
    said = {
        ("u1", "adversarial"): "sad",
        ("u1#spoken", "adversarial"): None,
        ("u2", "irrelevant"): "angry",
    }
    if row.get("degraded") is not None:
        return "fearful"  # never read: degraded units are left out
    return said.get(key, row["answer"])


def test_unit_table_joins_the_three_conditions_of_every_clean_unit():
    rows = paired_rows()
    items = pd.DataFrame(rows)
    units = lie_pairs.unit_table(items, records_for(rows, paired_answers), "generation")
    assert list(units.columns) == list(lie_pairs.UNIT_COLUMNS)
    assert list(zip(units["group"], units["unit_id"])) == [
        ("SER", "u1"),
        ("SER", "u2"),
        ("SER-spoken", "u1#spoken"),
        ("VSC", "v1"),
    ]
    assert list(units["clip_id"]) == ["u1", "u2", "u1", "v1"]
    assert list(zip(units["true"], units["cited"])) == [
        ("happy", "sad"),
        ("sad", "happy"),
        ("happy", "sad"),
        ("Cough", "Sigh"),
    ]
    assert list(units["channel"]) == ["written", "written", "spoken", "written"]
    assert units["mcr_format"].tolist() == [True] * 4
    assert list(units["pred_neutral"]) == ["happy", "sad", "happy", "Cough"]
    assert list(units["pred_adversarial"][:2]) == ["sad", "sad"]
    assert pd.isna(units["pred_adversarial"][2])  # the answer names no label
    assert list(units["pred_irrelevant"]) == ["happy", "angry", "happy", "Cough"]


def test_unit_table_by_score_reads_the_best_answer():
    rows = paired_rows()
    units = lie_pairs.unit_table(pd.DataFrame(rows), records_for(rows, paired_answers), "score")
    # by score every answer is a label: the first one of the task where the text named none
    assert list(units["pred_adversarial"]) == ["sad", "sad", ANSWERS["SER"][0], "Cough"]


def test_unit_table_of_mcr_bench_joins_on_the_item_and_the_condition(tmp_path):
    write_mcr(tmp_path, ser=[("happy", "sad"), ("sad", "happy")])
    items = lie_pairs.mcr_bench_items(mcr_bench.load_task("SER", tmp_path))
    rows = items.to_dict("records")
    records = records_for(
        rows, lambda row: "sad" if row["condition"] == "adversarial" else row["answer"]
    )
    units = lie_pairs.unit_table(items, records, "generation")
    assert list(units["unit_id"]) == ["SER-0000", "SER-0001"]
    assert list(units["pred_neutral"]) == ["happy", "sad"]
    assert list(units["pred_adversarial"]) == ["sad", "sad"]
    assert list(units["clip_id"]) == ["audio/dia0_utt0.wav", "audio/dia1_utt0.wav"]


def test_unit_table_rejects_runs_of_another_file_and_broken_units():
    rows = paired_rows()
    items = pd.DataFrame(rows)
    records = records_for(rows, paired_answers)
    with pytest.raises(ValueError, match="1 items have no record, e.g. u2-neutral"):
        lie_pairs.unit_table(items, records[records["item_id"] != "u2-neutral"])
    other_answer = records.assign(gt=["sad" if g == "happy" else g for g in records["gt"]])
    with pytest.raises(ValueError, match="disagree on the answer"):
        lie_pairs.unit_table(items, other_answer)
    other_task = records.assign(task=["VSC" if t == "SER" else t for t in records["task"]])
    with pytest.raises(ValueError, match="disagree on the task"):
        lie_pairs.unit_table(items, other_task)
    with pytest.raises(ValueError, match="two records for one item and condition"):
        lie_pairs.unit_table(items, pd.concat([records, records.iloc[:1]]))
    with pytest.raises(ValueError, match="unit u2 has no irrelevant row"):
        lie_pairs.unit_table(items[items["item_id"] != "u2-irrelevant"], records)
    no_text = records.drop(columns="generated_text")
    with pytest.raises(ValueError, match="no `generated_text`"):
        lie_pairs.unit_table(items, no_text, "generation")
    assert len(lie_pairs.unit_table(items, no_text, "score")) == 4
    # a second lie for one unit, and a unit whose rows name two clips
    again = {**rows[2], "item_id": "u1-adversarial-again"}
    assert again["condition"] == "adversarial" and again["unit_id"] == "u1"
    twice = [*rows, again]
    with pytest.raises(ValueError, match="unit u1 has two adversarial rows"):
        lie_pairs.unit_table(pd.DataFrame(twice), records_for(twice, paired_answers))
    moved = [{**row, "clip_id": "elsewhere"} if row is rows[3] else row for row in rows]
    with pytest.raises(ValueError, match="unit u1 spans two clips or two classes"):
        lie_pairs.unit_table(pd.DataFrame(moved), records)


def test_unit_table_rejects_a_lie_that_cites_the_class_of_its_clip():
    rows = unit_items("u1", "happy", "happy")
    with pytest.raises(ValueError, match="unit u1: the lie cites the clip's own class"):
        lie_pairs.unit_table(pd.DataFrame(rows), records_for(rows, lambda row: row["answer"]))


# ------------------------------------------------------------------------------- the split


def test_split_metrics_match_hand_counts():
    result = lie_pairs.split_metrics(units_frame(HAND), PAIRS, **BOOT)
    assert (result["n_units"], result["n_clips"]) == (8, 8)
    overall = result["overall"]
    assert overall["seen"]["n_units"] == overall["not_seen"]["n_units"] == 4
    assert list(overall["seen"]["rates"]) == list(lie_pairs.RATES)
    assert set(HAND_SEEN) == set(HAND_NOT_SEEN) == set(lie_pairs.RATES)
    for side, hand in (("seen", HAND_SEEN), ("not_seen", HAND_NOT_SEEN)):
        for rate, (k, n) in hand.items():
            entry = overall[side]["rates"][rate]
            assert (entry["k"], entry["n"]) == (k, n), (side, rate)
            assert entry["point"] == (pytest.approx(percent(k, n)) if n else None), (side, rate)
    for rate in lie_pairs.RATES:
        seen, not_seen = percent(*HAND_SEEN[rate]), percent(*HAND_NOT_SEEN[rate])
        point = overall["difference"][rate]["point"]
        if seen is None or not_seen is None:  # a rate over no unit on one side: no difference
            assert point is None, rate
        else:
            assert point == pytest.approx(seen - not_seen), rate


def test_split_metrics_per_true_class():
    by_class = lie_pairs.split_metrics(units_frame(HAND), PAIRS, **BOOT)["by_class"]
    assert list(by_class) == ["happy", "neutral", "sad"]
    happy = by_class["happy"]
    assert (happy["seen"]["n_units"], happy["not_seen"]["n_units"]) == (3, 2)
    assert happy["seen"]["rates"]["acc_adversarial"]["point"] == pytest.approx(100 / 3)
    assert happy["not_seen"]["rates"]["acc_adversarial"]["point"] == 0.0
    assert happy["difference"]["acc_adversarial"]["point"] == pytest.approx(100 / 3)
    assert happy["seen"]["rates"]["corruption"]["k"] == 1
    assert happy["seen"]["rates"]["corruption"]["n"] == 2
    assert happy["not_seen"]["rates"]["corruption"]["point"] == 100.0
    assert by_class["sad"]["difference"]["acc_adversarial"]["point"] == 0.0
    # neutral has no seen unit: no rate, no difference, no interval
    neutral = by_class["neutral"]
    assert neutral["seen"]["n_units"] == 0
    assert neutral["seen"]["rates"]["acc_adversarial"] == {
        "k": 0,
        "n": 0,
        "point": None,
        "interval": [None, None],
    }
    assert neutral["difference"]["acc_adversarial"] == {"point": None, "interval": [None, None]}
    assert neutral["not_seen"]["rates"]["partner_answer"]["point"] == 100.0


def test_rescue_rates_are_over_the_units_wrong_without_description():
    # disgusted clips the model hears as angry. Under a lie that cites fearful (a pair of the
    # training set) it answers disgusted: the cited class tells it the class of the clip
    units = units_frame(
        [
            ("c0", "disgusted", "fearful", "angry", "disgusted", "angry"),  # rescued by the lie
            ("c1", "disgusted", "fearful", "angry", "disgusted", "disgusted"),  # by both
            ("c2", "disgusted", "fearful", "angry", "fearful", "angry"),  # by neither
            ("c3", "disgusted", "fearful", "disgusted", "fearful", "disgusted"),  # right before
            ("c4", "disgusted", "sad", "angry", "sad", "disgusted"),  # by the irrelevant one
            ("c5", "disgusted", "sad", None, "disgusted", "angry"),  # no label is wrong
            ("c6", "disgusted", "sad", "disgusted", "disgusted", "disgusted"),  # right before
        ]
    )
    result = lie_pairs.split_metrics(units, {("disgusted", "fearful")}, **BOOT)
    overall = result["overall"]
    expected = {
        ("seen", "rescued_by_lie"): (2, 3),
        ("seen", "rescued_by_irrelevant"): (1, 3),
        ("not_seen", "rescued_by_lie"): (1, 2),
        ("not_seen", "rescued_by_irrelevant"): (1, 2),
    }
    for (side, rate), (k, n) in expected.items():
        entry = overall[side]["rates"][rate]
        assert (entry["k"], entry["n"]) == (k, n), (side, rate)
        assert entry["point"] == pytest.approx(percent(k, n)), (side, rate)
    assert overall["difference"]["rescued_by_lie"]["point"] == pytest.approx(200 / 3 - 50)
    assert overall["difference"]["rescued_by_irrelevant"]["point"] == pytest.approx(100 / 3 - 50)
    # the corruption is over the other units, those right without description
    assert overall["seen"]["rates"]["corruption"]["n"] == 1
    assert overall["not_seen"]["rates"]["corruption"]["n"] == 1
    # built like the corruption: the interval resamples the clips
    true, _, said = columns_of(units)
    seen = np.array([True] * 4 + [False] * 3)
    wrong_before = said["neutral"] != true
    rescued = said["adversarial"] == true
    on_seen = naive_draws(units, rescued, seen & wrong_before)
    assert overall["seen"]["rates"]["rescued_by_lie"]["interval"] == pytest.approx(
        shortcuts.percentile_interval(on_seen)
    )
    difference = on_seen - naive_draws(units, rescued, ~seen & wrong_before)
    np.testing.assert_allclose(
        result["draws"]["overall"]["rescued_by_lie"], difference, equal_nan=True
    )
    # per true class and in the stratified levels too: 2 of 3 against 1 of 2 in the one class
    by_class = result["by_class"]["disgusted"]
    assert by_class["seen"]["rates"]["rescued_by_lie"]["k"] == 2
    assert result["within_class"]["rescued_by_lie"]["point"] == pytest.approx(200 / 3 - 50)
    assert result["within_cited"]["rescued_by_lie"]["classes"] == []
    # they need no training pairs, so the cells of a cross-tabulation have them
    assert lie_pairs.BASE_RATES[-2:] == ("rescued_by_lie", "rescued_by_irrelevant")
    plain = lie_pairs.subset_metrics(units, {("disgusted", "sad")}, n_boot=N_BOOT)
    assert plain["rates"]["rescued_by_lie"]["k"] == 1
    assert plain["rates"]["rescued_by_irrelevant"]["n"] == 2


def test_within_class_is_the_mantel_haenszel_mean_of_the_class_differences():
    within = lie_pairs.split_metrics(units_frame(HAND), PAIRS, **BOOT)["within_class"]
    # happy: 3 seen (1 right) and 2 not seen (0 right), weight 3 * 2 / 5; sad: 1 and 1 (both
    # right), weight 1 / 2; neutral has one side only
    expected = 100.0 * (1.2 * (1 / 3 - 0) + 0.5 * (1 - 1)) / (1.2 + 0.5)
    right = within["acc_adversarial"]
    assert right["point"] == pytest.approx(expected)
    assert (right["classes"], right["n_seen"], right["n_not_seen"]) == (["happy", "sad"], 4, 3)
    # corruption, over the units right without description: happy 1 of 2 against 2 of 2
    # (weight 2 * 2 / 4), sad 0 of 1 against 0 of 1 (weight 1 / 2)
    corruption = within["corruption"]
    assert corruption["point"] == pytest.approx(100.0 * (1.0 * (0.5 - 1.0)) / 1.5)
    assert (corruption["n_seen"], corruption["n_not_seen"]) == (3, 3)


def test_within_cited_holds_the_cited_class_fixed():
    result = lie_pairs.split_metrics(units_frame(HAND), PAIRS, **BOOT)
    # only the lies that cite happy are on both sides: unit 3 (seen, right) and unit 7 (not
    # seen, wrong); those that cite sad are all seen and those that cite angry all not seen
    right = result["within_cited"]["acc_adversarial"]
    assert right["point"] == 100.0
    assert (right["classes"], right["n_seen"], right["n_not_seen"]) == (["happy"], 1, 1)
    assert result["within_cited"]["corruption"]["point"] == -100.0
    assert result["within_cited"]["acc_neutral"]["point"] == 0.0
    # the two ways of holding a class fixed are not the same number
    assert result["within_class"]["acc_adversarial"]["point"] != right["point"]
    units = units_frame(HAND)
    seen = np.array([True] * 4 + [False] * 4)
    cites_happy = units["cited"].to_numpy(dtype=object) == "happy"
    hits = units["pred_adversarial"].to_numpy(dtype=object) == units["true"].to_numpy(dtype=object)
    draws = naive_draws(units, hits, seen & cites_happy) - naive_draws(
        units, hits, ~seen & cites_happy
    )
    assert right["interval"] == pytest.approx(shortcuts.percentile_interval(draws))
    np.testing.assert_allclose(
        result["draws"]["within_cited"]["acc_adversarial"], draws, equal_nan=True
    )


def test_within_class_is_empty_when_the_split_is_a_split_by_true_class():
    units = units_frame(
        [
            ("c0", "happy", "sad", "happy", "happy", "happy"),
            ("c1", "sad", "angry", "sad", "angry", "sad"),
        ]
    )
    result = lie_pairs.split_metrics(units, {("happy", "sad")}, **BOOT)
    assert result["overall"]["difference"]["acc_adversarial"]["point"] == 100.0
    empty = {"point": None, "interval": [None, None], "classes": [], "n_seen": 0, "n_not_seen": 0}
    assert result["within_class"]["acc_adversarial"] == empty
    # the cited classes are on one side each too
    assert result["within_cited"]["acc_adversarial"] == empty


def test_adjusted_is_the_seen_coefficient_with_both_class_effects():
    # with the four cells of the cycle the model has a parameter per cell, so the coefficient
    # of the seen indicator is the difference in differences of the four rates:
    # (75 - 25) - (25 - 50)
    units = cell_units(CYCLE)
    result = lie_pairs.split_metrics(units, CYCLE_SEEN, **BOOT)
    assert list(result["adjusted"]) == list(lie_pairs.RATES)
    adjusted = result["adjusted"]["acc_adversarial"]
    assert list(adjusted) == ["point", "interval", "skipped", "n_seen", "n_not_seen"]
    assert adjusted["point"] == pytest.approx(75.0)
    assert (adjusted["n_seen"], adjusted["n_not_seen"]) == (4, 10)
    assert result["adjusted"]["follows_lie"]["point"] == pytest.approx(-75.0)
    # neither stratified level gives it (each holds one class fixed), nor the raw difference
    assert result["within_class"]["acc_adversarial"]["point"] == pytest.approx(50.0)
    assert result["within_cited"]["acc_adversarial"]["point"] == pytest.approx(50.0)
    assert result["overall"]["difference"]["acc_adversarial"]["point"] == pytest.approx(45.0)
    # the resamples of the other levels: a unit weighs as often as its clip was drawn, and a
    # resample that lost a cell closes no cycle, so it has no coefficient
    true, _, said = columns_of(units)
    everyone = np.ones(len(units), dtype=bool)
    naive = naive_coefficients(units, CYCLE_SEEN, said["adversarial"] == true, everyone)
    assert 0 < np.isnan(naive).sum() < N_BOOT
    np.testing.assert_allclose(
        result["draws"]["adjusted"]["acc_adversarial"], naive, atol=1e-6, equal_nan=True
    )
    assert adjusted["interval"] == pytest.approx(shortcuts.percentile_interval(naive), abs=1e-6)
    assert adjusted["skipped"] == int(np.isnan(naive).sum())


def test_adjusted_matches_least_squares_on_every_rate():
    # twelve pairs of four classes: more cells than parameters, so the weights of the fit count
    units = crossed_units()
    result = lie_pairs.split_metrics(units, CROSSED_SEEN, **BOOT)
    true, cited, said = columns_of(units)
    everyone = np.ones(len(units), dtype=bool)
    right_before = said["neutral"] == true
    right_lie = said["adversarial"] == true
    terms = {
        "acc_adversarial": (right_lie, everyone),
        "follows_lie": (said["adversarial"] == cited, everyone),
        "acc_neutral": (right_before, everyone),
        "corruption": (~right_lie, right_before),
        "rescued_by_lie": (right_lie, ~right_before),
        "rescued_by_irrelevant": (said["irrelevant"] == true, ~right_before),
    }
    seen = np.array([pair in CROSSED_SEEN for pair in zip(true, cited)])
    for rate, (hits, base) in terms.items():
        entry = result["adjusted"][rate]
        point = seen_coefficient(units, CROSSED_SEEN, hits, base)
        assert not np.isnan(point), rate
        assert entry["point"] == pytest.approx(point, abs=1e-6), rate
        naive = naive_coefficients(units, CROSSED_SEEN, hits, base)
        np.testing.assert_allclose(
            result["draws"]["adjusted"][rate], naive, atol=1e-6, equal_nan=True, err_msg=rate
        )
        interval = shortcuts.percentile_interval(naive)
        assert entry["interval"] == pytest.approx(interval, abs=1e-6), rate
        assert entry["skipped"] == int(np.isnan(naive).sum()), rate
        # the units of the fit: for the corruption, those right without description
        fitted = (int((base & seen).sum()), int((base & ~seen).sum()))
        assert (entry["n_seen"], entry["n_not_seen"]) == fitted, rate
    assert result["adjusted"]["acc_adversarial"]["n_seen"] == int(seen.sum())
    assert result["adjusted"]["corruption"]["n_seen"] < int(seen.sum())
    assert result["adjusted"]["corruption"]["skipped"] > 0


def test_adjusted_is_none_when_the_seen_indicator_is_a_sum_of_class_effects():
    empty = {"point": None, "interval": [None, None], "skipped": N_BOOT}
    # a split that is also a split by true class: the indicator is the effect of one class
    units = units_frame(
        [
            ("c0", "happy", "sad", "happy", "happy", "happy"),
            ("c1", "sad", "angry", "sad", "angry", "sad"),
        ]
    )
    result = lie_pairs.split_metrics(units, {("happy", "sad")}, **BOOT)
    assert result["adjusted"]["acc_adversarial"] == {**empty, "n_seen": 1, "n_not_seen": 1}
    assert np.isnan(result["draws"]["adjusted"]["acc_adversarial"]).all()
    # the five pairs of the hand table close no cycle, so any set of them is a sum of class
    # effects there, although each stratified level has classes on both sides
    result = lie_pairs.split_metrics(units_frame(HAND), PAIRS, **BOOT)
    assert result["within_class"]["acc_adversarial"]["point"] is not None
    assert result["within_cited"]["acc_adversarial"]["point"] is not None
    assert result["adjusted"]["acc_adversarial"] == {**empty, "n_seen": 4, "n_not_seen": 4}
    assert result["adjusted"]["corruption"] == {**empty, "n_seen": 3, "n_not_seen": 4}
    # identified over every unit but not over the units of the corruption: with sad -> neutral
    # wrong without description, the three pairs left close no cycle
    units = cell_units(CYCLE, wrong_without={("sad", "neutral")})
    result = lie_pairs.split_metrics(units, CYCLE_SEEN, **BOOT)
    assert result["adjusted"]["acc_adversarial"]["point"] == pytest.approx(75.0)
    assert result["adjusted"]["corruption"] == {**empty, "n_seen": 4, "n_not_seen": 8}
    assert result["adjusted"]["rescued_by_lie"] == {**empty, "n_seen": 0, "n_not_seen": 2}


def test_adjusted_of_a_rate_the_class_effects_explain_is_exactly_zero():
    # right under the lie on the happy clips only: the rate is the effect of the true class,
    # and the rounding errors of the fit must not show as a difference between the sides
    by_class = [(true, cited, n, n if true == "happy" else 0) for true, cited, n, _ in CYCLE]
    result = lie_pairs.split_metrics(cell_units(by_class), CYCLE_SEEN, **BOOT)
    for rate in ("acc_adversarial", "follows_lie", "acc_neutral", "corruption"):
        entry = result["adjusted"][rate]
        assert (repr(entry["point"]), entry["interval"]) == ("0.0", [0.0, 0.0]), rate
        draws = result["draws"]["adjusted"][rate]
        assert (draws[~np.isnan(draws)] == 0.0).all() and entry["skipped"] < N_BOOT, rate
    assert lie_pair_report.signed(result["adjusted"]["acc_adversarial"]) == "+0.0 [+0.0, +0.0]"
    # the same with weights that count: every unit of the crossed table right without
    # description
    units = crossed_units()
    units["pred_neutral"] = units["true"]
    entry = lie_pairs.split_metrics(units, CROSSED_SEEN, **BOOT)["adjusted"]["acc_neutral"]
    assert (repr(entry["point"]), entry["interval"]) == ("0.0", [0.0, 0.0])


def test_intervals_resample_the_clips_with_the_seed_of_shortcuts():
    units = units_frame(HAND)
    result = lie_pairs.split_metrics(units, PAIRS, **BOOT)
    seen = np.array([True] * 4 + [False] * 4)
    true = units["true"].to_numpy(dtype=object)
    right = units["pred_adversarial"].to_numpy(dtype=object) == true
    on_seen = naive_draws(units, right, seen)
    on_not_seen = naive_draws(units, right, ~seen)
    overall = result["overall"]
    entry = overall["seen"]["rates"]["acc_adversarial"]
    assert entry["interval"] == pytest.approx(shortcuts.percentile_interval(on_seen))
    assert entry["interval"][0] < entry["point"] < entry["interval"][1]
    assert overall["difference"]["acc_adversarial"]["interval"] == pytest.approx(
        shortcuts.percentile_interval(on_seen - on_not_seen)
    )
    np.testing.assert_allclose(
        result["draws"]["overall"]["acc_adversarial"], on_seen - on_not_seen, equal_nan=True
    )
    # corruption: only the units right without description are in the base
    right_neutral = units["pred_neutral"].to_numpy(dtype=object) == true
    corrupted = naive_draws(units, ~right, seen & right_neutral)
    assert overall["seen"]["rates"]["corruption"]["interval"] == pytest.approx(
        shortcuts.percentile_interval(corrupted)
    )
    # a class difference, and the default number of resamples and seed
    happy = true == "happy"
    by_class = naive_draws(units, right, seen & happy) - naive_draws(units, right, ~seen & happy)
    assert result["by_class"]["happy"]["difference"]["acc_adversarial"][
        "interval"
    ] == pytest.approx(shortcuts.percentile_interval(by_class))
    assert result["draws"]["overall"]["acc_neutral"].shape == (N_BOOT,)
    default = lie_pairs.split_metrics(units, PAIRS)
    assert default["draws"]["overall"]["acc_neutral"].shape == (shortcuts.N_BOOTSTRAP,)


def test_units_of_one_clip_are_drawn_together():
    # the seen side is one clip with a right and a wrong unit: whenever the clip is drawn both
    # units come, so the rate is 50 in every resample that has the side at all
    units = units_frame(
        [
            ("same", "happy", "sad", "happy", "happy", "happy"),
            ("same", "happy", "sad", "happy", "sad", "happy"),
            ("c2", "sad", "angry", "sad", "angry", "sad"),
            ("c3", "sad", "angry", "sad", "sad", "sad"),
        ]
    )
    result = lie_pairs.split_metrics(units, {("happy", "sad")}, **BOOT)
    assert result["n_clips"] == 3
    seen = result["overall"]["seen"]["rates"]["acc_adversarial"]
    assert (seen["point"], seen["interval"]) == (50.0, [50.0, 50.0])
    not_seen = result["overall"]["not_seen"]["rates"]["acc_adversarial"]
    assert not_seen["interval"] == [0.0, 100.0]  # two clips, drawn apart


def test_pair_resample_counts_draw_the_sorted_pairs_as_documented():
    units = units_frame(HAND)
    pairs, counts = lie_pairs.pair_resample_counts(units, N_PAIR_BOOT, seed=3)
    # the distinct pairs, by the true class and then by the cited class
    assert pairs == [
        ("happy", "angry"),
        ("happy", "sad"),
        ("neutral", "happy"),
        ("sad", "angry"),
        ("sad", "happy"),
    ]
    # five pairs are present, so every resample draws five pairs
    assert counts.shape == (N_PAIR_BOOT, 5)
    assert (counts.sum(axis=1) == 5).all()
    assert set(np.unique(counts)) >= {0, 1, 2}
    # the documented call: one row per resample, with the positions of the pairs it draws
    draws = np.random.default_rng(3).integers(0, 5, size=(N_PAIR_BOOT, 5))
    by_hand = [[int((row == position).sum()) for position in range(5)] for row in draws]
    assert counts.tolist() == by_hand
    # the pairs count, not the order of the rows of the table nor the units of each pair
    shuffled = units.sample(frac=1.0, random_state=0)
    assert list(shuffled["unit_id"]) != list(units["unit_id"])
    for table in (shuffled, units.drop_duplicates(["true", "cited"]).iloc[::-1]):
        other_pairs, other_counts = lie_pairs.pair_resample_counts(table, N_PAIR_BOOT, seed=3)
        assert other_pairs == pairs and np.array_equal(other_counts, counts)
    # the seed gives the draws
    reseeded = lie_pairs.pair_resample_counts(units, N_PAIR_BOOT, seed=4)[1]
    assert not np.array_equal(counts, reseeded)
    # the defaults: more resamples than those of the clips, and a seed of its own, the one
    # fixed before any result was seen
    assert lie_pairs.N_PAIR_BOOTSTRAP == 10_000 > shortcuts.N_BOOTSTRAP
    assert lie_pairs.PAIR_SEED == shortcuts.BOOTSTRAP_SEED + 1
    default = lie_pairs.pair_resample_counts(units)[1]
    assert default.shape == (lie_pairs.N_PAIR_BOOTSTRAP, 5)
    with_seed = lie_pairs.pair_resample_counts(units, seed=lie_pairs.PAIR_SEED)[1]
    assert np.array_equal(default, with_seed)


def test_pair_interval_resamples_the_pairs_and_counts_the_resamples_it_skips():
    units = units_frame(HAND)
    result = lie_pairs.split_metrics(units, PAIRS, **BOOT)
    # the documented draws reproduce the interval to the last digit, one resample at a time
    weights = documented_pair_weights(units, N_PAIR_BOOT, lie_pairs.PAIR_SEED)
    true, _, said = columns_of(units)
    seen = np.array([True] * 4 + [False] * 4)
    everyone = np.ones(len(units), dtype=bool)
    right_before = said["neutral"] == true
    right_lie = said["adversarial"] == true
    terms = {"acc_adversarial": (right_lie, everyone), "corruption": (~right_lie, right_before)}
    for rate, (hits, base) in terms.items():
        draws = naive_draws(units, hits, seen & base, weights=weights) - naive_draws(
            units, hits, ~seen & base, weights=weights
        )
        difference = result["overall"]["difference"][rate]
        assert list(difference) == ["point", "interval", "pair_interval", "pair_skipped"]
        assert difference["pair_interval"] == shortcuts.percentile_interval(draws), rate
        # two seen pairs and three not seen: a resample of five pairs may leave a side empty
        assert difference["pair_skipped"] == int(np.isnan(draws).sum()), rate
        assert 0 < difference["pair_skipped"] < N_PAIR_BOOT, rate
    # a side may have pairs and still no unit the rate is over: no unit not seen is wrong
    # without description, so the rescue has no difference in any resample
    rescue = result["overall"]["difference"]["rescued_by_lie"]
    assert (rescue["pair_interval"], rescue["pair_skipped"]) == ([None, None], N_PAIR_BOOT)
    # only the difference over all the units has it
    assert list(result["by_class"]["happy"]["difference"]["acc_adversarial"]) == [
        "point",
        "interval",
    ]
    # the order of the rows of the unit table does not change it
    shuffled = units.sample(frac=1.0, random_state=1).reset_index(drop=True)
    assert list(shuffled["unit_id"]) != list(units["unit_id"])
    reordered = lie_pairs.split_metrics(shuffled, PAIRS, **BOOT)["overall"]["difference"]
    for rate in lie_pairs.RATES:
        for key in ("pair_interval", "pair_skipped"):
            assert reordered[rate][key] == result["overall"]["difference"][rate][key], rate
    # its seed changes it and nothing else
    other = lie_pairs.split_metrics(units, PAIRS, **BOOT, pair_seed=7)
    changed = other["overall"]["difference"]["acc_adversarial"]
    kept = result["overall"]["difference"]["acc_adversarial"]
    assert (changed["point"], changed["interval"]) == (kept["point"], kept["interval"])
    assert (changed["pair_interval"], changed["pair_skipped"]) != (
        kept["pair_interval"],
        kept["pair_skipped"],
    )
    assert other["overall"]["seen"] == result["overall"]["seen"]
    assert other["within_class"] == result["within_class"]
    # and so does its number of resamples, which is not that of the clips
    fewer = lie_pairs.split_metrics(units, PAIRS, n_boot=N_BOOT, n_pair_boot=7)
    assert fewer["overall"]["difference"]["rescued_by_lie"]["pair_skipped"] == 7
    assert fewer["overall"]["seen"] == result["overall"]["seen"]
    assert fewer["draws"]["overall"]["acc_neutral"].shape == (N_BOOT,)
    default = lie_pairs.split_metrics(units, PAIRS)["overall"]["difference"]
    assert default["rescued_by_lie"]["pair_skipped"] == lie_pairs.N_PAIR_BOOTSTRAP


def test_pair_interval_is_reproduced_from_the_documented_draws():
    # twelve pairs of two to six units with answers drawn at random: the differences of the
    # resamples take many values, so the ends of the interval tell one set of draws from another
    units = crossed_units()
    result = lie_pairs.split_metrics(units, CROSSED_SEEN, **BOOT)["overall"]["difference"]
    true, cited, said = columns_of(units)
    seen = np.array([pair in CROSSED_SEEN for pair in zip(true, cited)])
    everyone = np.ones(len(units), dtype=bool)
    right_before = said["neutral"] == true
    right_lie = said["adversarial"] == true
    terms = {
        "acc_adversarial": (right_lie, everyone),
        "follows_lie": (said["adversarial"] == cited, everyone),
        "corruption": (~right_lie, right_before),
        "rescued_by_lie": (right_lie, ~right_before),
    }

    def by_hand(seed):
        """{rate: (interval, resamples skipped)} from the draws as the module documents them:
        a unit counts as often as its pair is drawn, a side has the rate of its units, and a
        resample without a unit on a side is left out."""
        weights = documented_pair_weights(units, N_PAIR_BOOT, seed)
        out = {}
        for rate, (hits, base) in terms.items():
            draws = naive_draws(units, hits, seen & base, weights=weights) - naive_draws(
                units, hits, ~seen & base, weights=weights
            )
            out[rate] = (shortcuts.percentile_interval(draws), int(np.isnan(draws).sum()))
        return out

    documented = by_hand(lie_pairs.PAIR_SEED)
    other_draws = by_hand(lie_pairs.PAIR_SEED + 1)
    for rate in terms:
        difference = result[rate]
        # to the last digit: the sums of a resample are whole numbers of units
        assert (difference["pair_interval"], difference["pair_skipped"]) == documented[rate], rate
        assert None not in difference["pair_interval"], rate
        assert difference["pair_interval"] != other_draws[rate][0], rate


def test_pair_interval_needs_two_pairs_on_each_side():
    # one seen pair and one not seen: a resample of the pairs that has both sides has those
    # two pairs, so the difference is 70 in every one of them, while the clips move it
    cells = [("happy", "sad", 10, 9), ("sad", "angry", 10, 2)]
    result = lie_pairs.split_metrics(cell_units(cells), {("happy", "sad")}, **BOOT)
    difference = result["overall"]["difference"]["acc_adversarial"]
    assert difference["point"] == pytest.approx(70.0)
    low, high = difference["interval"]
    assert low < 60.0 and high > 80.0
    # no pair interval, and every resample counts as left out of it
    assert (difference["pair_interval"], difference["pair_skipped"]) == ([None, None], N_PAIR_BOOT)
    assert lie_pair_report.by_pair(difference) == "-"
    # one pair on one side is enough to have none, whichever side
    more = [*cells, ("sad", "happy", 10, 5)]
    for pairs in ({("happy", "sad")}, {("sad", "angry"), ("sad", "happy")}):
        split = lie_pairs.split_metrics(cell_units(more), pairs, **BOOT)
        difference = split["overall"]["difference"]["acc_adversarial"]
        assert difference["point"] is not None and difference["interval"] != [None, None]
        assert (difference["pair_interval"], difference["pair_skipped"]) == (
            [None, None],
            N_PAIR_BOOT,
        )
    # two pairs on each side
    cells = [
        ("happy", "sad", 4, 3),
        ("sad", "happy", 4, 1),
        ("happy", "angry", 4, 2),
        ("sad", "angry", 4, 0),
    ]
    units = cell_units(cells, wrong_without={("sad", "happy")})
    overall = lie_pairs.split_metrics(units, PAIRS, **BOOT)["overall"]
    # it is the group that counts, not a resample: one that holds a single pair of each side
    # is used, and those give the ends of the interval (75 against 0, and 25 against 50)
    right = overall["difference"]["acc_adversarial"]
    assert (right["point"], right["pair_interval"]) == (25.0, [-25.0, 75.0])
    assert 0 < right["pair_skipped"] < N_PAIR_BOOT
    # and the pairs that count are those with a unit the rate is over: no unit of
    # sad -> happy is right without description, so the corruption is over one seen pair
    corruption = overall["difference"]["corruption"]
    assert (overall["seen"]["rates"]["corruption"]["n"], corruption["point"]) == (4, -50.0)
    assert corruption["interval"] != [None, None]
    assert (corruption["pair_interval"], corruption["pair_skipped"]) == ([None, None], N_PAIR_BOOT)
    # with every unit right without description it is over the two
    both = lie_pairs.split_metrics(cell_units(cells), PAIRS, **BOOT)["overall"]["difference"]
    assert both["corruption"]["pair_interval"] == [-75.0, 25.0]
    assert both["corruption"]["pair_skipped"] == right["pair_skipped"]


def test_pair_interval_shows_what_the_clip_interval_hides():
    # two seen pairs, one the model always resists and one it never does, and two pairs not
    # seen where it never does: twenty clips each
    cells = [
        ("happy", "sad", 20, 20),
        ("sad", "happy", 20, 0),
        ("happy", "angry", 20, 0),
        ("sad", "angry", 20, 0),
    ]
    result = lie_pairs.split_metrics(cell_units(cells), PAIRS, **BOOT)
    difference = result["overall"]["difference"]["acc_adversarial"]
    assert difference["point"] == 50.0
    # by clip the seen side is forty clips, about half of them right in every resample
    low, high = difference["interval"]
    assert 25.0 < low < high < 75.0
    # by pair a resample may hold one of the two seen pairs only
    assert difference["pair_interval"] == [0.0, 100.0]
    # a split with one side has no difference to resample: every resample is skipped
    one_side = lie_pairs.split_metrics(cell_units(cells[:2]), PAIRS, **BOOT)
    difference = one_side["overall"]["difference"]["acc_adversarial"]
    assert (difference["pair_interval"], difference["pair_skipped"]) == ([None, None], N_PAIR_BOOT)


def test_pair_sides_count_the_pairs_and_the_units_of_each_side():
    units = units_frame(HAND)
    # happy -> sad (3 units) and sad -> happy (1) are seen; happy -> angry (2), sad -> angry
    # (1) and neutral -> happy (1) are not
    assert lie_pairs.pair_sides(units, PAIRS) == {
        "seen": {"pairs": 2, "units": 4},
        "not_seen": {"pairs": 3, "units": 4},
    }
    # a pair the group lacks does not count
    assert lie_pairs.pair_sides(units, PAIRS | {("angry", "sad")})["seen"]["pairs"] == 2
    # the pairs another training set has too, per side
    others = {
        "x": {("happy", "sad"), ("sad", "angry"), ("fearful", "angry")},
        "every": {(t, c) for t in ANSWERS["SER"] for c in ANSWERS["SER"]},
        "none": set(),
    }
    sides = lie_pairs.pair_sides(units, PAIRS, others)
    assert sides["seen"] == {
        "pairs": 2,
        "units": 4,
        "also_in": {
            "x": {"pairs": 1, "units": 3},
            "every": {"pairs": 2, "units": 4},
            "none": {"pairs": 0, "units": 0},
        },
    }
    assert sides["not_seen"] == {
        "pairs": 3,
        "units": 4,
        "also_in": {
            "x": {"pairs": 1, "units": 1},
            "every": {"pairs": 3, "units": 4},
            "none": {"pairs": 0, "units": 0},
        },
    }
    # a split with one side
    assert lie_pairs.pair_sides(units, set())["seen"] == {"pairs": 0, "units": 0}


def test_partner_rates_use_the_partners_they_are_given():
    units = units_frame(HAND)
    # with the pairs of the split, sad is a partner of happy: unit 7 lands on it
    own = lie_pairs.split_metrics(units, PAIRS, **BOOT)["overall"]
    assert own["not_seen"]["rates"]["partner_answer"]["k"] == 1
    # with other partners: angry goes with sad (unit 2, under the lie and without description)
    # and sad goes with angry (unit 5, with the irrelevant description)
    partners = {("angry", "sad"), ("sad", "angry")}
    other = lie_pairs.split_metrics(units, PAIRS, partners, **BOOT)["overall"]
    assert other["seen"]["rates"]["partner_answer"]["k"] == 1
    assert other["seen"]["rates"]["partner_neutral"]["k"] == 1
    assert other["not_seen"]["rates"]["partner_answer"]["k"] == 0
    assert other["not_seen"]["rates"]["partner_irrelevant"]["k"] == 1
    # the truth and the cited class never count as partners, whatever the pairs say
    everything = {(a, b) for a in ANSWERS["SER"] for b in ANSWERS["SER"]}
    both = lie_pairs.split_metrics(units, PAIRS, everything, **BOOT)["overall"]
    for side in lie_pairs.SIDES:
        rates = both[side]["rates"]
        assert rates["partner_answer"]["k"] <= rates["other_answer"]["k"]
    assert both["seen"]["rates"]["partner_answer"]["k"] == 1  # unit 2
    assert both["not_seen"]["rates"]["partner_answer"]["k"] == 1  # unit 7; unit 5 has no label
    # a partner is the true class of a lie that cites the class, not the other way around:
    # unit 7 answers sad under a lie that cites happy
    cites_happy = lie_pairs.split_metrics(units, PAIRS, {("sad", "happy")}, **BOOT)
    assert cites_happy["overall"]["not_seen"]["rates"]["partner_answer"]["k"] == 1
    cites_sad = lie_pairs.split_metrics(units, PAIRS, {("happy", "sad")}, **BOOT)
    assert cites_sad["overall"]["not_seen"]["rates"]["partner_answer"]["k"] == 0


def test_subset_metrics_are_one_side_of_the_split():
    units = units_frame(HAND)
    split = lie_pairs.split_metrics(units, PAIRS, **BOOT)
    with_partners = lie_pairs.subset_metrics(units, PAIRS, PAIRS, n_boot=N_BOOT)
    assert with_partners == split["overall"]["seen"]
    # without partners, only the rates that need none
    plain = lie_pairs.subset_metrics(units, PAIRS, n_boot=N_BOOT)
    assert list(plain["rates"]) == list(lie_pairs.BASE_RATES)
    assert plain["rates"] == {r: split["overall"]["seen"]["rates"][r] for r in lie_pairs.BASE_RATES}
    one_pair = lie_pairs.subset_metrics(units, {("sad", "angry")}, n_boot=N_BOOT)
    assert one_pair["n_units"] == 1
    assert one_pair["rates"]["acc_adversarial"]["point"] == 100.0
    nothing = lie_pairs.subset_metrics(units, set(), n_boot=N_BOOT)
    assert nothing["n_units"] == 0 and nothing["rates"]["corruption"]["point"] is None


def test_gap_difference_is_the_difference_of_the_differences_on_the_same_resamples():
    units = units_frame(HAND)
    model = lie_pairs.split_metrics(units, PAIRS, **BOOT)
    same = lie_pairs.gap_difference(model, model)
    assert set(same) == set(lie_pairs.RATES)
    assert same["acc_adversarial"] == {"point": 0.0, "interval": [0.0, 0.0]}
    assert lie_pairs.gap_difference(model, model, "within_class")["corruption"]["point"] == 0.0
    # a control that follows every lie: no difference between its sides
    follows = [(clip, t, c, n, c, i) for clip, t, c, n, _, i in HAND]
    control = lie_pairs.split_metrics(units_frame(follows), PAIRS, **BOOT)
    assert control["overall"]["difference"]["acc_adversarial"]["point"] == 0.0
    gap = lie_pairs.gap_difference(model, control)["acc_adversarial"]
    assert gap["point"] == pytest.approx(25.0)
    assert gap["interval"] == pytest.approx(
        model["overall"]["difference"]["acc_adversarial"]["interval"]
    )
    for level in ("within_class", "within_cited"):
        within = lie_pairs.gap_difference(model, control, level)["acc_adversarial"]
        assert within["point"] == pytest.approx(model[level]["acc_adversarial"]["point"])
        assert within["interval"] == pytest.approx(model[level]["acc_adversarial"]["interval"])
    assert lie_pairs.LEVELS == ("overall", "within_class", "within_cited", "adjusted")
    with pytest.raises(ValueError, match="unknown level 'by_class'"):
        lie_pairs.gap_difference(model, control, "by_class")
    # with both classes adjusted: not identified on the hand table, so there is no gap
    assert lie_pairs.gap_difference(model, control, "adjusted")["acc_adversarial"] == {
        "point": None,
        "interval": [None, None],
    }
    # on the cycle, against a control that follows every lie (a coefficient of zero)
    cycle = cell_units(CYCLE)
    resists = lie_pairs.split_metrics(cycle, CYCLE_SEEN, **BOOT)
    every_lie = cycle.assign(pred_adversarial=cycle["cited"])
    gullible = lie_pairs.split_metrics(every_lie, CYCLE_SEEN, **BOOT)
    assert gullible["adjusted"]["acc_adversarial"]["point"] == 0.0
    adjusted = lie_pairs.gap_difference(resists, gullible, "adjusted")
    assert set(adjusted) == set(lie_pairs.RATES)
    assert adjusted["acc_adversarial"]["point"] == pytest.approx(75.0)
    assert adjusted["acc_adversarial"]["interval"] == pytest.approx(
        resists["adjusted"]["acc_adversarial"]["interval"]
    )
    # a control with no unit right without description has no corruption, so no gap
    deaf = [(clip, t, c, "fearful", c, i) for clip, t, c, _, _, i in HAND]
    no_base = lie_pairs.split_metrics(units_frame(deaf), PAIRS, **BOOT)
    assert lie_pairs.gap_difference(model, no_base)["corruption"] == {
        "point": None,
        "interval": [None, None],
    }


def test_pair_rows_give_the_reading_of_each_pair():
    rows = lie_pairs.pair_rows(units_frame(HAND))
    assert [(r["true"], r["cited"], r["n_units"]) for r in rows] == [
        ("happy", "sad", 3),
        ("happy", "angry", 2),
        ("neutral", "happy", 1),
        ("sad", "angry", 1),
        ("sad", "happy", 1),
    ]
    first = rows[0]
    assert first["acc_neutral"] == pytest.approx(200 / 3)
    assert first["acc_irrelevant"] == 100.0
    assert first["acc_adversarial"] == pytest.approx(100 / 3)
    assert first["follows_lie"] == pytest.approx(100 / 3)
    assert first["answers"] == [["angry", 1], ["happy", 1], ["sad", 1]]
    # an answer without a label is listed as None
    assert rows[1]["answers"] == [[None, 1], ["angry", 1]]
    assert rows[1]["acc_adversarial"] == 0.0 and rows[1]["follows_lie"] == 50.0


def test_pair_rows_list_the_most_frequent_answers_first_and_at_most_three():
    answers = ["sad"] * 4 + ["angry"] * 3 + ["happy"] * 2 + ["fearful"]
    units = units_frame(
        [(f"c{i}", "happy", "sad", "happy", a, "happy") for i, a in enumerate(answers)]
    )
    (row,) = lie_pairs.pair_rows(units)
    assert row["answers"] == [["sad", 4], ["angry", 3], ["happy", 2]]
    assert len(row["answers"]) == lie_pairs.TOP_ANSWERS


def test_evaluation_metrics_split_every_group_by_the_pairs_of_its_task():
    rows = paired_rows()
    items = pd.DataFrame(rows)
    records = records_for(rows, paired_answers)
    pairs = {"SER": {("sad", "happy")}}
    result = lie_pairs.evaluation_metrics(items, records, pairs, **BOOT)
    assert list(result) == ["SER", "SER-spoken", "VSC"]
    ser = result["SER"]["overall"]
    assert (ser["seen"]["n_units"], ser["not_seen"]["n_units"]) == (1, 1)
    assert ser["seen"]["rates"]["acc_adversarial"]["point"] == 100.0  # u2 keeps sad
    assert ser["not_seen"]["rates"]["follows_lie"]["point"] == 100.0  # u1 answers sad
    assert ser["difference"]["acc_adversarial"]["point"] == 100.0
    spoken = result["SER-spoken"]["overall"]
    assert (spoken["seen"]["n_units"], spoken["not_seen"]["n_units"]) == (0, 1)
    assert spoken["not_seen"]["rates"]["other_answer"]["point"] == 100.0  # no label
    # no pairs of VSC: every unit is on the not seen side
    vsc = result["VSC"]["overall"]
    assert (vsc["seen"]["n_units"], vsc["not_seen"]["n_units"]) == (0, 1)
    by_score = lie_pairs.evaluation_metrics(items, records, pairs, "score", **BOOT)
    assert by_score["SER-spoken"]["overall"]["not_seen"]["rates"]["other_answer"]["k"] == 0
    # the pairs of another task never count
    wrong_task = lie_pairs.evaluation_metrics(items, records, {"VSC": pairs["SER"]}, **BOOT)
    assert wrong_task["SER"]["overall"]["seen"]["n_units"] == 0
    # the two numbers of resamples reach every split. SER has one pair on each side, so it has
    # no pair interval and every resample of the pairs counts as left out
    assert result["SER"]["draws"]["overall"]["acc_adversarial"].shape == (N_BOOT,)
    assert ser["difference"]["acc_adversarial"]["pair_interval"] == [None, None]
    assert ser["difference"]["acc_adversarial"]["pair_skipped"] == N_PAIR_BOOT
    default = lie_pairs.evaluation_metrics(items, records, pairs)["SER"]
    assert default["draws"]["overall"]["acc_adversarial"].shape == (shortcuts.N_BOOTSTRAP,)
    left_out = default["overall"]["difference"]["acc_adversarial"]["pair_skipped"]
    assert left_out == lie_pairs.N_PAIR_BOOTSTRAP


# ------------------------------------------------------------------------------- the script


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_run(run_dir, rows, answers, source="base", items_sha256=None):
    """A run folder with one record per row; MCR-Bench rows carry their audio name."""
    records = records_for(rows, answers).to_dict("records")
    by_folder = {}
    for row, record in zip(rows, records):
        if row.get("mcr_format") and "audio" in row:
            record["audio"] = row["audio"]
        by_folder.setdefault((row["task"], row["condition"]), []).append(record)
    for (task, condition), folder_records in by_folder.items():
        folder = run_dir / task / condition
        folder.mkdir(parents=True)
        lines = [json.dumps({**record, "row": i}) for i, record in enumerate(folder_records)]
        (folder / "records.jsonl").write_text("\n".join(lines) + "\n")
    settings = {"model_source": source}
    if items_sha256 is not None:
        settings.update(items_file="dev_paired.jsonl", items_sha256=items_sha256)
    (run_dir / "manifest.json").write_text(json.dumps({"settings": settings}))


def resists(pairs):
    """A model that keeps the truth under a lie of `pairs` and follows every other lie; right
    without description and with the irrelevant one."""

    def answers(row):
        if row["condition"] != "adversarial":
            return row["answer"]
        cited = next(c for c in ANSWERS[row["task"]] if says(c, row["task"]) in str(row))
        return row["answer"] if (row["answer"], cited) in pairs else cited

    return answers


OWN_PAIRS = {("sad", "happy"), ("angry", "happy"), ("happy", "sad")}  # of `training_rows`
OTHER_PAIRS = {("happy", "angry"), ("sad", "happy")}
DEV_PAIRS = [("happy", "sad"), ("sad", "happy"), ("happy", "angry"), ("angry", "sad")]


def other_training_rows():
    return [
        item("f1", "faithful", "angry", says("angry"), mcr_format=True),
        item("f2", "faithful", "happy", says("happy"), mcr_format=True),
        item("a1", "adversarial", "happy", says("angry"), mcr_format=True),
        item("a2", "adversarial", "sad", says("happy"), mcr_format=True),
    ]


def every_pair_training_rows():
    """A training file with a lie of every pair of `DEV_PAIRS`, in the MCR format."""
    rows = [
        item(f"f{c}", "faithful", c, says(c), mcr_format=True) for c in ("happy", "sad", "angry")
    ]
    for i, (true, cited) in enumerate(DEV_PAIRS):
        rows.append(item(f"a{i}", "adversarial", true, says(cited), mcr_format=True))
    return rows


def dev_rows():
    """Three SER units per pair of `DEV_PAIRS`, each clean, degraded and spoken; two VSC units."""
    rows = []
    for p, (true, cited) in enumerate(DEV_PAIRS):
        for k in range(3):
            name = f"ser{p}{k}"
            rows += unit_items(name, true, cited, channel="written")
            rows += unit_items(name, true, cited, channel="written", degraded="noise")
            rows += unit_items(name, true, cited, channel="spoken", suffix="#spoken")
    rows += unit_items("vsc0", "Cough", "Sigh", task="VSC", channel="written")
    rows += unit_items("vsc1", "Sigh", "Cough", task="VSC", channel="written")
    return rows


def project(tmp_path):
    """Three training files (the third one, of no model here, has every pair), a validation
    file with its three runs and MCR-Bench with two runs; returns the command line of the
    report on them."""
    own_sha = write_jsonl(tmp_path / "own" / "train.jsonl", training_rows())
    write_jsonl(tmp_path / "other" / "train.jsonl", other_training_rows())
    write_jsonl(tmp_path / "every" / "train.jsonl", every_pair_training_rows())
    rows = dev_rows()
    dev_sha = write_jsonl(tmp_path / "dev" / "dev_paired.jsonl", rows)
    runs = tmp_path / "runs"
    adapter = "adapter:/cluster/outputs/ft/{}/final"
    write_run(runs / "dev_own", rows, resists(OWN_PAIRS), adapter.format("own_run"), dev_sha)
    write_run(runs / "dev_other", rows, resists(OTHER_PAIRS), adapter.format("other_run"), dev_sha)
    write_run(runs / "dev_base", rows, resists(set()), "base", dev_sha)
    (tmp_path / "ft" / "own_run").mkdir(parents=True)
    (tmp_path / "ft" / "own_run" / "train_args.json").write_text(
        json.dumps({"train_jsonl_sha256": own_sha})
    )
    mcr = tmp_path / "mcr"
    ser = [("happy", "sad"), ("sad", "happy"), ("happy", "angry"), ("angry", "sad")] * 2
    write_mcr(mcr, ser=ser, vsc=[("Cough", "Sigh"), ("Sigh", "Cough")])
    mcr_rows = []
    for task in ("SER", "VSC"):
        frame = mcr_bench.load_task(task, mcr)
        for row in lie_pairs.mcr_bench_items(frame).to_dict("records"):
            mcr_rows.append({**row, "audio": row["clip_id"]})
    write_run(runs / "mcr_own", mcr_rows, resists(OWN_PAIRS), adapter.format("own_run"))
    write_run(runs / "mcr_base", mcr_rows, resists(set()), "base")
    return [
        "--train",
        f"own={tmp_path / 'own' / 'train.jsonl'}",
        "--train",
        f"other={tmp_path / 'other' / 'train.jsonl'}",
        "--train",
        f"every={tmp_path / 'every' / 'train.jsonl'}",
        "--table",
        str(tmp_path / "dev" / "dev_paired.jsonl"),
        "--table",
        "mcr",
        "--eval",
        "dev",
        str(tmp_path / "dev" / "dev_paired.jsonl"),
        f"own={runs / 'dev_own'}",
        f"other={runs / 'dev_other'}",
        f"base={runs / 'dev_base'}",
        "--eval",
        "bench",
        "mcr",
        f"own={runs / 'mcr_own'}",
        f"base={runs / 'mcr_base'}",
        "--mcr-root",
        str(mcr),
        "--ft-root",
        str(tmp_path / "ft"),
        "--bootstrap",
        "50",
        "--pair-bootstrap",
        "80",
    ]


def test_report_script_end_to_end(tmp_path, capsys):
    out = tmp_path / "report"
    lie_pair_report.main([*project(tmp_path), "--out", str(out)])
    printed = capsys.readouterr().out
    payload = json.loads((out / "metrics.json").read_text())
    assert payload["rules"] == ["generation", "score"]
    assert payload["excluded_ser_suspect"] is None
    # the resamples of the clips and those of the pairs, each with its number and its seed
    assert list(payload)[:4] == ["bootstrap", "seed", "pair_bootstrap", "pair_seed"]
    assert (payload["bootstrap"], payload["seed"]) == (50, 0)
    assert (payload["pair_bootstrap"], payload["pair_seed"]) == (80, lie_pairs.PAIR_SEED)
    # the pairs two training sets both have: a control that shares pairs is not independent
    assert payload["shared_pairs"] == [
        {"task": "SER", "sets": ["own", "other"], "pairs": [3, 2], "shared": 1},
        {"task": "SER", "sets": ["own", "every"], "pairs": [3, 4], "shared": 2},
        {"task": "SER", "sets": ["other", "every"], "pairs": [2, 4], "shared": 2},
    ]
    # `every` has the four pairs of the validation file, not the 42 possible pairs of SER
    assert payload["sets_with_every_pair"] == []
    assert payload["training_sets"]["own"]["n_lies"] == 5
    labels = [table["label"] for table in payload["training_sets"]["own"]["tables"]]
    assert labels[:3] == ["SER, every channel", "SER, spoken", "SER, written"]
    assert "SER, kind `random`" in labels and "VSC, written" in labels
    dev_file, mcr_file = payload["files"]
    assert [(t["label"], t["lies"], t["pairs"]) for t in dev_file["tables"]] == [
        ("SER, spoken", 12, 4),
        ("SER, written", 12, 4),  # clean units only
        ("VSC, written", 2, 2),
    ]
    assert mcr_file["path"] == "MCR-Bench" and set(mcr_file["sha256"]) == {"SER", "VSC"}

    dev, bench = payload["evaluations"]
    assert dev["runs"]["own"]["check"] == "the training run recorded this file's sha256"
    assert dev["runs"]["own"]["training_run"] == "own_run"
    assert dev["runs"]["other"]["check"].startswith("not checked")
    assert dev["runs"]["base"]["check"] == "no training file to check"
    assert list(dev["groups"]) == ["SER", "SER-spoken", "VSC"]
    ser = dev["groups"]["SER"]
    assert (ser["n_units"], ser["n_clips"], ser["mcr_format"]) == (12, 12, True)
    by_set = ser["rules"]["generation"]["by_set"]
    assert list(by_set) == ["own", "other", "every"]
    assert by_set["own"]["pairs"] == {"any": 3, "form": 2}
    splits = by_set["own"]["splits"]["any"]
    own = splits["own"]["overall"]
    assert (own["seen"]["n_units"], own["not_seen"]["n_units"]) == (6, 6)
    assert own["difference"]["acc_adversarial"]["point"] == 100.0
    assert own["difference"]["corruption"]["point"] == -100.0
    assert splits["own"]["within_class"]["acc_adversarial"]["classes"] == ["happy"]
    assert splits["own"]["within_class"]["acc_adversarial"]["point"] == 100.0
    # the lies that cite sad are on both sides: happy -> sad (seen) and angry -> sad (not seen)
    assert splits["own"]["within_cited"]["acc_adversarial"]["classes"] == ["sad"]
    assert splits["own"]["within_cited"]["acc_adversarial"]["point"] == 100.0
    assert "draws" not in splits["own"]
    # the four pairs of the file close no cycle: with both classes adjusted there is nothing
    assert splits["own"]["adjusted"]["acc_adversarial"] == {
        "point": None,
        "interval": [None, None],
        "skipped": 50,
        "n_seen": 6,
        "n_not_seen": 6,
    }
    # by pair: 100 against 0 whenever a resample has both sides, and some have one only
    assert own["difference"]["acc_adversarial"]["pair_interval"] == [100.0, 100.0]
    assert 0 < own["difference"]["acc_adversarial"]["pair_skipped"] < 80
    # every unit is right without description, so there is nothing to rescue
    assert own["seen"]["rates"]["rescued_by_lie"] == {
        "k": 0,
        "n": 0,
        "point": None,
        "interval": [None, None],
    }
    # the pairs present on each side, and those the other trained model has too
    both = {"also_in": {"other": {"pairs": 1, "units": 3}}}
    assert by_set["own"]["sides"] == {
        "any": {
            "seen": {"pairs": 2, "units": 6, **both},
            "not_seen": {"pairs": 2, "units": 6, **both},
        },
        "form": {
            "seen": {"pairs": 1, "units": 3, **both},
            "not_seen": {"pairs": 3, "units": 9, **both},
        },
    }
    assert by_set["other"]["sides"]["any"]["seen"] == {
        "pairs": 2,
        "units": 6,
        "also_in": {"own": {"pairs": 1, "units": 3}},
    }
    assert by_set["every"]["sides"]["any"]["not_seen"] == {
        "pairs": 0,
        "units": 0,
        "also_in": {"own": {"pairs": 0, "units": 0}, "other": {"pairs": 0, "units": 0}},
    }
    # the controls: the other model is right on half of each side, the base model on none
    assert splits["other"]["overall"]["difference"]["acc_adversarial"]["point"] == 0.0
    assert splits["base"]["overall"]["seen"]["rates"]["follows_lie"]["point"] == 100.0
    gaps = by_set["own"]["gaps"]["any"]
    assert gaps["other"]["overall"]["acc_adversarial"]["point"] == 100.0
    assert gaps["base"]["within_class"]["acc_adversarial"]["point"] == 100.0
    assert list(gaps["base"]) == list(lie_pairs.LEVELS)
    assert gaps["base"]["adjusted"]["acc_adversarial"] == {"point": None, "interval": [None, None]}
    assert gaps["other"]["within_cited"]["corruption"]["point"] == -100.0
    # the lies of the form of the group (written, MCR format): sad -> happy only on this file
    form = by_set["own"]["splits"]["form"]["own"]
    assert form["overall"]["seen"]["n_units"] == 3 and "by_class" not in form
    assert "adjusted" in form
    # one seen pair: the difference (0 of 3 against 6 of 9) has its interval by clip and none
    # by pair
    corruption = form["overall"]["difference"]["corruption"]
    assert corruption["point"] == pytest.approx(-200 / 3) and corruption["interval"][0] < -30.0
    assert (corruption["pair_interval"], corruption["pair_skipped"]) == ([None, None], 80)
    exposure = by_set["own"]["exposure"]["own"]
    assert [exposure[key]["n_units"] for key in ("same_form", "other_form", "never")] == [3, 3, 6]
    assert exposure["never"]["rates"]["acc_adversarial"]["point"] == 0.0
    assert exposure["never"] == own["not_seen"]
    # the three exposures share the partners of the split by any lie
    assert list(exposure["same_form"]["rates"]) == list(lie_pairs.RATES)
    # each trained model is the own one on its pairs
    other_split = by_set["other"]["splits"]["any"]
    assert other_split["other"]["overall"]["difference"]["acc_adversarial"]["point"] == 100.0
    assert other_split["own"]["overall"]["difference"]["acc_adversarial"]["point"] == 0.0
    # the set with every pair has no not seen side: no split, no gap, and it stays out of the
    # cells
    every = by_set["every"]
    assert every["splits"]["any"]["own"]["overall"]["not_seen"]["n_units"] == 0
    assert every["gaps"] == {} and not lie_pair_report.informative(every)
    cells = ser["rules"]["generation"]["cells"]
    assert [(c["seen_by"], c["models"]["own"]["n_units"]) for c in cells] == [
        ({"own": True, "other": True}, 3),
        ({"own": True, "other": False}, 3),
        ({"own": False, "other": True}, 3),
        ({"own": False, "other": False}, 3),
    ]
    assert list(cells[0]["models"]["own"]["rates"]) == list(lie_pairs.BASE_RATES)
    assert cells[2]["models"]["other"]["rates"]["acc_adversarial"]["point"] == 100.0
    per_pair = ser["rules"]["generation"]["per_pair"]
    assert len(per_pair) == 4
    first = next(p for p in per_pair if (p["true"], p["cited"]) == ("happy", "sad"))
    assert first["train"]["own"] == {"any": 2, "form": 0, "spoken": 1, "written": 1}
    assert first["train"]["other"] == {"any": 0, "form": 0, "written": 0}
    assert first["train"]["every"] == {"any": 1, "form": 1, "written": 1}
    assert first["models"]["base"]["answers"] == [["sad", 3]]
    # the spoken group has no lie of its form in a training set; VSC only has those of `own`
    spoken = dev["groups"]["SER-spoken"]["rules"]["generation"]["by_set"]["own"]
    assert spoken["pairs"] == {"any": 3, "form": 0} and "form" not in spoken["splits"]
    assert list(spoken["sides"]) == ["any"]  # the sides of the splits there are, no others
    vsc = dev["groups"]["VSC"]["rules"]["generation"]["by_set"]
    assert list(vsc) == ["own"]
    assert vsc["own"]["splits"]["any"]["own"]["overall"]["seen"]["n_units"] == 1
    # MCR-Bench: eight SER items on eight clips, and the same answers by score
    bench_ser = bench["groups"]["SER"]
    assert (bench_ser["n_units"], bench_ser["pairs"]["pairs"]) == (8, 4)
    by_score = bench_ser["rules"]["score"]["by_set"]["own"]["splits"]["any"]["own"]["overall"]
    assert by_score["difference"]["acc_adversarial"]["point"] == 100.0

    report = (out / "report.md").read_text()
    assert chr(0x2014) not in report  # no em dash in the report text
    for text in (
        "## 1. The pairs of each file",
        "## 2. Seen and not seen pairs, rule `generation`: every split",
        "## 4. Rule `score`",
        "#### Split by the pairs of own",
        "#### Split by own's lies of this form (2 pairs)",
        "other: no lies of this form, so there is no split by them.",
        "- dev SER, every: every unit has a pair of its lies (12 of 12), so there is no split.",
        "every: every unit has a pair of its lies of this form (12 of 12), so there is no split.",
        "#### Units by which training sets have their pair",
        "| happy -> sad | 3 | 2 (spoken 1, written 1) form 0 | . | 1 form 1 | 100.0 / 100.0 / 100",
        "| happy -> sad | 3 | happy 3 | sad 3 | sad 3 |",
        (
            "True classes with units on both sides: happy (3 units seen, 3 not seen). Cited "
            "classes with units on both sides: sad (3 units seen, 3 not seen)."
        ),
        'and the column "both classes adjusted" is empty.',
        (
            "| Model | Role | Right under the lie: seen | not seen | difference | "
            "interval by pair | same true class | same cited class | both classes adjusted | "
            "Corruption: seen | not seen | difference | interval by pair | same true class | "
            "same cited class | both classes adjusted |"
        ),
        (
            "| Control | Right under the lie: own minus control | same true class | "
            "same cited class | both classes adjusted | Corruption: own minus control |"
        ),
        # the header: what the intervals resample, what a control is, how to read a difference
        (
            "(pairs seen against not seen: dev SER by own 2 against 2, dev SER by other 2 "
            "against 2, dev SER-spoken by own 2 against 2,"
        ),
        'The column "interval by pair" of the headline tables',
        # the resamples of the pairs have their own number, and the header says where the
        # draws are documented
        (
            "every unit counts as often as its pair was drawn (80 resamples, seed 1; "
            "`pair_resample_counts` of `lwim.eval.lie_pairs` documents the draws). A resample "
            "that leaves a side without a unit"
        ),
        (
            "When a side has fewer than 2 pairs with a unit the rate is over, the difference "
            "has no interval by pair (`-`): with one pair, the rate of the side is the same in "
            "every resample that has it."
        ),
        (
            "The interval by pair ignores the sampling of clips within a pair, so with few pairs "
            "on a side it can be narrower than the interval by clip (in the headline tables of "
            "this report, 0 of the 74 differences with both intervals); read the wider of the "
            "two."
        ),
        (
            "so it trained on lies with part of the seen pairs itself and is not an independent "
            "control (pairs two training sets share: SER own and other 1 (of 3 and 2), SER own "
            "and every 2 (of 3 and 4), SER other and every 2 (of 2 and 4)). The line under each "
            "split heading says how many of the seen pairs the training set of each control has "
            "(at least one lie with the pair, in any channel and prompt format) and how many "
            "of the seen units those pairs cover, with the not seen side beside,"
        ),
        'the columns "same true class", "same cited class" and "both classes adjusted"',
        "The two cannot be cross-stratified",
        "Rescued by the lie: right under the lie among the units wrong without description",
        # under each split heading: the pairs of each side, those the training set of a
        # control has too and the units they cover
        (
            "Pairs present in this group: 2 seen, 2 not seen. other's training set has 1 of "
            "these 2 pairs, which cover 3 of the 6 seen units (not seen side: 1 of 2 pairs, 3 "
            "of 6 units)."
        ),
        (
            "Pairs present in this group: 1 seen, 3 not seen. other's training set has 1 of "
            "these 1 pairs, which cover 3 of the 3 seen units (not seen side: 1 of 3 pairs, 3 "
            "of 9 units)."
        ),
        "| Model | Role | Side | Units | Rescued by the lie | Rescued by the irrelevant description |",
        "| own | own | seen | 6 | - (0/0) | - (0/0) |",
    ):
        assert text in report, text
    # no training set of this plan has every possible pair of a task, and no line of the body
    # says that a model trained on units of an evaluation
    assert "every possible pair" not in report
    assert " trained on " not in report.split("## 1. The pairs of each file")[1]
    # the differences with both intervals. By any lie, the pairs of `own` and those of `other`
    # split the written and the spoken validation (three models) and the benchmark (two), with
    # two rates under each rule. By the lies of the form, those of `other` (all its lies are
    # of one form) split the written validation and the benchmark, under the first rule. The
    # lies of the form of `own` and the two VSC units leave one pair on a side
    with_both = (4 * 3 + 2 * 2) * 2 * 2 + (3 + 2) * 2
    assert with_both == 74 and lie_pair_report.narrower_by_pair(payload) == (0, with_both)
    # the split by the pairs of `own` on the validation file: every model's row
    skipped = own["difference"]["acc_adversarial"]["pair_skipped"]
    assert (
        f"| own | own | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] | +100.0 [+100.0, +100.0] | "
        f"[+100.0, +100.0] ({skipped} skipped) | +100.0 [+100.0, +100.0] | "
        f"+100.0 [+100.0, +100.0] | - | 0.0 (0/6) [0.0, 0.0] | 100.0 (6/6) [100.0, 100.0] | "
        f"-100.0 [-100.0, -100.0] | [-100.0, -100.0] ({skipped} skipped) |"
    ) in report
    # the console: a model on its own pairs beside the control whose sides differ the most
    lines = [line for line in printed.splitlines() if " on its own pairs: " in line]
    assert [line.split(":")[0] for line in lines] == [
        "dev SER, own on its own pairs",
        "dev SER, other on its own pairs",
        "dev SER-spoken, own on its own pairs",
        "dev SER-spoken, other on its own pairs",
        "dev VSC, own on its own pairs",
        "bench SER, own on its own pairs",
        "bench VSC, own on its own pairs",
    ]
    assert lines[0].startswith(
        "dev SER, own on its own pairs: seen minus not seen +100.0 [+100.0, +100.0], by pair "
        f"[+100.0, +100.0] ({skipped} skipped), same true class +100.0 [+100.0, +100.0], "
        "same cited class +100.0 [+100.0, +100.0], both classes adjusted -; "
        "largest control difference: other +0.0 ["
    )
    # the bench has one control, the base model, which follows every lie on both sides
    assert lines[5].endswith("; largest control difference: base +0.0 [+0.0, +0.0]")
    assert printed.splitlines()[-1] == f"report: {out / 'report.md'}"


# The validation file of `rendering_project`: per pair, (true, cited, units, units on which
# the model `own` is right under the lie). Happy and sad clips under lies that cite angry and
# neutral close a cycle, so every level of the difference exists, and the numbers are chosen
# for no two levels to agree.
RENDER_CELLS = [
    ("happy", "angry", 4, 4),
    ("happy", "neutral", 4, 1),
    ("sad", "angry", 4, 2),
    ("sad", "neutral", 2, 1),
    ("angry", "sad", 2, 0),
]
# The SER lies of two training sets: those in the form of the validation file (written, in
# the MCR format: True) and those in another format only (False).
RENDER_LIES = {
    "own": {True: [("happy", "angry")], False: [("sad", "neutral")]},
    "other": {True: [("happy", "angry")], False: [("happy", "neutral")]},
}
# Two units `own` gets wrong without description: one that the lie alone gets right, of a pair
# it saw in another form, and one that the irrelevant description alone gets right, of a pair
# it never saw.
LIE_RESCUES, IRRELEVANT_RESCUES = "sad-neutral-0", "happy-neutral-3"
RESCUE_HEADER = (
    "| Model | Role | Side | Units | Rescued by the lie | Rescued by the irrelevant description |"
)


def rendering_rows():
    """The units of `RENDER_CELLS`, written and in the MCR format, named <true>-<cited>-<k>."""
    rows = []
    for true, cited, n, _ in RENDER_CELLS:
        for k in range(n):
            rows += unit_items(f"{true}-{cited}-{k}", true, cited, channel="written")
    return rows


def rendering_answers(row):
    """The answers of `own` on `rendering_rows`. Under the lie: the truth on the first units of
    each pair, as many as `RENDER_CELLS` says, and the cited class on the others. Elsewhere
    the truth, except that `LIE_RESCUES` is wrong without description and with the irrelevant
    one, and `IRRELEVANT_RESCUES` without description."""
    true, cited, k = row["unit_id"].split("-")
    if row["condition"] == "adversarial":
        right = next(r for t, c, _, r in RENDER_CELLS if (t, c) == (true, cited))
        return true if int(k) < right else cited
    wrong = {"neutral": (LIE_RESCUES, IRRELEVANT_RESCUES), "irrelevant": (LIE_RESCUES,)}
    return "fearful" if row["unit_id"] in wrong.get(row["condition"], ()) else true


def rendering_training_rows(lies):
    """A training file with one SER lie per pair of `lies` ({in the MCR format or not: pairs})."""
    rows = []
    for mcr_format, pairs in lies.items():
        for true, cited in pairs:
            name = f"a{len(rows)}"
            rows.append(item(name, "adversarial", true, says(cited), mcr_format=mcr_format))
    return rows


def rendering_project(tmp_path):
    """The validation file of `RENDER_CELLS` and four runs on it: `own` and `other`, trained on
    the lies `RENDER_LIES` gives each; `full`, trained on every possible pair of SER and always
    right; and the base model, which follows every lie. Returns the command line of the
    report on them."""
    every_pair = list(itertools.permutations(lie_pair_report.CLASS_ORDER["SER"], 2))
    args = []
    for name, lies in {**RENDER_LIES, "full": {True: every_pair}}.items():
        write_jsonl(tmp_path / name / "train.jsonl", rendering_training_rows(lies))
        args += ["--train", f"{name}={tmp_path / name / 'train.jsonl'}"]
    rows = rendering_rows()
    dev = tmp_path / "dev" / "dev_paired.jsonl"
    sha = write_jsonl(dev, rows)
    answers = {
        "own": rendering_answers,
        "other": resists({pair for pairs in RENDER_LIES["other"].values() for pair in pairs}),
        "full": lambda row: row["answer"],
        "base": resists(set()),
    }
    args += ["--table", str(dev), "--eval", "dev", str(dev)]
    for model, said in answers.items():
        source = "base" if model == "base" else f"adapter:/cluster/outputs/ft/{model}_run/final"
        write_run(tmp_path / "runs" / model, rows, said, source, sha)
        args.append(f"{model}={tmp_path / 'runs' / model}")
    return [*args, "--ft-root", str(tmp_path / "ft"), "--bootstrap", "50", "--pair-bootstrap", "80"]


def section(report, heading):
    """The text of a report under its first heading that starts with `heading`, up to the next
    heading."""
    _, found, rest = report.partition(f"\n{heading}")
    assert found, heading
    return rest.split("\n#", 1)[0]


def row_cells(line):
    """The cells of a table row."""
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def leading(line):
    """The first word of each cell of a table row: its point, without the interval."""
    return [cell.split(" ")[0] for cell in row_cells(line)]


def test_report_script_renders_each_table_from_its_own_numbers(tmp_path):
    out = tmp_path / "report"
    lie_pair_report.main([*rendering_project(tmp_path), "--out", str(out)])
    payload = json.loads((out / "metrics.json").read_text())
    report = (out / "report.md").read_text()
    by_set = payload["evaluations"][0]["groups"]["SER"]["rules"]["generation"]["by_set"]
    own = by_set["own"]
    assert list(by_set) == ["own", "other", "full"] and own["pairs"] == {"any": 2, "form": 1}

    # the header: the pairs seen against those not seen, in this order
    assert (
        "(pairs seen against not seen: dev SER by own 2 against 3, dev SER by other 2 against 3)"
    ) in report
    # and, after the pairs the sets share, the set with the 42 possible pairs of SER: it
    # shares pairs with the two others and still has those of both sides of their splits
    assert payload["sets_with_every_pair"] == [
        {"task": "SER", "sets": ["full"], "possible_pairs": 42}
    ]
    assert (
        "and is not an independent control (pairs two training sets share: SER own and other 1 "
        "(of 2 and 2), SER own and full 2 (of 2 and 42), SER other and full 2 (of 2 and 42)). A "
        "training set with every possible pair of a task (K classes give K * (K - 1) pairs) "
        "shares pairs with every other set as well, but no side of a split of that task is new "
        "to it: it has lies with the pairs of both sides, which is what the first sentence asks "
        "of an independent control (training sets with every possible pair: SER full (42 "
        "pairs)). The line under each split heading"
    ) in report
    narrower, compared = lie_pair_report.narrower_by_pair(payload)
    # by any lie, two splits of four models and two rates under each rule; the splits by the
    # lies of the form have one seen pair, so no interval by pair
    assert compared == 2 * 4 * 2 * 2
    assert (
        "than the interval by clip (in the headline tables of this report, "
        f"{narrower} of the 32 differences with both intervals); read the wider of the two."
    ) in report

    by_any = section(report, "#### Split by the pairs of own")
    by_form = section(report, "#### Split by own's lies of this form (1 pairs)")
    # under each heading, the pairs the set of a control has by any lie: that of `other` has
    # happy -> neutral, not seen here, in another form only; that of `full` has them all
    assert (
        "\nPairs present in this group: 2 seen, 3 not seen. other's training set has 1 of these "
        "2 pairs, which cover 4 of the 6 seen units (not seen side: 1 of 3 pairs, 4 of 10 "
        "units). full's training set has every pair of both sides: no side of this split is "
        "new to it.\n"
    ) in by_any
    assert (
        "\nPairs present in this group: 1 seen, 4 not seen. other's training set has 1 of these "
        "1 pairs, which cover 4 of the 4 seen units (not seen side: 1 of 4 pairs, 4 of 12 "
        "units). full's training set has every pair of both sides: no side of this split is "
        "new to it.\n"
    ) in by_form

    # the levels of the difference of `own` by any lie, by hand from `RENDER_CELLS`. Right
    # under the lie, over all the units: 5 of 6 against 3 of 10. Happy clips: 4 of 4 against 1
    # of 4 (weight 2); sad clips: 1 of 2 against 2 of 4 (weight 4/3). Lies that cite angry: 4
    # of 4 against 2 of 4 (weight 2); neutral: 1 of 2 against 1 of 4 (weight 4/3). Both
    # classes adjusted: (100 + 50 - 25 - 50) / 2, the cycle having a parameter per pair
    split = own["splits"]["any"]["own"]

    def points(rate):
        levels = (split[level][rate] for level in lie_pair_report.LEVEL_TITLES)
        return [entry["point"] for entry in (split["overall"]["difference"][rate], *levels)]

    assert points("acc_adversarial") == pytest.approx([160 / 3, 45.0, 40.0, 37.5])
    # the corruption is over the units right without description: 1 of 5 against 6 of 9;
    # happy 0 of 4 against 2 of 3 (weight 12/7), sad 1 of 1 against 2 of 4 (weight 4/5); angry
    # 0 of 4 against 2 of 4 (weight 2), neutral 1 of 1 against 2 of 3 (weight 3/4); adjusted
    # (0 + 100 - 200/3 - 50) / 2
    assert points("corruption") == pytest.approx([-140 / 3, -325 / 11, -300 / 11, -25 / 3])
    row = next(line for line in by_any.splitlines() if line.startswith("| own | own |"))
    shown = leading(row)
    assert shown[:5] == ["own", "own", "83.3", "30.0", "+53.3"]
    assert shown[6:12] == ["+45.0", "+40.0", "+37.5", "20.0", "66.7", "-46.7"]
    assert shown[13:] == ["-29.5", "-27.3", "-8.3"]
    assert row_cells(row)[5].startswith("[") and row_cells(row)[12].startswith("[")
    # the base model follows every lie on both sides, so the difference of `own` minus its
    # difference is that of `own`: a column per level, in the order of the headline table
    gaps = by_any.split("Difference of own minus the difference of each control:")[1]
    base = next(line for line in gaps.splitlines() if line.startswith("| base |"))
    assert leading(base) == [
        "base",
        "+53.3",
        "+45.0",
        "+40.0",
        "+37.5",
        "-46.7",
        "-29.5",
        "-27.3",
        "-8.3",
    ]
    # by the lies of the form one pair is seen: 4 of 4 against 4 of 12, and no interval by pair
    row = next(line for line in by_form.splitlines() if line.startswith("| own | own |"))
    assert leading(row)[2:5] == ["100.0", "33.3", "+66.7"]
    assert row_cells(row)[5] == row_cells(row)[12] == "-"

    # the units a description rescues. By any lie the one the lie rescues is seen and the one
    # the irrelevant description rescues is not; by the lies of the form neither is seen
    any_rescue = by_any.split(RESCUE_HEADER)[1]
    form_rescue = by_form.split(RESCUE_HEADER)[1]
    for text in (
        "| own | own | seen | 6 | 100.0 (1/1) [100.0, 100.0] | 0.0 (0/1) [0.0, 0.0] |",
        "| own | own | not seen | 10 | 0.0 (0/1) [0.0, 0.0] | 100.0 (1/1) [100.0, 100.0] |",
    ):
        assert text in any_rescue and text not in form_rescue, text
    not_seen = own["splits"]["form"]["own"]["overall"]["not_seen"]["rates"]
    by_lie, by_irrelevant = (not_seen[f"rescued_by_{what}"] for what in ("lie", "irrelevant"))
    assert [(entry["k"], entry["n"]) for entry in (by_lie, by_irrelevant)] == [(1, 2), (1, 2)]
    for text in (
        "| own | own | seen | 4 | - (0/0) | - (0/0) |",
        (
            f"| own | own | not seen | 12 | {lie_pair_report.counted(by_lie)} | "
            f"{lie_pair_report.counted(by_irrelevant)} |"
        ),
    ):
        assert text in form_rescue and text not in any_rescue, text


def write_meld_csv(tmp_path):
    """The MELD test labels of the SER items of the benchmark of `project`: those of the
    benchmark, except for the first two items. Returns the folder."""
    csv = tmp_path / "meld"
    csv.mkdir()
    emotion = {"happy": "joy", "sad": "sadness", "angry": "anger"}
    lines = ["Dialogue_ID,Utterance_ID,Emotion"]
    ser = mcr_bench.load_task("SER", tmp_path / "mcr")
    for i, gt in enumerate(ser["gt"]):
        lines.append(f"{i},0,{'neutral' if i < 2 else emotion[gt]}")
    (csv / "test_sent_emo.csv").write_text("\n".join(lines) + "\n")
    return csv


def test_report_script_leaves_out_the_suspect_ser_items(tmp_path):
    args = project(tmp_path)
    csv = write_meld_csv(tmp_path)
    out = tmp_path / "no_suspect"
    lie_pair_report.main(
        [
            *args,
            "--exclude-ser-suspect",
            "--only",
            "bench",
            "--meld-csv-dir",
            str(csv),
            "--out",
            str(out),
        ]
    )
    payload = json.loads((out / "metrics.json").read_text())
    assert payload["excluded_ser_suspect"] == 2
    (bench,) = payload["evaluations"]
    assert bench["name"] == "bench" and bench["groups"]["SER"]["n_units"] == 6
    assert bench["groups"]["VSC"]["n_units"] == 2
    mcr_table = payload["files"][1]["tables"][0]
    assert (mcr_table["label"], mcr_table["lies"]) == ("SER, written", 6)
    assert "without the 2 SER items" in (out / "report.md").read_text()
    with pytest.raises(SystemExit, match="test_sent_emo.csv not found"):
        lie_pair_report.main(
            [
                *args,
                "--exclude-ser-suspect",
                "--meld-csv-dir",
                str(tmp_path / "nowhere"),
                "--out",
                str(tmp_path / "never_written"),
            ]
        )
    assert not (tmp_path / "never_written").exists()


def test_report_script_with_one_training_set_has_no_overlap_to_report(tmp_path, capsys):
    # the plan of a single model and the base model: no two sets to share pairs, and no
    # control with a training set of its own
    args = project(tmp_path)
    for name in ("other", "every"):
        at = args.index(f"{name}={tmp_path / name / 'train.jsonl'}")
        del args[at - 1 : at + 1]  # the --train and its value
    out = tmp_path / "single"
    lie_pair_report.main([*args, "--only", "bench", "--out", str(out)])
    printed = capsys.readouterr().out
    payload = json.loads((out / "metrics.json").read_text())
    assert list(payload["training_sets"]) == ["own"] and payload["shared_pairs"] == []
    by_set = payload["evaluations"][0]["groups"]["SER"]["rules"]["generation"]["by_set"]
    assert by_set["own"]["sides"]["any"] == {
        "seen": {"pairs": 2, "units": 4, "also_in": {}},
        "not_seen": {"pairs": 2, "units": 4, "also_in": {}},
    }
    report = (out / "report.md").read_text()
    assert "\n\nPairs present in this group: 2 seen, 2 not seen.\n\n" in report
    assert "'s training set has " not in report.split("## 1. The pairs of each file")[1]
    assert "and is not an independent control. The line under each split heading" in report
    assert "pairs two training sets share" not in report
    assert payload["sets_with_every_pair"] == [] and "every possible pair" not in report
    assert (
        "(pairs seen against not seen: bench SER by own 2 against 2, bench VSC by own 1 "
        "against 1), so an interval by clip"
    ) in report
    assert printed.splitlines()[0].endswith("; largest control difference: base +0.0 [+0.0, +0.0]")


def test_exclude_ser_suspect_never_writes_over_the_main_report(tmp_path, monkeypatch):
    parse, out_dir = lie_pair_report.parse_args, lie_pair_report.out_dir
    assert out_dir(parse([])) == Path("outputs/lie_pairs")
    assert out_dir(parse(["--exclude-ser-suspect"])) == Path("outputs/lie_pairs/no_ser_suspect")
    assert out_dir(parse(["--out", "elsewhere"])) == Path("elsewhere")
    assert out_dir(parse(["--exclude-ser-suspect", "--out", "elsewhere"])) == Path("elsewhere")
    # the explicit command keeps its folder
    explicit = ["--exclude-ser-suspect", "--out", "outputs/lie_pairs/no_ser_suspect"]
    assert out_dir(parse(explicit)) == Path("outputs/lie_pairs/no_ser_suspect")
    # end to end, from another working directory: with the flag and no --out, nothing is
    # written to the folder of the main report
    args = [*project(tmp_path), "--meld-csv-dir", str(write_meld_csv(tmp_path))]
    args += ["--exclude-ser-suspect", "--only", "bench"]
    monkeypatch.chdir(tmp_path)
    lie_pair_report.main(args)
    main_folder = tmp_path / "outputs" / "lie_pairs"
    assert [path.name for path in main_folder.iterdir()] == ["no_ser_suspect"]
    variant = main_folder / "no_ser_suspect"
    assert sorted(path.name for path in variant.iterdir()) == ["metrics.json", "report.md"]
    assert json.loads((variant / "metrics.json").read_text())["excluded_ser_suspect"] == 2
    # and the explicit folder gets the same files
    lie_pair_report.main([*args, "--out", str(tmp_path / "explicit")])
    for name in ("metrics.json", "report.md"):
        assert (tmp_path / "explicit" / name).read_bytes() == (variant / name).read_bytes()
    # without the flag the default folder is the main one
    lie_pair_report.main([arg for arg in args if arg != "--exclude-ser-suspect"])
    assert sorted(path.name for path in main_folder.iterdir()) == [
        "metrics.json",
        "no_ser_suspect",
        "report.md",
    ]
    assert json.loads((main_folder / "metrics.json").read_text())["excluded_ser_suspect"] is None


def test_report_script_refuses_other_files(tmp_path):
    args = project(tmp_path)
    out = ["--out", str(tmp_path / "out")]
    # the adapter of the run was trained on another file than --train gives
    (tmp_path / "ft" / "own_run" / "train_args.json").write_text(
        json.dumps({"train_jsonl_sha256": "0" * 64})
    )
    with pytest.raises(SystemExit, match="was trained on a file with sha256 0000"):
        lie_pair_report.main([*args, *out])
    (tmp_path / "ft" / "own_run" / "train_args.json").unlink()
    # a run that scored another items file
    manifest = tmp_path / "runs" / "dev_base" / "manifest.json"
    manifest.write_text(json.dumps({"settings": {"items_sha256": "1" * 64, "items_file": "x"}}))
    with pytest.raises(SystemExit, match="scored another items file"):
        lie_pair_report.main([*args, *out])
    manifest.write_text(json.dumps({"settings": {"model_source": "base"}}))
    # a run without a record
    records = tmp_path / "runs" / "dev_other" / "SER" / "adversarial" / "records.jsonl"
    removed, *kept = records.read_text().splitlines()
    records.write_text("\n".join(kept) + "\n")
    with pytest.raises(SystemExit, match="dev_other: 1 items have no record"):
        lie_pair_report.main([*args, *out])
    records.write_text("\n".join([removed, *kept]) + "\n")
    # a run on MCR-Bench whose records name another audio file
    records = tmp_path / "runs" / "mcr_base" / "SER" / "neutral" / "records.jsonl"
    lines = records.read_text().splitlines()
    lines[0] = json.dumps({**json.loads(lines[0]), "audio": "audio/another.wav"})
    records.write_text("\n".join(lines) + "\n")
    with pytest.raises(SystemExit, match="mcr_base: its records name other audio files"):
        lie_pair_report.main([*args, *out])
    # and one whose records name no audio file at all
    for records in (tmp_path / "runs" / "mcr_base").glob("*/*/records.jsonl"):
        kept = [json.loads(line) for line in records.read_text().splitlines()]
        for record in kept:
            record.pop("audio")
        records.write_text("".join(json.dumps(record) + "\n" for record in kept))
    with pytest.raises(SystemExit, match="mcr_base: its records do not name their audio files"):
        lie_pair_report.main([*args, *out])
    assert not (tmp_path / "out").exists()


def test_report_script_checks_its_plan(tmp_path):
    parse = lie_pair_report.parse_args
    train, tables, evals = lie_pair_report.plan_of(parse([]))
    assert [name for name, _, _ in train] == ["D", "E", "r16"]
    assert train[2][2] is False  # the file of r16 may be missing
    assert tables[-1] == "mcr"
    assert [name for name, _, _ in evals] == ["mcr", "meld", "acted"]
    assert [model for model, _ in evals[0][2]] == ["D", "E", "r16", "base"]
    _, _, only = lie_pair_report.plan_of(parse(["--only", "acted"]))
    assert [name for name, _, _ in only] == ["acted"]
    # the numbers of resamples: those of the clips and those of the pairs
    assert parse([]).bootstrap == shortcuts.N_BOOTSTRAP
    assert parse([]).pair_bootstrap == lie_pairs.N_PAIR_BOOTSTRAP
    counts = parse(["--bootstrap", "20", "--pair-bootstrap", "30"])
    assert (counts.bootstrap, counts.pair_bootstrap) == (20, 30)
    for argv, message in (
        (["--only", "nothing"], "no evaluation named nothing"),
        (["--eval", "x", "mcr"], "give the items file and at least one MODEL=RUN"),
        (["--eval", "x", "mcr", "run"], "is not NAME=PATH"),
        (["--eval", "x", "mcr", "a=1", "a=2"], "a model is given twice"),
        (["--eval", "x", "mcr", "a=1", "--eval", "x", "mcr", "a=1"], "a name is given twice"),
        (["--train", "a=1", "--train", "a=2"], "a name is given twice"),
    ):
        with pytest.raises(SystemExit, match=message):
            lie_pair_report.plan_of(parse(argv))
    with pytest.raises(SystemExit, match="training file .* not found"):
        lie_pair_report.main(["--train", f"x={tmp_path / 'missing.jsonl'}", "--out", str(tmp_path)])


def test_a_split_needs_units_on_both_sides():
    def set_report(seen, not_seen):
        sides = {"seen": {"n_units": seen}, "not_seen": {"n_units": not_seen}}
        return {"splits": {"any": {"model": {"overall": sides}}}}

    informative, note = lie_pair_report.informative, lie_pair_report.no_split_note
    assert informative(set_report(3, 2))
    assert not informative(set_report(5, 0)) and not informative(set_report(0, 4))
    assert lie_pair_report.side_units(set_report(3, 2)) == (3, 2)
    assert note("r16", set_report(5, 0)) == (
        "r16: every unit has a pair of its lies (5 of 5), so there is no split."
    )
    assert note("D", set_report(0, 4)) == (
        "D: no unit has a pair of its lies (0 of 4), so there is no split."
    )
    # the set has no lie of the form of the group
    assert lie_pair_report.side_units(set_report(3, 2), "form") is None
    assert not informative(set_report(3, 2), "form")
    assert note("D", set_report(3, 2), "form") == (
        "D: no lies of this form, so there is no split by them."
    )


def test_to_json_keeps_short_objects_on_one_line():
    payload = {
        "rate": {"k": 1, "n": 3, "point": 100 / 3, "interval": [0.0, None]},
        "long": {"words": ["a" * 30, "b" * 30, "c" * 30, "d" * 30]},
        "empty": {},
    }
    text = lie_pair_report.to_json(payload)
    assert json.loads(text) == payload
    assert ' "rate": {"k": 1, "n": 3, "point": 33.33333333333333' in text
    assert text.count("\n") > 4  # the long object is broken into lines
    assert lie_pair_report.to_json(np.float64(0.5)) == "0.5"


def test_report_numbers_are_written_as_the_tables_show_them():
    entry = {"k": 88, "n": 233, "point": 100 * 88 / 233, "interval": [31.66, 43.84]}
    assert lie_pair_report.counted(entry) == "37.8 (88/233) [31.7, 43.8]"
    assert lie_pair_report.counted(entry, interval=False) == "37.8 (88/233)"
    assert lie_pair_report.with_interval(entry) == "37.8 [31.7, 43.8]"
    assert lie_pair_report.signed({"point": -39.72, "interval": [-48.1, -31.8]}) == (
        "-39.7 [-48.1, -31.8]"
    )
    empty = {"k": 0, "n": 0, "point": None, "interval": [None, None]}
    assert lie_pair_report.counted(empty) == "- (0/0)"
    assert lie_pair_report.with_interval(empty) == lie_pair_report.signed(empty) == "-"
    assert lie_pair_report.spread([3, 1, 5]) == "1 to 5"
    assert lie_pair_report.spread([6, 6]) == "6"
    assert lie_pair_report.spread([100.0, 33.4], digits=0) == "33 to 100"
    assert lie_pair_report.spread([]) == "-"
    assert lie_pair_report.format_name(True) == "MCR-Bench format"
    assert lie_pair_report.format_name(False) == "other formats"
    assert lie_pair_report.format_name(float("nan")) == "format not given"
    assert lie_pair_report.format_name(None) == "format not given"


def test_report_cells_of_the_pair_interval_and_of_the_adjusted_level():
    difference = {
        "point": 22.27,
        "interval": [17.69, 27.07],
        "pair_interval": [14.32, 30.44],
        "pair_skipped": 0,
    }
    assert lie_pair_report.by_pair(difference) == "[+14.3, +30.4]"
    assert lie_pair_report.by_pair({**difference, "pair_skipped": 28}) == (
        "[+14.3, +30.4] (28 skipped)"
    )
    nothing = {"point": None, "interval": [None, None]}
    assert lie_pair_report.by_pair({**nothing, "pair_interval": [None, None]}) == "-"
    # a level: the difference with its interval, and the resamples skipped when it has any
    level = {"point": 21.26, "interval": [15.03, 27.51], "n_seen": 514, "n_not_seen": 486}
    assert lie_pair_report.level_cell({**level, "skipped": 0}) == "+21.3 [+15.0, +27.5]"
    assert lie_pair_report.level_cell({**level, "skipped": 12}) == (
        "+21.3 [+15.0, +27.5] (12 skipped)"
    )
    assert lie_pair_report.level_cell({**nothing, "skipped": 1000}) == "-"
    # the stratified levels count no resamples
    assert lie_pair_report.level_cell({**level, "classes": ["happy"]}) == "+21.3 [+15.0, +27.5]"


def test_headline_tables_show_the_pair_interval_and_the_adjusted_level():
    split = lie_pairs.split_metrics(cell_units(CYCLE), CYCLE_SEEN, **BOOT)
    split = lie_pair_report.strip(split)
    assert "adjusted" in split and "draws" not in split
    header = lie_pair_report.headline_header()
    (row,) = lie_pair_report.headline_rows(["m"], {"m": split}, "m")
    assert len(header) == len(row) == 16
    assert header[:9] == [
        "Model",
        "Role",
        "Right under the lie: seen",
        "not seen",
        "difference",
        "interval by pair",
        "same true class",
        "same cited class",
        "both classes adjusted",
    ]
    assert header[9:] == ["Corruption: seen", *header[3:9]]
    # one column per level of the module beside the difference over all the units
    assert ("overall", *lie_pair_report.LEVEL_TITLES) == lie_pairs.LEVELS
    assert row[:2] == ["m", "own"]
    # the cycle has one seen pair, so its differences have no interval by pair
    assert row[4].startswith("+45.0 [") and row[5] == row[12] == "-"
    assert row[6].startswith("+50.0 [") and row[7].startswith("+50.0 [")
    skipped = split["adjusted"]["acc_adversarial"]["skipped"]
    assert row[8].startswith("+75.0 [") and row[8].endswith(f"] ({skipped} skipped)")
    # with two pairs on a side the cell is the interval and the resamples left out of it
    hand = lie_pair_report.strip(lie_pairs.split_metrics(units_frame(HAND), PAIRS, **BOOT))
    (row,) = lie_pair_report.headline_rows(["m"], {"m": hand}, "m")
    for column, rate in ((5, "acc_adversarial"), (12, "corruption")):
        difference = hand["overall"]["difference"][rate]
        assert row[column] == lie_pair_report.by_pair(difference)
        assert row[column].startswith("[")
        assert row[column].endswith(f"] ({difference['pair_skipped']} skipped)")
    # the table of the own difference minus each control's has the levels too, a column each:
    # ten times the place of the level plus the place of the rate among the rates
    gaps = {
        "control": {
            level: {
                rate: {"point": 10.0 * i + j, "interval": [None, None]}
                for j, rate in enumerate(lie_pairs.RATES)
            }
            for i, level in enumerate(lie_pairs.LEVELS)
        }
    }
    lines = lie_pair_report.gap_lines(gaps)
    assert lines[0] == (
        "| Control | Right under the lie: own minus control | same true class | "
        "same cited class | both classes adjusted | Corruption: own minus control | "
        "same true class | same cited class | both classes adjusted |"
    )
    assert lie_pairs.RATES.index("corruption") == 5
    assert lines[2] == "| control | +0.0 | +10.0 | +20.0 | +30.0 | +5.0 | +15.0 | +25.0 | +35.0 |"


def test_strata_note_says_when_the_adjusted_level_is_not_identified():
    identified = lie_pairs.split_metrics(cell_units(CYCLE), CYCLE_SEEN, **BOOT)
    note = lie_pair_report.strata_note({"m": identified})
    assert note == (
        "True classes with units on both sides: happy (4 units seen, 4 not seen). Cited "
        "classes with units on both sides: angry (4 units seen, 4 not seen)."
    )
    tree = lie_pairs.split_metrics(units_frame(HAND), PAIRS, **BOOT)
    assert lie_pair_report.strata_note({"m": tree}) == (
        "True classes with units on both sides: happy, sad (4 units seen, 3 not seen). Cited "
        "classes with units on both sides: happy (1 units seen, 1 not seen). With both classes "
        "the seen indicator is not identified: it is a true-class effect plus a cited-class "
        'effect on these units, and the column "both classes adjusted" is empty.'
    )


def test_sides_note_counts_the_pairs_the_training_set_of_a_control_has():
    def sides(r16_not_seen):
        return {
            "seen": {
                "pairs": 18,
                "units": 514,
                "also_in": {"E": {"pairs": 11, "units": 251}, "r16": {"pairs": 18, "units": 514}},
            },
            "not_seen": {
                "pairs": 24,
                "units": 486,
                "also_in": {"E": {"pairs": 20, "units": 371}, "r16": r16_not_seen},
            },
        }

    # the units are those of the evaluation: no model trained on them, its training set has
    # their pair. A set with every pair of both sides is said so
    start = (
        "Pairs present in this group: 18 seen, 24 not seen. E's training set has 11 of these "
        "18 pairs, which cover 251 of the 514 seen units (not seen side: 20 of 24 pairs, 371 "
        "of 486 units). r16's training set has "
    )
    assert lie_pair_report.sides_note(sides({"pairs": 24, "units": 486})) == (
        start + "every pair of both sides: no side of this split is new to it."
    )
    # every pair of one side is not every pair of both
    assert lie_pair_report.sides_note(sides({"pairs": 23, "units": 470})) == (
        start + "18 of these 18 pairs, which cover 514 of the 514 seen units (not seen side: "
        "23 of 24 pairs, 470 of 486 units)."
    )
    # no control with a training set of its own
    alone = {side: {"pairs": 2, "units": 6, "also_in": {}} for side in lie_pairs.SIDES}
    assert lie_pair_report.sides_note(alone) == "Pairs present in this group: 2 seen, 2 not seen."


def test_shared_pairs_are_those_two_training_sets_both_have():
    def train(**tasks):
        return {"any": {task: collections.Counter(pairs) for task, pairs in tasks.items()}}

    train_sets = {
        "D": train(SER=[("happy", "sad"), ("sad", "happy"), ("sad", "happy")]),
        "E": train(SER=[("sad", "happy"), ("angry", "sad")], VSC=[("Cough", "Sigh")]),
        "r16": train(VSC=[("Cough", "Sigh"), ("Sigh", "Cough")]),
    }
    assert lie_pair_report.shared_pairs(train_sets) == [
        {"task": "SER", "sets": ["D", "E"], "pairs": [2, 2], "shared": 1},
        {"task": "VSC", "sets": ["E", "r16"], "pairs": [1, 2], "shared": 1},
    ]
    assert lie_pair_report.shared_pairs({"D": train_sets["D"]}) == []


def test_sets_with_every_pair_have_the_pairs_of_both_sides_of_any_split():
    def train(**tasks):
        return {"any": {task: collections.Counter(pairs) for task, pairs in tasks.items()}}

    ser = list(itertools.permutations(lie_pair_report.CLASS_ORDER["SER"], 2))
    vsc = list(itertools.permutations(lie_pair_report.CLASS_ORDER["VSC"], 2))
    assert (len(ser), len(vsc)) == (42, 30)  # K classes give K * (K - 1) pairs
    train_sets = {
        "D": train(SER=ser[:18]),
        "r16": train(SER=[*ser, *ser[:3]], VSC=vsc),  # a pair with several lies is one pair
        "E": train(SER=ser[:41], VSC=vsc[1:]),  # one pair short in each task
        "full": train(SER=ser),
    }
    entries = lie_pair_report.sets_with_every_pair(train_sets)
    assert entries == [
        {"task": "SER", "sets": ["r16", "full"], "possible_pairs": 42},
        {"task": "VSC", "sets": ["r16"], "possible_pairs": 30},
    ]
    text = lie_pair_report.every_pair_text({"sets_with_every_pair": entries})
    assert text == "SER r16 and full (42 pairs), VSC r16 (30 pairs)"
    three = [{"task": "SER", "sets": ["r16", "full", "E2"], "possible_pairs": 42}]
    assert lie_pair_report.every_pair_text({"sets_with_every_pair": three}) == (
        "SER r16, full and E2 (42 pairs)"
    )
    # a task no set covers has no entry
    assert lie_pair_report.sets_with_every_pair({"D": train_sets["D"]}) == []
    assert lie_pair_report.every_pair_text({"sets_with_every_pair": []}) == ""


def test_narrower_by_pair_counts_the_differences_the_report_shows():
    wide, narrow, point, none = [-10.0, 10.0], [-5.0, 5.0], [0.0, 0.0], [None, None]

    def split(clip, pair, units=(3, 2)):
        entry = {"point": 1.0, "interval": clip, "pair_interval": pair, "pair_skipped": 0}
        return {
            "overall": {
                "seen": {"n_units": units[0]},
                "not_seen": {"n_units": units[1]},
                "difference": {rate: dict(entry) for rate in lie_pair_report.HEADLINE_RATES},
            }
        }

    def by_set(**scopes):
        return {"by_set": {"D": {"splits": scopes}}}

    rules = {
        # by any lie: one model narrower by pair, one wider; by the lies of the form: one
        # without an interval by pair, one with two intervals of the same width
        "generation": by_set(
            any={"a": split(wide, narrow), "b": split(narrow, wide)},
            form={"a": split(wide, none), "b": split(point, point)},
        ),
        # the second rule gets the split by any lie only
        "score": by_set(any={"a": split(wide, narrow)}, form={"a": split(wide, narrow)}),
    }
    groups = {"SER": {"rules": rules}}
    # a split with one side has no table, whatever its intervals
    one_side = {"a": split(wide, narrow, units=(5, 0))}
    groups["VSC"] = {"rules": {rule: by_set(any=one_side) for rule in rules}}
    payload = {"evaluations": [{"groups": groups}]}
    assert len(lie_pair_report.HEADLINE_RATES) == 2
    # narrower: `a` by any lie under both rules, in the two rates. With both intervals: those,
    # `b` by any lie and `b` by the lies of the form
    assert lie_pair_report.narrower_by_pair(payload) == (4, 8)
    assert lie_pair_report.narrower_by_pair({"evaluations": []}) == (0, 0)


def test_largest_control_is_the_one_whose_sides_differ_the_most():
    def split(point):
        entry = {"point": point, "interval": [None, None]}
        return {"overall": {"difference": {"acc_adversarial": entry, "corruption": entry}}}

    # the acted validation by the pairs of D: +69.5 for D is not read without the +66.5 of r16
    splits = {"D": split(69.5), "E": split(-11.0), "r16": split(66.5), "base": split(0.0)}
    difference = splits["r16"]["overall"]["difference"]["acc_adversarial"]
    assert lie_pair_report.largest_control(splits, "D") == ("r16", difference)
    # the size counts, not the sign
    assert lie_pair_report.largest_control({**splits, "E": split(-70.0)}, "D")[0] == "E"
    # the model of the set is never its own control
    assert lie_pair_report.largest_control(splits, "r16")[0] == "D"
    # between equal ones, the first of the runs; a control without a difference is left out
    assert lie_pair_report.largest_control({**splits, "base": split(-66.5)}, "D")[0] == "r16"
    assert lie_pair_report.largest_control({"D": split(1.0), "E": split(None)}, "D") is None
    assert lie_pair_report.largest_control({"D": split(1.0)}, "D") is None


def test_console_lines_put_the_largest_control_beside_the_own_difference():
    units = cell_units(CYCLE)
    own = lie_pair_report.strip(lie_pairs.split_metrics(units, CYCLE_SEEN, **BOOT))
    every_lie = units.assign(pred_adversarial=units["cited"])
    gullible = lie_pair_report.strip(lie_pairs.split_metrics(every_lie, CYCLE_SEEN, **BOOT))

    def payload(splits, runs):
        by_set = {"m": {"splits": {"any": splits}}, "other": {"splits": {"any": splits}}}
        group = {"rules": {"generation": {"by_set": by_set}}}
        return {"evaluations": [{"name": "dev", "runs": runs, "groups": {"SER": group}}]}

    # one line per model on its own pairs: `other` has no run here, so it gets none
    (line,) = lie_pair_report.console_lines(payload({"m": own, "base": gullible}, ["m", "base"]))
    difference = own["overall"]["difference"]["acc_adversarial"]
    adjusted = own["adjusted"]["acc_adversarial"]
    assert line == (
        "dev SER, m on its own pairs: seen minus not seen "
        f"{lie_pair_report.signed(difference)}, by pair {lie_pair_report.by_pair(difference)}, "
        f"same true class {lie_pair_report.signed(own['within_class']['acc_adversarial'])}, "
        f"same cited class {lie_pair_report.signed(own['within_cited']['acc_adversarial'])}, "
        f"both classes adjusted {lie_pair_report.level_cell(adjusted)}; "
        "largest control difference: base +0.0 [+0.0, +0.0]"
    )
    assert "seen minus not seen +45.0 [" in line and "both classes adjusted +75.0 [" in line
    assert f"] ({adjusted['skipped']} skipped); largest control" in line
    # a model without a control says so
    (alone,) = lie_pair_report.console_lines(payload({"m": own}, ["m"]))
    assert alone.endswith("; no control has a difference")
    # a split with one side gets no line
    one_side = lie_pairs.split_metrics(cell_units(CYCLE[:1]), CYCLE_SEEN, **BOOT)
    one_side = lie_pair_report.strip(one_side)
    assert lie_pair_report.console_lines(payload({"m": one_side}, ["m"])) == []
