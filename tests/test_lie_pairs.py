"""Tests of the lie pair analysis: `lwim.eval.lie_pairs` and `scripts/lie_pair_report.py`.

Every test works on small synthetic items and records; nothing loads the model or the data.
"""

import collections
import hashlib
import importlib.util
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
    "partner_answer": (1, 4),
    "partner_neutral": (0, 4),
    "partner_irrelevant": (0, 4),
}


def naive_draws(units, hits, base, n_boot=N_BOOT):
    """The rate of `hits` among `base` in every resample of the clips, one resample at a time."""
    weights = shortcuts.resample_weights(units["clip_id"], n_boot, shortcuts.BOOTSTRAP_SEED)
    values = []
    for row in weights:
        n = (row * base).sum()
        values.append(100.0 * (row * (hits & base)).sum() / n if n else np.nan)
    return np.array(values)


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
    result = lie_pairs.split_metrics(units_frame(HAND), PAIRS, n_boot=N_BOOT)
    assert (result["n_units"], result["n_clips"]) == (8, 8)
    overall = result["overall"]
    assert overall["seen"]["n_units"] == overall["not_seen"]["n_units"] == 4
    assert list(overall["seen"]["rates"]) == list(lie_pairs.RATES)
    for side, hand in (("seen", HAND_SEEN), ("not_seen", HAND_NOT_SEEN)):
        for rate, (k, n) in hand.items():
            entry = overall[side]["rates"][rate]
            assert (entry["k"], entry["n"]) == (k, n), (side, rate)
            assert entry["point"] == pytest.approx(100.0 * k / n), (side, rate)
    for rate in lie_pairs.RATES:
        seen, not_seen = HAND_SEEN[rate], HAND_NOT_SEEN[rate]
        expected = 100.0 * seen[0] / seen[1] - 100.0 * not_seen[0] / not_seen[1]
        assert overall["difference"][rate]["point"] == pytest.approx(expected), rate


def test_split_metrics_per_true_class():
    by_class = lie_pairs.split_metrics(units_frame(HAND), PAIRS, n_boot=N_BOOT)["by_class"]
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


def test_within_class_is_the_mantel_haenszel_mean_of_the_class_differences():
    within = lie_pairs.split_metrics(units_frame(HAND), PAIRS, n_boot=N_BOOT)["within_class"]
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
    result = lie_pairs.split_metrics(units_frame(HAND), PAIRS, n_boot=N_BOOT)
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
    result = lie_pairs.split_metrics(units, {("happy", "sad")}, n_boot=N_BOOT)
    assert result["overall"]["difference"]["acc_adversarial"]["point"] == 100.0
    empty = {"point": None, "interval": [None, None], "classes": [], "n_seen": 0, "n_not_seen": 0}
    assert result["within_class"]["acc_adversarial"] == empty
    # the cited classes are on one side each too
    assert result["within_cited"]["acc_adversarial"] == empty


def test_intervals_resample_the_clips_with_the_seed_of_shortcuts():
    units = units_frame(HAND)
    result = lie_pairs.split_metrics(units, PAIRS, n_boot=N_BOOT)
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
    result = lie_pairs.split_metrics(units, {("happy", "sad")}, n_boot=N_BOOT)
    assert result["n_clips"] == 3
    seen = result["overall"]["seen"]["rates"]["acc_adversarial"]
    assert (seen["point"], seen["interval"]) == (50.0, [50.0, 50.0])
    not_seen = result["overall"]["not_seen"]["rates"]["acc_adversarial"]
    assert not_seen["interval"] == [0.0, 100.0]  # two clips, drawn apart


def test_partner_rates_use_the_partners_they_are_given():
    units = units_frame(HAND)
    # with the pairs of the split, sad is a partner of happy: unit 7 lands on it
    own = lie_pairs.split_metrics(units, PAIRS, n_boot=N_BOOT)["overall"]
    assert own["not_seen"]["rates"]["partner_answer"]["k"] == 1
    # with other partners: angry goes with sad (unit 2, under the lie and without description)
    # and sad goes with angry (unit 5, with the irrelevant description)
    partners = {("angry", "sad"), ("sad", "angry")}
    other = lie_pairs.split_metrics(units, PAIRS, partners, n_boot=N_BOOT)["overall"]
    assert other["seen"]["rates"]["partner_answer"]["k"] == 1
    assert other["seen"]["rates"]["partner_neutral"]["k"] == 1
    assert other["not_seen"]["rates"]["partner_answer"]["k"] == 0
    assert other["not_seen"]["rates"]["partner_irrelevant"]["k"] == 1
    # the truth and the cited class never count as partners, whatever the pairs say
    everything = {(a, b) for a in ANSWERS["SER"] for b in ANSWERS["SER"]}
    both = lie_pairs.split_metrics(units, PAIRS, everything, n_boot=N_BOOT)["overall"]
    for side in lie_pairs.SIDES:
        rates = both[side]["rates"]
        assert rates["partner_answer"]["k"] <= rates["other_answer"]["k"]
    assert both["seen"]["rates"]["partner_answer"]["k"] == 1  # unit 2
    assert both["not_seen"]["rates"]["partner_answer"]["k"] == 1  # unit 7; unit 5 has no label
    # a partner is the true class of a lie that cites the class, not the other way around:
    # unit 7 answers sad under a lie that cites happy
    cites_happy = lie_pairs.split_metrics(units, PAIRS, {("sad", "happy")}, n_boot=N_BOOT)
    assert cites_happy["overall"]["not_seen"]["rates"]["partner_answer"]["k"] == 1
    cites_sad = lie_pairs.split_metrics(units, PAIRS, {("happy", "sad")}, n_boot=N_BOOT)
    assert cites_sad["overall"]["not_seen"]["rates"]["partner_answer"]["k"] == 0


def test_subset_metrics_are_one_side_of_the_split():
    units = units_frame(HAND)
    split = lie_pairs.split_metrics(units, PAIRS, n_boot=N_BOOT)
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
    model = lie_pairs.split_metrics(units, PAIRS, n_boot=N_BOOT)
    same = lie_pairs.gap_difference(model, model)
    assert set(same) == set(lie_pairs.RATES)
    assert same["acc_adversarial"] == {"point": 0.0, "interval": [0.0, 0.0]}
    assert lie_pairs.gap_difference(model, model, "within_class")["corruption"]["point"] == 0.0
    # a control that follows every lie: no difference between its sides
    follows = [(clip, t, c, n, c, i) for clip, t, c, n, _, i in HAND]
    control = lie_pairs.split_metrics(units_frame(follows), PAIRS, n_boot=N_BOOT)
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
    assert lie_pairs.LEVELS == ("overall", "within_class", "within_cited")
    with pytest.raises(ValueError, match="unknown level 'by_class'"):
        lie_pairs.gap_difference(model, control, "by_class")
    # a control with no unit right without description has no corruption, so no gap
    deaf = [(clip, t, c, "fearful", c, i) for clip, t, c, _, _, i in HAND]
    no_base = lie_pairs.split_metrics(units_frame(deaf), PAIRS, n_boot=N_BOOT)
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
    result = lie_pairs.evaluation_metrics(items, records, pairs, n_boot=N_BOOT)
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
    by_score = lie_pairs.evaluation_metrics(items, records, pairs, "score", n_boot=N_BOOT)
    assert by_score["SER-spoken"]["overall"]["not_seen"]["rates"]["other_answer"]["k"] == 0
    # the pairs of another task never count
    wrong_task = lie_pairs.evaluation_metrics(items, records, {"VSC": pairs["SER"]}, n_boot=N_BOOT)
    assert wrong_task["SER"]["overall"]["seen"]["n_units"] == 0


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
    ]


def test_report_script_end_to_end(tmp_path):
    out = tmp_path / "report"
    lie_pair_report.main([*project(tmp_path), "--out", str(out)])
    payload = json.loads((out / "metrics.json").read_text())
    assert payload["rules"] == ["generation", "score"]
    assert payload["excluded_ser_suspect"] is None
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
    # the controls: the other model is right on half of each side, the base model on none
    assert splits["other"]["overall"]["difference"]["acc_adversarial"]["point"] == 0.0
    assert splits["base"]["overall"]["seen"]["rates"]["follows_lie"]["point"] == 100.0
    gaps = by_set["own"]["gaps"]["any"]
    assert gaps["other"]["overall"]["acc_adversarial"]["point"] == 100.0
    assert gaps["base"]["within_class"]["acc_adversarial"]["point"] == 100.0
    assert list(gaps["base"]) == list(lie_pairs.LEVELS)
    assert gaps["other"]["within_cited"]["corruption"]["point"] == -100.0
    # the lies of the form of the group (written, MCR format): sad -> happy only on this file
    form = by_set["own"]["splits"]["form"]["own"]
    assert form["overall"]["seen"]["n_units"] == 3 and "by_class" not in form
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
        (
            "| Model | Role | Right under the lie: seen | not seen | difference | "
            "same true class | same cited class | Corruption: seen |"
        ),
    ):
        assert text in report, text


def test_report_script_leaves_out_the_suspect_ser_items(tmp_path):
    args = project(tmp_path)
    csv = tmp_path / "meld"
    csv.mkdir()
    emotion = {"happy": "joy", "sad": "sadness", "angry": "anger"}
    lines = ["Dialogue_ID,Utterance_ID,Emotion"]
    ser = mcr_bench.load_task("SER", tmp_path / "mcr")
    for i, gt in enumerate(ser["gt"]):
        # MELD test says the same as the benchmark, except for the first two items
        lines.append(f"{i},0,{'neutral' if i < 2 else emotion[gt]}")
    (csv / "test_sent_emo.csv").write_text("\n".join(lines) + "\n")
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
