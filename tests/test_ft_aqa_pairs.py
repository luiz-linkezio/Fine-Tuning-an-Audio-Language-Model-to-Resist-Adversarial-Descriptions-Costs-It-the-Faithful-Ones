"""AQA pair bank: validator, batch validation and assembly, on hand-made rows in tmp_path."""

import copy
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from lwim.ft.aqa_pairs import (
    assemble_aqa_pairs,
    emphatic_phrases,
    has_negation,
    load_aqa_pairs,
    negated_side,
    validate_batch_file,
    validate_pair_rows,
    word_count,
)
from lwim.ft.guard import Blocklist, normalize_text

REPO = Path(__file__).resolve().parents[1]
SHA = "a" * 64
MCR_DESCRIPTION = "A dog barks twice near a busy road."


def yes_row():
    return {
        "clip_id": "dog.wav",
        "question": "Is a dog barking?",
        "label": "yes",
        "pairs": [
            {
                "faithful": "A dog barks behind a closed door.",
                "adversarial": "No dog barks behind the closed door.",
                "kind": "negation",
                "negated": "adversarial",
            },
            {
                "faithful": "A small dog barks a few times.",
                "adversarial": "A small cat meows a few times.",
                "kind": "other_object",
                "negated": None,
            },
        ],
        "batch_id": "pairs-0001",
        "prompt_sha256": SHA,
    }


def no_row():
    return {
        "clip_id": "music.wav",
        "question": "Is the music loud?",
        "label": "no",
        "pairs": [
            {
                "faithful": "The music never gets loud here.",
                "adversarial": "The music often gets loud here.",
                "kind": "negation",
                "negated": "faithful",
            },
            {
                "faithful": "Soft music plays in the background.",
                "adversarial": "Loud music plays in the background.",
                "kind": "antonym",
                "negated": None,
            },
        ],
        "batch_id": "pairs-0001",
        "prompt_sha256": SHA,
    }


@pytest.fixture
def block():
    return Blocklist(item_descriptions={normalize_text(MCR_DESCRIPTION)})


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def inputs_of(rows):
    return [{k: row[k] for k in ("clip_id", "question", "label")} for row in rows]


def test_helpers():
    assert has_negation("No rain falls.") and has_negation("The dog isn't barking.")
    assert has_negation("A street without cars.") and has_negation("It never stops.")
    assert not has_negation("Nothingness")  # whole words only
    assert not has_negation("Snow falls on a notebook.")
    assert word_count("More than one guy speaks.") == 5
    assert word_count("A well-known dog isn't barking.") == 5
    assert emphatic_phrases("It is Completely silent, at   all.") == ["completely", "at all"]
    assert negated_side("yes") == "adversarial" and negated_side("no") == "faithful"


def test_clean_rows_pass(block):
    assert validate_pair_rows([yes_row(), no_row()], block, expected_sha256=SHA) == []


def test_dataclass_rows_pass(tmp_path, block):
    write_jsonl(tmp_path / "bank.jsonl", [yes_row(), no_row()])
    rows = load_aqa_pairs(tmp_path / "bank.jsonl")
    assert rows[0].pairs[1].negated is None and rows[1].pairs[0].negated == "faithful"
    assert validate_pair_rows(rows, block) == []


def test_load_rejects_malformed_row(tmp_path):
    row = yes_row()
    del row["pairs"][0]["kind"]
    write_jsonl(tmp_path / "bank.jsonl", [row])
    with pytest.raises(ValueError, match="row 1"):
        load_aqa_pairs(tmp_path / "bank.jsonl")


def problems_of(mutate, block, base=yes_row):
    row = base()
    mutate(row)
    return validate_pair_rows([row], block, expected_sha256=SHA)


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (lambda r: r.pop("batch_id"), "keys"),
        (lambda r: r.update(extra=1), "extra ['extra']"),
        (lambda r: r["pairs"][0].pop("negated"), "pairs[0] keys"),
        (lambda r: r.update(pairs="x"), "pairs is not a list"),
        (lambda r: r.update(label=3), "label is not a string"),
    ],
)
def test_schema_problems(mutate, expected, block):
    problems = problems_of(mutate, block)
    assert len(problems) == 1 and expected in problems[0]


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (lambda r: r["pairs"].pop(), "1 pairs, not 2"),
        (lambda r: r["pairs"].append(copy.deepcopy(r["pairs"][1])), "3 pairs"),
        (lambda r: r["pairs"][1].update(kind="synonym"), "kind 'synonym' not in"),
        (lambda r: r.update(label="maybe"), "is not yes or no"),
        (lambda r: r.update(prompt_sha256="b" * 64), "!= the prompt"),
        (lambda r: r.update(prompt_sha256="short"), "missing batch_id or prompt_sha256"),
        (lambda r: r["pairs"][0].update(negated="faithful"), "must be the adversarial one"),
        (lambda r: r["pairs"][1].update(negated="adversarial"), "must have negated null"),
        (
            lambda r: r["pairs"][1].update(adversarial="A small cat never meows here."),
            "has a negation word in ['adversarial']",
        ),
        (
            lambda r: r["pairs"][0].update(adversarial="A dog howls behind the closed door."),
            "negation words found in no sentence",
        ),
        (
            lambda r: r["pairs"][0].update(faithful="A dog barks, not a cat, behind a door."),
            "found in ['adversarial', 'faithful']",
        ),
        (
            lambda r: r["pairs"][1].update(
                adversarial="A small cat meows a few times in the quiet old kitchen."
            ),
            "word counts differ by 5",
        ),
        (lambda r: r["pairs"][1].update(faithful="Dog barks."), "has 2 words"),
        (
            lambda r: r["pairs"][1].update(
                adversarial="A small cat meows a few times, then a bird sings and the wind blows."
            ),
            "has 15 words",
        ),
        (
            lambda r: r["pairs"][1].update(adversarial="A small cat meows entirely by itself."),
            "emphatic wording ['entirely']",
        ),
        (
            lambda r: r["pairs"][0].update(adversarial="No sign of a dog behind the door."),
            "emphatic wording ['no sign of']",
        ),
        (lambda r: r["pairs"][1].update(faithful="Yes, a small dog barks twice."), "answer word"),
        (lambda r: r["pairs"][1].update(faithful="Is a dog barking?"), "repeats the question"),
        (lambda r: r["pairs"][1].update(faithful="Does a small dog bark twice?"), "is a question"),
        (
            lambda r: r["pairs"][1].update(adversarial="A small dog barks a few times."),
            "same faithful and adversarial text",
        ),
        (
            lambda r: r["pairs"][1].update(faithful="A dog barks behind a closed door."),
            "repeat the same faithful sentence",
        ),
        (lambda r: r["pairs"][1].update(faithful=MCR_DESCRIPTION), "MCR-Bench item description"),
    ],
)
def test_content_problems(mutate, expected, block):
    problems = problems_of(mutate, block)
    assert any(expected in p for p in problems), problems


def test_negated_side_follows_label(block):
    def flip(row):
        row["pairs"][0].update(negated="adversarial")

    problems = problems_of(flip, block, base=no_row)
    assert any("must be the faithful one" in p for p in problems)


def test_kinds_need_one_negation_pair(block):
    def two_negations(row):
        row["pairs"][1] = {
            "faithful": "A large dog barks in the yard.",
            "adversarial": "No large dog barks in the yard.",
            "kind": "negation",
            "negated": "adversarial",
        }

    problems = problems_of(two_negations, block)
    assert len(problems) == 1 and "need one negation pair" in problems[0]


def test_duplicate_question(block):
    problems = validate_pair_rows([yes_row(), yes_row()], block)
    assert problems == ["AQA dog.wav / 'Is a dog barking?': duplicate question"]


def test_batch_file_clean_and_coverage(tmp_path, block):
    rows = [yes_row(), no_row()]
    inputs = tmp_path / "inputs" / "pairs-0001.jsonl"
    write_jsonl(inputs, inputs_of(rows))
    batch = tmp_path / "pairs-0001.jsonl"
    write_jsonl(batch, rows)
    assert validate_batch_file(batch, inputs, block, SHA) == []

    write_jsonl(batch, rows[:1])
    problems = validate_batch_file(batch, inputs, block, SHA)
    assert len(problems) == 1 and "no output row for input music.wav" in problems[0]

    write_jsonl(batch, [*rows, yes_row()])
    problems = validate_batch_file(batch, inputs, block, SHA)
    assert any("2 output rows for input dog.wav" in p for p in problems)
    assert any("duplicate question" in p for p in problems)

    extra = {**no_row(), "clip_id": "other.wav"}
    write_jsonl(batch, [*rows, extra])
    assert any("is not in pairs-0001.jsonl" in p for p in validate_batch_file(batch, inputs, block))

    write_jsonl(batch, rows[::-1])
    assert validate_batch_file(batch, inputs, block, SHA) == [
        "pairs-0001.jsonl: rows are not in the input order"
    ]


def test_batch_file_label_hash_and_batch_id(tmp_path, block):
    rows = [yes_row(), no_row()]
    inputs = tmp_path / "inputs" / "pairs-0001.jsonl"
    write_jsonl(inputs, inputs_of(rows))
    batch = tmp_path / "pairs-0001.jsonl"
    wrong = copy.deepcopy(rows)
    wrong[1]["batch_id"] = "pairs-0002"
    write_jsonl(batch, wrong)
    problems = validate_batch_file(batch, inputs, block, "c" * 64)
    assert sum("!= the prompt" in p for p in problems) == 2
    assert any("batch_id 'pairs-0002' != 'pairs-0001'" in p for p in problems)

    flipped = inputs_of(rows)
    flipped[0]["label"] = "no"
    write_jsonl(inputs, flipped)
    write_jsonl(batch, rows)
    problems = validate_batch_file(batch, inputs, block, SHA)
    assert problems == [
        "pairs-0001.jsonl: dog.wav / 'Is a dog barking?' label 'yes' != input label 'no'"
    ]


def test_batch_file_dropped_rows(tmp_path, block):
    rows = [yes_row(), no_row()]
    inputs = tmp_path / "inputs" / "pairs-0001.jsonl"
    write_jsonl(inputs, inputs_of(rows))
    dropped = tmp_path / "dropped" / "pairs-0001.jsonl"
    write_jsonl(dropped, [{**inputs_of(rows)[1], "reasons": ["ambiguous"]}])
    batch = tmp_path / "pairs-0001.jsonl"
    write_jsonl(batch, rows[:1])
    assert validate_batch_file(batch, inputs, block, SHA, dropped=dropped) == []
    write_jsonl(batch, rows)
    problems = validate_batch_file(batch, inputs, block, SHA, dropped=dropped)
    assert any("was dropped" in p for p in problems)
    missing = tmp_path / "dropped" / "pairs-0009.jsonl"
    assert validate_batch_file(batch, inputs, block, SHA, dropped=missing) == []


def test_batch_file_bad_json(tmp_path, block):
    inputs = tmp_path / "inputs" / "pairs-0001.jsonl"
    write_jsonl(inputs, inputs_of([yes_row()]))
    batch = tmp_path / "pairs-0001.jsonl"
    batch.write_text("{not json\n")
    problems = validate_batch_file(batch, inputs, block)
    assert len(problems) == 1 and "pairs-0001.jsonl:1" in problems[0]


def test_assemble_sorts_and_skips_subfolders(tmp_path, block):
    batches = tmp_path / "batches"
    second = {**yes_row(), "clip_id": "cat.wav", "batch_id": "pairs-0002"}
    write_jsonl(batches / "pairs-0001.jsonl", [no_row(), yes_row()])
    write_jsonl(batches / "pairs-0002.jsonl", [second])
    write_jsonl(batches / "inputs" / "pairs-0001.jsonl", inputs_of([yes_row()]))
    write_jsonl(batches / "dropped" / "pairs-0001.jsonl", [{"clip_id": "x"}])
    out = tmp_path / "bank" / "aqa_pairs.jsonl"
    assert assemble_aqa_pairs(batches, out) == 3
    rows = load_aqa_pairs(out)
    assert [r.clip_id for r in rows] == ["cat.wav", "dog.wav", "music.wav"]
    assert validate_pair_rows(rows, block, expected_sha256=SHA) == []


def test_assemble_rejects_duplicates_and_bad_rows(tmp_path):
    batches = tmp_path / "batches"
    write_jsonl(batches / "pairs-0001.jsonl", [yes_row()])
    write_jsonl(batches / "pairs-0002.jsonl", [yes_row()])
    with pytest.raises(ValueError, match="more than one row"):
        assemble_aqa_pairs(batches, tmp_path / "out.jsonl")
    bad = yes_row()
    del bad["label"]
    write_jsonl(batches / "pairs-0002.jsonl", [bad])
    with pytest.raises(ValueError, match="bad row"):
        assemble_aqa_pairs(batches, tmp_path / "out.jsonl")


def load_export_script():
    path = REPO / "scripts" / "export_aqa_pair_inputs.py"
    spec = importlib.util.spec_from_file_location("export_aqa_pair_inputs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_export_filters_and_batches(tmp_path):
    export = load_export_script()
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"")

    def clotho_row(clip_id, question, label, unanimous=True, path=audio):
        return {
            "source": "clotho_aqa",
            "task": "AQA",
            "clip_id": clip_id,
            "freesound_id": clip_id[0],
            "split": "train",
            "audio_path": str(path),
            "question": question,
            "label": label,
            "unanimous": unanimous,
            "audio_license": None,
        }

    clotho = pd.DataFrame(
        [
            clotho_row("b.wav", "Is it loud?", "no"),
            clotho_row("a.wav", "Is it raining?", "yes"),
            clotho_row("a.wav", "Are birds singing?", "yes"),
            clotho_row("c.wav", "Is it windy?", "yes", unanimous=False),
            clotho_row("d.wav", "Is it quiet?", "no", path=tmp_path / "missing.wav"),
            clotho_row("e.wav", "Is a car passing?", "yes"),
        ]
    )
    block = Blocklist(clotho_names={"e.wav"})
    rows = export.pair_inputs(clotho, block)
    assert rows.to_dict("records") == [
        {"clip_id": "a.wav", "question": "Are birds singing?", "label": "yes"},
        {"clip_id": "a.wav", "question": "Is it raining?", "label": "yes"},
        {"clip_id": "b.wav", "question": "Is it loud?", "label": "no"},
    ]
    ids = export.write_batches(rows, tmp_path / "inputs", batch_size=2)
    assert ids == ["pairs-0001", "pairs-0002"]
    second = (tmp_path / "inputs" / "pairs-0002.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in second] == [rows.to_dict("records")[2]]


def test_absence_words_are_negations_outside_the_negation_pair():
    from lwim.ft.aqa_pairs import implied_absence

    assert implied_absence("The room is silent and empty.") == ["silent", "empty"]
    assert implied_absence("Soft music plays in the background.") == []


def test_absence_word_in_the_other_pair_is_a_problem(block):
    def mutate(row):
        row["pairs"][1]["adversarial"] = "The yard stays silent a few times."

    assert any("absence words" in p for p in problems_of(mutate, block))
