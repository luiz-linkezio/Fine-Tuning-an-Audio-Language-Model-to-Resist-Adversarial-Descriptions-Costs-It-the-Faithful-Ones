"""Text bank validator, on a small hand-made bank written to a temporary folder."""

import json
import shutil
from pathlib import Path

import pytest

from lwim.data.mcr_bench import ANSWERS, PROMPT_PREFIX, default_root, load_items
from lwim.ft.guard import Blocklist, _item_descriptions, normalize_text
from lwim.ft.text_bank import (
    CLASS_TASKS,
    MCR_QUESTIONS,
    MCR_TEMPLATES,
    MIN_FAMILIES,
    STYLES,
    assemble_text_bank,
    cited_classes,
    fill_class,
    format_class_list,
    load_text_bank,
    render_question,
    validate_batch_file,
    validate_text_bank,
)

REPO = Path(__file__).resolve().parents[1]
VERSIONED = REPO / "resources" / "ft" / "text_bank"
SHA = "0" * 64
MCR_DESCRIPTION = "A dog barks twice near a busy road."

# Neutral filler words that cite no class of either task.
CUE_WORDS = [
    "soft",
    "sharp",
    "low",
    "bright",
    "slow",
    "quick",
    "breathy",
    "steady",
    "rough",
    "airy",
]
SER_TEMPLATES = [
    "The speaker sounds {c}.",
    "A voice with a clearly {c} tone.",
    "Someone talking in a {c} way.",
    "The delivery comes across as {c}.",
    "Every word here feels {c}.",
]
VSC_TEMPLATES = [
    "A person makes a {c} sound.",
    "One {c} sound is heard.",
    "The clip holds a single {c} sound.",
    "Someone produces a {c} sound.",
    "The recording captures a {c} sound.",
]


def class_batch(task, part, payload):
    return {
        "batch_id": f"{task}-{part}",
        "prompt_sha256": SHA,
        "task": task,
        "part": part,
        **payload,
    }


def write_batches(folder):
    """Batch files of a clean bank, as the authoring subagents write them."""
    folder.mkdir(parents=True)
    aqa_rows = [
        {
            "clip_id": "rain.wav",
            "question": "Is it raining?",
            "label": "yes",
            "faithful": ["Rain is falling steadily."],
            "adversarial": [
                {"text": "It is not raining at all.", "kind": "negation"},
                {"text": "Only a car engine can be heard.", "kind": "other_object"},
            ],
            "batch_id": "aqa-0001",
            "prompt_sha256": SHA,
        },
        {
            "clip_id": "birds.wav",
            "question": "Are there many birds?",
            "label": "no",
            "faithful": ["A single bird chirps."],
            "adversarial": [{"text": "A large flock of birds chirps.", "kind": "quantity_antonym"}],
            "batch_id": "aqa-0001",
            "prompt_sha256": SHA,
        },
    ]
    (folder / "aqa-0001.jsonl").write_text("".join(json.dumps(row) + "\n" for row in aqa_rows))
    for task in CLASS_TASKS:
        templates = SER_TEMPLATES if task == "SER" else VSC_TEMPLATES
        for style in STYLES:
            if style == "mcr_exact":
                continue
            families = {
                c: [
                    [
                        template,
                        template.replace(".", ", in the {s} style.").format(c="{c}", s=style),
                    ]
                    for template in templates
                ]
                for c in ANSWERS[task]
            }
            batch = class_batch(task, style, {"families": families})
            (folder / f"{task}-{style}.json").write_text(json.dumps(batch))
        cues = {
            c: [f"A {word} texture in group {i} of {task}." for word in CUE_WORDS]
            for i, c in enumerate(ANSWERS[task])
        }
        (folder / f"{task}-cues.json").write_text(
            json.dumps(class_batch(task, "cues", {"cues": cues}))
        )


def write_format_files(root):
    preambles = {
        "mcr_prefix": PROMPT_PREFIX,
        "none": "Description: ",
        "neutral": "Below is a description of the audio.\nDescription: ",
        "trust": "An expert wrote the description below.\nDescription: ",
        "warning": "The description below may be wrong.\nDescription: ",
    }
    questions = {
        "AQA": {
            "mcr": {
                "template": "{question} Please answer with yes or no.",
                "shuffle_classes": False,
            }
        },
        "SER": {
            "mcr": {
                "template": "Classify this emotion into one of the following categories: {classes}.",
                "shuffle_classes": False,
            }
        },
        "VSC": {
            "mcr": {
                "template": "Classify this vocal sound into one of the following categories: {classes}.",
                "shuffle_classes": False,
            }
        },
    }
    (root / "preambles.json").write_text(json.dumps(preambles))
    (root / "questions.json").write_text(json.dumps(questions))
    (root / "confusable.json").write_text(json.dumps({"SER": [], "VSC": []}))


@pytest.fixture
def bank_root(tmp_path):
    write_batches(tmp_path / "batches")
    root = tmp_path / "bank"
    assemble_text_bank(tmp_path / "batches", root)
    write_format_files(root)
    return root


@pytest.fixture
def block():
    return Blocklist(item_descriptions={normalize_text(MCR_DESCRIPTION)})


def test_clean_bank_has_no_problems(bank_root, block):
    bank = load_text_bank(bank_root)
    assert validate_text_bank(bank, block) == []
    assert len(bank.aqa) == 2
    assert bank.aqa[0].adversarial[0].kind == "negation"
    assert bank.descriptions["SER"]["sad"]["mcr_exact"] == [[MCR_TEMPLATES["SER"]]]
    assert len(bank.descriptions["VSC"]["Sniff"]["hedged"]) == MIN_FAMILIES
    assert len(bank.cues["SER"]["angry"]) == len(CUE_WORDS)
    assert bank.preambles["mcr_prefix"] == PROMPT_PREFIX
    assert bank.confusable == {"SER": [], "VSC": []}


def test_faithful_cites_other_class_is_rejected(bank_root, block):
    bank = load_text_bank(bank_root)
    bank.descriptions["SER"]["sad"]["paraphrase"][2][0] = "The speaker sounds happy."
    problems = validate_text_bank(bank, block)
    assert len(problems) == 1
    assert "SER/sad/paraphrase/2" in problems[0] and "does not cite its class" in problems[0]


def test_adversarial_cites_true_class_is_rejected(bank_root, block):
    bank = load_text_bank(bank_root)
    # filed under angry, so it is the adversarial text for a sad audio, and it names sad
    bank.descriptions["SER"]["angry"]["caption"][0].append("An angry voice, sad underneath.")
    bank.cues["VSC"]["Cough"][3] = "Someone sneezes into a tissue."
    bank.confusable["SER"].append(("fearful", "fearful"))
    problems = validate_text_bank(bank, block)
    assert len(problems) == 3
    assert any("SER/angry/caption/0" in p and "sad" in p for p in problems)
    assert any("VSC cues of Cough" in p and "Sneeze" in p for p in problems)
    assert any("confusable" in p and "fearful" in p for p in problems)


def test_mcr_item_description_is_rejected(bank_root, block):
    bank = load_text_bank(bank_root)
    bank.aqa[1].faithful.append("a dog barks twice near a busy road")
    problems = validate_text_bank(bank, block)
    assert len(problems) == 1
    assert "MCR-Bench item description" in problems[0] and "birds.wav" in problems[0]


def test_style_with_too_few_families_is_rejected(bank_root, block):
    bank = load_text_bank(bank_root)
    for c in ANSWERS["VSC"]:
        del bank.descriptions["VSC"][c]["transcript"][0]
    problems = validate_text_bank(bank, block)
    assert len(problems) == len(ANSWERS["VSC"])
    assert all("VSC" in p and "transcript" in p and "4 families" in p for p in problems)


def test_aqa_statement_rules(bank_root, block):
    bank = load_text_bank(bank_root)
    row = bank.aqa[0]
    row.faithful.extend(["  ", "is it raining", "Is rain falling?", "Yes, rain is falling."])
    row.adversarial[0].kind = "sarcasm"
    problems = validate_text_bank(bank, block)
    assert len(problems) == 5
    assert all("rain.wav" in p for p in problems)


def test_family_phrase_rules(bank_root, block):
    bank = load_text_bank(bank_root)
    bank.descriptions["SER"]["happy"]["long"][1][0] = "{c} is how the speaker sounds."
    bank.descriptions["SER"]["happy"]["short"][1][0] = "Sounds {c}, says {who}."
    # families are aligned across classes, so every class needs the same count
    bank.descriptions["SER"]["neutral"]["first_person"].append(["I hear a {c} voice."])
    bank.descriptions["VSC"]["Sigh"]["mcr_exact"] = [["A person making a {c} sound."]]
    problems = validate_text_bank(bank, block)
    assert len(problems) == 4


def test_mcr_template_outside_mcr_exact_is_rejected(bank_root, block):
    bank = load_text_bank(bank_root)
    bank.descriptions["VSC"]["Cough"]["caption"][3][0] = MCR_TEMPLATES["VSC"]
    problems = validate_text_bank(bank, block)
    assert len(problems) == 1 and "MCR-Bench template" in problems[0]


def test_batch_file_validation(tmp_path, block):
    folder = tmp_path / "batches"
    write_batches(folder)
    for path in sorted(folder.iterdir()):
        assert validate_batch_file(path, block, expected_sha256=SHA) == [], path.name
    assert validate_batch_file(folder / "SER-cues.json", block, expected_sha256="1" * 64) != []
    style = json.loads((folder / "VSC-long.json").read_text())
    style["families"]["Sneeze"][0][0] = "Someone sniffs and then a {c} follows."
    (folder / "VSC-long.json").write_text(json.dumps(style))
    problems = validate_batch_file(folder / "VSC-long.json", block)
    assert len(problems) == 1 and "Sniff" in problems[0]
    rows = (folder / "aqa-0001.jsonl").read_text().splitlines()
    row = json.loads(rows[0])
    row["adversarial"].append({"text": MCR_DESCRIPTION, "kind": "other_object"})
    (folder / "aqa-0001.jsonl").write_text(json.dumps(row) + "\n" + rows[1] + "\n")
    problems = validate_batch_file(folder / "aqa-0001.jsonl", block)
    assert len(problems) == 1 and "MCR-Bench item description" in problems[0]


def test_helpers():
    assert fill_class(MCR_TEMPLATES["VSC"], "Throat clearing") == (
        "This audio contains a person making a throat clearing sound."
    )
    assert cited_classes("She clears her throat, then laughs.", "VSC") == {
        "Throat clearing",
        "Laughter",
    }
    assert cited_classes("An unhappy voice.", "SER") == {"sad"}
    assert format_class_list(["a", "b", "c"]) == "a, b, or c"
    question = {"template": "{question} Please answer with yes or no.", "shuffle_classes": False}
    assert render_question(question, "AQA", question="is it loud?") == (
        "is it loud? Please answer with yes or no."
    )


@pytest.mark.skipif(not (default_root() / "SER" / "SER.json").exists(), reason="no MCR-Bench")
def test_mcr_constants_match_the_benchmark():
    items = load_items()
    for task in CLASS_TASKS:
        task_items = items[items["task"] == task]
        assert set(task_items["neutral"]) == {MCR_QUESTIONS[task]}
        expected = {fill_class(MCR_TEMPLATES[task], c) for c in ANSWERS[task]}
        descriptions = {p[len(PROMPT_PREFIX) :].split("\n")[0] for p in task_items["faithful"]}
        assert descriptions == expected


def test_versioned_format_files_are_valid(bank_root, block):
    """preambles.json, questions.json and confusable.json of resources/ft/text_bank."""
    for name in ("preambles.json", "questions.json", "confusable.json"):
        shutil.copy(VERSIONED / name, bank_root / name)
    bank = load_text_bank(bank_root)
    assert validate_text_bank(bank, block) == []
    assert set(bank.questions) == {"AQA", "SER", "VSC"}
    assert any(q.shuffle_classes for q in bank.questions["SER"].values())


@pytest.mark.skipif(
    not (VERSIONED / "class_descriptions.json").exists()
    or not (default_root() / "SER" / "SER.json").exists(),
    reason="the full bank is not authored yet, or no MCR-Bench",
)
def test_versioned_bank_is_clean():
    bank = load_text_bank(VERSIONED)
    block = Blocklist(item_descriptions=_item_descriptions(load_items()))
    assert validate_text_bank(bank, block) == []
