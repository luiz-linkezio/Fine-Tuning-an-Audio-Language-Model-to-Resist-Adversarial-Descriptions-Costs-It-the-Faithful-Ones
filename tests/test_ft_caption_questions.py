"""Caption-question bank: validator, batch validation, assembly, exporter and the caption
loader, on hand-made rows in tmp_path."""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from lwim.ft.caption_questions import (
    CHECK_MIN_CORRECT,
    MAX_PER_CLIP,
    MIN_NO_PER_CLIP,
    MIN_YES_EVIDENCE,
    CaptionQuestion,
    assemble_caption_questions,
    check_sample,
    load_caption_questions,
    mentions_speech,
    normalize_question,
    read_check,
    validate_caption_batch_file,
    validate_caption_questions,
)
from lwim.ft.guard import Blocklist
from lwim.ft.sources import load_clotho_captions

REPO = Path(__file__).resolve().parents[1]
SHA = "a" * 64
CAPTIONS = {
    "a.wav": [
        "A car passes on a wet road.",
        "Rain falls while a car drives by.",
        "A vehicle goes past in the rain.",
        "Water hisses under the tires of a passing car.",
        "Steady rain on a street.",
    ],
    "b.wav": [
        "Wind blows through the trees.",
        "Leaves rustle in a strong breeze.",
        "A gust of wind shakes the branches.",
        "Wind howls over an empty field.",
        "The breeze moves the leaves.",
    ],
}
BLOCK = Blocklist(item_descriptions={"a dog barks twice near a busy road"})


def q(clip, question, label, evidence=None, batch="capq-0001", sha=SHA):
    if evidence is None:
        evidence = [0, 1, 3] if label == "yes" else []
    return CaptionQuestion(clip, question, label, evidence, batch, sha)


def problems(rows, existing=None, captions=CAPTIONS, sha=SHA):
    return validate_caption_questions(rows, existing or {}, captions, BLOCK, sha)


def test_normalize_question_ignores_case_punctuation_and_spaces():
    assert normalize_question("is a DOG  barking ?") == normalize_question("Is a dog barking?")
    assert normalize_question("Is a dog barking?") == "is a dog barking"


def test_clean_rows_pass():
    rows = [
        q("a.wav", "Is a car passing?", "yes"),
        q("a.wav", "Can you hear music?", "no"),
        q("a.wav", "Is a siren wailing?", "no"),
    ]
    assert problems(rows) == []


def test_rejects_duplicate_of_clotho_question_after_normalization():
    row = CaptionQuestion("a.wav", "is a DOG barking ?", "no", [], "capq-0001", SHA)
    found = validate_caption_questions(
        [row], {"a.wav": ["Is a dog barking?"]}, CAPTIONS, BLOCK, SHA
    )
    assert any("duplicate" in p for p in found)


def test_rejects_duplicate_inside_the_bank_for_the_same_clip_only():
    same = [q("a.wav", "Is a dog barking?", "no"), q("a.wav", "IS A DOG BARKING", "no")]
    assert any("duplicate" in p for p in problems(same))
    other_clip = [q("a.wav", "Is a dog barking?", "no"), q("b.wav", "Is a dog barking?", "no")]
    assert problems(other_clip) == []


def test_yes_needs_three_captions_of_evidence():
    assert MIN_YES_EVIDENCE == 3
    row = q("a.wav", "Is a car passing?", "yes", [0, 1])
    assert any("evidence" in p for p in problems([row]))


def test_yes_evidence_must_be_distinct_valid_indices():
    for evidence in ([0, 1, 1], [0, 1, 5], [0, 1, -1], [0, 1, "2"], [0, 1, True]):
        row = q("a.wav", "Is a car passing?", "yes", evidence)
        assert any("evidence" in p for p in problems([row])), evidence


def test_yes_evidence_must_point_at_a_caption_that_cites_the_sound():
    row = q("b.wav", "Is a car passing?", "yes", [0, 1, 2])
    assert any("evidence" in p for p in problems([row]))


def test_no_must_have_empty_evidence():
    row = q("a.wav", "Can you hear music?", "no", [0])
    assert any("evidence" in p for p in problems([row]))


def test_no_must_not_share_a_sound_word_with_any_caption():
    row = q("a.wav", "Is a car horn honking?", "no")  # "car" is in the captions
    assert any("caption" in p for p in problems([row]))


def test_at_most_three_per_clip_and_two_no():
    assert (MAX_PER_CLIP, MIN_NO_PER_CLIP) == (3, 2)
    four = [
        q("a.wav", "Can you hear music?", "no"),
        q("a.wav", "Is a siren wailing?", "no"),
        q("a.wav", "Is thunder rumbling?", "no"),
        q("a.wav", "Is a car passing?", "yes"),
    ]
    assert any("at most 3" in p for p in problems(four))
    one_no = [
        q("a.wav", "Can you hear music?", "no"),
        q("a.wav", "Is a car passing?", "yes"),
        q("a.wav", "Is it raining?", "yes", [0, 1, 4]),
    ]
    assert any("at least 2" in p for p in problems(one_no))
    two_rows_one_no = one_no[:2]
    assert problems(two_rows_one_no) == []


def test_wrong_prompt_hash_is_rejected():
    assert any(
        "prompt_sha256" in p
        for p in problems([q("a.wav", "Can you hear music?", "no", sha="b" * 64)])
    )
    assert any(
        "prompt_sha256" in p for p in problems([q("a.wav", "Can you hear music?", "no", sha="")])
    )
    assert any(
        "batch_id" in p for p in problems([q("a.wav", "Can you hear music?", "no", batch="")])
    )


def test_question_shape():
    for text in (
        "Can you hear music",
        "Can you hear music.",
        "How loud is the music?",
        "Who is talking?",
        "",
        "Is a caption describing music?",
        "Is music playing\u2014loud?",
    ):
        assert problems([q("a.wav", text, "no")]), text


def test_label_must_be_yes_or_no_and_clip_must_have_captions():
    assert any("label" in p for p in problems([q("a.wav", "Can you hear music?", "maybe")]))
    assert any("captions" in p for p in problems([q("zzz.wav", "Can you hear music?", "no")]))


def test_leaked_mcr_description_is_rejected():
    row = q("a.wav", "A dog barks twice near a busy road?", "no")
    assert any("MCR-Bench" in p for p in problems([row]))


def test_schema_errors_are_reported_not_raised():
    good = {
        "clip_id": "a.wav",
        "question": "Can you hear music?",
        "label": "no",
        "evidence": [],
        "batch_id": "capq-0001",
        "prompt_sha256": SHA,
    }
    assert problems([good]) == []
    extra = dict(good, note="x")
    missing = {k: v for k, v in good.items() if k != "evidence"}
    wrong = dict(good, evidence="none")
    for bad in (extra, missing, wrong, "text"):
        assert problems([bad]), bad


def test_mentions_speech():
    assert mentions_speech("Is a man talking?")
    assert not mentions_speech("Is a dog barking?")


def write_inputs(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def input_rows():
    return [
        {"clip_id": "a.wav", "captions": CAPTIONS["a.wav"], "clotho_questions": ["Is it loud?"]},
        {"clip_id": "b.wav", "captions": CAPTIONS["b.wav"], "clotho_questions": []},
    ]


def batch_rows(*rows):
    return [
        {
            "clip_id": r.clip_id,
            "question": r.question,
            "label": r.label,
            "evidence": r.evidence,
            "batch_id": r.batch_id,
            "prompt_sha256": r.prompt_sha256,
        }
        for r in rows
    ]


def test_batch_file_checks_clips_ids_order_and_clotho_duplicates(tmp_path):
    inputs = tmp_path / "inputs" / "capq-0001.jsonl"
    write_inputs(inputs, input_rows())
    batch = tmp_path / "capq-0001.jsonl"
    good = batch_rows(
        q("a.wav", "Is a car passing?", "yes"),
        q("a.wav", "Can you hear music?", "no"),
        q("b.wav", "Is a siren wailing?", "no"),
    )
    write_inputs(batch, good)
    assert validate_caption_batch_file(batch, inputs, BLOCK, SHA) == []

    def check(rows):
        write_inputs(batch, rows)
        return validate_caption_batch_file(batch, inputs, BLOCK, SHA)

    assert any("not in" in p for p in check(batch_rows(q("c.wav", "Is a siren wailing?", "no"))))
    assert any("order" in p for p in check([good[2], good[0]]))
    wrong_batch = batch_rows(q("a.wav", "Can you hear music?", "no", batch="capq-0002"))
    assert any("batch_id" in p for p in check(wrong_batch))
    clotho_copy = batch_rows(q("a.wav", "is it LOUD", "no"))
    assert any("duplicate" in p for p in check(clotho_copy))


def test_assemble_merges_sorts_and_rejects_repeats(tmp_path):
    batches = tmp_path / "batches"
    write_inputs(batches / "capq-0002.jsonl", batch_rows(q("b.wav", "Is a siren wailing?", "no")))
    write_inputs(
        batches / "capq-0001.jsonl",
        batch_rows(q("a.wav", "Can you hear music?", "no"), q("a.wav", "Is a car passing?", "yes")),
    )
    write_inputs(batches / "inputs" / "capq-0001.jsonl", input_rows())
    out = tmp_path / "bank" / "aqa_caption_questions.jsonl"
    assert assemble_caption_questions(batches, out) == 3
    rows = load_caption_questions(out)
    assert [(r.clip_id, r.question) for r in rows] == [
        ("a.wav", "Can you hear music?"),
        ("a.wav", "Is a car passing?"),
        ("b.wav", "Is a siren wailing?"),
    ]
    write_inputs(batches / "capq-0003.jsonl", batch_rows(q("b.wav", "Is a siren wailing?", "no")))
    with pytest.raises(ValueError, match="more than one"):
        assemble_caption_questions(batches, out)


def test_load_caption_questions_raises_on_a_malformed_row(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({"clip_id": "a.wav"}) + "\n")
    with pytest.raises(ValueError, match="bad row"):
        load_caption_questions(path)


def write_captions(root, split, rows):
    frame = pd.DataFrame(rows, columns=["file_name"] + [f"caption_{i}" for i in range(1, 6)])
    frame.to_csv(root / f"clotho_captions_{split}.csv", index=False)


def five(tag):
    return [f"{tag} {i}" for i in range(1, 6)]


def test_load_clotho_captions_reads_all_splits(tmp_path):
    write_captions(tmp_path, "development", [("a.wav", *five("a"))])
    write_captions(tmp_path, "validation", [("b.wav", *five("b"))])
    write_captions(tmp_path, "evaluation", [("c.wav", *five("c"))])
    frame = load_clotho_captions(tmp_path)
    assert list(frame.columns) == ["clip_id", "captions", "caption_split"]
    assert frame["clip_id"].tolist() == ["a.wav", "b.wav", "c.wav"]
    assert frame["caption_split"].tolist() == ["development", "validation", "evaluation"]
    assert frame.loc[0, "captions"] == five("a")


def test_load_clotho_captions_matches_sanitised_names(tmp_path):
    # "18.44" in the caption CSV, "18_44" in ClothoAQA (and the reverse for the second clip)
    write_captions(
        tmp_path,
        "development",
        [
            ("Geese 18.44 05.10.wav", *five("g")),
            ("Hum 7_30.wav", *five("h")),
            ("Exact.wav", *five("e")),
        ],
    )
    write_captions(tmp_path, "validation", [])
    write_captions(tmp_path, "evaluation", [])
    names = ["Geese 18_44 05_10.wav", "Hum 7.30.wav", "Exact.wav", "Other.wav"]
    frame = load_clotho_captions(tmp_path, names=names)
    assert frame["clip_id"].tolist() == ["Geese 18_44 05_10.wav", "Hum 7.30.wav", "Exact.wav"]


def test_load_clotho_captions_drops_names_that_two_clips_share(tmp_path):
    write_captions(tmp_path, "development", [("dup.wav", *five("x")), ("ok.wav", *five("o"))])
    write_captions(tmp_path, "validation", [("dup.wav", *five("y"))])
    write_captions(tmp_path, "evaluation", [])
    assert load_clotho_captions(tmp_path)["clip_id"].tolist() == ["ok.wav"]


def test_load_clotho_captions_keeps_ambiguous_sanitised_names_unmatched(tmp_path):
    write_captions(tmp_path, "development", [("A 1.2.wav", *five("p")), ("A 1_2.wav", *five("q"))])
    write_captions(tmp_path, "validation", [])
    write_captions(tmp_path, "evaluation", [])
    frame = load_clotho_captions(tmp_path, names=["A 1-2.wav"])
    assert sorted(frame["clip_id"]) == ["A 1.2.wav", "A 1_2.wav"]


def load_export_script():
    path = REPO / "scripts" / "export_caption_question_inputs.py"
    spec = importlib.util.spec_from_file_location("export_caption_question_inputs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_export_keeps_guarded_clips_with_captions_and_batches_them(tmp_path):
    export = load_export_script()
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"")

    def clotho_row(clip_id, question, path=audio):
        return {
            "source": "clotho_aqa",
            "task": "AQA",
            "clip_id": clip_id,
            "freesound_id": clip_id[0],
            "split": "train",
            "audio_path": str(path),
            "question": question,
            "label": "yes",
            "unanimous": True,
            "audio_license": None,
        }

    clotho = pd.DataFrame(
        [
            clotho_row("b.wav", "Is it loud?"),
            clotho_row("a.wav", "Is it raining?"),
            clotho_row("a.wav", "Are birds singing?"),
            clotho_row("c.wav", "Is it windy?"),  # blocked by the guard
            clotho_row("d.wav", "Is it quiet?", path=tmp_path / "missing.wav"),  # no audio
            clotho_row("e.wav", "Is a car passing?"),  # no captions
        ]
    )
    captions = pd.DataFrame(
        {
            "clip_id": ["a.wav", "b.wav", "c.wav", "d.wav"],
            "captions": [five("a"), five("b"), five("c"), five("d")],
            "caption_split": ["development"] * 4,
        }
    )
    rows = export.caption_inputs(clotho, captions, Blocklist(clotho_names={"c.wav"}))
    assert rows == [
        {
            "clip_id": "a.wav",
            "captions": five("a"),
            "clotho_questions": ["Are birds singing?", "Is it raining?"],
        },
        {"clip_id": "b.wav", "captions": five("b"), "clotho_questions": ["Is it loud?"]},
    ]
    ids = export.write_batches(rows, tmp_path / "inputs", batch_size=1)
    assert ids == ["capq-0001", "capq-0002"]
    second = (tmp_path / "inputs" / "capq-0002.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in second] == [rows[1]]


# --- listening check: sample, reading the filled sheet, the sheet script ---------------------


def bank_rows(n_yes=300, n_no=200):
    rows = [q(f"c{i:04d}.wav", "Is a car passing?", "yes") for i in range(n_yes)]
    rows += [q(f"n{i:04d}.wav", "Is a siren wailing?", "no") for i in range(n_no)]
    return rows


def test_check_sample_is_deterministic_and_has_n_rows():
    rows = bank_rows()
    first, second = check_sample(rows, n=100, seed=0), check_sample(rows, n=100, seed=0)
    assert first == second
    assert len(first) == 100
    assert len({(r.clip_id, r.question) for r in first}) == 100
    assert check_sample(rows, n=100, seed=1) != first


def test_check_sample_does_not_depend_on_the_order_of_the_bank():
    rows = bank_rows()
    assert check_sample(rows[::-1], n=100, seed=0) == check_sample(rows, n=100, seed=0)


@pytest.mark.parametrize("n_yes,n_no", [(300, 200), (123, 877), (999, 1), (500, 500)])
def test_check_sample_keeps_the_bank_proportion_of_no(n_yes, n_no):
    rows = bank_rows(n_yes, n_no)
    sample = check_sample(rows, n=100, seed=0)
    expected = 100 * n_no / (n_yes + n_no)
    assert abs(sum(r.label == "no" for r in sample) - expected) <= 1


def test_check_sample_mixes_the_labels():
    labels = [r.label for r in check_sample(bank_rows(), n=100, seed=0)]
    assert labels != sorted(labels) and labels != sorted(labels, reverse=True)


def test_check_sample_rejects_a_bank_smaller_than_n():
    with pytest.raises(ValueError, match="at most"):
        check_sample(bank_rows(3, 2), n=100, seed=0)


def write_check(path, labels, heard, sha="s" * 64):
    lines = ["clip_id,question,label,heard,bank_sha256"]
    for i, (label, said) in enumerate(zip(labels, heard)):
        lines.append(f"c{i}.wav,Is a car passing?,{label},{said},{sha}")
    path.write_text("\n".join(lines) + "\n")


def test_read_check_89_correct_fails_and_90_passes(tmp_path):
    labels = ["yes", "no"] * 50
    for correct, passed in [(CHECK_MIN_CORRECT - 1, False), (CHECK_MIN_CORRECT, True)]:
        heard = [
            label if i < correct else ("no" if label == "yes" else "yes")
            for i, label in enumerate(labels)
        ]
        write_check(tmp_path / "c.csv", labels, heard)
        assert read_check(tmp_path / "c.csv", "s" * 64) == {
            "n": 100,
            "correct": correct,
            "passed": passed,
        }


def test_read_check_counts_unsure_and_blank_as_wrong(tmp_path):
    labels = ["yes"] * 100
    heard = ["yes"] * 88 + ["unsure", ""] + ["yes"] * 10
    write_check(tmp_path / "c.csv", labels, heard)
    result = read_check(tmp_path / "c.csv", "s" * 64)
    assert (result["n"], result["correct"], result["passed"]) == (100, 98, True)
    write_check(tmp_path / "c.csv", labels, ["unsure"] * 11 + ["yes"] * 89)
    assert read_check(tmp_path / "c.csv", "s" * 64)["passed"] is False


def test_read_check_ignores_case_and_spaces_in_heard(tmp_path):
    write_check(tmp_path / "c.csv", ["yes"] * 100, [" Yes "] * 100)
    assert read_check(tmp_path / "c.csv", "s" * 64)["correct"] == 100


def test_read_check_raises_on_another_bank_hash(tmp_path):
    write_check(tmp_path / "c.csv", ["yes"] * 100, ["yes"] * 100)
    with pytest.raises(ValueError, match="bank_sha256"):
        read_check(tmp_path / "c.csv", "t" * 64)


def test_read_check_raises_on_an_unknown_answer(tmp_path):
    write_check(tmp_path / "c.csv", ["yes"] * 100, ["maybe"] + ["yes"] * 99)
    with pytest.raises(ValueError, match="maybe"):
        read_check(tmp_path / "c.csv", "s" * 64)


def test_read_check_raises_on_an_empty_sheet(tmp_path):
    write_check(tmp_path / "c.csv", [], [])
    with pytest.raises(ValueError, match="no rows"):
        read_check(tmp_path / "c.csv", "s" * 64)


def load_sheet_script():
    path = REPO / "scripts" / "caption_check_sheet.py"
    spec = importlib.util.spec_from_file_location("caption_check_sheet", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sheet_script_writes_players_without_answers_and_an_empty_heard_csv(tmp_path):
    sheet = load_sheet_script()
    rows = [q(f"c{i}.wav", f"Is a car <{i}> passing?", "yes") for i in range(6)]
    rows += [q(f"n{i}.wav", f"Is a siren {i} wailing?", "no") for i in range(4)]
    audio = {r.clip_id: tmp_path / r.clip_id for r in rows}
    for path in audio.values():
        path.write_bytes(b"")
    bank = tmp_path / "bank.jsonl"
    bank.write_text("".join(json.dumps(r.__dict__) + "\n" for r in rows))
    out, csv_path = tmp_path / "out", tmp_path / "check.csv"
    sheet.main(
        ["--bank", str(bank), "--out", str(out), "--csv", str(csv_path), "--n", "10"],
        audio_paths=audio,
    )
    html = (out / "sheet.html").read_text()
    assert html.count("<audio") == 10
    assert html.count("file://") == 10
    assert "&lt;3&gt;" in html and "<3>" not in html
    assert '"yes"' not in html and ">yes<" not in html and ">no<" not in html
    frame = pd.read_csv(csv_path, keep_default_na=False)
    assert list(frame.columns) == ["clip_id", "question", "label", "heard", "bank_sha256"]
    assert len(frame) == 10 and (frame["heard"] == "").all()
    assert set(frame["bank_sha256"]) == {sheet.prompt_sha256(bank)}
    positions = [html.index(f"{r.clip_id}") for r in frame.itertuples()]
    assert positions == sorted(positions)  # the sheet follows the CSV order


def test_sheet_script_fails_on_a_clip_without_audio(tmp_path):
    sheet = load_sheet_script()
    rows = [q(f"c{i}.wav", "Is a car passing?", "yes") for i in range(5)]
    (tmp_path / "c0.wav").write_bytes(b"")
    bank = tmp_path / "bank.jsonl"
    bank.write_text("".join(json.dumps(r.__dict__) + "\n" for r in rows))
    with pytest.raises(SystemExit):
        sheet.main(
            [
                "--bank",
                str(bank),
                "--out",
                str(tmp_path / "o"),
                "--csv",
                str(tmp_path / "c.csv"),
                "--n",
                "5",
            ],
            audio_paths={"c0.wav": tmp_path / "c0.wav"},
        )


def test_sheet_script_refuses_to_overwrite_answers_without_force(tmp_path):
    sheet = load_sheet_script()
    rows = [q(f"c{i}.wav", f"Is a car {i} passing?", "yes") for i in range(5)]
    audio = {r.clip_id: tmp_path / r.clip_id for r in rows}
    for path in audio.values():
        path.write_bytes(b"")
    bank = tmp_path / "bank.jsonl"
    bank.write_text("".join(json.dumps(r.__dict__) + "\n" for r in rows))
    csv_path = tmp_path / "check.csv"
    argv = ["--bank", str(bank), "--out", str(tmp_path / "o"), "--csv", str(csv_path), "--n", "5"]
    sheet.main(argv, audio_paths=audio)  # an empty sheet is replaced freely
    sheet.main(argv, audio_paths=audio)
    frame = pd.read_csv(csv_path, keep_default_na=False)
    frame.loc[0, "heard"] = "yes"
    frame.to_csv(csv_path, index=False)
    filled = csv_path.read_text()
    with pytest.raises(SystemExit):
        sheet.main(argv, audio_paths=audio)
    assert csv_path.read_text() == filled
    sheet.main([*argv, "--force"], audio_paths=audio)
    assert (pd.read_csv(csv_path, keep_default_na=False)["heard"] == "").all()
