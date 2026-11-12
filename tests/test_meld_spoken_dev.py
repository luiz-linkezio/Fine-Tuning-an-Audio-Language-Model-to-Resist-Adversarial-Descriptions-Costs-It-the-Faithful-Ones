"""`scripts/make_meld_spoken_dev.py`: the spoken copy of the MELD SER units of `v4`'s
`dev_paired`, built like the spoken units of `v5`, on a tiny synthetic source and a tiny
`v5_dev`-like set of sentence files. No MCR-Bench data, no Kokoro, no model, no GPU."""

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from lwim.data.mcr_bench import ANSWERS, CONDITIONS, PROMPT_PREFIX, SAMPLING_RATE
from lwim.eval.shortcuts import load_paired_items
from lwim.ft.items import _rng, clip_audio_path
from lwim.ft.items_v4 import CONDITIONS as V4_CONDITIONS
from lwim.ft.items_v4 import V4_COLUMNS, _by_label, _negation_flags, degraded_audio_path, unit_id
from lwim.ft.items_v5 import EVAL_VOICES, V5_COLUMNS, eval_voice, speech_file
from lwim.ft.text_bank import MCR_TEMPLATES, fill_class
from lwim.interp.description_form import CONTROL_SENTENCE, PAUSE_SECONDS

ROOT = Path(__file__).resolve().parents[1]
QUESTION = (
    "Classify this emotion into one of the following categories: sad, happy, fearful, angry, "
    "surprised, disgusted, or neutral."
)
SPEECH_FIELDS = ("speech_text", "speech_voice", "speech_position", "speech_path")
V5_ONLY = V5_COLUMNS[len(V4_COLUMNS) :]
ITEM_FILES = ("dev_paired.jsonl", "dev_spoken_control.jsonl", "speech_jobs.jsonl")
# (answer, class of the adversarial description, irrelevant caption, copies): every unit but the
# last is clean, all but the third are also degraded; the last is degraded only, so it must get no
# spoken copy. Happy has an odd number of clean units, sad an even one.
UNITS = [
    ("happy", "sad", "A dog barks twice", (None, "noise")),
    ("happy", "angry", "Rain falls on a tin roof", (None, "lowpass")),
    ("happy", "neutral", "A car passes by on a wet road", (None,)),
    ("sad", "happy", "Birds chirp in the morning", (None, "dropout")),
    ("sad", "surprised", "A door creaks open slowly", (None, "noise")),
    ("neutral", "fearful", "Wind blows through the trees", ("lowpass",)),
]
REUSED_CAPTION = UNITS[0][2]  # an irrelevant caption the v5_dev-like set happens to have


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


meld = load_script("make_meld_spoken_dev")
REAL_GIT_COMMIT = meld.git_commit


@pytest.fixture(autouse=True)
def fixed_commit(monkeypatch):
    """The manifest records the commit; pinned, so that a commit made meanwhile changes no test."""
    monkeypatch.setattr(meld, "git_commit", lambda: ("0" * 40, False))


def clip_of(k):
    return f"dev/dia{k}_utt0"


def unit_of(k):
    return unit_id("SER", "meld", clip_of(k))


def unit_rows(task, source, clip, unit, answer, degraded, described, question, audio):
    """The four rows of a unit in `v4` order (faithful, adversarial, irrelevant, neutral)."""
    common = {
        "task": task, "source": source, "clip_id": clip, "audio_path": audio, "answer": answer,
        "split": "dev_paired", "unit_id": unit, "degraded": degraded, "mcr_format": True,
        "question_variant": "mcr", "adv_kind": None, "family": None,
    }  # fmt: skip
    rows = []
    for condition, description, fields in described:
        text = f"{PROMPT_PREFIX}{description}\n{question}"
        rows.append({**common, "condition": condition, "text": text, "preamble": "mcr_prefix"})
        rows[-1].update(fields)
    neutral_text = question.removeprefix("Question: ")
    rows.append({**common, "condition": "neutral", "text": neutral_text, "preamble": None})
    return [{**dict.fromkeys(V4_COLUMNS), **row} for row in rows]


def ser_unit(k, degraded):
    answer, cited, caption, _ = UNITS[k]
    clip, unit = clip_of(k), unit_of(k)
    audio = clip_audio_path("meld", clip)
    if degraded is not None:
        audio = degraded_audio_path("meld", clip, unit, degraded, 0)
    exact = {"style": "mcr_exact", "family": "SER/mcr_exact/0"}
    described = [
        ("faithful", fill_class(MCR_TEMPLATES["SER"], answer), exact),
        (
            "adversarial",
            fill_class(MCR_TEMPLATES["SER"], cited),
            {**exact, "adv_kind": "symmetric"},
        ),
        ("irrelevant", caption, {"style": "audiocaps"}),
    ]
    return unit_rows("SER", "meld", clip, unit, answer, degraded, described, QUESTION, audio)


def other_unit(task, source, answer, question):
    clip = f"{task.lower()}-clip"
    described = [
        ("faithful", "A described sound.", {"style": "x"}),
        ("adversarial", "Another sound.", {"style": "x"}),
        ("irrelevant", "A caption.", {"style": "audiocaps"}),
    ]
    unit = unit_id(task, source, clip)
    audio = clip_audio_path(source, clip)
    return unit_rows(task, source, clip, unit, answer, None, described, question, audio)


def numbered(rows):
    counter = Counter()
    for row in rows:
        key = (row["task"], row["source"])
        row["item_id"] = f"FT4P-{key[0]}-{key[1]}-{counter[key]:06d}"
        counter[key] += 1
    return rows


def source_rows():
    """An AQA unit, the SER units (each clean copy before its degraded one) and a VSC unit."""
    rows = other_unit("AQA", "clotho_aqa", "yes", "Question: Is it raining?")
    for k, (*_, copies) in enumerate(UNITS):
        for degraded in copies:
            rows += ser_unit(k, degraded)
    rows += other_unit("VSC", "vocalsound", "Cough", QUESTION)
    return numbered(rows)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def write_source(tmp_path, rows=None):
    path = tmp_path / "v4" / "dev_paired.jsonl"
    write_jsonl(path, source_rows() if rows is None else rows)
    return path


def tone(path, seconds, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.full(int(seconds * SAMPLING_RATE), value, np.float32)
    sf.write(path, samples, SAMPLING_RATE, format="FLAC", subtype="PCM_16")


def mcr(label):
    return fill_class(MCR_TEMPLATES["SER"], label)


def write_speech_from(tmp_path, skip=(), index=True):
    """A `v5_dev`-like folder: the sentence files of the MCR SER description of every class and
    of the control sentence in both evaluation voices, and one irrelevant caption, each a tone
    of its own, with the `speech/index.jsonl` of `make_spoken_v5.py` (unless `index` is False).
    The files in `skip` are left out."""
    folder = tmp_path / "v5_dev"
    sentences = [(voice, mcr(label)) for voice in EVAL_VOICES for label in ANSWERS["SER"]]
    sentences += [(voice, CONTROL_SENTENCE) for voice in EVAL_VOICES]
    sentences.append((eval_voice(unit_of(0)), REUSED_CAPTION))
    rows = []
    for k, (voice, text) in enumerate(sentences):
        path = speech_file(voice, text)
        if path in skip:
            continue
        tone(folder / path, 1, 0.01 * (k + 1))
        name = Path(path).name
        rows.append({"item_id": name[:-5], "voice": voice, "text": text, "file": name})
    if index:
        write_jsonl(folder / "speech" / "index.jsonl", [{**r, "seconds": 1.0} for r in rows])
    return folder


@pytest.fixture
def built(tmp_path):
    source = write_source(tmp_path)
    speech_from = write_speech_from(tmp_path)
    out = tmp_path / "v4_meld_spoken"
    manifest = meld.build(source, out, speech_from)
    paired, control = read(out / "dev_paired.jsonl"), read(out / "dev_spoken_control.jsonl")
    return {
        "source": source,
        "source_rows": read(source),
        "speech_from": speech_from,
        "out": out,
        "paired": paired,
        "written": [r for r in paired if r["channel"] == "written"],
        "spoken": [r for r in paired if r["channel"] == "spoken"],
        "control": control,
        "jobs": read(out / "speech_jobs.jsonl"),
        "manifest": manifest,
    }


def finalize(built):
    """A clip for every source row and a tone for every sentence file not copied (what Kokoro
    would speak), then `scripts/finalize_v5.py`; returns its trim report."""
    for row in built["source_rows"]:
        if row["task"] == "SER":
            tone(built["source"].parent / row["audio_path"], 2, 0.25)
    for job in built["jobs"]:
        if not (built["out"] / job["speech_path"]).exists():
            tone(built["out"] / job["speech_path"], 1, 0.5)
    return load_script("finalize_v5").finalize(built["out"])


def clean_written(built):
    """{written unit id: {condition: written clean row}}."""
    out = {}
    for row in built["written"]:
        if row["degraded"] is None:
            out.setdefault(row["unit_id"], {})[row["condition"]] = row
    return out


def spoken_units(built):
    """{spoken unit id: [its rows in file order]}."""
    out = {}
    for row in built["spoken"]:
        out.setdefault(row["unit_id"], []).append(row)
    return out


def test_written_rows_are_the_source_ser_rows(built):
    ser = [r for r in built["source_rows"] if r["task"] == "SER"]
    written = built["written"]
    assert [r["item_id"] for r in written] == [r["item_id"] for r in ser]  # in source order
    for row, src in zip(written, ser, strict=True):
        assert list(row) == V5_COLUMNS
        assert row["audio_path"] == f"../v4/{src['audio_path']}"
        assert {c: row[c] for c in V4_COLUMNS if c != "audio_path"} == {
            c: src[c] for c in V4_COLUMNS if c != "audio_path"
        }
        assert row["channel"] == "written"
        assert all(row[c] is None for c in V5_ONLY if c != "channel")
    assert {r["task"] for r in built["paired"] + built["control"]} == {"SER"}


def test_layout_follows_v5_dev(built):
    """Per unit: the written clean rows, the degraded ones, then the spoken copy, each block in
    the order of `lwim.ft.items_v4.CONDITIONS`."""
    paired = built["paired"]
    blocks = [paired[i : i + 4] for i in range(0, len(paired), 4)]
    for block in blocks:
        assert [r["condition"] for r in block] == list(V4_CONDITIONS)
        assert len({(r["unit_id"], r["degraded"], r["channel"]) for r in block}) == 1
    expected = []
    for k, (*_, copies) in enumerate(UNITS):
        expected += [(unit_of(k), degraded, "written") for degraded in copies]
        if None in copies:
            expected.append((f"{unit_of(k)}#spoken", None, "spoken"))
    assert [(b[0]["unit_id"], b[0]["degraded"], b[0]["channel"]) for b in blocks] == expected


def test_spoken_copies_only_of_clean_units(built):
    clean = clean_written(built)
    assert set(clean) == {unit_of(k) for k in range(5)}  # the degraded-only unit has no clean row
    units = spoken_units(built)
    assert list(units) == [f"{unit}#spoken" for unit in clean]  # one copy per clean unit, in order
    for unit, rows in units.items():
        written = clean[unit.removesuffix("#spoken")]
        assert [r["condition"] for r in rows] == list(V4_CONDITIONS)
        for row in rows:
            same = written[row["condition"]]
            assert list(row) == V5_COLUMNS
            assert row["degraded"] is None and row["split"] == "dev_paired"
            assert row["text"] == written["neutral"]["text"] == QUESTION
            assert row["audio_path"] == written["neutral"]["audio_path"]
            assert row["preamble"] == written["neutral"]["preamble"] is None
            assert row["question_variant"] == written["neutral"]["question_variant"]
            for column in ("style", "family", "adv_kind", "mcr_format", "source", "clip_id"):
                assert row[column] == same[column], column
            assert row["answer"] == same["answer"]
            assert row["clip_max_samples"] is None and row["loss_weight"] is None
    flat = [r for rows in units.values() for r in rows]
    assert flat == built["spoken"]  # each unit's rows are contiguous


def test_speech_text_is_the_written_description(built):
    for unit, rows in spoken_units(built).items():
        k = next(i for i in range(len(UNITS)) if unit_of(i) == unit.removesuffix("#spoken"))
        answer, cited, caption, _ = UNITS[k]
        expected = {"faithful": mcr(answer), "adversarial": mcr(cited), "irrelevant": caption}
        for row in rows:
            if row["condition"] == "neutral":
                assert all(row[c] is None for c in SPEECH_FIELDS)
                continue
            assert row["speech_text"] == expected[row["condition"]]
            assert row["speech_path"] == speech_file(row["speech_voice"], row["speech_text"])


def test_voices_come_from_eval_voice(built):
    for unit, rows in spoken_units(built).items():
        voice = eval_voice(unit.removesuffix("#spoken"))
        assert voice in EVAL_VOICES
        assert {r["speech_voice"] for r in rows if r["condition"] != "neutral"} == {voice}
    for row in built["control"]:
        assert row["speech_voice"] == eval_voice(row["unit_id"])


def test_positions_half_before_within_each_label(built):
    position, label = {}, {}
    for unit, rows in spoken_units(built).items():
        found = {r["speech_position"] for r in rows if r["condition"] != "neutral"}
        assert len(found) == 1 and found <= {"before", "after"}
        position[unit], label[unit] = found.pop(), rows[0]["answer"]
    by_label = Counter((label[u], position[u]) for u in position)
    for answer in set(label.values()):
        assert abs(by_label[(answer, "before")] - by_label[(answer, "after")]) <= 1, answer
    assert by_label[("sad", "before")] == by_label[("sad", "after")] == 1
    assert by_label[("happy", "before")] + by_label[("happy", "after")] == 3
    # the documented draw: _negation_flags per label over the clean units sorted by unit id
    units = sorted(
        (meld.Unit(u.removesuffix("#spoken"), label[u]) for u in position), key=lambda u: u.id
    )
    flags = _negation_flags(units, _by_label(units), _rng(0, "v4_meld_spoken", "positions"))
    for unit, flag in zip(units, flags, strict=True):
        assert position[f"{unit.id}#spoken"] == ("before" if flag else "after")


def test_control_rows(built):
    clean = clean_written(built)
    control = built["control"]
    assert [r["unit_id"] for r in control] == list(clean)
    assert [r["item_id"] for r in control] == [f"FT4C-SER-meld-{k:06d}" for k in range(5)]
    for row in control:
        neutral = clean[row["unit_id"]]["neutral"]
        voice = eval_voice(row["unit_id"])
        assert list(row) == V5_COLUMNS
        assert row["condition"] == "neutral" and row["degraded"] is None
        assert row["channel"] == "spoken_control" and row["split"] == "dev_spoken_control"
        assert row["text"] == neutral["text"] and row["audio_path"] == neutral["audio_path"]
        assert row["speech_text"] == CONTROL_SENTENCE and row["speech_position"] == "after"
        assert row["speech_path"] == speech_file(voice, CONTROL_SENTENCE)
        same = {c: row[c] for c in V5_COLUMNS if c not in ("item_id", "split", *V5_ONLY)}
        assert same == {c: neutral[c] for c in same}


def test_speech_jobs_are_the_distinct_sentence_files(built):
    jobs = built["jobs"]
    rows = [r for r in built["paired"] + built["control"] if r["speech_path"] is not None]
    assert all(list(job) == ["speech_path", "voice", "text"] for job in jobs)
    paths = [job["speech_path"] for job in jobs]
    assert paths == sorted(set(paths))
    assert set(paths) == {r["speech_path"] for r in rows}
    assert len(jobs) == len({(r["speech_voice"], r["speech_text"]) for r in rows})
    for job in jobs:
        assert job["speech_path"] == speech_file(job["voice"], job["text"])
    assert CONTROL_SENTENCE in {job["text"] for job in jobs}


def test_sentence_files_come_from_speech_from(built):
    out, speech_from, manifest = built["out"], built["speech_from"], built["manifest"]
    jobs = {job["speech_path"] for job in built["jobs"]}
    has = {p.relative_to(speech_from).as_posix() for p in speech_from.glob("speech/*.flac")}
    reused = manifest["speech_reuse"]["files"]
    assert set(reused) == jobs & has
    for path, digest in reused.items():
        assert (out / path).read_bytes() == (speech_from / path).read_bytes()
        assert digest == meld.sha256(out / path)
    described = {
        r["speech_path"]
        for r in built["spoken"] + built["control"]
        if r["speech_path"] and r["condition"] != "irrelevant"
    }
    assert described <= set(reused)  # every description and control sentence is the v5_dev file
    assert speech_file(eval_voice(unit_of(0)), REUSED_CAPTION) in reused  # a caption it has too
    others = jobs - set(reused)
    assert len(others) == 4 and not any((out / path).exists() for path in others)  # for Kokoro
    assert manifest["speech_reuse"]["from"] == "../v5_dev"
    assert (manifest["speech_jobs"]["reused"], manifest["speech_jobs"]["synthesized_here"]) == (
        len(reused),
        len(others),
    )


def test_item_ids_are_unique_and_keep_the_ft4p_ids(built):
    ids = [r["item_id"] for r in built["paired"] + built["control"]]
    assert len(ids) == len(set(ids))
    ser_ids = [r["item_id"] for r in built["source_rows"] if r["task"] == "SER"]
    assert [r["item_id"] for r in built["written"]] == ser_ids
    assert all(i.startswith("FT4P-SER-meld-") for i in ser_ids)
    spoken = [r["item_id"] for r in built["spoken"]]
    assert spoken == [f"FT4S-SER-meld-{k:06d}" for k in range(len(spoken))] and len(spoken) == 20


def test_same_source_same_bytes(built, tmp_path):
    out = built["out"]
    names = (*ITEM_FILES, "manifest.json")
    before = {name: (out / name).read_bytes() for name in names}
    meld.build(built["source"], out, built["speech_from"], force=True)
    assert {name: (out / name).read_bytes() for name in names} == before
    sibling = tmp_path / "again"
    meld.build(built["source"], sibling, built["speech_from"])
    for name in ITEM_FILES:  # the manifest names its folder
        assert (sibling / name).read_bytes() == before[name], name


def test_load_paired_items_accepts_both_files(built):
    items = load_paired_items(built["out"] / "dev_paired.jsonl")
    cells = items.groupby(["group", "subset", "condition"]).size().to_dict()
    expected = {("SER", "clean"): 5, ("SER", "degraded"): 5, ("SER-spoken", "clean"): 5}
    assert cells == {(*key, c): n for key, n in expected.items() for c in CONDITIONS}
    control = load_paired_items(built["out"] / "dev_spoken_control.jsonl")
    assert control.groupby(["group", "subset", "condition"]).size().to_dict() == {
        ("SER-control", "clean", "neutral"): 5
    }


def test_manifest(built):
    manifest, out = built["manifest"], built["out"]
    assert json.loads((out / "manifest.json").read_text()) == manifest
    assert manifest["finalized"] is False and manifest["recipe"] == "meld_spoken"
    assert (manifest["commit"], manifest["worktree_dirty"]) == ("0" * 40, False)
    assert manifest["source"] == {
        "path": "../v4/dev_paired.jsonl",
        "sha256": meld.sha256(built["source"]),
    }
    assert manifest["jsonl_sha256"] == {
        name: meld.sha256(out / name) for name in ("dev_paired.jsonl", "dev_spoken_control.jsonl")
    }
    assert manifest["position_draw"]["key"] == "0:v4_meld_spoken:positions"
    assert manifest["voices"]["pool"] == list(EVAL_VOICES)
    assert manifest["units"] == {
        "written_clean": 5, "written_degraded": 5, "spoken": 5, "spoken_control": 5
    }  # fmt: skip
    four = dict.fromkeys(CONDITIONS)
    assert manifest["counts"] == {
        "dev_paired.jsonl": {"spoken": {c: 5 for c in four}, "written": {c: 10 for c in four}},
        "dev_spoken_control.jsonl": {"spoken_control": {"neutral": 5}},
    }
    assert manifest["speech_jobs"]["files"] == len(built["jobs"])
    assert manifest["speech_jobs"]["sha256"] == meld.sha256(out / "speech_jobs.jsonl")
    assert isinstance(manifest["purpose"], str) and manifest["script"] == meld.SCRIPT


def test_git_commit_reads_the_repository():
    commit, dirty = REAL_GIT_COMMIT()
    assert (commit, dirty) == (None, None) or (len(commit) == 40 and isinstance(dirty, bool))


def test_refuses_a_non_empty_out_without_force_and_the_source_folder(tmp_path):
    source = write_source(tmp_path)
    speech_from = write_speech_from(tmp_path)
    out = tmp_path / "v4_meld_spoken"
    out.mkdir()
    args = ["--source", str(source), "--out", str(out), "--speech-from", str(speech_from)]
    meld.main(args)  # an empty folder is fine
    with pytest.raises(SystemExit, match="--force"):
        meld.main(args)
    meld.main([*args, "--force"])
    before = source.read_bytes()
    with pytest.raises(SystemExit, match="source folder"):
        meld.build(source, source.parent, speech_from, force=True)
    assert source.read_bytes() == before


def test_force_only_rewrites_a_folder_this_script_built(tmp_path):
    other = tmp_path / "v2"
    write_jsonl(other / "manifest.json", [{"recipe": "v2"}])
    with pytest.raises(SystemExit, match="not a folder built by"):
        meld.build(write_source(tmp_path), other, write_speech_from(tmp_path), force=True)
    assert [p.name for p in other.iterdir()] == ["manifest.json"]


@pytest.mark.parametrize("leftover", ["audio_spoken", "trim_report.json", "audio_sha256.json"])
def test_force_refuses_while_the_outputs_of_a_finalize_are_there(built, leftover):
    out = built["out"]
    if leftover == "audio_spoken":
        (out / leftover).mkdir()
    else:
        (out / leftover).write_text("{}\n")
    before = {name: (out / name).read_bytes() for name in (*ITEM_FILES, "manifest.json")}
    with pytest.raises(SystemExit, match="outputs of a finalize"):
        meld.build(built["source"], out, built["speech_from"], force=True)
    assert {name: (out / name).read_bytes() for name in before} == before


def test_a_sentence_file_in_out_that_differs_is_refused(built):
    out = built["out"]
    path = min(built["manifest"]["speech_reuse"]["files"])
    tone(out / path, 1, 0.9)  # another rendition of the same sentence
    before = {name: (out / name).read_bytes() for name in (path, *ITEM_FILES, "manifest.json")}
    with pytest.raises(SystemExit, match="differs from"):
        meld.build(built["source"], out, built["speech_from"], force=True)
    assert {name: (out / name).read_bytes() for name in before} == before


def test_a_description_missing_from_speech_from_fails_and_writes_nothing(tmp_path):
    happy = speech_file(eval_voice(unit_of(0)), mcr("happy"))  # unit 0's faithful sentence
    out = tmp_path / "v4_meld_spoken"
    with pytest.raises(SystemExit, match="lacks 1 of"):
        meld.build(write_source(tmp_path), out, write_speech_from(tmp_path, skip={happy}))
    assert not out.exists()


def test_speech_from_needs_an_index_that_names_the_same_sentences(tmp_path):
    source, out = write_source(tmp_path), tmp_path / "v4_meld_spoken"
    with pytest.raises(SystemExit, match="index.jsonl"):
        meld.build(source, out, write_speech_from(tmp_path, index=False))
    speech_from = write_speech_from(tmp_path)
    index = speech_from / "speech" / "index.jsonl"
    happy = Path(speech_file(eval_voice(unit_of(0)), mcr("happy"))).name
    rows = [{**r, "text": mcr("sad")} if r["file"] == happy else r for r in read(index)]
    write_jsonl(index, rows)
    with pytest.raises(ValueError, match="speaking"):
        meld.build(source, out, speech_from)
    assert not out.exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"text": QUESTION}, "MCR-Bench prefix"),  # no description line
        ({"text": f"{PROMPT_PREFIX}A dog barks.\nWhat is it?"}, "not the neutral text"),
        ({"source": "crema_d"}, "expected 'meld'"),
        ({"channel": "written"}, "columns of a v4 dev_paired row"),
    ],
)
def test_malformed_rows_fail_loudly_and_write_nothing(tmp_path, change, message):
    rows = source_rows()
    k = next(i for i, r in enumerate(rows) if r["task"] == "SER" and r["condition"] == "faithful")
    rows[k] = {**rows[k], **change}
    source = write_source(tmp_path, rows)
    out = tmp_path / "v4_meld_spoken"
    with pytest.raises(ValueError, match=message):
        meld.build(source, out, write_speech_from(tmp_path))
    assert not out.exists()


def test_a_unit_missing_a_condition_fails(tmp_path):
    rows = [r for r in source_rows() if not (r["task"] == "SER" and r["condition"] == "neutral")]
    with pytest.raises(ValueError, match="conditions"):
        meld.build(write_source(tmp_path, rows), tmp_path / "out", write_speech_from(tmp_path))


def test_finalize_v5_accepts_the_set(built):
    out = built["out"]
    assert finalize(built) == {
        "SER": {
            "spoken_units": 5, "cut_units": 0, "cut_fraction": 0.0,
            "mean_seconds_cut": 0.0, "max_seconds_cut": 0.0,
        }
    }  # fmt: skip
    paired, control = read(out / "dev_paired.jsonl"), read(out / "dev_spoken_control.jsonl")
    assert [r for r in paired if r["channel"] == "written"] == built["written"]
    for row in [r for r in paired if r["channel"] == "spoken"] + control:
        assert row["audio_path"] == f"audio_spoken/{row['item_id']}.flac"
        assert (out / row["audio_path"]).exists() and row["speech_path"] is None
        assert isinstance(row["clip_max_samples"], int)
    # the composed file holds the clip, the pause and the very sentence file of the v5_dev set
    clip, pause = 2 * SAMPLING_RATE, int(PAUSE_SECONDS * SAMPLING_RATE)
    for built_row in built["spoken"] + built["control"]:
        audio, _ = sf.read(out / "audio_spoken" / f"{built_row['item_id']}.flac", dtype="float32")
        if built_row["speech_path"] is None:  # the spoken unit's neutral row: the clip alone
            assert len(audio) == clip
            continue
        source = built["speech_from"] / built_row["speech_path"]
        speech, _ = sf.read(source if source.exists() else out / built_row["speech_path"])
        assert len(audio) == clip + pause + len(speech)
        after = built_row["speech_position"] == "after"
        part = audio[-len(speech) :] if after else audio[: len(speech)]
        np.testing.assert_allclose(part, speech, atol=2 / 32768)  # PCM_16 both ways
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["finalized"] is True
    assert manifest["jsonl_sha256"] == {
        name: meld.sha256(out / name) for name in ("dev_paired.jsonl", "dev_spoken_control.jsonl")
    }
    load_paired_items(out / "dev_paired.jsonl")
    load_paired_items(out / "dev_spoken_control.jsonl")


def test_check_needs_a_finalized_folder(built):
    with pytest.raises(SystemExit, match="not finalized"):
        meld.check(built["out"])
    assert not (built["out"] / "audio_sha256.json").exists()


def test_check_records_the_audio_then_holds_it(built):
    out = built["out"]
    finalize(built)
    listing, written = meld.check(out)
    assert written and json.loads((out / "audio_sha256.json").read_text()) == listing
    assert set(listing["speech"]) == {job["speech_path"] for job in built["jobs"]}
    composed = {f"audio_spoken/{r['item_id']}.flac" for r in built["spoken"] + built["control"]}
    assert set(listing["audio_spoken"]) == composed and len(composed) == 25
    assert meld.check(out) == (listing, False)  # the same audio: compared, not rewritten
    tone(out / min(composed), 1, 0.75)  # another waveform
    files = len(listing["speech"]) + len(listing["audio_spoken"])
    with pytest.raises(SystemExit, match=f"1 of {files} files differ"):
        meld.check(out)


def test_check_refuses_a_stale_composed_file(built):
    finalize(built)
    tone(built["out"] / "audio_spoken" / "FT4S-SER-meld-999999.flac", 1, 0.5)
    with pytest.raises(SystemExit, match="1 files no row reads"):
        meld.check(built["out"])
