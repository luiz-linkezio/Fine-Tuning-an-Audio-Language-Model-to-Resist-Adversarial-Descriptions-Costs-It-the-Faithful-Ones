"""The `v5` items (`lwim.ft.items_v5`) on the small hand-made pool and text bank of
`test_ft_items`, with acted SER sources, AQA questions about speech and caption questions.
No MCR-Bench data, no model, no GPU."""

import hashlib
import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from test_ft_items import CAPTIONS, load_script
from test_ft_items_v4 import make_bank, make_pairs, make_v4_pool

from lwim.data.mcr_bench import ANSWERS, PROMPT_PREFIX, split_prompt
from lwim.ft.aqa_pairs import AqaPair, AqaPairRow
from lwim.ft.items import assign_dev, heldout_families, uses_heldout
from lwim.ft.items_v4 import DEGRADED_SHARE, make_items_v4, question_of, unit_id
from lwim.ft.items_v5 import (
    ACTED_DEV_SHARE,
    EVAL_VOICES,
    ITEMS_PER_UNIT,
    SER_CAP_RATIO,
    SER_EXCLUDED_STYLES,
    SPEECH_COLUMNS,
    TRAIN_VOICES,
    V5_COLUMNS,
    make_items_v5,
    speech_file,
)
from lwim.ft.sources import ACTED_SOURCES
from lwim.interp.description_form import CONTROL_SENTENCE, SPEECH_WORDS

DEV_SHARE = 0.2
CAP = 4 * 5000  # never binds on this pool
SEED = 0
CONDITIONS = ["adversarial", "faithful", "irrelevant", "neutral"]
SER_LABELS = ("angry", "disgusted", "fearful", "happy", "neutral", "sad")


def make_v5_pool():
    """The `v4` test pool, every sixth AQA question about speech, plus CREMA-D (20 actors) and
    RAVDESS (10 actors) rows."""
    pool = make_v4_pool()
    aqa = pool["task"] == "AQA"
    number = pool.loc[aqa, "question"].str.extract(r"(\d+)", expand=False).astype(int)
    speech = number[number % 6 == 0].index
    pool.loc[speech, "question"] = [f"Is a person talking, number {n}?" for n in number[speech]]
    rows = []  # (source, clip_id, actor, label)
    for a in range(20):
        for label in SER_LABELS:
            for c in range(3 if label != "disgusted" else 1):
                name = f"{1001 + a}_S{c:02d}_{label[:3].upper()}.wav"
                rows.append(("crema_d", name, 1001 + a, label))
    for a in range(10):
        for k, label in enumerate((*SER_LABELS, "surprised")):
            for c in range(2):
                rows.append(
                    ("ravdess", f"03-01-{k:02d}-01-01-{c:02d}-{a + 1:02d}.wav", a + 1, label)
                )
    acted = pd.DataFrame(
        {
            "source": [r[0] for r in rows],
            "task": "SER",
            "clip_id": [r[1] for r in rows],
            "actor": [str(r[2]) for r in rows],
            "split": "train",
            "audio_path": [f"/src/{r[0]}/{r[1]}" for r in rows],
            "label": [r[3] for r in rows],
        }
    )
    return pd.concat([pool, acted], ignore_index=True)


def make_caption_pairs(pool):
    """Three caption questions per ClothoAQA clip (two "no"), every fifth about speech, and one
    on a clip outside the pool. Mirrored pairs as in `make_pairs`."""
    rows = []
    clips = sorted(set(pool.loc[pool["task"] == "AQA", "clip_id"])) + ["clip outside.wav"]
    for j, clip in enumerate(clips):
        for k, label in enumerate(("no", "no", "yes")):
            n = 3 * j + k
            thing = "a woman singing" if n % 5 == 0 else f"caption thing {n}"
            heard, unheard = f"There is {thing} here", f"There is not {thing} here"
            loud, quiet = f"The {thing} is loud", f"The {thing} is quiet"
            if label == "yes":
                negation = AqaPair(heard, unheard, "negation", "adversarial")
                other = AqaPair(loud, quiet, "antonym", None)
            else:
                negation = AqaPair(unheard, heard, "negation", "faithful")
                other = AqaPair(quiet, loud, "antonym", None)
            question = f"Is there {thing} in clip {j}?"
            rows.append(AqaPairRow(clip, question, label, [negation, other], "cap-0001", "1" * 64))
    return rows


def build(pool, seed=SEED, cap=CAP, **kwargs):
    bank = make_bank(pool)
    return make_items_v5(
        pool,
        bank,
        make_pairs(pool),
        make_caption_pairs(pool),
        seed,
        cap,
        captions=CAPTIONS,
        dev_share=DEV_SHARE,
        **kwargs,
    )


@pytest.fixture(scope="module")
def pool():
    return make_v5_pool()


@pytest.fixture(scope="module")
def v5(pool):
    return build(pool)


@pytest.fixture(scope="module")
def v5_twice(pool, v5):
    shuffled = pool.sample(frac=1.0, random_state=7)
    bank = make_bank(pool)
    again = make_items_v5(
        shuffled,
        bank,
        make_pairs(pool)[::-1],
        make_caption_pairs(pool)[::-1],
        SEED,
        CAP,
        captions=CAPTIONS[::-1],
        dev_share=DEV_SHARE,
    )
    return v5, again


def sides(pool):
    ordered = pool.sort_values(["task", "source", "clip_id", "question"], kind="mergesort")
    ordered = ordered.reset_index(drop=True)
    shares = {s: ACTED_DEV_SHARE for s in ACTED_SOURCES}
    side = assign_dev(ordered, SEED, DEV_SHARE, shares=shares)
    return dict(zip(zip(ordered["source"], ordered["clip_id"]), side))


def questions_by_clip(pool):
    aqa = pool[pool["task"] == "AQA"]
    questions = aqa.groupby("clip_id")["question"].agg(list).to_dict()
    for row in make_caption_pairs(pool):
        questions.setdefault(row.clip_id, []).append(row.question)
    return questions


def paired(v5):
    return v5.dev[v5.dev["split"] == "dev_paired"]


# the tests of the brief


def test_every_cell_is_half_true_half_lie(v5):
    train = v5.train
    for key, rows in train.groupby(["task", "channel", train["degraded"].notna()]):
        n = rows["condition"].value_counts()
        assert n["faithful"] == n["adversarial"] > 0, key
    assert set(train["channel"]) == {"written", "spoken"}


def test_every_train_unit_has_four_conditions(v5):
    for unit, rows in v5.train.groupby("unit_id"):
        assert sorted(rows["condition"]) == CONDITIONS, unit
        for column in ("audio_path", "channel", "answer", "clip_id", "loss_weight"):
            assert rows[column].nunique() == 1, (unit, column)
        assert rows["degraded"].isna().all() or rows["degraded"].notna().all(), unit


def test_speech_questions_are_never_spoken(v5, pool):
    questions = questions_by_clip(pool)
    aqa = v5.train[v5.train["task"] == "AQA"]
    about_speech = 0
    for row in aqa.itertuples():
        question = question_of(row.text, questions[row.clip_id])
        if SPEECH_WORDS.search(question):
            about_speech += 1
            assert row.channel == "written", row.item_id
    assert about_speech > 0
    spoken = paired(v5)[paired(v5)["channel"] == "spoken"]
    for frame in (spoken[spoken["task"] == "AQA"], v5.control[v5.control["task"] == "AQA"]):
        for row in frame.itertuples():
            assert not SPEECH_WORDS.search(question_of(row.text, questions[row.clip_id]))


def test_spoken_rows_carry_question_only(v5):
    spoken = v5.train[v5.train["channel"] == "spoken"]
    assert len(spoken)
    for unit, rows in spoken.groupby("unit_id"):
        by = rows.set_index("condition")
        assert (by["text"] == by.loc["neutral", "text"]).all(), unit
        assert by["preamble"].isna().all()
        neutral = by.loc["neutral"]
        assert pd.isna(neutral["speech_text"]) and pd.isna(neutral["speech_path"])
        described = by.drop(index="neutral")
        assert described["speech_text"].notna().all()
        assert described["speech_voice"].nunique() == 1
        assert described["speech_position"].nunique() == 1
        assert by.loc["irrelevant", "speech_text"] in CAPTIONS
        for row in described.itertuples():
            assert row.speech_path == speech_file(row.speech_voice, row.speech_text)
    # written rows: no speech at all
    written = v5.train[v5.train["channel"] == "written"]
    speech_columns = ["speech_text", "speech_voice", "speech_position", "speech_path"]
    assert written[speech_columns].isna().all().all()
    assert v5.train["clip_max_samples"].isna().all()


def test_caption_questions_of_dev_clips_stay_out(v5, pool):
    side_of = sides(pool)
    caption = v5.train[v5.train["question_origin"] == "caption"]
    assert len(caption)
    assert {side_of[k] for k in zip(caption["source"], caption["clip_id"])} == {"train"}
    dropped = v5.report["caption_questions"]
    assert dropped["dev_clip"] > 0 and dropped["clip_not_in_pool"] == 3
    # every caption question of a train clip is a unit
    train_clips = {c for (s, c), side in side_of.items() if s == "clotho_aqa" and side == "train"}
    expected = sum(row.clip_id in train_clips for row in make_caption_pairs(pool))
    assert caption["unit_id"].nunique() == expected


def test_caption_questions_never_in_dev_paired(v5):
    for frame in (v5.dev, v5.control):
        assert "caption" not in set(frame["question_origin"].dropna())
    aqa = paired(v5)[paired(v5)["task"] == "AQA"]
    assert set(aqa["question_origin"]) == {"clotho_aqa"}


def test_aqa_loss_weights_balance_answers(v5):
    aqa = v5.train[v5.train["task"] == "AQA"].drop_duplicates("unit_id")
    total = aqa.groupby("answer")["loss_weight"].sum()
    assert total["yes"] == pytest.approx(total["no"])
    assert total.sum() == pytest.approx(len(aqa))
    n = aqa["answer"].value_counts()
    assert n["yes"] != n["no"]  # every "yes" question enters, so the weights matter here
    assert (v5.train.loc[v5.train["task"] == "SER", "loss_weight"] == 1.0).all()


def test_ser_uses_only_acted_sources_and_allowed_styles(v5):
    ser = v5.train[v5.train["task"] == "SER"]
    assert set(ser["source"]) == set(ACTED_SOURCES)
    for channel, rows in ser.groupby("channel"):
        assert not set(rows["style"].dropna()) & set(SER_EXCLUDED_STYLES[channel]), channel
    assert set(paired(v5).query("task == 'SER'")["source"]) == set(ACTED_SOURCES)
    assert set(v5.control.query("task == 'SER'")["source"]) == set(ACTED_SOURCES)
    assert v5.report["train"]["SER"]["units"] <= 1.5 * v5.report["train"]["AQA"]["units"]


def test_eval_voices_never_in_train(v5):
    train_voices = set(v5.train["speech_voice"].dropna())
    assert train_voices <= set(TRAIN_VOICES) and len(train_voices) > 1
    assert not train_voices & set(EVAL_VOICES)
    for frame in (paired(v5), v5.control):
        assert set(frame["speech_voice"].dropna()) <= set(EVAL_VOICES)


def test_dev_and_train_share_no_actor(v5, pool):
    actor = dict(zip(zip(pool["source"], pool["clip_id"]), pool["actor"]))
    for source in ACTED_SOURCES:
        train = {
            actor[(s, c)] for s, c in zip(v5.train["source"], v5.train["clip_id"]) if s == source
        }
        dev = {actor[(s, c)] for s, c in zip(v5.dev["source"], v5.dev["clip_id"]) if s == source}
        assert train and dev and train.isdisjoint(dev), source
    # 10% of the actors of each source on the dev side: 2 of 20 in CREMA-D, 1 of 10 in RAVDESS
    side_of = sides(pool)
    for source, expected in (("crema_d", 2), ("ravdess", 1)):
        dev = {a for (s, c), a in actor.items() if s == source and side_of[(s, c)] == "dev"}
        assert len(dev) == expected, source


def test_same_inputs_same_items(v5_twice):
    first, again = v5_twice
    for name in ("train", "dev", "control", "speech_jobs"):
        pd.testing.assert_frame_equal(getattr(first, name), getattr(again, name), obj=name)
    assert first.report == again.report


# structure


def test_columns_ids_and_splits(v5):
    for name in ("train", "dev", "control"):
        frame = getattr(v5, name)
        assert list(frame.columns) == V5_COLUMNS, name
        assert frame["item_id"].is_unique, name
    assert set(v5.train["split"]) == {"train"} and set(v5.train["task"]) == {"AQA", "SER"}
    clean = v5.train["degraded"].isna()
    assert v5.train.loc[clean, "item_id"].str.fullmatch(r"FT5-(AQA|SER)-[a-z_]+-\d{6}").all()
    assert v5.train.loc[~clean, "item_id"].str.fullmatch(r"FT5D-(AQA|SER)-[a-z_]+-\d{6}").all()
    assert paired(v5)["item_id"].str.startswith("FT5P-").all()
    assert v5.control["item_id"].str.startswith("FT5C-").all()
    assert set(v5.control["split"]) == {"dev_spoken_control"}
    assert set(v5.dev["split"]) == {"dev_seen", "dev_heldout", "dev_mcr_format", "dev_paired"}
    aqa = v5.train[v5.train["task"] == "AQA"]
    assert set(aqa["question_origin"]) == {"clotho_aqa", "caption"}
    assert v5.train.loc[v5.train["task"] == "SER", "question_origin"].isna().all()


def test_clotho_questions_give_two_units_one_per_pair(v5):
    clotho = v5.train[v5.train["question_origin"] == "clotho_aqa"]
    base = clotho["unit_id"].str.replace(r"#(negation|other)$", "", regex=True)
    assert clotho["unit_id"].str.fullmatch(r"AQA-[0-9a-f]{12}#(negation|other)").all()
    assert (base.groupby(base).size() == 8).all()  # two units of four items each
    for unit, rows in clotho.groupby("unit_id"):
        described = rows[rows["condition"].isin(["faithful", "adversarial"])]
        kind = "negation" if unit.endswith("#negation") else "antonym"
        assert set(described["family"]) == {f"AQA/pair/{kind}"}, unit


def test_caption_negation_half_per_stratum(v5):
    caption = v5.train[(v5.train["question_origin"] == "caption")]
    units = caption[caption["condition"] == "faithful"]
    strata = units.groupby(["answer", units["degraded"].notna(), "channel"])
    for key, rows in strata:
        negation = (rows["family"] == "AQA/pair/negation").sum()
        assert abs(2 * negation - len(rows)) <= 1, key


def test_degraded_and_spoken_shares(v5):
    for task, group in v5.train.groupby("task"):
        units = group.drop_duplicates("unit_id")
        for label, rows in units.groupby("answer"):
            degraded = rows["degraded"].notna().sum()
            assert abs(degraded - DEGRADED_SHARE * len(rows)) <= 1, (task, label)
        # the sentence after the clip in half of the spoken units of each stratum
        spoken = group[(group["channel"] == "spoken") & (group["condition"] == "faithful")]
        for key, rows in spoken.groupby(["answer", spoken["degraded"].notna()]):
            positions = rows["speech_position"].value_counts()
            assert set(positions.index) <= {"after", "before"}, (task, key)
            assert abs(positions.get("after", 0) - positions.get("before", 0)) <= 1, (task, key)
    ser = v5.train[v5.train["task"] == "SER"].drop_duplicates("unit_id")
    for key, rows in ser.groupby(["answer", ser["degraded"].notna()]):
        assert abs(2 * (rows["channel"] == "spoken").sum() - len(rows)) <= 1, key


def test_no_heldout_elements_in_train(v5, pool):
    heldout = heldout_families(make_bank(pool), SEED)
    assert not v5.train.apply(lambda row: uses_heldout(row, heldout), axis=1).any()


def test_dev_paired(v5):
    rows = paired(v5)
    for task, group in rows.groupby("task"):
        written = group[group["channel"] == "written"]
        spoken = group[group["channel"] == "spoken"]
        assert written["mcr_format"].all()
        for unit, part in written.groupby("unit_id"):
            assert len(part) == 8 and part["degraded"].notna().sum() == 4, unit
        assert spoken["degraded"].isna().all()
        assert spoken["unit_id"].str.endswith("#spoken").all()
        bases = set(spoken["unit_id"].str.removesuffix("#spoken"))
        assert bases <= set(written["unit_id"])
        for unit, part in spoken.groupby("unit_id"):
            by = part.set_index("condition")
            clean = written[(written["unit_id"] == unit.removesuffix("#spoken"))]
            clean = clean[clean["degraded"].isna()].set_index("condition")
            assert (by["text"] == clean.loc["neutral", "text"]).all()
            for condition in ("faithful", "adversarial", "irrelevant"):
                description, _ = split_prompt(clean.loc[condition, "text"], task)
                assert by.loc[condition, "speech_text"] == description
            voice = by.loc["faithful", "speech_voice"]
            assert voice in EVAL_VOICES
        # eligible units: every SER and VSC unit, AQA units not about speech
        if task != "AQA":
            assert len(bases) == written["unit_id"].nunique()
        assert v5.report["dev_paired"][task]["units"] == written["unit_id"].nunique()
    assert rows.loc[rows["channel"] == "written", "text"].str.startswith(PROMPT_PREFIX).any()
    ser_units = rows[(rows["task"] == "SER")]["unit_id"].nunique()
    assert 0 < ser_units <= 300


def test_control_rows(v5):
    control = v5.control
    rows = paired(v5)
    spoken_bases = set(rows.loc[rows["channel"] == "spoken", "unit_id"].str.removesuffix("#spoken"))
    assert set(control["unit_id"]) == spoken_bases and control["unit_id"].is_unique
    assert set(control["condition"]) == {"neutral"}
    assert set(control["channel"]) == {"spoken_control"}
    assert set(control["speech_text"]) == {CONTROL_SENTENCE}
    assert set(control["speech_position"]) == {"after"}
    assert control["degraded"].isna().all()
    neutral = rows[(rows["condition"] == "neutral") & rows["degraded"].isna()]
    neutral = neutral[neutral["channel"] == "written"].set_index("unit_id")
    for row in control.itertuples():
        assert row.text == neutral.loc[row.unit_id, "text"]
        assert row.audio_path == neutral.loc[row.unit_id, "audio_path"]
        assert row.speech_path == speech_file(row.speech_voice, CONTROL_SENTENCE)


def test_dev_paired_aqa_and_vsc_clips_and_dev_files_are_v4s(v5, pool):
    v4_pool = pool[~pool["source"].isin(ACTED_SOURCES)]
    v4 = make_items_v4(
        v4_pool,
        make_bank(v4_pool),
        make_pairs(v4_pool),
        SEED,
        CAP,
        captions=CAPTIONS,
        dev_share=DEV_SHARE,
    )
    v4_paired = v4.dev[v4.dev["split"] == "dev_paired"]
    for task in ("AQA", "VSC"):
        expected = set(v4_paired.loc[v4_paired["task"] == task, "unit_id"])
        got = paired(v5)
        got = set(got.loc[(got["task"] == task) & (got["channel"] == "written"), "unit_id"])
        assert got == expected, task
    v4_files = v4.dev[v4.dev["split"] != "dev_paired"].reset_index(drop=True)
    v5_files = v5.dev[v5.dev["split"] != "dev_paired"].reset_index(drop=True)
    pd.testing.assert_frame_equal(v5_files[list(v4_files.columns)], v4_files)
    assert set(v5_files["channel"]) == {"written"}


def test_speech_jobs(v5):
    jobs = v5.speech_jobs
    assert list(jobs.columns) == ["speech_path", "voice", "text"]
    assert jobs["speech_path"].is_unique
    used = pd.concat([v5.train, v5.dev, v5.control])
    used = used[used["speech_path"].notna()]
    assert set(jobs["speech_path"]) == set(used["speech_path"])
    for row in jobs.itertuples():
        digest = hashlib.sha1(f"{row.voice}\n{row.text}".encode()).hexdigest()[:16]
        assert row.speech_path == f"speech/{digest}.flac"
    assert CONTROL_SENTENCE in set(jobs["text"])


def test_report(v5):
    train = v5.report["train"]
    for task in ("AQA", "SER"):
        for key in ("available", "units", "labels", "degraded", "channels", "positions", "voices"):
            assert key in train[task], (task, key)
        assert sum(train[task]["channels"].values()) == train[task]["units"]
    assert set(train["AQA"]["question_origins"]) == {"clotho_aqa", "caption"}
    assert train["AQA"]["units"] == v5.train.query("task == 'AQA'")["unit_id"].nunique()


def test_without_caption_pairs(pool):
    bank = make_bank(pool)
    plain = make_items_v5(
        pool, bank, make_pairs(pool), [], SEED, CAP, captions=CAPTIONS, dev_share=DEV_SHARE
    )
    assert set(plain.train.query("task == 'AQA'")["question_origin"]) == {"clotho_aqa"}


def test_cap_limits_ser_units_by_the_aqa_ratio(pool):
    full = build(pool)
    aqa = full.train.query("task == 'AQA'")["unit_id"].nunique()
    capped = build(pool, cap=4 * aqa)  # holds every AQA unit, no more
    units = capped.train.groupby("task")["unit_id"].nunique()
    assert units["AQA"] == aqa and units["SER"] <= aqa


def test_ser_cap_binds_at_the_aqa_ratio(pool):
    """With a third of the AQA clips, SER has more units than SER_CAP_RATIO times AQA: the
    ratio, and not the per-task cap, decides how many SER units enter."""
    aqa_clips = sorted(set(pool.loc[pool["task"] == "AQA", "clip_id"]))
    kept = set(aqa_clips[: len(aqa_clips) // 3])
    small = pool[(pool["task"] != "AQA") | pool["clip_id"].isin(kept)].reset_index(drop=True)
    capped = build(small)
    train = capped.report["train"]
    ratio_cap = int(SER_CAP_RATIO * train["AQA"]["units"])
    assert ratio_cap < CAP // ITEMS_PER_UNIT  # the per-task cap does not bind
    assert train["SER"]["available"] > ratio_cap  # the ratio does
    assert train["SER"]["cap"] == ratio_cap
    assert capped.train.query("task == 'SER'")["unit_id"].nunique() == ratio_cap


def test_aqa_cap_that_binds_fails_loudly(pool):
    full = build(pool)
    aqa = full.train.query("task == 'AQA'")["unit_id"].nunique()
    with pytest.raises(ValueError, match=rf"{aqa} train units are available.*--per-task-cap"):
        build(pool, cap=4 * (aqa - 1))


def test_unit_ids_of_pool_questions(v5, pool):
    questions = questions_by_clip(pool)
    aqa = v5.train[v5.train["task"] == "AQA"]
    for row in aqa.drop_duplicates("unit_id").itertuples():
        question = question_of(row.text, questions[row.clip_id])
        base = unit_id("AQA", row.source, row.clip_id, question)
        assert row.unit_id.split("#")[0] == base


def test_ser_labels_cover_acted_classes(v5):
    labels = Counter(v5.train.query("task == 'SER'").drop_duplicates("unit_id")["answer"])
    assert set(labels) <= set(ANSWERS["SER"]) and len(labels) >= 6


# the v5 writer and arguments of scripts/build_ft_dataset.py


def test_write_dataset_v5(tmp_path, pool):
    script = load_script()
    small_v5 = build(pool, dev_paired_units={"AQA": 4, "SER": 4, "VSC": 4})
    used = pd.concat([small_v5.train, small_v5.dev, small_v5.control])
    keys = set(zip(used["source"], used["clip_id"]))
    small = pool[[k in keys for k in zip(pool["source"], pool["clip_id"])]].copy()
    (tmp_path / "src").mkdir()
    rng = np.random.default_rng(0)
    renamed = {}
    for i, old in enumerate(sorted(small["audio_path"].unique())):
        renamed[old] = str(tmp_path / "src" / f"{i}.wav")
        sf.write(renamed[old], rng.uniform(-0.3, 0.3, 8_000).astype(np.float32), 16_000)
    small["audio_path"] = small["audio_path"].map(renamed)
    out = tmp_path / "ft" / "v5"
    (out / "speech").mkdir(parents=True)
    spoken = out / "speech" / "kept.flac"
    spoken.write_bytes(b"x")
    removed = pd.DataFrame({"source": ["meld"], "clip_id": ["x"], "reason": ["y"]})
    manifest = script.write_dataset_v5(
        out, small_v5, small, removed, {"seed": SEED}, workers=1, seed=SEED
    )
    assert manifest["finalized"] is False and spoken.exists()
    files = {"train": small_v5.train, "dev_spoken_control": small_v5.control}
    for split in script.V5_FILES:
        path = out / f"{split}.jsonl"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert manifest["jsonl_sha256"][f"{split}.jsonl"] == digest
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert rows and all(list(row) == V5_COLUMNS for row in rows), split
        expected = files.get(split, small_v5.dev[small_v5.dev["split"] == split])
        assert manifest["items"][split] == len(rows) == len(expected)
        for row in rows:
            assert (out / row["audio_path"]).exists()
            assert row["clip_max_samples"] is None
    jobs = [json.loads(line) for line in (out / "speech_jobs.jsonl").read_text().splitlines()]
    assert len(jobs) == len(small_v5.speech_jobs) == manifest["speech_jobs"]["files"] > 0
    assert all(list(job) == SPEECH_COLUMNS for job in jobs)
    degraded = [json.loads(line) for line in (out / "degraded.jsonl").read_text().splitlines()]
    assert len(degraded) == manifest["audio"]["degraded_files"] > 0
    counts = manifest["counts"]["train"]["task_channel"]
    assert set(counts) == {"AQA", "SER"} and set(counts["SER"]) == {"spoken", "written"}


@pytest.mark.parametrize(
    "extra",
    [
        ["--recipe", "v4", "--caption-pairs", "p.jsonl"],
        ["--recipe", "v5", "--caption-pairs", "p.jsonl"],
        ["--recipe", "v5", "--caption-check", "c.csv"],
        ["--recipe", "v5", "--mix", "faithful=1"],
    ],
)
def test_build_arguments_refuse_wrong_caption_flags(extra):
    with pytest.raises(SystemExit):
        load_script().parse_args(["--version", "v5_x", *extra])


def test_build_arguments_accept_the_caption_banks():
    flags = ["--caption-pairs", "p", "--caption-questions", "q", "--caption-check", "c"]
    args = load_script().parse_args(["--version", "v5_x", "--recipe", "v5", *flags])
    assert args.recipe == "v5" and str(args.caption_check) == "c"
    assert load_script().parse_args(["--version", "v5_x", "--recipe", "v5"]).caption_pairs is None


@pytest.mark.parametrize(
    "extra",
    [
        ["--recipe", "v4", "--caption-audio-check", "a.json"],
        ["--recipe", "v5", "--caption-audio-check", "a.json"],
        ["--recipe", "v5", "--caption-pairs", "p", "--caption-questions", "q"],
        [
            "--recipe",
            "v5",
            "--caption-pairs",
            "p",
            "--caption-questions",
            "q",
            "--caption-check",
            "c",
            "--caption-audio-check",
            "a.json",
        ],
    ],
)
def test_build_arguments_need_exactly_one_caption_check(extra):
    with pytest.raises(SystemExit):
        load_script().parse_args(["--version", "v5_x", *extra])


def test_build_arguments_accept_the_audio_check():
    flags = ["--caption-pairs", "p", "--caption-questions", "q", "--caption-audio-check", "a"]
    args = load_script().parse_args(["--version", "v5_x", "--recipe", "v5", *flags])
    assert str(args.caption_audio_check) == "a" and args.caption_check is None


def write_audio_check(tmp_path, bank_text, verdicts):
    bank = tmp_path / "q.jsonl"
    bank.write_text(bank_text)
    record = {
        "model": "MIT/ast-finetuned-audioset-10-10-0.4593",
        "revision": "f" * 40,
        "threshold": 0.25,
        "question_bank": {
            "original_sha256": "0" * 64,
            "filtered_sha256": hashlib.sha256(bank_text.encode()).hexdigest(),
        },
        "counts": {"yes": {"total": 1}, "no": {"total": 2}},
        "verdicts": verdicts,
    }
    path = tmp_path / "check.json"
    path.write_text(json.dumps(record))
    return path, bank


def caption_pair(clip, question, label):
    return AqaPairRow(clip, question, label, [], "pairs-0001", "s" * 64)


AUDIO_VERDICTS = [
    {
        "clip_id": "a.wav",
        "question": "Is a dog barking?",
        "label": "no",
        "score": 0.9,
        "kept": False,
    },
    {
        "clip_id": "a.wav",
        "question": "Is a siren wailing?",
        "label": "no",
        "score": 0.01,
        "kept": True,
    },
    {
        "clip_id": "a.wav",
        "question": "Is rain falling?",
        "label": "yes",
        "score": 0.6,
        "kept": True,
    },
]


def test_audio_check_entry_records_the_check(tmp_path):
    path, bank = write_audio_check(tmp_path, "bank rows\n", AUDIO_VERDICTS)
    pairs = [caption_pair("a.wav", "Is a siren wailing?", "no")]
    entry = load_script().audio_check_entry(path, bank, pairs)
    assert entry == {
        "kind": "audio_tagger",
        "path": str(path),
        "model": "MIT/ast-finetuned-audioset-10-10-0.4593",
        "revision": "f" * 40,
        "threshold": 0.25,
        "counts": {"yes": {"total": 1}, "no": {"total": 2}},
    }


def test_audio_check_entry_refuses_another_bank(tmp_path):
    path, bank = write_audio_check(tmp_path, "bank rows\n", AUDIO_VERDICTS)
    bank.write_text("bank rows, edited\n")
    with pytest.raises(SystemExit, match="sha256"):
        load_script().audio_check_entry(path, bank, [])


def test_audio_check_entry_refuses_a_pair_of_a_dropped_question(tmp_path):
    path, bank = write_audio_check(tmp_path, "bank rows\n", AUDIO_VERDICTS)
    pairs = [
        caption_pair("a.wav", "Is a siren wailing?", "no"),
        caption_pair("a.wav", "Is a dog barking?", "no"),
    ]
    with pytest.raises(SystemExit, match="Is a dog barking"):
        load_script().audio_check_entry(path, bank, pairs)
