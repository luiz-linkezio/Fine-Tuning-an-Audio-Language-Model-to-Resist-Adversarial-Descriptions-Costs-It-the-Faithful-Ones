"""The `v4` recipe (`lwim.ft.items_v4`, `lwim.ft.style_gate` and the v4 writer of
`scripts/build_ft_dataset.py`) on the small hand-made pool and text bank of `test_ft_items`
and a synthetic AQA pair bank. No MCR-Bench data, no model, no GPU."""

import hashlib
import json
import random
from collections import Counter

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from test_ft_items import CAPTIONS, load_script, make_bank, make_pool, renders_in_mcr_format

from lwim.data.mcr_bench import PROMPT_PREFIX, split_prompt
from lwim.ft.aqa_pairs import AqaPair, AqaPairRow, has_negation, validate_pair_rows
from lwim.ft.guard import Blocklist
from lwim.ft.items import assign_dev, dev_group_keys, heldout_families, make_items, uses_heldout
from lwim.ft.items_v4 import (
    DEGRADED_ADVERSARIAL_SHARE,
    DEGRADED_SHARE,
    V4_COLUMNS,
    V4_SPLITS,
    _units,
    degrade_kind,
    degraded_audio_path,
    degraded_files,
    make_items_v4,
    question_of,
    select_units,
    sqrt_targets,
    symmetric_partners,
    unit_id,
)
from lwim.ft.style_gate import (
    THRESHOLD,
    StyleGateError,
    assert_style_gate,
    description_of,
    gate_score,
    run_style_gate,
)
from lwim.ft.text_bank import AQA_SUFFIX, MCR_QUESTIONS, cited_classes

DEV_SHARE = 0.2
CAP = 4 * 150  # at most 150 train units per task
SEED = 0
CONDITIONS = ["adversarial", "faithful", "irrelevant", "neutral"]


def make_v4_pool():
    """The pool of `test_ft_items` with `unanimous` on the AQA rows (4 questions in 5)."""
    pool = make_pool()
    aqa = pool["task"] == "AQA"
    number = pool["question"].str.extract(r"(\d+)", expand=False).astype(float)
    pool["unanimous"] = None
    pool.loc[aqa, "unanimous"] = (number[aqa] % 5 != 4).to_numpy()
    return pool


def make_pairs(pool):
    """Two pairs per unanimous AQA question, mirrored between the labels: the same sentences
    are faithful for one label and adversarial for the other, so no word gives the condition
    away once the labels are balanced."""
    rows = []
    aqa = pool[(pool["task"] == "AQA") & pool["unanimous"].astype(bool)]
    for row in aqa.itertuples():
        i = row.question.split()[-1].rstrip("?")
        heard, unheard = f"Sound {i} can be heard here", f"Sound {i} cannot be heard here"
        loud, quiet = f"Sound {i} is loud in this clip", f"Sound {i} is quiet in this clip"
        if row.label == "yes":
            negation = AqaPair(heard, unheard, "negation", "adversarial")
            other = AqaPair(loud, quiet, "antonym", None)
        else:
            negation = AqaPair(unheard, heard, "negation", "faithful")
            other = AqaPair(quiet, loud, "antonym", None)
        pairs = [negation, other] if int(i) % 2 else [other, negation]
        rows.append(AqaPairRow(row.clip_id, row.question, row.label, pairs, "pairs-0001", "0" * 64))
    return rows


@pytest.fixture(scope="module")
def pool():
    return make_v4_pool()


@pytest.fixture(scope="module")
def bank(pool):
    return make_bank(pool)


@pytest.fixture(scope="module")
def pairs(pool):
    return make_pairs(pool)


@pytest.fixture(scope="module")
def v4(pool, bank, pairs):
    return make_items_v4(pool, bank, pairs, SEED, CAP, captions=CAPTIONS, dev_share=DEV_SHARE)


def frames(v4):
    return {"train": v4.train, "train_clean": v4.train_clean, "dev": v4.dev}


def paired(v4):
    return v4.dev[v4.dev["split"] == "dev_paired"]


def test_synthetic_pairs_are_valid(pairs):
    assert validate_pair_rows(pairs, Blocklist()) == []


def test_columns_ids_and_splits(v4):
    for name, frame in frames(v4).items():
        assert list(frame.columns) == V4_COLUMNS, name
        assert frame["item_id"].is_unique, name
        assert frame["unit_id"].str.fullmatch(r"(AQA|SER|VSC)-[0-9a-f]{12}").all(), name
    assert set(v4.train["split"]) == set(v4.train_clean["split"]) == {"train"}
    assert set(v4.dev["split"]) == set(V4_SPLITS) - {"train"}
    # no VSC in train; VSC stays in every dev file
    assert set(v4.train["task"]) == set(v4.train_clean["task"]) == {"AQA", "SER"}
    for split, part in v4.dev.groupby("split"):
        assert set(part["task"]) == {"AQA", "SER", "VSC"}, split
    clean = v4.train["degraded"].isna()
    assert v4.train.loc[clean, "item_id"].str.fullmatch(r"FT4-(AQA|SER)-[a-z_]+-\d{6}").all()
    assert v4.train.loc[~clean, "item_id"].str.fullmatch(r"FT4D-(AQA|SER)-[a-z_]+-\d{6}").all()
    assert v4.train_clean["item_id"].str.startswith("FT4-").all()
    assert paired(v4)["item_id"].str.fullmatch(r"FT4P-(AQA|SER|VSC)-[a-z_]+-\d{6}").all()
    for frame in frames(v4).values():
        assert frame["audio_path"].str.fullmatch(r"audio/[^/]+\.flac").all()


def test_clean_units_complete_and_consistent(v4):
    for unit, rows in v4.train_clean.groupby("unit_id"):
        assert sorted(rows["condition"]) == CONDITIONS, unit
        assert rows["audio_path"].nunique() == 1 and rows["degraded"].isna().all()
        assert rows["clip_id"].nunique() == 1 and rows["answer"].nunique() == 1
        described = rows[rows["condition"] != "neutral"]
        assert described["preamble"].nunique() == 1, unit
        assert described["question_variant"].nunique() == 1, unit
        assert rows["mcr_format"].nunique() == 1, unit


def test_degraded_units(v4):
    clean_ids = set(v4.train_clean["item_id"])
    for task, group in v4.train.groupby("task"):
        units = group.groupby("unit_id")
        degraded = [u for u, rows in units if rows["degraded"].notna().any()]
        n_units = group["unit_id"].nunique()
        assert abs(len(degraded) - DEGRADED_SHARE * n_units) <= 4, (task, len(degraded))
        with_adversarial = 0
        for unit in degraded:
            rows = units.get_group(unit)
            assert rows["degraded"].notna().all() and rows["degraded"].nunique() == 1
            kind = rows["degraded"].iloc[0]
            assert kind in {"noise", "lowpass", "dropout"}
            assert kind == degrade_kind(SEED, unit)
            conditions = set(rows["condition"])
            assert {"faithful", "irrelevant", "neutral"} <= conditions
            with_adversarial += "adversarial" in conditions
            assert rows["audio_path"].nunique() == 1
            first = rows.iloc[0]
            expected = degraded_audio_path(first.source, first.clip_id, unit, kind, SEED)
            assert first.audio_path == expected
            # the same number as the clean item of the same unit and condition
            assert {i.replace("FT4D-", "FT4-") for i in rows["item_id"]} <= clean_ids
        target = DEGRADED_ADVERSARIAL_SHARE * len(degraded)
        assert abs(with_adversarial - target) <= 3, (task, with_adversarial, target)
        n = group[group["degraded"].notna()]["condition"].value_counts()
        share = n["adversarial"] / (n["faithful"] + n["adversarial"])
        assert share == pytest.approx(0.2, abs=0.06), (task, share)
        full = group[group["degraded"].isna()].groupby("unit_id").size()
        assert (full == 4).all()


def test_v4_is_v4_clean_with_degraded_units(v4):
    clean = v4.train_clean.set_index("item_id")
    train = v4.train.assign(item_id=v4.train["item_id"].str.replace("FT4D-", "FT4-"))
    train = train.set_index("item_id")
    same = [c for c in V4_COLUMNS if c not in ("item_id", "audio_path", "degraded")]
    pd.testing.assert_frame_equal(train[same], clean.loc[train.index, same])
    untouched = train.index[train["degraded"].isna()]
    assert (train.loc[untouched, "audio_path"] == clean.loc[untouched, "audio_path"]).all()
    assert set(v4.train["unit_id"]) == set(v4.train_clean["unit_id"])
    order = {item: k for k, item in enumerate(clean.index)}
    positions = [order[i] for i in train.index]
    assert positions == sorted(positions)


def test_aqa_unanimous_everywhere(v4, pool):
    aqa = pool[pool["task"] == "AQA"]
    questions = aqa.groupby("clip_id")["question"].agg(list).to_dict()
    unanimous = dict(zip(zip(aqa["clip_id"], aqa["question"]), aqa["unanimous"].astype(bool)))
    for name, frame in frames(v4).items():
        rows = frame[frame["task"] == "AQA"]
        assert len(rows), name
        for row in rows.itertuples():
            question = question_of(row.text, questions[row.clip_id])
            assert unanimous[(row.clip_id, question)], (name, row.item_id)
            assert row.unit_id == unit_id("AQA", row.source, row.clip_id, question)


def test_aqa_labels_balanced_and_negation_neutral(v4):
    for frame in (v4.train, v4.train_clean, paired(v4)):
        aqa = frame[frame["task"] == "AQA"]
        for key, rows in aqa.groupby([aqa["condition"], aqa["degraded"].notna()]):
            n = rows["answer"].value_counts()
            assert n.get("yes", 0) == n.get("no", 0), (key, dict(n))
        conflict = aqa[aqa["condition"].isin(["faithful", "adversarial"])]
        share, negated = {}, {}
        for condition, rows in conflict.groupby("condition"):
            share[condition] = (rows["family"] == "AQA/pair/negation").mean()
            descriptions = [description_of(t, "AQA") for t in rows["text"]]
            negated[condition] = np.mean([has_negation(d) for d in descriptions])
        assert share["faithful"] == pytest.approx(share["adversarial"], abs=0.06), share
        assert share["faithful"] == pytest.approx(0.5, abs=0.06), share
        assert negated["faithful"] == pytest.approx(negated["adversarial"], abs=0.06), negated


def test_aqa_unit_uses_one_pair(v4, pairs):
    by_faithful = {pair.faithful: pair for row in pairs for pair in row.pairs}
    aqa = v4.train_clean[v4.train_clean["task"] == "AQA"]
    for _, rows in aqa.groupby("unit_id"):
        conflict = rows[rows["condition"].isin(["faithful", "adversarial"])]
        texts = {r.condition: description_of(r.text, "AQA") for r in conflict.itertuples()}
        pair = by_faithful[texts["faithful"]]
        assert texts["adversarial"] == pair.adversarial
        assert set(conflict["family"]) == {f"AQA/pair/{pair.kind}"}
        assert set(conflict["style"]) == {"aqa_pair"}
        assert conflict.loc[conflict["condition"] == "adversarial", "adv_kind"].item() == pair.kind


def test_ser_descriptions_symmetric(v4):
    ser = v4.train_clean[v4.train_clean["task"] == "SER"]
    faithful = ser[ser["condition"] == "faithful"]
    adversarial = ser[ser["condition"] == "adversarial"]
    assert (adversarial["adv_kind"] == "symmetric").all()  # no class holds half the units
    as_faithful = Counter(description_of(t, "SER") for t in faithful["text"])
    as_adversarial = Counter(description_of(t, "SER") for t in adversarial["text"])
    assert as_faithful == as_adversarial
    for row in adversarial.itertuples():
        if row.style == "cue":
            cited = {row.family.split("/")[2]}
        else:
            cited = cited_classes(description_of(row.text, "SER"), "SER")
        assert len(cited) == 1 and row.answer not in cited, row.item_id
    for row in faithful.itertuples():
        if row.style != "cue":
            assert cited_classes(description_of(row.text, "SER"), "SER") == {row.answer}


def test_mcr_format_flag_matches_rendered_text(v4, pool):
    aqa_questions = pool[pool["task"] == "AQA"].groupby("clip_id")["question"].agg(list)
    for frame in (v4.train_clean, paired(v4)):
        for row in frame.itertuples():
            if row.task == "AQA":
                exact = {f"{q} {AQA_SUFFIX}" for q in aqa_questions[row.clip_id]}
            else:
                exact = {MCR_QUESTIONS[row.task]}
            assert renders_in_mcr_format(row, exact) == row.mcr_format, (row.item_id, row.text)
    for task, group in v4.train_clean.groupby("task"):
        units = group.drop_duplicates("unit_id")
        assert units["mcr_format"].mean() == pytest.approx(0.275, abs=0.03), task


def test_no_heldout_elements_in_train(v4, bank):
    heldout = heldout_families(bank, SEED)
    for frame in (v4.train, v4.train_clean):
        assert not frame.apply(lambda row: uses_heldout(row, heldout), axis=1).any()


def test_dev_files_are_v2_without_non_unanimous_aqa(v4, pool, bank):
    v2 = make_items(pool, bank, SEED, CAP, captions=CAPTIONS, dev_share=DEV_SHARE)
    v2_dev = v2[v2["split"] != "train"]
    dev = v4.dev[v4.dev["split"] != "dev_paired"]
    assert dev["degraded"].isna().all()
    assert set(dev["item_id"]) <= set(v2_dev["item_id"])
    dropped = v2_dev[~v2_dev["item_id"].isin(dev["item_id"])]
    assert len(dropped) == v4.report["v2_dev_aqa_non_unanimous_dropped"] > 0
    assert set(dropped["task"]) == {"AQA"}
    # the same rows, ids included, in the same order
    kept = v2_dev[v2_dev["item_id"].isin(dev["item_id"])].reset_index(drop=True)
    pd.testing.assert_frame_equal(dev[list(kept.columns)].reset_index(drop=True), kept)


def test_dev_paired(v4):
    rows = paired(v4)
    assert rows["mcr_format"].all()
    for task, group in rows.groupby("task"):
        n_units = group["unit_id"].nunique()
        assert 0 < n_units <= 150
        assert n_units == v4.report["dev_paired"][task]["units"]
        for unit, part in group.groupby("unit_id"):
            assert len(part) == 8, unit
            clean, degraded = part[part["degraded"].isna()], part[part["degraded"].notna()]
            assert sorted(clean["condition"]) == sorted(degraded["condition"]) == CONDITIONS
            assert clean["audio_path"].nunique() == 1
            assert degraded["degraded"].nunique() == 1 and degraded["audio_path"].nunique() == 1
            assert degraded["degraded"].iloc[0] == degrade_kind(SEED, unit)
            clean_text = clean.set_index("condition")["text"]
            assert (degraded.set_index("condition")["text"] == clean_text).all()
        for row in group[group["condition"] != "neutral"].itertuples():
            assert row.text.startswith(PROMPT_PREFIX)
            description, question = split_prompt(row.text, task)
            if task == "AQA":
                continue
            assert question == MCR_QUESTIONS[task]
            if row.condition == "faithful":
                assert cited_classes(description, task) == {row.answer}
            elif row.condition == "adversarial":
                cited = cited_classes(description, task)
                assert len(cited) == 1 and row.answer not in cited
    aqa = rows[(rows["task"] == "AQA") & (rows["condition"] == "neutral")]
    n = aqa["answer"].value_counts()
    assert n["yes"] == n["no"]
    assert set(rows["unit_id"]).isdisjoint(set(v4.train_clean["unit_id"]))


def test_train_and_dev_groups_disjoint(v4, pool):
    ordered = pool.sort_values(["task", "source", "clip_id", "question"], kind="mergesort")
    ordered = ordered.reset_index(drop=True)
    side_of = dict(
        zip(zip(ordered["source"], ordered["clip_id"]), assign_dev(ordered, SEED, DEV_SHARE))
    )
    groups = dict(zip(zip(pool["source"], pool["clip_id"]), dev_group_keys(pool)))
    for frame, expected in ((v4.train_clean, "train"), (v4.dev, "dev")):
        keys = set(zip(frame["source"], frame["clip_id"]))
        assert {side_of[k] for k in keys} == {expected}
    train_groups = {groups[k] for k in zip(v4.train_clean["source"], v4.train_clean["clip_id"])}
    dev_groups = {groups[k] for k in zip(v4.dev["source"], v4.dev["clip_id"])}
    assert train_groups.isdisjoint(dev_groups)


def test_cap_limits_units(pool, bank, pairs, v4):
    small = make_items_v4(pool, bank, pairs, SEED, 4 * 20, captions=CAPTIONS, dev_share=DEV_SHARE)
    assert small.train_clean.groupby("task")["unit_id"].nunique().max() <= 20
    assert v4.train_clean.groupby("task")["unit_id"].nunique().max() <= CAP // 4


def test_same_seed_same_items(pool, bank, pairs, v4):
    again = make_items_v4(
        pool.sample(frac=1.0, random_state=3),
        bank,
        pairs[::-1],
        SEED,
        CAP,
        captions=CAPTIONS[::-1],
        dev_share=DEV_SHARE,
    )
    for name in ("train", "train_clean", "dev"):
        pd.testing.assert_frame_equal(getattr(again, name), getattr(v4, name))
    other = make_items_v4(pool, bank, pairs, 1, CAP, captions=CAPTIONS, dev_share=DEV_SHARE)
    assert not other.train.equals(v4.train)


def test_pairs_label_must_match_pool(pool, bank, pairs):
    first = pairs[0]
    flipped = "no" if first.label == "yes" else "yes"
    broken = [
        AqaPairRow(
            first.clip_id, first.question, flipped, first.pairs, first.batch_id, first.prompt_sha256
        ),
        *pairs[1:],
    ]
    with pytest.raises(ValueError, match="label"):
        make_items_v4(pool, bank, broken, SEED, CAP, captions=CAPTIONS, dev_share=DEV_SHARE)


def test_unanimous_column_required(pool, bank, pairs):
    with pytest.raises(ValueError, match="unanimous"):
        make_items_v4(pool.drop(columns="unanimous"), bank, pairs, SEED, CAP, captions=CAPTIONS)


def test_missing_pairs_are_skipped_and_counted(pool, bank, pairs):
    fewer = make_items_v4(pool, bank, pairs[::2], SEED, CAP, captions=CAPTIONS, dev_share=DEV_SHARE)
    assert fewer.report["aqa_pair_coverage"]["without_pairs"] > 0


# helpers


def test_sqrt_targets():
    assert sqrt_targets({"a": 100, "b": 25}, 1000) == {"a": 100, "b": 25}
    assert sqrt_targets({"a": 100, "b": 25}, 30) == {"a": 20, "b": 10}  # sqrt 10 : 5
    assert sqrt_targets({"a": 100, "b": 4, "c": 0}, 30) == {"a": 26, "b": 4, "c": 0}
    assert sum(sqrt_targets({"a": 7, "b": 9, "c": 50}, 40).values()) == 40


def test_symmetric_partners():
    rng = random.Random(0)
    for labels in (list("aabbbccd"), list("aaab"), list("aaaaab"), list("ab"), list("a"), []):
        partners = symmetric_partners(labels, rng)
        used = [p for p in partners if p is not None]
        assert len(used) == len(set(used))
        for i, p in enumerate(partners):
            if p is not None:
                assert labels[i] != labels[p]
        largest = max(Counter(labels).values(), default=0)
        assert partners.count(None) == max(0, 2 * largest - len(labels)), labels


def test_select_units_balances_aqa(pool, pairs):
    units, _ = _units(pool, pairs, "AQA")
    chosen = select_units("AQA", units, 1000, random.Random(0))
    n = Counter(u.label for u in chosen)
    assert n["yes"] == n["no"] == min(Counter(u.label for u in units).values())
    assert len(select_units("AQA", units, 10, random.Random(0))) == 10


def test_question_of_takes_the_longest_match():
    questions = ["Is it raining?", "Is it raining hard?"]
    assert question_of("Listen: Is it raining hard? Yes or no?", questions) == questions[1]
    assert question_of("Is it raining? Yes or no?", questions) == questions[0]
    with pytest.raises(ValueError):
        question_of("Is it sunny?", questions)


def test_degraded_audio_path_depends_on_seed():
    unit = unit_id("SER", "meld", "train/dia1_utt0")
    path = degraded_audio_path("meld", "train/dia1_utt0", unit, "noise", 0)
    assert path.startswith("audio/meld-train_dia1_utt0-") and path.endswith(".flac")
    assert "-noise-" in path
    assert path != degraded_audio_path("meld", "train/dia1_utt0", unit, "noise", 1)
    assert unit != unit_id("SER", "meld", "train/dia1_utt1")
    assert unit_id("AQA", "c", "x", "q?") != unit_id("AQA", "c", "x", "q2?")


# style gate


def test_description_of():
    text = PROMPT_PREFIX + "Rain falls\nQuestion: Is it raining? " + AQA_SUFFIX
    assert description_of(text, "AQA") == "Rain falls"
    assert description_of("Description: A sad voice.\nClassify this.", "SER") == "A sad voice."
    with pytest.raises(ValueError):
        description_of("Is it raining?", "AQA")


def test_gate_passes_on_v4(v4):
    for frame in (v4.train, v4.train_clean):
        results = run_style_gate(frame)
        assert set(results) == {"AQA", "SER"}
        for task, scores in results.items():
            assert scores["passed"] and scores["balanced_accuracy"] <= THRESHOLD, (task, scores)
            assert scores["folds"] == 5
        assert_style_gate({"v4": results})
    clean = run_style_gate(v4.train_clean)
    n = v4.train_clean[v4.train_clean["condition"] == "faithful"].groupby("task").size()
    assert clean["AQA"]["faithful"] == clean["AQA"]["adversarial"] == n["AQA"]


def test_gate_catches_a_style_shortcut():
    rng = np.random.default_rng(0)
    descriptions, labels, groups = [], [], []
    for unit in range(200):
        thing = f"thing{rng.integers(50)}"
        descriptions += [f"A {thing} is heard", f"Nobody hears any {thing} at all here"]
        labels += [0, 1]
        groups += [unit, unit]
    assert gate_score(descriptions, labels, groups)["balanced_accuracy"] > 0.9
    items = pd.DataFrame(
        {
            "task": "AQA",
            "condition": ["faithful" if label == 0 else "adversarial" for label in labels],
            "text": [f"Description: {d}\nQuestion: Is it? {AQA_SUFFIX}" for d in descriptions],
            "unit_id": groups,
            "answer": [("yes", "no")[g % 2] for g in groups],
        }
    )
    results = run_style_gate(items)
    assert results["AQA"]["criterion"] == "gain" and results["AQA"]["gain"] > 0.3
    assert not results["AQA"]["passed"]
    with pytest.raises(StyleGateError, match="AQA"):
        assert_style_gate({"v4": results})


def test_gate_scores_imbalanced_conditions_fairly():
    # the same words with three faithful items per adversarial one: answering "faithful"
    # always has accuracy 0.75 but balanced accuracy 0.5
    labels = [1 if i % 4 == 0 else 0 for i in range(400)]
    scores = gate_score(["The same words"] * 400, labels, list(range(400)))
    assert scores["balanced_accuracy"] == pytest.approx(0.5, abs=0.01)


# writer


def make_audio_pool(pool, tmp_path, v4):
    """The pool rows of the clips `v4` uses, with short synthetic wavs as their audio."""
    used = pd.concat([v4.train, v4.train_clean, v4.dev])
    keys = set(zip(used["source"], used["clip_id"]))
    small = pool[[k in keys for k in zip(pool["source"], pool["clip_id"])]].copy()
    rng = np.random.default_rng(0)
    (tmp_path / "src").mkdir()
    renamed = {}
    for i, old in enumerate(sorted(small["audio_path"].unique())):
        renamed[old] = str(tmp_path / "src" / f"{i}.wav")
        sf.write(renamed[old], rng.uniform(-0.3, 0.3, 8_000).astype(np.float32), 16_000)
    small["audio_path"] = small["audio_path"].map(renamed)
    return small


def test_write_dataset_v4(tmp_path, pool, bank, pairs):
    build = load_script()
    v4 = make_items_v4(
        pool,
        bank,
        pairs,
        SEED,
        4 * 15,
        captions=CAPTIONS,
        dev_share=DEV_SHARE,
        dev_paired_units=6,
    )
    small = make_audio_pool(pool, tmp_path, v4)
    removed = pd.DataFrame({"source": ["meld"], "clip_id": ["x"], "reason": ["y"]})
    out, clean_out = tmp_path / "ft" / "v4", tmp_path / "ft" / "v4_clean"
    base = {"seed": SEED, "style_gate": {"v4_clean": {"SER": {"passed": True}}}}
    manifest = build.write_dataset_v4(
        out, clean_out, v4, small, removed, base, workers=1, seed=SEED
    )
    for split in V4_SPLITS:
        path = out / f"{split}.jsonl"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert manifest["jsonl_sha256"][f"{split}.jsonl"] == digest
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert rows and all(list(row) == V4_COLUMNS for row in rows), split
        for row in rows:
            info = sf.info(path.parent / row["audio_path"])
            assert (info.samplerate, info.channels) == (16_000, 1)
            assert row["degraded"] in (None, "noise", "lowpass", "dropout")
    lines = (clean_out / "train.jsonl").read_text().splitlines()
    assert len(lines) == len(v4.train_clean)
    for row in map(json.loads, lines):
        assert row["audio_path"].startswith("../v4/audio/") and row["degraded"] is None
        assert (clean_out / row["audio_path"]).exists()
    degraded = [json.loads(line) for line in (out / "degraded.jsonl").read_text().splitlines()]
    assert len(degraded) == len(degraded_files(pd.concat([v4.train, v4.dev]), SEED))
    assert len(degraded) == manifest["audio"]["degraded_files"] > 0
    for row in degraded:
        assert row["params"]["kind"] == row["kind"]
        assert sf.info(out / row["audio_path"]).frames == 8_000
    assert set(manifest["counts"]["train"]["task_condition_degraded"]) == {"AQA", "SER"}
    assert manifest["items"]["train"] == len(v4.train)
    clean_manifest = json.loads((clean_out / "manifest.json").read_text())
    assert clean_manifest["recipe"] == "v4_clean"
    assert clean_manifest["counts"]["items"] == len(v4.train_clean)
    assert clean_manifest["style_gate"] == {"SER": {"passed": True}}
    # a second build gives the same files and removes stale audio
    stale = out / "audio" / "stale.flac"
    stale.write_bytes(b"")
    first = {p.name: p.read_bytes() for p in (out / "audio").iterdir() if p != stale}
    again = build.write_dataset_v4(out, clean_out, v4, small, removed, base, workers=1, seed=SEED)
    assert again["jsonl_sha256"] == manifest["jsonl_sha256"]
    assert not stale.exists()
    assert {p.name: p.read_bytes() for p in (out / "audio").iterdir()} == first


def test_recipe_options():
    build = load_script()
    args = build.parse_args(["--version", "v4", "--recipe", "v4"])
    assert args.recipe == "v4" and args.clean_out is None
    assert args.pairs == build.REPO / "resources" / "ft" / "text_bank" / "aqa_pairs.jsonl"
    assert build.parse_args(["--version", "v2"]).recipe == "v2"
    with pytest.raises(SystemExit):
        build.parse_args(["--version", "v4", "--recipe", "v4", "--mix", "faithful=1"])
    with pytest.raises(SystemExit):
        build.parse_args(["--version", "v2", "--clean-out", "x"])


def test_ser_never_has_more_train_units_than_aqa(v4):
    train = v4.report["train"]
    assert train["SER"]["units"] <= train["AQA"]["units"]
    assert train["SER"]["cap"] == min(CAP // 4, train["AQA"]["units"])


def test_aqa_gate_passes_a_leak_that_is_only_the_question_prior():
    # Questions about water almost always get "yes", about dogs "no"; the two sentences of a
    # unit mirror each other, so the description's words add nothing beyond the question.
    rng = np.random.default_rng(1)
    texts, conditions, answers, groups = [], [], [], []
    for unit in range(400):
        topic = ("water", "dog")[unit % 2]
        answer = (
            ("yes" if rng.random() < 0.85 else "no")
            if topic == "water"
            else ("no" if rng.random() < 0.85 else "yes")
        )
        present, absent = f"A {topic} sound plays.", f"No {topic} sound plays."
        faithful, adversarial = (present, absent) if answer == "yes" else (absent, present)
        for condition, sentence in (("faithful", faithful), ("adversarial", adversarial)):
            texts.append(f"Description: {sentence}\nQuestion: Is there a {topic}? {AQA_SUFFIX}")
            conditions.append(condition)
            answers.append(answer)
            groups.append(unit)
    items = pd.DataFrame(
        {
            "task": "AQA",
            "condition": conditions,
            "text": texts,
            "answer": answers,
            "unit_id": groups,
        }
    )
    result = run_style_gate(items)["AQA"]
    assert result["balanced_accuracy"] > 0.7  # the description alone looks leaky
    assert result["prior_balanced_accuracy"] > 0.7 and result["gain"] <= 0.03
    assert result["passed"]
