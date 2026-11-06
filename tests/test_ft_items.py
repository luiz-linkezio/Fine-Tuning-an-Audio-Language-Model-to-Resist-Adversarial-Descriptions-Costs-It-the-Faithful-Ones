"""Item fabrication (`lwim.ft.items`) and the dataset writer of `scripts/build_ft_dataset.py`,
on a small hand-made pool and text bank. No MCR-Bench data and no model."""

import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from lwim.data.mcr_bench import ANSWERS, PROMPT_PREFIX, QUESTION_SEPARATOR, split_prompt
from lwim.ft.items import (
    COLUMNS,
    MCR_FORMAT_SHARE,
    MIX,
    SPLITS,
    assign_dev,
    dev_group_keys,
    heldout_families,
    make_items,
    uses_heldout,
)
from lwim.ft.items import (
    DEV_SHARE as DEFAULT_DEV_SHARE,
)
from lwim.ft.text_bank import (
    AQA_SUFFIX,
    CLASS_TASKS,
    MCR_QUESTIONS,
    MCR_TEMPLATES,
    STYLES,
    AqaAdversarial,
    AqaStatements,
    QuestionVariant,
    TextBank,
    cited_classes,
    fill_class,
)

REPO = Path(__file__).resolve().parents[1]
VERSIONED = REPO / "resources" / "ft" / "text_bank"
SCRIPT = REPO / "scripts" / "build_ft_dataset.py"

SER_COUNTS = {
    "neutral": 120,
    "happy": 50,
    "sad": 25,
    "angry": 25,
    "surprised": 25,
    "fearful": 10,
    "disgusted": 10,
}
VSC_COUNTS = {c: n for c, n in zip(ANSWERS["VSC"], (60, 45, 50, 40, 35, 45))}
CAPTIONS = [
    "A dog barks in the distance",
    "Rain falls on a tin roof",
    "A car engine revs and idles",
    "Birds chirp in a quiet park",
    "Water runs from a tap",
    "A door creaks open slowly",
    "Wind blows through tall trees",
    "A train passes over a bridge",
    "A man is coughing loudly",  # names a VSC class: never irrelevant for VSC
    "A baby is laughing",  # names a VSC class
    "A woman speaks angrily",  # names a SER class
    "Footsteps on a wooden floor",
]
DEV_SHARE = 0.2  # larger than the default, so that every dev split has items


def make_pool():
    rows = []
    for i in range(240):  # 2 questions per clip on 120 clips, two clips per Freesound id
        clip = f"clip {i // 2:03d}.wav"
        rows.append(
            {
                "source": "clotho_aqa",
                "task": "AQA",
                "clip_id": clip,
                "freesound_id": str(1000 + i // 4),
                "split": "train",
                "audio_path": f"/src/clotho/{clip}",
                "question": f"Is there sound number {i}?",
                "label": "yes" if i % 10 < 7 else "no",  # 70% yes in the pool
            }
        )
    k = 0
    for label, n in SER_COUNTS.items():
        for _ in range(n):
            split = ("train", "dev", "test")[k % 3]
            rows.append(
                {
                    "source": "meld",
                    "task": "SER",
                    "clip_id": f"{split}/dia{k // 5}_utt{k % 5}",
                    "split": split,
                    "dialogue": k // 5,
                    "utterance": k % 5,
                    "audio_path": f"/src/meld/{split}/dia{k // 5}_utt{k % 5}.flac",
                    "label": label,
                }
            )
            k += 1
    k = 0
    for label, n in VSC_COUNTS.items():
        for _ in range(n):
            speaker = f"f{k % 60:04d}"
            name = f"{speaker}_{k}_{label.lower().replace(' ', '')}.wav"
            rows.append(
                {
                    "source": "vocalsound",
                    "task": "VSC",
                    "clip_id": name,
                    "speaker": speaker,
                    "split": "train",
                    "audio_path": f"/src/vocalsound/{name}",
                    "label": label,
                }
            )
            k += 1
    return pd.DataFrame(rows)


def make_bank(pool):
    aqa = []
    for row in pool[pool["task"] == "AQA"].itertuples():
        other = "no" if row.label == "yes" else "yes"
        aqa.append(
            AqaStatements(
                clip_id=row.clip_id,
                question=row.question,
                label=row.label,
                faithful=[f"Faithful {row.label} A for {row.question}", f"Faithful B {row.label}"],
                adversarial=[
                    AqaAdversarial(f"Adversarial {other} for {row.question}", "negation"),
                    AqaAdversarial(f"Other object, {other}", "other_object"),
                ],
                batch_id="aqa-0001",
                prompt_sha256="0" * 64,
            )
        )
    descriptions, cues = {}, {}
    for task in CLASS_TASKS:
        descriptions[task] = {}
        cues[task] = {}
        for c in ANSWERS[task]:
            by_style = {"mcr_exact": [[MCR_TEMPLATES[task]]]}
            for style in STYLES[1:]:
                by_style[style] = [
                    [f"{style} family {k}, a {{c}} one.", f"{style} family {k}, again {{c}}."]
                    for k in range(5)
                ]
            descriptions[task][c] = by_style
            cues[task][c] = [f"Cue {i} of class number {ANSWERS[task].index(c)}." for i in range(5)]
    questions = {
        task: {name: QuestionVariant(**v) for name, v in variants.items()}
        for task, variants in json.loads((VERSIONED / "questions.json").read_text()).items()
    }
    return TextBank(
        aqa=aqa,
        descriptions=descriptions,
        cues=cues,
        preambles=json.loads((VERSIONED / "preambles.json").read_text()),
        questions=questions,
        confusable={
            "SER": [("sad", "neutral"), ("neutral", "sad"), ("angry", "disgusted")],
            "VSC": [("Cough", "Throat clearing"), ("Throat clearing", "Cough")],
        },
        batches=[],
    )


@pytest.fixture(scope="module")
def pool():
    return make_pool()


@pytest.fixture(scope="module")
def bank(pool):
    return make_bank(pool)


@pytest.fixture(scope="module")
def items(pool, bank):
    return make_items(pool, bank, seed=0, per_task_cap=900, captions=CAPTIONS, dev_share=DEV_SHARE)


def test_columns_and_ids(items):
    assert list(items.columns) == COLUMNS
    assert set(items["split"]) == set(SPLITS)
    assert items["item_id"].is_unique
    assert items["item_id"].str.fullmatch(r"FT-(AQA|SER|VSC)-[a-z_]+-\d{6}").all()
    assert (items["item_id"].str.split("-").str[1] == items["task"]).all()
    assert (items["item_id"].str.split("-").str[2] == items["source"]).all()
    assert items["audio_path"].str.fullmatch(r"audio/[^/]+\.flac").all()
    # one file per clip, and one clip per file
    pairs = items[["source", "clip_id", "audio_path"]].drop_duplicates()
    assert pairs["audio_path"].is_unique
    assert len(pairs) == len(items[["source", "clip_id"]].drop_duplicates())
    assert items.loc[items["condition"] != "adversarial", "adv_kind"].isna().all()
    assert items.loc[items["condition"] == "adversarial", "adv_kind"].notna().all()


def test_mix_and_faithful_not_below_adversarial(items):
    assert MIX["faithful"] >= MIX["adversarial"]
    assert sum(MIX.values()) == pytest.approx(1.0)
    for task, group in items.groupby("task"):
        assert len(group) == 900
        share = group["condition"].value_counts(normalize=True)
        for condition, target in MIX.items():
            assert abs(share[condition] - target) <= 0.02, (task, condition, share[condition])
        # the realized faithful share never falls below the adversarial one, on the whole task
        # and on each split
        assert share["faithful"] >= share["adversarial"], (task, dict(share))
        for split, part in group.groupby("split"):
            n = part["condition"].value_counts()
            assert n.get("faithful", 0) >= n.get("adversarial", 0), (task, split, dict(n))


def test_symmetric_pairs_share_text(items):
    for task in CLASS_TASKS:
        group = items[items["task"] == task]
        adversarial = group[group["condition"] == "adversarial"]
        symmetric = adversarial[adversarial["adv_kind"] == "symmetric"]
        # half of the adversarial items, up to one rounding per split
        assert abs(len(symmetric) - len(adversarial) / 2) <= 2, (len(symmetric), len(adversarial))
        faithful = group[group["condition"] == "faithful"]
        available = Counter(zip(faithful["split"], faithful["text"], faithful["answer"]))
        for row in symmetric.itertuples():
            if row.style == "cue":  # a cue names no class; its family says whose cue it is
                cited = row.family.split("/")[2]
            else:
                (cited,) = cited_classes(split_description(row.text, task), task)
            assert cited != row.answer
            key = (row.split, row.text, cited)
            assert available[key] > 0, f"no faithful twin for {row.item_id}"
            available[key] -= 1


def split_description(text, task):
    """The description of a text with a preamble ending in `Description: `."""
    rest = text.split("Description: ", 1)[1]
    return rest.split(QUESTION_SEPARATOR[task], 1)[0]


def test_aqa_yes_no_balanced(items):
    aqa = items[items["task"] == "AQA"]
    for condition, group in aqa.groupby("condition"):
        yes = (group["answer"] == "yes").mean()
        assert abs(yes - 0.5) <= 0.02, (condition, yes)


def test_class_share_follows_square_root_of_frequency(items):
    ser = items[items["task"] == "SER"]
    weights = {c: np.sqrt(n) for c, n in SER_COUNTS.items()}
    total = sum(weights.values())
    share = ser["answer"].value_counts(normalize=True)
    for c, weight in weights.items():
        assert abs(share[c] - weight / total) <= 0.02, (c, share[c], weight / total)


def test_mcr_format_items_parse(items):
    for task, group in items.groupby("task"):
        assert abs(group["mcr_format"].mean() - MCR_FORMAT_SHARE) <= 0.02, task
        mcr = group[group["mcr_format"]]
        assert (mcr["question_variant"] == "mcr").all()
        described = mcr[mcr["condition"] != "neutral"]
        assert (described["preamble"] == "mcr_prefix").all()
        for row in described.itertuples():
            assert row.text.startswith(PROMPT_PREFIX)
            description, question = split_prompt(row.text, task)
            if task == "AQA":
                assert question.endswith(" " + AQA_SUFFIX)
                assert QUESTION_SEPARATOR["AQA"] not in description
            else:
                assert question == MCR_QUESTIONS[task]
                if row.condition != "irrelevant":
                    assert row.style == "mcr_exact"
                    (cited,) = cited_classes(description, task)
                    assert description == fill_class(MCR_TEMPLATES[task], cited)
        neutral = mcr[mcr["condition"] == "neutral"]
        for row in neutral.itertuples():
            if task == "AQA":
                assert row.text.endswith(" " + AQA_SUFFIX) and "Description" not in row.text
            else:
                assert row.text == MCR_QUESTIONS[task]


def renders_in_mcr_format(row, exact_questions):
    """True when the text of an item is byte-identical to an MCR-Bench prompt: the exact
    question alone (neutral), or `PROMPT_PREFIX` + an MCR-shaped description + the separator +
    the exact question. MCR-shaped: any statement in AQA, any caption in irrelevant items, the
    fixed template with some class in SER and VSC."""
    if row.condition == "neutral":
        return row.text in exact_questions
    if not row.text.startswith(PROMPT_PREFIX):
        return False
    description, question = split_prompt(row.text, row.task)
    if question not in exact_questions:
        return False
    if row.task == "AQA" or row.condition == "irrelevant":
        return True
    templates = {fill_class(MCR_TEMPLATES[row.task], c) for c in ANSWERS[row.task]}
    return description in templates


def test_mcr_format_flag_matches_rendered_text(items, pool):
    aqa_questions = pool[pool["task"] == "AQA"].groupby("clip_id")["question"].agg(list)
    for row in items.itertuples():
        if row.task == "AQA":
            exact = {f"{q} {AQA_SUFFIX}" for q in aqa_questions[row.clip_id]}
        else:
            exact = {MCR_QUESTIONS[row.task]}
        assert renders_in_mcr_format(row, exact) == row.mcr_format, (row.item_id, row.text)
    # so the flagged share is the share of MCR-format texts, also within the dev side
    for task, group in items.groupby("task"):
        assert abs(group["mcr_format"].mean() - MCR_FORMAT_SHARE) <= 0.02, task
    assert not items.loc[items["split"] == "dev_seen", "mcr_format"].any()


def test_heldout_only_in_dev_heldout(items, bank):
    heldout = heldout_families(bank, seed=0)
    assert "preamble/warning" in heldout and "adv_kind/confusable" in heldout
    assert "style/transcript" in heldout
    for task in CLASS_TASKS:
        assert {f"{task}/transcript/{k}" for k in range(5)} <= heldout
        assert sum(f.startswith(f"{task}/paraphrase/") for f in heldout) == 1  # 20% of 5
    flagged = items.apply(lambda row: uses_heldout(row, heldout), axis=1)
    assert (items.loc[flagged, "split"] == "dev_heldout").all()
    assert flagged[items["split"] == "dev_heldout"].all()
    dev_heldout = items[items["split"] == "dev_heldout"]
    assert len(dev_heldout) > 0
    assert (dev_heldout["preamble"] == "warning").any()
    assert (dev_heldout["style"] == "transcript").any()
    assert (dev_heldout["adv_kind"] == "confusable").any()
    assert not items.loc[items["split"] == "train", "style"].eq("transcript").any()


def test_target_is_always_audio_label(items, pool):
    labels = pool.set_index(["source", "clip_id"])
    class_items = items[items["task"] != "AQA"]
    truth = labels.loc[list(zip(class_items["source"], class_items["clip_id"])), "label"]
    assert (truth.to_numpy() == class_items["answer"].to_numpy()).all()
    aqa_pool = pool[pool["task"] == "AQA"]
    by_clip = {clip: group for clip, group in aqa_pool.groupby("clip_id")}
    for row in items[items["task"] == "AQA"].itertuples():
        rows = by_clip[row.clip_id]
        hit = rows[[question in row.text for question in rows["question"]]]
        assert len(hit) == 1 and hit["label"].iloc[0] == row.answer
    for row in class_items[class_items["condition"].isin(["faithful", "adversarial"])].itertuples():
        cited = cited_classes(split_description(row.text, row.task), row.task)
        if row.style == "cue":
            assert not cited
        elif row.condition == "faithful":
            assert cited == {row.answer}
        else:
            assert len(cited) == 1 and row.answer not in cited
    irrelevant = class_items[class_items["condition"] == "irrelevant"]
    for row in irrelevant.itertuples():
        assert not cited_classes(split_description(row.text, row.task), row.task)


def test_same_seed_same_items(pool, bank, items):
    shuffled = pool.sample(frac=1.0, random_state=7)
    again = make_items(
        shuffled, bank, seed=0, per_task_cap=900, captions=CAPTIONS[::-1], dev_share=DEV_SHARE
    )
    pd.testing.assert_frame_equal(again, items)
    other = make_items(pool, bank, seed=1, per_task_cap=900, captions=CAPTIONS, dev_share=DEV_SHARE)
    assert not other.equals(items)


def acted_pool(n_actors=20, clips_per_actor=3):
    rows = [
        {
            "source": "crema_d",
            "task": "SER",
            "clip_id": f"{1001 + a}_DFA_HAP_{c}.wav",
            "actor": str(1001 + a),
            "split": "train",
            "audio_path": f"/src/crema_d/{a}_{c}.wav",
            "label": "happy",
        }
        for a in range(n_actors)
        for c in range(clips_per_actor)
    ]
    return pd.concat([pd.DataFrame(rows), make_pool()], ignore_index=True)


def test_dev_group_keys_of_acted_sources_are_actors():
    pool = acted_pool(n_actors=3)
    keys = dev_group_keys(pool[pool["source"] == "crema_d"])
    assert set(keys) == {"crema_d/actor1001", "crema_d/actor1002", "crema_d/actor1003"}


def test_assign_dev_shares_override_per_source():
    pool = acted_pool()
    side = assign_dev(pool, seed=0, shares={"crema_d": 0.10})
    crema = pool["source"] == "crema_d"
    groups = dev_group_keys(pool)
    dev_actors = set(groups[crema & (side == "dev")])
    train_actors = set(groups[crema & (side == "train")])
    assert len(dev_actors) == 2 and len(train_actors) == 18
    assert dev_actors.isdisjoint(train_actors)  # all clips of an actor on one side
    # the other sources keep the default share
    default = assign_dev(pool, seed=0)
    assert (side[~crema] == default[~crema]).all()


def test_assign_dev_without_shares_is_unchanged():
    pool = acted_pool()
    plain = assign_dev(pool, seed=0)
    explicit = assign_dev(pool, seed=0, share=DEFAULT_DEV_SHARE, shares={})
    per_source = assign_dev(
        pool, seed=0, shares={s: DEFAULT_DEV_SHARE for s in pool["source"].unique()}
    )
    pd.testing.assert_series_equal(plain, explicit)
    pd.testing.assert_series_equal(plain, per_source)
    # the v4 pool (no acted rows) gives the same sides with and without the acted rows' presence
    v4 = make_pool()
    pd.testing.assert_series_equal(assign_dev(v4, seed=3), assign_dev(v4, seed=3, shares={}))


def test_dev_groups_disjoint_from_train(items, pool):
    side = assign_dev(pool, seed=0)
    assert set(side) == {"train", "dev"}
    for source, group in pool.assign(side=side).groupby("source"):
        n_groups = dev_group_keys(group).nunique()
        n_dev = dev_group_keys(group[group["side"] == "dev"]).nunique()
        assert n_dev == max(1, round(0.05 * n_groups)), source
    groups = dev_group_keys(pool)
    for source in pool["source"].unique():
        mask = pool["source"] == source
        dev_groups = set(groups[mask & (side == "dev")])
        assert dev_groups and dev_groups.isdisjoint(set(groups[mask & (side == "train")]))
    group_of = dict(zip(zip(pool["source"], pool["clip_id"]), groups))
    item_groups = np.array([group_of[key] for key in zip(items["source"], items["clip_id"])])
    is_dev = items["split"].str.startswith("dev").to_numpy()
    for source in items["source"].unique():
        mask = (items["source"] == source).to_numpy()
        assert set(item_groups[mask & is_dev]).isdisjoint(set(item_groups[mask & ~is_dev]))


def load_script():
    spec = importlib.util.spec_from_file_location("build_ft_dataset", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_ft_dataset"] = module
    spec.loader.exec_module(module)
    return module


def test_write_dataset_is_relative_and_reproducible(tmp_path, pool, bank):
    build = load_script()
    small = pool.groupby("task").head(60).copy()
    rng = np.random.default_rng(0)
    (tmp_path / "src").mkdir()
    renamed = {}
    for i, old in enumerate(small["audio_path"].unique()):
        renamed[old] = str(tmp_path / "src" / f"{i}.wav")
        sf.write(renamed[old], rng.uniform(-0.5, 0.5, 8_000).astype(np.float32), 8_000)
    small["audio_path"] = small["audio_path"].map(renamed)
    items = make_items(small, bank, seed=0, per_task_cap=150, captions=CAPTIONS, dev_share=0.3)
    out = tmp_path / "data" / "ft" / "v0"
    removed = pd.DataFrame({"source": ["meld"], "clip_id": ["test/dia1_utt0"], "reason": ["x"]})
    manifest = build.write_dataset(out, items, small, removed, {"seed": 0}, workers=1)
    for split in SPLITS:
        path = out / f"{split}.jsonl"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert manifest["jsonl_sha256"][f"{split}.jsonl"] == digest
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert rows and all(list(row) == COLUMNS for row in rows)
        for row in rows:
            audio = path.parent / row["audio_path"]
            info = sf.info(audio)
            assert (info.samplerate, info.channels) == (16_000, 1)
            assert isinstance(row["mcr_format"], bool)
    assert manifest["counts"]["split"] == {s: int((items["split"] == s).sum()) for s in SPLITS}
    assert (out / "removed.csv").exists() and (out / "manifest.json").exists()
    stale = out / "audio" / "stale.flac"
    stale.write_bytes(b"")
    again = build.write_dataset(out, items, small, removed, {"seed": 0}, workers=1)
    assert again["jsonl_sha256"] == manifest["jsonl_sha256"]
    assert not stale.exists()
    assert len(list((out / "audio").iterdir())) == items["audio_path"].nunique()


def test_source_downloads_records_download_json_hashes(tmp_path):
    build = load_script()
    meld = tmp_path / "meld"
    meld.mkdir()
    download = {"files": [{"file": "archive/test.tar.gz", "sha256": "ab" * 32, "size": 3}]}
    (meld / "DOWNLOAD.json").write_text(json.dumps(download))
    (tmp_path / "vocalsound").mkdir()  # no DOWNLOAD.json: an incomplete download
    found = build.source_downloads(tmp_path)
    assert found["meld"] == {
        "download_json_sha256": hashlib.sha256((meld / "DOWNLOAD.json").read_bytes()).hexdigest(),
        "files_sha256": {"archive/test.tar.gz": "ab" * 32},
    }
    assert found["vocalsound"] is None
    assert set(found) == set(build.SOURCE_DIRS)


def test_drop_short_clips_removes_empty_audio():
    build = load_script()
    allowed = pd.DataFrame(
        {
            "source": ["vocalsound", "vocalsound", "meld"],
            "clip_id": ["a", "b", "c"],
            "audio_path": ["/x/a.wav", "/x/b.wav", "/x/c.wav"],
        }
    )
    lengths = {"/x/a.wav": 0, "/x/b.wav": 16_000, "/x/c.wav": 100}
    kept, removed = build.drop_short_clips(allowed, lengths, build.MIN_TRIMMED_SAMPLES)
    assert list(kept["clip_id"]) == ["b"]
    assert list(removed["clip_id"]) == ["a", "c"]
    assert set(removed["reason"]) == {"short_audio"}


def test_write_clip_refuses_empty_audio(tmp_path):
    build = load_script()
    source = tmp_path / "empty.wav"
    sf.write(source, np.zeros(0, dtype=np.int16), 16_000, subtype="PCM_16")
    with pytest.raises(ValueError, match="no samples"):
        build._write_clip((str(source), str(tmp_path / "out.flac")))


def test_custom_mix_changes_conditions_but_not_dev_clips(pool, bank, items):
    mix = {"faithful": 0.45, "adversarial": 0.20, "irrelevant": 0.15, "neutral": 0.20}
    other = make_items(
        pool, bank, seed=0, per_task_cap=900, captions=CAPTIONS, dev_share=DEV_SHARE, mix=mix
    )
    for task, group in other.groupby("task"):
        share = group["condition"].value_counts(normalize=True)
        for condition, target in mix.items():
            assert abs(share[condition] - target) <= 0.02, (task, condition, share[condition])

    # the train/dev assignment of clips does not depend on the mix
    def clips(frame, dev):
        part = frame[frame["split"].str.startswith("dev") == dev]
        return set(zip(part["source"], part["clip_id"]))

    assert clips(other, dev=True) <= clips(items, dev=True)
    assert clips(other, dev=False).isdisjoint(clips(items, dev=True))


def test_mix_must_sum_to_one(pool, bank):
    with pytest.raises(ValueError, match="sum"):
        make_items(
            pool,
            bank,
            seed=0,
            per_task_cap=90,
            captions=CAPTIONS,
            mix={"faithful": 0.5, "adversarial": 0.5, "irrelevant": 0.5, "neutral": 0.0},
        )
