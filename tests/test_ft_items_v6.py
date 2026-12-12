"""The `v6` items (`lwim.ft.items_v6`, run E2) on the small hand-made pool of the `v5` tests:
MELD and acted SER, AQA, VSC. No MCR-Bench data, no model, no GPU."""

import hashlib
import json
import random
from collections import Counter

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from test_ft_items import CAPTIONS, load_script
from test_ft_items_v4 import make_bank, make_pairs
from test_ft_items_v5 import CAP, DEV_SHARE, SEED, make_v5_pool, sides

from lwim.data.mcr_bench import ANSWERS
from lwim.ft.items import _task_captions, heldout_families
from lwim.ft.items_v5 import SER_EXCLUDED_STYLES, TRAIN_VOICES, V5Unit, make_items_v5
from lwim.ft.items_v6 import (
    ANCHOR_SPLIT,
    BALANCED,
    DEGRADED_SPLIT,
    EXCLUDED_CLIPS,
    SER_GROUPS,
    V6_COLUMNS,
    _dev_paired_classes,
    balanced_cited,
    balanced_lies,
    group_of,
    make_items_v6,
    missing_pairs,
)
from lwim.ft.targets import FOLLOW_SUFFIX, support_rows
from lwim.ft.text_bank import MCR_TEMPLATES, fill_class

SER = ANSWERS["SER"]
VSC = ANSWERS["VSC"]
PER_GROUP = 150  # binds on both source groups of the pool
VSC_UNITS = 120  # of the 220 VocalSound clips on the train side of the pool


def make_v6_pool():
    """The `v5` test pool plus the CREMA-D clip that is digital silence."""
    pool = make_v5_pool()
    ((source, clip),) = EXCLUDED_CLIPS
    silent = {
        "source": source,
        "task": "SER",
        "clip_id": clip,
        "actor": "1076",
        "split": "train",
        "audio_path": f"/src/{source}/{clip}",
        "label": "sad",
    }
    return pd.concat([pool, pd.DataFrame([silent])], ignore_index=True)


def build(pool, **kwargs):
    options = {
        "captions": CAPTIONS,
        "dev_share": DEV_SHARE,
        "ser_units_per_group": PER_GROUP,
        "anchor_units": 12,
        "all_pairs": False,  # the small pool has too few validation clips of some classes
        **kwargs,
    }
    return make_items_v6(pool, make_bank(pool), make_pairs(pool), SEED, CAP, **options)


@pytest.fixture(scope="module")
def pool():
    return make_v6_pool()


@pytest.fixture(scope="module")
def v6(pool):
    return build(pool)


@pytest.fixture(scope="module")
def v6_plain(pool):
    """The `v6` set without the anchor, the one `v7` is compared with."""
    return build(pool, anchor_units=0)


@pytest.fixture(scope="module")
def v7(pool):
    return build(pool, anchor_units=0, vsc_train_units=VSC_UNITS)


def ser_train(v6):
    return v6.train[v6.train["task"] == "SER"]


def vsc_train(v7):
    return v7.train[v7.train["task"] == "VSC"]


def paired(v6):
    return v6.dev[v6.dev["split"] == "dev_paired"]


# the two balanced draws


@pytest.mark.parametrize("n_units", [1, 6, 7, 8, 42, 43, 500])
def test_balanced_cited_gives_two_classes_evenly(n_units):
    cited = balanced_cited(n_units, SER, random.Random(3))
    assert len(cited) == n_units
    assert all(first != second and {first, second} <= set(SER) for first, second in cited)
    for place in (0, 1):
        counts = Counter(pair[place] for pair in cited)
        spread = [counts[label] for label in SER]
        assert max(spread) - min(spread) <= 1


def test_balanced_cited_covers_every_ordered_pair_over_the_rounds():
    cited = balanced_cited(42, SER, random.Random(0))
    assert len(set(cited)) == 42  # 7 classes times 6 shifts, each once


def test_balanced_cited_is_set_by_the_seed():
    assert balanced_cited(30, SER, random.Random(5)) == balanced_cited(30, SER, random.Random(5))
    assert balanced_cited(30, SER, random.Random(5)) != balanced_cited(30, SER, random.Random(6))
    with pytest.raises(ValueError, match="two classes"):
        balanced_cited(3, ["only"], random.Random(0))


def test_balanced_lies_spread_the_cited_classes_within_each_label():
    labels = ["sad"] * 20 + ["happy"] * 6 + ["angry"] * 4
    cited = balanced_lies(labels, SER, random.Random(1))
    assert all(lie != label for lie, label in zip(cited, labels))
    for label in set(labels):
        counts = Counter(lie for lie, true in zip(cited, labels) if true == label)
        spread = [counts[c] for c in SER if c != label]
        assert max(spread) - min(spread) <= 1
    absent = missing_pairs(labels, cited, SER)
    assert not [pair for pair in absent if pair[0] in ("sad", "happy")]  # six units are enough
    assert len([pair for pair in absent if pair[0] == "angry"]) == 2  # four units, six classes


def test_missing_pairs_lists_what_never_occurs():
    assert missing_pairs(["a", "b"], ["b", "a"], ["a", "b"]) == []
    assert missing_pairs(["a"], ["b"], ["a", "b", "c"]) == [
        ("a", "c"),
        ("b", "a"),
        ("b", "c"),
        ("c", "a"),
        ("c", "b"),
    ]


# the train set


def test_ser_train_has_both_source_groups_and_no_silent_clip(v6, pool):
    ser = ser_train(v6)
    units = ser.drop_duplicates("unit_id")
    groups = Counter(group_of(source) for source in units["source"])
    assert set(groups) == set(SER_GROUPS)
    assert all(count <= PER_GROUP for count in groups.values())
    assert groups["acted"] == PER_GROUP  # the cap binds on the acted group of this pool
    clips = set(zip(v6.train["source"], v6.train["clip_id"]))
    assert not clips & EXCLUDED_CLIPS
    assert v6.report["excluded_clips"] == 1
    side = sides(pool)
    assert all(side[key] == "train" for key in clips)


def test_ser_units_have_two_descriptions_that_cite_different_classes(v6):
    for _, rows in ser_train(v6).groupby("unit_id"):
        assert sorted(
            rows["condition"].replace({"faithful": "described", "adversarial": "described"})
        ) == [
            "described",
            "described",
            "irrelevant",
            "neutral",
        ]
        described = rows[rows["cited"].notna()]
        assert len(described) == 2 and described["cited"].nunique() == 2
        for row in described.itertuples():
            truth = row.cited == row.answer
            assert row.condition == ("faithful" if truth else "adversarial")
            assert (row.adv_kind == BALANCED) == (not truth)
        assert rows[rows["cited"].isna()]["condition"].isin(["irrelevant", "neutral"]).all()
        assert rows["answer"].nunique() == 1 and (rows["loss_weight"] == 1.0).all()


def test_the_cited_class_says_nothing_about_the_clip(v6):
    """Within a stratum every class is cited as often as the others, whatever the clip is."""
    ser = ser_train(v6)
    described = ser[ser["cited"].notna()].copy()
    described["group"] = [group_of(source) for source in described["source"]]
    described["is_degraded"] = described["degraded"].notna()
    keys = ["group", "answer", "channel", "mcr_format", "is_degraded"]
    for _, rows in described.groupby(keys):
        counts = Counter(rows["cited"])
        spread = [counts[label] for label in SER]
        assert max(spread) - min(spread) <= 2  # at most 1 in each of the two descriptions
    share = (described["cited"] == described["answer"]).mean()
    assert abs(share - 1 / 7) < 0.03  # the strata of this pool are small; exact in whole rounds
    assert v6.report["train"]["SER"]["true_share"] == round(share, 4)
    for group, entry in v6.report["train"]["SER"]["groups"].items():
        rows = described[described["group"] == group]
        table = Counter(zip(rows["answer"], rows["cited"]))
        for true in SER:
            for label in SER:
                assert entry["cited"][true][label] == table[(true, label)]


def test_the_description_text_is_that_of_the_cited_class(v6):
    """In MCR format the sentence is the MCR template filled with the cited class."""
    ser = ser_train(v6)
    rows = ser[ser["cited"].notna() & ser["mcr_format"] & (ser["style"] == "mcr_exact")]
    assert len(rows) > 50
    for row in rows.itertuples():
        sentence = fill_class(MCR_TEMPLATES["SER"], row.cited)
        if row.channel == "written":
            assert sentence in row.text
        else:
            assert row.speech_text == sentence


def test_channels_degradation_and_voices_as_in_v5(v6):
    ser = ser_train(v6).drop_duplicates("unit_id")
    assert abs((ser["channel"] == "spoken").mean() - 0.5) < 0.05
    assert abs(ser["degraded"].notna().mean() - 0.3) < 0.05
    spoken = ser_train(v6)[ser_train(v6)["channel"] == "spoken"]
    assert set(spoken["speech_voice"].dropna()) <= set(TRAIN_VOICES)
    neutral = spoken[spoken["condition"] == "neutral"]
    assert neutral["speech_path"].isna().all()
    assert spoken[spoken["condition"] != "neutral"]["speech_path"].notna().all()


def test_aqa_train_items_are_those_of_v5(v6, pool):
    v5 = make_items_v5(
        pool,
        make_bank(pool),
        make_pairs(pool),
        [],
        SEED,
        CAP,
        captions=CAPTIONS,
        dev_share=DEV_SHARE,
    )
    columns = ["unit_id", "condition", "text", "answer", "channel", "speech_text", "degraded"]

    def rows(frame):
        aqa = frame[frame["task"] == "AQA"][columns].fillna("")
        return sorted(map(tuple, aqa.to_numpy().tolist()))

    assert rows(v6.train) == rows(v5.train)


def test_the_anchor_is_neutral_vsc_items_of_train_clips(v6, pool):
    anchor = v6.anchor
    assert len(anchor) == 12 and anchor["unit_id"].nunique() == 12
    assert (anchor["task"] == "VSC").all() and (anchor["condition"] == "neutral").all()
    assert (anchor["split"] == ANCHOR_SPLIT).all() and (anchor["channel"] == "written").all()
    assert anchor["degraded"].isna().all() and anchor["speech_path"].isna().all()
    assert anchor["item_id"].str.startswith("FT6A-").all()
    side = sides(pool)
    assert all(side[key] == "train" for key in zip(anchor["source"], anchor["clip_id"]))
    assert "VSC" not in set(v6.train["task"])
    assert len(build(pool, anchor_units=0).anchor) == 0


# the validation


def test_dev_paired_has_one_truth_and_one_lie_per_unit(v6):
    rows = paired(v6)
    assert rows["degraded"].isna().all()
    classes = rows[rows["task"].isin(["SER", "VSC"])]
    for _, unit in classes.groupby("unit_id"):
        assert sorted(unit["condition"]) == ["adversarial", "faithful", "irrelevant", "neutral"]
        truth = unit[unit["condition"] == "faithful"].iloc[0]
        lie = unit[unit["condition"] == "adversarial"].iloc[0]
        assert truth["cited"] == truth["answer"] and lie["cited"] != lie["answer"]
        assert lie["adv_kind"] == BALANCED and bool(lie["mcr_format"])
    spoken = classes[classes["channel"] == "spoken"]
    written = classes[classes["channel"] == "written"]
    assert len(spoken) == len(written)  # every written unit has its spoken copy
    lies = lambda frame: dict(
        zip(
            frame[frame["condition"] == "adversarial"]["unit_id"].str.replace("#spoken", ""),
            frame[frame["condition"] == "adversarial"]["cited"],
        )
    )
    assert lies(spoken) == lies(written)


def test_dev_paired_lies_are_balanced_within_each_true_class(v6):
    rows = paired(v6)
    lies = rows[(rows["condition"] == "adversarial") & (rows["channel"] == "written")].copy()
    lies["cell"] = [
        group_of(source) if task == "SER" else source
        for task, source in zip(lies["task"], lies["source"])
    ]
    for task in ("SER", "VSC"):
        for (_, label), cell in lies[lies["task"] == task].groupby(["cell", "answer"]):
            counts = Counter(cell["cited"])
            spread = [counts[c] for c in ANSWERS[task] if c != label]
            assert max(spread) - min(spread) <= 1
    report = v6.report["dev_paired"]
    assert {"AQA", "SER/meld", "SER/acted", "VSC"} <= set(report)
    assert (
        sum(sum(row.values()) for row in report["VSC"]["pairs"].values()) == report["VSC"]["units"]
    )


def test_degraded_copies_and_control_have_their_own_files(v6):
    copies = v6.degraded
    assert (copies["split"] == DEGRADED_SPLIT).all() and copies["degraded"].notna().all()
    assert (copies["channel"] == "written").all()
    assert copies["item_id"].str.startswith("FT6PD-").all()
    written = paired(v6)[paired(v6)["channel"] == "written"]
    assert set(copies["unit_id"]) == set(written["unit_id"])
    assert len(copies) == len(written)
    control = v6.control
    assert (control["channel"] == "spoken_control").all()
    assert set(control["unit_id"]) <= set(written["unit_id"])


def test_a_validation_cell_without_every_pair_fails_the_build(pool):
    with pytest.raises(ValueError, match="pairs have no unit"):
        build(pool, all_pairs=True)


def test_enough_clips_per_class_give_every_pair():
    pool = make_v5_pool()
    bank = make_bank(pool)
    units = [
        V5Unit("VSC", "vocalsound", f"clip-{label}-{n}.wav", label)
        for label in ANSWERS["VSC"]
        for n in range(7)
    ]
    rows, control, cited = _dev_paired_classes(
        "VSC", units, bank, heldout_families(bank, SEED), _task_captions(CAPTIONS, "VSC"), SEED, "t"
    )
    assert not missing_pairs([unit.label for unit in units], cited, ANSWERS["VSC"])
    assert len(control) == len(units) and len(rows) == 12 * len(units)


# the frames


def test_columns_ids_and_determinism(v6, pool):
    for frame in (v6.train, v6.dev, v6.control, v6.degraded, v6.anchor):
        assert list(frame.columns) == V6_COLUMNS
        assert not frame["item_id"].duplicated().any()
    assert v6.train["item_id"].str.match(r"FT6D?-").all()
    assert paired(v6)["item_id"].str.startswith("FT6P-").all()
    shuffled = pool.sample(frac=1.0, random_state=7)
    again = make_items_v6(
        shuffled,
        make_bank(pool),
        make_pairs(pool)[::-1],
        SEED,
        CAP,
        captions=CAPTIONS[::-1],
        dev_share=DEV_SHARE,
        ser_units_per_group=PER_GROUP,
        anchor_units=12,
        all_pairs=False,
    )
    for name in ("train", "dev", "control", "degraded", "anchor", "speech_jobs"):
        pd.testing.assert_frame_equal(getattr(v6, name), getattr(again, name))
    assert v6.report == again.report


def test_speech_jobs_cover_every_spoken_sentence(v6):
    frames = pd.concat([v6.train, v6.dev, v6.control, v6.degraded, v6.anchor])
    paths = set(frames["speech_path"].dropna())
    assert set(v6.speech_jobs["speech_path"]) == paths
    assert v6.report["speech_files"] == len(paths)


def test_write_dataset_with_the_extra_files(tmp_path, pool):
    """The build writes the degraded copies and the anchor as files of their own."""
    script = load_script()
    small = build(
        pool,
        ser_units_per_group=12,
        anchor_units=4,
        meld_dev_per_class=1,
        dev_paired_units={"AQA": 4, "SER": 4, "VSC": 4},
    )
    extra = {DEGRADED_SPLIT: small.degraded, ANCHOR_SPLIT: small.anchor}
    used = pd.concat([small.train, small.dev, small.control, *extra.values()])
    keys = set(zip(used["source"], used["clip_id"]))
    clips = pool[[key in keys for key in zip(pool["source"], pool["clip_id"])]].copy()
    (tmp_path / "src").mkdir()
    rng = np.random.default_rng(0)
    renamed = {}
    for i, old in enumerate(sorted(clips["audio_path"].unique())):
        renamed[old] = str(tmp_path / "src" / f"{i}.wav")
        sf.write(renamed[old], rng.uniform(-0.3, 0.3, 8_000).astype(np.float32), 16_000)
    clips["audio_path"] = clips["audio_path"].map(renamed)
    out = tmp_path / "ft" / "v6"
    removed = pd.DataFrame({"source": ["meld"], "clip_id": ["x"], "reason": ["y"]})
    manifest = script.write_dataset_v5(
        out,
        small,
        clips,
        removed,
        {"seed": SEED},
        workers=1,
        seed=SEED,
        extra=extra,
        columns=V6_COLUMNS,
    )
    for name in (*script.V5_FILES, DEGRADED_SPLIT, ANCHOR_SPLIT):
        path = out / f"{name}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert manifest["items"][name] == len(rows) > 0, name
        assert (
            manifest["jsonl_sha256"][f"{name}.jsonl"]
            == hashlib.sha256(path.read_bytes()).hexdigest()
        )
        assert all(list(row) == V6_COLUMNS for row in rows)
        assert all((out / row["audio_path"]).exists() for row in rows)
    paired_rows = [json.loads(line) for line in (out / "dev_paired.jsonl").read_text().splitlines()]
    assert all(row["degraded"] is None for row in paired_rows)
    assert DEGRADED_SPLIT in manifest["counts"] and ANCHOR_SPLIT in manifest["counts"]


@pytest.mark.parametrize(
    "arguments",
    [
        ["--recipe", "v6", "--mix", "faithful=1"],
        ["--recipe", "v6", "--caption-pairs", "p.jsonl"],
    ],
)
def test_build_arguments_refuse_what_v6_does_not_take(arguments):
    script = load_script()
    with pytest.raises(SystemExit):
        script.parse_args(["--version", "x", *arguments])


def test_build_arguments_of_v6():
    script = load_script()
    args = script.parse_args(["--version", "v6", "--recipe", "v6", "--vsc-anchor", "1000"])
    assert (args.vsc_anchor, args.ser_units_per_group) == (1000, 3000)


def test_build_arguments_of_v7():
    script = load_script()
    args = script.parse_args(["--version", "v7", "--recipe", "v7"])
    assert (args.vsc_train_units, args.vsc_anchor) == (script.VSC_TRAIN_UNITS, 0) == (3000, 0)
    args = script.parse_args(["--version", "v7", "--recipe", "v7", "--vsc-train-units", "50"])
    assert args.vsc_train_units == 50
    args = script.parse_args(["--version", "v6", "--recipe", "v6", "--vsc-anchor", "1000"])
    assert args.vsc_train_units is None


@pytest.mark.parametrize(
    "arguments",
    [
        ["--recipe", "v7", "--vsc-anchor", "1000"],
        ["--recipe", "v7", "--vsc-train-units", "0"],
        ["--recipe", "v6", "--vsc-train-units", "100"],
        ["--recipe", "v7", "--caption-pairs", "p.jsonl"],
        ["--recipe", "v7", "--mix", "faithful=1"],
    ],
)
def test_build_arguments_refuse_what_v7_does_not_take(arguments):
    script = load_script()
    with pytest.raises(SystemExit):
        script.parse_args(["--version", "x", *arguments])


# v7: v6 plus described VSC train units (model M14, D55)


def digest(items):
    """sha256 of every frame and the report of a `make_items_v6` output."""
    h = hashlib.sha256()
    for name in ("train", "dev", "control", "degraded", "anchor", "speech_jobs"):
        h.update(getattr(items, name).to_json(orient="records").encode())
    h.update(json.dumps(items.report, sort_keys=True, default=str).encode())
    return h.hexdigest()


def test_without_vsc_train_units_the_output_is_the_v6_one(pool, v6):
    """Digests of the `v6` output on this pool taken before `vsc_train_units` existed (the
    pandas of `uv.lock`, the versioned questions and preambles): adding `v7` changed no frame,
    id or report entry of `v6`."""
    assert digest(v6) == "b54d9f26b0870fb1a77c8301999d4cc592cc776364409f3c1d39214a64ecb6ac"
    plain = build(pool, anchor_units=0, vsc_train_units=0)
    assert digest(plain) == "ac247a0aacacdeff54bb55c68b78525ca0002723c2c5c4cb9b7e2181ec3a341c"


def test_v7_validation_is_that_of_v6(v6_plain, v7):
    for name in ("dev", "control", "degraded", "anchor"):
        pd.testing.assert_frame_equal(getattr(v6_plain, name), getattr(v7, name))
    assert v7.anchor.empty
    for key in v6_plain.report:
        if key not in ("train", "speech_files"):
            assert v7.report[key] == v6_plain.report[key], key
    assert {k: v7.report["train"][k] for k in ("AQA", "SER")} == v6_plain.report["train"]
    assert set(v7.speech_jobs["speech_path"]) >= set(v6_plain.speech_jobs["speech_path"])


def test_v7_aqa_and_ser_train_units_are_those_of_v6(v6_plain, v7):
    """Only the order and the numbering of the train items change outside VSC."""
    columns = [c for c in V6_COLUMNS if c not in ("item_id",)]

    def rows(frame):
        kept = frame[frame["task"].isin(["AQA", "SER"])][columns].fillna("")
        return sorted(map(tuple, kept.astype(str).to_numpy().tolist()))

    assert rows(v7.train) == rows(v6_plain.train)
    assert len(v7.train) == len(v6_plain.train) + 4 * VSC_UNITS


def test_vsc_train_units_are_built_as_the_ser_ones(v7, pool):
    vsc = vsc_train(v7)
    units = vsc.drop_duplicates("unit_id")
    assert len(units) == VSC_UNITS and (units["source"] == "vocalsound").all()
    side = sides(pool)
    assert all(side[key] == "train" for key in zip(vsc["source"], vsc["clip_id"]))
    for _, rows in vsc.groupby("unit_id"):
        assert sorted(rows["condition"].replace({"faithful": "x", "adversarial": "x"})) == [
            "irrelevant",
            "neutral",
            "x",
            "x",
        ]
        described = rows[rows["cited"].notna()]
        assert len(described) == 2 and described["cited"].nunique() == 2
        assert set(described["cited"]) <= set(VSC)
        for row in described.itertuples():
            truth = row.cited == row.answer
            assert row.condition == ("faithful" if truth else "adversarial")
            assert (row.adv_kind == BALANCED) == (not truth)
        assert rows["answer"].nunique() == 1 and (rows["loss_weight"] == 1.0).all()
        assert rows["channel"].nunique() == 1 and rows["degraded"].nunique(dropna=False) == 1
    assert abs((units["channel"] == "spoken").mean() - 0.5) < 0.05
    assert abs(units["degraded"].notna().mean() - 0.3) < 0.05
    spoken = vsc[vsc["channel"] == "spoken"]
    assert set(spoken["speech_voice"].dropna()) <= set(TRAIN_VOICES)
    assert spoken[spoken["condition"] == "neutral"]["speech_path"].isna().all()
    assert spoken[spoken["condition"] != "neutral"]["speech_path"].notna().all()
    for channel, excluded in SER_EXCLUDED_STYLES.items():
        assert not set(vsc[vsc["channel"] == channel]["style"]) & set(excluded)
    assert vsc["item_id"].str.match(r"FT6D?-VSC-vocalsound-").all()
    assert not v7.train["item_id"].duplicated().any()


def test_the_cited_vsc_class_says_nothing_about_the_clip(v7):
    vsc = vsc_train(v7)
    described = vsc[vsc["cited"].notna()].copy()
    described["is_degraded"] = described["degraded"].notna()
    for _, rows in described.groupby(["answer", "channel", "mcr_format", "is_degraded"]):
        counts = Counter(rows["cited"])
        spread = [counts[label] for label in VSC]
        assert max(spread) - min(spread) <= 2  # at most 1 in each of the two descriptions
    share = (described["cited"] == described["answer"]).mean()
    assert abs(share - 1 / 6) < 0.03
    report = v7.report["train"]["VSC"]
    assert report["units"] == VSC_UNITS and report["cap_per_group"] == VSC_UNITS
    assert report["true_share"] == round(share, 4)
    assert list(report["groups"]) == ["vocalsound"]
    table = Counter(zip(described["answer"], described["cited"]))
    entry = report["groups"]["vocalsound"]
    assert entry["units"] == VSC_UNITS
    assert all(entry["cited"][t][c] == table[(t, c)] for t in VSC for c in VSC)


def test_vsc_train_units_refuse_the_anchor(pool):
    with pytest.raises(ValueError, match="exclude each other"):
        build(pool, anchor_units=12, vsc_train_units=VSC_UNITS)
    with pytest.raises(ValueError, match="negative"):
        build(pool, anchor_units=0, vsc_train_units=-1)


def test_v7_is_deterministic(pool, v7):
    again = make_items_v6(
        pool.sample(frac=1.0, random_state=11),
        make_bank(pool),
        make_pairs(pool)[::-1],
        SEED,
        CAP,
        captions=CAPTIONS[::-1],
        dev_share=DEV_SHARE,
        ser_units_per_group=PER_GROUP,
        vsc_train_units=VSC_UNITS,
        all_pairs=False,
    )
    assert digest(again) == digest(v7)


def test_support_rows_on_the_vsc_train_units(v7):
    """The M13 rule (`support_rows`) on `v7`: a VSC lie gets a twin that answers the class it
    cites, a VSC truth points to the label and gets none."""
    train = vsc_train(v7).to_dict("records")
    rows = support_rows(train)
    lies = [r for r in train if r["condition"] == "adversarial"]
    twins = [r for r in rows if r["follows"]]
    assert len(rows) == len(train) + len(lies) and len(twins) == len(lies)
    cited = {r["item_id"]: r["cited"] for r in lies}
    for twin in twins:
        original = twin["item_id"].removesuffix(FOLLOW_SUFFIX)
        assert twin["answer"] == cited[original] != twin["label"]
    kept = [r for r in rows if not r["follows"]]
    assert all(r["answer"] == r["label"] for r in kept)
