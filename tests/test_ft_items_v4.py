"""The `v4` recipe (`lwim.ft.items_v4`, `lwim.ft.style_gate` and the v4 writer of
`scripts/build_ft_dataset.py`) on the small hand-made pool and text bank of `test_ft_items`
and a synthetic AQA pair bank. No MCR-Bench data, no model, no GPU."""

import hashlib
import itertools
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
    spread_partners,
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


def test_symmetric_partners_output_is_pinned():
    # the `v4` and `v5` builds take their SER and VSC lies from these partners: the same
    # labels and seed must keep giving the same ones
    seed = "0:v4:train:SER"  # as `_rng(0, "v4", "train", "SER")` builds it
    assert symmetric_partners(list("aabbbccd"), random.Random(0)) == [6, 7, 1, 5, 0, 4, 2, 3]
    assert symmetric_partners(list("aabbbccd"), random.Random(seed)) == [5, 7, 1, 6, 0, 2, 4, 3]
    assert symmetric_partners(list("aaaaab"), random.Random(0)) == [None, None, None, 5, None, 3]
    sizes = {
        "angry": 84,
        "disgusted": 84,
        "fearful": 84,
        "happy": 84,
        "sad": 84,
        "neutral": 68,
        "surprised": 12,
    }
    labels = [label for label, n in sizes.items() for _ in range(n)]
    digests = {
        0: "077290ed5170089da6a1679a14015eb1947796d40767142e6c4f47d658f41d38",
        seed: "821c102b7550ed896b47143c036bb127745c42334790581f6215e6bbc004c5f3",
    }
    for key, digest in digests.items():
        partners = symmetric_partners(labels, random.Random(key))
        assert hashlib.sha256(json.dumps(partners).encode()).hexdigest() == digest, key


# `spread_partners`: the contract of `symmetric_partners`, with the partners drawn at random

# SER train units of `data/ft/v5_dev` per label (`units.train.SER.labels` of its manifest): five
# labels with 16.8% of the units each, neutral with 13.6% and surprised with 2.2%
V5_DEV_SER_UNITS = {
    "angry": 1322,
    "disgusted": 1322,
    "fearful": 1322,
    "happy": 1322,
    "neutral": 1068,
    "sad": 1322,
    "surprised": 176,
}


def assert_partner_contract(labels, partners):
    """The contract the two pairings share: a partner has another label; the positions with a
    partner are exactly the ones used as partners, each once; only the excess of a label with
    more than half of the positions stays out."""
    assert len(partners) == len(labels)
    paired = [i for i, p in enumerate(partners) if p is not None]
    assert sorted(partners[i] for i in paired) == paired, (labels, partners)
    assert all(labels[i] != labels[partners[i]] for i in paired), (labels, partners)
    count = Counter(labels)
    largest = max(count.values(), default=0)
    assert len(labels) - len(paired) == max(0, 2 * largest - len(labels)), (labels, partners)
    left_out = {labels[i] for i, p in enumerate(partners) if p is None}
    assert all(count[label] == largest for label in left_out), (labels, partners)


def contract_matchings(labels):
    """Every result the contract allows for a small input, by brute force: the excess of the
    largest label left out in every way, the other positions sent to one of another label."""
    top, largest = max(Counter(labels).items(), key=lambda item: item[1])
    excess = max(0, 2 * largest - len(labels))
    results = set()
    for left_out in itertools.combinations([i for i, c in enumerate(labels) if c == top], excess):
        kept = [i for i in range(len(labels)) if i not in left_out]
        for image in itertools.permutations(kept):
            if all(labels[i] != labels[j] for i, j in zip(kept, image)):
                partners = [None] * len(labels)
                for i, j in zip(kept, image):
                    partners[i] = j
                results.add(tuple(partners))
    return results


def random_labels(rng):
    """Up to 8 labels with up to 30 positions each; three times in four the first label is
    set just under half, at half or above half of the positions; shuffled half of the time."""
    sizes = [rng.randint(1, 30) for _ in range(rng.randint(1, 8))]
    others = sum(sizes[1:])
    share = rng.choice(["any", "under", "half", "over"])
    if share == "under":
        sizes[0] = max(1, others - 1)
    elif share == "half":
        sizes[0] = max(1, others)
    elif share == "over":
        sizes[0] = others + rng.randint(1, 30)
    labels = [f"c{k}" for k, n in enumerate(sizes) for _ in range(n)]
    if rng.random() < 0.5:
        rng.shuffle(labels)
    return labels


def cited_counts(sizes, seeds):
    """{(label, cited label): positions} of `spread_partners` on a set with `sizes[label]`
    positions of each label (no label with more than half), summed over the `seeds`."""
    labels = [label for label, n in sizes.items() for _ in range(n)]
    counts = Counter()
    for seed in seeds:
        partners = spread_partners(labels, random.Random(seed))
        assert_partner_contract(labels, partners)
        counts.update((labels[i], labels[p]) for i, p in enumerate(partners))
    return counts


def binomial_tolerance(share, trials):
    """Four binomial standard errors of a share observed over `trials` positions."""
    return 4 * (share * (1 - share) / trials) ** 0.5


def matching_shares(sizes):
    """{(label, cited label): share} of the table a matching can follow when the sizes are
    uneven: counts of the product form a_t * a_c for t != c (none for t = c) whose rows and
    columns sum to `sizes`, so that each label is cited as often as it occurs. The matchings
    pile up around this table; with equal sizes it is n_c / (N - n_t) itself."""
    a = {label: n / sum(sizes.values()) ** 0.5 for label, n in sizes.items()}
    for _ in range(100):
        total = sum(a.values())
        a = {label: (a[label] + n / (total - a[label])) / 2 for label, n in sizes.items()}
    total = sum(a.values())
    for label, n in sizes.items():
        assert a[label] * (total - a[label]) == pytest.approx(n, rel=1e-9)
    return {(t, c): a[c] / (total - a[t]) for t in sizes for c in sizes if t != c}


class CountingRandom(random.Random):
    """A `random.Random` with the same draws that counts its `randrange` and `choice` calls:
    a trade of `spread_partners` calls `randrange` once per random try and `choice` once when
    it lists the positions it can use."""

    def __init__(self, seed):
        super().__init__(seed)
        self.calls = Counter()

    def randrange(self, *args, **kwargs):
        self.calls["randrange"] += 1
        return super().randrange(*args, **kwargs)

    def choice(self, seq):
        self.calls["choice"] += 1
        return super().choice(seq)


@pytest.mark.parametrize("partners_of", [symmetric_partners, spread_partners])
def test_partners_contract_on_random_inputs(partners_of):
    for seed in range(400):
        rng = random.Random(seed)
        labels = random_labels(rng)
        assert_partner_contract(labels, partners_of(labels, rng))


def test_spread_partners_edge_cases():
    rng = random.Random(0)
    assert spread_partners([], rng) == []
    for n in (1, 2, 3, 7):  # one label only: nobody has a partner
        assert spread_partners(["a"] * n, rng) == [None] * n
    # 2 or 3 positions
    assert spread_partners(list("ab"), rng) == [1, 0]
    assert spread_partners(list("aab"), rng) in ([2, None, 0], [None, 2, 1])
    assert spread_partners(list("aba"), rng) in ([1, 0, None], [None, 2, 1])
    assert spread_partners(list("abc"), rng) in ([1, 2, 0], [2, 0, 1])
    # A label ("a") with half of the positions or more, alone against one other label or
    # against several: its excess over half stays out, the other "a" take all the other
    # positions as partners and are the partners of all of them
    for text, excess in (
        ("aabb", 0),
        ("ababab", 0),
        ("aaaabbcd", 0),
        ("aaab", 2),
        ("aaaaabcd", 2),
        ("baaaaaab", 4),
    ):
        labels = list(text)
        others = [i for i, label in enumerate(labels) if label != "a"]
        for seed in range(50):
            partners = spread_partners(labels, random.Random(seed))
            assert_partner_contract(labels, partners)
            kept = [i for i in range(len(labels)) if labels[i] == "a" and partners[i] is not None]
            assert labels.count("a") - len(kept) == excess, (text, partners)
            assert sorted(partners[i] for i in kept) == others, (text, partners)
            assert sorted(partners[i] for i in others) == kept, (text, partners)
    # other shapes: no large label, all different, labels that are not strings, a large label
    # among many small ones, and the very uneven mix of `v5_dev`
    for labels in (
        list("aabbbccd"),
        list("abcdefg"),
        [3, 1, 3, 2, 1, 2, 0],
        ["a"] * 40 + list(range(45)),
        [label for label, n in V5_DEV_SER_UNITS.items() for _ in range(n)],
    ):
        for seed in range(20):
            assert_partner_contract(labels, spread_partners(labels, random.Random(seed)))
    # labels are told apart as dictionary keys, as in `symmetric_partners`: a NaN, which is not
    # equal to itself, is still one label
    nan = float("nan")
    for seed in range(50):
        partners = spread_partners([nan, 1.0, nan, 2.0], random.Random(seed))
        assert sorted([partners[0], partners[2]]) == [1, 3], partners
        assert sorted([partners[1], partners[3]]) == [0, 2], partners


def test_spread_partners_can_draw_every_result_of_the_contract():
    # the number of results of each input is checked against the brute force; the last four
    # inputs have a label with more than half of the positions
    results = {
        "ab": 1,
        "abc": 2,
        "aabb": 4,
        "aabc": 4,
        "abcd": 9,
        "aabbc": 16,
        "aabbcc": 80,
        "aab": 2,
        "aaab": 3,
        "aaabb": 12,
        "aaabc": 12,
    }
    for text, n_results in results.items():
        labels = list(text)
        allowed = contract_matchings(labels)
        assert len(allowed) == n_results, text
        for partners in allowed:
            assert_partner_contract(labels, list(partners))
        drawn = {tuple(spread_partners(labels, random.Random(seed))) for seed in range(1500)}
        assert drawn == allowed, text


@pytest.mark.parametrize("tries", [0, 10**3])
def test_spread_partners_with_the_list_alone_or_the_tries_alone(monkeypatch, tries):
    # `SPREAD_TRIES` only bounds the work of a trade, whose position is drawn uniformly among
    # the valid ones either way: with no random try every trade lists them, with a thousand
    # tries per position no trade needs the list (a trade with one valid position misses them
    # all with a probability below e^-1000), and a broken pairing still fails fast
    monkeypatch.setattr("lwim.ft.items_v4.SPREAD_TRIES", tries)
    calls = Counter()
    for seed in range(300):
        labels = random_labels(random.Random(seed))
        rng = CountingRandom(seed)
        partners = spread_partners(labels, rng)
        assert_partner_contract(labels, partners)
        assert partners == spread_partners(labels, random.Random(seed))  # counting changes nothing
        calls += rng.calls
    used, unused = ("randrange", "choice") if tries else ("choice", "randrange")
    assert calls[used] > 0 and calls[unused] == 0, calls
    for text in ("abcd", "aabbc", "aabbcc", "aaabb"):
        labels = list(text)
        drawn = {tuple(spread_partners(labels, random.Random(seed))) for seed in range(1500)}
        assert drawn == contract_matchings(labels), text


def test_spread_partners_is_deterministic_and_uses_only_its_rng():
    labels = [label for label, n in V5_DEV_SER_UNITS.items() for _ in range(n // 10)]
    random.Random(7).shuffle(labels)
    given = list(labels)
    seed = "0:spread:train:SER"  # a string seed, as `lwim.ft.items._rng` builds them
    state, np_state = random.getstate(), np.random.get_state()
    partners = spread_partners(labels, random.Random(seed))
    assert partners == spread_partners(labels, random.Random(seed))
    assert partners == spread_partners(tuple(labels), random.Random(seed))  # any sequence
    assert partners != spread_partners(labels, random.Random("1:spread:train:SER"))
    assert labels == given
    assert random.getstate() == state
    assert all(np.array_equal(a, b) for a, b in zip(np.random.get_state(), np_state))
    # the same in every process too: a result that followed the order of a set of labels would
    # change with the hash seed, and a recipe that uses this pairing needs it to stay the same
    digest = "557e1ca5718f6cfc0c68dc49920762bf64e1f4e298dacba9e39de6ef6e3d796b"
    assert hashlib.sha256(json.dumps(partners).encode()).hexdigest() == digest


def test_spread_partners_leaves_out_a_random_excess():
    labels = list("aaaaaabb")  # four of the six "a" stay without a partner
    draws = 2000
    left_out = Counter()
    for seed in range(draws):
        partners = spread_partners(labels, random.Random(seed))
        left_out.update(i for i, p in enumerate(partners) if p is None)
    # each "a" stays out in 4 draws in 6, within 4 binomial standard errors
    assert sorted(left_out) == list(range(6))
    for i in range(6):
        assert abs(left_out[i] / draws - 4 / 6) <= binomial_tolerance(4 / 6, draws), left_out


def test_spread_partners_spreads_over_the_positions_too():
    # with labels of equal size nothing tells the positions of the other labels apart: each of
    # the six is the partner of position 0 in one draw in six, within 4 binomial standard errors
    labels = list("abcdabcd")
    others = [i for i, label in enumerate(labels) if label != labels[0]]
    draws = 3000
    partner = Counter(spread_partners(labels, random.Random(seed))[0] for seed in range(draws))
    assert sorted(partner) == others
    for i in others:
        assert abs(partner[i] / draws - 1 / 6) <= binomial_tolerance(1 / 6, draws), partner
    # and the place of a position does not count: the three "a" of `aabbac` take the two "b"
    # and the "c" as partners, so each of them, the first as the last, gets a "b" in two draws
    # in three
    labels = list("aabbac")
    draws = 6000
    with_b = Counter()
    for seed in range(draws):
        partners = spread_partners(labels, random.Random(seed))
        with_b.update(i for i in (0, 1, 4) if labels[partners[i]] == "b")
    for i in (0, 1, 4):
        assert abs(with_b[i] / draws - 2 / 3) <= binomial_tolerance(2 / 3, draws), with_b


def test_spread_partners_cites_every_other_label_on_a_balanced_set():
    sizes = dict.fromkeys(V5_DEV_SER_UNITS, 1500)
    pairs = [(t, c) for t in sizes for c in sizes if t != c]
    share = 1 / (len(sizes) - 1)  # n_c / (N - n_t) with equal sizes
    # One draw, then twenty together: every ordered pair of labels occurs, and its share of the
    # positions of the label is within 4 binomial standard errors of the formula (3.8 points
    # over 1,500 positions, 0.86 over 30,000). With 42 pairs, one seed in 400 would fail a
    # binomial by chance, and the counts of a matching vary less than that, because each label
    # is cited a fixed number of times; the seeds are fixed.
    for seeds in ([0], range(1, 21)):
        counts = cited_counts(sizes, seeds)
        trials = len(seeds) * 1500
        for pair in pairs:
            assert counts[pair] > 0, pair
            assert abs(counts[pair] / trials - share) <= binomial_tolerance(share, trials), pair


def test_spread_partners_on_the_v5_dev_mix():
    sizes = V5_DEV_SER_UNITS
    total = sum(sizes.values())
    formula = {(t, c): sizes[c] / (total - sizes[t]) for t in sizes for c in sizes if t != c}
    # one draw: every pair of labels occurs, and every share is within 4 binomial standard
    # errors of n_c / (N - n_t)
    counts = cited_counts(sizes, [0])
    for (t, c), share in formula.items():
        assert counts[t, c] > 0, (t, c)
        assert abs(counts[t, c] / sizes[t] - share) <= binomial_tolerance(share, sizes[t]), (t, c)
    # Forty draws together make the error small enough to show the limit of any matching: each
    # label is cited exactly as often as it occurs. `surprised` (176 units) is the lie of 176 of
    # the 7,678 other units, 2.29% of them, while n_c / (N - n_t) asks for 2.69% of the `angry`
    # ones and for 205.8 citations in all. `matching_shares` is the table that respects those
    # counts, at most 0.55 points away from the formula on this mix, and the pooled shares are
    # within 4 binomial standard errors of it.
    draws = 40
    counts = cited_counts(sizes, range(1, draws + 1))
    for label, n in sizes.items():
        assert sum(counts[t, label] for t in sizes if t != label) == draws * n
    asked = sum(sizes[t] * formula[t, "surprised"] for t in sizes if t != "surprised")
    assert asked == pytest.approx(205.8, abs=0.05) and sizes["surprised"] == 176
    target = matching_shares(sizes)
    assert max(abs(target[pair] - formula[pair]) for pair in formula) < 0.0055
    for (t, c), share in target.items():
        trials = draws * sizes[t]
        assert abs(counts[t, c] / trials - share) <= binomial_tolerance(share, trials), (t, c)


def test_spread_partners_work_is_near_linear():
    # Besides a fixed number of passes over the positions, the pairing works on its trades: one
    # step per random try (`randrange`) and one per position each time a trade lists them
    # (`choice`), the two ways a trade has to find its position (the test of `SPREAD_TRIES`
    # above). The `v5_dev` mix takes 0.2 steps per position. A label with half of the positions
    # takes the most, because its last trades have few positions to draw from: measured over
    # 20 seeds, 8.2 tries per position at 10,000 positions and 9.3 at 40,000 (close to
    # ln(n / 4) + 0.6) and a list or two, at most 13.6 steps per position. The bound of 20 per position at both
    # sizes leaves that room, and a pairing that listed the positions at every trade would take
    # thousands.
    def steps(labels):
        rng = CountingRandom(0)
        partners = spread_partners(labels, rng)
        assert_partner_contract(labels, partners)
        return rng.calls["randrange"] + rng.calls["choice"] * sum(p is not None for p in partners)

    total = sum(V5_DEV_SER_UNITS.values())
    inputs = {
        "v5_dev mix": lambda n: [
            label for label, units in V5_DEV_SER_UNITS.items() for _ in range(n * units // total)
        ],
        "a label just under half": lambda n: (
            ["a"] * (n // 2 - 1) + [f"b{k % 4}" for k in range(n // 2 + 1)]
        ),
        "a label with half": lambda n: ["a"] * (n // 2) + [f"b{k % 4}" for k in range(n // 2)],
        "a label above half": lambda n: ["a"] * (n - n // 3) + [f"b{k % 4}" for k in range(n // 3)],
        "two labels with half": lambda n: ["a", "b"] * (n // 2),
        "two labels near half": lambda n: ["a", "b"] * (49 * n // 100) + ["c"] * (n // 50),
        "100 labels": lambda n: [f"c{k % 100}" for k in range(n)],
        "all different": lambda n: [f"c{k}" for k in range(n)],
    }
    for name, make in inputs.items():
        for n in (10_000, 40_000):
            assert steps(make(n)) <= 20 * n, (name, n)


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
