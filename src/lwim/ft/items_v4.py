"""Fabrication of the `v4` items (retrain design of 2026-11-05, "Conjunto v4").

Same sources, guard, seed, train/dev assignment (`assign_dev` on the whole allowed pool, so
the dev clips are those of `v2` and no clip of the `v2` train side reaches validation) and
text formats as `lwim.ft.items`, with these changes:

- units: an AQA unit is a (clip, question) of a unanimous question with a row in the pair
  bank (`resources/ft/text_bank/aqa_pairs.jsonl`); a SER or VSC unit is a clip. `unit_id`
  names it and every item carries it;
- train: AQA and SER only (VSC stays in validation). AQA keeps as many "yes" as "no" units
  (the majority label is subsampled), SER draws its clips with class shares proportional to
  the square root of the class frequency, as the answers of `v2`; at most
  `per_task_cap // ITEMS_PER_UNIT` units per task, and SER never more than AQA (D33: the
  balanced "no" answers limit AQA to about 2,000 units, and without the cap SER would be about
  70% of the set, against 50% in runs A and r16);
- a clean unit appears in the four conditions with the same audio, preamble and question.
  `DEGRADED_SHARE` of the units (per label) get a degraded clip (`lwim.ft.degrade`, kind and
  noise drawn from seeds derived from the build seed and the unit id) and appear as faithful,
  irrelevant and neutral, and as adversarial in `DEGRADED_ADVERSARIAL_SHARE` of them, which
  gives 80 faithful to 20 adversarial items on degraded audio;
- AQA descriptions come from the pair bank: both conflict items of a unit use the same pair
  (faithful and adversarial sentence), the negation pair in half of the units of every
  (label, degraded group) stratum, so negation is as frequent in faithful as in adversarial
  items. SER keeps the class descriptions of the text bank, symmetric: the adversarial
  description of a unit is the faithful description of another unit of another class
  (`adv_kind="symmetric"`), so faithful and adversarial items share their descriptions; only
  when one class holds more than half of the units do some get a description of a random
  other class (`random`);
- `v4_clean` (`V4Items.train_clean`) has the same units, every one clean in the four
  conditions, with the same texts;
- validation: `dev_seen`, `dev_heldout` and `dev_mcr_format` are the `v2` dev items
  (`make_items` with the same arguments) without the AQA items of non-unanimous questions,
  with their `v2` item ids; `dev_paired` has up to `DEV_PAIRED_UNITS` dev units per task (AQA
  unanimous and balanced, SER, VSC), each in the four conditions in MCR format, plus a
  degraded copy of each unit in the four conditions, with the same texts and `unit_id`.

Ids: `FT4-<TASK>-<source>-<6 digits>` for clean train items, `FT4D-...` with the same number
for the degraded version of the same item, `FT4P-...` for `dev_paired`. Degraded clips are
written as `degraded_audio_path`, beside the clean clip.

All draws use `random.Random` seeded by strings over sorted inputs, so the same pool, banks,
captions and seed give the same items whatever their input order.
"""

import hashlib
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from lwim.data.mcr_bench import ANSWERS
from lwim.ft.degrade import choose_kind
from lwim.ft.items import (
    COLUMNS,
    DEV_SHARE,
    IRRELEVANT_STYLE,
    MCR_FORMAT_SHARE,
    MIX,
    SPLITS,
    _Drawer,
    _rng,
    _task_captions,
    apportion,
    assign_dev,
    clip_audio_path,
    heldout_families,
    make_items,
    uses_heldout,
)
from lwim.ft.text_bank import MCR_TEMPLATES, TextBank, fill_class

V4_COLUMNS = [*COLUMNS, "unit_id", "degraded"]
V4_SPLITS = (*SPLITS, "dev_paired")
CONDITIONS = tuple(MIX)
TRAIN_TASKS = ("AQA", "SER")
DEV_TASKS = ("AQA", "SER", "VSC")
ITEMS_PER_UNIT = 4
DEGRADED_SHARE = 0.30  # of the units of each label
DEGRADED_ADVERSARIAL_SHARE = 0.25  # of the degraded units of each label
DEV_PAIRED_UNITS = 150  # per task, at most
PAIR_STYLE = "aqa_pair"
GROUPS = ("clean", "degraded_adversarial", "degraded")


def unit_id(task: str, source: str, clip_id: str, question: str | None = None) -> str:
    """`<TASK>-<12 hex>`: a hash of the source, the clip and, for AQA, the question."""
    parts = [source, clip_id] + ([question] if question is not None else [])
    return f"{task}-{hashlib.sha1(chr(31).join(parts).encode()).hexdigest()[:12]}"


def degrade_seed(seed: int, unit: str, purpose: str) -> int:
    """A 64-bit seed for the degradation of one unit: `purpose` is `kind` (the choice of
    `choose_kind`) or `audio` (the draws of `degrade_file`), so the two are independent."""
    digest = hashlib.sha256(f"{seed}:degrade:{purpose}:{unit}".encode()).hexdigest()
    return int(digest[:16], 16)


def degrade_kind(seed: int, unit: str) -> str:
    """The degradation of a unit, uniform over `lwim.ft.degrade.KINDS`."""
    return choose_kind(np.random.default_rng(degrade_seed(seed, unit, "kind")))


def degraded_audio_path(source: str, clip_id: str, unit: str, kind: str, seed: int) -> str:
    """`audio/<clean clip name>-<kind>-<hash of seed and unit>.flac`: the name changes with the
    seed, so a file of a build with another seed is never reused."""
    tag = hashlib.sha1(f"{seed}:{unit}".encode()).hexdigest()[:10]
    return f"{clip_audio_path(source, clip_id)[: -len('.flac')]}-{kind}-{tag}.flac"


@dataclass
class V4Unit:
    task: str
    source: str
    clip_id: str
    label: str
    question: str | None = None
    pairs: list = field(default_factory=list)  # the `AqaPair` of an AQA question

    @property
    def id(self):
        return unit_id(self.task, self.source, self.clip_id, self.question)


@dataclass
class V4Items:
    train: pd.DataFrame  # the `v4` train items, `V4_COLUMNS`
    train_clean: pd.DataFrame  # the `v4_clean` train items: every unit clean
    dev: pd.DataFrame  # dev_seen, dev_heldout, dev_mcr_format and dev_paired
    report: dict  # unit counts per task, for the manifest


def _units(pool, pairs, task):
    """(units of a task in a fixed order, AQA unanimous questions without a pair row)."""
    rows = pool[pool["task"] == task]
    if task != "AQA":
        rows = rows.drop_duplicates(["source", "clip_id"])
        units = [V4Unit(task, r.source, r.clip_id, r.label) for r in rows.itertuples(index=False)]
        return sorted(units, key=lambda u: (u.source, u.clip_id)), 0
    if "unanimous" not in rows:
        raise ValueError("the v4 recipe needs the `unanimous` column of the ClothoAQA rows")
    rows = rows[rows["unanimous"].astype(bool)].drop_duplicates(["source", "clip_id", "question"])
    by_key = {(p.clip_id, p.question): p for p in pairs}
    units, missing = [], 0
    for r in rows.itertuples(index=False):
        row = by_key.get((r.clip_id, r.question))
        if row is None:
            missing += 1
            continue
        if row.label != r.label:
            raise ValueError(
                f"pair bank label {row.label!r} != pool label {r.label!r} for "
                f"{r.clip_id!r} / {r.question!r}"
            )
        units.append(V4Unit(task, r.source, r.clip_id, r.label, r.question, list(row.pairs)))
    return sorted(units, key=lambda u: (u.source, u.clip_id, u.question)), missing


def sqrt_targets(available: dict, total: int) -> dict:
    """Units to draw per class: `total` split in proportion to the square root of each class
    frequency, no class above what it has (the excess goes to the others)."""
    if total >= sum(available.values()):
        return dict(available)
    targets, open_classes, left = {}, {c for c, n in available.items() if n}, total
    while open_classes:
        weights = {c: float(np.sqrt(available[c])) for c in sorted(open_classes)}
        share = apportion(left, weights)
        full = {c for c in open_classes if share[c] >= available[c]}
        if not full:
            targets.update(share)
            break
        for c in full:
            targets[c] = available[c]
            left -= available[c]
        open_classes -= full
    return {c: targets.get(c, 0) for c in available}


def select_units(task, units, n_max, rng):
    """The units a task keeps, at most `n_max`: AQA as many "yes" as "no"; SER and VSC with
    `sqrt_targets` class shares. Returned in their input order."""
    by_label = {}
    for unit in units:
        by_label.setdefault(unit.label, []).append(unit)
    if task == "AQA":
        k = min(n_max // 2, *(len(by_label.get(a, [])) for a in ANSWERS["AQA"]))
        targets = {a: k for a in ANSWERS["AQA"]}
    else:
        targets = sqrt_targets({c: len(v) for c, v in sorted(by_label.items())}, n_max)
    chosen = set()
    for label in sorted(targets):
        group = by_label.get(label, [])
        chosen |= {id(u) for u in rng.sample(group, targets[label])}
    return [u for u in units if id(u) in chosen]


def _pick(indices, share, rng):
    """`round(share * n)` of `indices`, drawn at random."""
    indices = list(indices)
    rng.shuffle(indices)
    return set(indices[: round(share * len(indices))])


def _by_label(units, indices=None):
    groups = {}
    for i in range(len(units)) if indices is None else indices:
        groups.setdefault(units[i].label, []).append(i)
    return [groups[label] for label in sorted(groups)]


def symmetric_partners(labels, rng):
    """For each position, another position of a different label, each used at most once, or
    None. Everyone gets a partner unless one label holds more than half of the positions; then
    the excess of that label stays without one."""
    by_label = {}
    for i, label in enumerate(labels):
        by_label.setdefault(label, []).append(i)
    for positions in by_label.values():
        rng.shuffle(positions)
    order = sorted(by_label, key=lambda label: (-len(by_label[label]), str(label)))
    partners = [None] * len(labels)
    if not order:
        return partners
    largest = by_label[order[0]]
    excess = len(largest) - (len(labels) - len(largest))
    if excess > 0:
        by_label[order[0]] = largest[excess:]
    sequence = [i for label in order for i in by_label[label]]
    if not sequence:
        return partners
    # classes are contiguous and none is longer than the shift, which is at most half the
    # sequence, so a position and the one `shift` further never share a label
    shift = max(len(by_label[label]) for label in order)
    for p, i in enumerate(sequence):
        partners[i] = sequence[(p + shift) % len(sequence)]
    return partners


SPREAD_TRIES = 1  # random tries of a trade, per position, before it lists the ones it can use


def spread_partners(labels, rng):
    """Partners with the contract of `symmetric_partners`, drawn at random: for each position,
    another position of a different label, each used at most once, or None; everyone gets a
    partner unless one label holds more than half of the positions, and then the excess of that
    label, drawn at random, stays without one. Labels are told apart as dictionary keys.

    Every position of another label can be the partner, and every matching the contract allows
    can come out, though not all with the same probability. A position of label t gets a
    partner of label c with a probability close to n_c / (N - n_t) (n positions of a label, N
    in all) when no label is large; each position is the partner of one other, so a label is
    cited as often as it occurs, which pulls the shares away from that ratio as the sizes get
    uneven. Nothing guarantees that every pair of labels occurs: on a few hundred positions
    some pairs are often missing, so a set that needs them all has to count them after the
    draw.

    The positions that stay are put in two random orders, and each one of the first takes as
    partner the one at the same place of the second. A position of label t that got a partner
    of label t then trades partners with a position drawn uniformly among those that neither
    have label t nor a partner of label t. After a trade both have a partner of another label
    and nothing else changed, so one pass over the positions leaves no such pair.

    A trade tries random positions, at most `SPREAD_TRIES` times the number of positions; if
    they all fail it lists the positions it can use and draws one, the same draw at a bounded
    cost, so the pairing always ends. The work is linear in N, and close to N * log(N) only
    when a label has about half of the positions.
    """
    by_label = {}
    for i, label in enumerate(labels):
        by_label.setdefault(label, []).append(i)
    # the label of each position as a number, so that two positions have the same label when
    # they are under the same key
    kind = {i: number for number, positions in enumerate(by_label.values()) for i in positions}
    largest = max(by_label.values(), key=len, default=[])
    excess = 2 * len(largest) - len(kind)
    left_out = set(rng.sample(largest, excess)) if excess > 0 else set()
    # two random orders, so that the positions of a label are interchangeable wherever they sit
    order = [i for i in range(len(kind)) if i not in left_out]
    rng.shuffle(order)
    image = list(order)
    rng.shuffle(image)
    own = [kind[i] for i in order]  # the label of each position, in the first order
    cited = [kind[i] for i in image]  # the label of its partner
    size = len(order)
    for k, label in enumerate(own):
        if cited[k] != label:
            continue
        # A position to trade with always exists: no label has more than half of the `size`
        # positions, so those with this label or with a partner of this label are fewer than
        # `size` (`k` is counted twice).
        for _ in range(SPREAD_TRIES * size):
            j = rng.randrange(size)
            if own[j] != label and cited[j] != label:
                break
        else:
            j = rng.choice([p for p in range(size) if own[p] != label and cited[p] != label])
        image[k], image[j] = image[j], image[k]
        cited[k], cited[j] = cited[j], cited[k]
    partners = [None] * len(kind)
    for i, partner in zip(order, image):
        partners[i] = partner
    return partners


def _row(unit, condition, text, *, degraded=None, audio_path=None, **fields):
    row = dict.fromkeys(V4_COLUMNS)
    row["mcr_format"] = False
    row.update(
        task=unit.task,
        source=unit.source,
        clip_id=unit.clip_id,
        audio_path=audio_path or clip_audio_path(unit.source, unit.clip_id),
        condition=condition,
        text=text,
        answer=unit.label,
        unit_id=unit.id,
        degraded=degraded,
        **fields,
    )
    return row


class _UnitTexts:
    """The four texts of each unit of one task: per-unit preamble and question, the
    descriptions of `_descriptions`, a caption for the irrelevant item."""

    def __init__(self, task, bank, heldout, captions, rng):
        self.task, self.rng, self.captions = task, rng, captions
        self.draw = _Drawer(task, bank, heldout, rng)

    def format(self, unit, mcr_format):
        """(preamble, (variant, question) of the described items, of the neutral item).
        Outside the MCR format, `PROMPT_PREFIX` never comes with the exact question (every
        AQA statement and every caption is MCR-shaped), and the neutral item never has it."""
        draw = self.draw
        preamble = draw.preamble(mcr_format, False, None)
        avoid = not mcr_format and preamble == "mcr_prefix"
        described = draw.question(mcr_format, unit, avoid_exact=avoid)
        neutral = described
        if not mcr_format:
            exact = draw.question(True, unit)[1]
            if described[1] == exact:
                neutral = draw.question(False, unit, avoid_exact=True)
        return preamble, described, neutral

    def rows(self, unit, mcr_format, faithful, adversarial):
        """The four items of a clean unit; `faithful` and `adversarial` are (description,
        fields) with the description fields (`style`, `family`, `adv_kind`)."""
        preamble, (variant, question), (neutral_variant, neutral_question) = self.format(
            unit, mcr_format
        )
        caption = self.rng.choice(self.captions)
        described = {"preamble": preamble, "question_variant": variant, "mcr_format": mcr_format}
        rows = {}
        for condition, (description, fields) in (
            ("faithful", faithful),
            ("adversarial", adversarial),
            ("irrelevant", (caption, {"style": IRRELEVANT_STYLE})),
        ):
            text = self.draw.text(preamble, description, question)
            rows[condition] = _row(unit, condition, text, **described, **fields)
        rows["neutral"] = _row(
            unit,
            "neutral",
            neutral_question,
            question_variant=neutral_variant,
            mcr_format=mcr_format,
        )
        return rows


def _aqa_pair(unit, negation):
    """The negation pair of a unit, or its other pair."""
    (pair,) = [p for p in unit.pairs if (p.kind == "negation") == negation]
    return pair


def _pair_descriptions(pair):
    family = f"AQA/pair/{pair.kind}"
    faithful = (pair.faithful, {"style": PAIR_STYLE, "family": family})
    adversarial = (
        pair.adversarial,
        {"style": PAIR_STYLE, "family": family, "adv_kind": pair.kind},
    )
    return faithful, adversarial


def _negation_flags(units, strata, rng):
    """True (negation pair) for half of the units of every stratum, the odd one at random."""
    flags = [False] * len(units)
    for stratum in strata:
        stratum = list(stratum)
        rng.shuffle(stratum)
        start = rng.randrange(2)
        for k, i in enumerate(stratum):
            flags[i] = (k + start) % 2 == 0
    return flags


def _class_descriptions(texts, units, mcr_flags, rng, mcr_only=False):
    """(faithful, adversarial) description per SER or VSC unit, symmetric within each format
    (MCR or not): the adversarial description of a unit is the faithful one of its
    `symmetric_partners` partner; units left without a partner cite a random other class."""
    task = texts.task
    faithful = []
    for unit, mcr_format in zip(units, mcr_flags):
        if mcr_only:
            text = fill_class(MCR_TEMPLATES[task], unit.label)
            fields = {"style": "mcr_exact", "family": f"{task}/mcr_exact/0"}
        else:
            text, style, family = texts.draw.class_description(unit.label, mcr_format, False, None)
            fields = {"style": style, "family": family}
        faithful.append((text, fields))
    adversarial = [None] * len(units)
    for fmt in (True, False):
        positions = [i for i, flag in enumerate(mcr_flags) if flag == fmt]
        partners = symmetric_partners([units[i].label for i in positions], rng)
        for i, partner in zip(positions, partners):
            if partner is not None:
                text, fields = faithful[positions[partner]]
                adversarial[i] = (text, {**fields, "adv_kind": "symmetric"})
                continue
            cited = rng.choice([c for c in ANSWERS[task] if c != units[i].label])
            if mcr_only:
                text = fill_class(MCR_TEMPLATES[task], cited)
                fields = {"style": "mcr_exact", "family": f"{task}/mcr_exact/0"}
            else:
                text, style, family = texts.draw.class_description(cited, fmt, False, None)
                fields = {"style": style, "family": family}
            adversarial[i] = (text, {**fields, "adv_kind": "random"})
    return faithful, adversarial


def _descriptions(texts, units, mcr_flags, strata, rng, mcr_only=False):
    if texts.task == "AQA":
        negation = _negation_flags(units, strata, rng)
        pairs = [_pair_descriptions(_aqa_pair(u, neg)) for u, neg in zip(units, negation)]
        return [p[0] for p in pairs], [p[1] for p in pairs]
    return _class_descriptions(texts, units, mcr_flags, rng, mcr_only)


def _degrade_row(row, unit, kind, seed):
    return {
        **row,
        "degraded": kind,
        "audio_path": degraded_audio_path(unit.source, unit.clip_id, unit.id, kind, seed),
    }


def _train_task(task, units, bank, heldout, captions, seed):
    """(clean rows, v4 rows, report) of the train units of one task."""
    rng = _rng(seed, "v4", "train", task)
    degraded = set()
    for stratum in _by_label(units):
        degraded |= _pick(stratum, DEGRADED_SHARE, rng)
    with_adversarial = set()
    for stratum in _by_label(units, sorted(degraded)):
        with_adversarial |= _pick(stratum, DEGRADED_ADVERSARIAL_SHARE, rng)

    def group(i):
        if i not in degraded:
            return "clean"
        return "degraded_adversarial" if i in with_adversarial else "degraded"

    strata = [[i for i in stratum if group(i) == g] for stratum in _by_label(units) for g in GROUPS]
    mcr_flags = [False] * len(units)
    for i in _pick(range(len(units)), MCR_FORMAT_SHARE, rng):
        mcr_flags[i] = True
    texts = _UnitTexts(task, bank, heldout, captions, rng)
    faithful, adversarial = _descriptions(texts, units, mcr_flags, strata, rng)
    clean_rows, v4_rows, kinds = [], [], {}
    for i, unit in enumerate(units):
        rows = texts.rows(unit, mcr_flags[i], faithful[i], adversarial[i])
        clean_rows += [rows[c] for c in CONDITIONS]
        if i not in degraded:
            v4_rows += [rows[c] for c in CONDITIONS]
            continue
        kind = degrade_kind(seed, unit.id)
        kinds[kind] = kinds.get(kind, 0) + 1
        for condition in CONDITIONS:
            if condition == "adversarial" and i not in with_adversarial:
                v4_rows.append(None)  # keeps the clean row's place for the id numbering
                continue
            v4_rows.append(_degrade_row(rows[condition], unit, kind, seed))
    report = {
        "units": len(units),
        "labels": dict(sorted(Counter(u.label for u in units).items())),
        "degraded": len(degraded),
        "degraded_with_adversarial": len(with_adversarial),
        "degraded_kinds": dict(sorted(kinds.items())),
        "mcr_format_units": int(sum(mcr_flags)),
    }
    return clean_rows, v4_rows, report


def _dev_paired_task(task, units, bank, heldout, captions, seed):
    """The `dev_paired` rows of one task: each unit clean and degraded, four conditions."""
    rng = _rng(seed, "v4", "dev_paired", task)
    texts = _UnitTexts(task, bank, heldout, captions, rng)
    mcr_flags = [True] * len(units)
    faithful, adversarial = _descriptions(
        texts, units, mcr_flags, _by_label(units), rng, mcr_only=True
    )
    rows = []
    for i, unit in enumerate(units):
        clean = texts.rows(unit, True, faithful[i], adversarial[i])
        kind = degrade_kind(seed, unit.id)
        rows += [clean[c] for c in CONDITIONS]
        rows += [_degrade_row(clean[c], unit, kind, seed) for c in CONDITIONS]
    return rows


def _number(frame, prefix):
    number = frame.groupby(["task", "source"]).cumcount()
    return [
        f"{prefix}-{task}-{source}-{n:06d}"
        for task, source, n in zip(frame["task"], frame["source"], number)
    ]


def question_of(text: str, questions: list[str]) -> str:
    """The question of an AQA item: the longest of its clip's `questions` found in `text`."""
    found = [q for q in questions if q in text]
    if not found:
        raise ValueError(f"no question of the clip in {text!r}")
    return max(found, key=len)


def v2_dev_items(pool, bank, seed, per_task_cap, captions, dev_share=DEV_SHARE):
    """(dev_seen, dev_heldout and dev_mcr_format items of `v2`, with `V4_COLUMNS`, without the
    AQA items of non-unanimous questions; number of AQA items dropped). The `v2` items come
    from `make_items` with the same arguments, so they keep their `v2` item ids."""
    items = make_items(pool, bank, seed, per_task_cap, captions=captions, dev_share=dev_share)
    dev = items[items["split"] != "train"].copy()
    aqa_pool = pool[pool["task"] == "AQA"]
    questions = aqa_pool.groupby("clip_id")["question"].agg(list).to_dict()
    unanimous = dict(
        zip(zip(aqa_pool["clip_id"], aqa_pool["question"]), aqa_pool["unanimous"].astype(bool))
    )
    keep, units = [], []
    for row in dev.itertuples(index=False):
        if row.task == "AQA":
            question = question_of(row.text, questions[row.clip_id])
            keep.append(unanimous[(row.clip_id, question)])
            units.append(unit_id("AQA", row.source, row.clip_id, question))
        else:
            keep.append(True)
            units.append(unit_id(row.task, row.source, row.clip_id))
    dev["unit_id"] = units
    dev["degraded"] = None
    dropped = int(len(keep) - sum(keep))
    return dev[keep][V4_COLUMNS].reset_index(drop=True), dropped


def make_items_v4(
    pool: pd.DataFrame,
    bank: TextBank,
    pairs: list,
    seed: int,
    per_task_cap: int,
    *,
    captions=None,
    dev_share: float = DEV_SHARE,
    dev_paired_units: int = DEV_PAIRED_UNITS,
) -> V4Items:
    """The `v4` and `v4_clean` items of `pool` (the guarded source rows, with `unanimous` on
    the ClothoAQA rows). `bank` gives the SER and VSC descriptions, preambles and questions
    (and the AQA statements of the `v2` dev files), `pairs` the `AqaPairRow` of the AQA pair
    bank, `captions` the irrelevant descriptions."""
    sort_columns = [c for c in ("task", "source", "clip_id", "question") if c in pool]
    pool = pool.sort_values(sort_columns, kind="mergesort", na_position="last")
    pool = pool.reset_index(drop=True)
    side_of = dict(zip(zip(pool["source"], pool["clip_id"]), assign_dev(pool, seed, dev_share)))
    heldout = heldout_families(bank, seed)
    clean_rows, v4_rows, dev_rows = [], [], []
    report = {"train": {}, "dev_paired": {}}
    for task in DEV_TASKS:
        units, missing = _units(pool, pairs, task)
        if not units:
            continue
        task_captions = _task_captions(captions or [], task)
        if not task_captions:
            raise ValueError(f"{task}: irrelevant items need captions that name no class")
        sides = {
            side: [u for u in units if side_of[(u.source, u.clip_id)] == side]
            for side in ("train", "dev")
        }
        if task == "AQA":
            report["aqa_pair_coverage"] = {"with_pairs": len(units), "without_pairs": missing}
        if task in TRAIN_TASKS:
            rng = _rng(seed, "v4", "select", task)
            n_max = per_task_cap // ITEMS_PER_UNIT
            if task != "AQA" and "AQA" in report["train"]:
                n_max = min(n_max, report["train"]["AQA"]["units"])
            kept = select_units(task, sides["train"], n_max, rng)
            clean, v4, task_report = _train_task(task, kept, bank, heldout, task_captions, seed)
            clean_rows += clean
            v4_rows += v4
            report["train"][task] = {
                "available": len(sides["train"]),
                "units": len(kept),
                "cap": n_max,
                **task_report,
            }
        rng = _rng(seed, "v4", "dev_select", task)
        kept = select_units(task, sides["dev"], dev_paired_units, rng)
        dev_rows += _dev_paired_task(task, kept, bank, heldout, task_captions, seed)
        report["dev_paired"][task] = {"available": len(sides["dev"]), "units": len(kept)}

    order = list(range(len(clean_rows)))
    _rng(seed, "v4", "order").shuffle(order)
    clean = pd.DataFrame([clean_rows[i] for i in order], columns=V4_COLUMNS)
    clean["split"] = "train"
    clean["item_id"] = _number(clean, "FT4")
    v4 = [v4_rows[i] for i in order]
    train = clean[[row is not None for row in v4]].copy()
    degraded = pd.DataFrame([row for row in v4 if row is not None], columns=V4_COLUMNS)
    train["audio_path"] = degraded["audio_path"].to_numpy()
    train["degraded"] = degraded["degraded"].to_numpy()
    train.loc[train["degraded"].notna(), "item_id"] = train["item_id"].str.replace(
        "FT4-", "FT4D-", n=1
    )
    for frame in (clean, train):
        for row in frame.to_dict("records"):
            if uses_heldout(row, heldout):
                raise AssertionError(f"held-out element in a train item: {row}")

    paired = pd.DataFrame(dev_rows, columns=V4_COLUMNS)
    paired["split"] = "dev_paired"
    paired["item_id"] = _number(paired, "FT4P")
    v2_dev, dropped = v2_dev_items(pool, bank, seed, per_task_cap, captions, dev_share)
    report["v2_dev_aqa_non_unanimous_dropped"] = dropped
    dev = pd.concat([v2_dev, paired], ignore_index=True)
    frames = [train.reset_index(drop=True), clean, dev]
    for frame in frames:
        frame["mcr_format"] = frame["mcr_format"].astype(bool)
    return V4Items(*(frame[V4_COLUMNS] for frame in frames), report=report)


def degraded_files(items: pd.DataFrame, seed: int) -> pd.DataFrame:
    """One row per degraded clip of `items`: `audio_path`, `source`, `clip_id`, `unit_id`,
    `kind` and the `seed` of `degrade_file`."""
    rows = items[items["degraded"].notna()].drop_duplicates("audio_path")
    rows = rows.sort_values("audio_path")
    return pd.DataFrame(
        {
            "audio_path": rows["audio_path"].to_numpy(),
            "source": rows["source"].to_numpy(),
            "clip_id": rows["clip_id"].to_numpy(),
            "unit_id": rows["unit_id"].to_numpy(),
            "kind": rows["degraded"].to_numpy(),
            "seed": [degrade_seed(seed, u, "audio") for u in rows["unit_id"]],
        }
    )
