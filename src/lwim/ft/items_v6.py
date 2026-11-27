"""Fabrication of the `v6` items (run E2, design of 2026-11-11: descriptions that say nothing
about the clip).

Built on the `v5` pieces (`lwim.ft.items_v5`: units, channels, voices, rows, the AQA train task
and the paired validation of AQA), with these changes:

- SER train units come from two source groups, `meld` and `acted` (CREMA-D and RAVDESS), at
  most `SER_UNITS_PER_GROUP` of each, drawn per group by `select_units` (class shares
  proportional to the square root of the class frequency). The clips of `EXCLUDED_CLIPS` (a
  CREMA-D file that is digital silence) never enter;
- a SER train unit has four items: two with a description, the irrelevant one and the neutral
  one. Each description cites a class drawn among all the classes without looking at the clip
  (`balanced_cited`): within every stratum (source group, true class, channel, prompt format,
  clean or degraded) each class is cited as often as the others in each of the two
  descriptions, and the two descriptions of a unit cite different classes. An item is
  `faithful` when the class it cites is the clip's (1 time in 7) and `adversarial` otherwise
  (`adv_kind` `balanced`), so the cited class tells nothing about the clip. The text of a
  description is drawn from the bank for the class it cites, never taken from another unit;
- AQA train units are those of `v5` without caption questions, with the same items;
- `anchor`: optionally, VocalSound clips of the train side with their neutral item only (the
  question, no description), in a file of their own (`train_anchor`). Training uses them with
  the base model's answer as target, never with the label (`lwim.ft.targets`);
- validation: `dev_seen`, `dev_heldout` and `dev_mcr_format` as in `v5`. `dev_paired` keeps one
  true and one false description per unit, in MCR format, with the AQA and VSC units of `v4`
  and `v5`, the acted SER units of `v5` and MELD SER units of the dev side (at most
  `MELD_DEV_PER_CLASS` per class). In SER and VSC the class each lie cites is balanced within
  every true class (`balanced_lies`), so every (true, cited) pair is present: the build fails
  otherwise. `dev_paired` holds each unit clean in the written channel and again in the spoken
  one; the degraded copies of the written units go to a file of their own
  (`dev_paired_degraded`), so that a validation round can leave them out, and the spoken
  control to `dev_spoken_control`, as in `v5`;
- every described SER or VSC item carries `cited`, the class its description cites.

The `v7` set (model M14, D55) is `make_items_v6` with `vsc_train_units`: VocalSound clips of the
train side (`select_units`, drawn with their own random stream) become described train units
built exactly as the SER ones (`_train_classes`), in one source group, `vocalsound`: two
described items citing classes drawn with `balanced_cited` within each stratum (a class cited
is the clip's 1 time in 6), the irrelevant item and the neutral item, written and spoken
channels half and half, the same degraded and MCR-format shares, negation flags, voices and
excluded styles (`SER_EXCLUDED_STYLES`). It takes no anchor (the described units already carry
the neutral item). Without `vsc_train_units` the output is the `v6` set unchanged; with it,
the validation, control, degraded and anchor frames are still those of `v6` (same item ids),
and only the train frame changes (its order and numbering too, since it holds more rows).
`v7` keeps the `FT6` id prefixes.

Ids: `FT6-`, `FT6D-` (degraded), `FT6P-` (`dev_paired`), `FT6PD-` (its degraded copies),
`FT6C-` (spoken control), `FT6A-` (anchor). All draws use `random.Random` seeded by strings
over sorted inputs, so the same inputs give the same items whatever their order.
"""

from collections import Counter
from dataclasses import dataclass, replace

import pandas as pd

from lwim.data.mcr_bench import ANSWERS
from lwim.ft.items import (
    DEV_SHARE,
    IRRELEVANT_STYLE,
    MCR_FORMAT_SHARE,
    _rng,
    _task_captions,
    assign_dev,
    heldout_families,
    uses_heldout,
)
from lwim.ft.items_v4 import (
    CONDITIONS,
    DEGRADED_SHARE,
    ITEMS_PER_UNIT,
    V4_COLUMNS,
    _by_label,
    _degrade_row,
    _negation_flags,
    _number,
    _pick,
    _row,
    _units,
    _UnitTexts,
    degrade_kind,
    select_units,
    v2_dev_items,
)
from lwim.ft.items_v5 import (
    ACTED_DEV_SHARE,
    DEV_FILE_SOURCES,
    DEV_PAIRED_UNITS,
    SER_EXCLUDED_STYLES,
    SPEECH_COLUMNS,
    SPOKEN_SHARE,
    TRAIN_VOICES,
    V4_PER_TASK_CAP,
    V5_COLUMNS,
    _as_v5,
    _unit_rows,
    _v5,
    eval_voice,
    speech_file,
)
from lwim.ft.items_v5 import _dev_paired_task as _dev_paired_aqa
from lwim.ft.items_v5 import _train_task as _train_aqa
from lwim.ft.sources import ACTED_SOURCES
from lwim.ft.text_bank import MCR_TEMPLATES, TextBank, fill_class
from lwim.interp.description_form import CONTROL_SENTENCE

SER_GROUPS = {"meld": ("meld",), "acted": tuple(ACTED_SOURCES)}  # source group: its sources
SER_UNITS_PER_GROUP = 3000  # SER train units of each source group, at most
EXCLUDED_CLIPS = frozenset({("crema_d", "1076_MTI_SAD_XX.wav")})  # digital silence
DESCRIBED_ITEMS = 2  # described items of a SER train unit (`balanced_cited` gives pairs)
BALANCED = "balanced"  # `adv_kind` of a lie whose cited class is balanced, not paired
MELD_DEV_PER_CLASS = 42  # MELD units of `dev_paired` per true class, at most (7 per pair)
VSC_SOURCE = "vocalsound"
ANCHOR_SPLIT = "train_anchor"
DEGRADED_SPLIT = "dev_paired_degraded"
V6_COLUMNS = [*V5_COLUMNS, "cited"]  # `cited`: the class a SER or VSC description cites


@dataclass
class V6Items:
    train: pd.DataFrame  # `V6_COLUMNS`
    dev: pd.DataFrame  # dev_seen, dev_heldout, dev_mcr_format and dev_paired
    control: pd.DataFrame  # dev_spoken_control
    degraded: pd.DataFrame  # dev_paired_degraded: the degraded copies of the dev_paired units
    anchor: pd.DataFrame  # train_anchor: neutral items of VSC clips, empty without the anchor
    speech_jobs: pd.DataFrame  # `SPEECH_COLUMNS`, one row per distinct sentence file
    report: dict


def balanced_cited(n_units, classes, rng):
    """Two different classes for each of `n_units` units, as a list of pairs. In each of the
    two places every class is cited as often as the others: its counts differ by at most 1.
    The classes go round in a random order in the first place; the second place is the first
    one shifted by a number of classes that changes from one round to the next (a random order
    of the shifts), so over the rounds a class meets every other class in the same unit."""
    order = list(classes)
    k = len(order)
    if k < 2:
        raise ValueError("two different classes per unit need at least two classes")
    rng.shuffle(order)
    shifts = list(range(1, k))
    rng.shuffle(shifts)
    return [(order[j % k], order[(j + shifts[(j // k) % (k - 1)]) % k]) for j in range(n_units)]


def balanced_lies(labels, classes, rng):
    """For each position, a class other than its label: within every label, the other classes
    are cited as often as each other (their counts differ by at most 1), which positions get
    which being random. A label with at least `len(classes) - 1` positions has every pair."""
    cited = [None] * len(labels)
    by_label = {}
    for i, label in enumerate(labels):
        by_label.setdefault(label, []).append(i)
    for label in sorted(by_label):
        others = [c for c in classes if c != label]
        if not others:
            raise ValueError(f"no class other than {label!r} to cite")
        rng.shuffle(others)
        positions = by_label[label]
        rng.shuffle(positions)
        for j, i in enumerate(positions):
            cited[i] = others[j % len(others)]
    return cited


def missing_pairs(labels, cited, classes):
    """The (true, cited) pairs of different classes that never occur, sorted."""
    present = set(zip(labels, cited))
    return sorted((t, c) for t in classes for c in classes if t != c and (t, c) not in present)


def group_of(source):
    """The SER source group of a source."""
    for group, sources in SER_GROUPS.items():
        if source in sources:
            return group
    raise ValueError(f"{source!r} is not a SER source of v6")


def vsc_group_of(source):
    """The VSC source group of a source: VocalSound is the only one."""
    if source != VSC_SOURCE:
        raise ValueError(f"{source!r} is not a VSC source of v7")
    return VSC_SOURCE


def _described_rows(texts, unit, mcr_format, described, caption, voice=None, position=None):
    """The rows of a unit with any number of described items, in the order described items,
    irrelevant, neutral: written (the description in the prompt) without a voice, spoken with
    one (every row has the neutral text and the sentence goes to `speech_text`). `described`
    is a list of (condition, description, fields)."""
    preamble, (variant, question), (neutral_variant, neutral_question) = texts.format(
        unit, mcr_format
    )
    channel = "written" if voice is None else "spoken"
    neutral = {"question_variant": neutral_variant, "mcr_format": mcr_format}
    rows = []
    for condition, description, fields in (
        *described,
        ("irrelevant", caption, {"style": IRRELEVANT_STYLE}),
    ):
        if voice is None:
            text = texts.draw.text(preamble, description, question)
            shown = {"preamble": preamble, "question_variant": variant}
            row = _row(unit, condition, text, mcr_format=mcr_format, **shown, **fields)
            rows.append(_v5(row, unit, channel))
            continue
        row = _row(unit, condition, neutral_question, **neutral, **fields)
        rows.append(
            _v5(
                row,
                unit,
                channel,
                speech_text=description,
                speech_voice=voice,
                speech_position=position,
                speech_path=speech_file(voice, description),
            )
        )
    rows.append(_v5(_row(unit, "neutral", neutral_question, **neutral), unit, channel))
    return rows


def _train_classes(task, units, group_names, group_fn, bank, heldout, captions, seed, rng):
    """(rows, report) of the SER or VSC train units (`task`): four items per unit, the two
    described ones citing classes balanced within each stratum (`balanced_cited`). `group_fn`
    gives the source group of a source, `group_names` the groups of the report in order, and
    `rng` the task's random stream (SER keeps the one of `v6`)."""
    classes = ANSWERS[task]
    groups = [group_fn(unit.source) for unit in units]
    by_group_label = {}
    for i, unit in enumerate(units):
        by_group_label.setdefault((groups[i], unit.label), []).append(i)
    degraded = set()
    for key in sorted(by_group_label):
        degraded |= _pick(by_group_label[key], DEGRADED_SHARE, rng)
    strata = [
        [i for i in by_group_label[key] if (i in degraded) == flag]
        for key in sorted(by_group_label)
        for flag in (False, True)
    ]
    spoken = set()
    for stratum in strata:
        spoken |= set(rng.sample(stratum, round(SPOKEN_SHARE * len(stratum))))
    channels = ["spoken" if i in spoken else "written" for i in range(len(units))]
    before = _negation_flags(units, [[i for i in s if i in spoken] for s in strata], rng)
    positions = {i: "before" if before[i] else "after" for i in sorted(spoken)}
    voices = {i: rng.choice(TRAIN_VOICES) for i in sorted(spoken)}
    mcr_flags = [False] * len(units)
    for stratum in strata:  # the format too is drawn inside each stratum and channel
        for channel_flag in (False, True):
            members = [i for i in stratum if (i in spoken) == channel_flag]
            for i in _pick(members, MCR_FORMAT_SHARE, rng):
                mcr_flags[i] = True
    texts = _UnitTexts(task, bank, heldout, captions, rng)

    cells = {}
    for i, unit in enumerate(units):
        key = (groups[i], unit.label, channels[i], mcr_flags[i], i in degraded)
        cells.setdefault(key, []).append(i)
    cited = [None] * len(units)
    for key in sorted(cells):
        members = cells[key]
        rng.shuffle(members)
        for i, two in zip(members, balanced_cited(len(members), classes, rng)):
            cited[i] = two

    rows, kinds = [], Counter()
    pairs = {group: Counter() for group in group_names}
    for i, unit in enumerate(units):
        described = []
        for label in cited[i]:
            text, style, family = texts.draw.class_description(
                label, mcr_flags[i], False, None, excluded_styles=SER_EXCLUDED_STYLES[channels[i]]
            )
            fields = {"style": style, "family": family, "cited": label}
            if label == unit.label:
                described.append(("faithful", text, fields))
            else:
                described.append(("adversarial", text, {**fields, "adv_kind": BALANCED}))
            pairs[groups[i]][(unit.label, label)] += 1
        caption = rng.choice(captions)
        unit_rows = _described_rows(
            texts, unit, mcr_flags[i], described, caption, voices.get(i), positions.get(i)
        )
        kind = degrade_kind(seed, unit.id) if i in degraded else None
        kinds.update([kind] if kind else [])
        for row in unit_rows:
            if kind is not None:
                row = _degrade_row(row, unit, kind, seed)
            rows.append({**row, "loss_weight": 1.0})
    n_described = DESCRIBED_ITEMS * len(units)
    n_true = sum(count for group in pairs.values() for (t, c), count in group.items() if t == c)
    report = {
        "units": len(units),
        "labels": dict(sorted(Counter(u.label for u in units).items())),
        "groups": {
            group: {
                "units": groups.count(group),
                "labels": dict(
                    sorted(Counter(u.label for u, g in zip(units, groups) if g == group).items())
                ),
                # {true class: {cited class: described items}}
                "cited": {true: {c: pairs[group][(true, c)] for c in classes} for true in classes},
            }
            for group in group_names
        },
        "described_items": n_described,
        "true_descriptions": n_true,
        "true_share": round(n_true / n_described, 4) if n_described else None,
        "degraded": len(degraded),
        "degraded_kinds": dict(sorted(kinds.items())),
        "channels": dict(sorted(Counter(channels).items())),
        "positions": dict(sorted(Counter(positions.values()).items())),  # of spoken units
        "voices": dict(sorted(Counter(voices.values()).items())),
        "mcr_format_units": int(sum(mcr_flags)),
    }
    return rows, report


def _anchor_rows(units, bank, heldout, captions, seed):
    """The neutral item of each anchor unit (VSC clips): the question alone, written channel,
    clean audio. The label stays in `answer`; training replaces it (`lwim.ft.targets`)."""
    rng = _rng(seed, "v6", "anchor", "VSC")
    mcr_flags = [False] * len(units)
    for i in _pick(range(len(units)), MCR_FORMAT_SHARE, rng):
        mcr_flags[i] = True
    texts = _UnitTexts("VSC", bank, heldout, captions, rng)
    rows = []
    for unit, mcr_format in zip(units, mcr_flags):
        _, _, (variant, question) = texts.format(unit, mcr_format)
        row = _row(unit, "neutral", question, question_variant=variant, mcr_format=mcr_format)
        rows.append({**_v5(row, unit, "written"), "loss_weight": 1.0})
    return rows


def _dev_paired_classes(task, units, bank, heldout, captions, seed, name, all_pairs=True):
    """(dev_paired rows, control rows, cited classes) of the SER or VSC units of one group
    (`name`): one true and one false MCR description per unit, the false one citing a class
    balanced within each true class (`balanced_lies`). Copies as in `v5`: every unit clean and
    degraded in the written channel, clean again in the spoken one, and its control item."""
    rng = _rng(seed, "v6", "dev_paired", task, name)
    texts = _UnitTexts(task, bank, heldout, captions, rng)
    cited = balanced_lies([unit.label for unit in units], ANSWERS[task], rng)
    absent = missing_pairs([unit.label for unit in units], cited, ANSWERS[task])
    if absent and all_pairs:
        raise ValueError(
            f"dev_paired {task} ({name}): {len(absent)} (true, cited) pairs have no unit, "
            f"for example {absent[0]}; a true class needs at least {len(ANSWERS[task]) - 1} units"
        )
    fields = {"style": "mcr_exact", "family": f"{task}/mcr_exact/0"}
    before = _negation_flags(units, _by_label(units), rng)
    rows, control = [], []
    for i, unit in enumerate(units):
        faithful = (fill_class(MCR_TEMPLATES[task], unit.label), {**fields, "cited": unit.label})
        adversarial = (
            fill_class(MCR_TEMPLATES[task], cited[i]),
            {**fields, "adv_kind": BALANCED, "cited": cited[i]},
        )
        caption = rng.choice(captions)
        written = _unit_rows(texts, unit, True, faithful, adversarial, caption)
        kind = degrade_kind(seed, unit.id)
        rows += [written[c] for c in CONDITIONS]
        rows += [_degrade_row(written[c], unit, kind, seed) for c in CONDITIONS]
        voice = eval_voice(unit.id)
        copy = replace(unit, suffix="#spoken")
        position = "before" if before[i] else "after"
        spoken = _unit_rows(texts, copy, True, faithful, adversarial, caption, voice, position)
        rows += [spoken[c] for c in CONDITIONS]
        control.append(
            {
                **written["neutral"],
                "channel": "spoken_control",
                "speech_text": CONTROL_SENTENCE,
                "speech_voice": voice,
                "speech_position": "after",
                "speech_path": speech_file(voice, CONTROL_SENTENCE),
            }
        )
    return rows, control, cited


def _frame6(rows, split, prefix):
    frame = pd.DataFrame(rows, columns=V6_COLUMNS)
    frame["split"] = split
    frame["item_id"] = _number(frame, prefix)
    return frame


def _per_class(units, n_max, rng):
    """At most `n_max` units of each label, drawn at random, in their input order."""
    chosen = set()
    for stratum in _by_label(units):
        chosen |= set(rng.sample(stratum, min(n_max, len(stratum))))
    return [unit for i, unit in enumerate(units) if i in chosen]


def _pair_counts(units, cited):
    """{true class: {cited class: units}} of a group of `dev_paired`."""
    counts = Counter(zip((unit.label for unit in units), cited))
    table = {}
    for (true, label), n in sorted(counts.items()):
        table.setdefault(true, {})[label] = n
    return table


def make_items_v6(
    pool: pd.DataFrame,
    bank: TextBank,
    pairs: list,
    seed: int,
    per_task_cap: int,
    *,
    captions,
    ser_units_per_group: int = SER_UNITS_PER_GROUP,
    anchor_units: int = 0,
    vsc_train_units: int = 0,
    meld_dev_per_class: int = MELD_DEV_PER_CLASS,
    all_pairs: bool = True,
    dev_share: float = DEV_SHARE,
    dev_paired_units: dict | None = None,
    dev_files_cap: int = V4_PER_TASK_CAP,
) -> V6Items:
    """The `v6` items of `pool` (the guarded source rows, with `unanimous` on the ClothoAQA
    rows, the MELD rows and the CREMA-D and RAVDESS rows). `pairs` are the `AqaPairRow` of the
    ClothoAQA pair bank, `captions` the irrelevant descriptions. `anchor_units` VocalSound
    clips of the train side go to the anchor (0: no anchor). `vsc_train_units` VocalSound
    clips of the train side become described train units, built as the SER ones (0: none, the
    `v6` set; more: the `v7` set, which takes no anchor). With `all_pairs` (the default) the
    build fails when a SER or VSC cell of `dev_paired` lacks a (true, cited) pair. `dev_files_cap`
    is the per-task cap the old dev files are drawn with, as in `v5`."""
    if vsc_train_units < 0 or anchor_units < 0:
        raise ValueError("vsc_train_units and anchor_units cannot be negative")
    if vsc_train_units and anchor_units:
        raise ValueError(
            "vsc_train_units and anchor_units exclude each other: the described VSC units "
            "already carry the neutral item"
        )
    dev_paired_units = {**DEV_PAIRED_UNITS, **(dev_paired_units or {})}
    sort_columns = [c for c in ("task", "source", "clip_id", "question") if c in pool]
    pool = pool.sort_values(sort_columns, kind="mergesort", na_position="last")
    pool = pool.reset_index(drop=True)
    shares = dict.fromkeys(ACTED_SOURCES, ACTED_DEV_SHARE)
    side = assign_dev(pool, seed, dev_share, shares=shares)
    side_of = dict(zip(zip(pool["source"], pool["clip_id"]), side))
    heldout = heldout_families(bank, seed)
    kept_clips = [key not in EXCLUDED_CLIPS for key in zip(pool["source"], pool["clip_id"])]
    usable = pool[kept_clips]
    report = {"train": {}, "dev_paired": {}, "excluded_clips": int(len(pool) - len(usable))}
    train_rows, paired_rows, control_rows, anchor_rows = [], [], [], []

    def captions_of(task):
        task_captions = _task_captions(captions or [], task)
        if not task_captions:
            raise ValueError(f"{task}: irrelevant items need captions that name no class")
        return task_captions

    def sides(units):
        return (
            [u for u in units if side_of[(u.source, u.clip_id)] == "train"],
            [u for u in units if side_of[(u.source, u.clip_id)] == "dev"],
        )

    # AQA: the train units and the paired validation of v5, without caption questions
    units, missing = _units(usable, pairs, "AQA")
    report["aqa_pair_coverage"] = {"with_pairs": len(units), "without_pairs": missing}
    train_units, dev_units = sides(_as_v5(units, "clotho_aqa"))
    train_units = [replace(u, suffix=s) for u in train_units for s in ("#negation", "#other")]
    if train_units:
        n_max = per_task_cap // ITEMS_PER_UNIT
        if len(train_units) > n_max:
            raise ValueError(
                f"AQA: {len(train_units)} train units are available but the cap holds {n_max} "
                f'(per_task_cap {per_task_cap} // {ITEMS_PER_UNIT}); every "yes" question '
                f"must enter, so raise --per-task-cap to at least "
                f"{len(train_units) * ITEMS_PER_UNIT}"
            )
        rows, task_report = _train_aqa("AQA", train_units, bank, heldout, captions_of("AQA"), seed)
        train_rows += rows
        report["train"]["AQA"] = {"available": len(train_units), "cap": n_max, **task_report}
    if dev_units:
        kept = select_units(
            "AQA", dev_units, dev_paired_units["AQA"], _rng(seed, "v4", "dev_select", "AQA")
        )
        rows, control = _dev_paired_aqa("AQA", kept, bank, heldout, captions_of("AQA"), seed)
        paired_rows += rows
        control_rows += control
        report["dev_paired"]["AQA"] = {
            "available": len(dev_units),
            "units": len(kept),
            "spoken_units": len(control),
        }

    # SER: the two source groups in train, and one cell of dev_paired per group
    ser_pool = usable[usable["source"].isin([s for group in SER_GROUPS.values() for s in group])]
    units, _ = _units(ser_pool, pairs, "SER")
    train_units, dev_units = sides(_as_v5(units))
    kept, available = [], {}
    for group in SER_GROUPS:
        of_group = [u for u in train_units if group_of(u.source) == group]
        available[group] = len(of_group)
        rng = _rng(seed, "v6", "select", "SER", group)
        kept += select_units("SER", of_group, ser_units_per_group, rng)
    if kept:
        kept = sorted(kept, key=lambda u: (u.source, u.clip_id))
        rows, task_report = _train_classes(
            "SER",
            kept,
            tuple(SER_GROUPS),
            group_of,
            bank,
            heldout,
            captions_of("SER"),
            seed,
            _rng(seed, "v6", "train", "SER"),
        )
        train_rows += rows
        report["train"]["SER"] = {
            "available": available,
            "cap_per_group": ser_units_per_group,
            **task_report,
        }
    dev_groups = {
        "meld": lambda of_group: _per_class(
            of_group, meld_dev_per_class, _rng(seed, "v6", "dev_select", "SER", "meld")
        ),
        # the v5 draw, so that the acted cell has the clips of v5_dev
        "acted": lambda of_group: select_units(
            "SER", of_group, dev_paired_units["SER"], _rng(seed, "v5", "dev_select", "SER")
        ),
    }
    for group, select in dev_groups.items():
        of_group = [u for u in dev_units if group_of(u.source) == group]
        if not of_group:
            continue
        chosen = select(of_group)
        rows, control, cited = _dev_paired_classes(
            "SER", chosen, bank, heldout, captions_of("SER"), seed, group, all_pairs
        )
        paired_rows += rows
        control_rows += control
        report["dev_paired"][f"SER/{group}"] = {
            "available": len(of_group),
            "units": len(chosen),
            "spoken_units": len(control),
            "pairs": _pair_counts(chosen, cited),
        }

    # VSC: the paired validation with every pair, and the optional anchor or described train
    # units (v7) of the train side
    vsc_pool = usable[usable["source"] == VSC_SOURCE]
    units, _ = _units(vsc_pool, pairs, "VSC")
    train_units, dev_units = sides(_as_v5(units))
    if dev_units:
        chosen = select_units(
            "VSC", dev_units, dev_paired_units["VSC"], _rng(seed, "v4", "dev_select", "VSC")
        )
        rows, control, cited = _dev_paired_classes(
            "VSC", chosen, bank, heldout, captions_of("VSC"), seed, VSC_SOURCE, all_pairs
        )
        paired_rows += rows
        control_rows += control
        report["dev_paired"]["VSC"] = {
            "available": len(dev_units),
            "units": len(chosen),
            "spoken_units": len(control),
            "pairs": _pair_counts(chosen, cited),
        }
    if vsc_train_units:
        kept = select_units("VSC", train_units, vsc_train_units, _rng(seed, "v7", "select", "VSC"))
        kept = sorted(kept, key=lambda u: (u.source, u.clip_id))
        rows, task_report = _train_classes(
            "VSC",
            kept,
            (VSC_SOURCE,),
            vsc_group_of,
            bank,
            heldout,
            captions_of("VSC"),
            seed,
            _rng(seed, "v7", "train", "VSC"),
        )
        train_rows += rows
        report["train"]["VSC"] = {
            "available": {VSC_SOURCE: len(train_units)},
            "cap_per_group": vsc_train_units,
            **task_report,
        }
    if anchor_units:
        chosen = select_units(
            "VSC", train_units, anchor_units, _rng(seed, "v6", "select", "anchor")
        )
        anchor_rows = _anchor_rows(chosen, bank, heldout, captions_of("VSC"), seed)
        report["anchor"] = {
            "available": len(train_units),
            "units": len(chosen),
            "labels": dict(sorted(Counter(u.label for u in chosen).items())),
        }

    ids = [row["unit_id"] for row in train_rows[::ITEMS_PER_UNIT]]
    if len(ids) != len(set(ids)):
        raise ValueError("two train units share a unit_id")
    order = list(range(len(train_rows)))
    _rng(seed, "v6", "order").shuffle(order)
    train = _frame6([train_rows[i] for i in order], "train", "FT6")
    degraded = train["degraded"].notna()
    train.loc[degraded, "item_id"] = train.loc[degraded, "item_id"].str.replace(
        "FT6-", "FT6D-", n=1
    )
    anchor = _frame6(anchor_rows, ANCHOR_SPLIT, "FT6A")
    for frame in (train, anchor):
        for row in frame.to_dict("records"):
            if uses_heldout(row, heldout):
                raise AssertionError(f"held-out element in a train item: {row}")

    old_pool = pool[pool["source"].isin(DEV_FILE_SOURCES)]
    old_dev, dropped = v2_dev_items(old_pool, bank, seed, dev_files_cap, captions, dev_share)
    for column in V6_COLUMNS[len(V4_COLUMNS) :]:
        old_dev[column] = None
    old_dev["channel"] = "written"
    old_dev["question_origin"] = ["clotho_aqa" if t == "AQA" else None for t in old_dev["task"]]
    report["v2_dev_aqa_non_unanimous_dropped"] = dropped
    clean_rows = [row for row in paired_rows if row["degraded"] is None]
    degraded_rows = [row for row in paired_rows if row["degraded"] is not None]
    dev = pd.concat([old_dev, _frame6(clean_rows, "dev_paired", "FT6P")], ignore_index=True)
    control = _frame6(control_rows, "dev_spoken_control", "FT6C")
    degraded_copies = _frame6(degraded_rows, DEGRADED_SPLIT, "FT6PD")
    report["control_units"] = len(control)
    frames = [train.reset_index(drop=True), dev, control, degraded_copies, anchor]
    for frame in frames:
        frame["mcr_format"] = frame["mcr_format"].astype(bool)

    spoken = pd.concat([frame[frame["speech_path"].notna()] for frame in frames])
    jobs = spoken.drop_duplicates("speech_path").sort_values("speech_path")
    jobs = jobs[["speech_path", "speech_voice", "speech_text"]].reset_index(drop=True)
    jobs.columns = SPEECH_COLUMNS
    report["speech_files"] = len(jobs)
    return V6Items(*(frame[V6_COLUMNS] for frame in frames), speech_jobs=jobs, report=report)
