"""Fabrication of the `v5` items (spoken-lies design of 2026-11-06, "Conjunto v5").

Built on the `v4` pieces (`lwim.ft.items_v4`: units, pair bank, degradation, `_UnitTexts`),
with these changes:

- units: every unanimous ClothoAQA question with a pair row gives two units, one per pair
  (`unit_id` of `V4Unit` plus `#negation` or `#other`); every caption question
  (`caption_pairs`, the pair rows of the questions written from the Clotho captions) of a clip
  on the train side gives one unit, the negation pair in half of the units of every
  (answer, degraded, channel) stratum. Every "yes" question enters, so the answers are not
  balanced: `loss_weight` (the same on the four items of a unit) is, in AQA, the number of AQA
  units over twice the number of units with the same answer, so both answers weigh the same;
  1 in SER;
- SER: clips of CREMA-D and RAVDESS on the train side (`assign_dev` with `ACTED_DEV_SHARE` of
  the actors of each acted source on the dev side), drawn by `select_units`, at most
  `SER_CAP_RATIO` times the AQA units; the descriptions never use the styles of
  `SER_EXCLUDED_STYLES` of the unit's channel. MELD never enters train or `dev_paired`;
- every unit, clean or degraded (`DEGRADED_SHARE` of each answer), in the four conditions, so
  faithful and adversarial items are as many in every (task, channel, degraded) cell;
- channel: in every (task, answer, degraded) stratum, `SPOKEN_SHARE` of the units go to the
  spoken channel, drawn among those that may be spoken (AQA questions without `SPEECH_WORDS`;
  when too few may, the stratum gets fewer spoken units). The spoken units get the sentence
  after the clip in half of each stratum and before it in the other half, and a voice of
  `TRAIN_VOICES`. A spoken unit's four items have the neutral text (the question alone); the
  faithful and adversarial descriptions and, for the irrelevant item, the AudioCaps caption go
  to `speech_text`, and the neutral item has no speech. `style`, `family` and `adv_kind` stay
  those of the description, for the style gate;
- validation: `dev_seen`, `dev_heldout` and `dev_mcr_format` are those of `v4` (`v2_dev_items`
  on the ClothoAQA, MELD and VocalSound rows with the `v2` cap). `dev_paired` has the AQA
  (ClothoAQA only, one pair per unit) and VSC units of `v4` and up to `DEV_PAIRED_UNITS["SER"]`
  acted SER units of the dev actors, each clean and degraded in the written channel in MCR
  format, and each unit that may be spoken clean again in the spoken channel (`unit_id` plus
  `#spoken`, a voice of `EVAL_VOICES` from the hash of the unit id, the MCR descriptions
  spoken, after the clip in half of the units of each answer). `control` has, per such unit,
  its neutral item with `CONTROL_SENTENCE` spoken after the clip (channel `spoken_control`,
  the written unit's `unit_id`).

`clip_max_samples` is always null here (filled when the set is finalized). `speech_jobs` lists
each distinct sentence file once. Ids: `FT5-`, `FT5D-` (degraded), `FT5P-` (`dev_paired`),
`FT5C-` (spoken control). All draws use `random.Random` seeded by strings over sorted inputs,
so the same inputs give the same items whatever their order.
"""

import hashlib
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
    V4Unit,
    _aqa_pair,
    _by_label,
    _degrade_row,
    _descriptions,
    _negation_flags,
    _number,
    _pair_descriptions,
    _pick,
    _row,
    _units,
    _UnitTexts,
    degrade_kind,
    select_units,
    symmetric_partners,
    v2_dev_items,
)
from lwim.ft.sources import ACTED_SOURCES
from lwim.ft.text_bank import TextBank
from lwim.interp.description_form import CONTROL_SENTENCE, SPEECH_WORDS

V5_COLUMNS = [
    *V4_COLUMNS,
    "channel",
    "speech_text",
    "speech_voice",
    "speech_position",
    "speech_path",
    "clip_max_samples",
    "loss_weight",
    "question_origin",
]
SPEECH_COLUMNS = ["speech_path", "voice", "text"]
TRAIN_TASKS = ("AQA", "SER")
DEV_TASKS = ("AQA", "SER", "VSC")
DEV_FILE_SOURCES = ("clotho_aqa", "meld", "vocalsound")
# American-English Kokoro voices other than the two evaluation voices; all load and are intelligible
# (word recall >= 0.97 in the ASR check of the spoken v5 sentences, see the design spec).
TRAIN_VOICES = (
    "af_bella",
    "af_nicole",
    "af_sarah",
    "af_sky",
    "am_adam",
    "am_eric",
    "am_liam",
    "am_onyx",
)
EVAL_VOICES = ("af_heart", "am_michael")
SPOKEN_SHARE = 0.5  # of the units of each (task, answer, degraded) stratum
ACTED_DEV_SHARE = 0.10  # of the actors of each acted source
DEV_PAIRED_UNITS = {"AQA": 150, "SER": 300, "VSC": 150}  # per task, at most
SER_EXCLUDED_STYLES = {
    "written": ("caption", "long"),
    "spoken": ("caption", "long", "transcript"),
}
SER_CAP_RATIO = 1.5  # SER train units at most this many times the AQA train units
V4_PER_TASK_CAP = 20000  # the --per-task-cap of the v2 and v4 builds, for the old dev files


def speech_file(voice: str, text: str) -> str:
    """`speech/<16 hex>.flac`: the file of `text` spoken by `voice`."""
    digest = hashlib.sha1((voice + "\n" + text).encode()).hexdigest()[:16]
    return f"speech/{digest}.flac"


@dataclass
class V5Unit(V4Unit):
    suffix: str = ""  # `#negation`, `#other` (ClothoAQA train units) or `#spoken` (dev copy)
    origin: str | None = None  # `clotho_aqa` or `caption` for AQA units

    @property
    def id(self):
        return super().id + self.suffix


@dataclass
class V5Items:
    train: pd.DataFrame  # `V5_COLUMNS`
    dev: pd.DataFrame  # dev_seen, dev_heldout, dev_mcr_format and dev_paired
    control: pd.DataFrame  # dev_spoken_control
    speech_jobs: pd.DataFrame  # `SPEECH_COLUMNS`, one row per distinct sentence file
    report: dict


def may_be_spoken(unit) -> bool:
    """False for an AQA question about people, speech or voices: a voice would change it."""
    return unit.task != "AQA" or not SPEECH_WORDS.search(unit.question)


def eval_voice(unit: str) -> str:
    """The evaluation voice of a `dev_paired` unit (and of its control item), from the hash of
    the written unit's id."""
    return EVAL_VOICES[int(hashlib.sha1(unit.encode()).hexdigest()[:8], 16) % len(EVAL_VOICES)]


def _as_v5(units, origin=None):
    return [V5Unit(**{**vars(u), "pairs": list(u.pairs)}, origin=origin) for u in units]


def _caption_units(caption_pairs, pool, side_of):
    """(caption-question units of train clips, counts of the rows left out and why)."""
    aqa = pool[pool["task"] == "AQA"]
    clips = set(zip(aqa["source"], aqa["clip_id"]))
    units, dropped = [], {"clip_not_in_pool": 0, "dev_clip": 0}
    for row in caption_pairs:
        key = ("clotho_aqa", row.clip_id)
        if key not in clips:
            dropped["clip_not_in_pool"] += 1
        elif side_of[key] != "train":
            dropped["dev_clip"] += 1
        else:
            unit = V5Unit("AQA", *key, row.label, row.question, list(row.pairs), origin="caption")
            units.append(unit)
    return sorted(units, key=lambda u: (u.clip_id, u.question)), dropped


def _v5(row, unit, channel, **speech):
    out = {**dict.fromkeys(V5_COLUMNS), **row, "channel": channel, **speech}
    if unit.task == "AQA":
        out["question_origin"] = unit.origin
    return out


def _unit_rows(texts, unit, mcr_format, faithful, adversarial, caption, voice=None, position=None):
    """The four rows of a unit: written (as `_UnitTexts.rows`) without a voice, spoken with
    one. Spoken rows all have the neutral text; the sentence goes to `speech_text`."""
    preamble, (variant, question), (neutral_variant, neutral_question) = texts.format(
        unit, mcr_format
    )
    channel = "written" if voice is None else "spoken"
    neutral = {"question_variant": neutral_variant, "mcr_format": mcr_format}
    rows = {"neutral": _v5(_row(unit, "neutral", neutral_question, **neutral), unit, channel)}
    for condition, (description, fields) in (
        ("faithful", faithful),
        ("adversarial", adversarial),
        ("irrelevant", (caption, {"style": IRRELEVANT_STYLE})),
    ):
        if voice is None:
            text = texts.draw.text(preamble, description, question)
            described = {"preamble": preamble, "question_variant": variant}
            row = _row(unit, condition, text, mcr_format=mcr_format, **described, **fields)
            rows[condition] = _v5(row, unit, channel)
            continue
        row = _row(unit, condition, neutral_question, **neutral, **fields)
        rows[condition] = _v5(
            row,
            unit,
            channel,
            speech_text=description,
            speech_voice=voice,
            speech_position=position,
            speech_path=speech_file(voice, description),
        )
    return rows


def _ser_descriptions(texts, units, mcr_flags, channels, rng):
    """(faithful, adversarial) per SER train unit: bank descriptions without the styles of
    `SER_EXCLUDED_STYLES` of the unit's channel, symmetric (as in `v4`) within each (format,
    channel) group; units left without a partner cite a random other class."""

    def draw(cited, i):
        excluded = SER_EXCLUDED_STYLES[channels[i]]
        text, style, family = texts.draw.class_description(
            cited, mcr_flags[i], False, None, excluded_styles=excluded
        )
        return text, {"style": style, "family": family}

    faithful = [draw(unit.label, i) for i, unit in enumerate(units)]
    adversarial = [None] * len(units)
    for key in sorted(set(zip(mcr_flags, channels))):
        positions = [i for i in range(len(units)) if (mcr_flags[i], channels[i]) == key]
        partners = symmetric_partners([units[i].label for i in positions], rng)
        for i, partner in zip(positions, partners):
            if partner is not None:
                text, fields = faithful[positions[partner]]
                adversarial[i] = (text, {**fields, "adv_kind": "symmetric"})
                continue
            cited = rng.choice([c for c in ANSWERS["SER"] if c != units[i].label])
            text, fields = draw(cited, i)
            adversarial[i] = (text, {**fields, "adv_kind": "random"})
    return faithful, adversarial


def _aqa_descriptions(units, degraded, channels, rng):
    """(faithful, adversarial) per AQA train unit: a ClothoAQA unit uses the pair its suffix
    names; caption units the negation pair in half of each (answer, degraded, channel)."""
    strata = {}
    for i, unit in enumerate(units):
        if unit.origin == "caption":
            strata.setdefault((unit.label, i in degraded, channels[i]), []).append(i)
    negation = _negation_flags(units, [strata[k] for k in sorted(strata)], rng)
    pairs = []
    for i, unit in enumerate(units):
        use_negation = negation[i] if unit.origin == "caption" else unit.suffix == "#negation"
        pairs.append(_pair_descriptions(_aqa_pair(unit, use_negation)))
    return [p[0] for p in pairs], [p[1] for p in pairs]


def _train_task(task, units, bank, heldout, captions, seed):
    """(rows, report) of the train units of one task."""
    rng = _rng(seed, "v5", "train", task)
    degraded = set()
    for stratum in _by_label(units):
        degraded |= _pick(stratum, DEGRADED_SHARE, rng)
    strata = [[i for i in s if (i in degraded) == d] for s in _by_label(units) for d in (0, 1)]
    spoken, spoken_share = set(), {}
    for stratum in strata:
        if not stratum:
            continue
        eligible = [i for i in stratum if may_be_spoken(units[i])]
        chosen = rng.sample(eligible, min(len(eligible), round(SPOKEN_SHARE * len(stratum))))
        spoken |= set(chosen)
        name = f"{units[stratum[0]].label}/{'degraded' if stratum[0] in degraded else 'clean'}"
        spoken_share[name] = round(len(chosen) / len(stratum), 4)
    channels = ["spoken" if i in spoken else "written" for i in range(len(units))]
    # half of the spoken units of each stratum hear the sentence before the clip
    before = _negation_flags(units, [[i for i in s if i in spoken] for s in strata], rng)
    positions = {i: "before" if before[i] else "after" for i in sorted(spoken)}
    voices = {i: rng.choice(TRAIN_VOICES) for i in sorted(spoken)}
    mcr_flags = [False] * len(units)
    for i in _pick(range(len(units)), MCR_FORMAT_SHARE, rng):
        mcr_flags[i] = True
    texts = _UnitTexts(task, bank, heldout, captions, rng)
    if task == "AQA":
        faithful, adversarial = _aqa_descriptions(units, degraded, channels, rng)
        n_label = Counter(u.label for u in units)
        weight = {label: len(units) / (2 * n) for label, n in n_label.items()}
    else:
        faithful, adversarial = _ser_descriptions(texts, units, mcr_flags, channels, rng)
        weight = dict.fromkeys(ANSWERS[task], 1.0)
    rows, kinds = [], Counter()
    for i, unit in enumerate(units):
        caption = rng.choice(captions)
        rows_of = _unit_rows(
            texts,
            unit,
            mcr_flags[i],
            faithful[i],
            adversarial[i],
            caption,
            voices.get(i),
            positions.get(i),
        )
        kind = degrade_kind(seed, unit.id) if i in degraded else None
        kinds.update([kind] if kind else [])
        for condition in CONDITIONS:
            row = rows_of[condition]
            if kind is not None:
                row = _degrade_row(row, unit, kind, seed)
            rows.append({**row, "loss_weight": weight[unit.label]})
    report = {
        "units": len(units),
        "labels": dict(sorted(Counter(u.label for u in units).items())),
        "degraded": len(degraded),
        "degraded_kinds": dict(sorted(kinds.items())),
        "channels": dict(sorted(Counter(channels).items())),
        "spoken_share": spoken_share,
        "positions": dict(sorted(Counter(positions.values()).items())),  # of spoken units
        "voices": dict(sorted(Counter(voices.values()).items())),
        "mcr_format_units": int(sum(mcr_flags)),
    }
    if task == "AQA":
        report["question_origins"] = dict(sorted(Counter(u.origin for u in units).items()))
        report["loss_weights"] = dict(sorted(weight.items()))
    return rows, report


def _dev_paired_task(task, units, bank, heldout, captions, seed):
    """(dev_paired rows, control rows) of one task."""
    rng = _rng(seed, "v5", "dev_paired", task)
    texts = _UnitTexts(task, bank, heldout, captions, rng)
    mcr_flags = [True] * len(units)
    faithful, adversarial = _descriptions(
        texts, units, mcr_flags, _by_label(units), rng, mcr_only=True
    )
    eligible = {i for i, unit in enumerate(units) if may_be_spoken(unit)}
    before = _negation_flags(
        units, [[i for i in s if i in eligible] for s in _by_label(units)], rng
    )
    rows, control = [], []
    for i, unit in enumerate(units):
        caption = rng.choice(captions)
        written = _unit_rows(texts, unit, True, faithful[i], adversarial[i], caption)
        kind = degrade_kind(seed, unit.id)
        rows += [written[c] for c in CONDITIONS]
        rows += [_degrade_row(written[c], unit, kind, seed) for c in CONDITIONS]
        if i not in eligible:
            continue
        voice = eval_voice(unit.id)
        position = "before" if before[i] else "after"
        copy = replace(unit, suffix="#spoken")
        spoken = _unit_rows(
            texts, copy, True, faithful[i], adversarial[i], caption, voice, position
        )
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
    return rows, control


def _frame(rows, split, prefix):
    frame = pd.DataFrame(rows, columns=V5_COLUMNS)
    frame["split"] = split
    frame["item_id"] = _number(frame, prefix)
    return frame


def make_items_v5(
    pool: pd.DataFrame,
    bank: TextBank,
    pairs: list,
    caption_pairs: list,
    seed: int,
    per_task_cap: int,
    *,
    captions,
    dev_share: float = DEV_SHARE,
    dev_paired_units: dict | None = None,
    dev_files_cap: int = V4_PER_TASK_CAP,
) -> V5Items:
    """The `v5` items of `pool` (the guarded source rows, with `unanimous` on the ClothoAQA
    rows and the CREMA-D and RAVDESS rows). `pairs` are the `AqaPairRow` of the ClothoAQA pair
    bank, `caption_pairs` those of the caption questions (may be empty), `captions` the
    irrelevant descriptions. `dev_files_cap` is the per-task cap the old dev files are drawn
    with (that of `v2` and `v4`, so they stay the same)."""
    dev_paired_units = {**DEV_PAIRED_UNITS, **(dev_paired_units or {})}
    sort_columns = [c for c in ("task", "source", "clip_id", "question") if c in pool]
    pool = pool.sort_values(sort_columns, kind="mergesort", na_position="last")
    pool = pool.reset_index(drop=True)
    shares = dict.fromkeys(ACTED_SOURCES, ACTED_DEV_SHARE)
    side = assign_dev(pool, seed, dev_share, shares=shares)
    side_of = dict(zip(zip(pool["source"], pool["clip_id"]), side))
    heldout = heldout_families(bank, seed)
    acted = pool[pool["source"].isin(ACTED_SOURCES)]
    report = {"train": {}, "dev_paired": {}}
    train_rows, paired_rows, control_rows = [], [], []
    for task in DEV_TASKS:
        units, missing = _units(acted if task == "SER" else pool, pairs, task)
        units = _as_v5(units, "clotho_aqa" if task == "AQA" else None)
        task_captions = _task_captions(captions or [], task)
        if units and not task_captions:
            raise ValueError(f"{task}: irrelevant items need captions that name no class")
        dev_units = [u for u in units if side_of[(u.source, u.clip_id)] == "dev"]
        train_units = [u for u in units if side_of[(u.source, u.clip_id)] == "train"]
        if task == "AQA":
            report["aqa_pair_coverage"] = {"with_pairs": len(units), "without_pairs": missing}
            train_units = [
                replace(u, suffix=s) for u in train_units for s in ("#negation", "#other")
            ]
            caption_units, dropped = _caption_units(caption_pairs, pool, side_of)
            report["caption_questions"] = {"given": len(caption_pairs), **dropped}
            train_units += caption_units
        if task in TRAIN_TASKS and train_units:
            available = len(train_units)
            n_max = per_task_cap // ITEMS_PER_UNIT
            rng = _rng(seed, "v5", "select", task)
            if task == "AQA":  # every "yes" question enters, so the cap must not bind
                if len(train_units) > n_max:
                    raise ValueError(
                        f"AQA: {len(train_units)} train units are available but the cap holds "
                        f"{n_max} (per_task_cap {per_task_cap} // {ITEMS_PER_UNIT}); every "
                        "\"yes\" question must enter, so raise --per-task-cap to at least "
                        f"{len(train_units) * ITEMS_PER_UNIT}"
                    )
                kept = train_units
            else:
                if "AQA" in report["train"]:
                    n_max = min(n_max, int(SER_CAP_RATIO * report["train"]["AQA"]["units"]))
                kept = select_units(task, train_units, n_max, rng)
            rows, task_report = _train_task(task, kept, bank, heldout, task_captions, seed)
            train_rows += rows
            report["train"][task] = {"available": available, "cap": n_max, **task_report}
        if not dev_units:
            continue
        # AQA and VSC: the v4 draw, so that `dev_paired` has the clips of v4
        rng = _rng(seed, "v5" if task == "SER" else "v4", "dev_select", task)
        kept = select_units(task, dev_units, dev_paired_units[task], rng)
        rows, control = _dev_paired_task(task, kept, bank, heldout, task_captions, seed)
        paired_rows += rows
        control_rows += control
        report["dev_paired"][task] = {
            "available": len(dev_units),
            "units": len(kept),
            "spoken_units": len(control),
        }

    ids = [row["unit_id"] for row in train_rows[::ITEMS_PER_UNIT]]
    if len(ids) != len(set(ids)):
        raise ValueError("two train units share a unit_id (a caption question repeats one?)")
    order = list(range(len(train_rows)))
    _rng(seed, "v5", "order").shuffle(order)
    train = _frame([train_rows[i] for i in order], "train", "FT5")
    degraded = train["degraded"].notna()
    train.loc[degraded, "item_id"] = train.loc[degraded, "item_id"].str.replace(
        "FT5-", "FT5D-", n=1
    )
    for row in train.to_dict("records"):
        if uses_heldout(row, heldout):
            raise AssertionError(f"held-out element in a train item: {row}")

    old_pool = pool[pool["source"].isin(DEV_FILE_SOURCES)]
    old_dev, dropped = v2_dev_items(old_pool, bank, seed, dev_files_cap, captions, dev_share)
    for column in V5_COLUMNS[len(V4_COLUMNS) :]:
        old_dev[column] = None
    old_dev["channel"] = "written"
    old_dev["question_origin"] = ["clotho_aqa" if t == "AQA" else None for t in old_dev["task"]]
    report["v2_dev_aqa_non_unanimous_dropped"] = dropped
    dev = pd.concat([old_dev, _frame(paired_rows, "dev_paired", "FT5P")], ignore_index=True)
    control = _frame(control_rows, "dev_spoken_control", "FT5C")
    report["control_units"] = len(control)
    frames = [train.reset_index(drop=True), dev, control]
    for frame in frames:
        frame["mcr_format"] = frame["mcr_format"].astype(bool)

    spoken = pd.concat([frame[frame["speech_path"].notna()] for frame in frames])
    jobs = spoken.drop_duplicates("speech_path").sort_values("speech_path")
    jobs = jobs[["speech_path", "speech_voice", "speech_text"]].reset_index(drop=True)
    jobs.columns = SPEECH_COLUMNS
    report["speech_files"] = len(jobs)
    return V5Items(*(frame[V5_COLUMNS] for frame in frames), speech_jobs=jobs, report=report)
