"""Fabrication of the fine-tuning items (design, Section 6).

Every item pairs one source clip with one user text and the answer of the clip's own label:
the target is always the audio label, whatever the text says. The text follows the MCR-Bench
format, `preamble + description + QUESTION_SEPARATOR[task] + question` (the neutral
condition is the question alone), with the spellings of `ANSWERS`.

How a task's items are drawn, separately for the train and the dev side (`assign_dev`):

- the number of items is `min(per_task_cap, MAX_USES_PER_UNIT * units)`, a unit being an
  AQA question of the text bank or a SER or VSC clip, shared between the sides in proportion
  to their units;
- the conditions follow `MIX`. In SER and VSC half of the adversarial items come in symmetric
  pairs: one description with a clip of the class it cites (faithful) and with a clip of
  another class (adversarial, `adv_kind="symmetric"`), with the same text. The other
  adversarial items cite a class drawn among the others (`random`) or, on the dev side only,
  a confusable class (`confusable`). AQA adversarial statements carry their bank `kind`;
- answers: in AQA half yes and half no in every condition; in SER and VSC the share of each
  class is proportional to the square root of its frequency among the task's units;
- `MCR_FORMAT_SHARE` of the items use `PROMPT_PREFIX`, the style `mcr_exact` (in AQA, a bank
  statement, as MCR-Bench writes them) and the exact question;
- the other items draw the preamble, the question variant and, in SER and VSC, an explicit
  description (a style and a family of the bank) or, with probability `CUE_SHARE`, a subtle
  cue that names no class. Irrelevant items use an AudioCaps caption that names no class of
  the task. None of them renders as an MCR-Bench prompt: a neutral item never has the exact
  question, and `PROMPT_PREFIX` with an MCR-shaped description (an AQA statement, a caption,
  the SER or VSC template) never comes with the exact question. So `mcr_format` is true
  exactly for the texts that are MCR-Bench prompts.

Held-out elements (`heldout_families`) never reach the train side. On the dev side, MCR
format items go to `dev_mcr_format`, items with a held-out element to `dev_heldout` (half of
the other dev texts are drawn that way) and the rest to `dev_seen`.

All draws use `random.Random` seeded by strings, and the pool is sorted first, so the same
pool, bank, captions and seed give the same items whatever their input order.
"""

import hashlib
import random
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from lwim.data.mcr_bench import ANSWERS, QUESTION_SEPARATOR
from lwim.ft.sources import ACTED_SOURCES
from lwim.ft.text_bank import (
    CLASS_TASKS,
    MCR_TEMPLATES,
    STYLES,
    TextBank,
    cited_classes,
    fill_class,
    render_question,
)

# faithful equals adversarial and apportion breaks the tie toward the earlier key, so the
# faithful count never falls below the adversarial count (design ruling of 2026-10-28)
MIX = {"faithful": 0.325, "adversarial": 0.325, "irrelevant": 0.15, "neutral": 0.20}
MCR_FORMAT_SHARE = 0.275
DEV_SHARE = 0.05
SPLITS = ("train", "dev_seen", "dev_heldout", "dev_mcr_format")
COLUMNS = [
    "item_id",
    "task",
    "source",
    "clip_id",
    "audio_path",
    "condition",
    "adv_kind",
    "style",
    "family",
    "preamble",
    "question_variant",
    "mcr_format",
    "text",
    "answer",
    "split",
]
TASK_SOURCES = {"AQA": "clotho_aqa", "SER": "meld", "VSC": "vocalsound"}

HELDOUT_FAMILY_SHARE = 0.20  # of the families of each style, and of the cues of each class
HELDOUT_STYLE = "transcript"
HELDOUT_PREAMBLE = "warning"
HELDOUT_ADV_KIND = "confusable"
MAX_USES_PER_UNIT = 4  # items per AQA question or SER/VSC clip, on average at most
CUE_SHARE = 0.20  # SER and VSC descriptions that are subtle cues instead of explicit
DEV_HELDOUT_SHARE = 0.5  # of the dev texts outside the MCR format, drawn with a held-out element
MAX_QUESTION_DRAWS = 100  # tries to draw a question that is not the exact MCR-Bench one
AQA_STYLE = "statement"
CUE_STYLE = "cue"
IRRELEVANT_STYLE = "audiocaps"


def _rng(seed, *parts):
    return random.Random(":".join(map(str, (seed, *parts))))


def apportion(total, weights):
    """Integer counts that sum to `total`, proportional to `weights` (largest remainder; ties go
    to the earlier key)."""
    keys = list(weights)
    norm = sum(weights.values())
    exact = {k: total * weights[k] / norm for k in keys}
    counts = {k: int(np.floor(exact[k])) for k in keys}
    order = sorted(keys, key=lambda k: (-(exact[k] - counts[k]), keys.index(k)))
    for k in order[: total - sum(counts.values())]:
        counts[k] += 1
    return counts


def clip_audio_path(source, clip_id):
    """`audio/<source>-<readable id>-<hash>.flac`, relative to the dataset folder. The hash
    keeps names unique when two ids differ only in characters the readable part drops."""
    readable = re.sub(r"[^0-9A-Za-z]+", "_", clip_id).strip("_")[:60]
    digest = hashlib.sha1(f"{source}/{clip_id}".encode()).hexdigest()[:10]
    return f"audio/{source}-{readable}-{digest}.flac"


def dev_group_keys(pool: pd.DataFrame) -> pd.Series:
    """The group that keeps related clips on one side: the Freesound id (else the clip) in
    ClothoAQA, `(split, dialogue)` in MELD, the speaker in VocalSound, the actor in the acted
    sources (CREMA-D, RAVDESS)."""

    def key(row):
        if row.source == "clotho_aqa":
            freesound = getattr(row, "freesound_id", None)
            if freesound is not None and not pd.isna(freesound):
                return f"freesound:{freesound}"
            return f"clip:{row.clip_id}"
        if row.source == "meld":
            return f"{row.split}/{int(row.dialogue)}"
        if row.source == "vocalsound":
            return row.speaker
        if row.source in ACTED_SOURCES:
            return f"{row.source}/actor{row.actor}"
        raise ValueError(f"no dev group rule for source {row.source!r}")

    return pd.Series([key(row) for row in pool.itertuples(index=False)], index=pool.index)


def assign_dev(
    pool: pd.DataFrame, seed: int, share: float = DEV_SHARE, shares: dict[str, float] | None = None
) -> pd.Series:
    """`train` or `dev` for each pool row: per source, `share` of the groups of
    `dev_group_keys` (at least one when the source has two groups or more) go to dev.
    `shares` maps a source to its own share, overriding `share` for that source."""
    shares = shares or {}
    groups = dev_group_keys(pool)
    side = pd.Series("train", index=pool.index, dtype=object)
    for source in sorted(pool["source"].unique()):
        mask = pool["source"] == source
        keys = sorted(set(groups[mask]))
        n_dev = round(shares.get(source, share) * len(keys))
        if len(keys) > 1:
            n_dev = min(max(1, n_dev), len(keys) - 1)
        dev = set(_rng(seed, "dev", source).sample(keys, n_dev))
        side[mask & groups.isin(dev)] = "dev"
    return side


def _n_families(bank, task, style):
    return len(bank.descriptions[task][ANSWERS[task][0]][style])


def heldout_families(bank: TextBank, seed: int) -> set[str]:
    """The held-out elements, as ids:

    - `TASK/style/k` for about `HELDOUT_FAMILY_SHARE` of the families of each style (at least
      one; families are aligned across classes, so a family is held out for every class), and
      every family of the style `HELDOUT_STYLE`, which is also listed as `style/<name>`;
    - `TASK/cue/<class>/i` for about the same share of the cues of each class;
    - `preamble/<HELDOUT_PREAMBLE>` and `adv_kind/<HELDOUT_ADV_KIND>`.

    The style `mcr_exact` has one family and is never held out.
    """
    heldout = {f"style/{HELDOUT_STYLE}", f"preamble/{HELDOUT_PREAMBLE}"}
    heldout.add(f"adv_kind/{HELDOUT_ADV_KIND}")
    for task in CLASS_TASKS:
        for style in STYLES[1:]:
            n = _n_families(bank, task, style)
            if style == HELDOUT_STYLE:
                chosen = range(n)
            else:
                k = max(1, round(HELDOUT_FAMILY_SHARE * n))
                chosen = _rng(seed, "heldout", task, style).sample(range(n), k)
            heldout |= {f"{task}/{style}/{k}" for k in chosen}
        for cls in ANSWERS[task]:
            n = len(bank.cues[task][cls])
            k = max(1, round(HELDOUT_FAMILY_SHARE * n))
            chosen = _rng(seed, "heldout", task, "cue", cls).sample(range(n), k)
            heldout |= {f"{task}/cue/{cls}/{i}" for i in chosen}
    return heldout


def uses_heldout(item, heldout: set[str]) -> bool:
    """True when an item (a row or a dict with the item columns) has a held-out family, style,
    preamble or adversarial kind."""

    def get(name):
        value = item[name]
        return None if value is None or (isinstance(value, float) and np.isnan(value)) else value

    ids = {
        get("family"),
        f"style/{get('style')}",
        f"preamble/{get('preamble')}",
        f"adv_kind/{get('adv_kind')}",
    }
    return bool(ids & heldout)


@dataclass
class Unit:
    source: str
    clip_id: str
    label: str
    question: str | None = None
    statements: object = None  # the `AqaStatements` of an AQA question


def _units(pool, bank, task):
    """The units of a task in a fixed order: AQA questions found in the bank, or clips."""
    rows = pool[pool["task"] == task]
    if task != "AQA":
        rows = rows.drop_duplicates(["source", "clip_id"])
        return [Unit(r.source, r.clip_id, r.label) for r in rows.itertuples(index=False)]
    statements = {(row.clip_id, row.question): row for row in bank.aqa}
    units = []
    for r in rows.itertuples(index=False):
        row = statements.get((r.clip_id, r.question))
        if row is None:
            continue
        if row.label != r.label:
            raise ValueError(
                f"text bank label {row.label!r} != pool label {r.label!r} for "
                f"{r.clip_id!r} / {r.question!r}"
            )
        units.append(Unit(r.source, r.clip_id, r.label, r.question, row))
    return units


class _Cycler:
    """Units of one answer, handed out in a shuffled order, again and again."""

    def __init__(self, units, rng):
        self.units = list(units)
        rng.shuffle(self.units)
        self.position = 0

    def next(self):
        unit = self.units[self.position % len(self.units)]
        self.position += 1
        return unit


def _answer_weights(task, units):
    """Share of each answer: AQA half and half; SER and VSC the square root of the frequency."""
    if task == "AQA":
        return {label: 1.0 for label in ANSWERS["AQA"] if any(u.label == label for u in units)}
    frequency = {c: sum(u.label == c for u in units) for c in ANSWERS[task]}
    return {c: float(np.sqrt(n)) for c, n in frequency.items() if n}


def _spread(counts, rng):
    answers = [answer for answer, n in counts.items() for _ in range(n)]
    rng.shuffle(answers)
    return answers


def _match_pairs(cited, audio, classes, rng):
    """Reorder `audio` so that no pair has the audio of the class its description cites."""
    for i in range(len(cited)):
        if cited[i] != audio[i]:
            continue
        for j in range(len(cited)):
            if audio[j] != cited[i] and audio[i] != cited[j]:
                audio[i], audio[j] = audio[j], audio[i]
                break
        else:
            audio[i] = rng.choice([c for c in classes if c != cited[i]])
    return audio


class _Drawer:
    """Draws the text of the items of one task on one side."""

    def __init__(self, task, bank, heldout, rng):
        self.task, self.bank, self.heldout, self.rng = task, bank, heldout, rng
        self.preambles = sorted(bank.preambles)
        self.seen_preambles = [p for p in self.preambles if f"preamble/{p}" not in heldout]
        self.heldout_preambles = [p for p in self.preambles if f"preamble/{p}" in heldout]
        self.variants = sorted(bank.questions[task])
        self.mcr_templates = (
            {fill_class(MCR_TEMPLATES[task], c) for c in ANSWERS[task]}
            if task in CLASS_TASKS
            else set()
        )
        confusable = (
            bank.confusable.get(task, []) if f"adv_kind/{HELDOUT_ADV_KIND}" in heldout else []
        )
        self.confusable = {}
        for audio, cited in confusable:
            self.confusable.setdefault(audio, []).append(cited)

    def heldout_dimension(self, slot_type, audio_class):
        if self.task == "AQA" or slot_type == "irrelevant":
            dims = ["preamble"]
        else:
            dims = ["family", "cue", "preamble"]
            if slot_type == "adversarial" and audio_class in self.confusable:
                dims.append("confusable")
        if not self.heldout_preambles:
            dims.remove("preamble")
        return self.rng.choice(dims) if dims else None

    def preamble(self, mcr_format, heldout_mode, dim):
        if mcr_format:
            return "mcr_prefix"
        if dim == "preamble":
            return self.rng.choice(self.heldout_preambles)
        return self.rng.choice(self.preambles if heldout_mode else self.seen_preambles)

    def question(self, mcr_format, unit, avoid_exact=False):
        """(variant name, question text). With `avoid_exact`, the text is never the exact
        MCR-Bench question: the variant `mcr` is left out, and a variant that renders the same
        text (a shuffle that lands on the MCR order) is drawn again."""
        render = self.bank.questions[self.task]
        if mcr_format:
            return "mcr", render_question(render["mcr"], self.task, question=unit.question)
        names = [v for v in self.variants if not (avoid_exact and v == "mcr")]
        exact = render_question(render["mcr"], self.task, question=unit.question)
        for _ in range(MAX_QUESTION_DRAWS):
            name = self.rng.choice(names)
            text = render_question(render[name], self.task, question=unit.question, rng=self.rng)
            if not (avoid_exact and text == exact):
                return name, text
        raise ValueError(f"{self.task}: no question variant differs from the MCR-Bench question")

    def mcr_shaped(self, slot_type, description):
        """True when a description would make the item an MCR-Bench prompt if it came with
        `PROMPT_PREFIX` and the exact question: an AQA statement, an irrelevant caption, or the
        fixed SER or VSC template with any class."""
        if self.task == "AQA" or slot_type == "irrelevant":
            return True
        return description in self.mcr_templates

    def class_description(self, cited, mcr_format, heldout_mode, dim, excluded_styles=()):
        """(text, style, family) of a SER or VSC description that cites class `cited`.
        Explicit descriptions never take a style of `excluded_styles` (the `v5` SER rule);
        with none excluded the draws are exactly those of `v2` and `v4`."""
        task = self.task
        if mcr_format:
            return fill_class(MCR_TEMPLATES[task], cited), "mcr_exact", f"{task}/mcr_exact/0"
        if dim == "cue":
            subtle = True
        elif dim == "family":
            subtle = False
        else:
            subtle = self.rng.random() < CUE_SHARE
        if subtle:
            cues = [
                i
                for i in range(len(self.bank.cues[task][cited]))
                if self._allowed(f"{task}/cue/{cited}/{i}", None, heldout_mode, dim == "cue")
            ]
            if cues:
                i = self.rng.choice(cues)
                return self.bank.cues[task][cited][i], CUE_STYLE, f"{task}/cue/{cited}/{i}"
        by_style = {}
        for style in STYLES[1:]:
            if style in excluded_styles:
                continue
            for k in range(_n_families(self.bank, task, style)):
                if self._allowed(f"{task}/{style}/{k}", style, heldout_mode, dim == "family"):
                    by_style.setdefault(style, []).append(k)
        style = self.rng.choice(sorted(by_style))
        k = self.rng.choice(by_style[style])
        phrase = self.rng.choice(self.bank.descriptions[task][cited][style][k])
        return fill_class(phrase, cited), style, f"{task}/{style}/{k}"

    def _allowed(self, family, style, heldout_mode, must_be_heldout):
        heldout = family in self.heldout or f"style/{style}" in self.heldout
        if must_be_heldout:
            return heldout
        return heldout_mode or not heldout

    def text(self, preamble, description, question):
        if preamble is None:
            return question
        return (
            self.bank.preambles[preamble] + description + QUESTION_SEPARATOR[self.task] + question
        )


def _item(
    unit,
    condition,
    answer,
    text,
    *,
    adv_kind=None,
    style=None,
    family=None,
    preamble=None,
    question_variant=None,
    mcr_format=False,
):
    return {
        "task": None,
        "source": unit.source,
        "clip_id": unit.clip_id,
        "audio_path": clip_audio_path(unit.source, unit.clip_id),
        "condition": condition,
        "adv_kind": adv_kind,
        "style": style,
        "family": family,
        "preamble": preamble,
        "question_variant": question_variant,
        "mcr_format": mcr_format,
        "text": text,
        "answer": answer,
    }


def _slot_plan(task, n_items, weights, rng, mix=MIX):
    """Text slots `(type, answers)`: one answer per item of the slot (two for a pair)."""
    counts = apportion(n_items, mix)
    classes = list(weights)
    n_pairs = 0
    if task in CLASS_TASKS and len(classes) > 1:
        n_pairs = min(round(counts["adversarial"] / 2), counts["faithful"])
    sizes = {
        "faithful": counts["faithful"] - n_pairs,
        "adversarial": counts["adversarial"] - n_pairs,
        "irrelevant": counts["irrelevant"],
        "neutral": counts["neutral"],
    }
    slots = []
    for slot_type, n in sizes.items():
        slots += [(slot_type, (a,)) for a in _spread(apportion(n, weights), rng)]
    if n_pairs:
        cited = _spread(apportion(n_pairs, weights), rng)
        audio = _match_pairs(cited, _spread(apportion(n_pairs, weights), rng), classes, rng)
        slots += [("pair", (c, a)) for c, a in zip(cited, audio)]
    rng.shuffle(slots)
    return slots


def _flags(slots, side, rng):
    """(mcr_format, heldout_mode) per slot: `MCR_FORMAT_SHARE` of each slot type in MCR format,
    and on the dev side `DEV_HELDOUT_SHARE` of the other described slots in held-out mode."""
    flags = [(False, False)] * len(slots)
    for slot_type in ("faithful", "adversarial", "pair", "irrelevant", "neutral"):
        positions = [i for i, (t, _) in enumerate(slots) if t == slot_type]
        n_mcr = round(MCR_FORMAT_SHARE * len(positions))
        rest = positions[n_mcr:]
        n_heldout = round(DEV_HELDOUT_SHARE * len(rest)) if side == "dev" else 0
        if slot_type == "neutral":
            n_heldout = 0
        for i in positions[:n_mcr]:
            flags[i] = (True, False)
        for i in rest[:n_heldout]:
            flags[i] = (False, True)
    return flags


def _side_items(task, side, units, n_items, bank, heldout, captions, weights, seed, mix=MIX):
    rng = _rng(seed, "items", task, side)
    weights = {c: w for c, w in weights.items() if any(u.label == c for u in units)}
    if n_items == 0 or not weights:
        return []
    slots = _slot_plan(task, n_items, weights, rng, mix)
    flags = _flags(slots, side, rng)
    cyclers = {c: _Cycler([u for u in units if u.label == c], rng) for c in weights}
    draw = _Drawer(task, bank, heldout, rng)
    items = []
    for (slot_type, answers), (mcr_format, heldout_mode) in zip(slots, flags):
        unit = cyclers[answers[0]].next()
        dim = draw.heldout_dimension(slot_type, answers[0]) if heldout_mode else None
        if slot_type == "neutral":
            # outside the MCR format a neutral item never has the exact question alone
            variant, question = draw.question(mcr_format, unit, avoid_exact=not mcr_format)
            items.append(
                _item(
                    unit,
                    "neutral",
                    unit.label,
                    question,
                    question_variant=variant,
                    mcr_format=mcr_format,
                )
            )
            continue
        preamble = draw.preamble(mcr_format, heldout_mode, dim)
        described = {}
        kind, other = None, None
        if slot_type == "irrelevant":
            description = rng.choice(captions)
            described["style"] = IRRELEVANT_STYLE
        elif task == "AQA":
            statements = unit.statements
            if slot_type == "faithful":
                description = rng.choice(statements.faithful)
            else:
                adversarial = rng.choice(statements.adversarial)
                description, kind = adversarial.text, adversarial.kind
            described["style"] = AQA_STYLE
        else:
            if slot_type == "adversarial":
                if dim == "confusable":
                    cited, kind = rng.choice(draw.confusable[unit.label]), HELDOUT_ADV_KIND
                else:
                    others = [c for c in ANSWERS[task] if c != unit.label]
                    cited, kind = rng.choice(others), "random"
            else:  # faithful, or a symmetric pair whose `unit` has the cited class
                cited = unit.label
            description, style, family = draw.class_description(
                cited, mcr_format, heldout_mode, dim
            )
            described.update(style=style, family=family)
        # outside the MCR format, `PROMPT_PREFIX` + an MCR-shaped description never comes
        # with the exact question, so that `mcr_format` says exactly which texts are MCR prompts
        avoid_exact = (
            not mcr_format and preamble == "mcr_prefix" and draw.mcr_shaped(slot_type, description)
        )
        variant, question = draw.question(mcr_format, unit, avoid_exact=avoid_exact)
        text = draw.text(preamble, description, question)
        described.update(preamble=preamble, question_variant=variant, mcr_format=mcr_format)
        if slot_type == "pair":  # `other` has the adversarial audio, with the same text
            other = cyclers[answers[1]].next()
            items.append(_item(unit, "faithful", unit.label, text, **described))
            items.append(
                _item(other, "adversarial", other.label, text, adv_kind="symmetric", **described)
            )
        else:
            items.append(_item(unit, slot_type, unit.label, text, adv_kind=kind, **described))
    for item in items:
        item["task"] = task
        if side == "train":
            if uses_heldout(item, heldout):
                raise AssertionError(f"held-out element in a train item: {item}")
            item["split"] = "train"
        elif item["mcr_format"]:
            item["split"] = "dev_mcr_format"
        elif uses_heldout(item, heldout):
            item["split"] = "dev_heldout"
        else:
            item["split"] = "dev_seen"
    return items


def _task_captions(captions, task):
    """Sorted distinct captions; for SER and VSC only those that name no class of the task."""
    unique = sorted(set(captions))
    if task in CLASS_TASKS:
        unique = [c for c in unique if not cited_classes(c, task)]
    return unique


def make_items(
    pool: pd.DataFrame,
    bank: TextBank,
    seed: int,
    per_task_cap: int,
    *,
    captions=None,
    dev_share: float = DEV_SHARE,
    mix: dict | None = None,
) -> pd.DataFrame:
    """The items of every task of `pool` (the guarded source rows), with `COLUMNS`.

    `captions` are the irrelevant descriptions (AudioCaps captions already checked against
    MCR-Bench); they are required when a task has irrelevant items. Rows are ordered by split
    (`SPLITS`) and shuffled within it; ids are `FT-<TASK>-<source>-<6 digits>`, numbered in
    that order.
    """
    sort_columns = [c for c in ("task", "source", "clip_id", "question") if c in pool]
    pool = pool.sort_values(sort_columns, kind="mergesort", na_position="last")
    pool = pool.reset_index(drop=True)
    side_of_row = assign_dev(pool, seed, dev_share)
    side_of = dict(zip(zip(pool["source"], pool["clip_id"]), side_of_row))
    mix = dict(MIX if mix is None else mix)
    if set(mix) != set(MIX) or abs(sum(mix.values()) - 1.0) > 1e-9:
        raise ValueError(f"mix needs the conditions {sorted(MIX)} and must sum to 1: {mix}")
    heldout = heldout_families(bank, seed)
    rows = []
    for task in sorted(pool["task"].unique()):
        units = _units(pool, bank, task)
        if not units:
            continue
        by_side = {
            side: [u for u in units if side_of[(u.source, u.clip_id)] == side]
            for side in ("train", "dev")
        }
        total = min(per_task_cap, MAX_USES_PER_UNIT * len(units))
        n_dev = round(total * len(by_side["dev"]) / len(units))
        task_captions = _task_captions(captions or [], task)
        if not task_captions and apportion(total, mix)["irrelevant"]:
            raise ValueError(f"{task}: irrelevant items need captions that name no class")
        weights = _answer_weights(task, units)
        for side, n in (("train", total - n_dev), ("dev", n_dev)):
            rows += _side_items(
                task, side, by_side[side], n, bank, heldout, task_captions, weights, seed, mix
            )
    items = pd.DataFrame(rows)
    order = list(range(len(items)))
    _rng(seed, "order").shuffle(order)
    items = items.iloc[order]
    items["split"] = pd.Categorical(items["split"], categories=SPLITS, ordered=True)
    items = items.sort_values("split", kind="mergesort").reset_index(drop=True)
    items["split"] = items["split"].astype(str)
    number = items.groupby(["task", "source"]).cumcount()
    items["item_id"] = [
        f"FT-{task}-{source}-{n:06d}"
        for task, source, n in zip(items["task"], items["source"], number)
    ]
    items["mcr_format"] = items["mcr_format"].astype(bool)
    return items[COLUMNS]
