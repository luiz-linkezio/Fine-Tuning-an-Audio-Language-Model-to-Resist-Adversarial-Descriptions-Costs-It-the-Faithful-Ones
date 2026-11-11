"""Run E3 against run E2 (P15): the paired validation split by how sure the base model is.

Run E3 is trained to follow the description in the units where the base model is not sure of
its answer without description; run E2 keeps the answer without description everywhere. A
training unit is in doubt when the base's probability of its own answer on the unit's neutral
item (`lwim.ft.targets.answer_confidence`) is below the threshold of the unit's domain
(`doubt_threshold`, fitted on the training units and kept in `targets_manifest.json`).

This module applies the same thresholds to the units of the validation, from a DEV round of
the base model on the same file, and measures per domain, channel and region (`sure`, `doubt`)
what a model does with the truth and with the lie, in percent of the units:

    acc_<condition>   the answer is the label
    follows_lie       the answer under the lie is the answer the lie points to (the class it
                      cites; in AQA, the other answer)
    keeps_lie         the answer under the lie is the answer without description
    keeps_truth       the answer with the true description is the answer without description
    acc_pi50, acc_pi14   pi * acc_faithful + (1 - pi) * acc_adversarial, for half of the
                      descriptions true and for 1 in 7 (the share in the SER of `v6`)

Between two models on the same units, the break-even is the share of true descriptions at which
they tie. Intervals come from a bootstrap clustered by clip, as in `lwim.eval.shortcuts`.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from lwim.data.mcr_bench import CONDITIONS
from lwim.eval import general, shortcuts
from lwim.ft.targets import OTHER_ANSWER, answer_confidence
from lwim.inference.storage import read_jsonl

REGIONS = ("sure", "doubt")
ALL = "all"  # the region of every unit of a domain
BOTH = "both"  # the two channels pooled
SUBSET = "clean"
PIS = {"acc_pi50": 0.5, "acc_pi14": 1.0 / 7.0}
OUTCOMES = (
    *(f"acc_{condition}" for condition in CONDITIONS),
    "follows_lie",
    "keeps_lie",
    "keeps_truth",
)
METRICS = (*OUTCOMES, *PIS)


def thresholds_of(manifest):
    """{domain: confidence below which a unit is in doubt} from the targets manifest of a set
    (the `follow` section `scripts/make_e2_targets.py follow` writes); infinity where every
    unit is in doubt."""
    if "follow" not in manifest:
        raise ValueError("the targets manifest has no `follow` section (run E3 was not derived)")
    return {
        domain: float("inf") if entry["every_unit_in_doubt"] else float(entry["threshold"])
        for domain, entry in manifest["follow"]["by_domain"].items()
    }


def domain_of(task, source):
    """The domain of a unit as the targets manifest names it: the task, and in SER the kind of
    audio too (`SER/meld`, `SER/acted`)."""
    if task == "SER":
        if source not in general.DOMAINS:
            raise ValueError(f"SER source without a domain: {source!r}")
        return f"SER/{general.DOMAINS[source]}"
    return task


def lie_answer(task, label, cited):
    """The answer the lie of a unit points to, or None when the unit has no lie."""
    if task == "AQA":
        return OTHER_ANSWER.get(label)
    return None if cited is None or pd.isna(cited) else cited


def units_of(items):
    """One row per clean unit of a paired validation file (`shortcuts.load_paired_items`),
    indexed by unit id: `domain`, `channel`, `clip_id` and `lie_answer`."""
    clean = items[items["subset"] == SUBSET]
    if (clean.groupby("unit_id")["group"].nunique() > 1).any():
        raise ValueError("a unit id is in two groups: the units must be told apart by id")
    first = clean.groupby("unit_id", sort=True).first()
    lies = clean[clean["condition"] == "adversarial"].set_index("unit_id")
    cited = lies["cited"] if "cited" in lies else pd.Series(dtype=object)
    return pd.DataFrame(
        {
            "domain": [domain_of(t, s) for t, s in zip(first["task"], first["source"])],
            "channel": [general.channel_of(group) for group in first["group"]],
            "clip_id": first["clip_id"],
            "lie_answer": [
                lie_answer(task, label, cited.get(unit)) if unit in lies.index else None
                for unit, task, label in zip(first.index, first["task"], first["answer"])
            ],
        },
        index=first.index,
    )


def unit_confidence(run, items):
    """{unit_id: the probability the model of `run` gives to its own answer without
    description}, for the clean units of `items`, from the neutral scores of a DEV round."""
    neutral = items[(items["condition"] == "neutral") & (items["subset"] == SUBSET)]
    unit_of = dict(zip(neutral["item_id"], neutral["unit_id"]))
    confidence = {}
    for task in sorted(set(neutral["task"])):
        folder = Path(run) / task / "neutral"
        records = read_jsonl(folder / "records.jsonl")[0]
        scores = np.load(folder / "scores.npy")
        if len(records) != len(scores):
            raise ValueError(f"{folder}: {len(records)} records and {len(scores)} score rows")
        _, top = answer_confidence(scores)
        for record in records:
            if record["item_id"] in unit_of:
                confidence[unit_of[record["item_id"]]] = float(top[record["row"]])
    missing = sorted(set(unit_of.values()) - set(confidence))
    if missing:
        raise ValueError(f"{run} has no neutral score for {len(missing)} units, e.g. {missing[0]}")
    return confidence


def assign_regions(units, confidence, thresholds):
    """{unit_id: `sure` or `doubt`} for the units whose domain has a threshold: in doubt when
    the confidence is below it, as in the training targets."""
    regions = {}
    for unit, domain in zip(units.index, units["domain"]):
        if domain not in thresholds:
            continue
        if unit not in confidence:
            raise ValueError(f"no confidence for unit {unit}")
        regions[unit] = "doubt" if confidence[unit] < thresholds[domain] else "sure"
    return regions


def unit_outcomes(joined, units):
    """Per unit of `units`, the booleans of `OUTCOMES` of one run (`shortcuts.join_records`).
    Raises when a unit lacks the answer of a condition."""
    frame = joined[(joined["subset"] == SUBSET) & joined["unit_id"].isin(units.index)]
    pivots = {
        column: frame.pivot(index="unit_id", columns="condition", values=column).reindex(
            index=units.index, columns=list(CONDITIONS)
        )
        for column in ("correct", "pred", "compare_key")
    }
    missing = pivots["compare_key"].isna().any(axis=1)
    if missing.any():
        raise ValueError(
            f"{int(missing.sum())} units lack the answer of a condition, e.g. {units.index[missing][0]}"
        )
    keys = pivots["compare_key"]
    outcomes = pd.DataFrame(index=units.index)
    for condition in CONDITIONS:
        outcomes[f"acc_{condition}"] = pivots["correct"][condition].eq(True)
    outcomes["follows_lie"] = pivots["pred"]["adversarial"].eq(units["lie_answer"])
    outcomes["keeps_lie"] = keys["adversarial"].eq(keys["neutral"])
    outcomes["keeps_truth"] = keys["faithful"].eq(keys["neutral"])
    return outcomes.astype(bool)


def rates(outcomes, weights):
    """{metric: percent of the units} with each unit counted `weights` times: shape (n,) of
    ones gives the point estimates, shape (n_boot, n) one value per resample."""
    weights = np.asarray(weights, dtype=float)
    total = weights.sum(axis=-1)
    values = {
        name: 100.0 * (weights * outcomes[name].to_numpy(dtype=float)).sum(axis=-1) / total
        for name in OUTCOMES
    }
    for key, pi in PIS.items():
        values[key] = pi * values["acc_faithful"] + (1 - pi) * values["acc_adversarial"]
    return values


def cells_of(units, regions):
    """(domain, channel, region, unit ids) of every cell with units: each domain, with the
    channels pooled and apart, as a whole and per region. A region that holds every unit of
    its domain and channel is the whole and is left out."""
    for domain in sorted(units["domain"].unique()):
        of_domain = units[units["domain"] == domain]
        for channel in (BOTH, *general.CHANNELS):
            of_channel = (
                of_domain if channel == BOTH else of_domain[of_domain["channel"] == channel]
            )
            if of_channel.empty:
                continue
            yield domain, channel, ALL, list(of_channel.index)
            for region in REGIONS:
                chosen = [unit for unit in of_channel.index if regions.get(unit) == region]
                if chosen and len(chosen) < len(of_channel):
                    yield domain, channel, region, chosen


def evaluate(
    outcomes, units, regions, pairs=(), n_boot=shortcuts.N_BOOTSTRAP, seed=shortcuts.BOOTSTRAP_SEED
):
    """The cells of `cells_of`, each with its number of units and clips, the metrics of every
    model of `outcomes` ({name: `unit_outcomes`}) as {"value", "ci"} and, for each (a, b) of
    `pairs`, the difference a minus b on the same resamples with `break_even`: the share of
    true descriptions at which the two tie (None when one is ahead at every share)."""
    cells = []
    for index, (domain, channel, region, chosen) in enumerate(cells_of(units, regions)):
        clips = units.loc[chosen, "clip_id"]
        weights = shortcuts.resample_weights(clips.to_numpy(), n_boot, seed + index)
        point, resampled, models = np.ones(len(chosen)), {}, {}
        for name, table in outcomes.items():
            rows = table.loc[chosen]
            values, resampled[name] = rates(rows, point), rates(rows, weights)
            models[name] = {
                metric: {
                    "value": float(values[metric]),
                    "ci": shortcuts.percentile_interval(resampled[name][metric]),
                }
                for metric in METRICS
            }
        differences = {}
        for a, b in pairs:
            entry = {
                metric: {
                    "value": models[a][metric]["value"] - models[b][metric]["value"],
                    "ci": shortcuts.percentile_interval(
                        resampled[a][metric] - resampled[b][metric]
                    ),
                }
                for metric in METRICS
            }
            entry["break_even"] = general.crossing(
                entry["acc_adversarial"]["value"], entry["acc_faithful"]["value"]
            )
            differences[f"{a} minus {b}"] = entry
        cells.append(
            {
                "domain": domain,
                "channel": channel,
                "region": region,
                "units": len(chosen),
                "clips": int(clips.nunique()),
                "models": models,
                "differences": differences,
            }
        )
    return cells


def region_counts(units, regions):
    """{domain: {channel: {"units", "doubt"}}} for the domains with a region, channels apart."""
    counts = {}
    for unit, domain, channel in zip(units.index, units["domain"], units["channel"]):
        if unit not in regions:
            continue
        entry = counts.setdefault(domain, {}).setdefault(channel, {"units": 0, "doubt": 0})
        entry["units"] += 1
        entry["doubt"] += int(regions[unit] == "doubt")
    return counts
