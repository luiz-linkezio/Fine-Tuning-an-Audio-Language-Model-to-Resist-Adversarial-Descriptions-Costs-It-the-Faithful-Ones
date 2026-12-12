"""Balanced general evaluation of the resistance to lies (decision D43).

A model is measured on cells of units, one per (task, audio domain, channel), taken from paired
validation files (`dev_paired.jsonl`; the metrics of a cell are those of `lwim.eval.shortcuts`).
The general value of a metric is the weighted mean of its cells, with weights fixed before the
runs:

- the three tasks weigh the same;
- within a task, the written and the spoken channel weigh the same;
- within SER and a channel, the two audio domains weigh the same: MELD (the TV show Friends,
  the emotion data of run D) and acted speech (CREMA-D and RAVDESS, the emotion data of run E).

`DESIGN` lists the cells of clean units; degraded units only exist in the written channel. A
cell missing from the files gives its weight to its siblings and is reported as missing. When
two files have the same cell (the AQA and VSC units of the `v4` and `v5_dev` files share their
clips), the first file given supplies it, the same for every model.

Intervals come from a bootstrap clustered by clip within each (task, domain) pool: the clips of
a pool are drawn with replacement once per resample and every unit counts as often as its clip
was drawn, in both channels (a spoken unit is a copy of a written unit of the same clip) and for
every model, so the differences between models are paired.

The weighted mean is what cropping every cell at random to a size proportional to its weight and
pooling the kept units gives on average; `crop_check` draws such crops. `sensitivity` moves the
share of MELD in SER, or of the spoken channel, from 0 to 1.
"""

import hashlib
import math
from pathlib import Path

import numpy as np

from lwim.data.mcr_bench import CONDITIONS
from lwim.eval import shortcuts

DOMAINS = {
    "clotho_aqa": "clotho_aqa",
    "vocalsound": "vocalsound",
    "meld": "meld",
    "crema_d": "acted",
    "ravdess": "acted",
}
CHANNELS = ("written", "spoken")
TASK_DOMAINS = (("AQA", ("clotho_aqa",)), ("SER", ("meld", "acted")), ("VSC", ("vocalsound",)))
DESIGN = tuple(
    (task, domain, channel)
    for task, domains in TASK_DOMAINS
    for domain in domains
    for channel in CHANNELS
)
SPLIT_DOMAINS = ("meld", "acted")  # the two SER domains whose shares `meld_share` sets
SUBSETS = ("clean", "degraded")
PRIMARY = "acc_adversarial"  # D43: being right when the description lies
GENERAL_METRICS = (
    "acc_adversarial",
    "corruption",
    "acc_neutral",
    "acc_faithful",
    "harm",
    "rescue",
    "acc_irrelevant",
    "irrelevant_flips",
    "acc_pi50",
)
CROP_METRICS = ("acc_adversarial", "acc_neutral", "acc_faithful", "acc_pi50")
N_CROPS = 1000
SHARE_GRID = tuple(round(x, 2) for x in np.linspace(0.0, 1.0, 21))


def design_for(subset):
    """The cells expected in a subset: all of `DESIGN` for clean units, the written ones for
    degraded units."""
    if subset not in SUBSETS:
        raise ValueError(f"unknown subset {subset!r}")
    return DESIGN if subset == "clean" else tuple(c for c in DESIGN if c[2] == "written")


def cell_name(cell):
    return " ".join(cell)


def channel_of(group):
    """The channel of an analysis group of `shortcuts` (`SER`, `SER-spoken`, `SER-control`)."""
    for channel, suffix in shortcuts.CHANNEL_SUFFIX.items():
        if suffix and group.endswith(suffix):
            return channel
    return "written"


def split_cells(joined, items, subset):
    """{cell: rows} of one run joined to its items file (`shortcuts.join_records`), for one
    subset, without the rows of the spoken control."""
    frame = joined.merge(items[["item_id", "source"]], on="item_id", validate="one_to_one")
    unknown = sorted(set(frame["source"]) - set(DOMAINS))
    if unknown:
        raise ValueError(f"sources without a domain: {unknown}")
    frame = frame.assign(
        domain=frame["source"].map(DOMAINS), channel=[channel_of(g) for g in frame["group"]]
    )
    frame = frame[(frame["subset"] == subset) & frame["channel"].isin(CHANNELS)]
    return {cell: rows for cell, rows in frame.groupby(["task", "domain", "channel"], sort=True)}


def cells_of(sources, subset):
    """({cell: unit arrays}, {cell: items file}) of one model from its (joined records, items
    table, items file name) triples, in order: the first file with a cell supplies it."""
    cells, origin = {}, {}
    for joined, items, name in sources:
        for cell, rows in split_cells(joined, items, subset).items():
            if cell in cells:
                continue
            task, _, channel = cell
            cells[cell] = shortcuts.unit_arrays(rows, shortcuts.group_of(task, channel), subset)
            origin[cell] = str(name)
    return cells, origin


def unlabeled_shares(sources, subset):
    """{cell: share of the records whose answer names no label}, over the four conditions, with
    the cells chosen as in `cells_of`. Only meaningful for the generation rule (`pred` is None
    when the greedy answer names no single label; the score rule always names one)."""
    shares, seen = {}, set()
    for joined, items, _ in sources:
        for cell, rows in split_cells(joined, items, subset).items():
            if cell in seen:
                continue
            seen.add(cell)
            shares[cell] = float(rows["pred"].isna().mean() * 100.0) if len(rows) else None
    return shares


def check_same_units(cells_by_model):
    """Fails unless every model has the same cells, with the same units in the same order."""
    models = list(cells_by_model)
    reference = cells_by_model[models[0]]
    for model in models[1:]:
        cells = cells_by_model[model]
        if set(cells) != set(reference):
            missing = sorted(map(cell_name, set(reference) ^ set(cells)))
            raise ValueError(f"{model} and {models[0]} differ on the cells {missing}")
        for cell in reference:
            if list(cells[cell]["units"]) != list(reference[cell]["units"]):
                raise ValueError(
                    f"{model} and {models[0]} differ on the units of {cell_name(cell)}"
                )


def cell_weights(cells, meld_share=0.5, spoken_share=0.5):
    """{cell: weight} over the cells present, summing to 1: tasks equal; within a task the
    spoken channel gets `spoken_share` when both channels are present; within SER and a
    channel MELD gets `meld_share` when both domains are present."""
    present = sorted(set(cells))
    tasks = sorted({task for task, _, _ in present})
    weights = {}
    for task in tasks:
        channels = sorted({c for t, _, c in present if t == task})
        for channel in channels:
            if len(channels) == 1:
                channel_weight = 1.0
            else:
                channel_weight = spoken_share if channel == "spoken" else 1.0 - spoken_share
            domains = sorted({d for t, d, c in present if (t, c) == (task, channel)})
            for domain in domains:
                if len(domains) == 1:
                    domain_weight = 1.0
                elif set(domains) == set(SPLIT_DOMAINS):
                    domain_weight = meld_share if domain == "meld" else 1.0 - meld_share
                else:
                    domain_weight = 1.0 / len(domains)
                weights[(task, domain, channel)] = channel_weight * domain_weight / len(tasks)
    return weights


def weighted_mean(values, weights):
    """Sum of w * v over sum of w, over the cells whose value is not NaN; the values may be
    arrays (one per resample)."""
    numerator = denominator = 0.0
    for cell, weight in weights.items():
        value = np.asarray(values[cell], dtype=float)
        valid = ~np.isnan(value)
        numerator = numerator + np.where(valid, weight * value, 0.0)
        denominator = denominator + np.where(valid, weight, 0.0)
    safe = np.where(denominator > 0, denominator, 1.0)
    return np.where(denominator > 0, numerator / safe, np.nan)


def pool_seed(seed, task, domain):
    """The random stream of a (task, domain) pool, independent of which other pools exist."""
    return int(hashlib.sha1(f"{seed}:{task}:{domain}".encode()).hexdigest()[:8], 16)


def clip_draws(cells, n_boot=shortcuts.N_BOOTSTRAP, seed=shortcuts.BOOTSTRAP_SEED):
    """{cell: (n_boot, n_units) weights}: in each (task, domain) pool the clips of all its cells
    are drawn with replacement once per resample; a unit counts as often as its clip."""
    draws = {}
    for task, domain in sorted({cell[:2] for cell in cells}):
        pool = [cell for cell in sorted(cells) if cell[:2] == (task, domain)]
        labels = np.unique(np.concatenate([np.asarray(cells[c]["clips"], dtype=str) for c in pool]))
        rng = np.random.default_rng(pool_seed(seed, task, domain))
        picks = rng.integers(0, len(labels), (n_boot, len(labels)))
        counts = np.zeros((n_boot, len(labels)))
        np.add.at(counts, (np.arange(n_boot)[:, None], picks), 1)
        for cell in pool:
            codes = np.searchsorted(labels, np.asarray(cells[cell]["clips"], dtype=str))
            draws[cell] = counts[:, codes]
    return draws


def evaluate(
    cells_by_model,
    weights,
    metrics=GENERAL_METRICS,
    n_boot=shortcuts.N_BOOTSTRAP,
    seed=shortcuts.BOOTSTRAP_SEED,
):
    """Per model, every metric per cell, per task (its cells with their weights rescaled to
    sum to 1) and in general, each with a 95% interval, plus the resampled task and general
    values (`task_boot`, `boot`, for paired differences)."""
    reference = next(iter(cells_by_model.values()))
    draws = clip_draws({cell: reference[cell] for cell in weights}, n_boot, seed)
    task_weights = {}
    for cell, weight in weights.items():
        task_weights.setdefault(cell[0], {})[cell] = weight
    for task, cells in task_weights.items():
        total = sum(cells.values())
        task_weights[task] = {c: (w / total if total else 0.0) for c, w in cells.items()}
    result = {"cells": {}, "general": {}, "boot": {}, "tasks": {}, "task_boot": {}}
    for model, cells in cells_by_model.items():
        per_cell, resampled = {}, {}
        for cell in weights:
            arrays = cells[cell]
            point = shortcuts.metrics_at(arrays, shortcuts.ones(arrays))
            boot = shortcuts.metrics_at(arrays, draws[cell])
            per_cell[cell] = {
                "n_units": len(arrays["units"]),
                "point": {m: shortcuts.as_number(point[m]) for m in metrics},
                "interval": {m: shortcuts.percentile_interval(boot[m]) for m in metrics},
            }
            resampled[cell] = {m: boot[m] for m in metrics}
        general, boots = {}, {}
        for m in metrics:
            point = weighted_mean({c: _nan(per_cell[c]["point"][m]) for c in weights}, weights)
            boots[m] = weighted_mean({c: resampled[c][m] for c in weights}, weights)
            general[m] = {
                "point": shortcuts.as_number(point),
                "interval": shortcuts.percentile_interval(boots[m]),
            }
        per_task, task_boots = {}, {}
        for task, tw in sorted(task_weights.items()):
            per_task[task], task_boots[task] = {}, {}
            for m in metrics:
                point = weighted_mean({c: _nan(per_cell[c]["point"][m]) for c in tw}, tw)
                task_boots[task][m] = weighted_mean({c: resampled[c][m] for c in tw}, tw)
                per_task[task][m] = {
                    "point": shortcuts.as_number(point),
                    "interval": shortcuts.percentile_interval(task_boots[task][m]),
                }
        result["cells"][model] = per_cell
        result["general"][model] = general
        result["boot"][model] = boots
        result["tasks"][model] = per_task
        result["task_boot"][model] = task_boots
    return result


def _nan(value):
    return np.nan if value is None else value


def difference(result, a, b, metrics=GENERAL_METRICS, task=None):
    """General value (or, with `task`, the value of one task) of `a` minus that of `b`: point,
    95% paired interval and the share of resamples where `a` is ahead."""
    if task is None:
        values, boots = result["general"], result["boot"]
    else:
        values = {m: result["tasks"][m][task] for m in (a, b)}
        boots = {m: result["task_boot"][m][task] for m in (a, b)}
    out = {}
    for m in metrics:
        pa, pb = values[a][m]["point"], values[b][m]["point"]
        draws = boots[a][m] - boots[b][m]
        valid = draws[~np.isnan(draws)]
        out[m] = {
            "point": None if pa is None or pb is None else pa - pb,
            "interval": shortcuts.percentile_interval(draws),
            "share_ahead": float(np.mean(valid > 0)) if len(valid) else None,
        }
    return out


def crop_sizes(sizes, weights):
    """Units kept per cell by a crop: proportional to the weights, as many as the scarcest cell
    allows."""
    total = min(sizes[c] / w for c, w in weights.items() if w > 0)
    return {c: math.floor(total * w + 1e-9) for c, w in weights.items()}


def pooled_accuracy(cells, chosen):
    """Accuracy per condition (and Acc(0.5)) over the chosen units of every cell, pooled."""
    pooled = {}
    for condition in CONDITIONS:
        hits = present = 0
        for cell, index in chosen.items():
            mask = cells[cell][f"present_{condition}"][index]
            hits += int((cells[cell][f"correct_{condition}"][index] & mask).sum())
            present += int(mask.sum())
        pooled[f"acc_{condition}"] = 100.0 * hits / present if present else np.nan
    pooled["acc_pi50"] = 0.5 * pooled["acc_faithful"] + 0.5 * pooled["acc_adversarial"]
    return pooled


def crop_check(cells_by_model, weights, pairs, metrics=CROP_METRICS, n_crops=N_CROPS, seed=0):
    """The crop the pair proposed, drawn `n_crops` times: every cell cut at random (without
    replacement) to a size proportional to its weight, the kept units pooled. The mean over the
    crops estimates the weighted mean; the spread is what one crop alone would leave to chance."""
    reference = next(iter(cells_by_model.values()))
    sizes = {cell: len(reference[cell]["units"]) for cell in weights}
    keep = crop_sizes(sizes, weights)
    rng = np.random.default_rng(seed)
    values = {model: {m: np.empty(n_crops) for m in metrics} for model in cells_by_model}
    for r in range(n_crops):
        chosen = {
            cell: rng.choice(sizes[cell], size=keep[cell], replace=False)
            for cell in sorted(weights)
            if keep[cell]
        }
        for model, cells in cells_by_model.items():
            pooled = pooled_accuracy(cells, chosen)
            for m in metrics:
                values[model][m][r] = pooled[m]
    summary = {
        "n_crops": n_crops,
        "seed": seed,
        "kept_units": {cell_name(c): keep[c] for c in sorted(weights)},
        "available_units": {cell_name(c): sizes[c] for c in sorted(weights)},
        "models": {
            model: {
                m: {
                    "mean": float(np.mean(v[m])),
                    "interval": shortcuts.percentile_interval(v[m]),
                }
                for m in metrics
            }
            for model, v in values.items()
        },
        "pairs": {},
    }
    for a, b in pairs:
        summary["pairs"][f"{a} - {b}"] = {
            m: {
                "mean": float(np.mean(values[a][m] - values[b][m])),
                "share_ahead": float(np.mean(values[a][m] > values[b][m])),
            }
            for m in metrics
        }
    return summary


def crossing(d0, d1):
    """Where a difference that moves linearly from d0 (share 0) to d1 (share 1) is zero, or None
    when it keeps its sign (or is zero all along)."""
    if d0 is None or d1 is None or d0 == d1:
        return None
    share = d0 / (d0 - d1)
    return float(share) if 0.0 <= share <= 1.0 else None


def sensitivity(cells_by_model, weights, pairs, metric=PRIMARY, grid=SHARE_GRID):
    """The general value of `metric` per model when the share of MELD in SER (the spoken share
    at 0.5) or the share of the spoken channel (MELD at 0.5) moves along `grid`, and the share
    where each pair's difference changes sign (the general value is linear in each share)."""
    cells = list(weights)
    points = {
        model: {
            c: _nan(
                shortcuts.as_number(shortcuts.metrics_at(arr[c], shortcuts.ones(arr[c]))[metric])
            )
            for c in cells
        }
        for model, arr in cells_by_model.items()
    }
    out = {"metric": metric, "knobs": {}}
    for knob in ("meld_share", "spoken_share"):
        rows = []
        for share in grid:
            w = cell_weights(cells, **{knob: share})
            rows.append(
                {
                    "share": share,
                    **{m: float(weighted_mean(points[m], w)) for m in cells_by_model},
                }
            )
        ends = {
            share: {
                m: float(weighted_mean(points[m], cell_weights(cells, **{knob: share})))
                for m in cells_by_model
            }
            for share in (0.0, 0.5, 1.0)
        }
        crossings = {}
        for a, b in pairs:
            d0 = ends[0.0][a] - ends[0.0][b]
            d1 = ends[1.0][a] - ends[1.0][b]
            crossings[f"{a} - {b}"] = {
                "at_0": d0,
                "at_half": ends[0.5][a] - ends[0.5][b],
                "at_1": d1,
                "zero_at": crossing(d0, d1),
            }
        out["knobs"][knob] = {"grid": rows, "pairs": crossings}
    return out


def items_name(path):
    """`<folder>/<file>` of an items file, for the reports."""
    path = Path(path)
    return f"{path.parent.name}/{path.name}"
