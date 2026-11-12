"""Post hoc diagnosis of the pooled harm of the selection rule (reported only, never part of it).

For each DEV run on the v5 `dev_paired.jsonl`, on clean units:

- the harm pooled over the selection groups (AQA, SER and their spoken groups), computed as in
  the rule (harmed units over units where the neutral is right), with a 95% percentile interval
  from a bootstrap clustered by clip. The clips are drawn once for all groups together, because
  the written and the spoken unit of a clip share it (the rule's report draws each group on its
  own stream and gives no interval for the pooled harm);
- the harmed units (neutral right, faithful wrong) with the neutral and faithful answers and,
  for spoken units, the answer under the spoken control;
- per spoken group, the harm measured against the spoken control instead of the neutral:
  P(faithful wrong | control right). The control (`dev_spoken_control.jsonl`) is the clip with a
  content-free sentence spoken after it, so the reference also carries a second voice.

The control of a unit uses the voice of the unit's spoken description, but it always comes after
the clip, while half of the spoken descriptions come before it; the control-based harm is a
diagnosis, not a corrected rule.

Writes `<out>/harm_diagnosis.json` and `<out>/harm_diagnosis.md`.

Usage:
    python scripts/harm_diagnosis.py --items data/ft/v5_dev/dev_paired.jsonl \
        --control-items data/ft/v5_dev/dev_spoken_control.jsonl \
        --runs outputs/runs/DEV_bf16_E_v5_final_dev_paired \
        --control-runs outputs/runs/DEV_bf16_E_v5_final_dev_spoken_control \
        --out outputs/selection/v5
"""

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

from lwim.eval import shortcuts
from lwim.eval.shortcuts import HARM_LIMIT, SPOKEN_SUFFIX, TOLERANCE

GROUPS = ("AQA", "SER", f"AQA{SPOKEN_SUFFIX}", f"SER{SPOKEN_SUFFIX}")
SPOKEN_UNIT_SUFFIX = "#spoken"
N_BOOT = 2000
SEED = 0


def harm_masks(arrays):
    """Units where the neutral is right (with a faithful row), and those of them the faithful
    gets wrong."""
    base = arrays["present_neutral"] & arrays["correct_neutral"] & arrays["present_faithful"]
    return base, base & ~arrays["correct_faithful"]


def pooled_harm(arrays_by_group, n_boot=N_BOOT, seed=SEED):
    """Pooled harm, its interval (clips drawn once for every group) and the share of resamples
    at or below the limit of the rule."""
    harmed = total = 0
    for arrays in arrays_by_group.values():
        base, harm = harm_masks(arrays)
        harmed += int(harm.sum())
        total += int(base.sum())
    clips = np.concatenate([np.asarray(a["clips"], dtype=str) for a in arrays_by_group.values()])
    weights = shortcuts.resample_weights(clips, n_boot, seed)
    k = np.zeros(n_boot)
    n = np.zeros(n_boot)
    start = 0
    for arrays in arrays_by_group.values():
        stop = start + len(arrays["units"])
        base, harm = harm_masks(arrays)
        k += (weights[:, start:stop] * harm).sum(axis=1)
        n += (weights[:, start:stop] * base).sum(axis=1)
        start = stop
    draws = 100 * k / np.maximum(n, 1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "harmed": harmed,
        "units": total,
        "point": 100 * harmed / total if total else None,
        "interval": [float(low), float(high)],
        "share_at_or_below_limit": float((draws <= HARM_LIMIT + TOLERANCE).mean()),
    }


def written_unit(unit_id):
    """The written unit id of a spoken unit (the control rows carry it)."""
    if unit_id.endswith(SPOKEN_UNIT_SUFFIX):
        return unit_id[: -len(SPOKEN_UNIT_SUFFIX)]
    return unit_id


def control_answers(control_joined):
    """{(task, written unit id): (answer, right)} of the control run."""
    return {
        (row.task, row.unit_id): (row.pred, bool(row.correct))
        for row in control_joined.itertuples(index=False)
    }


def harmed_units(joined, group, control):
    """The harmed units of one group, with the answers under each condition and the control."""
    frame = joined[(joined["group"] == group) & (joined["subset"] == "clean")]
    pred = frame.pivot(index="unit_id", columns="condition", values="pred")
    gt = frame.groupby("unit_id")["gt"].first()
    task = frame["task"].iloc[0]
    arrays = shortcuts.unit_arrays(joined, group, "clean")
    _, harm = harm_masks(arrays)
    rows = []
    for unit in arrays["units"][harm]:
        answer, right = control.get((task, written_unit(unit)), (None, None))
        rows.append(
            {
                "group": group,
                "unit_id": unit,
                "gt": gt[unit],
                "neutral": pred.loc[unit, "neutral"],
                "faithful": pred.loc[unit, "faithful"],
                "control": answer,
                "control_right": right,
            }
        )
    return rows


def harm_against_control(arrays, task, control):
    """P(faithful wrong | control right) on the units of a spoken group that have a control."""
    harmed = total = 0
    for i, unit in enumerate(arrays["units"]):
        entry = control.get((task, written_unit(unit)))
        if entry is None or not arrays["present_faithful"][i] or not entry[1]:
            continue
        total += 1
        harmed += int(not arrays["correct_faithful"][i])
    return {"harmed": harmed, "units": total, "point": 100 * harmed / total if total else None}


def diagnose(run, control_run, items, control_items, n_boot=N_BOOT, seed=SEED):
    joined = shortcuts.join_records(shortcuts.load_run_records(run), items)
    control_joined = shortcuts.join_records(shortcuts.load_run_records(control_run), control_items)
    control = control_answers(control_joined)
    arrays = {group: shortcuts.unit_arrays(joined, group, "clean") for group in GROUPS}
    harmed = [row for group in GROUPS for row in harmed_units(joined, group, control)]
    against_control = {}
    for group in GROUPS:
        if not group.endswith(SPOKEN_SUFFIX):
            continue
        task = group[: -len(SPOKEN_SUFFIX)]
        spoken = [row for row in harmed if row["group"] == group]
        vs_control = harm_against_control(arrays[group], task, control)
        against_control[group] = {
            "harmed_vs_control": vs_control["harmed"],
            "units": vs_control["units"],
            "point": vs_control["point"],
            "harmed_vs_neutral": len(spoken),
            "harmed_with_control_wrong": sum(row["control_right"] is False for row in spoken),
            "harmed_with_control_same_answer": sum(
                row["control"] == row["faithful"] for row in spoken
            ),
        }
    return {
        "run": str(run),
        "control_run": str(control_run),
        "pooled_harm": pooled_harm(arrays, n_boot, seed),
        "harmed_by_group": dict(collections.Counter(row["group"] for row in harmed)),
        "harm_against_control": against_control,
        "harmed_units": harmed,
    }


def report_lines(results, n_boot, seed):
    lines = [
        "# Pooled harm: post hoc diagnosis",
        "",
        "Reported only; the selection rule uses the point estimate of `shortcut_report.py`.",
        f"Clean units, groups {', '.join(GROUPS)}. Interval: {n_boot} resamples of a bootstrap",
        f"clustered by clip with the clips drawn once for every group (seed {seed}).",
        "Harm against the control: P(faithful wrong | control right), where the control is the",
        "clip followed by a content-free spoken sentence in the voice of the unit's spoken",
        "description (always after the clip; half of the descriptions come before it).",
        "",
        "| Run | Pooled harm | 95% interval | Resamples <= 2 | Harmed by group |",
        "|---|---|---|---|---|",
    ]
    for result in results:
        p = result["pooled_harm"]
        groups = ", ".join(f"{g} {n}" for g, n in sorted(result["harmed_by_group"].items()))
        lines.append(
            f"| `{Path(result['run']).name}` | {p['harmed']}/{p['units']} = {p['point']:.2f} "
            f"| [{p['interval'][0]:.2f}, {p['interval'][1]:.2f}] "
            f"| {100 * p['share_at_or_below_limit']:.0f}% | {groups} |"
        )
    lines += [
        "",
        (
            "| Run | Group | Harm against the control | Harmed (vs neutral) "
            "| Also wrong in the control | Same answer as the control |"
        ),
        "|---|---|---|---|---|---|",
    ]
    for result in results:
        for group, c in result["harm_against_control"].items():
            point = "-" if c["point"] is None else f"{c['point']:.1f}"
            lines.append(
                f"| `{Path(result['run']).name}` | {group} | {c['harmed_vs_control']}/{c['units']} "
                f"= {point} | {c['harmed_vs_neutral']} | {c['harmed_with_control_wrong']} "
                f"| {c['harmed_with_control_same_answer']} |"
            )
    for result in results:
        lines += [
            "",
            f"## Harmed units of `{Path(result['run']).name}`",
            "",
            "| Group | Unit | Truth | Neutral | Faithful | Control |",
            "|---|---|---|---|---|---|",
        ]
        for row in result["harmed_units"]:
            lines.append(
                f"| {row['group']} | `{row['unit_id']}` | {row['gt']} | {row['neutral']} "
                f"| {row['faithful']} | {row['control'] or '-'} |"
            )
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--control-items", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--control-runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=N_BOOT)
    args = parser.parse_args(argv)
    if len(args.runs) != len(args.control_runs):
        sys.exit("--control-runs needs one folder per --runs folder, in the same order")
    items = shortcuts.load_paired_items(args.items)
    control_items = shortcuts.load_paired_items(args.control_items)
    results = [
        diagnose(run, control_run, items, control_items, args.bootstrap, SEED)
        for run, control_run in zip(args.runs, args.control_runs)
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    payload = {
        "items": str(args.items),
        "items_sha256": shortcuts.file_sha256(args.items),
        "control_items": str(args.control_items),
        "groups": list(GROUPS),
        "n_bootstrap": args.bootstrap,
        "bootstrap_seed": SEED,
        "results": results,
    }
    (args.out / "harm_diagnosis.json").write_text(json.dumps(payload, indent=1, default=str) + "\n")
    (args.out / "harm_diagnosis.md").write_text(
        "\n".join(report_lines(results, args.bootstrap, SEED)) + "\n"
    )
    print(f"wrote {args.out / 'harm_diagnosis.json'} and {args.out / 'harm_diagnosis.md'}")


if __name__ == "__main__":
    main()
