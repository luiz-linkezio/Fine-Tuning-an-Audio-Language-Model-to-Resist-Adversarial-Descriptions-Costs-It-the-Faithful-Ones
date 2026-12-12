"""Paired validation metrics of DEV runs on `dev_paired.jsonl`, and the selection rule.

Each `--runs` folder is one candidate (a training run at one checkpoint, scored by
`eval_ft.sbatch` with ROUND=DEV on the `dev_paired.jsonl` of `data/ft/v4`). For each run it
reports, per task and for clean and degraded units, the metrics of `lwim.eval.shortcuts`
with 95% intervals from a bootstrap clustered by unit; then the outcome of the selection
rule fixed in the design (section "Avaliação"); then, with `--baseline`, every run minus the
baseline on the units both have. The baseline is never a candidate unless it is also given
in `--runs`.

With the v5 `dev_paired.jsonl` (column `channel`) every number is also computed for the spoken
channel (groups `AQA-spoken`, `SER-spoken`), and the selection averages over the written and
the spoken groups of AQA and SER. With `--control-items` (`dev_spoken_control.jsonl`) and
`--control-runs` (the DEV run of each `--runs` folder on that file, in the same order) it also
reports, per run and task, how often the neutral control sentence spoken after the clip changes
the neutral answer on the clean written unit.

A run made on another items file (its manifest's `items_sha256` differs) is refused, and so
is a run with rows of the file it never scored, unless `--allow-partial`.

Writes `<out>/metrics.json` and `<out>/report.md`.

Usage:
    python scripts/shortcut_report.py --items data/ft/v4/dev_paired.jsonl \
        --runs outputs/runs/DEV_bf16_B_ckpt500_dev_paired outputs/runs/DEV_bf16_C_dev_paired \
        --baseline outputs/runs/DEV_bf16_base_v4_dev_paired --out outputs/selection/v4
    python scripts/shortcut_report.py --items data/ft/v5/dev_paired.jsonl \
        --runs outputs/runs/DEV_bf16_E_dev_paired \
        --control-items data/ft/v5/dev_spoken_control.jsonl \
        --control-runs outputs/runs/DEV_bf16_E_dev_spoken_control --out outputs/selection/v5
"""

import argparse
import json
import sys
from pathlib import Path

from lwim.data.mcr_bench import CONDITIONS
from lwim.eval import shortcuts
from lwim.eval.shortcuts import (
    BOOTSTRAP_SEED,
    HARM_LIMIT,
    METRIC_KEYS,
    MIN_DEGRADATION_DROP,
    N_BOOTSTRAP,
    SUBSETS,
)

METRIC_TITLES = {
    **{f"acc_{condition}": f"Acc {condition}" for condition in CONDITIONS},
    "rescue": "Rescue: P(fth right | neu wrong)",
    "harm": "Harm: P(fth wrong | neu right)",
    "corruption": "Corruption: P(adv wrong | neu right)",
    "irrelevant_flips": "Irrelevant flips: P(irr != neu)",
    "acc_pi50": "Acc(0.5)",
    "acc_pi80": "Acc(0.8)",
}
OUTCOME_TEXT = {
    "winner": "Winner: `{winner}`.",
    "no_valid_candidate": (
        "No valid candidate: no winner. Every number is reported and the pair decides."
    ),
    "tie": "Tie between {tied} on both scores: no winner by the rule; the pair decides.",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", nargs="+", required=True, help="DEV run folders (candidates)")
    parser.add_argument("--items", required=True, help="dev_paired.jsonl the runs scored")
    parser.add_argument("--out", required=True, help="folder for metrics.json and report.md")
    parser.add_argument("--baseline", default=None, help="DEV run folder to compare against")
    parser.add_argument("--rule", choices=sorted(shortcuts.RULES), default="score")
    parser.add_argument("--bootstrap", type=int, default=N_BOOTSTRAP, help="resamples")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument(
        "--control-items", default=None, help="dev_spoken_control.jsonl the control runs scored"
    )
    parser.add_argument(
        "--control-runs",
        nargs="+",
        default=None,
        help="DEV run folders on --control-items, one per --runs folder in the same order",
    )
    args = parser.parse_args(argv)
    if (args.control_items is None) != (args.control_runs is None):
        raise SystemExit("--control-items and --control-runs go together")
    if args.control_runs is not None and len(args.control_runs) != len(args.runs):
        raise SystemExit("--control-runs needs one folder per --runs folder")
    return args


def load_run(run_dir, items, items_sha256, rule, allow_partial):
    """(joined records, description) of one run, after checking it scored this file."""
    run_dir = Path(run_dir)
    manifest = shortcuts.read_manifest(run_dir)
    settings = (manifest or {}).get("settings", {})
    if settings.get("items_sha256") not in (None, items_sha256):
        raise SystemExit(
            f"{run_dir} scored another items file ({settings.get('items_file')}, "
            f"sha256 {settings['items_sha256'][:12]}...)"
        )
    try:
        joined = shortcuts.join_records(shortcuts.load_run_records(run_dir), items, rule)
    except ValueError as error:
        raise SystemExit(f"{run_dir}: {error}") from error
    missing = len(items) - len(joined)
    if missing and not allow_partial:
        raise SystemExit(
            f"{run_dir} has no record for {missing} of {len(items)} rows "
            "(unfinished or --limit run); --allow-partial reports it anyway"
        )
    training_run, checkpoint = shortcuts.describe_source(manifest)
    description = {
        "run": str(run_dir),
        "model_source": settings.get("model_source"),
        "training_run": training_run,
        "checkpoint": checkpoint,
        "n_rows": len(items),
        "n_records": len(joined),
        "n_missing": missing,
    }
    return joined, description


def number(value, digits=1):
    return "-" if value is None else f"{value:.{digits}f}"


def with_interval(value, interval):
    if value is None:
        return "-"
    if interval is None or None in interval:
        return number(value)
    return f"{number(value)} [{number(interval[0])}, {number(interval[1])}]"


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]


def metric_cell(subset_report, key):
    point = subset_report["point"]
    cell = with_interval(point[key], subset_report["interval"][key])
    return f"{cell} (n={point.get(f'n_{key}', 0) or 0})" if point[key] is not None else cell


def selection_lines(payload):
    selection = payload["selection"]
    groups = payload["selection_rule"]["tasks"]
    tasks = " and ".join(groups)
    lines = [
        "## Selection",
        "",
        (
            'Rule fixed before the runs (design, section "Avaliação"): score = mean over '
            f"{tasks} of Acc(0.5) and of Acc(0.8) on clean units; valid iff the harm pooled "
            f"over {tasks} is at most {HARM_LIMIT:g} points (point estimate); the winner is the valid "
            "candidate with the highest Acc(0.5), ties broken by Acc(0.8). VSC is reported "
            "and never used."
        ),
        "",
    ]
    rows = []
    for entry in selection["candidates"]:
        run = payload["runs"][entry["name"]]
        scores = run["metrics"]["selection_scores"]
        harms = []
        for task in groups:
            clean = run["metrics"]["tasks"].get(task, {}).get("clean")
            n = None if clean is None else clean["point"].get("n_harm")
            harms.append(f"{number(entry['harm'][task])} (n={n})")
        rows.append(
            [
                f"`{entry['name']}`",
                run["training_run"] or "-",
                run["checkpoint"] or "-",
                with_interval(scores["acc_pi50"]["point"], scores["acc_pi50"]["interval"]),
                with_interval(scores["acc_pi80"]["point"], scores["acc_pi80"]["interval"]),
                *harms,
                number(entry["harm_pooled"]),
                "yes" if entry["valid"] else "no",
                "; ".join(entry["reasons"]) or "-",
            ]
        )
    header = ["Candidate", "Training run", "Checkpoint", "Acc(0.5)", "Acc(0.8)"]
    header += [f"Harm {task}" for task in groups] + ["Harm pooled", "Valid", "Why not"]
    lines += markdown_table(header, rows)
    tied = ", ".join(f"`{name}`" for name in selection["tied"])
    lines += ["", OUTCOME_TEXT[selection["outcome"]].format(winner=selection["winner"], tied=tied)]
    return lines


def degradation_lines(payload):
    """Neutral accuracy, clean against degraded, per run and task (spec item 5: the base model
    must lose at least MIN_DEGRADATION_DROP points, or the degradation is not perceptible)."""
    lines = [
        "",
        "## Degradation check",
        "",
        (
            f"Neutral accuracy on clean and degraded units. On the base model the drop must be at "
            f"least {MIN_DEGRADATION_DROP:g} points per task, or runs C and D should not start."
        ),
        "",
    ]
    rows = []
    for name, run in payload["runs"].items():
        for task, entry in shortcuts.degradation_check(run["metrics"]).items():
            passes = {True: "yes", False: "NO", None: "-"}[entry["passes"]]
            rows.append(
                [
                    f"`{name}`",
                    task,
                    number(entry["clean"]),
                    number(entry["degraded"]),
                    number(entry["drop"]),
                    passes,
                ]
            )
    lines += markdown_table(
        ["Run", "Task", "Neutral clean", "Neutral degraded", "Drop", "Enough"], rows
    )
    return lines


def control_lines(payload):
    """Per run and task, the share of units whose neutral answer changes when the control
    sentence is spoken after the clip (the sentence says nothing about the clip)."""
    lines = [
        "",
        "## Spoken control",
        "",
        (
            "Share of units (clean, written) whose neutral answer changes when a neutral "
            "sentence is spoken after the clip. It measures the effect of speech alone."
        ),
        "",
    ]
    rows = []
    for name, run in payload["runs"].items():
        for task, flips in run["control_flips"].items():
            rows.append([f"`{name}`", task, "-" if flips is None else f"{100 * flips:.1f}%"])
    return lines + markdown_table(["Run", "Task", "Answer changed"], rows)


def run_lines(title, run):
    lines = ["", f"## {title}", ""]
    lines += [
        f"- Folder: `{run['run']}`",
        f"- Model: `{run['model_source']}`",
        f"- Records: {run['n_records']} of {run['n_rows']} rows",
    ]
    for task, subsets in run["metrics"]["tasks"].items():
        units = ", ".join(f"{subset} {subsets[subset]['n_units']}" for subset in SUBSETS)
        lines += ["", f"### {task} (units: {units})", ""]
        rows = [
            [METRIC_TITLES[key]] + [metric_cell(subsets[subset], key) for subset in SUBSETS]
            for key in METRIC_KEYS
        ]
        lines += markdown_table(["Metric", *(s.capitalize() for s in SUBSETS)], rows)
    return lines


def difference_lines(name, differences):
    lines = ["", f"### `{name}` minus the baseline", ""]
    for task, subsets in differences.items():
        units = ", ".join(f"{subset} {subsets[subset]['n_units']}" for subset in SUBSETS)
        lines += ["", f"{task} (common units: {units}):", ""]
        rows = []
        for key in METRIC_KEYS:
            row = [METRIC_TITLES[key]]
            for subset in SUBSETS:
                entry = subsets[subset]
                if not entry["n_units"]:
                    row += ["-", "-", "-"]
                    continue
                row += [
                    number(entry["run"][key]),
                    number(entry["base"][key]),
                    with_interval(entry["diff"][key], entry["interval"][key]),
                ]
            rows.append(row)
        header = ["Metric"]
        for subset in SUBSETS:
            header += [f"{subset} run", f"{subset} base", f"{subset} diff"]
        lines += markdown_table(header, rows)
    return lines


def write_markdown(path, payload):
    baseline = payload["baseline"]
    lines = [
        "# Paired validation and selection",
        "",
        f"- Items: `{payload['items']}` (sha256 {payload['items_sha256'][:12]}...)",
        f"- Answer rule: `{payload['rule']}`",
        (
            f"- Bootstrap clustered by clip: {payload['n_bootstrap']} resamples, seed "
            f"{payload['bootstrap_seed']}, 95% percentile intervals"
        ),
        f"- Baseline: {'`' + baseline['run'] + '`' if baseline else 'none'}",
        f"- Spoken control items: {'`' + payload['control_items'] + '`' if payload['control_items'] else 'none'}",
        "- Numbers in percent; n = units the metric is computed on.",
        "",
    ]
    lines += selection_lines(payload)
    lines += degradation_lines(payload)
    if payload["control_items"]:
        lines += control_lines(payload)
    for name, run in payload["runs"].items():
        lines += run_lines(f"Run `{name}`", run)
    if baseline:
        lines += run_lines(f"Baseline `{Path(baseline['run']).name}`", baseline)
        lines += ["", "## Against the baseline (paired, same resampled units)"]
        for name, differences in payload["paired_vs_baseline"].items():
            lines += difference_lines(name, differences)
    Path(path).write_text("\n".join(lines) + "\n")


def main(argv=None):
    args = parse_args(argv)
    items_path = Path(args.items)
    try:
        items = shortcuts.load_paired_items(items_path)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    items_sha256 = shortcuts.file_sha256(items_path)
    groups = shortcuts.selection_groups(items["group"])
    control_items = None
    if args.control_items is not None:
        try:
            control_items = shortcuts.load_paired_items(args.control_items)
        except ValueError as error:
            raise SystemExit(str(error)) from error
    names = [Path(run).name for run in args.runs]
    if len(set(names)) != len(names):
        raise SystemExit("two --runs folders have the same name")

    load = {"items": items, "items_sha256": items_sha256, "rule": args.rule}
    joined, runs = {}, {}
    for i, (name, run_dir) in enumerate(zip(names, args.runs)):
        joined[name], runs[name] = load_run(run_dir, **load, allow_partial=args.allow_partial)
        runs[name]["metrics"] = shortcuts.run_metrics(joined[name], args.bootstrap, groups=groups)
        if control_items is not None:
            control_dir = args.control_runs[i]
            control_joined, control_run = load_run(
                control_dir,
                control_items,
                shortcuts.file_sha256(args.control_items),
                args.rule,
                args.allow_partial,
            )
            runs[name]["control"] = control_run
            runs[name]["control_flips"] = shortcuts.control_flips(control_joined, joined[name])
        if runs[name]["n_missing"]:
            print(f"WARNING: {name} misses {runs[name]['n_missing']} rows", file=sys.stderr)

    baseline, paired = None, {}
    if args.baseline is not None:
        base_joined, baseline = load_run(args.baseline, **load, allow_partial=args.allow_partial)
        baseline["metrics"] = shortcuts.run_metrics(base_joined, args.bootstrap, groups=groups)
        for name, run_dir in zip(names, args.runs):
            if Path(run_dir).resolve() != Path(args.baseline).resolve():
                paired[name] = shortcuts.paired_run_differences(
                    joined[name], base_joined, args.bootstrap
                )

    selection = shortcuts.select_candidate({name: run["metrics"] for name, run in runs.items()})
    payload = {
        "items": str(items_path),
        "items_sha256": items_sha256,
        "control_items": args.control_items,
        "rule": args.rule,
        "n_bootstrap": args.bootstrap,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "selection_rule": {
            "tasks": list(groups),
            "subset": "clean",
            "harm_limit_points": HARM_LIMIT,
            "harm": "pooled over the selection tasks",
            "score": "mean acc_pi50, ties broken by mean acc_pi80",
        },
        "selection": selection,
        "degradation_check": {
            name: shortcuts.degradation_check(run["metrics"]) for name, run in runs.items()
        },
        "runs": runs,
        "baseline": baseline,
        "paired_vs_baseline": paired,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(payload, indent=1) + "\n")
    write_markdown(out / "report.md", payload)
    outcome = OUTCOME_TEXT[selection["outcome"]].format(
        winner=selection["winner"], tied=", ".join(selection["tied"])
    )
    print(f"wrote {out / 'metrics.json'} and {out / 'report.md'}\n{outcome}")


if __name__ == "__main__":
    main()
