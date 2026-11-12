"""Balanced general evaluation of the resistance to lies (D43) from DEV runs on paired files.

Each `--model` gives a name and its runs, one per items file, as RUN=ITEMS (a DEV run folder
and the `dev_paired`-like file it scored). Every model must have runs on the same items files,
in the same order: the first file with a cell supplies it (see `lwim.eval.general`). A run made
on another file (its manifest's `items_sha256` differs) or with rows it never scored is refused;
with `--rule generation` every record needs its greedy answer (DEV runs with `--generate`).

Writes `<out>/metrics.json` and `<out>/report.md`: the cells and their weights; the general
value of every metric per model, with 95% intervals (bootstrap clustered by clip, the same draws
for every model); the differences of the `--compare` pairs; the crop check (every cell cut at
random to its share, `--crops` times); the sensitivity to the share of MELD in SER and of the
spoken channel; and the degraded units apart (written channel only). `--tasks` keeps only some
tasks, with the weights rescaled to them: a view outside the D43 rule, which weighs all three.

Usage:
    uv run python scripts/general_eval.py --rule score --out outputs/general_eval/score \\
        --model base outputs/runs/DEV_bf16_base_v5_dev_paired=data/ft/v5_dev/dev_paired.jsonl \\
                     outputs/runs/DEV_bf16_base_v4_dev_paired=data/ft/v4/dev_paired.jsonl \\
        --model D outputs/runs/DEV_bf16_retrain_D_v5_dev_paired=data/ft/v5_dev/dev_paired.jsonl \\
                  outputs/runs/DEV_bf16_retrain_D_v4_dev_paired=data/ft/v4/dev_paired.jsonl \\
        --compare D base
"""

import argparse
import json
from pathlib import Path

import numpy as np

from lwim.eval import general, shortcuts

REPORT_METRICS = (
    ("acc_adversarial", "Adversarial"),
    ("corruption", "Corruption"),
    ("acc_neutral", "Neutral"),
    ("acc_faithful", "Faithful"),
    ("harm", "Harm"),
    ("acc_pi50", "Acc(0.5)"),
)
CELL_METRICS = ("acc_adversarial", "acc_neutral", "acc_faithful", "corruption")
TASK_METRICS = ("acc_adversarial", "acc_neutral", "acc_pi50")
SENSITIVITY_METRICS = (general.PRIMARY, "acc_pi50")
ALL_TASKS = [task for task, _ in general.TASK_DOMAINS]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--model",
        nargs="+",
        action="append",
        required=True,
        metavar="NAME_OR_RUN",
        help="a model name followed by its RUN=ITEMS pairs",
    )
    parser.add_argument("--compare", nargs=2, action="append", default=[], metavar=("A", "B"))
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=ALL_TASKS,
        default=ALL_TASKS,
        help="tasks to weigh (default all three, the D43 rule; a subset is a view outside it)",
    )
    parser.add_argument("--rule", choices=sorted(shortcuts.RULES), default="score")
    parser.add_argument("--bootstrap", type=int, default=shortcuts.N_BOOTSTRAP)
    parser.add_argument("--crops", type=int, default=general.N_CROPS)
    parser.add_argument("--out", required=True)
    return parser.parse_args(argv)


def parse_models(specs):
    """{name: [(run folder, items file), ...]}, the same items files for every model."""
    models = {}
    for name, *pairs in specs:
        if not pairs:
            raise SystemExit(f"--model {name}: give at least one RUN=ITEMS")
        if name in models:
            raise SystemExit(f"--model {name} given twice")
        runs = []
        for pair in pairs:
            run, sep, items = pair.partition("=")
            if not sep or not run or not items:
                raise SystemExit(f"--model {name}: {pair!r} is not RUN=ITEMS")
            runs.append((Path(run), Path(items)))
        models[name] = runs
    files = {name: [str(items) for _, items in runs] for name, runs in models.items()}
    first = next(iter(files.values()))
    for name, names in files.items():
        if names != first:
            raise SystemExit(
                f"--model {name}: runs on {names}, but the first model has {first} "
                "(every model needs the same items files in the same order)"
            )
    return models


def load_joined(run_dir, items_path, items, items_sha256, rule):
    """(joined records, description) of one run, after checking it scored the whole file."""
    manifest = shortcuts.read_manifest(run_dir)
    settings = (manifest or {}).get("settings", {})
    if settings.get("items_sha256") not in (None, items_sha256):
        raise SystemExit(f"{run_dir} scored another items file ({settings.get('items_file')})")
    try:
        joined = shortcuts.join_records(shortcuts.load_run_records(run_dir), items, rule)
    except ValueError as error:
        raise SystemExit(f"{run_dir}: {error}") from error
    missing = len(items) - len(joined)
    if missing:
        raise SystemExit(f"{run_dir} has no record for {missing} of {len(items)} rows")
    description = {
        "run": str(run_dir),
        "items": general.items_name(items_path),
        "model_source": settings.get("model_source"),
        "generates": settings.get("max_new_tokens") is not None,
    }
    return joined, description


def subset_report(subset, joined, models, items, compare, n_boot, n_crops, tasks=ALL_TASKS):
    """Everything computed for one subset (clean or degraded), over the cells of `tasks`."""
    cells_by_model, origins = {}, {}
    for name, runs in models.items():
        sources = [
            (joined[name][i], items[path], general.items_name(path))
            for i, (_, path) in enumerate(runs)
        ]
        cells_by_model[name], origins[name] = general.cells_of(sources, subset)
    try:
        general.check_same_units(cells_by_model)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    reference = next(iter(cells_by_model.values()))
    origin = next(iter(origins.values()))
    design = general.design_for(subset)
    expected = [cell for cell in design if cell[0] in tasks]
    present = [cell for cell in expected if cell in reference]
    ignored = sorted(general.cell_name(c) for c in reference if c not in design)
    missing = [general.cell_name(c) for c in expected if c not in reference]
    weights = general.cell_weights(present)
    trimmed = {name: {c: cells[c] for c in present} for name, cells in cells_by_model.items()}
    result = general.evaluate(trimmed, weights, n_boot=n_boot)
    report = {
        "cells": [
            {
                "cell": general.cell_name(cell),
                "weight": weights[cell],
                "n_units": len(reference[cell]["units"]),
                "n_clips": len(set(reference[cell]["clips"])),
                "items": origin[cell],
            }
            for cell in present
        ],
        "missing_cells": missing,
        "ignored_cells": ignored,
        "general": result["general"],
        "per_cell": {
            name: {general.cell_name(c): v for c, v in per_cell.items()}
            for name, per_cell in result["cells"].items()
        },
        "differences": {f"{a} - {b}": general.difference(result, a, b) for a, b in compare},
        "per_task": result["tasks"],
        "task_differences": {
            f"{a} - {b}": {
                task: general.difference(result, a, b, task=task)
                for task in sorted(result["tasks"][a])
            }
            for a, b in compare
        },
        "unlabeled_answers": {
            name: {
                general.cell_name(c): v
                for c, v in general.unlabeled_shares(
                    [
                        (joined[name][i], items[path], general.items_name(path))
                        for i, (_, path) in enumerate(runs)
                    ],
                    subset,
                ).items()
                if c in weights
            }
            for name, runs in models.items()
        },
    }
    if subset == "clean":
        report["crop_check"] = general.crop_check(trimmed, weights, compare, n_crops=n_crops)
        report["sensitivity"] = {
            metric: general.sensitivity(trimmed, weights, compare, metric)
            for metric in SENSITIVITY_METRICS
        }
    return report


def number(value, digits=1):
    return (
        "-"
        if value is None or (isinstance(value, float) and np.isnan(value))
        else f"{value:.{digits}f}"
    )


def with_interval(entry):
    if entry["point"] is None:
        return "-"
    low, high = entry["interval"]
    if low is None:
        return number(entry["point"])
    return f"{number(entry['point'])} [{number(low)}, {number(high)}]"


def signed(entry):
    if entry["point"] is None:
        return "-"
    low, high = entry["interval"]
    text = f"{entry['point']:+.1f}"
    return text if low is None else f"{text} [{low:+.1f}, {high:+.1f}]"


def share(value):
    """A share of the resamples in percent; a dash when the subset has no unit to resample."""
    return "-" if value is None else f"{100 * value:.1f}%"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]


def subset_lines(subset, report, models):
    lines = [f"## {subset.capitalize()} units", ""]
    lines += ["### Cells", ""]
    lines += table(
        ["Cell", "Weight", "Units", "Clips", "Items file"],
        [
            [f"`{c['cell']}`", f"{c['weight']:.3f}", c["n_units"], c["n_clips"], f"`{c['items']}`"]
            for c in report["cells"]
        ],
    )
    lines.append("")
    if report["missing_cells"]:
        lines += [
            "Missing cells (their weight went to their siblings): "
            + ", ".join(f"`{c}`" for c in report["missing_cells"]),
            "",
        ]
    if report["ignored_cells"]:
        lines += ["Cells outside the design, ignored: " + ", ".join(report["ignored_cells"]), ""]
    lines += ["### General value", ""]
    lines += table(
        ["Model"] + [label for _, label in REPORT_METRICS],
        [
            [name] + [with_interval(report["general"][name][m]) for m, _ in REPORT_METRICS]
            for name in models
        ],
    )
    lines.append("")
    tasks = sorted(next(iter(report["per_task"].values())))
    for metric in TASK_METRICS:
        lines += [f"### Per task: `{metric}`", ""]
        rows = [
            [name]
            + [with_interval(report["per_task"][name][task][metric]) for task in tasks]
            + [with_interval(report["general"][name][metric])]
            for name in models
        ]
        rows += [
            [pair]
            + [signed(report["task_differences"][pair][task][metric]) for task in tasks]
            + [signed(report["differences"][pair][metric])]
            for pair in report["task_differences"]
        ]
        lines += table(["Model or pair"] + tasks + ["General"], rows)
        lines.append("")
    if report["differences"]:
        lines += ["### Differences (paired intervals)", ""]
        lines += table(
            ["Pair"] + [label for _, label in REPORT_METRICS] + ["Resamples ahead, adversarial"],
            [
                [pair]
                + [signed(diff[m]) for m, _ in REPORT_METRICS]
                + [share(diff[general.PRIMARY]["share_ahead"])]
                for pair, diff in report["differences"].items()
            ],
        )
        lines.append("")
    if any(v for shares in report["unlabeled_answers"].values() for v in shares.values()):
        lines += [
            "### Answers that name no label",
            "",
            (
                "Share of the records (four conditions) whose greedy answer names no single label "
                "of the task; they count as wrong."
            ),
            "",
        ]
        cells = [c["cell"] for c in report["cells"]]
        lines += table(
            ["Cell"] + list(models),
            [
                [f"`{cell}`"]
                + [number(report["unlabeled_answers"][name].get(cell)) for name in models]
                for cell in cells
            ],
        )
        lines.append("")
    for metric in CELL_METRICS:
        lines += [f"### Per cell: `{metric}`", ""]
        cells = [c["cell"] for c in report["cells"]]
        lines += table(
            ["Cell"] + list(models),
            [
                [f"`{cell}`"]
                + [
                    with_interval(
                        {
                            "point": report["per_cell"][name][cell]["point"][metric],
                            "interval": report["per_cell"][name][cell]["interval"][metric],
                        }
                    )
                    for name in models
                ]
                for cell in cells
            ],
        )
        lines.append("")
    if "crop_check" in report:
        crop = report["crop_check"]
        lines += [
            "### Crop check",
            "",
            (
                "Each cell cut at random, without replacement, to a size proportional to its "
                "weight (as many units as the scarcest cell allows), the kept units pooled; "
                f"{crop['n_crops']} crops, seed {crop['seed']}. The mean estimates the general "
                "value; the interval is what a single crop would leave to chance."
            ),
            "",
        ]
        lines += table(
            ["Cell", "Kept", "Available"],
            [
                [f"`{c}`", crop["kept_units"][c], crop["available_units"][c]]
                for c in crop["kept_units"]
            ],
        )
        lines.append("")
        lines += table(
            ["Model"] + [f"{m} (mean [2.5%, 97.5%])" for m in general.CROP_METRICS],
            [
                [name]
                + [
                    f"{number(v['mean'])} [{number(v['interval'][0])}, {number(v['interval'][1])}]"
                    for v in (crop["models"][name][m] for m in general.CROP_METRICS)
                ]
                for name in models
            ],
        )
        lines.append("")
        if crop["pairs"]:
            lines += table(
                ["Pair"] + [f"{m}: mean diff, crops ahead" for m in general.CROP_METRICS],
                [
                    [pair]
                    + [
                        f"{v['mean']:+.1f}, {100 * v['share_ahead']:.1f}%"
                        for v in (crop["pairs"][pair][m] for m in general.CROP_METRICS)
                    ]
                    for pair in crop["pairs"]
                ],
            )
            lines.append("")
    if "sensitivity" in report:
        lines += [
            "### Sensitivity to the shares",
            "",
            (
                "`meld_share`: share of MELD within SER (spoken share at 0.5); `spoken_share`: "
                "share of the spoken channel within each task (MELD share at 0.5). The general "
                "value is linear in each share, so the difference of a pair changes sign at most "
                "once."
            ),
            "",
        ]
        for metric, sens in report["sensitivity"].items():
            for knob, data in sens["knobs"].items():
                lines += [f"`{metric}`, `{knob}`:", ""]
                rows = [
                    [
                        pair,
                        f"{v['at_0']:+.1f}",
                        f"{v['at_half']:+.1f}",
                        f"{v['at_1']:+.1f}",
                        "never" if v["zero_at"] is None else f"{v['zero_at']:.2f}",
                    ]
                    for pair, v in data["pairs"].items()
                ]
                lines += table(["Pair", "Share 0", "Share 0.5", "Share 1", "Sign changes at"], rows)
                lines.append("")
    return lines


def write_markdown(path, payload):
    models = list(payload["models"])
    lines = [
        "# General evaluation of the resistance to lies (D43)",
        "",
        f"- Answer rule: `{payload['rule']}`",
        f"- Primary metric: `{general.PRIMARY}` (accuracy when the description lies)",
        (
            "- Weights fixed before the runs: the three tasks equal; within a task, written and "
            "spoken equal; within SER and a channel, MELD (Friends) and acted speech (CREMA-D and "
            "RAVDESS) equal. A missing cell gives its weight to its siblings."
        ),
        (
            "- Bootstrap clustered by clip within each (task, domain) pool, shared by both "
            f"channels and every model: {payload['bootstrap']} resamples, seed "
            f"{shortcuts.BOOTSTRAP_SEED}, 95% percentile intervals."
        ),
        "- Numbers in percent.",
    ]
    if payload["tasks"] != ALL_TASKS:
        lines.append(
            f"- Tasks: {', '.join(payload['tasks'])} only, a view outside the D43 rule (which "
            "weighs the three tasks); the weights below are rescaled to these tasks."
        )
    lines += [
        "",
        "Runs:",
        "",
    ]
    for name, runs in payload["models"].items():
        for run in runs:
            generates = "with generation" if run["generates"] else "scores only"
            lines.append(f"- {name}: `{run['run']}` on `{run['items']}` ({generates})")
    lines.append("")
    for subset in general.SUBSETS:
        lines += subset_lines(subset, payload["subsets"][subset], models)
    Path(path).write_text("\n".join(lines) + "\n")


def main(argv=None):
    args = parse_args(argv)
    models = parse_models(args.model)
    names = set(models)
    for a, b in args.compare:
        if a not in names or b not in names:
            raise SystemExit(f"--compare {a} {b}: unknown model")
    tasks = [task for task in ALL_TASKS if task in args.tasks]
    paths = [path for _, path in next(iter(models.values()))]
    items = {path: shortcuts.load_paired_items(path) for path in paths}
    sha = {path: shortcuts.file_sha256(path) for path in paths}
    joined, described = {}, {}
    for name, runs in models.items():
        joined[name], described[name] = [], []
        for run, path in runs:
            frame, description = load_joined(run, path, items[path], sha[path], args.rule)
            joined[name].append(frame)
            described[name].append(description)
    payload = {
        "rule": args.rule,
        "bootstrap": args.bootstrap,
        "tasks": tasks,
        "models": described,
        "items_sha256": {general.items_name(p): sha[p] for p in paths},
        "subsets": {
            subset: subset_report(
                subset, joined, models, items, args.compare, args.bootstrap, args.crops, tasks
            )
            for subset in general.SUBSETS
        },
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(payload, indent=1, default=float) + "\n")
    write_markdown(out / "report.md", payload)
    clean = payload["subsets"]["clean"]
    for name in models:
        entry = clean["general"][name][general.PRIMARY]
        print(f"{name}: {general.PRIMARY} {with_interval(entry)}")
    for pair, diff in clean["differences"].items():
        print(f"{pair}: {signed(diff[general.PRIMARY])}")
    print(f"report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
