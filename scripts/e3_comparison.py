"""Run E3 against run E2 (P15): what each model does with the truth and with the lie where the
base model is sure of its answer without description and where it is in doubt
(`lwim.eval.doubt`).

The runs are DEV rounds that generate text on the paired validation of the set; the regions
come from the base model's round on the same file and from the thresholds of the set's targets
manifest, fitted on the training units.

    uv run python scripts/e3_comparison.py --data data/ft/v6 --out outputs/e3_comparison \\
        --base outputs/runs/DEV_bf16_base_gen_v6_dev_paired \\
        --model E2.1 outputs/runs/DEV_bf16_E2_1_final_gen_dev_paired \\
        --model E3 outputs/runs/DEV_bf16_E3_final_gen_dev_paired --compare E3 E2.1

Writes `<out>/comparison.json` and `<out>/report.md`.
"""

import argparse
import json
from pathlib import Path

from lwim.eval import doubt, shortcuts

RULE = "generation"
BASE = "base"
ITEMS_FILE = "dev_paired.jsonl"
MANIFEST = "targets_manifest.json"
COLUMNS = (
    ("acc_neutral", "No description"),
    ("acc_faithful", "Truth"),
    ("acc_adversarial", "Lie"),
    ("follows_lie", "Follows the lie"),
    ("keeps_lie", "Keeps its answer under the lie"),
    ("acc_pi50", "Acc(1/2)"),
    ("acc_pi14", "Acc(1/7)"),
)
DIFFERENCE_COLUMNS = (
    ("acc_faithful", "Truth"),
    ("acc_adversarial", "Lie"),
    ("acc_pi50", "Acc(1/2)"),
    ("acc_pi14", "Acc(1/7)"),
)
REGION_NAMES = {doubt.ALL: "all", "sure": "sure", "doubt": "in doubt"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, required=True, help="the set, e.g. data/ft/v6")
    parser.add_argument("--items", default=ITEMS_FILE, help="the paired file inside --data")
    parser.add_argument("--base", type=Path, required=True, help="the base model's DEV round")
    parser.add_argument(
        "--model", nargs=2, action="append", default=[], metavar=("NAME", "RUN"), help="a model"
    )
    parser.add_argument(
        "--compare", nargs=2, action="append", default=[], metavar=("A", "B"), help="A minus B"
    )
    parser.add_argument("--n-boot", type=int, default=shortcuts.N_BOOTSTRAP)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    names = [BASE, *(name for name, _ in args.model)]
    if len(names) != len(set(names)):
        raise SystemExit(f"model names must differ and `{BASE}` is taken")
    stray = sorted({name for pair in args.compare for name in pair} - set(names))
    if stray:
        raise SystemExit(f"--compare names no model: {stray}")
    return args


def load_run(run, items, sha, base=False):
    """The joined records of one DEV round, after checking that it generated text on this
    very file (and, for the base, that it is the base model)."""
    settings = (shortcuts.read_manifest(run) or {}).get("settings", {})
    if settings.get("items_sha256") not in (None, sha):
        raise SystemExit(f"{run} scored another items file ({settings.get('items_file')})")
    if settings.get("max_new_tokens") is None:
        raise SystemExit(f"{run} did not generate text: it needs a DEV round with GENERATE=1")
    if base and settings.get("model_source") != "base":
        raise SystemExit(f"{run} is not a round of the base model ({settings.get('model_source')})")
    try:
        joined = shortcuts.join_records(shortcuts.load_run_records(run), items, RULE)
    except ValueError as error:
        raise SystemExit(f"{run}: {error}") from error
    if len(joined) != len(items):
        raise SystemExit(f"{run} has no record for {len(items) - len(joined)} of {len(items)} rows")
    return joined


def number(value):
    return "-" if value is None else f"{value:.1f}"


def with_interval(entry, signed=False):
    value = f"{entry['value']:+.1f}" if signed else number(entry["value"])
    low, high = entry["ci"]
    if low is None:
        return value
    return f"{value} [{low:+.1f}, {high:+.1f}]" if signed else f"{value} [{low:.1f}, {high:.1f}]"


def tie_text(entry, a, b):
    """Where the two models tie, in words, from the differences under the lie and the truth."""
    lie, truth = entry["acc_adversarial"]["value"], entry["acc_faithful"]["value"]
    if entry["break_even"] is None:
        if lie == truth == 0:
            return "tie at every share"
        return f"{a if lie + truth > 0 else b} ahead at every share"
    return f"{100 * entry['break_even']:.0f}% true ({a if truth > lie else b} ahead above)"


def model_tables(cells, channel):
    lines = []
    for domain in dict.fromkeys(cell["domain"] for cell in cells):
        lines += [
            f"### {domain}",
            "",
            "| Region | Units | Model | " + " | ".join(t for _, t in COLUMNS) + " |",
        ]
        lines.append("|---|---|---|" + "---|" * len(COLUMNS))
        for cell in cells:
            if cell["domain"] != domain or cell["channel"] != channel:
                continue
            for name, metrics in cell["models"].items():
                values = " | ".join(number(metrics[metric]["value"]) for metric, _ in COLUMNS)
                lines.append(
                    f"| {REGION_NAMES[cell['region']]} | {cell['units']} | {name} | {values} |"
                )
        lines.append("")
    return lines


def difference_table(cells, pair, channel):
    a, b = pair.split(" minus ")
    lines = [
        "| Domain | Region | Units | "
        + " | ".join(title for _, title in DIFFERENCE_COLUMNS)
        + " | The two tie at |",
        "|---|---|---|" + "---|" * (len(DIFFERENCE_COLUMNS) + 1),
    ]
    for cell in cells:
        if cell["channel"] != channel:
            continue
        entry = cell["differences"][pair]
        values = " | ".join(with_interval(entry[metric], True) for metric, _ in DIFFERENCE_COLUMNS)
        lines.append(
            f"| {cell['domain']} | {REGION_NAMES[cell['region']]} | {cell['units']} | {values} | "
            f"{tie_text(entry, a, b)} |"
        )
    return [*lines, ""]


def report_lines(payload):
    cells = payload["cells"]
    lines = [
        "# Run E3 against run E2 (P15): the validation split by the base model's doubt",
        "",
        (
            f"Rule `{RULE}`, clean units of `{payload['items']}`, percent of the units. A unit is in "
            "doubt when the base model's probability of its own answer without description, among "
            "the answers of the task, is below the threshold of its domain, fitted on the training "
            f"units (`{MANIFEST}`). Intervals: 95%, bootstrap by clip, {payload['n_boot']} resamples."
        ),
        "",
        (
            "Acc(p) is the accuracy when a share p of the descriptions is true: p times the accuracy "
            "with the truth plus (1 - p) times the accuracy under the lie. 1/7 is the share of true "
            "descriptions in the SER of the training set."
        ),
        "",
        "## Regions of the validation",
        "",
        "| Domain | Threshold | Channel | Units | In doubt |",
        "|---|---|---|---|---|",
    ]
    for domain, by_channel in payload["regions"].items():
        threshold = payload["thresholds"][domain]
        shown = "every unit in doubt" if threshold is None else f"{threshold:.3f}"
        for channel, entry in by_channel.items():
            share = 100.0 * entry["doubt"] / entry["units"]
            lines.append(
                f"| {domain} | {shown} | {channel} | {entry['units']} | {entry['doubt']} ({share:.1f}%) |"
            )
    lines += ["", "## Per model, channels pooled", ""]
    lines += model_tables(cells, doubt.BOTH)
    pairs = list(dict.fromkeys(pair for cell in cells for pair in cell["differences"]))
    for pair in pairs:
        lines += [f"## {pair}, channels pooled", "", *difference_table(cells, pair, doubt.BOTH)]
    for channel in ("written", "spoken"):
        lines += [f"## Per model, {channel} channel", ""]
        lines += model_tables(cells, channel)
        for pair in pairs:
            lines += [f"### {pair}, {channel} channel", "", *difference_table(cells, pair, channel)]
    return lines


def main(argv=None):
    args = parse_args(argv)
    path = args.data / args.items
    items, sha = shortcuts.load_paired_items(path), shortcuts.file_sha256(path)
    try:
        thresholds = doubt.thresholds_of(json.loads((args.data / MANIFEST).read_text()))
        units = doubt.units_of(items)
        confidence = doubt.unit_confidence(args.base, items)
        regions = doubt.assign_regions(units, confidence, thresholds)
        runs = {BASE: args.base, **{name: Path(run) for name, run in args.model}}
        outcomes = {
            name: doubt.unit_outcomes(load_run(run, items, sha, base=name == BASE), units)
            for name, run in runs.items()
        }
    except ValueError as error:
        raise SystemExit(str(error)) from error
    cells = doubt.evaluate(outcomes, units, regions, [tuple(p) for p in args.compare], args.n_boot)
    payload = {
        "rule": RULE,
        "items": str(path),
        "items_sha256": sha,
        "n_boot": args.n_boot,
        "runs": {name: str(run) for name, run in runs.items()},
        "thresholds": {d: None if t == float("inf") else t for d, t in thresholds.items()},
        "regions": doubt.region_counts(units, regions),
        "cells": cells,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.json").write_text(json.dumps(payload, indent=2) + "\n")
    (args.out / "report.md").write_text("\n".join(report_lines(payload)) + "\n")
    print(f"{args.out / 'report.md'}: {len(cells)} cells, {len(runs)} models")


if __name__ == "__main__":
    main()
