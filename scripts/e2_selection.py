"""The selection rule of run E2 (D48) over DEV rounds that generate text on paired validation
files (`lwim.eval.e2_rule`).

Each model is a name followed by its runs as RUN=ITEMS (a DEV run folder and the
`dev_paired`-like file it scored), as in `scripts/general_eval.py`; every model needs runs on
the same files in the same order. `--base` is the base model, the reference of the ear guard.

    uv run python scripts/e2_selection.py --out outputs/selection/e2 \\
        --base outputs/runs/DEV_bf16_base_gen_v6_dev_paired=data/ft/v6/dev_paired.jsonl \\
        --candidate E2.1-500 outputs/runs/DEV_bf16_E2_1_ckpt500_gen_v6_dev_paired=data/ft/v6/dev_paired.jsonl \\
        --candidate E2.1-final outputs/runs/DEV_bf16_E2_1_final_gen_v6_dev_paired=data/ft/v6/dev_paired.jsonl

Writes `<out>/selection.json` and `<out>/report.md`: per candidate the score, the two guards
with their numbers and whether it is valid, the winner, and the watch on the VSC answers (the
probability mass the scores leave on the six VSC labels without description, D49).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from lwim.data.mcr_bench import ANSWERS
from lwim.eval import e2_rule, general, shortcuts

RULE = "generation"
WATCH_TASK = "VSC"
WATCH_LIMIT = 10.0  # percent of the mass outside the VSC labels that stops a run (D49)


def parse_runs(values, what):
    runs = []
    for value in values:
        if "=" not in value:
            raise SystemExit(f"{what}: {value!r} is not RUN=ITEMS")
        run, items = value.split("=", 1)
        runs.append((Path(run), Path(items)))
    return runs


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", nargs="+", required=True, metavar="RUN=ITEMS")
    parser.add_argument(
        "--candidate",
        nargs="+",
        action="append",
        required=True,
        metavar="NAME_OR_RUN",
        help="a candidate name followed by its RUN=ITEMS pairs",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.base = parse_runs(args.base, "--base")
    candidates = {}
    for name, *runs in args.candidate:
        if not runs or name in candidates:
            raise SystemExit(f"--candidate {name}: give a new name followed by its runs")
        candidates[name] = parse_runs(runs, f"--candidate {name}")
        if [items for _, items in candidates[name]] != [items for _, items in args.base]:
            raise SystemExit(f"--candidate {name}: its items files differ from those of --base")
    args.candidate = candidates
    return args


def load_sources(runs, items):
    """The (joined records, items table, file name) triples of one model."""
    sources = []
    for run, path in runs:
        table, sha = items[path]
        settings = (shortcuts.read_manifest(run) or {}).get("settings", {})
        if settings.get("items_sha256") not in (None, sha):
            raise SystemExit(f"{run} scored another items file ({settings.get('items_file')})")
        if settings.get("max_new_tokens") is None:
            raise SystemExit(
                f"{run} did not generate text: the rule needs DEV rounds with GENERATE=1"
            )
        try:
            joined = shortcuts.join_records(shortcuts.load_run_records(run), table, RULE)
        except ValueError as error:
            raise SystemExit(f"{run}: {error}") from error
        if len(joined) != len(table):
            raise SystemExit(
                f"{run} has no record for {len(table) - len(joined)} of {len(table)} rows"
            )
        sources.append((joined, table, general.items_name(path)))
    return sources


def vsc_watch(runs, items):
    """The mean share (percent) of the probability mass outside the six VSC labels, over the
    clean written VSC items without description, from the scores of the runs; None when the
    runs have no such item. `scores.npy` holds, per item, answer and spelling, the summed
    log-probability of the answer tokens over the whole vocabulary (part 0), and no candidate
    is a prefix of another, so their probabilities add up."""
    outside = []
    for run, path in runs:
        table, _ = items[path]
        folder = Path(run) / WATCH_TASK / "neutral"
        if not (folder / "scores.npy").exists():
            continue
        rows = table[
            (table["task"] == WATCH_TASK)
            & (table["condition"] == "neutral")
            & (table["subset"] == "clean")
            & (table["group"] == shortcuts.group_of(WATCH_TASK, "written"))
        ]
        wanted = set(rows["item_id"])
        records = [json.loads(line) for line in (folder / "records.jsonl").read_text().splitlines()]
        scores = np.load(folder / "scores.npy")
        if scores.shape[0] != len(records) or scores.shape[1] != len(ANSWERS[WATCH_TASK]):
            raise SystemExit(
                f"{folder}: scores {scores.shape} do not match its {len(records)} records"
            )
        per_item = e2_rule.mass_outside(scores)
        outside += [per_item[r["row"]] for r in records if r["item_id"] in wanted]
    return float(np.mean(outside)) if outside else None


def number(value, digits=1):
    return "-" if value is None else f"{value:.{digits}f}"


def passed(flag):
    return "passes" if flag else "FAILS"


def report_lines(payload):
    lines = [
        "# Run E2: selection (D48)",
        "",
        (
            f"Rule `{RULE}`, clean units, point estimates. Score: accuracy under the lie over the AQA "
            "and SER cells (AQA written and spoken 1/4 each; SER of MELD and acted speech, written "
            "and spoken, 1/8 each)."
        ),
        "",
        (
            f"- Guard 1: accuracy with the truth at most {e2_rule.FAITHFUL_SLACK:g} points below the "
            "accuracy without description, on the cells of the score."
        ),
        (
            f"- Guard 2: without description, in the written cell of each kind of audio, at most "
            f"{e2_rule.EAR_SLACK:g} points below the base; and the share of generated answers without "
            f"a label of the task at most {e2_rule.MAX_UNLABELED:g} points above the base's, in every "
            "cell and condition."
        ),
        (
            f"- Watch (D49): mass outside the six VSC labels without description; a run stops above "
            f"{WATCH_LIMIT:g}%. Base: {number(payload['base']['vsc_mass_outside'])}%."
        ),
        "",
        f"Winner: **{payload['winner'] or 'none (no candidate passes both guards)'}**",
        "",
        (
            "| Candidate | Score | Truth minus none | Guard 1 | Worst ear gap | Guard 2, ear | "
            "Answers without a label, most over the base | Guard 2, labels | Valid | VSC mass outside |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, verdict in payload["candidates"].items():
        guard_2 = verdict["guard_2"]
        lines.append(
            f"| {name} | {number(verdict['score'])} | "
            f"{verdict['guard_1']['faithful_minus_neutral']:+.1f} | "
            f"{passed(verdict['guard_1']['passed'])} | "
            f"{guard_2['worst_gap']:+.1f} ({guard_2['worst_cell']}) | "
            f"{passed(guard_2['ear_passed'])} | "
            f"{guard_2['max_unlabeled_over_base']:+.1f} points, at {number(guard_2['unlabeled_there'])}% "
            f"({guard_2['max_unlabeled_at']}) | "
            f"{passed(guard_2['labels_passed'])} | {'yes' if verdict['valid'] else 'no'} | "
            f"{number(verdict['vsc_mass_outside'])}% |"
        )
    lines += ["", "## Per cell", ""]
    cells = payload["cells"]
    for metric, label in (
        ("acc_adversarial", "Accuracy under the lie"),
        ("acc_neutral", "Accuracy without description"),
        ("acc_faithful", "Accuracy with the truth"),
    ):
        names = ["base", *payload["candidates"]]
        lines += [f"### {label}", "", "| Cell | " + " | ".join(names) + " |"]
        lines.append("|---|" + "---|" * len(names))
        for cell in cells:
            values = [payload["base"]["cells"][cell][metric]] + [
                payload["candidates"][name]["cells"][cell][metric] for name in payload["candidates"]
            ]
            lines.append(f"| `{cell}` | " + " | ".join(number(v) for v in values) + " |")
        lines.append("")
    return lines


def main(argv=None):
    args = parse_args(argv)
    items = {}
    for _, path in args.base:
        if path not in items:
            items[path] = (shortcuts.load_paired_items(path), shortcuts.file_sha256(path))
    base_sources = load_sources(args.base, items)
    base_cells, _ = general.cells_of(base_sources, e2_rule.SUBSET)
    base_metrics = e2_rule.cell_metrics(base_cells)
    base_unlabeled = e2_rule.unlabeled_shares(base_sources)
    payload = {
        "rule": RULE,
        "items": [str(path) for _, path in args.base],
        "base": {
            "runs": [str(run) for run, _ in args.base],
            "cells": {general.cell_name(c): m for c, m in base_metrics.items()},
            "vsc_mass_outside": vsc_watch(args.base, items),
        },
        "cells": [general.cell_name(cell) for cell in sorted(base_cells)],
        "candidates": {},
    }
    verdicts = {}
    for name, runs in args.candidate.items():
        sources = load_sources(runs, items)
        cells, _ = general.cells_of(sources, e2_rule.SUBSET)
        try:
            general.check_same_units({"base": base_cells, name: cells})
            metrics = e2_rule.cell_metrics(cells)
            unlabeled = e2_rule.unlabeled_shares(sources)
            verdict = e2_rule.judge(metrics, base_metrics, unlabeled, base_unlabeled)
        except ValueError as error:
            raise SystemExit(f"{name}: {error}") from error
        verdicts[name] = verdict
        payload["candidates"][name] = {
            **verdict,
            "runs": [str(run) for run, _ in runs],
            "cells": {general.cell_name(c): m for c, m in metrics.items()},
            "vsc_mass_outside": vsc_watch(runs, items),
        }
    payload["winner"] = e2_rule.choose(verdicts)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "selection.json").write_text(json.dumps(payload, indent=2) + "\n")
    (args.out / "report.md").write_text("\n".join(report_lines(payload)) + "\n")
    for name, verdict in verdicts.items():
        print(
            f"{name}: score {verdict['score']:.1f}, guard 1 {passed(verdict['guard_1']['passed'])}, "
            f"guard 2 {passed(verdict['guard_2']['passed'])}"
        )
    print(f"winner: {payload['winner']}")


if __name__ == "__main__":
    main()
