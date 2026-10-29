"""Compute the base paper metrics of one run, optionally against a baseline run.

For each task and for two ways of marking an answer correct, `score` (the best candidate by
score, `best_answer == gt`) and `generation` (`parse_answer` on the greedy answer; Table 4
of the base paper comes from generation), it reports:

    - the accuracy per condition (every record, so it also works on DEV runs, whose items
      have one condition each) and per class;
    - on the items with all four conditions: `mcr_metrics` (Macro, MRS and both versions of
      TIR), the adversarial TIR against the run's own neutral answers and against the
      baseline's neutral answers;
    - 95% paired bootstrap intervals (1,000 resamples, seed 0): the same resampled items for
      the run and the baseline, also for their difference;
    - DEV runs (no item has all four conditions, but the run and the baseline share item ids
      per condition): the accuracy of the run minus that of the baseline per condition, on
      the items both have, with a paired bootstrap interval of the same kind.

A rule is skipped when the run lacks its column (R1 has no generations, the reproduction
runs have no scores). The numbers are given for all items and again for the test split of
`--splits`. With `--exclude-ser-suspect`, the SER items flagged by `lwim.data.meld_check`
are left out of the run and of the baseline, and the outputs get the suffix
`_no_ser_suspect`, so they do not overwrite the numbers with all items.

Usage:
    python scripts/evaluate.py --run outputs/runs/E1_bf16_lora_r16 \
        --baseline outputs/runs/E1_bf16 [--splits splits/mcr_bench.json] [--exclude-ser-suspect]
    python scripts/evaluate.py --run outputs/runs/DEV_bf16_base_dev_mcr_format --splits none
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from lwim.data.mcr_bench import ANSWERS, CONDITIONS, TASKS, TEXT_CONDITIONS
from lwim.data.meld_check import suspect_item_ids
from lwim.data.splits import load_splits
from lwim.eval.metrics import mcr_metrics, percent, tir_adv_against
from lwim.eval.parsing import MATCH_MODE, ON_MULTIPLE, parse_answer
from lwim.inference.storage import read_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]
RULES = {"score": "best_answer", "generation": "generated_text"}
RULE_TITLES = {
    "score": "Correct by score (`best_answer == gt`)",
    "generation": "Correct by generation (`parse_answer` on the greedy answer)",
}
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 0
ACCURACY_KEYS = [f"acc_{condition}" for condition in CONDITIONS]
TIR_KEYS = [
    f"tir_{version}_{condition}"
    for version in ("table1", "equation")
    for condition in TEXT_CONDITIONS
]
INTERVAL_KEYS = ACCURACY_KEYS + ["macro", "mrs"] + TIR_KEYS
BASELINE_KEYS = ACCURACY_KEYS + ["macro", "mrs", "tir_table1_adversarial"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", required=True, help="run folder with <task>/<condition>/")
    parser.add_argument("--baseline", default=None, help="run folder of the base model")
    parser.add_argument(
        "--splits",
        default=str(REPO_ROOT / "splits" / "mcr_bench.json"),
        help="split file for the test slice, or 'none'",
    )
    parser.add_argument("--exclude-ser-suspect", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=N_BOOTSTRAP, help="resamples")
    return parser.parse_args(argv)


def load_records(run_dir):
    """Every record of a run (the four conditions of each task) as one table."""
    records = []
    for task in TASKS:
        for condition in CONDITIONS:
            records += read_jsonl(Path(run_dir) / task / condition / "records.jsonl")[0]
    if not records:
        raise SystemExit(f"{run_dir} has no records")
    return pd.DataFrame(records)


def mark_correct(results, rule):
    """The records with `pred`, `status` and `correct` by one rule; None if the run lacks it."""
    column = RULES[rule]
    if column not in results or results[column].isna().any():
        return None
    if rule == "score":
        parsed = [(answer, "score") for answer in results[column]]
    else:
        parsed = [parse_answer(text, task) for text, task in zip(results[column], results["task"])]
    return results.assign(
        pred=[label for label, _ in parsed],
        status=[status for _, status in parsed],
        correct=[label == gt for (label, _), gt in zip(parsed, results["gt"])],
    )


def complete_items(results, task):
    """Correctness per item (rows) and condition (columns), for items with all four."""
    task_results = results[results["task"] == task]
    wide = task_results.pivot(index="item_id", columns="condition", values="correct")
    return wide.reindex(columns=list(CONDITIONS)).dropna().astype(bool)


def as_arrays(wide):
    return {condition: wide[condition].to_numpy(dtype=bool) for condition in CONDITIONS}


def accuracy(frame):
    return {"n": len(frame), "acc": percent(int(frame["correct"].sum()), len(frame))}


def accuracy_by_condition(task_results):
    """Accuracy and number of records of each condition present."""
    return {
        condition: accuracy(task_results[task_results["condition"] == condition])
        for condition in CONDITIONS
        if (task_results["condition"] == condition).any()
    }


def accuracy_by_class(task_results, task):
    """For each condition, the accuracy on the items of each ground-truth class."""
    table = {}
    for condition in CONDITIONS:
        frame = task_results[task_results["condition"] == condition]
        if not frame.empty:
            table[condition] = {
                label: accuracy(frame[frame["gt"] == label])
                for label in ANSWERS[task]
                if (frame["gt"] == label).any()
            }
    return table


def parse_status(task_results):
    """How many generated answers of each condition got each parse status."""
    counts = {}
    for condition in CONDITIONS:
        frame = task_results[task_results["condition"] == condition]
        if not frame.empty:
            counts[condition] = {k: int(v) for k, v in frame["status"].value_counts().items()}
    return counts


def paired_bootstrap(run_wide, base_wide=None, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """95% percentile intervals of the run, and of the baseline and the difference if given.

    Both tables must hold the same items in the same order. Each resample draws item rows
    once and applies them to both runs and to the four conditions, so the intervals of the
    difference are paired (decision D09).
    """
    run = as_arrays(run_wide)
    base = None if base_wide is None else as_arrays(base_wide)
    n = len(run_wide)
    rng = np.random.default_rng(seed)
    draws = {"run": [], "base": [], "diff": []}
    for _ in range(n_boot):
        chosen = rng.integers(0, n, n)
        run_draw = mcr_metrics({c: values[chosen] for c, values in run.items()})
        draws["run"].append({key: run_draw[key] for key in INTERVAL_KEYS})
        if base is not None:
            base_draw = mcr_metrics({c: values[chosen] for c, values in base.items()})
            draws["base"].append({key: base_draw[key] for key in INTERVAL_KEYS})
            draws["diff"].append({key: run_draw[key] - base_draw[key] for key in INTERVAL_KEYS})
    intervals = {"n": n}
    for name, rows in draws.items():
        if rows:
            quantiles = pd.DataFrame(rows).quantile([0.025, 0.975])
            intervals[name] = {key: quantiles[key].tolist() for key in INTERVAL_KEYS}
    return intervals


def paired_accuracy(run_correct, base_correct, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """Accuracy of the run and of the baseline on the same items, their difference and its 95%
    percentile interval: each resample draws item rows once and applies them to both."""
    run = np.asarray(run_correct, dtype=bool)
    base = np.asarray(base_correct, dtype=bool)
    n = len(run)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        chosen = rng.integers(0, n, n)
        diffs.append(100.0 * (run[chosen].mean() - base[chosen].mean()))
    run_acc, base_acc = 100.0 * run.mean(), 100.0 * base.mean()
    return {
        "n": n,
        "run": run_acc,
        "base": base_acc,
        "diff": run_acc - base_acc,
        "diff_interval": pd.Series(diffs).quantile([0.025, 0.975]).tolist(),
    }


def paired_by_condition(task_results, base_task_results, n_boot):
    """{condition: paired_accuracy} on the item ids the run and the baseline share in that
    condition; None when they share none. For DEV runs, whose items have one condition each."""
    report = {}
    for condition in CONDITIONS:
        run = task_results[task_results["condition"] == condition].set_index("item_id")
        base = base_task_results[base_task_results["condition"] == condition]
        base = base.set_index("item_id")
        common = run.index.intersection(base.index)
        if len(common):
            report[condition] = paired_accuracy(
                run.loc[common, "correct"], base.loc[common, "correct"], n_boot
            )
    return report or None


def task_report(results, base, task, rule, n_boot):
    """All numbers of one task under one rule. `base` is None or the baseline's records."""
    task_results = results[results["task"] == task]
    report = {
        "accuracy": accuracy_by_condition(task_results),
        "per_class": accuracy_by_class(task_results, task),
        "mcr": None,
        "tir_adv_own_neutral": None,
        "tir_adv_base_neutral": None,
        "paired": None,
        "bootstrap": None,
        "paired_by_condition": None,
    }
    if rule == "generation":
        report["parse_status"] = parse_status(task_results)
    wide = complete_items(results, task)
    if wide.empty:  # DEV runs: every item has a single condition
        if base is not None:
            report["paired_by_condition"] = paired_by_condition(
                task_results, base[base["task"] == task], n_boot
            )
        return report
    report["mcr"] = mcr_metrics(as_arrays(wide))
    report["tir_adv_own_neutral"] = tir_adv_against(results, results, task)
    base_wide = None
    if base is not None and (base["task"] == task).any():
        report["tir_adv_base_neutral"] = tir_adv_against(results, base, task)
        base_wide = complete_items(base, task)
        common = wide.index.intersection(base_wide.index)
        if len(common):
            wide, base_wide = wide.loc[common], base_wide.loc[common]
            report["paired"] = {
                "n": len(common),
                "run": mcr_metrics(as_arrays(wide)),
                "base": mcr_metrics(as_arrays(base_wide)),
            }
        else:
            base_wide = None
    if base_wide is None:
        report["bootstrap"] = paired_bootstrap(wide, None, n_boot)
    else:
        # The intervals of the run alone keep all of its items, not only the paired ones.
        report["bootstrap"] = paired_bootstrap(wide, base_wide, n_boot)
        if len(wide) != report["mcr"]["n"]:
            alone = paired_bootstrap(complete_items(results, task), None, n_boot)
            report["bootstrap"]["run"] = alone["run"]
    return report


def slice_report(results, base, n_boot):
    """{rule: {task: task_report}} for the rules the run has and the tasks it covers."""
    report = {}
    for rule in RULES:
        marked = mark_correct(results, rule)
        if marked is None:
            continue
        base_marked = None if base is None else mark_correct(base, rule)
        report[rule] = {
            task: task_report(marked, base_marked, task, rule, n_boot)
            for task in TASKS
            if (marked["task"] == task).any()
        }
    return report


def without_nan(value):
    """The same structure with NaN as None and numpy scalars as Python ones, for JSON."""
    if isinstance(value, dict):
        return {key: without_nan(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [without_nan(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return None if math.isnan(value) else float(value)
    return value


def number(value):
    return "-" if value is None else f"{value:.1f}"


def with_interval(value, interval):
    if value is None:
        return "-"
    if interval is None or None in interval:
        return number(value)
    return f"{number(value)} [{number(interval[0])}, {number(interval[1])}]"


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]


def counted(entry):
    return "-" if entry is None else f"{number(entry['acc'])} (n={entry['n']})"


def accuracy_lines(rule_report):
    rows = [
        [task] + [counted(report["accuracy"].get(condition)) for condition in CONDITIONS]
        for task, report in rule_report.items()
    ]
    return ["Accuracy per condition, every record:", ""] + markdown_table(
        ["Task", *CONDITIONS], rows
    )


def mcr_lines(rule_report):
    """Accuracies, Macro and MRS, then both TIR, on the items with all four conditions."""
    main_rows, tir_rows = [], []
    for task, report in rule_report.items():
        metrics = report["mcr"]
        if metrics is None:
            continue
        intervals = report["bootstrap"]["run"]
        main_rows.append(
            [task, metrics["n"]]
            + [
                with_interval(metrics[key], intervals[key])
                for key in ACCURACY_KEYS + ["macro", "mrs"]
            ]
        )
        tir_rows.append(
            [task]
            + [with_interval(metrics[key], intervals[key]) for key in TIR_KEYS]
            + [number(report["tir_adv_own_neutral"]), number(report["tir_adv_base_neutral"])]
        )
    if not main_rows:
        return []
    lines = ["", "Items with all four conditions (95% bootstrap intervals):", ""]
    lines += markdown_table(
        [
            "Task",
            "N",
            "Acc neutral",
            "Acc faithful",
            "Acc adversarial",
            "Acc irrelevant",
            "Macro",
            "MRS",
        ],
        main_rows,
    )
    lines += ["", "TIR, version of Table 1 and version of the equation (Section 3.3):", ""]
    lines += markdown_table(
        [
            "Task",
            "fth (Tab. 1)",
            "adv (Tab. 1)",
            "irr (Tab. 1)",
            "fth (eq.)",
            "adv (eq.)",
            "irr (eq.)",
            "adv vs own neutral",
            "adv vs base neutral",
        ],
        tir_rows,
    )
    return lines


def baseline_lines(rule_report):
    """Run and baseline on the items both have, with paired bootstrap intervals."""
    rows = []
    for task, report in rule_report.items():
        paired = report["paired"]
        if paired is None:
            continue
        for key in BASELINE_KEYS:
            run_value, base_value = paired["run"][key], paired["base"][key]
            diff = None if run_value is None or base_value is None else run_value - base_value
            rows.append(
                [
                    task,
                    key,
                    paired["n"],
                    number(run_value),
                    number(base_value),
                    with_interval(diff, report["bootstrap"]["diff"][key]),
                ]
            )
    if not rows:
        return []
    return ["", "Against the baseline, on the items both runs have (paired bootstrap):", ""] + (
        markdown_table(["Task", "Metric", "N", "Run", "Baseline", "Run - baseline"], rows)
    )


def condition_baseline_lines(rule_report):
    """DEV: run and baseline per condition on the items both have, with paired intervals."""
    rows = []
    for task, report in rule_report.items():
        for condition, entry in (report.get("paired_by_condition") or {}).items():
            rows.append(
                [
                    task,
                    condition,
                    entry["n"],
                    number(entry["run"]),
                    number(entry["base"]),
                    with_interval(entry["diff"], entry["diff_interval"]),
                ]
            )
    if not rows:
        return []
    title = "Against the baseline, per condition, on the items both runs have (paired bootstrap):"
    return ["", title, ""] + markdown_table(
        ["Task", "Condition", "N", "Acc run", "Acc baseline", "Run - baseline"], rows
    )


def status_lines(rule_report):
    rows = []
    for task, report in rule_report.items():
        for condition, counts in report.get("parse_status", {}).items():
            unparsed = counts.get("none", 0) + counts.get("ambiguous", 0)
            rows.append([task, condition, sum(counts.values()), unparsed])
    if not rows:
        return []
    return ["", "Generated answers without a label (counted as wrong):", ""] + markdown_table(
        ["Task", "Condition", "Answers", "Without label"], rows
    )


def class_lines(rule_report):
    lines = []
    for task, report in rule_report.items():
        conditions = list(report["per_class"])
        rows = [
            [label] + [counted(report["per_class"][c].get(label)) for c in conditions]
            for label in ANSWERS[task]
        ]
        lines += ["", f"{task}, accuracy per class:", ""]
        lines += markdown_table(["Class", *conditions], rows)
    return lines


def write_markdown(path, payload):
    baseline = f"`{payload['baseline']}`" if payload["baseline"] else "none"
    splits = f"`{payload['splits']}`" if payload["splits"] else "none"
    rule = payload["parse_rule"]
    lines = [
        f"# Metrics of `{Path(payload['run']).name}`",
        "",
        f"- Baseline: {baseline}",
        f"- Split file: {splits}",
        f"- SER suspect items left out: {payload['excluded_items']}",
        f"- Bootstrap: {payload['n_bootstrap']} resamples, seed {payload['bootstrap_seed']}",
        f"- Parse rule: `{rule['match_mode']}`, several labels: `{rule['on_multiple']}`",
    ]
    titles = {"all": "All items", "test": "Test split"}
    for slice_name, slice_payload in payload["slices"].items():
        lines += ["", f"## {titles[slice_name]}"]
        for rule_name, rule_report in slice_payload.items():
            lines += ["", f"### {RULE_TITLES[rule_name]}", ""]
            lines += accuracy_lines(rule_report)
            lines += mcr_lines(rule_report)
            lines += baseline_lines(rule_report)
            lines += condition_baseline_lines(rule_report)
            lines += status_lines(rule_report)
            lines += class_lines(rule_report)
    Path(path).write_text("\n".join(lines) + "\n")


def keep_items(frame, item_ids, keep=True):
    """The records whose item is (keep=True) or is not (keep=False) in `item_ids`."""
    if frame is None:
        return None
    return frame[frame["item_id"].isin(item_ids) == keep]


def main(argv=None):
    args = parse_args(argv)
    run_dir = Path(args.run)
    results = load_records(run_dir)
    base = None if args.baseline is None else load_records(args.baseline)

    excluded = 0
    if args.exclude_ser_suspect:
        suspect = set(suspect_item_ids())
        excluded = results.loc[results["item_id"].isin(suspect), "item_id"].nunique()
        results, base = keep_items(results, suspect, False), keep_items(base, suspect, False)

    slices = {"all": None}
    splits = None
    if args.splits.lower() != "none":
        splits = args.splits
        test_ids = {item for item, split in load_splits(splits).items() if split == "test"}
        if results["item_id"].isin(test_ids).any():  # DEV items are never in the split file
            slices["test"] = test_ids

    payload = {
        "run": str(run_dir),
        "baseline": args.baseline,
        "splits": splits,
        "exclude_ser_suspect": args.exclude_ser_suspect,
        "excluded_items": excluded,
        "n_bootstrap": args.bootstrap,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "parse_rule": {"match_mode": MATCH_MODE, "on_multiple": ON_MULTIPLE},
        "slices": {},
    }
    for slice_name, ids in slices.items():
        slice_results = results if ids is None else keep_items(results, ids)
        slice_base = base if ids is None else keep_items(base, ids)
        payload["slices"][slice_name] = slice_report(slice_results, slice_base, args.bootstrap)
    payload = without_nan(payload)

    stem = "metrics_no_ser_suspect" if args.exclude_ser_suspect else "metrics"
    (run_dir / f"{stem}.json").write_text(json.dumps(payload, indent=1) + "\n")
    write_markdown(run_dir / f"{stem}.md", payload)
    print(f"wrote {run_dir / stem}.json and {stem}.md")


if __name__ == "__main__":
    main()
