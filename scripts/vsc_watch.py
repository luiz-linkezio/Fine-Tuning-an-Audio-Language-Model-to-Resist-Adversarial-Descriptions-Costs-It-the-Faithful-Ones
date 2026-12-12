"""The watch on the VSC answers during a training run (D49): the probability mass a model
leaves outside the six VSC labels, without description, from score rounds on
`data/ft/v6/dev_vsc_watch.jsonl` (the 150 clean written VSC units of the paired validation,
neutral item only).

    uv run python scripts/run_inference.py --round DEV --precision 4bit-audio-bf16 \\
        --items data/ft/v6/dev_vsc_watch.jsonl --adapter outputs/ft/<run>/checkpoint-<step> \\
        --tag <run>_ckpt<step>_dev_vsc_watch
    uv run python scripts/vsc_watch.py base=outputs/runs/DEV_..._base_dev_vsc_watch \\
        500=outputs/runs/DEV_..._ckpt500_dev_vsc_watch

A run stops when the mean mass outside the labels passes 10%. The base model leaves about 1%;
run E left 12% at step 500 and 51% at step 1000 (bf16). A local round in 4 bits is a proxy
for the bf16 one: compare it with the base model in the same precision.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from lwim.eval.e2_rule import mass_outside

LIMIT = 10.0
TASK = "VSC"


def watch(run):
    """(mean percent of the mass outside the labels, percent of the items with more than half
    of it outside, accuracy by score in percent, items) of one run."""
    folder = Path(run) / TASK / "neutral"
    records = [json.loads(line) for line in (folder / "records.jsonl").read_text().splitlines()]
    outside = mass_outside(np.load(folder / "scores.npy"))
    if len(outside) != len(records):
        raise SystemExit(f"{folder}: {len(records)} records and {len(outside)} score rows")
    right = np.mean([record["best_answer"] == record["gt"] for record in records])
    return (
        float(outside.mean()),
        float((outside > 50).mean() * 100),
        float(right * 100),
        len(records),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+", metavar="NAME=RUN")
    args = parser.parse_args(argv)
    print(
        "| Weights | Mass outside the VSC labels | Items with over half outside | Accuracy by score | Items |"
    )
    print("|---|---|---|---|---|")
    for value in args.runs:
        name, run = value.split("=", 1)
        mean, half, right, n = watch(run)
        flag = " (above the limit)" if mean > LIMIT else ""
        print(f"| {name} | {mean:.1f}%{flag} | {half:.1f}% | {right:.1f} | {n} |")


if __name__ == "__main__":
    main()
