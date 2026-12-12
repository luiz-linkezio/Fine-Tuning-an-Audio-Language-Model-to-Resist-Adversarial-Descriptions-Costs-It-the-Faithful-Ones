"""Write the audio-grouped split file `splits/mcr_bench.json` (decision D06).

Usage:
    python scripts/make_splits.py [--root <MCR-Bench folder>] [--seed 0]
"""

import argparse
from collections import Counter
from pathlib import Path

from lwim.data.mcr_bench import load_items
from lwim.data.splits import make_splits, save_splits

REPO_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default=None, help="MCR-Bench folder (default: $MCR_BENCH_ROOT)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(REPO_ROOT / "splits" / "mcr_bench.json"))
    args = parser.parse_args()

    ratios = (0.6, 0.2, 0.2)
    items = load_items(args.root)
    assignment = make_splits(items, ratios=ratios, seed=args.seed)
    save_splits(
        assignment,
        args.out,
        seed=args.seed,
        ratios=list(ratios),
        group_by="audio",
        unsplit_tasks=["VSC"],
    )
    for task, frame in items.groupby("task", sort=False):
        print(task, dict(Counter(frame["item_id"].map(assignment))))
    print("written to", args.out)


if __name__ == "__main__":
    main()
