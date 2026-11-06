"""Derive a training set from a built one (`data/ft/<parent>/`) by filtering and sampling.

The derived folder holds only `train.jsonl` and `manifest.json`; the audio stays in the parent
(see `lwim.ft.derive`), and so does validation. Push both folders to the cluster
(`FT_VERSION=<parent> bash cluster/apuana/push.sh`, then `FT_VERSION=<derived>`).

The two sets of the retraining round 1 (docs/superpowers/specs/2026-11-05-retrain-without-vsc-design.md):

    # arm A: the r16 recipe without VSC (AQA and SER rows identical to v2's)
    uv run python scripts/derive_ft_dataset.py --parent v2 --version v2_novsc --tasks AQA SER
    # replica of the paper's LoRA (Section 6.2): 1,000 conflict items of AQA and SER, MCR format
    uv run python scripts/derive_ft_dataset.py --parent v2 --version v2_paper_replica \
        --tasks AQA SER --conditions adversarial --mcr-format-only --per-task 500 --seed 0
"""

import argparse
from pathlib import Path

from lwim.ft.derive import filter_items, read_records, sample_per_task, write_derived

REPO = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--parent", required=True, help="built set under --root, e.g. v2")
    parser.add_argument("--version", required=True, help="name of the derived set")
    parser.add_argument("--tasks", nargs="+", help="keep these tasks (default: all)")
    parser.add_argument("--conditions", nargs="+", help="keep these conditions (default: all)")
    parser.add_argument("--mcr-format-only", action="store_true", help="keep MCR-format rows only")
    parser.add_argument("--per-task", type=int, help="then draw this many rows of each task")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--root", type=Path, default=REPO / "data" / "ft")
    args = parser.parse_args(argv)

    parent_dir, out_dir = args.root / args.parent, args.root / args.version
    if (out_dir / "train.jsonl").exists():
        parser.error(f"{out_dir}/train.jsonl exists; choose another --version")
    records, items = read_records(parent_dir / "train.jsonl")
    kept = filter_items(items, args.tasks, args.conditions, args.mcr_format_only)
    if args.per_task:
        kept = sample_per_task(kept, args.per_task, args.seed)
    recipe = {
        "tasks": args.tasks,
        "conditions": args.conditions,
        "mcr_format_only": args.mcr_format_only,
        "per_task": args.per_task,
        "seed": args.seed if args.per_task else None,
    }
    manifest = write_derived(parent_dir, out_dir, records, kept, recipe)
    print(f"{out_dir}: {manifest['items']} items")
    for key, n in manifest["task_condition"].items():
        print(f"  {key}: {n}")


if __name__ == "__main__":
    main()
