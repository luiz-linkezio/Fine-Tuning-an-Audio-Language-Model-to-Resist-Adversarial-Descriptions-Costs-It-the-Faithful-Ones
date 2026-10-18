"""Run one inference round of the method (R1 scores, R3, R4) into `outputs/runs/<round>_<precision>/`.

See `lwim.inference.runner` for what each round computes. The run resumes by itself: calls
already on disk are skipped, so an interrupted or preempted job is resubmitted as is.

Usage:
    python scripts/run_inference.py --round R1 --precision bf16 \
        --reference outputs/runs/repro_bf16_greedy_base
    python scripts/run_inference.py --round R3 --precision bf16
    python scripts/run_inference.py --round R4 --precision bf16 --splits splits/mcr_bench.json
    # smoke test on the local 12 GB GPU: 5 items per task, outputs in R1_4bit-audio-bf16_n5/
    python scripts/run_inference.py --round R1 --precision 4bit-audio-bf16 --limit 5 \
        --reference outputs/runs/repro_4bit-audio-bf16_greedy_base
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import torch

from lwim.data.audio_swap import swap_pairs
from lwim.data.mcr_bench import load_items
from lwim.data.splits import load_splits
from lwim.inference.runner import (
    ROUNDS,
    describe_candidates,
    round_jobs,
    run_environment,
    run_round,
    run_settings,
)
from lwim.inference.storage import check_manifest
from lwim.model.loader import MODEL_ID, PRECISIONS, REVISION, load_model

REPO_ROOT = Path(__file__).resolve().parents[1]
SWAP_SEED = 0


def git_commit():
    """The commit of the repository, or None outside a git clone (the cluster copy)."""
    try:
        result = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--round", required=True, choices=sorted(ROUNDS))
    parser.add_argument("--precision", required=True, choices=PRECISIONS)
    parser.add_argument(
        "--limit", type=int, default=None, help="first N items of each task (smoke test)"
    )
    parser.add_argument("--root", default=None, help="MCR-Bench folder (default: $MCR_BENCH_ROOT)")
    parser.add_argument(
        "--splits", default=str(REPO_ROOT / "splits" / "mcr_bench.json"), help="split file, R4 only"
    )
    parser.add_argument(
        "--reference", default=None, help="R1 only: baseline run whose hidden states must match"
    )
    parser.add_argument("--out", default=str(REPO_ROOT / "outputs" / "runs"))
    return parser.parse_args()


def check_reference(reference_dir, precision):
    """The baseline run must cover all items (rows = JSON index) and use the same precision."""
    manifest = json.loads((reference_dir / "manifest.json").read_text())
    if manifest["settings"]["limit"] is not None:
        raise SystemExit(
            f"{reference_dir} is a subset run; the hidden states can not be matched by row"
        )
    if manifest["settings"]["precision"] != precision:
        raise SystemExit(
            f"{reference_dir} was run in {manifest['settings']['precision']}, not {precision}"
        )


def main():
    args = parse_args()
    items = load_items(args.root)
    if args.limit is not None:
        items = items.groupby("task", sort=False).head(args.limit).reset_index(drop=True)

    extra = {}
    swaps = None
    if args.round == "R4":
        split_path = Path(args.splits)
        swaps = swap_pairs(items, load_splits(split_path), seed=SWAP_SEED)
        extra = {
            "splits_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
            "swap_seed": SWAP_SEED,
        }
    reference_dir = None
    if args.reference is not None:
        if args.round != "R1":
            raise SystemExit("--reference only applies to R1")
        reference_dir = Path(args.reference)
        check_reference(reference_dir, args.precision)
        extra["reference_run"] = reference_dir.name

    jobs = round_jobs(args.round, items, swaps)
    run_name = f"{args.round}_{args.precision}" + (f"_n{args.limit}" if args.limit else "")
    run_dir = Path(args.out) / run_name

    model, processor = load_model(args.precision, "cuda" if torch.cuda.is_available() else "cpu")
    settings = run_settings(args.round, args.precision, MODEL_ID, REVISION, args.limit, extra)
    item_ids = {task: list(calls["item_id"]) for (task, _), calls in jobs.items()}
    environment = run_environment(model, git_commit())
    environment["candidates"] = {
        task: describe_candidates(processor.tokenizer, task) for task in item_ids
    }
    check_manifest(run_dir, settings, item_ids, environment)
    if args.round == "R4":
        swaps.to_csv(run_dir / "swaps.csv", index=False)

    print(
        f"{run_name}: {sum(len(calls) for calls in jobs.values())} calls in {len(jobs)} task/condition pairs"
    )
    made = run_round(args.round, model, processor, jobs, run_dir, reference_dir)
    print(f"{run_name}: {made} calls made, outputs in {run_dir}")


if __name__ == "__main__":
    main()
