"""Run one inference round (R1 scores, R3, R4, E1, DEV) into `outputs/runs/<round>_<precision>[_<tag>]/`.

See `lwim.inference.runner` for what each round computes. The run resumes by itself: calls
already on disk are skipped, so an interrupted or preempted job is resubmitted as is.
Without `--tag`, a run with `--limit N` goes to `<round>_<precision>_nN/`.

A fine-tuned model is given by `--adapter` (LoRA folder) or `--checkpoint` (full model
folder); the manifest records its source and the sha256 of its weights. Always give a
`--tag` with them, so that their runs do not land in the folder of the base model.

Usage:
    python scripts/run_inference.py --round R1 --precision bf16 \
        --reference outputs/runs/repro_bf16_greedy_base
    python scripts/run_inference.py --round R3 --precision bf16
    python scripts/run_inference.py --round R4 --precision bf16 --splits splits/mcr_bench.json
    # smoke test on the local 12 GB GPU: 5 items per task, outputs in R1_4bit-audio-bf16_n5/
    python scripts/run_inference.py --round R1 --precision 4bit-audio-bf16 --limit 5 \
        --reference outputs/runs/repro_4bit-audio-bf16_greedy_base
    # fine-tuned models on MCR-Bench, and the base model on one of our validation files
    python scripts/run_inference.py --round E1 --precision bf16 --adapter outputs/ft/<run>/final \
        --tag lora_r16
    python scripts/run_inference.py --round DEV --precision bf16 \
        --items data/ft/v1/dev_mcr_format.jsonl --tag base_dev_mcr_format
    # the same with the greedy answer too (a folder of its own: the settings differ)
    python scripts/run_inference.py --round DEV --precision bf16 --generate \
        --items data/ft/v5_dev/dev_paired.jsonl --tag base_gen_dev_paired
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
from lwim.ft.train_setup import FULL_CHECKPOINT_MARKER, FULL_CHECKPOINT_NAME
from lwim.inference.runner import (
    ROUNDS,
    describe_candidates,
    job_item_ids,
    load_items_jsonl,
    round_jobs,
    run_environment,
    run_round,
    run_settings,
)
from lwim.inference.storage import check_manifest
from lwim.model.loader import (
    MODEL_ID,
    PRECISIONS,
    REVISION,
    file_sha256,
    load_model,
    model_source,
    weights_sha256,
)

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
    parser.add_argument(
        "--items", default=None, help="DEV only: jsonl file of our dataset (data/ft/<version>/)"
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="DEV only: also store the greedy answer (E1 and R4 always do, R1 and R3 never)",
    )
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--adapter", default=None, help="LoRA adapter folder")
    weights.add_argument("--checkpoint", default=None, help="full fine-tuned model folder")
    parser.add_argument("--tag", default=None, help="suffix of the run folder")
    parser.add_argument("--out", default=str(REPO_ROOT / "outputs" / "runs"))
    return parser.parse_args()


def run_folder_name(round_name, precision, tag=None, limit=None):
    """<round>_<precision>_<tag>, or <round>_<precision>_n<limit> without a tag."""
    suffix = tag if tag else (f"n{limit}" if limit else None)
    return f"{round_name}_{precision}" + (f"_{suffix}" if suffix else "")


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


def check_full_checkpoint(folder):
    """Refuses a periodic full-mode checkpoint (`checkpoint-<step>/`) without the marker that
    `FullCheckpointCallback` writes last: its weights may have been cut short."""
    if (
        FULL_CHECKPOINT_NAME.fullmatch(folder.name)
        and not (folder / FULL_CHECKPOINT_MARKER).is_file()
    ):
        raise SystemExit(
            f"{folder} has no {FULL_CHECKPOINT_MARKER}: the checkpoint was not written to the end"
        )


def main():
    args = parse_args()
    spec = ROUNDS[args.round]
    if bool(spec.get("items_file")) != (args.items is not None):
        raise SystemExit("--items is required by DEV and only applies to it")
    if args.generate and args.round != "DEV":
        raise SystemExit("--generate only applies to DEV (E1 and R4 always generate)")
    generate = True if args.generate else None
    extra = {}
    if args.items is not None:
        items_path = Path(args.items)
        items = load_items_jsonl(items_path)
        extra = {"items_file": items_path.name, "items_sha256": file_sha256(items_path)}
    else:
        items = load_items(args.root)
    if args.limit is not None:
        items = items.groupby("task", sort=False).head(args.limit).reset_index(drop=True)

    swaps = None
    if args.round == "R4":
        split_path = Path(args.splits)
        swaps = swap_pairs(items, load_splits(split_path), seed=SWAP_SEED)
        extra.update(
            {
                "splits_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
                "swap_seed": SWAP_SEED,
            }
        )
    reference_dir = None
    if args.reference is not None:
        if args.round != "R1":
            raise SystemExit("--reference only applies to R1")
        reference_dir = Path(args.reference)
        check_reference(reference_dir, args.precision)
        extra["reference_run"] = reference_dir.name

    if args.checkpoint is not None:
        check_full_checkpoint(Path(args.checkpoint))
    extra["model_source"] = model_source(args.adapter, args.checkpoint)
    extra["weights_sha256"] = weights_sha256(args.adapter, args.checkpoint)

    jobs = round_jobs(args.round, items, swaps)
    run_name = run_folder_name(args.round, args.precision, args.tag, args.limit)
    run_dir = Path(args.out) / run_name

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_model(args.precision, device, args.adapter, args.checkpoint)
    settings = run_settings(
        args.round, args.precision, MODEL_ID, REVISION, args.limit, extra, generate=generate
    )
    item_ids = job_item_ids(jobs)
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
    made = run_round(args.round, model, processor, jobs, run_dir, reference_dir, generate=generate)
    print(f"{run_name}: {made} calls made, outputs in {run_dir}")


if __name__ == "__main__":
    main()
