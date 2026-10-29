"""Check a full fine-tuned checkpoint against the pinned base model before trusting it.

The gate of `cluster/apuana/smoke_full_ft.sbatch` (train_ft.py --mode full with lr 0 for two
steps): what the full path writes must be the base model itself, under the same names.

    keys       the tensor names in <checkpoint>/*.safetensors are exactly those of the base
               model's safetensors index, with the same shapes and dtypes;
    identical  (--expect-identical) every tensor is bit-exact equal to the base one. With lr 0
               the bf16 -> fp32 -> bf16 round trip of the trainable weights is exact, so any
               difference is a bug of the path (or a non-finite gradient: 0 * nan is nan).
               Tensors are compared one at a time, read with safe_open, so the two models are
               never in RAM together;
    behaviour  (--items) the candidate scores of the first --n items of a DEV file (our
               dev_*.jsonl, any conditions), from the base model and then from the checkpoint,
               both with `load_model("bf16", device)`: the largest absolute difference of the
               scores and how often the best answer agrees. With --expect-identical the
               difference must be at most SCORE_TOLERANCE and every best answer the same;
               without it, both are only reported.

Writes the report as JSON (--report), prints one summary line and exits with 1 when a check
fails, 0 otherwise. The base weights of the key and identity checks come from the local Hugging
Face cache (offline), or from --base-dir, a folder with the base model's safetensors (tests, or
a copy of the base model); the behaviour check loads the pinned base with `load_model`.

Usage:
    python scripts/verify_full_checkpoint.py --checkpoint outputs/ft/full_smoke/final \
        --items data/ft/v2/dev_mcr_format.jsonl --n 20 --expect-identical \
        --report outputs/ft/full_smoke/verify.json
"""

import argparse
import contextlib
import gc
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open

from lwim.data.mcr_bench import ANSWERS, load_audio
from lwim.inference.runner import best_answer, load_items_jsonl
from lwim.model.answer_space import (
    END_OF_TURN,
    candidate_token_ids,
    reshape_scores,
    score_candidates,
)
from lwim.model.loader import MODEL_ID, REVISION, load_model
from lwim.model.prompts import build_inputs

INDEX = "model.safetensors.index.json"
SCORE_TOLERANCE = 1e-3


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--checkpoint", required=True, type=Path, help="folder of train_ft.py's final/"
    )
    parser.add_argument("--items", type=Path, help="DEV jsonl for the behaviour check")
    parser.add_argument("--n", type=int, default=20, help="first N items of --items")
    parser.add_argument("--expect-identical", action="store_true", help="the run used lr 0")
    parser.add_argument("--report", type=Path, help="JSON report")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--base-dir",
        type=Path,
        help="base safetensors for the key and identity checks (default: the pinned revision in "
        "the HF cache); the behaviour check always loads the pinned base with load_model",
    )
    args = parser.parse_args(argv)
    if args.n < 1:
        parser.error("--n must be at least 1")
    return args


def pinned_base_dir():
    """The snapshot folder of the pinned revision in the local HF cache (no network)."""
    from huggingface_hub import hf_hub_download

    index = Path(hf_hub_download(MODEL_ID, INDEX, revision=REVISION, local_files_only=True))
    for shard in sorted(set(json.loads(index.read_text())["weight_map"].values())):
        hf_hub_download(MODEL_ID, shard, revision=REVISION, local_files_only=True)
    return index.parent


def tensor_files(folder):
    """{tensor name: safetensors file} of a folder; raises on a name found in two files."""
    files = {}
    for path in sorted(Path(folder).glob("*.safetensors")):
        with safe_open(path, "pt") as handle:
            names = handle.keys()
        for name in names:
            if name in files:
                raise ValueError(f"{name} is in both {files[name].name} and {path.name}")
            files[name] = path
    return files


def base_tensor_names(base_dir):
    """The base model's tensor names: those of its index, or of its files when it has none."""
    index = Path(base_dir) / INDEX
    if index.is_file():
        return sorted(json.loads(index.read_text())["weight_map"])
    return sorted(tensor_files(base_dir))


def tensor_meta(files):
    """{name: (shape, dtype)} read from the safetensors headers, without the data."""
    meta = {}
    for path in sorted(set(files.values())):
        with safe_open(path, "pt") as handle:
            for name in list(handle.keys()):
                tensor_slice = handle.get_slice(name)
                meta[name] = (list(tensor_slice.get_shape()), tensor_slice.get_dtype())
    return meta


def check_keys(base_names, base_meta, checkpoint_files):
    """Missing and unexpected names, and shape or dtype mismatches of the common ones."""
    checkpoint_meta = tensor_meta(checkpoint_files)
    base_set, checkpoint_set = set(base_names), set(checkpoint_meta)
    shape_mismatch, dtype_mismatch = [], []
    for name in sorted(base_set & checkpoint_set):
        (base_shape, base_dtype), (shape, dtype) = base_meta[name], checkpoint_meta[name]
        if base_shape != shape:
            shape_mismatch.append({"name": name, "base": base_shape, "checkpoint": shape})
        if base_dtype != dtype:
            dtype_mismatch.append({"name": name, "base": base_dtype, "checkpoint": dtype})
    report = {
        "n_base": len(base_set),
        "n_checkpoint": len(checkpoint_set),
        "missing": sorted(base_set - checkpoint_set),
        "unexpected": sorted(checkpoint_set - base_set),
        "shape_mismatch": shape_mismatch,
        "dtype_mismatch": dtype_mismatch,
    }
    report["ok"] = bool(checkpoint_set) and not any(
        report[key] for key in ("missing", "unexpected", "shape_mismatch", "dtype_mismatch")
    )
    return report


def json_number(value):
    """A float JSON can hold: nan and inf become strings."""
    return value if math.isfinite(value) else str(value)


def check_identical(base_files, checkpoint_files):
    """Bit-exact comparison of every common tensor, one pair in memory at a time.

    A tensor with another shape or dtype counts as different without being read.
    """
    different, nonfinite = [], []
    max_abs_diff = 0.0
    names = sorted(set(base_files) & set(checkpoint_files))
    with contextlib.ExitStack() as stack:
        handles = {
            path: stack.enter_context(safe_open(path, "pt"))
            for path in set(base_files.values()) | set(checkpoint_files.values())
        }
        for name in names:
            base_handle = handles[base_files[name]]
            checkpoint_handle = handles[checkpoint_files[name]]
            base_slice, checkpoint_slice = (
                base_handle.get_slice(name),
                checkpoint_handle.get_slice(name),
            )
            if (
                base_slice.get_shape() != checkpoint_slice.get_shape()
                or base_slice.get_dtype() != checkpoint_slice.get_dtype()
            ):
                different.append(name)
                continue
            base = base_handle.get_tensor(name)
            tensor = checkpoint_handle.get_tensor(name)
            if torch.equal(base, tensor):
                continue
            different.append(name)
            if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                nonfinite.append(name)
                max_abs_diff = math.nan
            elif not math.isnan(max_abs_diff):
                diff = (tensor.double() - base.double()).abs().max().item()
                max_abs_diff = max(max_abs_diff, diff)
            del base, tensor
    return {
        "checked": True,
        "ok": not different,
        "n_compared": len(names),
        "n_different": len(different),
        "different": different,
        "nonfinite": nonfinite,
        "max_abs_diff": json_number(max_abs_diff),
    }


def score_items(model, processor, items):
    """Flat candidate scores [n_candidates, 2] and the best answer of every item, in order."""
    tokenizer = processor.tokenizer
    end_token_id = tokenizer.convert_tokens_to_ids(END_OF_TURN)
    results = []
    for row in items.itertuples():
        answers = ANSWERS[row.task]
        candidates = candidate_token_ids(tokenizer, answers)
        _, inputs, _ = build_inputs(processor, row.text, load_audio(row.audio_path))
        flat, _ = score_candidates(model, inputs, candidates, end_token_id)
        best = best_answer(reshape_scores(flat, len(answers)).numpy(), answers)
        results.append((flat, best))
    return results


def load_and_score(load, device, items, checkpoint=None):
    """`score_items` with a model loaded here and released before returning, so the base model
    is gone from the device and from host RAM before the checkpoint is loaded."""
    model, processor = load("bf16", device, checkpoint=checkpoint)
    try:
        return score_items(model, processor, items)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def check_behaviour(checkpoint, items_path, n, device, expect_identical, load):
    """Candidate scores of the base model and of the checkpoint on the first n items."""
    items = load_items_jsonl(items_path).head(n).reset_index(drop=True)
    base = load_and_score(load, device, items)
    tuned = load_and_score(load, device, items, checkpoint=str(checkpoint))

    max_abs_diff, disagreements = 0.0, []
    for row, (base_flat, base_best), (flat, best) in zip(
        items.itertuples(), base, tuned, strict=True
    ):
        diff = (flat.double() - base_flat.double()).abs().max().item()
        max_abs_diff = math.nan if math.isnan(diff) else max(max_abs_diff, diff)
        if best != base_best:
            disagreements.append({"item_id": row.item_id, "base": base_best, "checkpoint": best})
    agreement = 1 - len(disagreements) / len(items)
    report = {
        "checked": True,
        "items": str(items_path),
        "n_items": len(items),
        "conditions": sorted(items["condition"].unique()),
        "tasks": sorted(items["task"].unique()),
        "max_abs_diff": json_number(max_abs_diff),
        "argmax_agreement": agreement,
        "disagreements": disagreements,
        "base_correct": sum(b == gt for (_, b), gt in zip(base, items["gt"], strict=True)),
        "checkpoint_correct": sum(b == gt for (_, b), gt in zip(tuned, items["gt"], strict=True)),
        "tolerance": SCORE_TOLERANCE if expect_identical else None,
    }
    report["ok"] = not expect_identical or (
        not math.isnan(max_abs_diff) and max_abs_diff <= SCORE_TOLERANCE and not disagreements
    )
    return report


def failures_of(report):
    failures = []
    keys = report["keys"]
    if not keys["ok"]:
        if keys["n_checkpoint"] == 0:
            failures.append(f"no safetensors tensors in {report['checkpoint']}")
        failures.append(
            f"keys: {len(keys['missing'])} missing, {len(keys['unexpected'])} unexpected, "
            f"{len(keys['shape_mismatch'])} shape and {len(keys['dtype_mismatch'])} dtype mismatches"
        )
    identical = report["identical"]
    if identical["checked"] and not identical["ok"]:
        failures.append(
            f"identical: {identical['n_different']} of {identical['n_compared']} tensors differ "
            f"(max |diff| {identical['max_abs_diff']}, {len(identical['nonfinite'])} non-finite)"
        )
    behaviour = report["behaviour"]
    if behaviour["checked"] and not behaviour["ok"]:
        failures.append(
            f"behaviour: max |score diff| {behaviour['max_abs_diff']} (tolerance "
            f"{behaviour['tolerance']}), best answer agreement {behaviour['argmax_agreement']:.3f}"
        )
    return failures


def summary_line(report):
    keys, identical, behaviour = report["keys"], report["identical"], report["behaviour"]
    parts = [f"keys {'ok' if keys['ok'] else 'FAIL'} ({keys['n_checkpoint']}/{keys['n_base']})"]
    if identical["checked"]:
        parts.append(
            f"identical {'ok' if identical['ok'] else 'FAIL'} "
            f"({identical['n_different']} of {identical['n_compared']} differ, "
            f"max |diff| {identical['max_abs_diff']})"
        )
    if behaviour["checked"]:
        parts.append(
            f"behaviour {'ok' if behaviour['ok'] else 'FAIL'} ({behaviour['n_items']} items, "
            f"max |score diff| {behaviour['max_abs_diff']}, "
            f"argmax agreement {behaviour['argmax_agreement']:.3f})"
        )
    verdict = "PASS" if report["ok"] else "FAIL"
    return f"verify {report['checkpoint']}: " + " | ".join(parts) + f" => {verdict}"


def main(argv=None, load=load_model):
    """Runs the checks; returns the exit code. `load` replaces `load_model` (tests)."""
    args = parse_args(argv)
    base_dir = args.base_dir if args.base_dir is not None else pinned_base_dir()
    base_files = tensor_files(base_dir)
    base_names = base_tensor_names(base_dir)
    unlisted = sorted(set(base_names) - set(base_files))
    if unlisted:
        raise FileNotFoundError(
            f"{base_dir}: {len(unlisted)} indexed tensors missing, e.g. {unlisted[0]}"
        )
    checkpoint_files = tensor_files(args.checkpoint)

    report = {
        "checkpoint": str(args.checkpoint),
        "base": {"model_id": MODEL_ID, "revision": REVISION, "dir": str(base_dir)},
        "expect_identical": args.expect_identical,
        "keys": check_keys(base_names, tensor_meta(base_files), checkpoint_files),
        "identical": {"checked": False},
        "behaviour": {"checked": False},
    }
    if args.expect_identical:
        report["identical"] = check_identical(base_files, checkpoint_files)
    if args.items is not None:
        report["behaviour"] = check_behaviour(
            args.checkpoint, args.items, args.n, args.device, args.expect_identical, load
        )
    report["failures"] = failures_of(report)
    report["ok"] = not report["failures"]
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(summary_line(report))
    for failure in report["failures"]:
        print(f"  FAIL {failure}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
