"""Check the candidate scoring on a few items before a long run.

For N items per task, under the neutral and adversarial conditions:
    1. the cached scoring (`score_candidates`) gives the same numbers as a plain forward pass
       of the prompt followed by each candidate, and picks the same best answer;
    2. the last-prompt-token hidden states match those stored by the baseline run, which shows
       the prompt is built exactly as in the reproduction notebook;
    3. the best-scored answer is printed next to the answer the baseline run generated.

In bf16 the same forward pass gives slightly different numbers for a batch of 1 and a batch
of K, so the score gap is printed next to that noise floor (the plain pass with one candidate
at a time against the plain pass with all of them) and only the best answer must agree.
`--dtype float32` runs the bf16 weights in float32, where the noise is gone and the gap must
be below MAX_SCORE_GAP_FP32: this is the test that the cache gives the right numbers.
Exits with an error if a test fails.

Usage:
    python scripts/check_scoring.py --precision bf16 --reference outputs/runs/repro_bf16_greedy_base
    python scripts/check_scoring.py --precision bf16 --dtype float32 \
        --reference outputs/runs/repro_bf16_greedy_base     # about 32 GB of GPU memory
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lwim.data.mcr_bench import ANSWERS, load_audio, load_items
from lwim.inference.runner import best_answer, hidden_agreement
from lwim.model.answer_space import (
    END_OF_TURN,
    candidate_tails,
    candidate_token_ids,
    reshape_scores,
    score_candidates,
    sum_candidate_logprobs,
)
from lwim.model.loader import PRECISIONS, load_model
from lwim.model.prompts import build_inputs

MAX_SCORE_GAP_FP32 = 0.01  # nats
MIN_HIDDEN_COSINE = 0.99


@torch.inference_mode()
def plain_scores(model, inputs, candidates, end_token_id):
    """The same scores without the cache: the full prompt plus each candidate, in one batch."""
    tail, mask = candidate_tails(candidates, end_token_id)
    n_prompt, batch = inputs["input_ids"].shape[1], len(candidates)
    tensors = {
        "input_ids": torch.cat([inputs["input_ids"].repeat(batch, 1), tail], 1),
        "attention_mask": torch.cat([inputs["attention_mask"].repeat(batch, 1), mask], 1),
    }
    for key in ("input_features", "feature_attention_mask"):
        if key in inputs:
            tensors[key] = inputs[key].repeat(batch, *([1] * (inputs[key].dim() - 1)))
    tensors = {key: value.to(model.device) for key, value in tensors.items()}
    states = model.model(**tensors, use_cache=False).last_hidden_state
    states = states[:, n_prompt - 1 : n_prompt - 1 + tail.shape[1]]
    logprobs = torch.log_softmax(model.lm_head(states).float(), -1)
    token_logprobs = logprobs.gather(-1, tail.to(model.device).unsqueeze(-1)).squeeze(-1)
    return sum_candidate_logprobs(token_logprobs, candidates).cpu()


def one_by_one_scores(model, inputs, candidates, end_token_id):
    """`plain_scores` with one candidate per forward pass (batch of 1)."""
    return torch.cat(
        [plain_scores(model, inputs, [ids], end_token_id) for ids in candidates], dim=0
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--precision", required=True, choices=PRECISIONS)
    parser.add_argument("--reference", required=True, help="baseline run of the same precision")
    parser.add_argument("--items", type=int, default=2, help="items per task")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=("bfloat16", "float32"),
        help="float32 casts the bf16 weights up (precision bf16 only)",
    )
    parser.add_argument("--root", default=None, help="MCR-Bench folder (default: $MCR_BENCH_ROOT)")
    args = parser.parse_args()

    reference = Path(args.reference)
    if args.dtype == "float32" and args.precision != "bf16":
        parser.error("--dtype float32 needs --precision bf16")
    model, processor = load_model(args.precision)
    if args.dtype == "float32":
        model = model.to(torch.float32)
    end_token_id = processor.tokenizer.convert_tokens_to_ids(END_OF_TURN)
    items = load_items(args.root)
    worst_gap, worst_noise, worst_cosine, disagreements = 0.0, 0.0, 1.0, 0
    for task in ANSWERS:
        candidates = candidate_token_ids(processor.tokenizer, ANSWERS[task])
        for condition in ("neutral", "adversarial"):
            folder = reference / task / condition
            generated = {}
            for line in (folder / "records.jsonl").read_text().splitlines():
                record = json.loads(line)
                generated[record["item_id"]] = record["generated_text"]
            stored = np.load(folder / "hidden.npy", mmap_mode="r")
            for item in items[items["task"] == task].head(args.items).itertuples():
                _, inputs, _ = build_inputs(
                    processor, getattr(item, condition), load_audio(item.audio_path)
                )
                cached, hidden = score_candidates(
                    model, inputs, candidates, end_token_id, return_hidden=True
                )
                plain = plain_scores(model, inputs, candidates, end_token_id)
                single = one_by_one_scores(model, inputs, candidates, end_token_id)
                gap = float((cached - plain).abs().max())
                noise = float((single - plain).abs().max())
                cosine = hidden_agreement(hidden.numpy(), stored[item.index])[1]
                n_answers = len(ANSWERS[task])
                best = best_answer(reshape_scores(cached, n_answers).numpy(), ANSWERS[task])
                best_plain = best_answer(reshape_scores(plain, n_answers).numpy(), ANSWERS[task])
                disagreements += best != best_plain
                worst_gap, worst_noise = max(worst_gap, gap), max(worst_noise, noise)
                worst_cosine = min(worst_cosine, cosine)
                print(
                    f"{item.item_id} {condition:11s} gap {gap:.4f} (noise floor {noise:.4f}) | "
                    f"hidden cosine min {cosine:.4f} | best cached {best!r} plain {best_plain!r} | "
                    f"generated {generated[item.item_id][:40]!r}"
                )
    if torch.cuda.is_available():
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    print(
        f"dtype {args.dtype} | worst score gap {worst_gap:.4f}, worst noise floor "
        f"{worst_noise:.4f} | best-answer disagreements {disagreements} | worst hidden cosine "
        f"{worst_cosine:.4f} (limit {MIN_HIDDEN_COSINE})"
    )
    failed = disagreements > 0 or worst_cosine < MIN_HIDDEN_COSINE
    if args.dtype == "float32":
        print(f"float32 score gap limit {MAX_SCORE_GAP_FP32}")
        failed = failed or worst_gap > MAX_SCORE_GAP_FP32
    if failed:
        raise SystemExit("CHECK FAILED")
    print("CHECK PASSED")


if __name__ == "__main__":
    main()
