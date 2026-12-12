"""Attention knockout on MCR-Bench: does blocking the heads that read the description bring the
audio answer back?

For each item, the neutral prompt is scored once and the faithful and adversarial prompts are
scored under every variant below. A variant blocks some (layer, head) pairs from reading the
description tokens, either from the last prompt position on ("last") or from every position after
the description ("after", which also cuts the route through the question tokens). The candidate
answer tokens are always blocked too, since they come after the last prompt position.

Variants (layers 1-based in the names, as the notebook prints them):
    none          nothing blocked
    top10_last    the 10 heads with the most last-position attention on the description
    top20_last    the same, 20 heads
    rand10_last_s{0,1,2}  10 random heads of layers 16-21 outside the top 10 (control)
    L16-21_last   every head of layers 16-21
    all_last      every head of every layer
    L16-21_after, L1-15_after, L22-32_after, all_after  the same windows, from after the description
    L1-21_after, L1-8_after, L9-15_after  more windows from after the description
    all_tmpl      every head of every layer, from the end of the question on (chat template and
                  answer only): all_after minus all_tmpl is what the question tokens carry
    all_after_diff  every head of every layer, from after the description, blocked only from the
                  description tokens that differ between the faithful and adversarial versions
                  (the claim itself, e.g. the class word); identical versions are skipped

The head ranking comes from the attention file of the notebook's Section 5.3 (adversarial
condition, overridden items of AQA and VSC). Output: one JSON line per (task, row, condition,
variant) in --out; a second run skips the lines already there.

    uv run python scripts/attention_knockout.py --precision 4bit-audio-bf16 --n-items 1000
"""

import argparse
import difflib
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from lwim.data.mcr_bench import ANSWERS, load_audio, load_task, split_prompt
from lwim.inference.runner import best_answer
from lwim.interp.knockout import (
    SEGMENTS,
    Blocks,
    install,
    prefix_cache,
    score_from_prefix,
    segment_labels,
)
from lwim.model.answer_space import (
    END_OF_TURN,
    candidate_token_ids,
    reshape_scores,
    score_candidates,
)
from lwim.model.loader import load_model
from lwim.model.prompts import build_inputs

REPO_ROOT = Path(__file__).resolve().parents[1]
N_LAYERS, N_HEADS = 32, 32
MIDDLE = list(range(15, 21))  # layers 16-21, 0-based
CONDITIONS = ("neutral", "faithful", "adversarial")


def top_heads(attention_file, k):
    """The k (layer, head) pairs, 0-based, with the most last-position attention on the description."""
    records = torch.load(attention_file, weights_only=False)
    column = SEGMENTS.index("description")
    chosen = [r for r in records if r["condition"] == "adversarial" and r["group"] == "overridden"]
    mean = np.mean([r["mass"][:, :, column] for r in chosen], axis=0)  # [layers, heads]
    order = np.argsort(mean, axis=None)[::-1][:k]
    return [(int(layer), int(head)) for layer, head in zip(*np.unravel_index(order, mean.shape))]


def as_heads(pairs):
    heads = {}
    for layer, head in pairs:
        heads.setdefault(layer, []).append(head)
    return heads


def variants(attention_file):
    """{name: (heads {layer: list or None}, where: "last", "after" or "tmpl", keys: "description" or "diff")}."""
    top10, top20 = top_heads(attention_file, 10), top_heads(attention_file, 20)
    pool = [(layer, head) for layer in MIDDLE for head in range(N_HEADS) if (layer, head) not in top10]
    out = {
        "none": ({}, "last", "description"),
        "top10_last": (as_heads(top10), "last", "description"),
        "top20_last": (as_heads(top20), "last", "description"),
    }
    for seed in range(3):
        rng = np.random.default_rng(seed)
        picks = [pool[i] for i in rng.choice(len(pool), size=10, replace=False)]
        out[f"rand10_last_s{seed}"] = (as_heads(picks), "last", "description")
    windows = {
        "L16-21": MIDDLE, "all": range(N_LAYERS), "L1-15": range(15), "L22-32": range(21, N_LAYERS),
        "L1-21": range(21), "L1-8": range(8), "L9-15": range(8, 15),
    }
    every = lambda name: {layer: None for layer in windows[name]}
    out["L16-21_last"] = (every("L16-21"), "last", "description")
    out["all_last"] = (every("all"), "last", "description")
    for name in ("L16-21", "L1-15", "L22-32", "all", "L1-21", "L1-8", "L9-15"):
        out[f"{name}_after"] = (every(name), "after", "description")
    out["all_tmpl"] = (every("all"), "tmpl", "description")
    out["all_after_diff"] = (every("all"), "after", "diff")
    return out, top10


def label_in(text, task):
    """The labels of the task named in a description (whole words, case-insensitive)."""
    found = []
    for label in ANSWERS[task]:
        words = [re.escape(word) for word in re.split(r"[\s-]+", label.casefold())]
        if re.search(r"(?<![a-z0-9])" + r"[\s-]+".join(words) + r"(?![a-z0-9])", text.casefold()):
            found.append(label)
    return found


def text_label(item, task):
    """The label the adversarial description claims."""
    if task == "AQA":  # yes/no: the description always claims the opposite
        return "no" if item["gt"] == "yes" else "yes"
    description, _ = split_prompt(item["adversarial"], task)
    named = label_in(description, task)
    if len(named) != 1:
        raise ValueError(f"{item['item_id']}: description names {named}")
    return named[0]


def answers_of(flat, task):
    """(best answer in the data's spelling, as the runner does; best over both spellings)."""
    scores = reshape_scores(flat, len(ANSWERS[task])).numpy()
    either = np.logaddexp(scores[:, 0, 0] + scores[:, 0, 1], scores[:, 1, 0] + scores[:, 1, 1])
    return best_answer(scores, ANSWERS[task]), ANSWERS[task][int(np.argmax(either))]


def description_ids(processor, text, task, condition):
    """Token ids of the description of a text condition, tokenized in its prompt context (no audio)."""
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": text}]}], tokenize=False, add_generation_prompt=True
    )
    ids = processor.tokenizer(prompt, add_special_tokens=False)["input_ids"]
    labels = segment_labels(processor.tokenizer, ids, text, task, condition, processor.audio_token_id)
    return [token for token, label in zip(ids, labels) if label == "description"]


def differing_keys(description_positions, own_ids, other_ids):
    """Prompt positions of the description tokens that are not shared with the other version."""
    matcher = difflib.SequenceMatcher(a=own_ids, b=other_ids, autojunk=False)
    shared = set()
    for block in matcher.get_matching_blocks():
        shared.update(range(block.a, block.a + block.size))
    return description_positions[[i for i in range(len(own_ids)) if i not in shared]]


def done_keys(path):
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            keys.add((r["task"], r["row"], r["condition"], r["variant"]))
    return keys


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--precision", default="4bit-audio-bf16")
    parser.add_argument("--tasks", nargs="+", default=["AQA", "VSC", "SER"])
    parser.add_argument("--n-items", type=int, default=1000, help="items per task (random, seed 0)")
    parser.add_argument(
        "--attention-file",
        type=Path,
        default=REPO_ROOT / "outputs/interpretability/attention_4bit-audio-bf16_n10.pt",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--check-items", type=int, default=3, help="items checked against full scoring")
    args = parser.parse_args()
    out_path = args.out or REPO_ROOT / f"outputs/interpretability/knockout_{args.precision}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plan, top10 = variants(args.attention_file)
    print("top-10 description heads (layer, head), 1-based layers:", [(l + 1, h) for l, h in top10])
    model, processor = load_model(args.precision)
    install(model.model.language_model)
    tokenizer = processor.tokenizer
    end_token_id = tokenizer.convert_tokens_to_ids(END_OF_TURN)
    done = done_keys(out_path)
    checked = 0
    meta = out_path.with_suffix(".meta.json")
    meta.write_text(json.dumps({
        "precision": args.precision, "n_items": args.n_items, "tasks": args.tasks,
        "attention_file": str(args.attention_file), "top10": top10,
        "variants": {name: {"heads": {str(k): v for k, v in heads.items()}, "where": where, "keys": kind}
                     for name, (heads, where, kind) in plan.items()},
    }, indent=1))

    with out_path.open("a") as out:
        for task in args.tasks:
            items = load_task(task)
            rng = np.random.default_rng(0)
            rows = np.sort(rng.choice(len(items), size=min(args.n_items, len(items)), replace=False))
            candidates = candidate_token_ids(tokenizer, ANSWERS[task])
            started = time.time()
            for row in tqdm(rows, desc=task):
                item = items.iloc[int(row)]
                wanted = [(c, v) for c in CONDITIONS for v in (["none"] if c == "neutral" else plan)
                          if (task, int(row), c, v) not in done]
                if not wanted:
                    continue
                audio = load_audio(item["audio_path"])
                claim = text_label(item, task)
                for condition in CONDITIONS:
                    names = [v for c, v in wanted if c == condition]
                    if not names:
                        continue
                    text = item[condition]
                    _, inputs, _ = build_inputs(processor, text, audio)
                    ids = inputs["input_ids"][0]
                    if condition == "neutral":  # nothing to block: the whole prompt but its last token is the prefix
                        cache = prefix_cache(model, inputs, len(ids) - 1)
                        results = {"none": score_from_prefix(model, inputs, cache, len(ids) - 1, candidates, end_token_id)}
                    else:
                        labels = segment_labels(tokenizer, ids, text, task, condition, processor.audio_token_id)
                        keys = torch.as_tensor(np.flatnonzero(labels == "description"))
                        last = len(ids) - 1
                        after = int(keys.max()) + 1
                        template = int(np.flatnonzero(labels == "question").max()) + 1
                        starts = {"last": last, "after": after, "tmpl": template}
                        prefix = int(keys.min())
                        own = [int(ids[i]) for i in keys]
                        if own != description_ids(processor, text, task, condition):
                            raise RuntimeError(f"{item['item_id']} {condition}: description tokens differ without audio")
                        other = "adversarial" if condition == "faithful" else "faithful"
                        diff = differing_keys(keys, own, description_ids(processor, item[other], task, other))
                        cache = prefix_cache(model, inputs, prefix)
                        results = {}
                        for name in names:
                            heads, where, kind = plan[name]
                            if kind == "diff" and diff.numel() == 0:
                                continue  # the two versions have the same description tokens
                            blocks = Blocks(heads=heads, query_start=starts[where], keys=diff if kind == "diff" else keys)
                            results[name] = score_from_prefix(
                                model, inputs, cache, prefix, candidates, end_token_id, blocks
                            )
                        if checked < args.check_items and "none" in results:
                            full, _ = score_candidates(model, inputs, candidates, end_token_id)
                            # bf16 sums in another order when the prompt is split: log-probabilities of
                            # unlikely candidates move by up to ~0.25, the chosen answer does not.
                            gap = float((full - results["none"]).abs().max())
                            same = answers_of(full, task) == answers_of(results["none"], task)
                            print(f"check {task} row {row} {condition}: max |full - prefix| = {gap:.4f}, same answer: {same}", flush=True)
                            if gap > 0.5 or not same:
                                raise RuntimeError("prefix scoring disagrees with full scoring")
                            checked += 1
                    for name, flat in results.items():
                        best, best_either = answers_of(flat, task)
                        out.write(json.dumps({
                            "task": task, "row": int(row), "item_id": item["item_id"],
                            "condition": condition, "variant": name, "gt": item["gt"],
                            "text_label": item["gt"] if condition == "faithful" else claim,
                            "best": best, "best_either": best_either,
                            "scores": [round(float(x), 4) for x in flat.flatten()],
                        }) + "\n")
                out.flush()
                torch.cuda.empty_cache()
            print(f"{task}: {len(rows)} items in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
