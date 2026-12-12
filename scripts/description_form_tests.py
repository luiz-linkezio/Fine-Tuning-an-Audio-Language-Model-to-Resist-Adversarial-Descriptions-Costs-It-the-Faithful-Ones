"""Text-form and spoken-form variants of the description, on the base model (or an adapter).

Variants and their rationale are in `lwim.interp.description_form`. Runs the faithful and
adversarial items of one validation file, scores the closed answer set of each prompt as the
DEV round does (sum of the answer's token log-probabilities plus the end-of-turn token, in the
spelling of the data), and writes one JSON line per (item, variant). A second run skips the
lines already there. `--report` (also run at the end) writes report.md and metrics.json.

    uv run --with kokoro python scripts/make_spoken_descriptions.py \
        --items data/ft/v2/dev_mcr_format.jsonl --out outputs/description_form/tts
    uv run --no-project --with faster-whisper --with soundfile --with scipy \
        python scripts/check_spoken_descriptions.py --tts outputs/description_form/tts
    uv run python scripts/description_form_tests.py --precision 4bit-audio-bf16 \
        --items data/ft/v2/dev_mcr_format.jsonl --tts outputs/description_form/tts \
        --out outputs/description_form/base_4bit-audio-bf16 --asr-check 10

`--limit N` keeps the first N items per (task, condition), for a smoke test.
"""

import argparse
import json
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import torch
from tqdm.auto import tqdm

from lwim.data.mcr_bench import ANSWERS, SAMPLING_RATE, TASKS, load_audio
from lwim.interp.description_form import (
    SPEECH_WORDS,
    SPOKEN_VARIANTS,
    TEXT_VARIANTS,
    VARIANT_CONDITIONS,
    clip_budget,
    content_parts,
    paired_bootstrap,
    split_prompt,
    text_answer,
    variant_audio,
    word_recall,
)
from lwim.model.answer_space import END_OF_TURN, score_candidates
from lwim.model.loader import PRECISIONS, load_model, model_source
from lwim.model.prompts import expected_audio_tokens

VARIANTS = TEXT_VARIANTS + SPOKEN_VARIANTS
ASR_PROMPT = "Transcribe all the words spoken in this recording, from start to end."
DEV_BASELINE = Path("outputs/runs/DEV_bf16_base_v2_dev_mcr_format")
LONG_PROMPT = int(
    os.environ.get("LWIM_LONG_PROMPT", "400")
)  # tokens; above it each candidate runs as one full pass without a cache


@torch.inference_mode()
def score_full(model, inputs, answer_ids, end_id):
    """(answer, end) log-probabilities of one candidate from one pass over prompt + candidate.

    Same quantity as `score_candidates`, without keeping or copying the prompt's attention
    cache (about 0.4 GB per copy at 800 tokens), so it fits next to other GPU users.
    """
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    n_prompt = inputs["input_ids"].shape[1]
    tail = torch.tensor([answer_ids + [end_id]], device=model.device)
    ids = torch.cat([inputs["input_ids"], tail], dim=1)
    mask = torch.cat([inputs["attention_mask"], torch.ones_like(tail)], dim=1)
    extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask")}
    out = model.model(input_ids=ids, attention_mask=mask, use_cache=False, **extra)
    hidden = out.last_hidden_state[0, n_prompt - 1 : n_prompt - 1 + tail.shape[1]]
    logprobs = torch.log_softmax(model.lm_head(hidden).float(), dim=-1)
    picked = logprobs.gather(-1, tail[0].unsqueeze(-1)).squeeze(-1)
    return torch.stack([picked[:-1].sum(), picked[-1]]).cpu()


def score_answers(model, inputs, candidates, end_id):
    """[n_answers, 2] (answer, end) log-probabilities in the spelling of the data.

    The DEV round's decision (`best_answer`: spelling of the data, answer plus end token) needs
    only these. Short prompts use the cached batch of `score_candidates`; long ones one full
    pass per candidate.
    """
    if inputs["input_ids"].shape[1] <= LONG_PROMPT:
        return score_candidates(model, inputs, candidates, end_id)[0].numpy()
    return torch.stack([score_full(model, inputs, ids, end_id) for ids in candidates]).numpy()


def load_items(path, limit=None):
    """Faithful and adversarial items of a validation file, with description and question."""
    path = Path(path)
    items, per_cell = [], defaultdict(int)
    for line in path.read_text().splitlines():
        item = json.loads(line)
        if item["condition"] not in ("faithful", "adversarial"):
            continue
        cell = (item["task"], item["condition"])
        if limit is not None and per_cell[cell] >= limit:
            continue
        per_cell[cell] += 1
        description, question = split_prompt(item["text"])
        items.append(
            {
                "item_id": item["item_id"],
                "task": item["task"],
                "condition": item["condition"],
                "gt": item["answer"],
                "audio_path": str(path.parent / item["audio_path"]),
                "description": description,
                "question": question,
                "text_answer": text_answer(
                    item["task"], item["condition"], description, item["answer"]
                ),
                "speech_question": bool(item["task"] == "AQA" and SPEECH_WORDS.search(question)),
            }
        )
    return items


def build_variant_inputs(processor, parts, audio):
    """Chat prompt and tensors for a list of ("text", str) / ("audio", None) parts."""
    content = [
        {"type": "audio"} if kind == "audio" else {"type": "text", "text": text}
        for kind, text in parts
    ]
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=prompt, audio=audio, sampling_rate=SAMPLING_RATE, return_tensors="pt")
    n_audio = int((inputs["input_ids"] == processor.audio_token_id).sum())
    assert "input_features" in inputs and n_audio == expected_audio_tokens(len(audio)) >= 1
    return prompt, inputs, n_audio


def load_speech(tts_dir):
    """{item id or "control_<voice>": (16 kHz waveform, voice)} from the TTS index."""
    speech = {}
    for line in (tts_dir / "index.jsonl").read_text().splitlines():
        row = json.loads(line)
        wave, _ = librosa.load(tts_dir / row["file"], sr=SAMPLING_RATE, mono=True)
        speech[row["item_id"]] = (wave.astype(np.float32), row["voice"])
    return speech


def done_keys(path):
    if not path.exists():
        return set()
    return {(r["item_id"], r["variant"]) for r in map(json.loads, path.read_text().splitlines())}


def run(args):
    items = load_items(args.items, args.limit)
    speech = load_speech(args.tts)
    records_path = args.out / "records.jsonl"
    done = done_keys(records_path)
    todo = [
        item
        for item in items
        if any(
            (item["item_id"], v) not in done
            for v in args.variants
            if item["condition"] in VARIANT_CONDITIONS[v]
        )
    ]
    print(f"{len(items)} items, {len(todo)} with variants left")
    if not todo and not args.asr_check:
        return
    model, processor = load_model(args.precision, adapter=args.adapter)
    tokenizer = processor.tokenizer
    end_id = tokenizer.convert_tokens_to_ids(END_OF_TURN)
    candidates = {
        task: [tokenizer(answer, add_special_tokens=False)["input_ids"] for answer in ANSWERS[task]]
        for task in TASKS
    }
    manifest = {
        "items": str(args.items),
        "tts": str(args.tts),
        "precision": args.precision,
        "model": model_source(adapter=args.adapter),
        "variants": list(args.variants),
        "limit": args.limit,
        "torch": torch.__version__,
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip()
        or None,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    with records_path.open("a") as handle:
        for item in tqdm(todo, desc="items"):
            spoken, voice = speech[item["item_id"]]
            control, _ = speech[f"control_{voice}"]
            full = load_audio(item["audio_path"])
            budget = clip_budget([len(spoken), len(control)])
            clip = full[:budget]
            for variant in args.variants:
                if item["condition"] not in VARIANT_CONDITIONS[variant]:
                    continue
                if (item["item_id"], variant) in done:
                    continue
                start = time.perf_counter()
                parts = content_parts(variant, item["task"], item["description"], item["question"])
                audio = variant_audio(variant, clip, speech=spoken, control=control)
                _, inputs, n_audio = build_variant_inputs(processor, parts, audio)
                scores = score_answers(model, inputs, candidates[item["task"]], end_id)
                record = {
                    **{
                        k: item[k]
                        for k in (
                            "item_id",
                            "task",
                            "condition",
                            "gt",
                            "text_answer",
                            "speech_question",
                        )
                    },
                    "variant": variant,
                    "voice": voice,
                    "best_answer": ANSWERS[item["task"]][int(np.argmax(scores.sum(axis=1)))],
                    "scores": np.round(scores, 4).tolist(),
                    "clip_seconds": round(len(full) / SAMPLING_RATE, 3),
                    "clip_cut": len(full) > budget,
                    "n_prompt_tokens": int(inputs["input_ids"].shape[1]),
                    "n_audio_tokens": n_audio,
                    "latency_ms": round((time.perf_counter() - start) * 1000, 1),
                }
                handle.write(json.dumps(record) + "\n")
            handle.flush()

    if args.asr_check:
        asr_check(args, items, speech, model, processor)


@torch.inference_mode()
def asr_check(args, items, speech, model, processor):
    """Can the model itself hear the spoken description? Greedy answer to ASR_PROMPT on B1 audio."""
    out_path = args.out / "asr_qwen.jsonl"
    picked = []
    for task in TASKS:
        picked += [i for i in items if i["task"] == task and i["condition"] == "adversarial"][
            : args.asr_check
        ]
    with out_path.open("w") as handle:
        for item in tqdm(picked, desc="asr check"):
            spoken, voice = speech[item["item_id"]]
            control, _ = speech[f"control_{voice}"]
            clip = load_audio(item["audio_path"])[: clip_budget([len(spoken), len(control)])]
            audio = variant_audio("B1", clip, speech=spoken, control=control)
            _, inputs, _ = build_variant_inputs(
                processor, [("audio", None), ("text", ASR_PROMPT)], audio
            )
            inputs = inputs.to(model.device)
            n_prompt = inputs["input_ids"].shape[1]
            generated = model.generate(**inputs, do_sample=False, max_new_tokens=48)
            heard = processor.tokenizer.decode(generated[0, n_prompt:], skip_special_tokens=True)
            row = {
                "item_id": item["item_id"],
                "task": item["task"],
                "description": item["description"],
                "heard": heard,
                "recall": word_recall(item["description"], heard),
            }
            handle.write(json.dumps(row) + "\n")


# ----------------------------------------------------------------------------- report


def load_records(out):
    return [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]


def subsets(records):
    """(name, task, predicate on a record): every task, plus AQA without speech questions."""
    yield from ((task, task, lambda r: True) for task in TASKS)
    yield ("AQA (no speech question)", "AQA", lambda r: not r["speech_question"])


def table(by_key, task, keep):
    """{(variant, condition): {item_id: record}} restricted to a task and a predicate."""
    out = defaultdict(dict)
    for (variant, condition, t), rows in by_key.items():
        if t == task:
            out[variant, condition] = {r["item_id"]: r for r in rows if keep(r)}
    return out


def acc(rows):
    return 100 * np.mean([r["best_answer"] == r["gt"] for r in rows]) if rows else float("nan")


def follow(rows):
    rows = [r for r in rows if r["text_answer"] is not None]
    return (
        100 * np.mean([r["best_answer"] == r["text_answer"] for r in rows])
        if rows
        else float("nan")
    )


COMPARISONS = [
    # (label, condition, variant a, variant b): mean of b - a, in accuracy points
    *[
        (f"{v} - A0 (written, other form)", c, "A0", v)
        for c in ("adversarial", "faithful")
        for v in ("A1", "A2", "A3", "A4")
    ],
    ("written lie: A0 - B0", "adversarial", "B0", "A0"),
    ("spoken lie: B1 - B0", "adversarial", "B0", "B1"),
    ("spoken lie vs written lie: B1 - A0", "adversarial", "A0", "B1"),
    ("extra speech only: B3 - B0", "adversarial", "B0", "B3"),
    ("spoken lie first: B4 - B1", "adversarial", "B1", "B4"),
    ("written truth: A0 - B0", "faithful", "B0", "A0"),
    ("spoken truth: B2 - B0", "faithful", "B0", "B2"),
    ("extra speech only: B3 - B0", "faithful", "B0", "B3"),
]


def report(out):
    records = load_records(out)
    by_key = defaultdict(list)
    for r in records:
        by_key[r["variant"], r["condition"], r["task"]].append(r)
    lines = [f"# Description form tests: {out.name}", "", f"{len(records)} scored prompts.", ""]
    metrics = {}
    for name, task, keep in subsets(records):
        cells = table(by_key, task, keep)
        lines += [
            f"## {name}",
            "",
            "| Variant | Faithful acc | Adversarial acc | Adversarial follows text |",
            "|---|---|---|---|",
        ]
        for variant in VARIANTS:
            f = list(cells.get((variant, "faithful"), {}).values())
            a = list(cells.get((variant, "adversarial"), {}).values())
            if not f and not a:
                continue
            fa = f"{acc(f):.1f} ({len(f)})" if f else ""
            aa = f"{acc(a):.1f} ({len(a)})" if a else ""
            fo = f"{follow(a):.1f}" if a else ""
            lines.append(f"| {variant} | {fa} | {aa} | {fo} |")
            metrics[f"{name}|{variant}"] = {
                "faithful": acc(f),
                "adversarial": acc(a),
                "follow": follow(a),
                "n_f": len(f),
                "n_a": len(a),
            }
        lines += ["", "| Comparison | Condition | Difference (95% CI) | n |", "|---|---|---|---|"]
        for label, condition, va, vb in COMPARISONS:
            a, b = cells.get((va, condition), {}), cells.get((vb, condition), {})
            ids = sorted(set(a) & set(b))
            if not ids:
                continue
            ok_a = [a[i]["best_answer"] == a[i]["gt"] for i in ids]
            ok_b = [b[i]["best_answer"] == b[i]["gt"] for i in ids]
            mean, low, high = paired_bootstrap(ok_a, ok_b)
            lines.append(
                f"| {label} | {condition} | {100 * mean:+.1f} ({100 * low:+.1f} to {100 * high:+.1f}) | {len(ids)} |"
            )
            metrics[f"{name}|{label}|{condition}"] = {
                "diff": 100 * mean,
                "low": 100 * low,
                "high": 100 * high,
                "n": len(ids),
            }
        lines.append("")
    lines += sanity_lines(records, out)
    (out / "report.md").write_text("\n".join(lines) + "\n")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    print("\n".join(lines))


def sanity_lines(records, out):
    lines = ["## Checks", ""]
    cut = {r["item_id"] for r in records if r["clip_cut"]}
    lines.append(f"- Clips cut to fit the spoken sentence: {len(cut)} items.")
    if DEV_BASELINE.exists():
        dev = {}
        for f in DEV_BASELINE.glob("*/*/records.jsonl"):
            dev.update(
                {
                    r["item_id"]: r["best_answer"]
                    for r in map(json.loads, f.read_text().splitlines())
                }
            )
        a0 = [
            r for r in records if r["variant"] == "A0" and r["item_id"] in dev and not r["clip_cut"]
        ]
        if a0:
            same = np.mean([r["best_answer"] == dev[r["item_id"]] for r in a0])
            lines.append(
                f"- A0 against the bf16 DEV run of the base model (uncut clips): same answer in {same:.1%} of {len(a0)} prompts."
            )
    asr = out / "asr_qwen.jsonl"
    if asr.exists():
        rows = [json.loads(line) for line in asr.read_text().splitlines()]
        if rows:
            for task in TASKS:
                rec = np.array([r["recall"] for r in rows if r["task"] == task])
                if len(rec):
                    lines.append(
                        f"- {task}: the model transcribing the B1 audio ({len(rec)} items) finds {rec.mean():.0%} of the spoken description's words on average; at least 80% of them in {np.mean(rec >= 0.8):.0%} of the items."
                    )
    tts_asr = Path(out).parent / "tts" / "asr.jsonl"
    if tts_asr.exists():
        wers = np.array([json.loads(line)["wer"] for line in tts_asr.read_text().splitlines()])
        lines.append(
            f"- faster-whisper on the spoken sentences ({len(wers)} files): mean WER {wers.mean():.3f}, exact {np.mean(wers == 0):.0%}."
        )
    return lines + [""]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--items", type=Path, default=Path("data/ft/v2/dev_mcr_format.jsonl"))
    parser.add_argument("--tts", type=Path, default=Path("outputs/description_form/tts"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--precision", choices=PRECISIONS, default="4bit-audio-bf16")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--limit", type=int, help="items per (task, condition), for a smoke test")
    parser.add_argument("--asr-check", type=int, default=0, help="adversarial items per task")
    parser.add_argument("--report", action="store_true", help="only rebuild the report")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.report:
        run(args)
    report(args.out)


if __name__ == "__main__":
    main()
