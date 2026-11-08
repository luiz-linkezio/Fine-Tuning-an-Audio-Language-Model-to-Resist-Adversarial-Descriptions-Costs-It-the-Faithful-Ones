"""Inference rounds of the method (docs/plano-experimentos.md, Section 2).

The generations and hidden states of R1 already exist: they are the baseline run of the
reproduction notebook (`repro_<precision>_greedy_base`). What the method still needs from
the GPU is computed here, without generation unless stated:

    R1  the 4 conditions with their own audio:  candidate scores (z_AT, and z_A from neutral).
        Also checks that the prompt is the one of the baseline run, by comparing the
        last-prompt-token states with the stored ones.
    R3  the 3 text conditions without audio:    candidate scores and hidden states.
    R4  SER and VSC, faithful text with the audio of another class (`faithful_swapped`):
        candidate scores, hidden states and the greedy answer.
    E1  the 4 conditions with their own audio, for a base or fine-tuned model: candidate
        scores and the greedy answer, without hidden states (the metrics of the base paper).
    DEV the items of one of our validation files (`data/ft/<version>/dev_*.jsonl`): candidate
        scores, and the greedy answer only when asked (`generate=True`, `--generate` of
        `scripts/run_inference.py`). The answer column of the file is the ground truth and
        its audio paths are relative to the file's folder.

Whether a round generates is the `generate` key of the round, never its name; only DEV can be
asked to generate when its key says no.
"""

import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from tqdm.auto import tqdm

from lwim.data.mcr_bench import ANSWERS, CONDITIONS, TASKS, TEXT_CONDITIONS, load_audio
from lwim.inference.storage import ConditionWriter, read_jsonl
from lwim.model.answer_space import (
    END_OF_TURN,
    PARTS,
    SPELLINGS,
    candidate_token_ids,
    reshape_scores,
    score_candidates,
    spellings,
)
from lwim.model.prompts import build_inputs

ROUNDS = {
    "R1": {
        "tasks": ("AQA", "VSC", "SER"),
        "conditions": CONDITIONS,
        "audio": "own",
        "hidden": False,
        "generate": False,
    },
    "R3": {
        "tasks": ("AQA", "VSC", "SER"),
        "conditions": TEXT_CONDITIONS,
        "audio": "none",
        "hidden": True,
        "generate": False,
    },
    "R4": {
        "tasks": ("SER", "VSC"),
        "conditions": ("faithful_swapped",),
        "audio": "swapped",
        "hidden": True,
        "generate": True,
    },
    "E1": {
        "tasks": ("AQA", "VSC", "SER"),
        "conditions": CONDITIONS,
        "audio": "own",
        "hidden": False,
        "generate": True,
    },
    "DEV": {
        "tasks": TASKS,
        "conditions": CONDITIONS,
        "audio": "own",
        "hidden": False,
        "generate": False,
        "items_file": True,  # items from a jsonl file of our validation sets, not MCR-Bench
    },
}
MAX_NEW_TOKENS = 64  # as the baseline run


def load_items_jsonl(path):
    """The items of one of our dataset files, with the columns that `round_jobs` uses.

    `answer` becomes `gt`, `audio` keeps the path as written in the file and `audio_path`
    is resolved against the file's folder. `index` is the line of the item in the file.
    """
    path = Path(path)
    records, broken = read_jsonl(path)
    if broken or not records:
        raise ValueError(f"{path}: {len(records)} items, {broken} broken lines")
    items = pd.DataFrame(records).rename(columns={"answer": "gt"})
    unknown = set(items["task"]) - set(TASKS) | set(items["condition"]) - set(CONDITIONS)
    if unknown:
        raise ValueError(f"{path}: unknown tasks or conditions {sorted(unknown)}")
    items["index"] = range(len(items))
    items["audio"] = items["audio_path"]
    items["audio_path"] = [str(path.parent / audio) for audio in items["audio"]]
    return items


def job_item_ids(jobs):
    """For each task, its item ids in the order of the jobs, each id once."""
    item_ids = {}
    for (task, _), calls in jobs.items():
        ids = item_ids.setdefault(task, [])
        seen = set(ids)
        ids += [item_id for item_id in calls["item_id"] if item_id not in seen]
    return item_ids


def round_jobs(round_name, items, swaps=None):
    """For each (task, condition): the table of items with the text and audio of each call."""
    spec = ROUNDS[round_name]
    jobs = {}
    for task in spec["tasks"]:
        frame = items[items["task"] == task].reset_index(drop=True)
        for condition in spec["conditions"]:
            if spec.get("items_file"):  # one item per condition: each job has its own items
                calls = frame[frame["condition"] == condition].reset_index(drop=True)
                if calls.empty:
                    continue
                columns = ["item_id", "index", "task", "gt", "audio", "audio_path", "text"]
                calls = calls[columns].copy()
                calls["row"] = range(len(calls))
                calls["audio_source"] = calls["item_id"]
                jobs[task, condition] = calls
                continue
            calls = frame[["item_id", "index", "task", "gt", "audio", "audio_path"]].copy()
            calls["row"] = range(len(calls))
            if spec["audio"] == "swapped":
                donors = swaps.set_index("item_id").loc[calls["item_id"]]
                by_id = items.set_index("item_id")
                calls["text"] = frame["faithful"].to_numpy()
                calls["audio_source"] = donors["swap_item_id"].to_numpy()
                calls["audio_path"] = by_id.loc[calls["audio_source"], "audio_path"].to_numpy()
                calls["audio"] = by_id.loc[calls["audio_source"], "audio"].to_numpy()
            else:
                calls["text"] = frame[condition].to_numpy()
                calls["audio_source"] = calls["item_id"] if spec["audio"] == "own" else None
            jobs[task, condition] = calls
    return jobs


def wants_generation(round_name, generate=None):
    """Whether a round stores the greedy answer: the round's `generate` key, or True when a DEV
    round is asked to (`generate=True`). Fails when another round is asked to change it."""
    default = ROUNDS[round_name]["generate"]
    if generate is None or bool(generate) == default:
        return default
    if round_name != "DEV" or not generate:
        raise ValueError(f"round {round_name} always has generate={default}")
    return True


def run_settings(round_name, precision, model_id, revision, limit, extra=None, generate=None):
    """Everything that changes the outputs of a round. A DEV round asked to generate records
    `max_new_tokens`, so its runs never share a folder with the score-only ones."""
    generate = wants_generation(round_name, generate)
    return {
        "round": round_name,
        "model_id": model_id,
        "revision": revision,
        "precision": precision,
        "limit": limit,
        "answers": ANSWERS,
        "spellings": list(SPELLINGS),
        "score_parts": list(PARTS),
        "end_token": END_OF_TURN,
        "save_hidden_states": ROUNDS[round_name]["hidden"],
        "max_new_tokens": MAX_NEW_TOKENS if generate else None,
        **(extra or {}),
    }


def run_environment(model, git_commit):
    """When and where a round started: versions, device, commit, layers and hidden size."""
    text_config = model.config.text_config
    return {
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "git_commit": git_commit,
        "n_layers": text_config.num_hidden_layers,
        "hidden_size": text_config.hidden_size,
    }


def hidden_agreement(hidden, reference):
    """Cosine similarity per layer between two [layers + 1, d] arrays: (mean, min) over layers."""
    a = hidden.astype(np.float32)
    b = reference.astype(np.float32)
    # Layer 0 at the last prompt token is the same embedding for every item; it is kept anyway.
    cosine = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)
    return float(cosine.mean()), float(cosine.min())


@torch.inference_mode()
def greedy_answer(model, processor, prompt_inputs, max_new_tokens):
    """The greedy answer of the baseline run's decoding (no sampling, no repetition penalty)."""
    inputs = prompt_inputs.to(model.device)
    n_prompt = inputs["input_ids"].shape[1]
    out = model.generate(
        **inputs, do_sample=False, repetition_penalty=1.0, max_new_tokens=max_new_tokens
    )
    new_ids = out[0, n_prompt:]
    return processor.tokenizer.decode(new_ids, skip_special_tokens=True), len(new_ids)


def run_round(round_name, model, processor, jobs, run_dir, reference_dir=None, generate=None):
    """Run every call of a round that is not on disk yet. Returns the number of calls made.
    `generate` as in `wants_generation`."""
    spec = ROUNDS[round_name]
    generate = wants_generation(round_name, generate)
    tokenizer = processor.tokenizer
    end_token_id = tokenizer.convert_tokens_to_ids(END_OF_TURN)
    made = 0
    for (task, condition), calls in jobs.items():
        writer = ConditionWriter(run_dir / task / condition, len(calls))
        todo = calls[~calls["item_id"].isin(writer.done)]
        candidates = candidate_token_ids(tokenizer, ANSWERS[task])
        reference = None
        if reference_dir is not None and (reference_dir / task / condition / "hidden.npy").exists():
            reference = np.load(reference_dir / task / condition / "hidden.npy", mmap_mode="r")
        audio_cache = {}
        for call in tqdm(
            todo.itertuples(), total=len(todo), desc=f"{run_dir.name} {task}/{condition}"
        ):
            audio = None
            if spec["audio"] != "none":
                if call.audio_path not in audio_cache:
                    audio_cache = {call.audio_path: load_audio(call.audio_path)}  # AQA reuses clips
                audio = audio_cache[call.audio_path]
            start = time.perf_counter()
            _, inputs, n_audio_tokens = build_inputs(processor, call.text, audio)
            want_hidden = spec["hidden"] or reference is not None
            flat, hidden = score_candidates(model, inputs, candidates, end_token_id, want_hidden)
            scores = reshape_scores(flat, len(ANSWERS[task])).numpy()
            record = {
                "item_id": call.item_id,
                "task": task,
                "condition": condition,
                "row": call.row,
                "index": call.index,
                "gt": call.gt,
                "audio": call.audio if audio is not None else None,
                "audio_source": call.audio_source,
                "n_prompt_tokens": int(inputs["input_ids"].shape[1]),
                "n_audio_tokens": n_audio_tokens,
                "best_answer": best_answer(scores, ANSWERS[task]),
            }
            if generate:
                record["generated_text"], record["n_new_tokens"] = greedy_answer(
                    model, processor, inputs, MAX_NEW_TOKENS
                )
            record["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
            if reference is not None:
                record["hidden_cos_mean"], record["hidden_cos_min"] = hidden_agreement(
                    hidden.numpy(), reference[call.index]
                )
            writer.write_array("scores", call.row, scores, np.float32)
            if spec["hidden"]:
                writer.write_array("hidden", call.row, hidden.numpy(), np.float16)
            writer.write_record(record)
            made += 1
        writer.close()
    return made


def best_answer(scores, answers, spelling=0, with_end=True):
    """The answer with the highest score in one spelling, with or without the end token."""
    total = scores[:, spelling, 0] + (scores[:, spelling, 1] if with_end else 0)
    return answers[int(np.argmax(total))]


def describe_candidates(tokenizer, task):
    """Each (answer, spelling) of a task with its token ids, for the manifest and the log."""
    return [
        {
            "answer": answer,
            "text": text,
            "token_ids": tokenizer(text, add_special_tokens=False)["input_ids"],
        }
        for answer in ANSWERS[task]
        for text in spellings(answer)
    ]
