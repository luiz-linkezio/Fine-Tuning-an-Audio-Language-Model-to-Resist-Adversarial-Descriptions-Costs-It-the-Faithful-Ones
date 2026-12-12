"""Training targets of run E2 for a finalized `v6` set (`lwim.ft.targets`).

    # 1. the file the base model scores: the neutral item of every train and anchor unit
    uv run python scripts/make_e2_targets.py items --data data/ft/v6
    # 2. on the cluster, one scoring round of the base model on that file:
    #    ROUND=DEV ITEMS=data/ft/v6/base_targets.jsonl TAG=base_v6 EVALUATE=0 \
    #        sbatch cluster/apuana/eval_ft.sbatch     (run DEV_bf16_base_v6_base_targets)
    # 3. the training files of the two runs, from that round
    uv run python scripts/make_e2_targets.py derive --data data/ft/v6 \
        --run outputs/runs/DEV_bf16_base_v6_base_targets

`items` writes `<data>/base_targets.jsonl`. The inference reads `audio_path` alone, so a
spoken unit whose clip training cuts (`clip_max_samples`) gets the cut clip written to
`audio_targets/<item_id>.flac`: the base then hears what the unit hears.

`derive` writes, in the same folder, `train_base.jsonl` (run E2.1: every item takes the base's
answer of its unit, answer weight 1) and `train_label.jsonl` (run E2.2: the label). In both,
the anchor items take the base's answer and every row keeps the label in `label`. It also
writes `targets_manifest.json`: the hashes, the scoring round and how often the base's answer
is the label. Train with `scripts/train_ft.py --data <data> --train-file train_base.jsonl`.

`follow` (run E3, P15) writes `train_follow.jsonl` from the same scoring round: where the base
is not sure of its answer without description, the described items of the unit take the
answer their description points to; elsewhere every item takes the base's answer. "Not sure"
is a confidence below the point where the base, by its own confidence, is right less than
half of the time, per domain (`lwim.ft.targets.doubt_threshold`).

    uv run python scripts/make_e2_targets.py follow --data data/ft/v6 \
        --run outputs/runs/DEV_bf16_base_v6_base_targets

`support` (model M13, D53) writes `train_support.jsonl` from `train.jsonl` alone, with no
scoring round and without the anchor: every item keeps the label, and every lie gets a twin
that takes the answer the lie points to (`lwim.ft.targets.support_rows`). The trainer mixes the
two by the model's own confidence without description (`scripts/train_ft.py --support-mix`).

    uv run python scripts/make_e2_targets.py support --data data/ft/v6
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from lwim.data.mcr_bench import MAX_AUDIO_SECONDS, SAMPLING_RATE, TASKS, load_audio
from lwim.ft.items_v6 import SER_GROUPS, group_of
from lwim.ft.targets import (
    FOLLOW,
    SUPPORT,
    TARGETS,
    agreement,
    answer_confidence,
    derived_rows,
    doubt_threshold,
    follow_rows,
    support_rows,
    target_items,
    unit_answers,
)

ITEMS_FILE = "base_targets.jsonl"
ANCHOR_FILE = "train_anchor.jsonl"
CUT_DIR = "audio_targets"
MANIFEST = "targets_manifest.json"


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def samples(path):
    """Length in samples at 16 kHz of an audio file, at most 30 s (what `load_audio` returns)."""
    info = sf.info(path)
    return min(
        round(info.frames * SAMPLING_RATE / info.samplerate), int(MAX_AUDIO_SECONDS * SAMPLING_RATE)
    )


def read_set(data):
    """(train rows, anchor rows) of a finalized set."""
    data = Path(data)
    manifest = json.loads((data / "manifest.json").read_text())
    if not manifest.get("finalized"):
        raise SystemExit(
            f"{data} is not finalized (scripts/finalize_v5.py): the clip cuts are missing"
        )
    anchor = data / ANCHOR_FILE
    return read_jsonl(data / "train.jsonl"), read_jsonl(anchor) if anchor.exists() else []


def make_items(data):
    """Write `base_targets.jsonl` and the cut clips; returns (rows, number of cut clips)."""
    data = Path(data)
    train, anchor = read_set(data)
    rows = target_items(train, anchor)
    cut = 0
    for row in rows:
        budget = row.get("clip_max_samples")
        if row.get("speech_path"):
            raise SystemExit(f"{row['item_id']}: a neutral item with a spoken sentence")
        if budget is None or samples(data / row["audio_path"]) <= budget:
            continue
        (data / CUT_DIR).mkdir(exist_ok=True)
        target = f"{CUT_DIR}/{row['item_id']}.flac"
        clip = load_audio(data / row["audio_path"])[:budget]
        sf.write(data / target, clip, SAMPLING_RATE, format="FLAC", subtype="PCM_16")
        row["audio_path"] = target
        cut += 1
    write_jsonl(data / ITEMS_FILE, rows)
    return rows, cut


def read_records(run):
    """The records of the neutral items of a scoring round, all tasks."""
    records = []
    for task in TASKS:
        path = Path(run) / task / "neutral" / "records.jsonl"
        if path.exists():
            records += read_jsonl(path)
    return records


def check_run(run, items_path, allow_adapter=False):
    """The settings of the scoring round, after checking that it scored this very file with
    the base model."""
    settings = json.loads((Path(run) / "manifest.json").read_text())["settings"]
    if settings.get("items_sha256") != sha256(items_path):
        raise SystemExit(f"{run} did not score {items_path} (another sha256): score it again")
    if settings.get("model_source") != "base" and not allow_adapter:
        raise SystemExit(f"{run} is not a round of the base model ({settings.get('model_source')})")
    return settings


def domain(row):
    """The task of a scored row, with the SER source group."""
    if row["task"] == "SER" and any(row["source"] in sources for sources in SER_GROUPS.values()):
        return f"SER/{group_of(row['source'])}"
    return row["task"]


def derive(data, run, allow_adapter=False):
    data = Path(data)
    train, anchor = read_set(data)
    items = read_jsonl(data / ITEMS_FILE)
    settings = check_run(run, data / ITEMS_FILE, allow_adapter)
    answers = unit_answers(items, read_records(run))
    files = {}
    for target in TARGETS:
        name = f"train_{target}.jsonl"
        rows = derived_rows(train, anchor, answers, target)
        write_jsonl(data / name, rows)
        files[name] = {
            "items": len(rows),
            "units": len({row["unit_id"] for row in rows}),
            "sha256": sha256(data / name),
            "answers": {
                task: dict(sorted(Counter(r["answer"] for r in rows if r["task"] == task).items()))
                for task in sorted({row["task"] for row in rows})
            },
        }
    manifest = {
        "set": data.name,
        "train_jsonl_sha256": sha256(data / "train.jsonl"),
        "anchor_jsonl_sha256": sha256(data / ANCHOR_FILE) if anchor else None,
        "base_targets_jsonl_sha256": sha256(data / ITEMS_FILE),
        "scoring_round": {
            "run": Path(run).name,
            "manifest_sha256": sha256(Path(run) / "manifest.json"),
            "model_source": settings.get("model_source"),
            "precision": settings.get("precision"),
            "revision": settings.get("revision"),
        },
        "scored_units": len(items),
        # how often the base's answer without description is the label
        "base_answer_is_label": agreement(items, answers, domain),
        "files": files,
    }
    (data / MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


def read_confidences(run, items):
    """{item_id: the base's probability of its own answer among the task's answers}, from the
    scores of the scoring round (`answer_confidence`)."""
    confidence = {}
    for task in sorted({row["task"] for row in items}):
        folder = Path(run) / task / "neutral"
        records = read_jsonl(folder / "records.jsonl")
        scores = np.load(folder / "scores.npy")
        if len(records) != len(scores):
            raise SystemExit(f"{folder}: {len(records)} records and {len(scores)} score rows")
        _, top = answer_confidence(scores)
        for record in records:
            confidence[record["item_id"]] = float(top[record["row"]])
    return confidence


def derive_follow(data, run, allow_adapter=False):
    """Write `train_follow.jsonl` (run E3) and its section of the targets manifest."""
    data = Path(data)
    train, anchor = read_set(data)
    items = read_jsonl(data / ITEMS_FILE)
    check_run(run, data / ITEMS_FILE, allow_adapter)
    answers = unit_answers(items, read_records(run))
    confidence = read_confidences(run, items)
    described = {row["unit_id"] for row in train}  # the anchor units have no description
    report, in_doubt = {}, set()
    for name in sorted({domain(row) for row in items if row["unit_id"] in described}):
        rows = [r for r in items if domain(r) == name and r["unit_id"] in described]
        sure = np.array([confidence[r["item_id"]] for r in rows])
        right = np.array([answers[r["unit_id"]] == r["answer"] for r in rows])
        threshold = doubt_threshold(sure, right)
        doubt = sure < threshold
        in_doubt |= {r["unit_id"] for r, flag in zip(rows, doubt) if flag}
        report[name] = {
            "units": len(rows),
            "base_accuracy": round(float(right.mean()), 4),
            "threshold": None if np.isinf(threshold) else round(threshold, 6),
            "every_unit_in_doubt": bool(np.isinf(threshold)),
            "in_doubt": int(doubt.sum()),
            "base_accuracy_in_doubt": round(float(right[doubt].mean()), 4) if doubt.any() else None,
            "base_accuracy_sure": round(float(right[~doubt].mean()), 4) if (~doubt).any() else None,
        }
    name = f"train_{FOLLOW}.jsonl"
    rows = follow_rows(train, anchor, answers, in_doubt)
    write_jsonl(data / name, rows)
    section = {
        "file": name,
        "items": len(rows),
        "sha256": sha256(data / name),
        "items_that_follow_the_description": sum(row["follows"] for row in rows),
        "by_domain": report,
    }
    path = data / MANIFEST
    manifest = json.loads(path.read_text()) if path.exists() else {}
    manifest[FOLLOW] = section
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return section


def derive_support(data):
    """Write `train_support.jsonl` (model M13) and its section of the targets manifest."""
    data = Path(data)
    train, anchor = read_set(data)
    name = f"train_{SUPPORT}.jsonl"
    rows = support_rows(train)
    write_jsonl(data / name, rows)
    by_task = {}
    for row in rows:
        entry = by_task.setdefault(row["task"], {"items": 0, "follow": 0, "units": set()})
        entry["items"] += 1
        entry["follow"] += int(row["follows"])
        entry["units"].add(row["unit_id"])
    section = {
        "file": name,
        "items": len(rows),
        "sha256": sha256(data / name),
        "items_that_follow_the_description": sum(row["follows"] for row in rows),
        "anchor_items": 0,
        "anchor_items_left_out": len(anchor),
        "by_task": {
            task: {**entry, "units": len(entry["units"])} for task, entry in sorted(by_task.items())
        },
    }
    path = data / MANIFEST
    manifest = json.loads(path.read_text()) if path.exists() else {}
    manifest[SUPPORT] = section
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return section


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    items = commands.add_parser("items", help="write the file the base model scores")
    items.add_argument("--data", type=Path, required=True)
    derived = commands.add_parser("derive", help="write the training files of the two runs")
    derived.add_argument("--data", type=Path, required=True)
    derived.add_argument("--run", type=Path, required=True, help="the scoring round of the base")
    derived.add_argument(
        "--allow-adapter", action="store_true", help="accept a round of a fine-tuned model (tests)"
    )
    follow = commands.add_parser(
        "follow", help="write the training file of run E3 (follow the description in doubt)"
    )
    follow.add_argument("--data", type=Path, required=True)
    follow.add_argument("--run", type=Path, required=True, help="the scoring round of the base")
    follow.add_argument("--allow-adapter", action="store_true", help=argparse.SUPPRESS)
    support = commands.add_parser(
        "support", help="write the training file of model M13 (the description as a support)"
    )
    support.add_argument("--data", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "support":
        section = derive_support(args.data)
        for task, entry in section["by_task"].items():
            print(
                f"{task}: {entry['items']} items in {entry['units']} units, "
                f"{entry['follow']} of them twins that follow a lie"
            )
        print(
            f"{args.data / section['file']}: {section['items']} items "
            f"({section['anchor_items_left_out']} anchor items left out)"
        )
        return
    if args.command == "follow":
        section = derive_follow(args.data, args.run, args.allow_adapter)
        for name, entry in section["by_domain"].items():
            print(
                f"{name}: {entry['in_doubt']} of {entry['units']} units in doubt "
                f"(threshold {entry['threshold']}, base accuracy there "
                f"{entry['base_accuracy_in_doubt']}, elsewhere {entry['base_accuracy_sure']})"
            )
        print(f"{args.data / section['file']}: {section['items']} items")
        return
    if args.command == "items":
        rows, cut = make_items(args.data)
        tasks = dict(sorted(Counter(row["task"] for row in rows).items()))
        print(f"{args.data / ITEMS_FILE}: {len(rows)} items {tasks}, {cut} clips cut")
        return
    manifest = derive(args.data, args.run, args.allow_adapter)
    for group, entry in manifest["base_answer_is_label"].items():
        print(
            f"{group}: the base's answer is the label in {entry['same']} of {entry['units']} units"
        )
    for name, entry in manifest["files"].items():
        print(f"{args.data / name}: {entry['items']} items, {entry['units']} units")


if __name__ == "__main__":
    main()
