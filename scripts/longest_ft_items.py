"""Write the training items with the longest audio to a new dataset folder.

The smoke job of the full mode (`cluster/apuana/smoke_full_ft.sbatch`) trains two steps to
measure memory for the long run. Sequence length, and with it the activations and the fp32
logits over the vocabulary, grows with the audio (up to the 30 s the encoder reads). Two
randomly drawn batches of short clips would understate the peak; the --n items written here are
the longest ones of <data>/train.jsonl: audio duration capped at 30 s first, then text length.

Writes <out>/train.jsonl, the same rows with `audio_path` (and `speech_path`, where a row has
one) rewritten relative to <out>, so `scripts/train_ft.py --data <out>` reads the original audio
files. Prints and returns a summary.

With --by-unit (model M14, D55: one unit per micro-batch), --n counts units instead of items:
the units whose items hold the most audio in total (each item capped at 30 s), with every item
of each unit kept, so a run with --group-by-unit on <out> meets the largest micro-batches of the
file. --file names the items file inside --data and inside <out> (default train.jsonl).

Usage:
    python scripts/longest_ft_items.py --data data/ft/v2 --n 16 --out outputs/ft/full_smoke/longest
    python scripts/longest_ft_items.py --data data/ft/v7 --file train_support.jsonl --by-unit \
        --n 16 --out outputs/ft/M14_probe_data
"""

import argparse
import os
from pathlib import Path

import pandas as pd
import soundfile as sf

from lwim.data.mcr_bench import MAX_AUDIO_SECONDS


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", required=True, type=Path, help="folder with train.jsonl")
    parser.add_argument("--n", required=True, type=int, help="items to keep")
    parser.add_argument("--out", required=True, type=Path, help="new folder for train.jsonl")
    parser.add_argument("--file", default="train.jsonl", help="items file inside --data and --out")
    parser.add_argument(
        "--by-unit", action="store_true", help="--n counts whole units (unit_id), the longest first"
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    data = args.data.resolve()
    target = args.out / args.file
    if target.exists():
        raise FileExistsError(f"{target} exists")
    items = pd.read_json(data / args.file, lines=True, dtype=False)
    # Many items share a clip: read each file's header once.
    durations = {path: sf.info(data / path).duration for path in items["audio_path"].unique()}
    items["_seconds"] = items["audio_path"].map(durations)
    items["_read"] = items["_seconds"].clip(upper=MAX_AUDIO_SECONDS)
    items["_text"] = items["text"].str.len()
    if args.by_unit:
        if "unit_id" not in items:
            raise ValueError(f"--by-unit needs a unit_id column in {args.file}")
        totals = items.groupby("unit_id")["_read"].sum().sort_values(ascending=False, kind="stable")
        kept = set(totals.index[: args.n])
        chosen = items[items["unit_id"].isin(kept)]
    else:
        chosen = items.sort_values(["_read", "_text"], ascending=False, kind="stable").head(args.n)

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out.resolve()
    rows = chosen.drop(columns=["_seconds", "_read", "_text"]).copy()
    rows["audio_path"] = [os.path.relpath(data / path, out) for path in rows["audio_path"]]
    if "speech_path" in rows:  # v5 to v7: the spoken description, also relative to the folder
        rows["speech_path"] = [
            None if pd.isna(path) else os.path.relpath(data / path, out)
            for path in rows["speech_path"]
        ]
    rows.to_json(target, orient="records", lines=True, force_ascii=False)  # NaN as null
    summary = {
        "n_items": len(items),
        "n_selected": len(chosen),
        "n_units_selected": int(chosen["unit_id"].nunique()) if "unit_id" in chosen else None,
        "min_selected_seconds": float(chosen["_seconds"].min()),
        "max_seconds": float(items["_seconds"].max()),
        "median_seconds": float(items["_seconds"].median()),
        "max_selected_text_chars": int(chosen["_text"].max()),
    }
    print("longest items | " + " | ".join(f"{key} {value}" for key, value in summary.items()))
    return summary


if __name__ == "__main__":
    main()
