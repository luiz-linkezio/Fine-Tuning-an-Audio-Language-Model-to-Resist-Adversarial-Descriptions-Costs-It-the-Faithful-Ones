"""Export the input batches of the AQA pair bank (`scripts/author_aqa_pairs.md`, step 2).

The rows are the unanimous yes/no questions of ClothoAQA (all splits) whose clip has audio and
passes layer A of the leakage guard, the same pool as the `v2` statements
(`scripts/author_text_bank.md`, step 2) restricted to `unanimous` (design of the retrain
without VSC, "Conjunto v4", item 2). Each batch file `pairs-0001.jsonl`, `pairs-0002.jsonl`,
... holds up to `--batch-size` rows `{clip_id, question, label}`, sorted by `clip_id` and
`question`.

    uv run python -I scripts/export_aqa_pair_inputs.py --out outputs/aqa_pairs_batches/inputs
"""

import argparse
import json
from pathlib import Path

from lwim.data.mcr_bench import load_items
from lwim.ft import sources
from lwim.ft.aqa_pairs import BATCH_PREFIX, INPUT_KEYS
from lwim.ft.guard import filter_pool, mcr_blocklist


def pair_inputs(clotho, block):
    """The input rows: unanimous questions with audio that layer A of the guard allows."""
    pool = clotho[clotho["unanimous"] & sources.has_audio(clotho)]
    allowed, _ = filter_pool(pool, block)
    return allowed.sort_values(["clip_id", "question"])[list(INPUT_KEYS)].reset_index(drop=True)


def write_batches(rows, out, batch_size):
    """Write `rows` to `out/pairs-NNNN.jsonl` in batches; returns the batch ids."""
    out.mkdir(parents=True, exist_ok=True)
    batch_ids = []
    for start in range(0, len(rows), batch_size):
        batch_id = f"{BATCH_PREFIX}{start // batch_size + 1:04d}"
        chunk = rows.iloc[start : start + batch_size].to_dict("records")
        (out / f"{batch_id}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in chunk))
        batch_ids.append(batch_id)
    return batch_ids


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="folder of the input batches")
    parser.add_argument("--batch-size", type=int, default=200)
    args = parser.parse_args(argv)

    stale = sorted(args.out.glob(f"{BATCH_PREFIX}*.jsonl")) if args.out.is_dir() else []
    if stale:
        parser.error(f"{args.out} already holds {len(stale)} batch files; use an empty folder")
    clotho = sources.load_clotho_aqa()
    block = mcr_blocklist(load_items(), {"clotho_aqa": clotho, "meld": sources.load_meld()})
    rows = pair_inputs(clotho, block)
    if rows.empty:
        parser.error("no question passed the filters")
    batch_ids = write_batches(rows, args.out, args.batch_size)
    labels = rows["label"].value_counts().to_dict()
    print(f"{len(rows)} questions in {len(batch_ids)} batches ({batch_ids[0]} to {batch_ids[-1]})")
    print("labels:", {label: labels.get(label, 0) for label in ("yes", "no")})


if __name__ == "__main__":
    main()
