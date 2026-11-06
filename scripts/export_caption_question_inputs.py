"""Export the input batches of the caption-question bank (`scripts/author_caption_questions.md`, step 2).

The rows are the ClothoAQA clips whose audio exists, that pass layer A of the leakage guard and
that have Clotho v2.1 captions (design of run E, "AQA", D38). Each batch file `capq-0001.jsonl`,
`capq-0002.jsonl`, ... holds up to `--batch-size` clips sorted by `clip_id`, one row per clip:
`{clip_id, captions (5), clotho_questions}`, where `clotho_questions` are the yes/no questions
ClothoAQA already asks about the clip (the author must not repeat them).

    uv run python -I scripts/export_caption_question_inputs.py --out outputs/caption_questions_batches/inputs
"""

import argparse
import json
from pathlib import Path

from lwim.data.mcr_bench import load_items
from lwim.ft import sources
from lwim.ft.caption_questions import BATCH_PREFIX
from lwim.ft.guard import filter_pool, mcr_blocklist


def caption_inputs(clotho, captions, block):
    """The input rows: allowed ClothoAQA clips with audio and captions, sorted by `clip_id`."""
    allowed, _ = filter_pool(clotho[sources.has_audio(clotho)], block)
    questions = allowed.groupby("clip_id")["question"].apply(lambda s: sorted(set(s))).to_dict()
    rows = [
        {
            "clip_id": row.clip_id,
            "captions": list(row.captions),
            "clotho_questions": questions[row.clip_id],
        }
        for row in captions.itertuples()
        if row.clip_id in questions
    ]
    return sorted(rows, key=lambda row: row["clip_id"])


def write_batches(rows, out, batch_size):
    """Write `rows` to `out/capq-NNNN.jsonl` in batches; returns the batch ids."""
    out.mkdir(parents=True, exist_ok=True)
    batch_ids = []
    for start in range(0, len(rows), batch_size):
        batch_id = f"{BATCH_PREFIX}{start // batch_size + 1:04d}"
        chunk = rows[start : start + batch_size]
        (out / f"{batch_id}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in chunk))
        batch_ids.append(batch_id)
    return batch_ids


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="folder of the input batches")
    parser.add_argument("--batch-size", type=int, default=100, help="clips per batch")
    args = parser.parse_args(argv)

    stale = sorted(args.out.glob(f"{BATCH_PREFIX}*.jsonl")) if args.out.is_dir() else []
    if stale:
        parser.error(f"{args.out} already holds {len(stale)} batch files; use an empty folder")
    clotho = sources.load_clotho_aqa()
    captions = sources.load_clotho_captions(names=clotho["clip_id"].unique())
    block = mcr_blocklist(load_items(), {"clotho_aqa": clotho, "meld": sources.load_meld()})
    rows = caption_inputs(clotho, captions, block)
    if not rows:
        parser.error("no clip passed the filters")
    batch_ids = write_batches(rows, args.out, args.batch_size)
    print(f"{len(rows)} clips in {len(batch_ids)} batches ({batch_ids[0]} to {batch_ids[-1]})")


if __name__ == "__main__":
    main()
