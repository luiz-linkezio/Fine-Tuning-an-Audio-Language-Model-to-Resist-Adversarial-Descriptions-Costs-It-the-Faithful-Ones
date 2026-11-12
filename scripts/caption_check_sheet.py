"""Make the listening-check sheet of the caption-question bank (D38, plan task 3).

The pair listens to a stratified sample of the bank (`check_sample`) and answers each question
from the audio alone; the bank is used only when at least `CHECK_MIN_CORRECT` of the answers agree
with the labels (`read_check`). This script draws the sample and writes:

- `<out>/sheet.html`: one numbered audio player per question, pointing at the original ClothoAQA
  file (absolute `file://` path), with the question text only, never the label;
- `<csv>` (`clip_id, question, label, heard, bank_sha256`): the same questions in the same order,
  `heard` empty. The pair fills `heard` with yes, no or unsure; `bank_sha256` ties the sheet to the
  bank file it was drawn from.

    uv run python -I scripts/caption_check_sheet.py

An existing CSV with any `heard` answer is never overwritten, since the pair fills it by hand;
`--force` replaces it anyway.
"""

import argparse
import csv
import html
from pathlib import Path

from lwim.ft import sources
from lwim.ft.caption_questions import (
    CHECK_COLUMNS,
    CHECK_SAMPLE_SIZE,
    check_sample,
    load_caption_questions,
)
from lwim.ft.text_bank import prompt_sha256

DEFAULT_BANK = Path("resources/ft/text_bank/aqa_caption_questions.jsonl")
DEFAULT_OUT = Path("outputs/caption_check")
DEFAULT_CSV = Path("resources/ft/text_bank/aqa_caption_check.csv")

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Listening check of the caption questions</title>
<style>
body {{ font-family: sans-serif; max-width: 42rem; margin: 2rem auto; }}
li {{ margin: 1.2rem 0; }}
audio {{ display: block; margin-top: 0.4rem; width: 100%; }}
</style>
</head>
<body>
<h1>Listening check</h1>
<p>Listen to each clip and answer the question from the audio alone. In the CSV, write yes, no or
unsure in the <code>heard</code> column of the row with the same number. {n} questions.</p>
<ol>
{items}</ol>
</body>
</html>
"""


def sheet_html(sample, audio_paths):
    """The page for `sample`; raises `KeyError` for a clip without an audio path."""
    items = "".join(
        f"<li>{html.escape(row.question)}\n"
        f'<audio controls preload="none" src="{html.escape(Path(audio_paths[row.clip_id]).resolve().as_uri())}">'
        "</audio></li>\n"
        for row in sample
    )
    return PAGE.format(n=len(sample), items=items)


def write_check_csv(sample, bank_hash, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(CHECK_COLUMNS)
        for row in sample:
            writer.writerow([row.clip_id, row.question, row.label, "", bank_hash])


def has_answers(path):
    """Whether the CSV at `path` exists and any of its `heard` cells is not empty."""
    if not path.is_file():
        return False
    with open(path, newline="") as handle:
        return any((row.get("heard") or "").strip() for row in csv.DictReader(handle))


def clotho_audio_paths():
    """clip_id -> the original ClothoAQA audio file."""
    frame = sources.load_clotho_aqa()
    return dict(zip(frame["clip_id"], frame["audio_path"]))


def main(argv=None, audio_paths=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder of sheet.html")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="the sheet to fill in")
    parser.add_argument("--n", type=int, default=CHECK_SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--force", action="store_true", help="overwrite a CSV that already holds answers"
    )
    args = parser.parse_args(argv)
    if not args.force and has_answers(args.csv):
        parser.error(f"{args.csv} already holds answers in `heard`; --force overwrites them")

    sample = check_sample(load_caption_questions(args.bank), n=args.n, seed=args.seed)
    audio_paths = clotho_audio_paths() if audio_paths is None else audio_paths
    absent = sorted(
        {
            r.clip_id
            for r in sample
            if r.clip_id not in audio_paths or not Path(audio_paths[r.clip_id]).is_file()
        }
    )
    if absent:
        parser.error(f"no audio file for {len(absent)} clips, such as {absent[:3]}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "sheet.html").write_text(sheet_html(sample, audio_paths))
    write_check_csv(sample, prompt_sha256(args.bank), args.csv)
    no = sum(row.label == "no" for row in sample)
    print(f"{len(sample)} questions ({no} no) in {args.out / 'sheet.html'} and {args.csv}")


if __name__ == "__main__":
    main()
