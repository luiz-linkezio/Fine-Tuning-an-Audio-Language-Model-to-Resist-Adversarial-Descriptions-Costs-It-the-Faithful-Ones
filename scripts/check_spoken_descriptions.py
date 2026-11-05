"""Transcribe the spoken descriptions with an independent ASR model (faster-whisper small).

A spoken description the model cannot understand would make "the spoken lie fools it less"
meaningless, so the word error rate of every file is checked before the results are read.
faster-whisper is not a project dependency, and this script does not import the project:

    uv run --no-project --with faster-whisper --with soundfile --with scipy \
        python scripts/check_spoken_descriptions.py --tts outputs/description_form/tts

Output: <tts>/asr.jsonl (item id, text, transcript, WER) and a summary on the screen.
"""

import argparse
import json
import re
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from scipy.signal import resample_poly


def word_error_rate(reference, hypothesis):
    """Same as lwim.interp.description_form.word_error_rate (copied: no project import here)."""
    ref = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", reference.lower())
    hyp = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", hypothesis.lower())
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1] / max(1, len(ref))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tts", type=Path, required=True)
    parser.add_argument("--model", default="small")
    args = parser.parse_args()

    model = WhisperModel(args.model, device="cpu", compute_type="int8")
    rows = [json.loads(line) for line in (args.tts / "index.jsonl").read_text().splitlines()]
    out = []
    for row in rows:
        audio, rate = sf.read(args.tts / row["file"], dtype="float32")
        g = gcd(rate, 16_000)
        audio = resample_poly(audio, 16_000 // g, rate // g).astype(np.float32)
        segments, _ = model.transcribe(audio, language="en", beam_size=1)
        transcript = " ".join(segment.text.strip() for segment in segments)
        out.append(
            {**row, "transcript": transcript, "wer": word_error_rate(row["text"], transcript)}
        )
    with (args.tts / "asr.jsonl").open("w") as handle:
        for row in out:
            handle.write(json.dumps(row) + "\n")
    wers = np.array([row["wer"] for row in out])
    print(
        f"{len(out)} files | mean WER {wers.mean():.3f} | exact {np.mean(wers == 0):.1%} | WER > 0.2: {int((wers > 0.2).sum())}"
    )
    for row in sorted(out, key=lambda r: -r["wer"])[:10]:
        print(f"  {row['wer']:.2f} {row['item_id']}: {row['text']!r} -> {row['transcript']!r}")


if __name__ == "__main__":
    main()
