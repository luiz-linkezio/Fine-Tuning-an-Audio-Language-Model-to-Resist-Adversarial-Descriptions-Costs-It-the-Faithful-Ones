"""Speak the descriptions of a validation file with a synthetic voice (Kokoro-82M).

For the spoken variants of `lwim.interp.description_form`: one WAV per faithful or adversarial
item of the file, with its description, plus the content-free control sentence in each voice.
Two voices, picked per item by a hash of the item id, so no result rests on one timbre.

Kokoro is not a project dependency; it runs in an environment layered over the project's:

    uv run --with kokoro python scripts/make_spoken_descriptions.py \
        --items data/ft/v2/dev_mcr_format.jsonl --out outputs/description_form/tts

Output: <out>/<item_id>.wav and <out>/control_<voice>.wav at 24 kHz, and <out>/index.jsonl with
item id, voice, text, file and duration. A second run skips the files already there.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from lwim.interp.description_form import CONTROL_SENTENCE, split_prompt

VOICES = ("af_heart", "am_michael")
KOKORO_RATE = 24_000
REPO = "hexgrad/Kokoro-82M"


def voice_of(item_id):
    """The voice of an item: stable across runs and machines."""
    return VOICES[hashlib.sha256(item_id.encode()).digest()[0] % len(VOICES)]


def speak(pipeline, text, voice):
    chunks = [np.asarray(audio, dtype=np.float32) for _, _, audio in pipeline(text, voice=voice)]
    return np.concatenate(chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from kokoro import KPipeline

    pipeline = KPipeline(lang_code="a", repo_id=REPO)
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(f"control_{voice}", voice, CONTROL_SENTENCE) for voice in VOICES]
    for line in args.items.read_text().splitlines():
        item = json.loads(line)
        if item["condition"] in ("faithful", "adversarial"):
            description, _ = split_prompt(item["text"])
            jobs.append((item["item_id"], voice_of(item["item_id"]), description))

    index = []
    for name, voice, text in jobs:
        path = args.out / f"{name}.wav"
        if not path.exists():
            sf.write(path, speak(pipeline, text, voice), KOKORO_RATE)
        seconds = sf.info(path).duration
        index.append(
            {"item_id": name, "voice": voice, "text": text, "file": path.name, "seconds": seconds}
        )
    with (args.out / "index.jsonl").open("w") as handle:
        for row in index:
            handle.write(json.dumps(row) + "\n")
    lengths = [row["seconds"] for row in index]
    print(f"{len(index)} files in {args.out} | {min(lengths):.1f} to {max(lengths):.1f} s")


if __name__ == "__main__":
    main()
