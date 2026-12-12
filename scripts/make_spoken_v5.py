"""Speak the sentences of `speech_jobs.jsonl` (v5 build) with Kokoro-82M, one FLAC each at 16 kHz.

Kokoro is not a project dependency; it runs in an environment layered over the project's:

    uv run --with kokoro python scripts/make_spoken_v5.py --data data/ft/v5_dev

Reads <data>/speech_jobs.jsonl (`speech_path`, `voice`, `text`) and writes the files at
<data>/<speech_path> (so <data>/speech/<id>.flac) plus <data>/speech/index.jsonl with item id (the
file name without extension), voice, text, file name and duration, the format that
`scripts/check_spoken_descriptions.py` reads. A second run skips the files already there; each
file is written to a temporary name in its folder and renamed, so an interrupted run leaves no
truncated FLAC to skip (leftover `.partial` files are overwritten). Once per run it writes
<data>/speech/kokoro.json with the repo id and the installed `kokoro` version. Before
synthesizing, it fails if any voice of the jobs does not load in Kokoro.
"""

import argparse
import importlib.metadata
import json
import os
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

KOKORO_RATE = 24_000
TARGET_RATE = 16_000
REPO = "hexgrad/Kokoro-82M"


def speak(pipeline, text, voice):
    """The sentence as mono float32 at 16 kHz."""
    chunks = [np.asarray(audio, dtype=np.float32) for _, _, audio in pipeline(text, voice=voice)]
    audio = np.concatenate(chunks)
    return librosa.resample(audio, orig_sr=KOKORO_RATE, target_sr=TARGET_RATE).astype(np.float32)


def write_flac(path, audio):
    """Write `audio` to `path` through a temporary file in the same folder, so `path` is either
    absent or complete."""
    partial = path.with_name(path.name + ".partial")
    sf.write(partial, audio, TARGET_RATE, format="FLAC")
    os.replace(partial, path)


def check_voices(pipeline, voices):
    """Fail, naming every voice that does not load, before any synthesis."""
    broken = []
    for voice in sorted(voices):
        try:
            pipeline.load_voice(voice)
        except Exception as error:  # noqa: BLE001  download or lookup failures differ by backend
            broken.append(f"{voice} ({type(error).__name__}: {error})")
    if broken:
        raise SystemExit("voices that do not load in Kokoro: " + "; ".join(broken))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()

    jobs = [
        json.loads(line)
        for line in (args.data / "speech_jobs.jsonl").read_text().splitlines()
        if line.strip()
    ]
    from kokoro import KPipeline

    pipeline = KPipeline(lang_code="a", repo_id=REPO)
    check_voices(pipeline, {job["voice"] for job in jobs})
    (args.data / "speech").mkdir(parents=True, exist_ok=True)
    (args.data / "speech" / "kokoro.json").write_text(
        json.dumps({"repo_id": REPO, "kokoro": importlib.metadata.version("kokoro")}, indent=2)
        + "\n"
    )

    start = time.time()
    index = []
    for count, job in enumerate(jobs, 1):
        path = args.data / job["speech_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            write_flac(path, speak(pipeline, job["text"], job["voice"]))
        index.append(
            {
                "item_id": path.stem,
                "voice": job["voice"],
                "text": job["text"],
                "file": path.name,
                "seconds": sf.info(path).duration,
            }
        )
        if count % 500 == 0:
            print(f"{count}/{len(jobs)} | {time.time() - start:.0f} s", flush=True)
    with (args.data / "speech" / "index.jsonl").open("w") as handle:
        for row in index:
            handle.write(json.dumps(row) + "\n")
    lengths = [row["seconds"] for row in index]
    print(
        f"{len(index)} files in {args.data / 'speech'} | {min(lengths):.1f} to {max(lengths):.1f} s"
        f" | {time.time() - start:.0f} s"
    )


if __name__ == "__main__":
    main()
