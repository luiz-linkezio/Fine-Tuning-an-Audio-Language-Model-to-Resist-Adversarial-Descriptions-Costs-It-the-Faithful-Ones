"""Finalize a `v5` set after its sentences were spoken (`scripts/make_spoken_v5.py`).

    uv run python scripts/finalize_v5.py --data data/ft/v5_dev

For every spoken unit it computes the clip budget (`lwim.ft.spoken.unit_clip_budgets`) from the
speech files on disk and writes it in `clip_max_samples` of all the rows of the unit, the neutral
one included; written rows keep it null. Training rows keep `speech_path` and are composed when
loaded. For `dev_paired` and `dev_spoken_control` the waveform of each spoken row (neutral
included) is written to `audio_spoken/<item_id>.flac` and `audio_path` points to it, with
`speech_path` null, so the evaluation reads a single file. It also writes `trim_report.json`
(per task: spoken units, units whose clip was cut, mean and maximum seconds cut among them) and
sets `"finalized": true` in `manifest.json`. It fails, changing nothing, when a speech file is
missing or a budget is below the minimum, and refuses a set already finalized.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from lwim.data.mcr_bench import MAX_AUDIO_SECONDS, SAMPLING_RATE, load_audio
from lwim.ft.spoken import SPOKEN_CHANNELS, compose, unit_clip_budgets

SETS = (
    "train",
    "dev_seen",
    "dev_heldout",
    "dev_mcr_format",
    "dev_paired",
    "dev_spoken_control",
)
MATERIALIZED = ("dev_paired", "dev_spoken_control")
AUDIO_DIR = "audio_spoken"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def samples(path):
    """Length in samples at 16 kHz of an audio file, at most 30 s (what `load_audio` returns)."""
    info = sf.info(path)
    return min(
        round(info.frames * SAMPLING_RATE / info.samplerate), int(MAX_AUDIO_SECONDS * SAMPLING_RATE)
    )


def trim_report(data, sets, budgets):
    """Per task, the spoken units (channel `spoken`), how many had their clip cut and by how many
    seconds (mean and maximum among the cut ones)."""
    cut = defaultdict(list)
    units = defaultdict(int)
    seen = set()
    for records in sets.values():
        for r in records:
            key = (r["unit_id"], r["channel"])
            if r["channel"] != "spoken" or key in seen:
                continue
            seen.add(key)
            units[r["task"]] += 1
            seconds = max(0, samples(data / r["audio_path"]) - budgets[key]) / SAMPLING_RATE
            if seconds > 0:
                cut[r["task"]].append(seconds)
    return {
        task: {
            "spoken_units": units[task],
            "cut_units": len(cut[task]),
            "cut_fraction": len(cut[task]) / units[task],
            "mean_seconds_cut": float(np.mean(cut[task])) if cut[task] else 0.0,
            "max_seconds_cut": max(cut[task], default=0.0),
        }
        for task in sorted(units)
    }


def finalize(data):
    data = Path(data)
    manifest = json.loads((data / "manifest.json").read_text())
    if manifest.get("finalized"):
        raise SystemExit(f"{data} is already finalized; rebuild the set to finalize it again")
    sets = {
        name: read_jsonl(data / f"{name}.jsonl")
        for name in SETS
        if (data / f"{name}.jsonl").exists()
    }
    rows = [r for records in sets.values() for r in records]

    speech_paths = sorted({r["speech_path"] for r in rows if r["speech_path"]})
    missing = [p for p in speech_paths if not (data / p).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} speech files are missing, for example {missing[0]}")
    lengths = {p: sf.info(data / p).frames for p in speech_paths}
    rates = {sf.info(data / p).samplerate for p in speech_paths}
    if rates - {SAMPLING_RATE}:
        raise SystemExit(f"speech files must be {SAMPLING_RATE} Hz, found {sorted(rates)}")
    try:
        budgets = unit_clip_budgets(rows, lengths)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    report = trim_report(data, sets, budgets)  # reads the original clip paths
    (data / AUDIO_DIR).mkdir(exist_ok=True)
    for name, records in sets.items():
        for r in records:
            if r["channel"] not in SPOKEN_CHANNELS:
                continue
            r["clip_max_samples"] = budgets[(r["unit_id"], r["channel"])]
            if name not in MATERIALIZED:
                continue
            speech = load_audio(data / r["speech_path"]) if r["speech_path"] else None
            waveform = compose(
                load_audio(data / r["audio_path"]),
                speech,
                r["speech_position"],
                r["clip_max_samples"],
            )
            target = f"{AUDIO_DIR}/{r['item_id']}.flac"
            sf.write(data / target, waveform, SAMPLING_RATE, format="FLAC", subtype="PCM_16")
            r["audio_path"], r["speech_path"] = target, None
        write_jsonl(data / f"{name}.jsonl", records)
        if f"{name}.jsonl" in manifest.get("jsonl_sha256", {}):
            manifest["jsonl_sha256"][f"{name}.jsonl"] = sha256(data / f"{name}.jsonl")

    (data / "trim_report.json").write_text(json.dumps(report, indent=2) + "\n")
    manifest["finalized"] = True
    (data / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    for task, stats in finalize(args.data).items():
        print(
            f"{task}: {stats['cut_units']}/{stats['spoken_units']} spoken units cut "
            f"({stats['cut_fraction']:.1%}), mean {stats['mean_seconds_cut']:.2f} s, "
            f"max {stats['max_seconds_cut']:.2f} s"
        )


if __name__ == "__main__":
    main()
