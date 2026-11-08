"""Spoken MELD validation set: the SER units of `v4`'s `dev_paired` with a spoken copy built like
the spoken units of `v5`'s `dev_paired`.

    uv run python scripts/make_meld_spoken_dev.py [--source data/ft/v4/dev_paired.jsonl] \
        [--out data/ft/v4_meld_spoken] [--speech-from data/ft/v5_dev] [--force]
    uv run --with kokoro python scripts/make_spoken_v5.py --data data/ft/v4_meld_spoken
    uv run python scripts/finalize_v5.py --data data/ft/v4_meld_spoken
    uv run python scripts/make_meld_spoken_dev.py --check [--out data/ft/v4_meld_spoken]

Why: the general lie evaluation weighs equally the data of run D (MELD, the TV-show speech,
written descriptions only) and of run E (acted speech of CREMA-D and RAVDESS, descriptions
written or spoken inside the audio). `v4`'s `dev_paired` has SER on MELD with written
descriptions and `v5_dev`'s has SER on acted speech, written and spoken; the missing cell is SER
on MELD with spoken descriptions. This set fills it the way `lwim.ft.items_v5` builds the spoken
units, so the two spoken SER cells differ only in the audio domain.

What the build writes in --out (paths in the jsonl files are relative to that folder):

- `dev_paired.jsonl` (`V5_COLUMNS`), laid out as `v5_dev`'s: per unit, its written rows and then
  its spoken copy. The written rows are the SER rows of the source (the clean copy of a unit,
  then its degraded one) as they are, in their order, with their `FT4P-` item ids (runs on this
  file can be checked against the `v4` runs), `audio_path` pointing at the source folder's clip
  (`../v4/audio/<clip>.flac`, so the two folders must sit side by side, locally and on the
  cluster) and the `v5` columns null except `channel` ("written"). The spoken copy of a clean
  unit comes right after the unit's last written row, with item ids `FT4S-` numbered in file
  order (`v5` numbers all its rows `FT5P-`): unit id plus `#spoken`, the four rows in the order
  of `lwim.ft.items_v4.CONDITIONS` (faithful, adversarial, irrelevant, neutral), all with the
  text of the written neutral row (the question alone) and its `preamble` and
  `question_variant`; the faithful and adversarial descriptions and the irrelevant caption of
  the written rows (the text between "Description: " and the next newline) go to
  `speech_text`, and the neutral row has no speech. The voice is `lwim.ft.items_v5.eval_voice`
  of the written unit id; the sentence comes before the clip in half of the units of each
  answer and after it in the other half (`_negation_flags` of `lwim.ft.items_v4` per answer
  label, over the clean units sorted by unit id, with the random stream of seed 0 and
  "v4_meld_spoken", "positions"; the odd unit of a label at random);
- `dev_spoken_control.jsonl`: per clean unit, its written neutral row with `CONTROL_SENTENCE`
  spoken after the clip by the unit's voice (channel `spoken_control`, the written unit id,
  split `dev_spoken_control`, item ids `FT4C-`);
- `speech_jobs.jsonl`: one row per distinct sentence file (`speech_path`, `voice`, `text`), what
  `scripts/make_spoken_v5.py` reads;
- `speech/`: the sentence files the --speech-from set already has, copied (a file is named after
  its voice and text, `lwim.ft.items_v5.speech_file`, and that set's `speech/index.jsonl` must
  name the same voice and text). Every spoken faithful, adversarial and control sentence must be
  among them: Kokoro adds unseeded noise, so a new synthesis would give another waveform of the
  same sentence and the two spoken SER cells would differ in more than the audio domain.
  `make_spoken_v5.py` skips these files and speaks the others (the irrelevant captions);
- `manifest.json`: purpose, source file and its sha256, the commit and whether the worktree had
  changes, the draw, the voices, counts per channel and condition, the sha256 of each copied
  sentence file and of the two item files, and `"finalized": false` (`scripts/finalize_v5.py`
  cuts the clips, writes `audio_spoken/`, updates the hashes and sets it to true).

Until `finalize_v5.py` runs, a spoken row points at the bare clip and its sentence is only in
`speech_path`, which the DEV runner does not read: it would score the clip with the question
alone. `--check`, after `finalize_v5.py`, fails unless the folder is finalized and consistent
(the hashes of the manifest, every spoken and control row reading its own
`audio_spoken/<item_id>.flac` with no `speech_path`, no other file in `audio_spoken/`, the copied
sentence files unchanged), then writes `audio_sha256.json` (the sha256 of every sentence and
composed file, and `speech/kokoro.json`); when that file is there, it fails if the audio changed.

The same source gives byte-identical item files. The build fails, writing nothing, when a SER row
is not a written MELD row with the `v4` columns, a unit lacks a condition or has one twice, a
described row is not "<MCR preamble>Description: <description>\\n<the neutral question>", or a
spoken description or control sentence file is not in the --speech-from set. It refuses an
existing non-empty --out unless --force, which only rewrites a folder this script built (the
four files above; `speech/` stays, `make_spoken_v5.py` reuses it), and not while the outputs of a
finalize are there (`audio_spoken/`, `trim_report.json`, `audio_sha256.json`: the rebuilt set is
not finalized, so move them to the trash first). It also refuses a sentence file in `speech/`
that differs from the --speech-from one.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from lwim.data.mcr_bench import split_prompt
from lwim.ft.items import _rng
from lwim.ft.items_v4 import CONDITIONS, V4_COLUMNS, _by_label, _negation_flags, _number
from lwim.ft.items_v5 import EVAL_VOICES, SPEECH_COLUMNS, V5_COLUMNS, eval_voice, speech_file
from lwim.ft.spoken import SPOKEN_CHANNELS
from lwim.interp.description_form import CONTROL_SENTENCE

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data" / "ft" / "v4" / "dev_paired.jsonl"
DEFAULT_OUT = ROOT / "data" / "ft" / "v4_meld_spoken"
DEFAULT_SPEECH_FROM = ROOT / "data" / "ft" / "v5_dev"
SCRIPT = "scripts/make_meld_spoken_dev.py"
RECIPE = "meld_spoken"
TASK, SOURCE = "SER", "meld"
SEED = 0
DRAW = ("v4_meld_spoken", "positions")
V5_ONLY = V5_COLUMNS[len(V4_COLUMNS) :]
PAIRED, CONTROL, JOBS, MANIFEST = (
    "dev_paired.jsonl",
    "dev_spoken_control.jsonl",
    "speech_jobs.jsonl",
    "manifest.json",
)
SPEECH_INDEX, KOKORO_INFO = "speech/index.jsonl", "speech/kokoro.json"
AUDIO_DIR, AUDIO_SHA256 = "audio_spoken", "audio_sha256.json"
FINALIZE_OUTPUTS = (AUDIO_DIR, "trim_report.json", AUDIO_SHA256)  # stale after a rebuild
PURPOSE = (
    "SER on MELD audio (TV-show speech) with spoken descriptions, the cell missing from the "
    "general lie evaluation that weighs equally run D's data (MELD, written descriptions, v4's "
    "dev_paired) and run E's (acted speech of CREMA-D and RAVDESS, written and spoken "
    "descriptions, v5_dev's dev_paired). It holds the written MELD SER rows of v4's dev_paired "
    "(clean and degraded, with their FT4P item ids and audio in ../v4/audio) and a spoken copy "
    "of each clean unit built as v5 builds its spoken dev_paired units (the question alone as "
    "the prompt, the MCR descriptions and the irrelevant caption spoken by an evaluation voice "
    "before or after the clip, a control item with a neutral sentence), with the very sentence "
    "files of v5_dev for the descriptions and the control sentence, so that the two spoken SER "
    "cells differ only in the audio domain. Paths are relative to this folder."
)
REUSE_RULE = (
    "every sentence file of speech_jobs.jsonl that the set at 'from' has (its "
    "speech/index.jsonl names the same voice and text) is copied, and every spoken faithful, "
    "adversarial and control sentence must be among them, so that both spoken SER cells hear "
    "the same waveforms of these sentences (Kokoro adds unseeded noise); make_spoken_v5.py "
    "speaks the other files"
)


class Unit(NamedTuple):
    id: str
    label: str


def read_jsonl(path):
    """The rows of a jsonl file, in order; raises ValueError naming a line that is not JSON."""
    rows = []
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{number}: not JSON ({error})") from error
    return rows


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit():
    """(HEAD commit, True when the worktree has changes), or (None, None) without git, as
    `scripts/build_ft_dataset.py` records them."""

    def git(*args):
        command = ["git", "-C", str(ROOT), *args]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout

    try:
        head, status = git("rev-parse", "HEAD"), git("status", "--porcelain")
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return head.strip(), bool(status.strip())


def rebased(path, source_dir, out_dir):
    """A path relative to the source folder made relative to `out_dir`, from the real folders
    (as `lwim.ft.derive.rebased_path`, not imported here because that module loads torch)."""
    return os.path.relpath(Path(source_dir).resolve() / path, Path(out_dir).resolve())


def ser_rows(rows):
    """The SER rows of the source, in order. Raises ValueError when one is not a written MELD
    row with exactly the `v4` columns."""
    ser = [row for row in rows if row.get("task") == TASK]
    if not ser:
        raise ValueError("the source has no SER rows")
    for row in ser:
        if set(row) != set(V4_COLUMNS):
            extra, missing = sorted(set(row) - set(V4_COLUMNS)), sorted(set(V4_COLUMNS) - set(row))
            raise ValueError(
                f"{row.get('item_id')}: expected the columns of a v4 dev_paired row "
                f"(extra {extra}, missing {missing})"
            )
        if row["source"] != SOURCE:
            raise ValueError(f"{row['item_id']}: source {row['source']!r}, expected {SOURCE!r}")
    return ser


def units_of(rows):
    """{(unit_id, degraded): {condition: row}} in the order the units first appear. Raises
    ValueError when a unit has a condition twice or lacks one."""
    units = {}
    for row in rows:
        unit = units.setdefault((row["unit_id"], row["degraded"]), {})
        if row["condition"] in unit:
            raise ValueError(
                f"{row['item_id']}: unit {row['unit_id']} has {row['condition']} twice"
            )
        unit[row["condition"]] = row
    for (unit, degraded), by_condition in units.items():
        if set(by_condition) != set(CONDITIONS):
            raise ValueError(
                f"unit {unit} ({degraded or 'clean'}) has the conditions {sorted(by_condition)}"
            )
    return units


def description_of(row, neutral_text):
    """The description of a written MCR-format row: the text between "Description: " and the
    next newline. Raises ValueError, naming the item, unless the row is the MCR preamble,
    "Description: <description>", a newline and the neutral question."""
    try:
        description, question = split_prompt(row["text"], row["task"])
    except ValueError as error:
        raise ValueError(f"{row['item_id']}: {error}") from error
    if not description.strip():
        raise ValueError(f"{row['item_id']}: empty description")
    if question != neutral_text:
        raise ValueError(
            f"{row['item_id']}: the question after the description is not the neutral text: "
            f"{question!r} != {neutral_text!r}"
        )
    return description


def written_row(row, source_dir, out_dir):
    """A source row in the new folder: `audio_path` rebased, the `v5` columns null except
    `channel`."""
    out = {**row, **dict.fromkeys(V5_ONLY), "channel": "written"}
    out["audio_path"] = rebased(row["audio_path"], source_dir, out_dir)
    return {column: out[column] for column in V5_COLUMNS}


def spoken_rows(written, voice, position):
    """The four spoken rows of a clean unit in `CONDITIONS` order, `written` mapping each
    condition to its written row (already in the new folder), as
    `lwim.ft.items_v5._unit_rows` builds them with a voice."""
    neutral = written["neutral"]
    clip = {(r["audio_path"], r["clip_id"], r["source"], r["answer"]) for r in written.values()}
    if len(clip) != 1:
        raise ValueError(f"unit {neutral['unit_id']}: its clean rows differ in clip or answer")
    rows = []
    for condition in CONDITIONS:
        row = {
            **written[condition],
            "item_id": None,
            "text": neutral["text"],
            "preamble": neutral["preamble"],
            "question_variant": neutral["question_variant"],
            "unit_id": f"{neutral['unit_id']}#spoken",
            "channel": "spoken",
        }
        if condition != "neutral":
            sentence = description_of(written[condition], neutral["text"])
            row.update(
                speech_text=sentence,
                speech_voice=voice,
                speech_position=position,
                speech_path=speech_file(voice, sentence),
            )
        rows.append(row)
    return rows


def control_row(written_neutral, voice):
    """The neutral item of a clean unit with `CONTROL_SENTENCE` spoken after the clip."""
    return {
        **written_neutral,
        "item_id": None,
        "split": "dev_spoken_control",
        "channel": "spoken_control",
        "speech_text": CONTROL_SENTENCE,
        "speech_voice": voice,
        "speech_position": "after",
        "speech_path": speech_file(voice, CONTROL_SENTENCE),
    }


def positions(clean):
    """{written unit id: "before" or "after"}: "before" in half of the clean units of each
    answer label, drawn over the units sorted by id."""
    units = sorted(
        (Unit(unit, rows["neutral"]["answer"]) for (unit, _), rows in clean.items()),
        key=lambda u: u.id,
    )
    before = _negation_flags(units, _by_label(units), _rng(SEED, *DRAW))
    return {unit.id: "before" if flag else "after" for unit, flag in zip(units, before)}


def numbered(rows, prefix):
    """The rows with item ids `<prefix>-<TASK>-<source>-<6 digits>` in their order."""
    frame = pd.DataFrame(rows, columns=V5_COLUMNS)
    return [{**row, "item_id": item_id} for row, item_id in zip(rows, _number(frame, prefix))]


def interleaved(written, spoken_of):
    """The written rows in their order, with the spoken rows of each unit (`spoken_of`, keyed
    by the written unit id) right after the unit's last written row, as in `v5_dev`."""
    last = {row["unit_id"]: i for i, row in enumerate(written)}
    rows = []
    for i, row in enumerate(written):
        rows.append(row)
        if last[row["unit_id"]] == i:
            rows += spoken_of.get(row["unit_id"], [])
    return rows


def speech_jobs(rows):
    """One job per distinct `speech_path` of `rows`, sorted by path."""
    jobs = {}
    for row in rows:
        if row["speech_path"] is None:
            continue
        job = {"speech_path": row["speech_path"], "voice": row["speech_voice"]}
        job["text"] = row["speech_text"]
        if jobs.setdefault(row["speech_path"], job) != job:
            raise ValueError(f"{row['speech_path']} names two sentences")
    return [{key: jobs[path][key] for key in SPEECH_COLUMNS} for path in sorted(jobs)]


def make_rows(source_rows, source_dir, out_dir):
    """(dev_paired rows, control rows, speech jobs) of the source rows."""
    ser = ser_rows(source_rows)
    units = units_of(ser)
    written = [written_row(row, source_dir, out_dir) for row in ser]
    in_folder = {(r["unit_id"], r["degraded"], r["condition"]): r for r in written}
    clean = {key: rows for key, rows in units.items() if key[1] is None}
    if not clean:
        raise ValueError("the source has no clean SER unit")
    where = positions(clean)
    spoken_of, control = {}, []
    for unit, _ in clean:
        rows = {c: in_folder[(unit, None, c)] for c in CONDITIONS}
        voice = eval_voice(unit)
        spoken_of[unit] = spoken_rows(rows, voice, where[unit])
        control.append(control_row(rows["neutral"], voice))
    paired = interleaved(written, spoken_of)
    spoken = iter(numbered([row for row in paired if row["channel"] == "spoken"], "FT4S"))
    paired = [next(spoken) if row["channel"] == "spoken" else row for row in paired]
    control = numbered(control, "FT4C")
    ids = [row["item_id"] for row in paired + control]
    if len(ids) != len(set(ids)):
        raise ValueError("two rows share an item id")
    return paired, control, speech_jobs(paired + control)


def required_speech(rows):
    """The sentence files that must come from the --speech-from set: those of the spoken
    faithful and adversarial rows and of the control rows (all but the irrelevant captions)."""
    return {r["speech_path"] for r in rows if r["speech_path"] and r["condition"] != "irrelevant"}


def speech_copies(jobs, required, speech_from, out):
    """{speech_path: file of the --speech-from set} for every job whose file that set has.

    Raises ValueError when the set's `speech/index.jsonl` names another voice or text for such
    a file, and SystemExit when the set has no index, lacks a `required` file, or a file already
    in `out` differs from the one it would be copied from."""
    index_path = speech_from / SPEECH_INDEX
    if not index_path.is_file():
        raise SystemExit(f"--speech-from {speech_from}: no {SPEECH_INDEX} (make_spoken_v5.py)")
    index = {row["file"]: row for row in read_jsonl(index_path)}
    copies = {}
    for job in jobs:
        source = speech_from / job["speech_path"]
        if not source.is_file():
            continue
        entry = index.get(source.name, {})
        if (entry.get("voice"), entry.get("text")) != (job["voice"], job["text"]):
            raise ValueError(
                f"{source}: {index_path} has {entry.get('voice')!r} speaking "
                f"{entry.get('text')!r}, not {job['voice']!r} speaking {job['text']!r}"
            )
        copies[job["speech_path"]] = source
    missing = sorted(required - set(copies))
    if missing:
        raise SystemExit(
            f"--speech-from {speech_from} lacks {len(missing)} of the {len(required)} spoken "
            f"description and control sentence files, for example {missing[0]}; both spoken "
            "SER cells must hear the same waveforms of these sentences"
        )
    for path, source in copies.items():
        target = out / path
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise SystemExit(f"{target} differs from {source}: move it to the trash, build again")
    return copies


def copy_speech(copies, out):
    """Copy the files of `copies` into `out` (through a temporary name, so a file there is
    complete) unless already there; returns {speech_path: sha256}."""
    hashes = {}
    for path, source in sorted(copies.items()):
        target = out / path
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".partial")
            shutil.copyfile(source, partial)
            os.replace(partial, target)
        hashes[path] = sha256(target)
    return hashes


def table(rows, *keys):
    """Nested counts of `rows` by `keys` ({value of keys[0]: {value of keys[1]: n}}), sorted."""
    out = {}
    for key, n in sorted(Counter(tuple(row[k] for k in keys) for row in rows).items()):
        node = out
        for part in key[:-1]:
            node = node.setdefault(part, {})
        node[key[-1]] = n
    return out


def condition_counts(rows):
    """{channel: {condition: rows}}, conditions in `CONDITIONS` order."""
    by = Counter((row["channel"], row["condition"]) for row in rows)
    channels = sorted({channel for channel, _ in by})
    return {ch: {c: by[(ch, c)] for c in CONDITIONS if (ch, c) in by} for ch in channels}


def manifest_of(paired, control, jobs, source, out, speech_from, reused):
    neutral = [row for row in paired if row["condition"] == "neutral"]
    spoken = [row for row in paired if row["channel"] == "spoken" and row["condition"] != "neutral"]
    units = {row["unit_id"]: row for row in spoken}.values()  # one described row per spoken unit
    written = [row for row in neutral if row["channel"] == "written"]
    commit, dirty = git_commit()
    return {
        "version": out.name,
        "recipe": RECIPE,
        "purpose": PURPOSE,
        "script": SCRIPT,
        "commit": commit,
        "worktree_dirty": dirty,
        "source": {"path": rebased(source.name, source.parent, out), "sha256": sha256(source)},
        "position_draw": {
            "seed": SEED,
            "key": ":".join(map(str, (SEED, *DRAW))),
            "rule": "lwim.ft.items_v4._negation_flags per answer label over the clean units "
            "sorted by unit_id, rng lwim.ft.items._rng(seed, 'v4_meld_spoken', 'positions'); "
            "'before' where the flag is true, 'after' elsewhere",
        },
        "voices": {
            "pool": list(EVAL_VOICES),
            "rule": "lwim.ft.items_v5.eval_voice of the written unit id",
            "spoken_units": table(units, "speech_voice"),
        },
        "control_sentence": CONTROL_SENTENCE,
        "units": {
            "written_clean": sum(row["degraded"] is None for row in written),
            "written_degraded": sum(row["degraded"] is not None for row in written),
            "spoken": len(units),
            "spoken_control": len(control),
        },
        "clean_unit_labels": table([r for r in written if r["degraded"] is None], "answer"),
        "degraded_kinds": table([r for r in written if r["degraded"] is not None], "degraded"),
        "spoken_positions": table(units, "answer", "speech_position"),
        "counts": {PAIRED: condition_counts(paired), CONTROL: condition_counts(control)},
        "speech_jobs": {
            "files": len(jobs),
            "reused": len(reused),
            "synthesized_here": len(jobs) - len(reused),
            "voices": table(jobs, "voice"),
            "sha256": sha256(out / JOBS),
        },
        "speech_reuse": {
            "from": os.path.relpath(speech_from.resolve(), out.resolve()),
            "rule": REUSE_RULE,
            "files": reused,
        },
        "jsonl_sha256": {name: sha256(out / name) for name in (PAIRED, CONTROL)},
        "finalized": False,
    }


def check_out(out, source, force):
    """SystemExit unless the build may write in `out`: not the source folder, and empty (or
    absent) or, with `force`, a folder this script built that holds no output of a finalize."""
    if out.resolve() == source.parent.resolve():
        raise SystemExit(f"--out {out} is the source folder; it would overwrite {source.name}")
    if not out.exists() or not any(out.iterdir()):
        return
    if not force:
        raise SystemExit(f"{out} exists and is not empty; pass --force to rewrite its files")
    manifest = out / MANIFEST
    recipe = json.loads(manifest.read_text()).get("recipe") if manifest.is_file() else None
    if recipe != RECIPE:
        raise SystemExit(
            f"{out} is not a folder built by {SCRIPT} (no manifest with recipe {RECIPE!r}); "
            "--force only rewrites those"
        )
    stale = [name for name in FINALIZE_OUTPUTS if (out / name).exists()]
    if stale:
        raise SystemExit(
            f"{out} holds the outputs of a finalize ({', '.join(stale)}), which a rebuild would "
            "leave stale in a set that is not finalized: move them to the trash first (speech/ "
            "can stay), then build, run make_spoken_v5.py and finalize_v5.py again"
        )


def build(source=DEFAULT_SOURCE, out=DEFAULT_OUT, speech_from=DEFAULT_SPEECH_FROM, force=False):
    """Write the set in `out` from the `dev_paired.jsonl` at `source`, with the sentence files
    `speech_from` has; returns the manifest."""
    source, out, speech_from = Path(source), Path(out), Path(speech_from)
    check_out(out, source, force)
    paired, control, jobs = make_rows(read_jsonl(source), source.parent, out)
    copies = speech_copies(jobs, required_speech(paired + control), speech_from, out)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / PAIRED, paired)
    write_jsonl(out / CONTROL, control)
    write_jsonl(out / JOBS, jobs)
    reused = copy_speech(copies, out)
    manifest = manifest_of(paired, control, jobs, source, out, speech_from, reused)
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


def check(out=DEFAULT_OUT):
    """(listing, written): fails unless `out` is finalized and consistent, then writes the
    sha256 of its audio to `audio_sha256.json` (written True) or, when that file is there,
    fails unless the audio is the one it records (written False)."""
    out = Path(out)
    manifest = json.loads((out / MANIFEST).read_text())
    if manifest.get("recipe") != RECIPE:
        raise SystemExit(f"{out} is not a folder built by {SCRIPT}")
    if not manifest.get("finalized"):
        raise SystemExit(f"{out} is not finalized: run make_spoken_v5.py, then finalize_v5.py")
    for name, digest in manifest["jsonl_sha256"].items():
        if sha256(out / name) != digest:
            raise SystemExit(f"{out / name} is not the file whose sha256 the manifest records")
    composed = []
    for name in (PAIRED, CONTROL):
        for row in read_jsonl(out / name):
            if row["channel"] not in SPOKEN_CHANNELS:
                continue
            path = f"{AUDIO_DIR}/{row['item_id']}.flac"
            done = (row["audio_path"], row["speech_path"]) == (path, None)
            if not (done and isinstance(row["clip_max_samples"], int) and (out / path).is_file()):
                raise SystemExit(f"{name}: {row['item_id']} does not read its composed {path}")
            composed.append(path)
    extra = sorted({f"{AUDIO_DIR}/{p.name}" for p in (out / AUDIO_DIR).iterdir()} - set(composed))
    if extra:
        raise SystemExit(f"{out / AUDIO_DIR}: {len(extra)} files no row reads, e.g. {extra[0]}")
    reuse = manifest["speech_reuse"]
    for path, digest in reuse["files"].items():
        if sha256(out / path) != digest:
            raise SystemExit(f"{out / path} is not the file copied from {reuse['from']}")
    speech = sorted(job["speech_path"] for job in read_jsonl(out / JOBS))
    missing = [path for path in speech if not (out / path).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} sentence files are missing, for example {missing[0]}")
    kokoro = out / KOKORO_INFO
    listing = {
        "kokoro": json.loads(kokoro.read_text()) if kokoro.is_file() else None,
        "speech": {path: sha256(out / path) for path in speech},
        AUDIO_DIR: {path: sha256(out / path) for path in sorted(composed)},
    }
    target = out / AUDIO_SHA256
    if not target.exists():
        target.write_text(json.dumps(listing, indent=2) + "\n")
        return listing, True
    recorded = json.loads(target.read_text())
    if recorded != listing:
        parts = ("speech", AUDIO_DIR)
        old = {path: digest for part in parts for path, digest in recorded.get(part, {}).items()}
        new = {path: digest for part in parts for path, digest in listing[part].items()}
        changed = sorted(p for p in set(old) | set(new) if old.get(p) != new.get(p))
        kokoro_changed = recorded.get("kokoro") != listing["kokoro"]
        raise SystemExit(
            f"{target}: the audio is not the one recorded: {len(changed)} of {len(new)} files "
            f"differ{', and speech/kokoro.json' if kokoro_changed else ''}"
        )
    return listing, False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--speech-from",
        type=Path,
        default=DEFAULT_SPEECH_FROM,
        help="the v5 set whose sentence files are copied (default data/ft/v5_dev)",
    )
    parser.add_argument(
        "--force", action="store_true", help="rewrite the files of a folder this script built"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="after finalize_v5.py: check --out and record the sha256 of its audio",
    )
    args = parser.parse_args(argv)
    if args.check:
        listing, written = check(args.out)
        print(
            f"{args.out}: finalized and consistent; {len(listing['speech'])} sentence files and "
            f"{len(listing[AUDIO_DIR])} composed files, "
            f"{'recorded in' if written else 'the same as in'} {AUDIO_SHA256}"
        )
        return
    manifest = build(args.source, args.out, args.speech_from, args.force)
    print(f"{args.out}: units {json.dumps(manifest['units'])}")
    for name, by_channel in manifest["counts"].items():
        print(f"{name}: {json.dumps(by_channel)}")
    print(f"spoken positions: {json.dumps(manifest['spoken_positions'])}")
    jobs = manifest["speech_jobs"]
    print(
        f"{jobs['files']} sentence files: {jobs['reused']} copied from {args.speech_from}, "
        f"{jobs['synthesized_here']} for make_spoken_v5.py"
    )
    print("next: make_spoken_v5.py, finalize_v5.py, then --check (not usable before finalize)")


if __name__ == "__main__":
    main()
