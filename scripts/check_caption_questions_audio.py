"""Automatic audio check of the caption-question bank (D39, replaces the listening check of D38).

The caption questions were written from the Clotho captions without hearing the audio, so a
"no" label rests on the captions not citing a sound, which does not prove the sound is absent.
This script runs an AudioSet tagger on every clip of the bank and drops the "no" questions whose
sound the tagger hears:

- tagger: the Audio Spectrogram Transformer fine-tuned on AudioSet (`MODEL`, commit `REVISION`,
  527 classes, sigmoid outputs); each clip, mono 16 kHz and not cut, is split into windows of
  10.24 s with a hop of 5 s covering the whole clip (a clip shorter than a window is one window),
  and a class's clip score is its maximum over the windows (cached in `<out>/clip_scores.npz`);
- the map `resources/ft/text_bank/aqa_caption_audioset_map.json` gives, for every distinct "no"
  question and for the "yes" questions that map unambiguously, the AudioSet classes that would
  count as "that sound is present" (`null`: no class names the source); the score of a question
  is the maximum of its clip's scores over those classes;
- the threshold `T` is the 10th percentile (numpy linear interpolation) of the scores of the
  mapped "yes" questions, sounds that at least 3 of the 5 captions cite: the tagger detects 90%
  of present sounds at `T`. A mapped "no" question with a score >= `T` is dropped; "yes"
  questions and unmapped "no" questions are always kept.

It writes `<out>/report.md`, the check record `resources/ft/text_bank/aqa_caption_audio_check.json`
(model, commit, threshold, the sha256 of the bank before and after, every verdict) and rewrites
the question bank and its pair bank without the dropped questions (same rows, same order), after
checking both with `validate_caption_questions` and `validate_pair_rows`. Git keeps the
unfiltered banks.

    uv run python -I scripts/check_caption_questions_audio.py
"""

import argparse
import hashlib
import json
from itertools import pairwise
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
TEXT_BANK = REPO / "resources" / "ft" / "text_bank"
MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
REVISION = "f826b80d28226b62986cc218e5cec390b1096902"
SAMPLING_RATE = 16_000
WINDOW_SECONDS = 10.24
HOP_SECONDS = 5.0
YES_PERCENTILE = 10
LOW_YES_SCORE = 0.01
TOP_DROPPED = 20
HUMAN_SPOT_CHECK = (
    "the pair listened informally to the first 10 rows of the listening sheet, all labelled no, "
    "and would answer no to all 10; no answers were written in the sheet"
)


def map_key(question: str) -> str:
    """The key of a question in the class map: lower case, without the trailing '?'."""
    return question.strip().rstrip("?").strip().lower()


def window_starts(n_samples: int, window: int, hop: int) -> list[int]:
    """Start samples of windows of `window` samples every `hop` samples covering `n_samples`;
    when the hop does not land on the end, a last window ends at the clip end. A clip of at most
    one window is one window starting at 0."""
    if n_samples <= 0:
        raise ValueError("empty clip")
    if n_samples <= window:
        return [0]
    starts = list(range(0, n_samples - window + 1, hop))
    if starts[-1] + window < n_samples:
        starts.append(n_samples - window)
    return starts


def max_over_windows(window_probs: np.ndarray) -> np.ndarray:
    """Clip score per class: the maximum over the windows (rows) of the class probabilities."""
    if len(window_probs) == 0:
        raise ValueError("no windows")
    return np.asarray(window_probs).max(axis=0)


def map_problems(class_map: dict, label_names: list[str], rows) -> list[str]:
    """Problems of the class map against the tagger's class names and the bank rows: every
    listed name must be a class name; a value is a non-empty list or null; every distinct "no"
    question has an entry (null allowed when no class names the source). A "yes" question may
    be missing, which counts as null."""
    names = set(label_names)
    problems = []
    for key, value in class_map.items():
        if value is None:
            continue
        if not isinstance(value, list) or not value:
            problems.append(f"{key!r}: classes must be a non-empty list or null, not {value!r}")
            continue
        problems += [
            f"{key!r}: {name!r} is not a class of the tagger" for name in value if name not in names
        ]
    no_keys = sorted({map_key(r["question"]) for r in rows if r["label"] == "no"})
    problems += [
        f"{key!r}: 'no' question missing from the map" for key in no_keys if key not in class_map
    ]
    return problems


def question_scores(rows, class_map: dict, label_names: list[str], clip_ids, scores) -> list:
    """Per row, the maximum of its clip's scores over the classes mapped to its question, or
    None when the question has no classes. Raises KeyError for a clip without scores."""
    label_index = {name: i for i, name in enumerate(label_names)}
    clip_index = {clip: i for i, clip in enumerate(clip_ids)}
    out = []
    for row in rows:
        classes = class_map.get(map_key(row["question"]))
        clip = clip_index[row["clip_id"]]
        if not classes:
            out.append(None)
            continue
        out.append(float(max(scores[clip, label_index[name]] for name in classes)))
    return out


def yes_threshold(rows, scores, percentile: float = YES_PERCENTILE) -> float:
    """The `percentile`-th percentile (linear interpolation) of the scores of the mapped "yes"
    rows. Raises when no "yes" row is mapped."""
    yes = [s for r, s in zip(rows, scores) if r["label"] == "yes" and s is not None]
    if not yes:
        raise ValueError("no mapped 'yes' question to calibrate the threshold")
    return float(np.percentile(yes, percentile))


def verdicts(rows, scores, threshold: float) -> list[dict]:
    """One verdict per row: a mapped "no" row whose score is >= `threshold` is dropped
    (`kept` False); every other row is kept."""
    out = []
    for row, score in zip(rows, scores, strict=True):
        dropped = row["label"] == "no" and score is not None and score >= threshold
        out.append(
            {
                "clip_id": row["clip_id"],
                "question": row["question"],
                "label": row["label"],
                "score": score,
                "kept": not dropped,
            }
        )
    return out


def filter_lines(lines: list[str], dropped: set) -> list[str]:
    """The JSONL lines whose (clip_id, question) is not in `dropped`, unchanged and in order."""
    out = []
    for line in lines:
        row = json.loads(line)
        if (row["clip_id"], row["question"]) not in dropped:
            out.append(line)
    return out


def summary_counts(verdict_rows) -> dict:
    """Per label: rows, mapped rows (a score), kept and dropped."""
    counts = {}
    for label in ("yes", "no"):
        rows = [v for v in verdict_rows if v["label"] == label]
        counts[label] = {
            "total": len(rows),
            "mapped": sum(v["score"] is not None for v in rows),
            "kept": sum(v["kept"] for v in rows),
            "dropped": sum(not v["kept"] for v in rows),
        }
    return counts


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_lines(path: Path) -> list[str]:
    return [line for line in Path(path).read_text().splitlines(keepends=True) if line.strip()]


def tagger_labels() -> list[str]:
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(MODEL, revision=REVISION)
    return [config.id2label[i] for i in range(len(config.id2label))]


def tag_clips(paths: dict, device: str, batch_windows: int = 16) -> tuple[list[str], np.ndarray]:
    """(clip ids, clips x classes matrix of clip scores) for `paths` ({clip id: audio path})."""
    import librosa
    import torch
    from transformers import ASTFeatureExtractor, ASTForAudioClassification

    extractor = ASTFeatureExtractor.from_pretrained(MODEL, revision=REVISION)
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = ASTForAudioClassification.from_pretrained(MODEL, revision=REVISION, dtype=dtype)
    model = model.to(device).eval()
    window = round(WINDOW_SECONDS * SAMPLING_RATE)
    hop = round(HOP_SECONDS * SAMPLING_RATE)
    clip_ids = sorted(paths)
    matrix = np.zeros((len(clip_ids), model.config.num_labels), dtype=np.float32)
    for n, clip in enumerate(clip_ids):
        audio, _ = librosa.load(paths[clip], sr=SAMPLING_RATE, mono=True)
        windows = [audio[s : s + window] for s in window_starts(len(audio), window, hop)]
        probs = []
        for i in range(0, len(windows), batch_windows):
            inputs = extractor(
                windows[i : i + batch_windows], sampling_rate=SAMPLING_RATE, return_tensors="pt"
            )
            with torch.no_grad():
                logits = model(inputs["input_values"].to(device, dtype)).logits
            probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        matrix[n] = max_over_windows(np.concatenate(probs))
        if (n + 1) % 100 == 0:
            print(f"tagged {n + 1}/{len(clip_ids)} clips", flush=True)
    return clip_ids, matrix


def clip_scores(paths: dict, cache: Path, device: str, recompute: bool):
    """Clip scores from the cache when it holds every clip for this model revision, else tagged
    now and cached."""
    if cache.exists() and not recompute:
        data = np.load(cache, allow_pickle=False)
        cached = [str(c) for c in data["clip_ids"]]
        if str(data["revision"]) == REVISION and set(paths) <= set(cached):
            print(f"clip scores from {cache}")
            return cached, data["scores"]
    clip_ids, scores = tag_clips(paths, device)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        clip_ids=np.array(clip_ids),
        scores=scores,
        revision=np.array(REVISION),
        model=np.array(MODEL),
    )
    return clip_ids, scores


def validate_filtered(question_lines, pair_lines):
    """Problems of the filtered banks: `validate_caption_questions` as in
    `scripts/author_caption_questions.md`, `validate_pair_rows` as in
    `scripts/author_aqa_pairs.md`, and every pair row has its question in the question bank."""
    import tempfile

    from lwim.data.mcr_bench import load_items
    from lwim.ft import sources
    from lwim.ft.aqa_pairs import load_aqa_pairs, validate_pair_rows
    from lwim.ft.caption_questions import load_caption_questions, validate_caption_questions
    from lwim.ft.guard import mcr_blocklist
    from lwim.ft.text_bank import prompt_sha256

    clotho = sources.load_clotho_aqa()
    captions = sources.load_clotho_captions(names=clotho["clip_id"].unique())
    block = mcr_blocklist(load_items(), {"clotho_aqa": clotho, "meld": sources.load_meld()})
    with tempfile.TemporaryDirectory() as tmp:
        q_path, p_path = Path(tmp) / "q.jsonl", Path(tmp) / "p.jsonl"
        q_path.write_text("".join(question_lines))
        p_path.write_text("".join(pair_lines))
        questions = load_caption_questions(q_path)
        pairs = load_aqa_pairs(p_path)
    existing = clotho.groupby("clip_id")["question"].apply(list).to_dict()
    by_clip = dict(zip(captions["clip_id"], captions["captions"]))
    problems = validate_caption_questions(
        questions,
        existing,
        by_clip,
        block,
        expected_sha256=prompt_sha256(REPO / "scripts" / "author_caption_questions.md"),
    )
    problems += validate_pair_rows(
        pairs, block, expected_sha256=prompt_sha256(REPO / "scripts" / "author_aqa_pairs.md")
    )
    asked = {(q.clip_id, q.question): q.label for q in questions}
    problems += [
        f"{p.clip_id} / {p.question!r}: no {p.label!r} question in the filtered bank"
        for p in pairs
        if asked.get((p.clip_id, p.question)) != p.label
    ]
    return problems


def _fmt(score):
    return "-" if score is None else f"{score:.4f}"


def report_markdown(record: dict, verdict_rows: list[dict]) -> str:
    counts = record["counts"]
    threshold = record["threshold"]
    no_scores = np.array(
        [v["score"] for v in verdict_rows if v["label"] == "no" and v["score"] is not None]
    )
    dropped = sorted((v for v in verdict_rows if not v["kept"]), key=lambda v: -v["score"])
    low_yes = sorted(
        (
            v
            for v in verdict_rows
            if v["label"] == "yes" and v["score"] is not None and v["score"] < LOW_YES_SCORE
        ),
        key=lambda v: v["score"],
    )
    unmapped_no = sorted(
        {v["question"] for v in verdict_rows if v["label"] == "no" and v["score"] is None}
    )
    lines = [
        "# Automatic audio check of the caption questions (D39)",
        "",
        (
            f"- Tagger: `{record['model']}` at commit `{record['revision']}` "
            f"(transformers {record['transformers']}, {record['device']}, {record['dtype']})."
        ),
        (
            f"- Windows of {WINDOW_SECONDS} s, hop {HOP_SECONDS} s, max over windows; "
            f"{record['clips']} clips."
        ),
        (
            f"- Threshold T = {threshold:.4f}: the {YES_PERCENTILE}th percentile of the "
            f"{counts['yes']['mapped']} mapped 'yes' scores."
        ),
        (
            f"- Question bank: {record['question_bank']['rows_before']} rows before, "
            f"{record['question_bank']['rows_after']} after; pair bank: "
            f"{record['pair_bank']['rows_before']} rows before, "
            f"{record['pair_bank']['rows_after']} after."
        ),
        "",
        "| label | rows | mapped | kept | dropped |",
        "|---|---|---|---|---|",
    ]
    for label in ("yes", "no"):
        c = counts[label]
        lines.append(f"| {label} | {c['total']} | {c['mapped']} | {c['kept']} | {c['dropped']} |")
    lines += ["", "## Scores of the mapped 'no' questions", ""]
    if len(no_scores):
        qs = np.percentile(no_scores, [10, 25, 50, 75, 90, 95, 99])
        lines.append("Percentiles 10/25/50/75/90/95/99: " + ", ".join(f"{q:.4f}" for q in qs) + ".")
        lines += ["", "| score | rows |", "|---|---|"]
        edges = [0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0000001]
        for low, high in pairwise(edges):
            n = int(((no_scores >= low) & (no_scores < high)).sum())
            lines.append(f"| [{low:.2f}, {min(high, 1.0):.2f}{']' if high > 1 else ')'} | {n} |")
        lines.append(f"\nRows with score >= T: {int((no_scores >= threshold).sum())}.")
    lines += [
        "",
        f"## The {TOP_DROPPED} highest-scoring dropped 'no' questions",
        "",
        "| score | clip | question |",
        "|---|---|---|",
    ]
    lines += [
        f"| {v['score']:.4f} | {v['clip_id']} | {v['question']} |" for v in dropped[:TOP_DROPPED]
    ]
    lines += [
        "",
        f"## Mapped 'yes' questions with score < {LOW_YES_SCORE} (information only; kept)",
        "",
        "| score | clip | question |",
        "|---|---|---|",
    ]
    lines += [f"| {_fmt(v['score'])} | {v['clip_id']} | {v['question']} |" for v in low_yes]
    lines += [
        "",
        "## 'no' questions without AudioSet classes (kept unchecked)",
        "",
        *[f"- {q}" for q in unmapped_no],
        "",
        f"Human spot check: {HUMAN_SPOT_CHECK}.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, default=TEXT_BANK / "aqa_caption_questions.jsonl")
    parser.add_argument("--pairs", type=Path, default=TEXT_BANK / "aqa_caption_pairs.jsonl")
    parser.add_argument("--map", type=Path, default=TEXT_BANK / "aqa_caption_audioset_map.json")
    parser.add_argument("--record", type=Path, default=TEXT_BANK / "aqa_caption_audio_check.json")
    parser.add_argument("--out", type=Path, default=REPO / "outputs" / "caption_audio_check")
    parser.add_argument("--device", default=None, help="default: cuda when available, else cpu")
    parser.add_argument("--recompute", action="store_true", help="ignore the clip-score cache")
    args = parser.parse_args(argv)

    import torch
    import transformers

    from lwim.ft import sources

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    question_lines, pair_lines = _read_lines(args.questions), _read_lines(args.pairs)
    rows = [json.loads(line) for line in question_lines]
    class_map = json.loads(args.map.read_text())
    labels = tagger_labels()
    problems = map_problems(class_map, labels, rows)
    if problems:
        raise SystemExit("the class map has problems:\n" + "\n".join(problems[:50]))

    clotho = sources.load_clotho_aqa()
    audio = dict(zip(clotho["clip_id"], clotho["audio_path"]))
    missing = sorted({r["clip_id"] for r in rows} - set(audio))
    if missing:
        raise SystemExit(f"{len(missing)} clips without audio, e.g. {missing[:5]}")
    paths = {clip: audio[clip] for clip in {r["clip_id"] for r in rows}}
    clip_ids, scores = clip_scores(paths, args.out / "clip_scores.npz", device, args.recompute)

    per_row = question_scores(rows, class_map, labels, clip_ids, scores)
    threshold = yes_threshold(rows, per_row)
    verdict_rows = verdicts(rows, per_row, threshold)
    dropped = {(v["clip_id"], v["question"]) for v in verdict_rows if not v["kept"]}
    kept_questions = filter_lines(question_lines, dropped)
    kept_pairs = filter_lines(pair_lines, dropped)
    problems = validate_filtered(kept_questions, kept_pairs)
    if problems:
        raise SystemExit("the filtered banks have problems:\n" + "\n".join(problems[:50]))

    questions_text, pairs_text = "".join(kept_questions), "".join(kept_pairs)
    record = {
        "model": MODEL,
        "revision": REVISION,
        "transformers": transformers.__version__,
        "device": device,
        "dtype": "float16" if device.startswith("cuda") else "float32",
        "window_seconds": WINDOW_SECONDS,
        "hop_seconds": HOP_SECONDS,
        "clips": len(paths),
        "threshold": threshold,
        "threshold_rule": (
            f"{YES_PERCENTILE}th percentile (numpy linear) of the scores of the mapped 'yes' "
            "questions; a mapped 'no' question with score >= threshold is dropped"
        ),
        "map_sha256": _sha256_bytes(args.map.read_bytes()),
        "question_bank": {
            "path": str(args.questions.relative_to(REPO)),
            "original_sha256": _sha256_bytes(args.questions.read_bytes()),
            "filtered_sha256": _sha256_bytes(questions_text.encode()),
            "rows_before": len(question_lines),
            "rows_after": len(kept_questions),
        },
        "pair_bank": {
            "path": str(args.pairs.relative_to(REPO)),
            "original_sha256": _sha256_bytes(args.pairs.read_bytes()),
            "filtered_sha256": _sha256_bytes(pairs_text.encode()),
            "rows_before": len(pair_lines),
            "rows_after": len(kept_pairs),
        },
        "counts": summary_counts(verdict_rows),
        "human_spot_check": HUMAN_SPOT_CHECK,
        "verdicts": verdict_rows,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text(report_markdown(record, verdict_rows))
    args.record.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    args.questions.write_text(questions_text)
    args.pairs.write_text(pairs_text)
    print(json.dumps({k: record[k] for k in ("threshold", "counts")}, indent=2))
    print(f"wrote {args.out / 'report.md'}, {args.record}, {args.questions}, {args.pairs}")


if __name__ == "__main__":
    main()
