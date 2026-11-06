"""The caption-question bank of run E (`resources/ft/text_bank/aqa_caption_questions.jsonl`).

New yes/no AQA questions written from the five Clotho v2.1 captions of a ClothoAQA clip (D38),
to balance the "yes" excess of ClothoAQA and to keep AQA from being small next to the acted SER.
Each row is one question with its `label` and, for "yes", the `evidence`: the 0-based indices
of the captions that cite the sound.

- "yes" needs `MIN_YES_EVIDENCE` of the five captions to cite the sound; the author lists them;
- "no" asks about a loud, unmistakable sound source that the captions contradict (a caption not
  citing a sound does not prove it is absent), with an empty `evidence`;
- at most `MAX_PER_CLIP` questions per clip, at least `MIN_NO_PER_CLIP` of them "no" when the
  clip has `MAX_PER_CLIP`; none repeats a ClothoAQA question of the clip or another question of
  the bank after `normalize_question`.

The author never hears the audio, so the checks here are rules and one lexical sanity check
(a "no" question may not share a content word with any caption, a "yes" one must share one
with an evidence caption); a second agent reads every batch (`scripts/author_caption_questions.md`,
Section 3). The rows are written in batches (`capq-0001.jsonl`, ...) and `assemble_caption_questions`
merges them. The description pairs of each question live in a separate bank.
"""

import csv
import json
import random
import re
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path

from lwim.data.mcr_bench import ANSWERS
from lwim.ft.guard import Blocklist, leaked_descriptions
from lwim.ft.text_bank import _has_provenance, _read_jsonl
from lwim.interp.description_form import SPEECH_WORDS

BATCH_PREFIX = "capq-"
MAX_PER_CLIP = 3
MIN_NO_PER_CLIP = 2
MIN_YES_EVIDENCE = 3
CAPTIONS_PER_CLIP = 5
MIN_WORDS, MAX_WORDS = 3, 14
# Listening check (D38): the pair listens to `CHECK_SAMPLE_SIZE` questions and answers each from
# the audio alone; the bank is used only when at least `CHECK_MIN_CORRECT` agree with the label.
CHECK_SAMPLE_SIZE = 100
CHECK_MIN_CORRECT = 90
CHECK_COLUMNS = ("clip_id", "question", "label", "heard", "bank_sha256")
HEARD_VALUES = ("yes", "no", "unsure")
ROW_KEYS = ("clip_id", "question", "label", "evidence", "batch_id", "prompt_sha256")
INPUT_KEYS = ("clip_id", "captions", "clotho_questions")

# First words of a yes/no question; "How", "What", "Who", "Which" and the like are not.
YES_NO_OPENERS = frozenset(
    [
        "is",
        "are",
        "was",
        "were",
        "can",
        "could",
        "do",
        "does",
        "did",
        "has",
        "have",
        "had",
        "will",
        "would",
        "should",
        "may",
        "might",
    ]
)
# Words that would leak the authoring process into the question the model sees.
_PROCESS_WORDS = re.compile(
    r"\b(?:captions?|descriptions?|describ\w*|according|text|label\w*)\b", re.IGNORECASE
)
_WORD = re.compile(r"[a-z]+")
# Question words that say nothing about the sound source; the lexical check ignores them.
_STOP = frozenset(
    [
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "am",
        "can",
        "could",
        "do",
        "does",
        "did",
        "has",
        "have",
        "had",
        "will",
        "would",
        "should",
        "may",
        "might",
        "you",
        "your",
        "we",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "there",
        "here",
        "any",
        "some",
        "anything",
        "something",
        "hear",
        "heard",
        "hearing",
        "audible",
        "sound",
        "sounds",
        "noise",
        "noises",
        "audio",
        "clip",
        "recording",
        "of",
        "in",
        "on",
        "at",
        "to",
        "from",
        "by",
        "with",
        "and",
        "or",
        "not",
        "no",
        "yes",
        "if",
        "for",
        "as",
        "into",
        "over",
        "than",
        "then",
        "so",
        "very",
        "much",
        "more",
    ]
)


@dataclass
class CaptionQuestion:
    clip_id: str
    question: str
    label: str
    evidence: list[int]
    batch_id: str
    prompt_sha256: str


def normalize_question(text: str) -> str:
    """Lower case, punctuation removed, runs of spaces collapsed: the form in which two
    questions count as the same."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.casefold()).split())


def mentions_speech(question: str) -> bool:
    """True when the question holds a word of `SPEECH_WORDS` (people, speech, voices): an
    added spoken sentence can change its true answer, so the build keeps it in the written
    channel only."""
    return bool(SPEECH_WORDS.search(question))


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def _content_stems(text: str) -> set[str]:
    return {_stem(w) for w in _WORD.findall(text.casefold()) if w not in _STOP}


def _same_word(a: str, b: str) -> bool:
    """Equal stems, or one a prefix of the other when both have 4 letters or more
    ("rain" and "rainfall")."""
    return a == b or (min(len(a), len(b)) >= 4 and (a.startswith(b) or b.startswith(a)))


def _shared_words(question: str, caption: str) -> list[str]:
    caption_stems = _content_stems(caption)
    return sorted(
        s for s in _content_stems(question) if any(_same_word(s, c) for c in caption_stems)
    )


def _row(row: dict) -> CaptionQuestion:
    return CaptionQuestion(
        clip_id=row["clip_id"],
        question=row["question"],
        label=row["label"],
        evidence=list(row["evidence"]),
        batch_id=row["batch_id"],
        prompt_sha256=row["prompt_sha256"],
    )


def load_caption_questions(path: Path) -> list[CaptionQuestion]:
    """The rows of the bank or of a batch file. Raises on a malformed row; content rules are
    checked by `validate_caption_questions`."""
    rows = []
    for number, row in enumerate(_read_jsonl(path), start=1):
        try:
            rows.append(_row(row))
        except (KeyError, TypeError) as error:
            raise ValueError(f"{Path(path).name} row {number}: bad row ({error!r})") from error
    return rows


def _schema_problems(where, row):
    if not isinstance(row, dict):
        return [f"{where}: not a JSON object"]
    if set(row) != set(ROW_KEYS):
        missing, extra = sorted(set(ROW_KEYS) - set(row)), sorted(set(row) - set(ROW_KEYS))
        return [f"{where}: keys {sorted(row)}, missing {missing}, extra {extra}"]
    problems = [
        f"{where}: {key} is not a string"
        for key in ROW_KEYS
        if key != "evidence" and not isinstance(row[key], str)
    ]
    if not isinstance(row["evidence"], list) or any(
        isinstance(i, bool) or not isinstance(i, int) for i in row["evidence"]
    ):
        problems.append(f"{where}: evidence is not a list of integers")
    return problems


def _question_problems(where, question):
    problems = []
    if not question.strip():
        return [f"{where}: empty question"]
    if not question.isascii():
        problems.append(f"{where}: question has characters outside ASCII")
    if not question.endswith("?") or question.count("?") != 1:
        problems.append(f"{where}: question must end with a single '?'")
    words = len(question.split())
    if not MIN_WORDS <= words <= MAX_WORDS:
        problems.append(f"{where}: question has {words} words, not {MIN_WORDS} to {MAX_WORDS}")
    if question.split()[0].casefold() not in YES_NO_OPENERS:
        problems.append(f"{where}: not a yes/no question (it must open with is, are, can, ...)")
    if _PROCESS_WORDS.search(question):
        problems.append(f"{where}: question mentions the captions or the description")
    return problems


def _evidence_problems(where, row, captions):
    evidence = row.evidence
    if row.label == "no":
        return [f"{where}: a 'no' question must have an empty evidence"] if evidence else []
    if row.label != "yes":
        return []
    valid = all(0 <= i < CAPTIONS_PER_CLIP for i in evidence) and len(set(evidence)) == len(
        evidence
    )
    if not valid:
        return [
            f"{where}: evidence {evidence} must be distinct indices from 0 to {CAPTIONS_PER_CLIP - 1}"
        ]
    if len(evidence) < MIN_YES_EVIDENCE:
        return [
            f"{where}: evidence lists {len(evidence)} captions, a 'yes' needs {MIN_YES_EVIDENCE}"
        ]
    if captions is not None and not any(_shared_words(row.question, captions[i]) for i in evidence):
        return [f"{where}: no evidence caption shares a content word with the question"]
    return []


def _no_problems(where, row, captions):
    shared = {i: words for i, c in enumerate(captions) if (words := _shared_words(row.question, c))}
    if not shared:
        return []
    message = (
        f"{where}: a 'no' question shares words with the captions {shared} (caption number: "
        "words); ask about a sound the captions contradict, not about something they mention"
    )
    return [message]


def validate_caption_questions(
    rows,
    existing: dict[str, list[str]],
    captions: dict[str, list[str]],
    block: Blocklist,
    expected_sha256: str | None = None,
) -> list[str]:
    """Problems of caption-question rows (raw dicts or `CaptionQuestion`); empty when clean.

    `existing` maps a clip to its ClothoAQA questions and `captions` a clip to its 5 captions.
    Rules: the row schema; label yes or no; the clip has 5 captions; the question is ASCII,
    ends with one `?`, has `MIN_WORDS` to `MAX_WORDS` words, opens with a yes/no auxiliary and
    does not mention captions or descriptions; "yes" evidence is `MIN_YES_EVIDENCE` or more
    distinct indices from 0 to 4 and at least one of those captions shares a content word with
    the question; "no" evidence is empty and no caption shares a content word with the
    question; no question repeats, after `normalize_question`, a ClothoAQA question of its clip
    or another row of its clip; at most `MAX_PER_CLIP` rows per clip, and at least
    `MIN_NO_PER_CLIP` "no" among `MAX_PER_CLIP`; `batch_id` present and `prompt_sha256` a
    sha256 equal to `expected_sha256` when given; no text equals an MCR-Bench item
    description.
    """
    problems = []
    by_clip = {}
    for number, raw in enumerate(rows, start=1):
        if is_dataclass(raw):
            raw = asdict(raw)
        where = f"row {number}"
        if isinstance(raw, dict) and isinstance(raw.get("clip_id"), str):
            where = f"{raw['clip_id']} / {raw.get('question')!r}"
        schema = _schema_problems(where, raw)
        if schema:
            problems += schema
            continue
        row = _row(raw)
        problems += _question_problems(where, row.question)
        if row.label not in ANSWERS["AQA"]:
            problems.append(f"{where}: label {row.label!r} is not yes or no")
        if not _has_provenance(raw):
            problems.append(f"{where}: missing batch_id or prompt_sha256")
        elif expected_sha256 is not None and row.prompt_sha256 != expected_sha256:
            problems.append(f"{where}: prompt_sha256 {row.prompt_sha256} != the prompt")
        clip_captions = captions.get(row.clip_id)
        if clip_captions is None or len(clip_captions) != CAPTIONS_PER_CLIP:
            problems.append(f"{where}: no {CAPTIONS_PER_CLIP} captions for clip {row.clip_id!r}")
        else:
            problems += _evidence_problems(where, row, clip_captions)
            if row.label == "no":
                problems += _no_problems(where, row, clip_captions)
        if leaked_descriptions([row.question], block):
            problems.append(f"{where}: MCR-Bench item description {row.question!r}")
        by_clip.setdefault(row.clip_id, []).append((where, row))
    for clip, entries in by_clip.items():
        taken = {normalize_question(text) for text in existing.get(clip, [])}
        for where, row in entries:
            key = normalize_question(row.question)
            if key in taken:
                problems.append(f"{where}: duplicate question for the clip (ClothoAQA or bank)")
            taken.add(key)
        if len(entries) > MAX_PER_CLIP:
            problems.append(f"{clip}: {len(entries)} questions, at most {MAX_PER_CLIP}")
        elif len(entries) == MAX_PER_CLIP:
            no = sum(row.label == "no" for _, row in entries)
            if no < MIN_NO_PER_CLIP:
                problems.append(
                    f"{clip}: {len(entries)} questions with {no} 'no', at least {MIN_NO_PER_CLIP} needed"
                )
    return problems


def validate_caption_batch_file(
    path: Path, inputs_path: Path, block: Blocklist, expected_hash: str | None = None
) -> list[str]:
    """Problems of one authoring batch file against its input file: the rules of
    `validate_caption_questions` (captions and ClothoAQA questions come from the input rows),
    every row's clip is in the input, the rows follow the input clip order, and `batch_id` is
    the input file's name (`capq-0001.jsonl` gives `capq-0001`). A clip without rows is not a
    problem here; the controller counts the clips a batch covers."""
    path, inputs_path = Path(path), Path(inputs_path)
    try:
        rows = _read_jsonl(path)
        inputs = _read_jsonl(inputs_path)
    except ValueError as error:
        return [f"{path.name}: {error}"]
    captions = {r["clip_id"]: r["captions"] for r in inputs}
    existing = {r["clip_id"]: r["clotho_questions"] for r in inputs}
    problems = validate_caption_questions(rows, existing, captions, block, expected_hash)
    order = {clip: i for i, clip in enumerate(captions)}
    seen = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        clip = row.get("clip_id")
        where = f"{clip} / {row.get('question')!r}"
        if clip not in order:
            problems.append(f"{path.name}: {where} clip is not in {inputs_path.name}")
        else:
            seen.append(order[clip])
        if row.get("batch_id") != inputs_path.stem:
            problems.append(
                f"{path.name}: {where} batch_id {row.get('batch_id')!r} != {inputs_path.stem!r}"
            )
    if seen != sorted(seen):
        problems.append(f"{path.name}: rows are not in the input clip order")
    return problems


def assemble_caption_questions(batch_dir: Path, out_path: Path) -> int:
    """Merge the batch files `capq-*.jsonl` of `batch_dir` (not its subfolders, so `inputs/` and
    `dropped/` are skipped) into `out_path`, sorted by `clip_id` and `question`. Raises on a
    malformed row or a (clip, question) that two rows share. Returns the number of rows."""
    batch_dir, out_path = Path(batch_dir), Path(out_path)
    rows = []
    for path in sorted(batch_dir.glob(f"{BATCH_PREFIX}*.jsonl")):
        load_caption_questions(path)  # raises on a malformed row
        rows += _read_jsonl(path)
    keys = [(row["clip_id"], row["question"]) for row in rows]
    if len(set(keys)) != len(keys):
        duplicated = sorted({key for key in keys if keys.count(key) > 1})
        raise ValueError(f"questions in more than one row: {duplicated[:10]}")
    rows.sort(key=lambda row: (row["clip_id"], row["question"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return len(rows)


def check_sample(rows, n: int = CHECK_SAMPLE_SIZE, seed: int = 0) -> list[CaptionQuestion]:
    """`n` bank questions for the listening check, stratified by label in the bank proportion
    (the "no" count is `round(n * no_share)`, the rest "yes"), in a shuffled order so the sheet
    does not group the labels. The same bank and seed give the same sample whatever the order of
    `rows`. Raises when the bank has fewer than `n` rows or a label too few for its share."""
    rows = sorted(rows, key=lambda r: (r.clip_id, r.question))
    if n > len(rows):
        raise ValueError(f"the check needs {n} questions, the bank has at most {len(rows)}")
    by_label = {label: [r for r in rows if r.label == label] for label in ANSWERS["AQA"]}
    n_no = round(n * len(by_label["no"]) / len(rows))
    wanted = {"no": n_no, "yes": n - n_no}
    for label, count in wanted.items():
        if count > len(by_label[label]):
            raise ValueError(
                f"{count} {label!r} questions wanted, the bank has {len(by_label[label])}"
            )
    rng = random.Random(seed)
    sample = [r for label in sorted(wanted) for r in rng.sample(by_label[label], wanted[label])]
    rng.shuffle(sample)
    return sample


def read_check(path: Path, bank_sha256: str) -> dict:
    """Read the listening-check sheet (`CHECK_COLUMNS`, `heard` filled in) of the bank whose file
    hash is `bank_sha256`. Returns `{"n", "correct", "passed"}`: `correct` counts rows whose
    `heard` (case and spaces ignored) equals `label`; "unsure" and a blank count as wrong;
    `passed` is `correct >= CHECK_MIN_CORRECT`. Raises `ValueError` when a row was made from
    another bank (`bank_sha256` differs), `heard` holds anything but yes, no, unsure or blank,
    a column is missing or the sheet has no rows."""
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in CHECK_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{Path(path).name}: missing columns {missing}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{Path(path).name}: no rows")
    other = sorted({row["bank_sha256"] for row in rows} - {bank_sha256})
    if other:
        raise ValueError(
            f"{Path(path).name}: bank_sha256 {other[0]} is not the bank's {bank_sha256}; "
            "the sheet was made from another version of the bank"
        )
    correct = 0
    for number, row in enumerate(rows, start=1):
        heard = row["heard"].strip().casefold()
        if heard not in ("", *HEARD_VALUES):
            raise ValueError(
                f"{Path(path).name} row {number}: heard {row['heard']!r} is not yes, no or unsure"
            )
        correct += heard == row["label"]
    return {"n": len(rows), "correct": correct, "passed": correct >= CHECK_MIN_CORRECT}
