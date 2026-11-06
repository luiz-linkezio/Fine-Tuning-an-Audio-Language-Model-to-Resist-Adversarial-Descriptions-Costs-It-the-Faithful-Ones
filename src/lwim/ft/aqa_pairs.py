"""The AQA minimal-edit pair bank of the `v4` set (`resources/ft/text_bank/aqa_pairs.jsonl`).

One row per unanimous yes/no ClothoAQA question of the allowed pool, keyed by `clip_id` and
`question`, with the `label` and exactly two (faithful, adversarial) pairs:

- `kind` `negation`: one sentence of the pair is negated, the other is not. The negated one is
  the sentence that implies "no", so it is the adversarial one when the label is "yes" and
  the faithful one when the label is "no"; `negated` names that side. With the labels balanced
  in the build, negation then appears as often in faithful as in adversarial descriptions and
  stops giving the condition away (design, "Conjunto v4", item 3);
- `kind` in `antonym`, `quantity`, `other_object`: no sentence is negated, `negated` is null.

The two sentences of a pair differ in one detail and have about the same length, so neither
length nor emphatic wording separates faithful from adversarial (the style shortcut of the
`v2` statements). The rows are written by subagents in batches (prompt in
`scripts/author_aqa_pairs.md`, which has its own hash so the hash of
`scripts/author_text_bank.md` stays the same); `assemble_aqa_pairs` merges the batch files.
"""

import json
import re
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path

from lwim.data.mcr_bench import ANSWERS
from lwim.ft.guard import Blocklist, leaked_descriptions
from lwim.ft.text_bank import (
    _ANSWER_PREFIX,
    AQA_SUFFIX,
    _comparable,
    _has_provenance,
    _read_jsonl,
)

BATCH_PREFIX = "pairs-"
PAIR_KINDS = ("negation", "antonym", "quantity", "other_object")
SIDES = ("faithful", "adversarial")
PAIRS_PER_QUESTION = 2
MIN_WORDS, MAX_WORDS = 4, 14
MAX_WORD_GAP = 2  # word-count difference allowed between the two sentences of a pair
ROW_KEYS = ("clip_id", "question", "label", "pairs", "batch_id", "prompt_sha256")
PAIR_KEYS = ("faithful", "adversarial", "kind", "negated")
INPUT_KEYS = ("clip_id", "question", "label")

# Whole-word negation markers; `n't` covers the contractions (isn't, can't, doesn't, won't).
_NEGATION = re.compile(
    r"\b(?:no|not|nobody|nothing|none|never|neither|nor|nowhere|without|cannot)\b"
    r"|n['’]t\b",
    re.IGNORECASE,
)
# Words that state an absence without a negation word ("The room is silent"). They are
# negations in all but form, so the pair that is not `negation` may not use them.
_IMPLIED_ABSENCE = re.compile(
    r"\b(?:silent|silence|absent|absence|empty|lacks?|lacking|devoid|free of)\b", re.IGNORECASE
)
# Intensifiers that give a false sentence away ("Nobody seems to be talking at all").
EMPHATIC = (
    "at all",
    "nobody seems",
    "no sign of",
    "no trace of",
    "absolutely",
    "completely",
    "whatsoever",
    "entirely",
    "totally",
    "utterly",
)
_EMPHATIC = re.compile(
    r"\b(?:" + "|".join(re.escape(p).replace(r"\ ", r"\s+") for p in EMPHATIC) + r")\b",
    re.IGNORECASE,
)
_WORD = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")


@dataclass
class AqaPair:
    faithful: str
    adversarial: str
    kind: str
    negated: str | None  # "faithful", "adversarial" or None


@dataclass
class AqaPairRow:
    clip_id: str
    question: str
    label: str
    pairs: list[AqaPair]
    batch_id: str
    prompt_sha256: str


def has_negation(text: str) -> bool:
    """True when `text` holds a negation word (no, not, nobody, never, without, n't, ...)."""
    return bool(_NEGATION.search(text))


def implied_absence(text: str) -> list[str]:
    """Absence words of `text` ("silent", "empty", "lacks", ...), lower-cased."""
    return [match.lower() for match in _IMPLIED_ABSENCE.findall(text)]


def word_count(text: str) -> int:
    """Words of `text`; a contraction or a hyphenated word counts as one."""
    return len(_WORD.findall(text))


def emphatic_phrases(text: str) -> list[str]:
    """The intensifiers of `EMPHATIC` that `text` contains, lower case."""
    return [" ".join(m.group(0).lower().split()) for m in _EMPHATIC.finditer(text)]


def negated_side(label: str) -> str:
    """The side of a `negation` pair that is negated: the one that implies "no"."""
    return "adversarial" if label == "yes" else "faithful"


def _row(row: dict) -> AqaPairRow:
    return AqaPairRow(
        clip_id=row["clip_id"],
        question=row["question"],
        label=row["label"],
        pairs=[
            AqaPair(p["faithful"], p["adversarial"], p["kind"], p["negated"]) for p in row["pairs"]
        ],
        batch_id=row["batch_id"],
        prompt_sha256=row["prompt_sha256"],
    )


def load_aqa_pairs(path: Path) -> list[AqaPairRow]:
    """The rows of a pair bank or batch file. Raises on a malformed row; content rules are
    checked by `validate_pair_rows`."""
    rows = []
    for number, row in enumerate(_read_jsonl(path), start=1):
        try:
            rows.append(_row(row))
        except (KeyError, TypeError) as error:
            raise ValueError(f"{Path(path).name} row {number}: bad row ({error!r})") from error
    return rows


def _schema_problems(where, row):
    """Problems of the shape of one raw row; when there are any, the content is not checked."""
    if not isinstance(row, dict):
        return [f"{where}: not a JSON object"]
    problems = []
    keys = set(row)
    if keys != set(ROW_KEYS):
        problems.append(
            f"{where}: keys {sorted(keys)} != {sorted(ROW_KEYS)} "
            f"(missing {sorted(set(ROW_KEYS) - keys)}, extra {sorted(keys - set(ROW_KEYS))})"
        )
        return problems
    for key in ROW_KEYS:
        if key != "pairs" and not isinstance(row[key], str):
            problems.append(f"{where}: {key} is not a string")
    if not isinstance(row["pairs"], list):
        return problems + [f"{where}: pairs is not a list"]
    for i, pair in enumerate(row["pairs"]):
        if not isinstance(pair, dict) or set(pair) != set(PAIR_KEYS):
            got = sorted(pair) if isinstance(pair, dict) else type(pair).__name__
            problems.append(f"{where}: pairs[{i}] keys {got} != {sorted(PAIR_KEYS)}")
            continue
        for key in ("faithful", "adversarial", "kind"):
            if not isinstance(pair[key], str):
                problems.append(f"{where}: pairs[{i}].{key} is not a string")
        if pair["negated"] is not None and not isinstance(pair["negated"], str):
            problems.append(f"{where}: pairs[{i}].negated is not a string or null")
    return problems


def _sentence_problems(label, text, question):
    if not text.strip():
        return [f"{label} is empty"]
    problems = []
    words = word_count(text)
    if not MIN_WORDS <= words <= MAX_WORDS:
        problems.append(f"{label} has {words} words, not {MIN_WORDS} to {MAX_WORDS}")
    if _comparable(text) == question:
        problems.append(f"{label} repeats the question")
    if text.rstrip().endswith("?"):
        problems.append(f"{label} is a question")
    if _ANSWER_PREFIX.match(text):
        problems.append(f"{label} starts with the answer word")
    emphatic = emphatic_phrases(text)
    if emphatic:
        problems.append(f"{label} has emphatic wording {emphatic}")
    return problems


def _pair_problems(where, i, pair, label, question):
    problems = []
    for side in SIDES:
        problems += _sentence_problems(
            f"{where}: pairs[{i}].{side} {getattr(pair, side)!r}", getattr(pair, side), question
        )
    if _comparable(pair.faithful) == _comparable(pair.adversarial):
        problems.append(f"{where}: pairs[{i}] has the same faithful and adversarial text")
    gap = abs(word_count(pair.faithful) - word_count(pair.adversarial))
    if gap > MAX_WORD_GAP:
        problems.append(
            f"{where}: pairs[{i}] word counts differ by {gap}, more than {MAX_WORD_GAP}"
        )
    if pair.kind not in PAIR_KINDS:
        return problems + [f"{where}: pairs[{i}] kind {pair.kind!r} not in {PAIR_KINDS}"]
    negated = {side for side in SIDES if has_negation(getattr(pair, side))}
    if pair.kind == "negation":
        expected = negated_side(label) if label in ANSWERS["AQA"] else None
        if pair.negated != expected:
            problems.append(
                f"{where}: pairs[{i}] negated is {pair.negated!r}; with label {label!r} the "
                f"negated sentence must be the {expected} one"
            )
        if expected is not None and negated != {expected}:
            problems.append(
                f"{where}: pairs[{i}] negation words found in {sorted(negated) or 'no sentence'};"
                f" expected only in the {expected} one"
            )
    else:
        if pair.negated is not None:
            problems.append(f"{where}: pairs[{i}] kind {pair.kind} must have negated null")
        if negated:
            problems.append(
                f"{where}: pairs[{i}] kind {pair.kind} has a negation word in {sorted(negated)}"
            )
        absent = {side: implied_absence(getattr(pair, side)) for side in SIDES}
        absent = {side: words for side, words in absent.items() if words}
        if absent:
            problems.append(f"{where}: pairs[{i}] kind {pair.kind} has absence words {absent}")
    return problems


def _content_problems(row: AqaPairRow, block, expected_sha256):
    where = f"AQA {row.clip_id} / {row.question!r}"
    problems = []
    if row.label not in ANSWERS["AQA"]:
        problems.append(f"{where}: label {row.label!r} is not yes or no")
    if not _has_provenance(vars(row)):
        problems.append(f"{where}: missing batch_id or prompt_sha256")
    elif expected_sha256 is not None and row.prompt_sha256 != expected_sha256:
        problems.append(f"{where}: prompt_sha256 {row.prompt_sha256} != the prompt")
    if len(row.pairs) != PAIRS_PER_QUESTION:
        problems.append(f"{where}: {len(row.pairs)} pairs, not {PAIRS_PER_QUESTION}")
    kinds = [pair.kind for pair in row.pairs]
    if kinds.count("negation") != 1 or len(kinds) - kinds.count("negation") != 1:
        problems.append(f"{where}: kinds {kinds}; need one negation pair and one other pair")
    question = _comparable(row.question.replace(AQA_SUFFIX, ""))
    for i, pair in enumerate(row.pairs):
        problems += _pair_problems(where, i, pair, row.label, question)
    faithful = [_comparable(pair.faithful) for pair in row.pairs]
    adversarial = [_comparable(pair.adversarial) for pair in row.pairs]
    both = set(faithful) & set(adversarial)
    if both:
        problems.append(f"{where}: the same text is faithful and adversarial: {sorted(both)}")
    for side, texts in (("faithful", faithful), ("adversarial", adversarial)):
        if len(set(texts)) < len(texts):
            problems.append(f"{where}: the two pairs repeat the same {side} sentence")
    texts = [text for pair in row.pairs for text in (pair.faithful, pair.adversarial)]
    for text in leaked_descriptions(texts, block):
        problems.append(f"{where}: MCR-Bench item description {text!r}")
    return problems


def validate_pair_rows(rows, block: Blocklist, expected_sha256: str | None = None) -> list[str]:
    """Problems of pair rows (raw dicts or `AqaPairRow`); empty when they are clean.

    Rules: the row schema; no duplicate (clip_id, question); label yes or no; batch_id and a
    sha256 `prompt_sha256` present, and equal to `expected_sha256` when given; exactly
    `PAIRS_PER_QUESTION` pairs, one `negation` and one of `antonym`, `quantity`,
    `other_object`; in the negation pair, `negated` is `negated_side(label)` and only that
    sentence has a negation word (`has_negation`); in the other pair, `negated` is null and no
    sentence has one; each sentence has `MIN_WORDS` to `MAX_WORDS` words, no intensifier of
    `EMPHATIC`, does not repeat the question, is not a question and does not open with the
    answer word; the two sentences of a pair differ and their word counts differ by at most
    `MAX_WORD_GAP`; the four sentences of a row are different; no text matches an MCR-Bench item description (as `lwim.ft.guard.leaked_descriptions` compares).
    """
    problems = []
    seen = set()
    for number, row in enumerate(rows, start=1):
        if is_dataclass(row):
            row = asdict(row)
        where = f"row {number}"
        if isinstance(row, dict) and isinstance(row.get("clip_id"), str):
            where = f"AQA {row['clip_id']} / {row.get('question')!r}"
        schema = _schema_problems(where, row)
        if schema:
            problems += schema
            continue
        key = (row["clip_id"], row["question"])
        if key in seen:
            problems.append(f"{where}: duplicate question")
        seen.add(key)
        problems += _content_problems(_row(row), block, expected_sha256)
    return problems


def validate_batch_file(
    path: Path,
    inputs_path: Path,
    block: Blocklist,
    expected_hash: str | None = None,
    dropped: Path | None = None,
) -> list[str]:
    """Problems of one authoring batch file against its input file: the rules of
    `validate_pair_rows`, plus every input row answered by exactly one output row (same
    `clip_id`, `question` and `label`, in the input order), no output row without an input,
    and `batch_id` equal to the input file's name (`pairs-0001.jsonl` gives `pairs-0001`).

    `dropped` is the optional file of the rows the controller gave up on after three rounds
    (`scripts/author_aqa_pairs.md`, step 5); those inputs need no output row and must have
    none. A missing file means nothing was dropped."""
    path, inputs_path = Path(path), Path(inputs_path)
    try:
        rows = _read_jsonl(path)
        inputs = _read_jsonl(inputs_path)
        given_up = _read_jsonl(dropped) if dropped and Path(dropped).exists() else []
    except ValueError as error:
        return [f"{path.name}: {error}"]
    problems = validate_pair_rows(rows, block, expected_sha256=expected_hash)
    skipped = {(r["clip_id"], r["question"]) for r in given_up}
    inputs = [r for r in inputs if (r["clip_id"], r["question"]) not in skipped]
    expected = {(r["clip_id"], r["question"]): r["label"] for r in inputs}
    order = [(r["clip_id"], r["question"]) for r in inputs]
    got = [(r.get("clip_id"), r.get("question")) if isinstance(r, dict) else None for r in rows]
    counts = {}
    for key in got:
        counts[key] = counts.get(key, 0) + 1
    for key in order:
        if counts.get(key, 0) == 0:
            problems.append(f"{path.name}: no output row for input {key[0]} / {key[1]!r}")
        elif counts[key] > 1:
            problems.append(
                f"{path.name}: {counts[key]} output rows for input {key[0]} / {key[1]!r}"
            )
    for key in counts:
        if key in skipped:
            problems.append(f"{path.name}: output row {key} was dropped")
        elif key not in expected:
            problems.append(f"{path.name}: output row {key} is not in {inputs_path.name}")
    for row in rows:
        if not isinstance(row, dict):
            continue
        key = (row.get("clip_id"), row.get("question"))
        if key in expected and row.get("label") != expected[key]:
            problems.append(
                f"{path.name}: {key[0]} / {key[1]!r} label {row.get('label')!r} != input "
                f"label {expected[key]!r}"
            )
        if row.get("batch_id") != inputs_path.stem:
            problems.append(
                f"{path.name}: {key[0]} / {key[1]!r} batch_id {row.get('batch_id')!r} != "
                f"{inputs_path.stem!r}"
            )
    if all(counts.get(key) == 1 for key in order) and len(got) == len(order) and got != order:
        problems.append(f"{path.name}: rows are not in the input order")
    return problems


def assemble_aqa_pairs(batch_dir: Path, out_path: Path) -> int:
    """Merge the batch files `pairs-*.jsonl` of `batch_dir` (not its subfolders, so the
    `inputs/` folder is skipped) into `out_path`, sorted by `clip_id` and `question`. Raises on
    a malformed row or a question that two rows answer. Returns the number of rows."""
    batch_dir, out_path = Path(batch_dir), Path(out_path)
    rows = []
    for path in sorted(batch_dir.glob(f"{BATCH_PREFIX}*.jsonl")):
        load_aqa_pairs(path)  # raises on a malformed row
        rows += _read_jsonl(path)
    keys = [(row["clip_id"], row["question"]) for row in rows]
    if len(set(keys)) != len(keys):
        duplicated = sorted({key for key in keys if keys.count(key) > 1})
        raise ValueError(f"questions answered by more than one row: {duplicated[:10]}")
    rows.sort(key=lambda row: (row["clip_id"], row["question"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return len(rows)
