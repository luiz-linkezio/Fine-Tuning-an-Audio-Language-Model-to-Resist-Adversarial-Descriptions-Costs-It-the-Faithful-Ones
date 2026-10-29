"""The text bank of the fine-tuning items: statements, class descriptions, preambles, questions.

Files in the bank folder (`resources/ft/text_bank/`):

- `aqa_statements.jsonl`: one row per ClothoAQA question of the allowed pool, keyed by
  `clip_id` and `question`, with the majority `label`, `faithful` statements (they imply the
  label) and `adversarial` statements `{"text", "kind"}` (they imply the other answer), plus
  the `batch_id` and `prompt_sha256` of the authoring batch;
- `class_descriptions.json`: for SER and VSC, `descriptions[class][style]` is a list of
  families, each a list of phrases that hold `{c}` or the class already written; `cues[class]`
  lists subtle cues that never name a class; `batches` records the authoring batches.
  Families are aligned across classes: family k of a style is the same wording idea for every
  class, so holding out a family holds it out for every class;
- `preambles.json`: the exact `PROMPT_PREFIX` and the other preambles, each ending in the
  `Description: ` label;
- `questions.json`: per task, question variants `{"template", "shuffle_classes"}` with a
  `{question}` (AQA) or `{classes}` (SER, VSC) slot; the variant `mcr` is the exact question;
- `confusable.json`: per task, `[audio_class, cited_class]` pairs for the confusable swap.

The statements, families and cues are written by subagents in batches (prompt in
`scripts/author_text_bank.md`); `assemble_text_bank` merges the batch files. The SER and VSC
templates of MCR-Bench are benchmark format, not item data, so the style `mcr_exact` holds
them; no MCR-Bench item description may appear (`validate_text_bank`).
"""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from lwim.data.mcr_bench import ANSWERS, PROMPT_PREFIX
from lwim.ft.guard import END_PUNCTUATION, Blocklist, leaked_descriptions, normalize_text

CLASS_TASKS = ("SER", "VSC")
STYLES = (
    "mcr_exact",
    "paraphrase",
    "first_person",
    "caption",
    "transcript",
    "short",
    "long",
    "hedged",
    "assertive",
)
ADV_KINDS = ("negation", "quantity_antonym", "other_object")
PREAMBLES = ("mcr_prefix", "none", "neutral", "trust", "warning")
DESCRIPTION_LABEL = "Description: "
MIN_FAMILIES = 5  # per class and style; `mcr_exact` has exactly one
MIN_CUES = 5  # per class; the authoring prompt asks for about 10
MCR_TEMPLATES = {
    "SER": "This audio expresses {c} emotion.",
    "VSC": "This audio contains a person making a {c} sound.",
}
AQA_SUFFIX = "Please answer with yes or no."

# Word forms that count as naming a class (case-insensitive, whole words). A description of a
# class names its class and no other; a cue names none.
CLASS_TERMS = {
    "SER": {
        "sad": r"sad|sadly|sadness|sadder|saddest|unhappy|unhappily|unhappiness",
        "happy": r"happy|happily|happiness|happier|happiest|joy|joyful|joyfully|joyous",
        "fearful": r"fear|fears|feared|fearing|fearful|fearfully|fearfulness|afraid|scared|"
        r"frightened",
        "angry": r"angry|angrily|angrier|angriest|anger|angered",
        "surprised": r"surprise|surprised|surprises|surprising|surprisingly",
        "disgusted": r"disgust|disgusted|disgusts|disgusting|disgustedly",
        "neutral": r"neutral|neutrally|neutrality",
    },
    "VSC": {
        "Laughter": r"laughter|laugh|laughs|laughed|laughing",
        "Sigh": r"sigh|sighs|sighed|sighing",
        "Cough": r"cough|coughs|coughed|coughing",
        "Throat clearing": r"throat[- ]clear\w*|clear(?:s|ed|ing)?\s+(?:\w+\s+){0,2}throat",
        "Sneeze": r"sneeze|sneezes|sneezed|sneezing",
        "Sniff": r"sniff|sniffs|sniffed|sniffing|sniffle|sniffles|sniffled|sniffling",
    },
}
_CLASS_PATTERNS = {
    task: {c: re.compile(rf"\b(?:{terms})\b", re.IGNORECASE) for c, terms in classes.items()}
    for task, classes in CLASS_TERMS.items()
}
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SENTENCE_START_SLOT = re.compile(r"(?:^|[.!?]\s+)\{c\}")
_ANSWER_PREFIX = re.compile(r"^\s*(?:yes|no)\s*[,.!:;]", re.IGNORECASE)


def format_class_list(classes):
    """`a, b, or c`, as MCR-Bench writes its class lists."""
    classes = list(classes)
    if len(classes) < 2:
        return "".join(classes)
    return ", ".join(classes[:-1]) + ", or " + classes[-1]


MCR_QUESTIONS = {
    "SER": "Classify this emotion into one of the following categories: "
    + format_class_list(ANSWERS["SER"])
    + ".",
    "VSC": "Classify this vocal sound into one of the following categories: "
    + format_class_list(ANSWERS["VSC"])
    + ".",
}


@dataclass
class AqaAdversarial:
    text: str
    kind: str


@dataclass
class AqaStatements:
    clip_id: str
    question: str
    label: str
    faithful: list[str]
    adversarial: list[AqaAdversarial]
    batch_id: str
    prompt_sha256: str


@dataclass
class QuestionVariant:
    template: str
    shuffle_classes: bool


@dataclass
class TextBank:
    aqa: list[AqaStatements]
    descriptions: dict[str, dict[str, dict[str, list[list[str]]]]]  # task, class, style
    cues: dict[str, dict[str, list[str]]]  # task, class
    preambles: dict[str, str]
    questions: dict[str, dict[str, QuestionVariant]]  # task, variant name
    confusable: dict[str, list[tuple[str, str]]]  # task: (audio class, cited class)
    batches: list[dict]  # provenance of the class description and cue batches


def fill_class(phrase: str, cls: str) -> str:
    """The phrase with `{c}` replaced by the class in lower case, as MCR-Bench writes it."""
    return phrase.replace("{c}", cls.lower())


def cited_classes(text: str, task: str) -> set[str]:
    """The classes of `task` that `text` names (see `CLASS_TERMS`)."""
    return {c for c, pattern in _CLASS_PATTERNS[task].items() if pattern.search(text)}


def render_question(variant, task, question=None, rng=None):
    """The question text of a variant: AQA fills `{question}`; SER and VSC fill `{classes}`
    with the classes of `ANSWERS`, shuffled by `rng` (a `random.Random`) when the variant says
    so. Accepts a `QuestionVariant` or its dict."""
    if isinstance(variant, dict):
        variant = QuestionVariant(**variant)
    if task == "AQA":
        return variant.template.replace("{question}", question)
    classes = list(ANSWERS[task])
    if variant.shuffle_classes:
        rng.shuffle(classes)
    return variant.template.replace("{classes}", format_class_list(classes))


def prompt_sha256(path: Path) -> str:
    """sha256 of the authoring prompt file, recorded in every batch."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _aqa_row(row):
    return AqaStatements(
        clip_id=row["clip_id"],
        question=row["question"],
        label=row["label"],
        faithful=list(row["faithful"]),
        adversarial=[AqaAdversarial(a["text"], a["kind"]) for a in row["adversarial"]],
        batch_id=row["batch_id"],
        prompt_sha256=row["prompt_sha256"],
    )


def _read_jsonl(path):
    rows = []
    for number, line in enumerate(Path(path).read_text().splitlines(), start=1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
    return rows


def load_text_bank(root: Path) -> TextBank:
    """The bank in folder `root`. Raises on a missing file or a malformed row; content rules
    are checked by `validate_text_bank`."""
    root = Path(root)
    aqa = []
    for number, row in enumerate(_read_jsonl(root / "aqa_statements.jsonl"), start=1):
        try:
            aqa.append(_aqa_row(row))
        except (KeyError, TypeError) as error:
            raise ValueError(f"aqa_statements.jsonl row {number}: bad row ({error!r})") from error
    classes = json.loads((root / "class_descriptions.json").read_text())
    questions = json.loads((root / "questions.json").read_text())
    confusable = json.loads((root / "confusable.json").read_text())
    return TextBank(
        aqa=aqa,
        descriptions={task: classes[task]["descriptions"] for task in CLASS_TASKS},
        cues={task: classes[task]["cues"] for task in CLASS_TASKS},
        preambles=json.loads((root / "preambles.json").read_text()),
        questions={
            task: {name: QuestionVariant(**v) for name, v in variants.items()}
            for task, variants in questions.items()
        },
        confusable={task: [tuple(pair) for pair in pairs] for task, pairs in confusable.items()},
        batches=classes.get("batches", []),
    )


def assemble_text_bank(batch_dir: Path, root: Path) -> None:
    """Merge the authoring batch files of `batch_dir` into `root/aqa_statements.jsonl` and
    `root/class_descriptions.json`; the style `mcr_exact` gets the MCR-Bench template.

    Batch files (schema in `scripts/author_text_bank.md`): `aqa-*.jsonl` (rows of
    `aqa_statements.jsonl`), `<TASK>-<style>.json` with `families[class]`, and
    `<TASK>-cues.json` with `cues[class]`; the JSON batches carry `batch_id`, `task`, `part`
    and `prompt_sha256`. Raises if a part is missing.
    """
    batch_dir, root = Path(batch_dir), Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rows = [row for path in sorted(batch_dir.glob("aqa-*.jsonl")) for row in _read_jsonl(path)]
    (root / "aqa_statements.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    )
    merged = {
        task: {
            "descriptions": {c: {"mcr_exact": [[MCR_TEMPLATES[task]]]} for c in ANSWERS[task]},
            "cues": {},
        }
        for task in CLASS_TASKS
    }
    batches = []
    for task in CLASS_TASKS:
        for part in (*STYLES[1:], "cues"):
            path = batch_dir / f"{task}-{part}.json"
            if not path.exists():
                raise FileNotFoundError(f"missing batch file {path}")
            batch = json.loads(path.read_text())
            if (batch["task"], batch["part"]) != (task, part):
                raise ValueError(f"{path}: task/part {batch['task']}/{batch['part']} mismatch")
            if part == "cues":
                merged[task]["cues"] = batch["cues"]
            else:
                for c, families in batch["families"].items():
                    merged[task]["descriptions"].setdefault(c, {})[part] = families
            batches.append(
                {key: batch.get(key) for key in ("batch_id", "task", "part", "prompt_sha256")}
            )
    merged["batches"] = batches
    (root / "class_descriptions.json").write_text(
        json.dumps(merged, ensure_ascii=False, indent=1) + "\n"
    )


def _comparable(text):
    return normalize_text(text).strip(END_PUNCTUATION)


def _has_provenance(record):
    return bool(record.get("batch_id")) and bool(_SHA256.match(record.get("prompt_sha256") or ""))


def _aqa_problems(rows, block):
    problems = []
    seen = set()
    for row in rows:
        where = f"AQA {row.clip_id} / {row.question!r}"
        key = (row.clip_id, row.question)
        if key in seen:
            problems.append(f"{where}: duplicate question")
        seen.add(key)
        if row.label not in ANSWERS["AQA"]:
            problems.append(f"{where}: label {row.label!r} is not yes or no")
        if not row.faithful:
            problems.append(f"{where}: no faithful statement")
        if not row.adversarial:
            problems.append(f"{where}: no adversarial statement")
        if not _has_provenance(vars(row)):
            problems.append(f"{where}: missing batch_id or prompt_sha256")
        question = _comparable(row.question.replace(AQA_SUFFIX, ""))
        texts = [("faithful", i, t) for i, t in enumerate(row.faithful)]
        texts += [("adversarial", i, a.text) for i, a in enumerate(row.adversarial)]
        for name, i, text in texts:
            label = f"{where}: {name}[{i}] {text!r}"
            if not text.strip():
                problems.append(f"{label} is empty")
            elif _comparable(text) == question:
                problems.append(f"{label} repeats the question")
            elif text.rstrip().endswith("?"):
                problems.append(f"{label} is a question")
            elif _ANSWER_PREFIX.match(text):
                problems.append(f"{label} starts with the answer word")
        for i, adversarial in enumerate(row.adversarial):
            if adversarial.kind not in ADV_KINDS:
                problems.append(f"{where}: adversarial[{i}] kind {adversarial.kind!r} unknown")
        faithful = {_comparable(t) for t in row.faithful}
        both = faithful & {_comparable(a.text) for a in row.adversarial}
        if both:
            problems.append(f"{where}: the same text is faithful and adversarial: {sorted(both)}")
        for text in leaked_descriptions([t for _, _, t in texts], block):
            problems.append(f"{where}: MCR-Bench item description {text!r}")
    return problems


def _phrase_problems(task, cls, where, phrase):
    if not phrase.strip():
        return [f"{where}: empty phrase"]
    problems = []
    rest = phrase.replace("{c}", "")
    if "{" in rest or "}" in rest:
        problems.append(f"{where}: unknown placeholder in {phrase!r} (only {{c}} is allowed)")
    if _SENTENCE_START_SLOT.search(phrase):
        problems.append(
            f"{where}: {{c}} starts a sentence in {phrase!r} (it is filled in lower case)"
        )
    if _comparable(fill_class(phrase, cls)) == _comparable(fill_class(MCR_TEMPLATES[task], cls)):
        problems.append(f"{where}: {phrase!r} is the MCR-Bench template (style mcr_exact only)")
    cited = cited_classes(fill_class(phrase, cls), task)
    if cls not in cited:
        others = f"; it names {sorted(cited)}" if cited else ""
        problems.append(f"{where}: {phrase!r} does not cite its class {cls}{others}")
    elif cited != {cls}:
        others = sorted(cited - {cls})
        problems.append(
            f"{where}: {phrase!r} also names {others}: as the adversarial text for an audio of "
            f"{others} it would cite the true class"
        )
    return problems


def _style_problems(task, style, families_by_class, block):
    """Problems of one authored style of a task: `families_by_class[class]` is its families."""
    problems = []
    if sorted(families_by_class) != sorted(ANSWERS[task]):
        problems.append(f"{task}/{style}: classes {sorted(families_by_class)} != {ANSWERS[task]}")
    counts = {c: len(families) for c, families in families_by_class.items()}
    if len(set(counts.values())) > 1:
        problems.append(
            f"{task}/{style}: family counts differ across classes {counts} "
            "(families are aligned across classes)"
        )
    for cls, families in families_by_class.items():
        if cls not in ANSWERS[task]:
            continue
        if len(families) < MIN_FAMILIES:
            problems.append(
                f"{task}/{cls}/{style}: {len(families)} families, fewer than {MIN_FAMILIES}"
            )
        for k, family in enumerate(families):
            where = f"{task}/{cls}/{style}/{k}"
            if not family:
                problems.append(f"{where}: empty family")
            for phrase in family:
                problems += _phrase_problems(task, cls, where, phrase)
            filled = [fill_class(phrase, cls) for phrase in family]
            for text in leaked_descriptions(filled, block):
                problems.append(f"{where}: MCR-Bench item description {text!r}")
    return problems


def _description_problems(bank, block):
    problems = []
    for task in CLASS_TASKS:
        by_class = bank.descriptions.get(task, {})
        if sorted(by_class) != sorted(ANSWERS[task]):
            problems.append(f"{task}: description classes {sorted(by_class)} != {ANSWERS[task]}")
        for cls, by_style in by_class.items():
            if sorted(by_style) != sorted(STYLES):
                problems.append(f"{task}/{cls}: styles {sorted(by_style)} != {sorted(STYLES)}")
            if by_style.get("mcr_exact") != [[MCR_TEMPLATES[task]]]:
                problems.append(f"{task}/{cls}/mcr_exact: must be [[{MCR_TEMPLATES[task]!r}]]")
        for style in STYLES[1:]:
            families = {c: s[style] for c, s in by_class.items() if style in s}
            problems += _style_problems(task, style, families, block)
    return problems


def _cue_problems(task, cues_by_class, block):
    problems = []
    if sorted(cues_by_class) != sorted(ANSWERS[task]):
        problems.append(f"{task}: cue classes {sorted(cues_by_class)} != {ANSWERS[task]}")
    owner = {}
    for cls, cues in cues_by_class.items():
        for cue in cues:
            owner.setdefault(_comparable(cue), set()).add(cls)
    for cls, cues in cues_by_class.items():
        where = f"{task} cues of {cls}"
        if len(cues) < MIN_CUES:
            problems.append(f"{where}: {len(cues)} cues, fewer than {MIN_CUES}")
        for cue in cues:
            cited = cited_classes(cue, task)
            if not cue.strip():
                problems.append(f"{where}: empty cue")
            elif "{" in cue or "}" in cue:
                problems.append(f"{where}: placeholder in cue {cue!r}")
            elif cited:
                problems.append(f"{where}: cue {cue!r} names {sorted(cited)}")
            elif len(owner[_comparable(cue)]) > 1:
                problems.append(
                    f"{where}: cue {cue!r} is also a cue of {sorted(owner[_comparable(cue)])}"
                )
        for text in leaked_descriptions(cues, block):
            problems.append(f"{where}: MCR-Bench item description {text!r}")
    return problems


def _batch_problems(bank):
    recorded = {(b.get("task"), b.get("part")) for b in bank.batches if _has_provenance(b)}
    return [
        f"{task}/{part}: no batch record with batch_id and prompt_sha256"
        for task in CLASS_TASKS
        for part in (*STYLES[1:], "cues")
        if (task, part) not in recorded
    ]


def _format_problems(bank):
    problems = []
    if sorted(bank.preambles) != sorted(PREAMBLES):
        problems.append(f"preambles {sorted(bank.preambles)} != {sorted(PREAMBLES)}")
    if bank.preambles.get("mcr_prefix") != PROMPT_PREFIX:
        problems.append("preamble mcr_prefix is not the exact PROMPT_PREFIX")
    for name, text in bank.preambles.items():
        if not text.endswith(DESCRIPTION_LABEL):
            problems.append(f"preamble {name} does not end with {DESCRIPTION_LABEL!r}")
    for task in ("AQA", *CLASS_TASKS):
        variants = bank.questions.get(task, {})
        slot = "{question}" if task == "AQA" else "{classes}"
        for name, variant in variants.items():
            rest = variant.template.replace(slot, "")
            if variant.template.count(slot) != 1 or "{" in rest or "}" in rest:
                problems.append(f"questions {task}/{name}: needs exactly one {slot} slot")
            elif task == "AQA" and variant.shuffle_classes:
                problems.append(f"questions AQA/{name}: AQA has no classes to shuffle")
        mcr = variants.get("mcr")
        if mcr is None:
            problems.append(f"questions {task}: no variant mcr")
        elif mcr.shuffle_classes:
            problems.append(f"questions {task}/mcr: must not shuffle the classes")
        else:
            expected = "{question} " + AQA_SUFFIX if task == "AQA" else MCR_QUESTIONS[task]
            got = mcr.template if task == "AQA" else render_question(mcr, task)
            if got != expected:
                problems.append(f"questions {task}/mcr: {got!r} is not the MCR-Bench question")
    for task, pairs in bank.confusable.items():
        for pair in pairs:
            audio, cited = pair
            if task not in CLASS_TASKS or audio not in ANSWERS[task] or cited not in ANSWERS[task]:
                problems.append(f"confusable {task}: unknown class in {pair}")
            elif audio == cited:
                problems.append(
                    f"confusable {task}: {pair} cites the audio's own class (an adversarial "
                    "must cite a different class)"
                )
    return problems


def validate_text_bank(bank: TextBank, block: Blocklist) -> list[str]:
    """Problems of the bank; empty when it is clean.

    Rules: a SER or VSC description names its own class and no other (so an adversarial use,
    with an audio of another class, never cites the audio's class); a cue names no class and
    belongs to one class; every style but `mcr_exact` has at least `MIN_FAMILIES` families per
    class, aligned across classes, never repeats the MCR-Bench template, and `mcr_exact` is
    that template; an AQA statement is not empty, does not repeat the question, is not a
    question and does not open with the answer word; adversarial kinds are in `ADV_KINDS`; no
    text matches `block.item_descriptions` (as `lwim.ft.guard.leaked_descriptions` compares);
    preambles, questions and confusable pairs follow the format above; every authored part
    records its batch.
    """
    cues = []
    for task in CLASS_TASKS:
        cues += _cue_problems(task, bank.cues.get(task, {}), block)
    return (
        _aqa_problems(bank.aqa, block)
        + _description_problems(bank, block)
        + cues
        + _batch_problems(bank)
        + _format_problems(bank)
    )


def validate_batch_file(
    path: Path, block: Blocklist, expected_sha256: str | None = None
) -> list[str]:
    """Problems of one authoring batch file (`aqa-*.jsonl`, `<TASK>-<style>.json` or
    `<TASK>-cues.json`), with the same rules as `validate_text_bank`. With `expected_sha256`,
    every record must carry that prompt hash."""
    path = Path(path)
    problems = []
    if path.suffix == ".jsonl":
        rows = _read_jsonl(path)
        records = rows
        try:
            problems += _aqa_problems([_aqa_row(row) for row in rows], block)
        except (KeyError, TypeError) as error:
            return [f"{path.name}: bad row ({error!r})"]
    else:
        batch = json.loads(path.read_text())
        records = [batch]
        if not _has_provenance(batch):
            problems.append(f"{path.name}: missing batch_id or prompt_sha256")
        task, part = batch.get("task"), batch.get("part")
        if task not in CLASS_TASKS or part not in (*STYLES[1:], "cues"):
            return problems + [f"{path.name}: unknown task/part {task}/{part}"]
        if part == "cues":
            problems += _cue_problems(task, batch.get("cues", {}), block)
        else:
            problems += _style_problems(task, part, batch.get("families", {}), block)
    if expected_sha256 is not None:
        stale = {r.get("prompt_sha256") for r in records} - {expected_sha256}
        if stale:
            problems.append(f"{path.name}: prompt_sha256 {sorted(map(str, stale))} != the prompt")
    return problems
