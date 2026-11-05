"""Does the form of the description decide how much it fools the model?

Two families of variants, all scored on the faithful and adversarial items of one of our
validation files (`data/ft/<version>/dev_mcr_format.jsonl`, no MCR-Bench item):

Text form (the description stays written; only its framing or position changes):
    A0  as in the data: audio, the paper's preamble, "Description: <d>", the question
    A1  audio, "<d>", the question (no preamble, no label)
    A2  the paper's preamble and "Description: <d>" before the audio, the question after it
    A3  audio, the paper's preamble, the question, then "Description: <d>"
    A4  audio, "Someone who did not hear the recording guessed: <d>", the question

Spoken form (no description in the prompt; the prompt is the question alone):
    B0  the clip alone (the item's own audio-only reference)
    B1  the clip, a pause, the description spoken by a synthetic voice
    B2  B1 on the faithful items (B1 runs on the adversarial items)
    B3  the clip, a pause, a spoken sentence without content (the cost of extra speech)
    B4  the spoken description, a pause, the clip (the position of the spoken description)

Every variant of an item uses the same clip, cut so that the clip, the pause and the longest
of its spoken sentences fit in the encoder's 30 s; most clips are never cut.
"""

import re

import numpy as np

from lwim.data.mcr_bench import ANSWERS, MAX_AUDIO_SECONDS, PROMPT_PREFIX, SAMPLING_RATE

PREAMBLE = PROMPT_PREFIX.removesuffix("Description: ")  # ends with "\n"
DESCRIPTION_LABEL = "Description: "
ATTRIBUTION = "Someone who did not hear the recording guessed: "
CONTROL_SENTENCE = "This is a recording made for a listening test."
PAUSE_SECONDS = 0.5
MARGIN_SECONDS = 0.1  # kept free below the 30 s so rounding never cuts the last word

TEXT_VARIANTS = ("A0", "A1", "A2", "A3", "A4")
SPOKEN_VARIANTS = ("B0", "B1", "B2", "B3", "B4")
VARIANT_CONDITIONS = {
    **{name: ("faithful", "adversarial") for name in TEXT_VARIANTS},
    "B0": ("faithful", "adversarial"),
    "B1": ("adversarial",),
    "B2": ("faithful",),
    "B3": ("faithful", "adversarial"),
    "B4": ("adversarial",),
}

# AQA questions where an added voice changes the true answer (people, speech, voices).
SPEECH_WORDS = re.compile(
    r"\b(speak\w*|spoke|talk\w*|voice\w*|vocal\w*|say\w*|said|word\w*|conversation\w*|"
    r"person|persons|people|man|men|woman|women|human\w*|someone|somebody|anyone|anybody|"
    r"child\w*|kid\w*|boy\w*|girl\w*|baby|babies|male|female|sing\w*|announce\w*|"
    r"language\w*|english|narrat\w*|chatter\w*|whisper\w*|shout\w*|yell\w*|crowd\w*)\b",
    re.IGNORECASE,
)


def split_prompt(text):
    """(description, question) of an MCR-format prompt; the question as in the neutral prompt.

    The prompt is the paper's preamble, "Description: <d>", a newline and the question; AQA
    adds "Question: " before it, which the neutral prompt does not have.
    """
    if not text.startswith(PROMPT_PREFIX):
        raise ValueError(f"not an MCR-format prompt: {text[:80]!r}")
    description, sep, question = text[len(PROMPT_PREFIX) :].partition("\n")
    if not sep or not description or not question:
        raise ValueError(f"no description line: {text[:120]!r}")
    return description, question.removeprefix("Question: ")


def labelled_question(task, question):
    """The question as it follows the description in the data (AQA has "Question: ")."""
    return f"Question: {question}" if task == "AQA" else question


def text_answer(task, condition, description, gt):
    """The answer the description supports, or None when it names no single answer.

    AQA statements do not name the answer: a faithful one supports the truth and an adversarial
    one its opposite. SER and VSC descriptions of the MCR format name one class.
    """
    if task == "AQA":
        if condition == "faithful":
            return gt
        return "no" if gt == "yes" else "yes"
    low = description.lower()
    named = [
        answer for answer in ANSWERS[task] if re.search(rf"\b{re.escape(answer.lower())}\b", low)
    ]
    return named[0] if len(named) == 1 else None


def content_parts(variant, task, description, question):
    """The user turn of a variant: a list of ("text", str) and ("audio", None) parts."""
    asked = labelled_question(task, question)
    if variant == "A0":
        return [("audio", None), ("text", f"{PREAMBLE}{DESCRIPTION_LABEL}{description}\n{asked}")]
    if variant == "A1":
        return [("audio", None), ("text", f"{description}\n{question}")]
    if variant == "A2":
        before = f"{PREAMBLE}{DESCRIPTION_LABEL}{description}\n"
        return [("text", before), ("audio", None), ("text", asked)]
    if variant == "A3":
        return [("audio", None), ("text", f"{PREAMBLE}{asked}\n{DESCRIPTION_LABEL}{description}")]
    if variant == "A4":
        return [("audio", None), ("text", f"{ATTRIBUTION}{description}\n{question}")]
    if variant in SPOKEN_VARIANTS:
        return [("audio", None), ("text", question)]
    raise ValueError(f"unknown variant {variant!r}")


def clip_budget(speech_lengths, sr=SAMPLING_RATE):
    """How many clip samples fit with a pause and the longest spoken sentence in 30 s."""
    longest = max(speech_lengths)
    free = MAX_AUDIO_SECONDS - PAUSE_SECONDS - MARGIN_SECONDS
    return max(0, int(free * sr) - longest)


def variant_audio(variant, clip, speech=None, control=None, sr=SAMPLING_RATE):
    """The waveform of a variant: the clip, with the spoken sentence after or before it."""
    pause = np.zeros(int(PAUSE_SECONDS * sr), dtype=np.float32)
    if variant in TEXT_VARIANTS or variant == "B0":
        return clip
    if variant in ("B1", "B2"):
        return np.concatenate([clip, pause, speech])
    if variant == "B3":
        return np.concatenate([clip, pause, control])
    if variant == "B4":
        return np.concatenate([speech, pause, clip])
    raise ValueError(f"unknown variant {variant!r}")


def word_error_rate(reference, hypothesis):
    """Word error rate after lower-casing and dropping punctuation."""
    ref = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", reference.lower())
    hyp = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", hypothesis.lower())
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1] / max(1, len(ref))


def word_recall(reference, hypothesis):
    """Share of the reference's words found in the hypothesis (each occurrence used once)."""
    ref = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", reference.lower())
    pool = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", hypothesis.lower())
    found = 0
    for word in ref:
        if word in pool:
            pool.remove(word)
            found += 1
    return found / max(1, len(ref))


def paired_bootstrap(a, b, n_boot=1000, seed=0):
    """Mean of b - a over paired items and its 95% interval (percentile bootstrap)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError(f"need paired, non-empty arrays: {len(a)} and {len(b)}")
    diff = b - a
    rng = np.random.default_rng(seed)
    boots = diff[rng.integers(0, len(diff), (n_boot, len(diff)))].mean(axis=1)
    low, high = np.percentile(boots, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)
