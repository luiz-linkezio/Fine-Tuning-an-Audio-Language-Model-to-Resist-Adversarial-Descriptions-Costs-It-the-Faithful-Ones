"""Map generated text to a label of the task's closed answer set.

The base paper does not describe how answers are matched. Rules to implement: normalise
case and punctuation, accept an exact match or a unique answer mention, and mark
anything else as unparsed (counted as wrong, and reported separately).
"""

import re

from lwim.data.mcr_bench import ANSWERS

# How a generated answer becomes a label: "strict", "mention" or "alias" (Section 5 of the
# reproduction notebook). What to do when one answer names several labels: "none" (count it
# as wrong), "first" or "last".
MATCH_MODE = "mention"
ON_MULTIPLE = "none"

LABEL_ALIASES = {
    "AQA": {},
    "SER": {
        "sad": ["sadness"],
        "happy": ["happiness", "joy", "joyful"],
        "fearful": ["fear", "afraid", "scared"],
        "angry": ["anger"],
        "surprised": ["surprise"],
        "disgusted": ["disgust"],
    },
    "VSC": {
        "Laughter": ["laugh", "laughing", "laughs"],
        "Sigh": ["sighing", "sighs"],
        "Cough": ["coughing", "coughs"],
        "Throat clearing": [
            "clearing throat",
            "clearing the throat",
            "clearing his throat",
            "clearing her throat",
            "clearing their throat",
            "clears throat",
        ],
        "Sneeze": ["sneezing", "sneezes"],
        "Sniff": ["sniffing", "sniffs", "sniffle", "sniffling"],
    },
}
ALL_MATCH_MODES = ["strict", "mention", "alias"]  # from the strictest rule to the most lenient


def normalize_answer(text):
    """Lower case, single spaces, and no quotes or punctuation around the answer."""
    text = re.sub(r"\s+", " ", text.casefold()).strip()
    return text.strip(" \"'`.,;:!?()[]*")


def phrase_pattern(phrase):
    """Whole-word match; the words of a phrase may be joined by spaces or hyphens."""
    words = [re.escape(word) for word in re.split(r"[\s-]+", phrase.casefold())]
    return re.compile(r"(?<![a-z0-9])" + r"[\s-]+".join(words) + r"(?![a-z0-9])")


def mention_positions(text, phrases):
    """Where each whole-word mention of any of the phrases starts in the text."""
    positions = []
    for phrase in phrases:
        positions += [match.start() for match in phrase_pattern(phrase).finditer(text)]
    return positions


def find_labels(text, task, with_aliases):
    """Labels named in the text, each with the positions of its first and last mention."""
    found = {}
    for label in ANSWERS[task]:
        phrases = [label] + (LABEL_ALIASES[task].get(label, []) if with_aliases else [])
        positions = mention_positions(text, phrases)
        if positions:
            found[label] = (min(positions), max(positions))
    return found


def parse_answer(text, task, mode=None, on_multiple=None):
    """Returns (label or None, status). The label is always spelled as in the data."""
    mode = MATCH_MODE if mode is None else mode
    on_multiple = ON_MULTIPLE if on_multiple is None else on_multiple
    text = normalize_answer(text)
    for label in ANSWERS[task]:
        if text == label.casefold():
            return label, "exact"
    if mode == "strict":
        return None, "none"

    found = find_labels(text, task, with_aliases=False)
    if not found and mode == "alias":
        # Aliases are consulted only when no label is named literally,
        # so "alias" never contradicts "mention".
        found = find_labels(text, task, with_aliases=True)
    if not found:
        return None, "none"
    if len(found) == 1:
        return next(iter(found)), "mention"
    if on_multiple == "first":
        return min(found, key=lambda label: found[label][0]), "ambiguous"
    if on_multiple == "last":
        return max(found, key=lambda label: found[label][1]), "ambiguous"
    return None, "ambiguous"
