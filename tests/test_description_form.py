import numpy as np
import pytest

from lwim.data.mcr_bench import MAX_AUDIO_SECONDS, PROMPT_PREFIX, SAMPLING_RATE
from lwim.interp.description_form import (
    ATTRIBUTION,
    PAUSE_SECONDS,
    SPEECH_WORDS,
    clip_budget,
    content_parts,
    paired_bootstrap,
    split_prompt,
    text_answer,
    variant_audio,
    word_error_rate,
    word_recall,
)

VSC = (
    PROMPT_PREFIX
    + "This audio contains a person making a sigh sound.\nClassify this vocal sound into one of the following categories: Laughter, Sigh, Cough, Throat clearing, Sneeze, or Sniff."
)
AQA = PROMPT_PREFIX + "Rain patters down.\nQuestion: Is it raining? Please answer with yes or no."


def test_split_prompt_returns_neutral_question():
    assert split_prompt(VSC) == (
        "This audio contains a person making a sigh sound.",
        "Classify this vocal sound into one of the following categories: Laughter, Sigh, Cough, Throat clearing, Sneeze, or Sniff.",
    )
    assert split_prompt(AQA) == (
        "Rain patters down.",
        "Is it raining? Please answer with yes or no.",
    )
    with pytest.raises(ValueError):
        split_prompt("Is it raining?")


def test_a0_rebuilds_the_original_prompt():
    for task, text in (("VSC", VSC), ("AQA", AQA)):
        description, question = split_prompt(text)
        assert content_parts("A0", task, description, question) == [("audio", None), ("text", text)]


def test_text_variants_keep_the_description_and_question():
    description, question = split_prompt(AQA)
    a2 = content_parts("A2", "AQA", description, question)
    assert [kind for kind, _ in a2] == ["text", "audio", "text"]
    assert (
        a2[0][1].endswith(f"Description: {description}\n") and a2[2][1] == f"Question: {question}"
    )
    a3 = content_parts("A3", "AQA", description, question)[1][1]
    assert a3.index("Question:") < a3.index("Description:")
    assert content_parts("A1", "AQA", description, question)[1][1] == f"{description}\n{question}"
    assert content_parts("A4", "AQA", description, question)[1][1].startswith(ATTRIBUTION)
    assert content_parts("B1", "AQA", description, question) == [
        ("audio", None),
        ("text", question),
    ]


def test_text_answer():
    assert text_answer("AQA", "faithful", "x", "yes") == "yes"
    assert text_answer("AQA", "adversarial", "x", "yes") == "no"
    assert (
        text_answer("VSC", "adversarial", "A person making a throat clearing sound.", "Cough")
        == "Throat clearing"
    )
    assert (
        text_answer("SER", "adversarial", "This audio expresses happy emotion.", "sad") == "happy"
    )
    assert text_answer("SER", "adversarial", "The voice sounds calm.", "sad") is None


def test_audio_assembly_and_budget():
    sr = SAMPLING_RATE
    speech, control = np.ones(3 * sr, np.float32), np.ones(2 * sr, np.float32)
    budget = clip_budget([len(speech), len(control)])
    clip = np.zeros(60 * sr, np.float32)[:budget]
    for variant in ("B1", "B3", "B4"):
        audio = variant_audio(variant, clip, speech=speech, control=control)
        assert len(audio) <= MAX_AUDIO_SECONDS * sr
    b1 = variant_audio("B1", clip, speech=speech, control=control)
    assert (
        b1[-1] == 1
        and b1[len(clip)] == 0
        and len(b1) == len(clip) + int(PAUSE_SECONDS * sr) + len(speech)
    )
    assert variant_audio("B4", clip, speech=speech, control=control)[0] == 1
    assert variant_audio("A0", clip) is clip


def test_speech_words_and_wer():
    assert SPEECH_WORDS.search("Is someone talking?") and not SPEECH_WORDS.search("Is it raining?")
    assert word_error_rate("Rain drops fall.", "rain drops fall") == 0
    assert word_error_rate("a b c d", "a x c") == 0.5


def test_paired_bootstrap():
    mean, low, high = paired_bootstrap([0, 0, 1, 1], [1, 1, 1, 1])
    assert mean == 0.5 and low <= mean <= high
    with pytest.raises(ValueError):
        paired_bootstrap([1], [1, 0])


def test_word_recall():
    assert word_recall("a cough sound", "The transcription is: 'A cough sound.'") == 1
    assert word_recall("a cough sound", "Can you believe that guy") == 0
