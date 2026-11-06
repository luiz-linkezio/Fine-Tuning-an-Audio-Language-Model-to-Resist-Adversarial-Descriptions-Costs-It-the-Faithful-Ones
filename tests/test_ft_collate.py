"""Tests for `lwim.ft.collate`: the training prompt is the evaluation prompt, labels cover only
the answer and the end-of-turn token, long audio is cut at 30 s, and batches pad on the right.

These tests use the real processor of the pinned revision from the local Hugging Face cache and
are skipped when it is not there.
"""

import numpy as np
import pytest
import soundfile as sf
import torch

from lwim.data.mcr_bench import SAMPLING_RATE, load_audio
from lwim.ft.collate import END_OF_TURN_ID, IGNORE_INDEX, PAD_ID, AudioCollator, encode_example
from lwim.model.loader import MODEL_ID, REVISION
from lwim.model.prompts import build_inputs, expected_audio_tokens

TEXT = "Description: someone clears their throat.\nWhat vocal sound is this?"


@pytest.fixture(scope="module")
def processor():
    from transformers import AutoProcessor

    try:
        return AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
    except OSError as error:
        pytest.skip(f"processor of the pinned revision not in the local HF cache: {error}")


def write_wav(path, seconds, seed=0):
    rng = np.random.default_rng(seed)
    waveform = (0.1 * rng.standard_normal(int(seconds * SAMPLING_RATE))).astype(np.float32)
    sf.write(path, waveform, SAMPLING_RATE)
    return str(path)


def test_constants_match_the_tokenizer(processor):
    assert processor.tokenizer.convert_tokens_to_ids("<|im_end|>") == END_OF_TURN_ID == 151645
    assert processor.tokenizer.pad_token_id == PAD_ID == 151643


def test_prompt_matches_build_inputs(processor, tmp_path):
    audio_path = write_wav(tmp_path / "clip.wav", 2.0)
    example = encode_example(processor, TEXT, audio_path, "Throat clearing")
    _, reference, _ = build_inputs(processor, TEXT, load_audio(audio_path))
    n_prompt = reference["input_ids"].shape[1]
    assert torch.equal(example["input_ids"][:n_prompt], reference["input_ids"][0])
    assert torch.equal(example["input_features"], reference["input_features"][0])
    assert torch.equal(example["feature_attention_mask"], reference["feature_attention_mask"][0])
    assert example["attention_mask"].tolist() == [1] * example["input_ids"].shape[0]


def test_labels_only_on_answer_and_end(processor, tmp_path):
    audio_path = write_wav(tmp_path / "clip.wav", 2.0)
    example = encode_example(processor, TEXT, audio_path, "Throat clearing")
    answer_ids = processor.tokenizer("Throat clearing", add_special_tokens=False)["input_ids"]
    labels = example["labels"]
    labelled = labels[labels != IGNORE_INDEX].tolist()
    assert labelled == answer_ids + [END_OF_TURN_ID]
    # The labelled tokens are the last ones and repeat the input ids (the shift happens in the loss).
    n_labelled = len(labelled)
    assert (labels[:-n_labelled] == IGNORE_INDEX).all()
    assert labels[-n_labelled:].tolist() == example["input_ids"][-n_labelled:].tolist()


def test_long_audio_cut_at_30s(processor, tmp_path):
    audio_path = write_wav(tmp_path / "long.wav", 45.0)
    example = encode_example(processor, TEXT, audio_path, "Cough")
    n_audio_tokens = int((example["input_ids"] == processor.audio_token_id).sum())
    assert n_audio_tokens == expected_audio_tokens(45 * SAMPLING_RATE) == 750


def test_collator_pads_right_with_151643(processor, tmp_path):
    short = encode_example(processor, TEXT, write_wav(tmp_path / "a.wav", 1.0), "Sigh")
    long = encode_example(
        processor, TEXT, write_wav(tmp_path / "b.wav", 3.0, seed=1), "Throat clearing"
    )
    batch = AudioCollator(processor)([short, long])
    n_short, n_long = short["input_ids"].shape[0], long["input_ids"].shape[0]
    assert n_short < n_long
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape
    assert batch["input_ids"].shape == (2, n_long)
    assert batch["input_features"].shape == (2, *short["input_features"].shape)
    assert batch["feature_attention_mask"].shape == (2, *short["feature_attention_mask"].shape)
    # Row 0: the example, then padding on the right.
    assert torch.equal(batch["input_ids"][0, :n_short], short["input_ids"])
    assert (batch["input_ids"][0, n_short:] == PAD_ID).all()
    assert (batch["labels"][0, n_short:] == IGNORE_INDEX).all()
    assert (batch["attention_mask"][0, n_short:] == 0).all()
    assert (batch["attention_mask"][0, :n_short] == 1).all()
    # Row 1: untouched; padding never uses the end-of-turn token.
    assert torch.equal(batch["input_ids"][1], long["input_ids"])
    assert torch.equal(batch["labels"][1], long["labels"])
    assert int((batch["input_ids"] == END_OF_TURN_ID).sum()) == int(
        (short["input_ids"] == END_OF_TURN_ID).sum() + (long["input_ids"] == END_OF_TURN_ID).sum()
    )
    assert torch.equal(batch["input_features"][0], short["input_features"])
    assert torch.equal(batch["input_features"][1], long["input_features"])


def test_collator_stacks_loss_weights(processor, tmp_path):
    first = encode_example(processor, TEXT, write_wav(tmp_path / "a.wav", 1.0), "Sigh")
    second = encode_example(processor, TEXT, write_wav(tmp_path / "b.wav", 2.0, seed=1), "Cough")
    first["loss_weight"] = torch.tensor(1.0)
    second["loss_weight"] = torch.tensor(0.25)
    batch = AudioCollator(processor)([first, second])
    assert batch["loss_weights"].dtype == torch.float32
    assert batch["loss_weights"].tolist() == [1.0, 0.25]
    assert "loss_weight" not in batch
    # examples without the key give batches without it
    assert "loss_weights" not in AudioCollator(processor)(
        [encode_example(processor, TEXT, write_wav(tmp_path / "c.wav", 1.0), "Sigh")]
    )


def test_encode_example_accepts_waveform_and_path_identically(processor, tmp_path):
    audio_path = write_wav(tmp_path / "clip.wav", 2.0)
    from_path = encode_example(processor, TEXT, audio_path, "Throat clearing")
    from_waveform = encode_example(processor, TEXT, load_audio(audio_path), "Throat clearing")
    assert from_path.keys() == from_waveform.keys()
    for key in from_path:
        assert torch.equal(from_path[key], from_waveform[key]), key
