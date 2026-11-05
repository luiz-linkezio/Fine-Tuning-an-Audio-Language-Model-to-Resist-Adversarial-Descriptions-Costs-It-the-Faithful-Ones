"""Tests for `lwim.ft.trainer.AnswerOnlyTrainer`: its loss is the cross-entropy over the labelled
positions only, computed without the full logits, and it is divided by `num_items_in_batch`.

A tiny Qwen2-Audio (2 layers, hidden size 64, the real tokenizer's vocabulary) runs on the CPU.
The inputs come from the real processor of the pinned revision in the local Hugging Face cache;
the tests are skipped when it is not there.
"""

import warnings

import numpy as np
import pytest
import soundfile as sf
import torch
import torch.nn.functional as F

from lwim.data.mcr_bench import SAMPLING_RATE
from lwim.ft.collate import IGNORE_INDEX, AudioCollator, encode_example
from lwim.model.loader import MODEL_ID, REVISION

# Importing transformers.Trainer imports torch.fx.experimental.optimization, which warns about
# torch.jit at import time.
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", "`torch.jit.script_method` is deprecated", DeprecationWarning)
    from lwim.ft.trainer import AnswerOnlyTrainer

TEXT = "Description: a person laughs out loud.\nWhat vocal sound is this?"


@pytest.fixture(scope="module")
def processor():
    from transformers import AutoProcessor

    try:
        return AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
    except OSError as error:
        pytest.skip(f"processor of the pinned revision not in the local HF cache: {error}")


@pytest.fixture(scope="module")
def tiny_model(processor):
    from transformers import Qwen2AudioConfig, Qwen2AudioForConditionalGeneration

    torch.manual_seed(0)
    config = Qwen2AudioConfig(
        audio_config={
            "num_mel_bins": 128,
            "encoder_layers": 2,
            "encoder_attention_heads": 4,
            "encoder_ffn_dim": 128,
            "d_model": 64,
            "max_source_positions": 1500,
        },
        text_config={
            "vocab_size": len(processor.tokenizer),
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "tie_word_embeddings": False,
        },
        audio_token_index=processor.audio_token_id,
    )
    return Qwen2AudioForConditionalGeneration(config).eval()


@pytest.fixture(scope="module")
def batch(processor, tmp_path_factory):
    folder = tmp_path_factory.mktemp("audio")
    rng = np.random.default_rng(0)
    examples = []
    for i, (seconds, answer) in enumerate([(1.0, "Laughter"), (2.5, "Throat clearing")]):
        path = folder / f"clip{i}.wav"
        sf.write(
            path,
            (0.1 * rng.standard_normal(int(seconds * SAMPLING_RATE))).astype(np.float32),
            SAMPLING_RATE,
        )
        examples.append(encode_example(processor, TEXT, str(path), answer))
    return AudioCollator(processor)(examples)


@pytest.fixture(scope="module")
def trainer(tiny_model, tmp_path_factory):
    from transformers import TrainingArguments

    args = TrainingArguments(
        output_dir=str(tmp_path_factory.mktemp("trainer")), use_cpu=True, report_to=[]
    )
    return AnswerOnlyTrainer(model=tiny_model, args=args)


def reference_loss(model, batch):
    """Mean cross-entropy over the labelled positions, from the full logits."""
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    with torch.no_grad():
        logits = model(**inputs).logits
    targets = batch["labels"][:, 1:]
    mask = targets != IGNORE_INDEX
    return F.cross_entropy(logits[:, :-1][mask].float(), targets[mask], reduction="mean")


def test_loss_equals_reference_ce(trainer, tiny_model, batch):
    with torch.no_grad():
        loss = trainer.compute_loss(tiny_model, dict(batch))
    expected = reference_loss(tiny_model, batch)
    assert loss.dtype == torch.float32
    assert torch.allclose(loss, expected, atol=1e-5), (loss.item(), expected.item())


def test_loss_scales_with_num_items_in_batch(trainer, tiny_model, batch):
    n_labels = int((batch["labels"] != IGNORE_INDEX).sum())
    with torch.no_grad():
        mean_loss = trainer.compute_loss(tiny_model, dict(batch))
        own_count = trainer.compute_loss(tiny_model, dict(batch), num_items_in_batch=n_labels)
        doubled = trainer.compute_loss(
            tiny_model, dict(batch), num_items_in_batch=torch.tensor(2 * n_labels)
        )
    assert torch.allclose(own_count, mean_loss, atol=1e-6)
    assert torch.allclose(doubled, mean_loss / 2, atol=1e-6)


def test_return_outputs_and_gradient_reach_the_head(trainer, tiny_model, batch):
    tiny_model.zero_grad()
    loss, outputs = trainer.compute_loss(tiny_model, dict(batch), return_outputs=True)
    n_labels = int((batch["labels"] != IGNORE_INDEX).sum())
    assert outputs.logits.shape == (n_labels, tiny_model.config.text_config.vocab_size)
    loss.backward()
    assert tiny_model.lm_head.weight.grad is not None
    assert tiny_model.lm_head.weight.grad.abs().sum() > 0
    # The hook that trims the head's input is gone: a plain forward gives full logits again.
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    with torch.no_grad():
        assert tiny_model(**inputs).logits.shape[:2] == batch["input_ids"].shape
    tiny_model.zero_grad()


def test_gradient_accumulation_is_not_divided_twice(trainer):
    # Trainer.training_step divides by the accumulation steps unless the loss already uses
    # num_items_in_batch; this flag tells it that it does.
    assert trainer.model_accepts_loss_kwargs is True


def test_loss_through_a_peft_model(trainer, tiny_model, batch):
    from peft import LoraConfig, get_peft_model

    lora = LoraConfig(
        r=4, target_modules=r".*language_model.*\.(q_proj|v_proj)", init_lora_weights=True
    )
    peft_model = get_peft_model(tiny_model, lora)
    try:
        with torch.no_grad():
            loss = trainer.compute_loss(peft_model, dict(batch))
        # LoRA starts as a no-op, so the loss is the base model's.
        assert torch.allclose(loss, reference_loss(tiny_model, batch), atol=1e-5)
    finally:
        peft_model.unload()


def test_loss_per_condition_is_logged(trainer, tiny_model, batch):
    tagged = dict(batch, condition_ids=torch.tensor([1, 3]))  # adversarial, neutral
    with torch.no_grad():
        loss = trainer.compute_loss(tiny_model, dict(tagged))
    assert torch.allclose(loss, reference_loss(tiny_model, batch), atol=1e-5)
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    with torch.no_grad():
        logits = tiny_model(**inputs).logits
    expected = {}
    for row, name in ((0, "adversarial"), (1, "neutral")):
        targets = batch["labels"][row, 1:]
        mask = targets != IGNORE_INDEX
        expected[name] = F.cross_entropy(logits[row, :-1][mask].float(), targets[mask]).item()
    logs = {}
    trainer.log(logs)
    assert set(logs) >= {"loss_adversarial", "loss_neutral"} and "loss_faithful" not in logs
    for name, value in expected.items():
        assert abs(logs[f"loss_{name}"] - value) < 1e-3
    assert trainer._condition_loss is None
