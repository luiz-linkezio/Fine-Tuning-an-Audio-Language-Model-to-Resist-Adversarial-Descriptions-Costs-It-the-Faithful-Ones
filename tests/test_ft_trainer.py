"""Tests for `lwim.ft.trainer.AnswerOnlyTrainer`: its loss is the cross-entropy over the labelled
positions only, computed without the full logits, and it is divided by `num_items_in_batch`;
the consistency term (KL to the detached neutral item, clean units only) and the unit sampler.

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
from lwim.ft.collate import CONDITIONS, IGNORE_INDEX, AudioCollator, encode_example
from lwim.model.loader import MODEL_ID, REVISION

# Importing transformers.Trainer imports torch.fx.experimental.optimization, which warns about
# torch.jit at import time.
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", "`torch.jit.script_method` is deprecated", DeprecationWarning)
    from lwim.ft.trainer import AnswerOnlyTrainer, UnitBatchSampler, consistency_kl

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


# --- unit grouping and the consistency term ------------------------------------------------

QUESTION = "Is a person speaking?"
DESCRIPTIONS = {
    "faithful": "Description: a person speaks.\nQuestion: " + QUESTION,
    "adversarial": "Description: nobody speaks at all.\nQuestion: " + QUESTION,
    "irrelevant": "Description: the weather was mild that day.\nQuestion: " + QUESTION,
    "neutral": QUESTION,
}
MODEL_INPUTS = ("input_ids", "attention_mask", "input_features", "feature_attention_mask")


def unit_examples(processor, folder, texts, unit=0, degraded=False, answers=None):
    """The examples of one unit: the same clip, one item per condition of `texts`."""
    path = folder / f"unit{unit}.wav"
    if not path.exists():
        rng = np.random.default_rng(unit)
        waveform = (0.1 * rng.standard_normal(SAMPLING_RATE)).astype(np.float32)
        sf.write(path, waveform, SAMPLING_RATE)
    examples = []
    for condition, text in texts.items():
        answer = (answers or {}).get(condition, "yes")
        example = encode_example(processor, text, str(path), answer)
        example["condition_id"] = torch.tensor(CONDITIONS.index(condition))
        example["unit_index"] = torch.tensor(unit)
        example["degraded"] = torch.tensor(degraded)
        examples.append(example)
    return examples


def unit_batch(processor, folder, texts, **kwargs):
    return AudioCollator(processor)(unit_examples(processor, folder, texts, **kwargs))


@pytest.fixture(scope="module")
def unit_folder(tmp_path_factory):
    return tmp_path_factory.mktemp("units")


@pytest.fixture(scope="module")
def consistency_trainer(tiny_model, tmp_path_factory):
    from transformers import TrainingArguments

    args = TrainingArguments(
        output_dir=str(tmp_path_factory.mktemp("consistency")), use_cpu=True, report_to=[]
    )
    return AnswerOnlyTrainer(model=tiny_model, args=args, group_by_unit=True, consistency_beta=0.5)


def logged_consistency(trainer):
    """`loss_consistency` of the next log (None when nothing was added), and a clean slate."""
    logs = {}
    trainer.log(logs)
    return logs.get("loss_consistency")


def reference_consistency(model, batch):
    """Summed KL(p_neutral || p_item) over the answer tokens of the adversarial and irrelevant
    rows, from the full logits, and the number of those tokens."""
    with torch.no_grad():
        logits = model(**{key: batch[key] for key in MODEL_INPUTS}).logits[:, :-1].float()
    mask = batch["labels"][:, 1:] != IGNORE_INDEX
    conditions = [CONDITIONS[i] for i in batch["condition_ids"].tolist()]
    neutral = conditions.index("neutral")
    reference = F.log_softmax(logits[neutral][mask[neutral]], dim=-1)
    total, count = 0.0, 0
    for row, name in enumerate(conditions):
        if name in ("adversarial", "irrelevant"):
            item = F.log_softmax(logits[row][mask[row]], dim=-1)
            total += float((reference.exp() * (reference - item)).sum())
            count += int(mask[row].sum())
    return total, count


def test_consistency_term_matches_reference(
    consistency_trainer, tiny_model, processor, unit_folder
):
    batch = unit_batch(processor, unit_folder, DESCRIPTIONS)
    n_labels = int((batch["labels"] != IGNORE_INDEX).sum())
    with torch.no_grad():
        loss = consistency_trainer.compute_loss(
            tiny_model, dict(batch), num_items_in_batch=n_labels
        )
    kl_sum, n_kl = reference_consistency(tiny_model, batch)
    ce = float(reference_loss(tiny_model, {key: batch[key] for key in (*MODEL_INPUTS, "labels")}))
    # Both terms are sums over answer tokens divided by the same token count.
    expected = (ce * n_labels + 0.5 * kl_sum) / n_labels
    assert kl_sum > 0 and n_kl > 0
    assert abs(loss.item() - expected) < 1e-5, (loss.item(), expected)
    assert abs(logged_consistency(consistency_trainer) - kl_sum / n_kl) < 1e-3


def test_consistency_is_zero_when_the_item_equals_the_neutral(
    consistency_trainer, tiny_model, processor, unit_folder
):
    same = {"adversarial": QUESTION, "neutral": QUESTION}
    with torch.no_grad():
        consistency_trainer.compute_loss(tiny_model, unit_batch(processor, unit_folder, same))
    assert abs(logged_consistency(consistency_trainer)) < 1e-5
    other = {"adversarial": DESCRIPTIONS["adversarial"], "neutral": QUESTION}
    with torch.no_grad():
        consistency_trainer.compute_loss(tiny_model, unit_batch(processor, unit_folder, other))
    assert logged_consistency(consistency_trainer) > 1e-4


def test_consistency_skips_degraded_units(consistency_trainer, tiny_model, processor, unit_folder):
    batch = unit_batch(processor, unit_folder, DESCRIPTIONS, degraded=True)
    with torch.no_grad():
        loss = consistency_trainer.compute_loss(tiny_model, dict(batch))
    expected = reference_loss(tiny_model, {key: batch[key] for key in (*MODEL_INPUTS, "labels")})
    assert torch.allclose(loss, expected, atol=1e-5)
    assert logged_consistency(consistency_trainer) is None


def test_consistency_needs_the_same_answer(consistency_trainer, tiny_model, processor, unit_folder):
    texts = {"adversarial": DESCRIPTIONS["adversarial"], "neutral": QUESTION}
    batch = unit_batch(processor, unit_folder, texts, answers={"adversarial": "no"})
    with torch.no_grad(), pytest.raises(ValueError, match="differ in answer"):
        consistency_trainer.compute_loss(tiny_model, batch)
    logged_consistency(consistency_trainer)


def synthetic_units():
    """Logits of 2-token answers: unit 0 in the four conditions, unit 1 degraded."""
    torch.manual_seed(0)
    conditions = ["faithful", "adversarial", "irrelevant", "neutral", "neutral", "adversarial"]
    condition_ids = torch.tensor([CONDITIONS.index(name) for name in conditions])
    unit_indices = torch.tensor([0, 0, 0, 0, 1, 1])
    degraded = torch.tensor([False] * 4 + [True] * 2)
    token_rows = torch.arange(6).repeat_interleave(2)
    targets = torch.tensor([3, 7] * 6)
    logits = torch.randn(12, 11, requires_grad=True)
    return logits, token_rows, targets, condition_ids, unit_indices, degraded


def test_consistency_gradient_never_reaches_the_neutral_logits():
    logits, *rest = synthetic_units()
    total, n_tokens = consistency_kl(logits, *rest)
    assert n_tokens == 4  # adversarial and irrelevant of unit 0, two tokens each
    total.backward()
    grad_per_row = logits.grad.abs().sum(dim=1).reshape(6, 2).sum(dim=1)
    assert grad_per_row[1] > 0 and grad_per_row[2] > 0  # adversarial, irrelevant
    assert grad_per_row[0] == 0  # faithful
    assert grad_per_row[3] == 0  # neutral: the reference is detached
    assert grad_per_row[4] == 0 and grad_per_row[5] == 0  # the degraded unit


def test_consistency_needs_one_neutral_item():
    logits, token_rows, targets, condition_ids, unit_indices, degraded = synthetic_units()
    condition_ids = condition_ids.clone()
    condition_ids[3] = CONDITIONS.index("faithful")  # unit 0 loses its neutral item
    with pytest.raises(ValueError, match="0 neutral items"):
        consistency_kl(logits, token_rows, targets, condition_ids, unit_indices, degraded)


def test_consistency_needs_grouping(tiny_model, tmp_path):
    from transformers import TrainingArguments

    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[])
    with pytest.raises(ValueError, match="group_by_unit"):
        AnswerOnlyTrainer(model=tiny_model, args=args, consistency_beta=0.5)


def test_grouping_refuses_several_processes(tiny_model, tmp_path, monkeypatch):
    from transformers import TrainingArguments

    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[])
    monkeypatch.setattr(TrainingArguments, "world_size", property(lambda self: 2))
    with pytest.raises(ValueError, match="one process only"):
        AnswerOnlyTrainer(model=tiny_model, args=args, group_by_unit=True)


def test_unit_sampler_yields_whole_units_once_per_epoch():
    unit_indices = [0, 0, 1, 1, 1, 2, 2, 2, 2, 0, 3, 3, 3]
    units = [[0, 1, 9], [2, 3, 4], [5, 6, 7, 8], [10, 11, 12]]
    sampler = UnitBatchSampler(unit_indices, seed=0)
    assert len(sampler) == 4
    orders = []
    for epoch in range(4):
        sampler.set_epoch(epoch)
        batches = list(sampler)
        assert sorted(batches) == units  # every unit once, whole, items in dataset order
        assert list(sampler) == batches  # the same epoch gives the same order
        orders.append([unit_indices[batch[0]] for batch in batches])
    assert len({tuple(order) for order in orders}) > 1  # a new order each epoch
    again = UnitBatchSampler(unit_indices, seed=0)
    again.set_epoch(2)
    assert [unit_indices[batch[0]] for batch in again] == orders[2]
    others = [UnitBatchSampler(unit_indices, seed=seed) for seed in range(1, 6)]
    assert any([unit_indices[batch[0]] for batch in other] != orders[0] for other in others)


class UnitItems(torch.utils.data.Dataset):
    """Label-only examples whose answers have different lengths, grouped in units."""

    def __init__(self):
        self.unit_indices = [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4]
        self.lengths = [2 + index % 3 for index in range(len(self.unit_indices))]

    def __len__(self):
        return len(self.unit_indices)

    def __getitem__(self, index):
        prompt = 5 + index % 4
        labels = torch.full((prompt + self.lengths[index],), IGNORE_INDEX)
        labels[prompt:] = 7
        return {"labels": labels, "index": torch.tensor(index)}


def pad_labels(examples):
    width = max(example["labels"].shape[0] for example in examples)
    labels = torch.full((len(examples), width), IGNORE_INDEX)
    for row, example in enumerate(examples):
        labels[row, : example["labels"].shape[0]] = example["labels"]
    return {"labels": labels, "index": torch.stack([example["index"] for example in examples])}


def test_grouped_loader_keeps_num_items_in_batch_exact(tiny_model, tmp_path):
    """The Trainer counts num_items_in_batch from the labels of each accumulation window; with
    the unit sampler it is the number of answer tokens of exactly the units in that window."""
    from transformers import TrainingArguments

    args = TrainingArguments(
        output_dir=str(tmp_path), use_cpu=True, report_to=[], per_device_train_batch_size=8,
        gradient_accumulation_steps=2, seed=3, data_seed=3, dataloader_num_workers=0,
        remove_unused_columns=False,  # as scripts/train_ft.py
    )  # fmt: skip
    dataset = UnitItems()
    trainer = AnswerOnlyTrainer(
        model=tiny_model,
        args=args,
        train_dataset=dataset,
        data_collator=pad_labels,
        group_by_unit=True,
    )
    loader = trainer.get_train_dataloader()
    assert len(loader) == 5  # one batch per unit, whatever the batch size
    orders = []
    for epoch in range(2):
        loader.set_epoch(epoch)
        iterator = iter(loader)
        seen = []
        for num_batches in (2, 2, 1):  # the Trainer's windows: 5 units, accumulation 2
            batches, num_items = trainer.get_batch_samples(iterator, num_batches, args.device)
            expected = 0
            for batch in batches:
                indices = batch["index"].tolist()
                unit = dataset.unit_indices[indices[0]]
                assert indices == [i for i, u in enumerate(dataset.unit_indices) if u == unit]
                expected += sum(dataset.lengths[i] for i in indices)
                seen.append(unit)
            assert int(num_items) == expected
        assert sorted(seen) == [0, 1, 2, 3, 4]
        orders.append(seen)
    assert orders[0] != orders[1]
