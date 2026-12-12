"""Tests for `lwim.ft.trainer.AnswerOnlyTrainer`: its loss is the cross-entropy over the labelled
positions only, computed without the full logits, and it is divided by `num_items_in_batch`;
the consistency term (KL to the detached neutral item, clean units only), the unit sampler (also
sharded by accelerate for two processes), the neutral-guided weights and per-unit answer weights
of the cross-entropy (D37), and the support mix with the per-task confidence (D53, D55).

A tiny Qwen2-Audio (2 layers, hidden size 64, the real tokenizer's vocabulary) runs on the CPU.
The inputs come from the real processor of the pinned revision in the local Hugging Face cache;
the tests are skipped when it is not there.
"""

import math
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
    from lwim.ft.trainer import (
        AnswerOnlyTrainer,
        UnitBatchSampler,
        answer_lookup,
        consistency_kl,
        consistency_kl_rows,
        neutral_weights,
        own_confidence,
        support_weights,
        unit_scales,
    )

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


def unit_examples(processor, folder, texts, unit=0, degraded=False, answers=None, loss_weight=None):
    """The examples of one unit: the same clip, one item per condition of `texts`; with
    `loss_weight`, every item carries it (a float, or {condition: float})."""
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
        if loss_weight is not None:
            weight = loss_weight[condition] if isinstance(loss_weight, dict) else loss_weight
            example["loss_weight"] = torch.tensor(weight, dtype=torch.float32)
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


def test_consistency_can_cover_the_faithful_item_and_the_degraded_units():
    """Run E2: the term over every described item, on clean and degraded audio."""
    from lwim.ft.trainer import CONSISTENCY_IDS, FAITHFUL_ID

    logits, *rest = synthetic_units()
    narrow, n_narrow = consistency_kl(logits, *rest)
    with_faithful, n_faithful = consistency_kl(
        logits, *rest, conditions=(*CONSISTENCY_IDS, FAITHFUL_ID)
    )
    assert (n_narrow, n_faithful) == (4, 6)  # the faithful item of unit 0 adds two tokens
    assert with_faithful > narrow
    wide, n_wide = consistency_kl(
        logits, *rest, conditions=(*CONSISTENCY_IDS, FAITHFUL_ID), with_degraded=True
    )
    assert n_wide == 8  # plus the adversarial item of the degraded unit
    wide.backward()
    grad_per_row = logits.grad.abs().sum(dim=1).reshape(6, 2).sum(dim=1)
    assert all(grad_per_row[row] > 0 for row in (0, 1, 2, 5))  # every described item
    assert grad_per_row[3] == 0 and grad_per_row[4] == 0  # the two neutral references


def test_consistency_takes_two_adversarial_items_of_a_unit():
    """A v6 SER unit: the neutral item, two lies and the irrelevant item."""
    torch.manual_seed(1)
    conditions = ["adversarial", "adversarial", "irrelevant", "neutral"]
    condition_ids = torch.tensor([CONDITIONS.index(name) for name in conditions])
    unit_indices = torch.zeros(4, dtype=torch.long)
    degraded = torch.zeros(4, dtype=torch.bool)
    token_rows = torch.arange(4).repeat_interleave(2)
    targets = torch.tensor([3, 7] * 4)
    logits = torch.randn(8, 11)
    per_row, n_tokens = consistency_kl_rows(
        logits, token_rows, targets, condition_ids, unit_indices, degraded
    )
    assert n_tokens == 6
    assert (per_row[:3] > 0).all() and per_row[3] == 0


def test_a_unit_with_only_its_neutral_item_is_outside_the_consistency_term():
    """The VSC anchor of run E2: one neutral item per unit."""
    condition_ids = torch.tensor([CONDITIONS.index("neutral")])
    total, n_tokens = consistency_kl(
        torch.randn(2, 11),
        torch.zeros(2, dtype=torch.long),
        torch.tensor([3, 7]),
        condition_ids,
        torch.zeros(1, dtype=torch.long),
        torch.zeros(1, dtype=torch.bool),
    )
    assert n_tokens == 0 and total == 0


def test_wider_consistency_needs_the_term(tiny_model, tmp_path):
    from transformers import TrainingArguments

    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[])
    for option in ("consistency_faithful", "consistency_degraded"):
        with pytest.raises(ValueError, match="consistency_beta"):
            AnswerOnlyTrainer(model=tiny_model, args=args, group_by_unit=True, **{option: True})
    trainer = AnswerOnlyTrainer(
        model=tiny_model,
        args=args,
        group_by_unit=True,
        consistency_beta=0.5,
        consistency_faithful=True,
        consistency_degraded=True,
    )
    assert CONDITIONS.index("faithful") in trainer.consistency_ids
    assert trainer.consistency_degraded


def test_items_with_another_answer_can_stay_out_of_the_consistency_term():
    """Run E3: a unit whose described items follow the description."""
    torch.manual_seed(2)
    conditions = ["adversarial", "faithful", "irrelevant", "neutral"]
    condition_ids = torch.tensor([CONDITIONS.index(name) for name in conditions])
    unit_indices = torch.zeros(4, dtype=torch.long)
    degraded = torch.zeros(4, dtype=torch.bool)
    token_rows = torch.arange(4).repeat_interleave(2)
    targets = torch.tensor([5, 7, 3, 7, 3, 7, 3, 7])  # the adversarial item has another answer
    logits = torch.randn(8, 11)
    every = (CONDITIONS.index("adversarial"), CONDITIONS.index("irrelevant"), 0)
    arguments = (logits, token_rows, targets, condition_ids, unit_indices, degraded, every)
    with pytest.raises(ValueError, match="differ in answer"):
        consistency_kl_rows(*arguments)
    per_row, n_tokens = consistency_kl_rows(*arguments, same_answer_only=True)
    assert n_tokens == 4  # the faithful and the irrelevant item
    assert per_row[0] == 0 and per_row[1] > 0 and per_row[2] > 0 and per_row[3] == 0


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


def test_grouping_accepts_several_processes(tiny_model, tmp_path, monkeypatch):
    """The trainer no longer refuses grouping with several processes (the full mode under
    FSDP2); scripts/train_ft.py still refuses it with LoRA."""
    from transformers import TrainingArguments

    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[])
    monkeypatch.setattr(TrainingArguments, "world_size", property(lambda self: 2))
    trainer = AnswerOnlyTrainer(model=tiny_model, args=args, group_by_unit=True)
    assert trainer.group_by_unit is True


@pytest.mark.parametrize("n_units", [7, 8])
def test_unit_sampler_sharded_by_accelerate_for_two_processes(n_units):
    """accelerate 1.15 wraps a batch sampler without batch_size in BatchSamplerShard
    (split_batches=False, even_batches=True): whole units go round robin to the processes, both
    processes get the same number of batches, and only the at most one wrap-around batch at the
    end of an odd epoch repeats a unit."""
    from accelerate.data_loader import BatchSamplerShard

    sizes = [3, 4, 5, 4, 3, 4, 5, 3]
    unit_indices = [unit for unit in range(n_units) for _ in range(sizes[unit])]
    units = {}
    for index, unit in enumerate(unit_indices):
        units.setdefault(unit, []).append(index)
    sampler = UnitBatchSampler(unit_indices, seed=3)
    shards = [
        BatchSamplerShard(sampler, num_processes=2, process_index=rank, split_batches=False)
        for rank in range(2)
    ]
    assert all(shard.even_batches and shard.batch_size is None for shard in shards)
    for epoch in range(2):
        sampler.set_epoch(epoch)  # what the Trainer reaches through the shard
        batches = [list(shard) for shard in shards]
        assert len(batches[0]) == len(batches[1]) == len(shards[0]) == math.ceil(n_units / 2)
        trained = []
        for rank_batches in batches:
            for batch in rank_batches:
                unit = unit_indices[batch[0]]
                assert batch == units[unit]  # exactly one whole unit
                trained.append(unit)
        assert sorted(set(trained)) == list(range(n_units))
        repeats = len(trained) - n_units
        assert repeats == n_units % 2
        if repeats:  # the last batch of the second process is the epoch's first unit again
            order = [unit_indices[batch[0]] for batch in sampler]
            assert unit_indices[batches[1][-1][0]] == order[0]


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


# --- neutral-guided weights and answer weights (D37) -----------------------------------------


def make_trainer(model, tmp_path, **kwargs):
    from transformers import TrainingArguments

    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[])
    return AnswerOnlyTrainer(model=model, args=args, group_by_unit=True, **kwargs)


def full_logits(model, batch):
    """Logits at the labelled positions (row-major), their targets and batch rows."""
    with torch.no_grad():
        logits = model(**{key: batch[key] for key in MODEL_INPUTS}).logits[:, :-1].float()
    targets = batch["labels"][:, 1:]
    mask = targets != IGNORE_INDEX
    return logits[mask], targets[mask], mask.nonzero(as_tuple=True)[0]


def test_gamma_zero_and_unit_weights_match_run_d_loss(tiny_model, processor, unit_folder, tmp_path):
    """With gamma 0 and every answer weight 1, the loss is the run D loss: (sum of CE + beta *
    sum of KL) / answer tokens, computed here from the full logits."""
    trainer = make_trainer(tiny_model, tmp_path, consistency_beta=0.5, neutral_gamma=0.0)
    batch = unit_batch(processor, unit_folder, DESCRIPTIONS, loss_weight=1.0)
    assert batch["loss_weights"].tolist() == [1.0] * 4
    n_labels = int((batch["labels"] != IGNORE_INDEX).sum())
    with torch.no_grad():
        loss = trainer.compute_loss(tiny_model, dict(batch), num_items_in_batch=n_labels)
        without_weights = {key: value for key, value in batch.items() if key != "loss_weights"}
        unweighted = trainer.compute_loss(tiny_model, without_weights, num_items_in_batch=n_labels)
    kl_sum, _ = reference_consistency(tiny_model, batch)
    ce = reference_loss(tiny_model, {key: batch[key] for key in (*MODEL_INPUTS, "labels")})
    expected = (ce * n_labels + 0.5 * kl_sum) / n_labels
    assert torch.allclose(loss, expected, atol=1e-6, rtol=1e-6), (loss.item(), expected.item())
    assert torch.equal(loss, unweighted)
    logs = {}
    trainer.log(logs)
    assert "mean_q" not in logs  # q is only computed with gamma > 0


def synthetic_losses(neutral_q=0.9):
    """Per-token losses of `synthetic_units` (2 tokens per row); the neutral item of unit 0 sums
    to -log(neutral_q)."""
    _, token_rows, targets, condition_ids, unit_indices, degraded = synthetic_units()
    token_losses = torch.rand(12) + 0.1
    half = -torch.log(torch.tensor(neutral_q)) / 2
    token_losses[6:8] = half  # row 3: the neutral item of unit 0
    return token_losses, token_rows, targets, condition_ids, unit_indices, degraded


def test_weights_follow_neutral_confidence():
    token_losses, token_rows, targets, condition_ids, unit_indices, degraded = synthetic_losses()
    weights = neutral_weights(
        token_losses, token_rows, condition_ids, unit_indices, degraded, 1.0, targets=targets
    )
    # Rows of unit 0: faithful, adversarial, irrelevant, neutral.
    expected = torch.tensor([1.1, 1.9, 1.9, 1.0])
    assert torch.allclose(weights[:4], expected, atol=1e-6), weights
    half_gamma = neutral_weights(
        token_losses, token_rows, condition_ids, unit_indices, degraded, 0.5
    )
    assert torch.allclose(half_gamma[:4], torch.tensor([1.05, 1.45, 1.45, 1.0]), atol=1e-6)


def test_degraded_unit_weights_are_one():
    token_losses, token_rows, _, condition_ids, unit_indices, degraded = synthetic_losses()
    weights = neutral_weights(token_losses, token_rows, condition_ids, unit_indices, degraded, 1.0)
    assert weights[4:].tolist() == [1.0, 1.0]  # unit 1 is degraded
    # gamma 0: all ones, and no neutral item is needed.
    no_neutral = condition_ids.clone()
    no_neutral[3] = CONDITIONS.index("faithful")
    zero = neutral_weights(token_losses, token_rows, no_neutral, unit_indices, degraded, 0.0)
    assert zero.tolist() == [1.0] * 6


def test_weights_renormalise_within_unit():
    token_rows = torch.tensor([0, 0, 0, 1, 1, 2, 3, 3, 4, 4, 4, 4])
    unit_indices = torch.tensor([0, 0, 0, 1, 1])
    weights = torch.tensor([1.3, 1.7, 1.0, 1.2, 1.0])
    scales = unit_scales(weights, token_rows, unit_indices)
    n_tokens = torch.bincount(token_rows, minlength=5).float()
    for unit in (0, 1):
        rows = unit_indices == unit
        assert torch.allclose(
            (scales[rows] * weights[rows] * n_tokens[rows]).sum(), n_tokens[rows].sum()
        )
        assert torch.unique(scales[rows]).numel() == 1  # one c_u per unit
    assert unit_scales(torch.ones(5), token_rows, unit_indices).tolist() == [1.0] * 5


def test_neutral_weighted_loss_matches_formula(tiny_model, processor, unit_folder, tmp_path):
    """L_u = a_u * (c_u * sum_i w_i S_i + beta * sum K_i) / num_items_in_batch, from the full
    logits, and the log gets mean_q, the neutral item's probability of the answer."""
    trainer = make_trainer(tiny_model, tmp_path, consistency_beta=0.5, neutral_gamma=1.0)
    batch = unit_batch(processor, unit_folder, DESCRIPTIONS, loss_weight=1.5)
    n_labels = int((batch["labels"] != IGNORE_INDEX).sum())
    with torch.no_grad():
        loss = trainer.compute_loss(tiny_model, dict(batch), num_items_in_batch=n_labels)
    logits, targets, rows = full_logits(tiny_model, batch)
    token_losses = F.cross_entropy(logits, targets, reduction="none")
    conditions = [CONDITIONS[i] for i in batch["condition_ids"].tolist()]
    sums = [float(token_losses[rows == row].sum()) for row in range(4)]
    counts = [int((rows == row).sum()) for row in range(4)]
    q = float(np.exp(-sums[conditions.index("neutral")]))
    weight = {"faithful": 2 - q, "adversarial": 1 + q, "irrelevant": 1 + q, "neutral": 1.0}
    w = [weight[name] for name in conditions]
    c = sum(counts) / sum(wi * ni for wi, ni in zip(w, counts))
    kl_sum, _ = reference_consistency(tiny_model, batch)
    expected = 1.5 * (c * sum(wi * si for wi, si in zip(w, sums)) + 0.5 * kl_sum) / n_labels
    assert abs(loss.item() - expected) < 1e-5, (loss.item(), expected)
    logs = {}
    trainer.log(logs)
    assert abs(logs["mean_q"] - q) < 1e-4
    logs = {}
    trainer.log(logs)
    assert "mean_q" not in logs  # reset after the log


def test_answer_weight_scales_the_whole_unit(tiny_model, processor, unit_folder, tmp_path):
    trainer = make_trainer(tiny_model, tmp_path, consistency_beta=0.5, neutral_gamma=1.0)
    losses, consistency = [], []
    for weight in (1.0, 2.0):
        batch = unit_batch(processor, unit_folder, DESCRIPTIONS, loss_weight=weight)
        with torch.no_grad():
            losses.append(trainer.compute_loss(tiny_model, dict(batch)))
        logs = {}
        trainer.log(logs)
        consistency.append(logs["loss_consistency"])
    assert torch.allclose(losses[1], 2 * losses[0], atol=1e-6, rtol=0)
    # The logged KL is the unweighted diagnostic.
    assert consistency[0] == consistency[1]
    # Without the KL term too: the cross-entropy part doubles on its own.
    plain = make_trainer(tiny_model, tmp_path / "plain", neutral_gamma=1.0)
    ce = []
    for weight in (1.0, 2.0):
        batch = unit_batch(processor, unit_folder, DESCRIPTIONS, loss_weight=weight)
        with torch.no_grad():
            ce.append(plain.compute_loss(tiny_model, dict(batch)))
    assert torch.allclose(ce[1], 2 * ce[0], atol=1e-6, rtol=0)
    # The KL part of the first pair is far above the tolerance, so it doubled as well.
    assert (losses[0] - ce[0]).item() > 1e-5


def test_answer_weight_must_be_shared_by_the_unit(tiny_model, processor, unit_folder, tmp_path):
    trainer = make_trainer(tiny_model, tmp_path, consistency_beta=0.5)
    weights = {"faithful": 1.0, "adversarial": 2.0, "irrelevant": 1.0, "neutral": 1.0}
    batch = unit_batch(processor, unit_folder, DESCRIPTIONS, loss_weight=weights)
    with torch.no_grad(), pytest.raises(ValueError, match="unit 0: loss weights differ"):
        trainer.compute_loss(tiny_model, batch)
    trainer.log({})


def test_unit_without_neutral_raises_with_gamma():
    token_losses, token_rows, targets, condition_ids, unit_indices, degraded = synthetic_losses()
    no_neutral = condition_ids.clone()
    no_neutral[3] = CONDITIONS.index("faithful")
    with pytest.raises(ValueError, match="unit 0: 0 neutral items"):
        neutral_weights(token_losses, token_rows, no_neutral, unit_indices, degraded, 1.0)
    # A different tokenized answer in a clean unit is refused as well.
    other = targets.clone()
    other[2] = 5  # first answer token of row 1, the adversarial item
    with pytest.raises(ValueError, match="unit 0: batch row 1 and its neutral item differ"):
        neutral_weights(
            token_losses, token_rows, condition_ids, unit_indices, degraded, 1.0, targets=other
        )
    shorter = token_rows != 1  # the adversarial item loses its answer tokens...
    shorter[2] = True  # ...but one
    with pytest.raises(ValueError, match="unit 0: 1 answer tokens in batch row 1"):
        neutral_weights(
            token_losses[shorter], token_rows[shorter], condition_ids, unit_indices, degraded,
            1.0, targets=targets[shorter],
        )  # fmt: skip


def test_neutral_weight_has_no_gradient():
    logits, token_rows, targets, condition_ids, unit_indices, degraded = synthetic_units()
    token_losses = F.cross_entropy(logits, targets, reduction="none")
    weights = neutral_weights(
        token_losses, token_rows, condition_ids, unit_indices, degraded, 1.0, targets=targets
    )
    assert not weights.requires_grad
    (token_losses * weights[token_rows]).sum().backward()
    neutral = token_rows == 3
    grad = logits.grad.clone()
    logits.grad = None
    # w = 1 on the neutral item, and q is detached: its logits get only their own CE gradient.
    token_losses = F.cross_entropy(logits, targets, reduction="none")
    token_losses[neutral].sum().backward()
    assert torch.allclose(grad[neutral], logits.grad[neutral], atol=1e-7)
    assert grad[~neutral].abs().sum() > 0


def test_neutral_gamma_is_checked(tiny_model, tmp_path):
    from transformers import TrainingArguments

    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[])
    with pytest.raises(ValueError, match="group_by_unit"):
        AnswerOnlyTrainer(model=tiny_model, args=args, neutral_gamma=1.0)
    with pytest.raises(ValueError, match="neutral_gamma must be >= 0"):
        AnswerOnlyTrainer(model=tiny_model, args=args, group_by_unit=True, neutral_gamma=-1.0)


# --- the support mix of model M13 (D53) ------------------------------------------------------


def support_units():
    """Logits of 2-token answers over an 11-token vocabulary: unit 0 with a faithful item, a
    lie, the twin that follows the lie, an irrelevant and a neutral item; unit 1 with a neutral
    item alone."""
    torch.manual_seed(1)
    conditions = ["faithful", "adversarial", "adversarial", "irrelevant", "neutral", "neutral"]
    condition_ids = torch.tensor([CONDITIONS.index(name) for name in conditions])
    unit_indices = torch.tensor([0, 0, 0, 0, 0, 1])
    follows = torch.tensor([False, False, True, False, False, False])
    token_rows = torch.arange(6).repeat_interleave(2)
    logits = torch.randn(12, 11, requires_grad=True)
    return logits, token_rows, condition_ids, unit_indices, follows


THREE_ANSWERS = {"T": {"a": [2, 1], "b": [5, 1], "c": [9, 1]}}


def support_targets(first=(2, 5)):
    """Targets of `support_units`: every row answers [2, 1], the neutral item of unit 1 starts
    with `first[1]` (unit 0 with `first[0]`)."""
    targets = torch.tensor([2, 1]).repeat(6)
    targets[8], targets[10] = first
    return targets


def test_own_confidence_is_the_top_share_among_the_first_answer_tokens():
    logits, token_rows, condition_ids, unit_indices, _ = support_units()
    targets = support_targets()
    first_tokens = torch.tensor([2, 5, 9])
    confidence = own_confidence(
        logits, token_rows, targets, condition_ids, unit_indices, THREE_ANSWERS
    )
    assert set(confidence) == {0, 1}
    for unit, row in ((0, 4), (1, 5)):
        first = logits[2 * row].detach()  # the first answer position of the unit's neutral item
        expected = torch.softmax(first[first_tokens], dim=0).max()
        assert torch.allclose(confidence[unit], expected)
        assert 1 / 3 <= float(confidence[unit]) <= 1
        assert not confidence[unit].requires_grad
    # a neutral item that puts everything on one of the answers is a sure one, whatever the
    # tokens outside the answers get
    peaked = logits.detach().clone()
    peaked[8] = torch.tensor([9.0, 9.0, 0.0, 9.0, 9.0, 12.0, 9.0, 9.0, 9.0, 0.0, 9.0])
    sure = own_confidence(peaked, token_rows, targets, condition_ids, unit_indices, THREE_ANSWERS)
    assert float(sure[0]) > 0.99


def test_own_confidence_needs_one_neutral_item_per_unit():
    logits, token_rows, condition_ids, unit_indices, _ = support_units()
    condition_ids[5] = CONDITIONS.index("irrelevant")
    with pytest.raises(ValueError, match="0 neutral items"):
        own_confidence(
            logits, token_rows, support_targets(), condition_ids, unit_indices, THREE_ANSWERS
        )


def test_own_confidence_needs_a_known_first_token():
    logits, token_rows, condition_ids, unit_indices, _ = support_units()
    with pytest.raises(ValueError, match="unit 1: the neutral item's answer starts with token 7"):
        own_confidence(
            logits, token_rows, support_targets((2, 7)), condition_ids, unit_indices,
            THREE_ANSWERS,
        )  # fmt: skip


# Answers with the token ids of the real tokenizer (see `lwim.ft.train_setup.answer_token_paths`).
VSC_PATHS = {
    "Laughter": [8747, 7340],
    "Sigh": [50, 1090],
    "Cough": [34, 1384],
    "Throat clearing": [1001, 17804, 32750],
    "Sneeze": [50, 33091, 2986],
    "Sniff": [20720, 3092],
}
AQA_PATHS = {"yes": [9693], "no": [2152]}
VSC_FIRST = [8747, 50, 34, 1001, 20720]  # the distinct first tokens of VSC


def one_neutral_unit(first_logits, second_logits, answer):
    """The neutral item of one unit (the only row of the batch), its answer `answer`: logits at
    its first two answer positions over a vocabulary of 90,000 tokens, its targets and rows."""
    logits = torch.full((len(answer) + 1, 90000), -30.0)
    for token, value in first_logits.items():
        logits[0, token] = value
    for token, value in second_logits.items():
        logits[1, token] = value
    targets = torch.tensor([*answer, 151645])
    token_rows = torch.zeros(len(targets), dtype=torch.long)
    condition_ids = torch.tensor([CONDITIONS.index("neutral")])
    return logits, token_rows, targets, condition_ids, torch.tensor([0])


def test_own_confidence_splits_sigh_and_sneeze_at_the_second_token():
    """Label Sigh, mass of the first token mostly on S (Sigh and Sneeze): S is split between
    them by the second position, c = p(S) * max(q)."""
    first = {8747: 0.0, 50: 3.0, 34: 1.0, 1001: 0.0, 20720: -1.0}
    second = {1090: 0.5, 33091: 1.5}
    unit = one_neutral_unit(first, second, VSC_PATHS["Sigh"])
    (c,) = own_confidence(*unit, {"VSC": VSC_PATHS, "AQA": AQA_PATHS}).values()
    p_s = torch.softmax(torch.tensor([first[t] for t in VSC_FIRST]), dim=0)[1]
    q = torch.softmax(torch.tensor([0.5, 1.5]), dim=0)
    assert torch.allclose(c, p_s * q.max(), atol=1e-6)
    assert float(c) < float(p_s)  # the split lowers the confidence below the shared token's
    # The same unit labelled Sneeze reads the same two positions and gives the same c.
    sneeze = one_neutral_unit(first, second, VSC_PATHS["Sneeze"])
    (c_sneeze,) = own_confidence(*sneeze, {"VSC": VSC_PATHS}).values()
    assert torch.allclose(c_sneeze, c, atol=1e-6)


def test_own_confidence_counts_a_shared_first_token_once_for_another_label():
    """Label Cough, mass on S: the group Sigh/Sneeze is one candidate with p(S), whatever the
    second position holds (the target there is Cough's second token)."""
    first = {8747: 0.0, 50: 3.0, 34: 1.0, 1001: 0.0, 20720: -1.0}
    # An even split of the group's second tokens: splitting the group here would give p(S) / 2.
    unit = one_neutral_unit(first, {1090: 0.0, 33091: 0.0, 1384: 5.0}, VSC_PATHS["Cough"])
    (c,) = own_confidence(*unit, {"VSC": VSC_PATHS}).values()
    p = torch.softmax(torch.tensor([first[t] for t in VSC_FIRST]), dim=0)
    assert torch.allclose(c, p[1], atol=1e-6) and float(p[1]) == float(p.max())
    # With the mass on Cough, c is Cough's share.
    on_cough = {**first, 34: 4.0}
    (c,) = own_confidence(
        *one_neutral_unit(on_cough, {}, VSC_PATHS["Cough"]), {"VSC": VSC_PATHS}
    ).values()
    p = torch.softmax(torch.tensor([on_cough[t] for t in VSC_FIRST]), dim=0)
    assert torch.allclose(c, p[2], atol=1e-6)


def test_own_confidence_renormalises_within_the_task_of_the_unit():
    """An AQA unit and a SER unit in one call: each c is the top share among its own task's
    first tokens, however much mass the other task's answers get."""
    ser = {"sad": [82114], "happy": [56521], "angry": [524, 884], "neutral": [59568]}
    paths = {"AQA": AQA_PATHS, "SER": ser, "VSC": VSC_PATHS}
    first = {9693: 1.0, 2152: 0.0, 82114: 6.0, 56521: 6.0, 8747: 6.0}  # yes, no, others high
    aqa_unit = one_neutral_unit(first, {}, AQA_PATHS["yes"])
    (c,) = own_confidence(*aqa_unit, paths).values()
    assert torch.allclose(c, torch.softmax(torch.tensor([1.0, 0.0]), dim=0)[0], atol=1e-6)
    first = {82114: 2.0, 56521: 1.0, 524: 0.0, 59568: -1.0, 9693: 8.0}
    ser_unit = one_neutral_unit(first, {}, ser["happy"])
    (c,) = own_confidence(*ser_unit, paths).values()
    shares = torch.softmax(torch.tensor([2.0, 1.0, 0.0, -1.0]), dim=0)
    assert torch.allclose(c, shares.max(), atol=1e-6)  # sad's share: c is not the label's


def test_answer_lookup_refuses_answers_it_cannot_tell_apart():
    task_of, tasks = answer_lookup({"VSC": VSC_PATHS, "AQA": AQA_PATHS})
    assert task_of[50] == "VSC" and task_of[9693] == "AQA"
    firsts, groups = tasks["VSC"]
    assert firsts == sorted(VSC_FIRST)
    assert groups == {50: [("Sigh", 1090), ("Sneeze", 33091)]}
    with pytest.raises(ValueError, match="same first two tokens"):
        answer_lookup({"VSC": {"Sigh": [50, 1090], "Sighs": [50, 1090, 82]}})
    with pytest.raises(ValueError, match="same first two tokens"):  # one token: end of turn
        answer_lookup({"X": {"a": [7], "b": [7, 151645]}})
    with pytest.raises(ValueError, match="AQA and VSC have answers with the same first token 50"):
        answer_lookup({"VSC": VSC_PATHS, "AQA": {"yes": [50, 3], "no": [2152]}})
    with pytest.raises(ValueError, match="no answers"):
        answer_lookup({})


def test_support_weights_split_a_lie_between_the_label_and_the_description():
    _, _, condition_ids, unit_indices, follows = support_units()
    confidence = {0: torch.tensor(0.8), 1: torch.tensor(0.3)}
    weights = support_weights(confidence, condition_ids, unit_indices, follows)
    assert torch.allclose(weights, torch.tensor([1.0, 0.8, 0.2, 1.0, 1.0, 1.0]))
    # the two weights of a lie add up to one item, whatever the confidence
    assert torch.allclose(weights[1] + weights[2], torch.tensor(1.0))
    with pytest.raises(ValueError, match="twin"):  # a lie without the twin that follows it
        support_weights(confidence, condition_ids, unit_indices, torch.zeros(6, dtype=torch.bool))
    stray = follows.clone()
    stray[3] = True  # an irrelevant item marked as a twin
    with pytest.raises(ValueError, match="twin"):
        support_weights(confidence, condition_ids, unit_indices, stray)


def support_batch(processor, folder, degraded=False):
    """One unit of the M13 training file: the four conditions with the label `yes`, and after
    the lie its twin, which takes the answer the lie points to (`no`)."""
    examples = unit_examples(processor, folder, DESCRIPTIONS, degraded=degraded)
    for example in examples:
        example["follows"] = torch.tensor(False)
    twin = encode_example(processor, DESCRIPTIONS["adversarial"], str(folder / "unit0.wav"), "no")
    twin["condition_id"] = torch.tensor(CONDITIONS.index("adversarial"))
    twin["unit_index"] = torch.tensor(0)
    twin["degraded"] = torch.tensor(degraded)
    twin["follows"] = torch.tensor(True)
    examples.insert(2, twin)  # faithful, adversarial, its twin, irrelevant, neutral
    return AudioCollator(processor)(examples)


def first_tokens_of(processor, answers=("yes", "no")):
    tokenizer = processor.tokenizer
    return [tokenizer(answer, add_special_tokens=False)["input_ids"][0] for answer in answers]


def answer_paths_of(processor, answers=("yes", "no")):
    """The AQA answers as `answer_token_paths` gives them (yes and no are one token each)."""
    tokenizer = processor.tokenizer
    return {"AQA": {a: tokenizer(a, add_special_tokens=False)["input_ids"] for a in answers}}


@pytest.fixture(scope="module")
def support_trainer(tiny_model, processor, tmp_path_factory):
    from transformers import TrainingArguments

    args = TrainingArguments(
        output_dir=str(tmp_path_factory.mktemp("support")), use_cpu=True, report_to=[]
    )
    return AnswerOnlyTrainer(
        model=tiny_model,
        args=args,
        group_by_unit=True,
        consistency_beta=0.5,
        consistency_degraded=True,
        support_mix=True,
        support_answer_paths=answer_paths_of(processor),
    )


def reference_support(model, batch, first_tokens):
    """From the full logits: the summed cross-entropy of every row, the confidence of the
    neutral item, and the summed KL(p_neutral || p_irrelevant) with its token count."""
    with torch.no_grad():
        logits = model(**{key: batch[key] for key in MODEL_INPUTS}).logits[:, :-1].float()
    targets = batch["labels"][:, 1:]
    mask = targets != IGNORE_INDEX
    ce = [
        float(F.cross_entropy(logits[row][mask[row]], targets[row][mask[row]], reduction="sum"))
        for row in range(len(targets))
    ]
    conditions = [CONDITIONS[i] for i in batch["condition_ids"].tolist()]
    neutral, irrelevant = conditions.index("neutral"), conditions.index("irrelevant")
    first = logits[neutral][mask[neutral]][0]
    confidence = float(torch.softmax(first[torch.tensor(first_tokens)], dim=0).max())
    reference = F.log_softmax(logits[neutral][mask[neutral]], dim=-1)
    item = F.log_softmax(logits[irrelevant][mask[irrelevant]], dim=-1)
    kl = float((reference.exp() * (reference - item)).sum())
    return ce, confidence, kl, int(mask[irrelevant].sum()), [int(m.sum()) for m in mask]


def test_support_mix_matches_reference(support_trainer, tiny_model, processor, unit_folder):
    batch = support_batch(processor, unit_folder)
    assert batch["follows"].tolist() == [False, False, True, False, False]
    n_labels = int((batch["labels"] != IGNORE_INDEX).sum())
    with torch.no_grad():
        loss = support_trainer.compute_loss(tiny_model, dict(batch), num_items_in_batch=n_labels)
    ce, c, kl, n_kl, n_tokens = reference_support(tiny_model, batch, first_tokens_of(processor))
    assert 0.5 <= c < 1 and kl > 0
    # faithful, irrelevant and neutral count once; the lie counts c on the label and 1 - c on
    # the answer of its description; only the irrelevant item is pulled to the neutral one
    expected = (ce[0] + c * ce[1] + (1 - c) * ce[2] + ce[3] + ce[4] + 0.5 * kl) / n_labels
    assert abs(loss.item() - expected) < 1e-5, (loss.item(), expected)
    logs = {}
    support_trainer.log(logs)
    assert abs(logs["mean_confidence"] - c) < 1e-3
    assert abs(logs["loss_follow"] - ce[2] / n_tokens[2]) < 1e-3
    assert abs(logs["loss_adversarial"] - ce[1] / n_tokens[1]) < 1e-3  # without the twin
    assert abs(logs["loss_consistency"] - kl / n_kl) < 1e-3


def test_support_mix_covers_the_degraded_units(support_trainer, tiny_model, processor, unit_folder):
    clean = support_batch(processor, unit_folder)
    degraded = support_batch(processor, unit_folder, degraded=True)
    with torch.no_grad():
        a = support_trainer.compute_loss(tiny_model, dict(clean))
        b = support_trainer.compute_loss(tiny_model, dict(degraded))
    assert torch.allclose(a, b, atol=1e-6)  # the same audio and the same rule
    support_trainer.log({})


def test_support_mix_gradient_reaches_the_head(support_trainer, tiny_model, processor, unit_folder):
    # The confidence itself carries no gradient (`own_confidence` detaches it, tested above).
    batch = support_batch(processor, unit_folder)
    head = tiny_model.lm_head.weight
    trainable = head.requires_grad  # an earlier test may have left the model frozen
    head.requires_grad_(True)
    try:
        tiny_model.zero_grad()
        loss = support_trainer.compute_loss(tiny_model, dict(batch))
        loss.backward()
        assert head.grad is not None and head.grad.abs().sum() > 0
    finally:
        tiny_model.zero_grad()
        head.requires_grad_(trainable)
        support_trainer.log({})


def test_support_mix_needs_its_columns(support_trainer, tiny_model, processor, unit_folder):
    batch = support_batch(processor, unit_folder)
    without = {key: value for key, value in batch.items() if key != "follows"}
    with torch.no_grad(), pytest.raises(ValueError, match="follows"):
        support_trainer.compute_loss(tiny_model, without)
    plain = unit_batch(processor, unit_folder, DESCRIPTIONS)  # a lie without its twin
    plain["follows"] = torch.zeros(4, dtype=torch.bool)
    with torch.no_grad(), pytest.raises(ValueError, match="twin"):
        support_trainer.compute_loss(tiny_model, plain)
    support_trainer.log({})


def test_follows_is_ignored_without_the_support_mix(
    consistency_trainer, tiny_model, processor, unit_folder
):
    batch = unit_batch(processor, unit_folder, DESCRIPTIONS)
    with torch.no_grad():
        plain = consistency_trainer.compute_loss(tiny_model, dict(batch))
        flagged = consistency_trainer.compute_loss(
            tiny_model, dict(batch, follows=torch.tensor([False, True, False, False]))
        )
    assert torch.allclose(plain, flagged)
    logged_consistency(consistency_trainer)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"group_by_unit": False}, "group_by_unit"),
        ({"neutral_gamma": 1.0}, "neutral_gamma"),
        ({"consistency_beta": 0.5, "consistency_faithful": True}, "consistency_faithful"),
        ({"consistency_beta": 0.5, "consistency_same_answer": True}, "consistency_same_answer"),
        ({"support_answer_paths": None}, "token ids of the answers"),
        ({"support_answer_paths": {}}, "token ids of the answers"),
        ({"support_answer_paths": {"VSC": {"a": [5, 6], "b": [5, 6, 7]}}}, "first two tokens"),
    ],
)
def test_support_mix_refuses_what_it_cannot_combine_with(tiny_model, tmp_path, kwargs, message):
    from transformers import TrainingArguments

    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[])
    options = {
        "group_by_unit": True,
        "support_mix": True,
        "support_answer_paths": {"AQA": {"yes": [1], "no": [2]}},
    }
    with pytest.raises(ValueError, match=message):
        AnswerOnlyTrainer(model=tiny_model, args=args, **{**options, **kwargs})
