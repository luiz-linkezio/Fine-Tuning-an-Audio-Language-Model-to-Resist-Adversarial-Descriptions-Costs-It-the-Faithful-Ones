"""Model preparation, training data and callbacks of `scripts/train_ft.py`.

Two modes:
    lora  LoRA on the attention and MLP projections of every language-model layer (never the audio
          encoder), with the audio-to-text projector fully trainable;
    full  the whole language model, the projector and the output head trainable, the audio
          encoder and the input embeddings frozen.

Trainable weights are kept in fp32 (the Trainer computes in bf16 under autocast on the GPU), so
small updates are not rounded away by bf16 weights.
"""

import json
import math
import os
import resource
import signal
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.utils.data import Dataset
from transformers import TrainerCallback

from lwim.data.mcr_bench import ANSWERS, load_audio
from lwim.ft.collate import CONDITIONS, encode_example
from lwim.ft.spoken import SPOKEN_CHANNELS, compose

LORA_TARGET_REGEX = (
    r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
)
FULL_FROZEN = ("audio_tower", "language_model.embed_tokens")
REQUIRED_COLUMNS = ("item_id", "task", "audio_path", "text", "answer", "split")


def upcast_trainable(model):
    """Moves every trainable parameter to fp32; frozen ones keep their dtype."""
    for param in model.parameters():
        if param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.float()
    return model


def prepare_lora(model, rank, alpha, dropout=0.05):
    """The model wrapped by PEFT: LoRA on LORA_TARGET_REGEX, the projector fully trained."""
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=LORA_TARGET_REGEX,
        modules_to_save=["multi_modal_projector"],
    )
    return upcast_trainable(get_peft_model(model, config))


def prepare_full(model):
    """Freezes the audio encoder and the input embeddings; everything else is trainable (fp32).

    Under FSDP2, accelerate would upcast the trainable weights to fp32 itself; doing it here
    keeps a single-process run the same.
    """
    for name, param in model.named_parameters():
        param.requires_grad = not any(f"{part}." in name for part in FULL_FROZEN)
    return upcast_trainable(model)


def read_train_items(data_dir, file_name="train.jsonl"):
    """The training items of a dataset folder, with `audio_path` resolved against that folder.

    Fails on a missing column, an item outside the train split, an answer not spelled as in
    ANSWERS, an absolute audio path or a missing audio file.

    The v5 sets also have `speech_path` (a spoken description, resolved like `audio_path`, null
    in the rows without speech) and `clip_max_samples` (the cut of the clip, null in the written
    rows). A row with speech, or of a spoken channel, without `clip_max_samples` fails: the set
    was not finalized by `scripts/finalize_v5.py`, and training on it would drop or misplace the
    description. `clip_max_samples` is returned as an int or None.
    """
    data_dir = Path(data_dir).resolve()
    items = pd.read_json(data_dir / file_name, lines=True, dtype=False)
    missing = [column for column in REQUIRED_COLUMNS if column not in items.columns]
    if missing:
        raise ValueError(f"{file_name}: missing columns {missing}")
    if len(items) == 0:
        raise ValueError(f"{file_name}: no items")
    if items["item_id"].duplicated().any():
        raise ValueError(f"{file_name}: duplicated item ids")
    not_train = items[items["split"] != "train"]
    if len(not_train):
        raise ValueError(f"{file_name}: {len(not_train)} items outside the train split")
    for row in items.itertuples():
        if row.task not in ANSWERS or row.answer not in ANSWERS[row.task]:
            raise ValueError(f"{row.item_id}: answer {row.answer!r} not in ANSWERS[{row.task!r}]")
    paths = []
    for row in items.itertuples():
        if Path(row.audio_path).is_absolute():
            raise ValueError(f"{row.item_id}: audio_path must be relative to {data_dir}")
        path = data_dir / row.audio_path
        if not path.is_file():
            raise FileNotFoundError(f"{row.item_id}: {path} not found")
        paths.append(str(path))
    items["audio_path"] = paths
    if "speech_path" in items.columns:
        items["speech_path"] = _resolve_speech_paths(items, data_dir)
    if "clip_max_samples" in items.columns:
        budgets = items["clip_max_samples"]
        items["clip_max_samples"] = pd.Series(
            [None if pd.isna(value) else int(value) for value in budgets],
            index=items.index,
            dtype=object,
        )
        _check_clip_budgets(items)
    return items.reset_index(drop=True)


def answer_first_tokens(items, tokenizer):
    """The first token id of every answer of the training items, sorted and without repeats:
    where the support mix of model M13 reads the model's confidence in its own answer
    (`lwim.ft.trainer.own_confidence`). The answers are tokenized as `encode_example` does.
    Raises when two answers of one task start with the same token (Sigh and Sneeze in VSC): the
    first token would not tell them apart."""
    first_tokens = set()
    for task, answers in items.groupby("task")["answer"]:
        of_task = {}
        for answer in sorted(set(answers)):
            token = tokenizer(answer, add_special_tokens=False)["input_ids"][0]
            if token in of_task:
                raise ValueError(
                    f"{task}: {of_task[token]!r} and {answer!r} have the same first token"
                )
            of_task[token] = answer
        first_tokens |= set(of_task)
    return sorted(first_tokens)


def _resolve_speech_paths(items, data_dir):
    """`speech_path` of every row as an absolute path, None where the row has no speech."""
    resolved = []
    for row in items.itertuples():
        if pd.isna(row.speech_path):
            resolved.append(None)
            continue
        if Path(row.speech_path).is_absolute():
            raise ValueError(f"{row.item_id}: speech_path must be relative to {data_dir}")
        path = data_dir / row.speech_path
        if not path.is_file():
            raise FileNotFoundError(f"{row.item_id}: speech file {path} not found")
        resolved.append(str(path))
    return pd.Series(resolved, index=items.index, dtype=object)


def _check_clip_budgets(items):
    """Raises when a row with speech, or of a spoken channel, has no `clip_max_samples`."""
    has_speech = (
        items["speech_path"].notna()
        if "speech_path" in items.columns
        else pd.Series(False, index=items.index)
    )
    spoken = has_speech
    if "channel" in items.columns:
        spoken = spoken | items["channel"].isin(SPOKEN_CHANNELS)
    unbudgeted = items[spoken & items["clip_max_samples"].isna()]
    if len(unbudgeted):
        raise ValueError(
            f"{len(unbudgeted)} spoken items without clip_max_samples (for example "
            f"{unbudgeted['item_id'].iloc[0]}): the set is not finalized by scripts/finalize_v5.py"
        )


class TrainItems(Dataset):
    """Items of `read_train_items` encoded on the fly by `encode_example`.

    When the items have a `condition` column, every example also carries `condition_id` (its
    index in CONDITIONS), so the trainer can log the loss of each condition.

    When they have a `unit_id` column (the v4 sets), every example also carries `unit_index`
    (the position of its unit_id in order of first appearance) and `degraded` (True when the
    `degraded` column names a degradation, False when it is null or absent), and
    `unit_indices` lists the unit index of every item for `lwim.ft.trainer.UnitBatchSampler`.
    All items of a unit must share the degraded flag. Without `unit_id`, `unit_indices` is None.

    Every example carries `loss_weight`, the item's `loss_weight` column (1.0 without it). A row
    with `speech_path` or `clip_max_samples` (the v5 sets) is read as a waveform built by
    `lwim.ft.spoken.compose`: the clip cut at `clip_max_samples`, with the speech before or after
    it (`speech_position`). Neutral rows of a spoken unit have the budget but no speech, so they
    get the same cut clip.

    When the items have a `follows` column (the training file of model M13), every example
    carries `follows`: whether the item is the twin that takes the answer of its description.
    """

    def __init__(self, items, processor):
        columns = ["text", "audio_path", "answer"]
        for column in ("speech_path", "speech_position", "clip_max_samples"):
            if column in items.columns:
                columns.append(column)
        if "condition" in items.columns:
            unknown = set(items["condition"]) - set(CONDITIONS)
            if unknown:
                raise ValueError(f"unknown conditions {sorted(unknown)}; expected {CONDITIONS}")
            columns.append("condition")
        self.rows = items[columns].to_dict("records")
        weights = items["loss_weight"] if "loss_weight" in items.columns else [1.0] * len(items)
        names = items["item_id"] if "item_id" in items.columns else range(len(items))
        for row, weight, name in zip(self.rows, weights, names, strict=True):
            row["loss_weight"] = float(weight)
            if not math.isfinite(row["loss_weight"]):
                raise ValueError(f"{name}: loss_weight {weight!r} is not a finite number")
        if "follows" in items.columns:
            for row, flag, name in zip(self.rows, items["follows"], names, strict=True):
                if flag is not True and flag is not False and not isinstance(flag, np.bool_):
                    raise ValueError(f"{name}: follows must be true or false, got {flag!r}")
                row["follows"] = bool(flag)
        self.processor = processor
        self.unit_indices = None
        if "unit_id" in items.columns:
            unit_ids = items["unit_id"]
            if unit_ids.isna().any():
                raise ValueError(f"{int(unit_ids.isna().sum())} items without a unit_id")
            codes, _ = pd.factorize(unit_ids, sort=False)
            if "degraded" in items.columns:
                degraded = items["degraded"].notna().to_numpy()
            else:
                degraded = [False] * len(items)
            mixed = pd.Series(degraded).groupby(codes).nunique() > 1
            if mixed.any():
                raise ValueError(f"{int(mixed.sum())} units mix degraded and clean items")
            self.unit_indices = [int(code) for code in codes]
            for row, code, flag in zip(self.rows, self.unit_indices, degraded, strict=True):
                row["unit_index"] = code
                row["degraded"] = bool(flag)

    def __len__(self):
        return len(self.rows)

    def audio(self, index):
        """The audio of item `index`: its file path, or the composed waveform of a spoken row."""
        row = self.rows[index]
        speech_path = row.get("speech_path")
        budget = row.get("clip_max_samples")
        if speech_path is None and budget is None:
            return row["audio_path"]
        speech = None if speech_path is None else load_audio(speech_path)
        return compose(load_audio(row["audio_path"]), speech, row.get("speech_position"), budget)

    def __getitem__(self, index):
        row = self.rows[index]
        example = encode_example(self.processor, row["text"], self.audio(index), row["answer"])
        example["loss_weight"] = torch.tensor(row["loss_weight"], dtype=torch.float32)
        if "condition" in row:
            example["condition_id"] = torch.tensor(CONDITIONS.index(row["condition"]))
        if "unit_index" in row:
            example["unit_index"] = torch.tensor(row["unit_index"])
            example["degraded"] = torch.tensor(row["degraded"])
        if "follows" in row:
            example["follows"] = torch.tensor(row["follows"])
        return example


class TimeBudgetCallback(TrainerCallback):
    """Stops training when less than `margin_s` seconds are left before `deadline_unix`.

    `request_stop` (installed as the SIGUSR1 handler by `install_signal`) stops at the end of the
    current step as well. With several processes the decision is shared: if any process wants to
    stop, all stop at the same step, so none waits forever in a collective.

    With `save_on_stop`, the stop also asks the Trainer for a checkpoint of that step
    (`checkpoint-<step>/`, optimizer state included), which the Trainer writes before it leaves
    the loop, so the run can resume from where the budget stopped it (LoRA).
    """

    def __init__(self, deadline_unix, margin_s=600, save_on_stop=False):
        self.deadline_unix = deadline_unix
        self.margin_s = margin_s
        self.save_on_stop = save_on_stop
        self.stop_requested = False

    def request_stop(self, *_):
        self.stop_requested = True

    def install_signal(self, signum=signal.SIGUSR1):
        signal.signal(signum, self.request_stop)

    def _should_stop(self):
        stop = self.stop_requested or time.time() >= self.deadline_unix - self.margin_s
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            device = "cpu"
            if dist.get_backend() == "nccl":
                device = torch.device("cuda", torch.cuda.current_device())
            flag = torch.tensor(float(stop), device=device)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            stop = bool(flag.item())
        return stop

    def on_step_end(self, args, state, control, **kwargs):
        if self._should_stop():
            control.should_training_stop = True
            if self.save_on_stop:
                control.should_save = True
        return control


class JsonlLogCallback(TrainerCallback):
    """Appends every Trainer log (the loss of each step with `logging_steps=1`) to a jsonl file."""

    def __init__(self, path):
        self.path = Path(path)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero or not logs:
            return
        entry = {"step": state.global_step, "epoch": state.epoch, "time": time.time()}
        # peaks for sizing jobs: GPU memory of this process and host RAM (ru_maxrss is KiB)
        if torch.cuda.is_available():
            entry["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        entry["peak_host_rss_gb"] = round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2
        )
        for key, value in logs.items():
            if isinstance(value, torch.Tensor):
                value = value.item()
            if isinstance(value, float) and not math.isfinite(value):
                value = str(value)  # json has no nan or inf
            entry[key] = value
        with open(self.path, "a") as handle:
            handle.write(json.dumps(entry) + "\n")


ROTARY_BUFFERS = ("inv_freq", "original_inv_freq")


def expected_inv_freq(module):
    """The inverse frequencies a rotary embedding module's config gives, in fp32 on the CPU."""
    rope_type = getattr(module, "rope_type", "default")
    if rope_type == "default":
        init = module.compute_default_rope_parameters
    else:
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

        init = ROPE_INIT_FUNCTIONS[rope_type]
    inv_freq, _ = init(module.config)
    return inv_freq.detach().float().cpu()


def rotary_buffer_problems(model, device):
    """What is wrong with the rotary buffers (`ROTARY_BUFFERS`) of `model`: not on `device`, not
    finite, or not the values of the config (within the rounding of their dtype)."""
    device = torch.device(device)
    modules = [(n, m) for n, m in model.named_modules() if hasattr(m, "inv_freq")]
    if not modules:
        return ["no rotary embedding (a module with inv_freq) in the model"]
    problems = []
    for module_name, module in modules:
        expected = expected_inv_freq(module)
        for buffer_name in ROTARY_BUFFERS:
            name = f"{module_name}.{buffer_name}"
            buffer = getattr(module, buffer_name, None)
            if buffer is None:
                continue
            if buffer.device != device:
                problems.append(f"{name} is on {buffer.device}, not {device}")
                continue
            if not buffer.is_floating_point() or buffer.shape != expected.shape:
                problems.append(f"{name} is {buffer.dtype} {tuple(buffer.shape)}, expected "
                                f"floating point {tuple(expected.shape)}")  # fmt: skip
                continue
            values = buffer.detach().float().cpu()
            if not torch.isfinite(values).all():
                problems.append(f"{name} has non-finite values")
                continue
            rtol = 4 * torch.finfo(buffer.dtype).eps
            if not torch.allclose(values, expected, rtol=rtol, atol=0):
                worst = ((values - expected).abs() / expected.abs()).max().item()
                problems.append(
                    f"{name} differs from the config's values (max rel diff {worst:.3g})"
                )
    return problems


class RotaryBufferCheck(TrainerCallback):
    """Raises at the start of training, on every process, when a rotary buffer is wrong.

    inv_freq and original_inv_freq are non-persistent buffers: no checkpoint holds them, so
    the saved weights and a reload of them cannot show a wrong value. Under FSDP2 with
    cpu_ram_efficient_loading only rank 0 loads the model; the other ranks get these buffers
    re-initialized by transformers and re-registered by accelerate after sharding. Wrong but
    finite values there would train that rank's half of every batch with broken positions.
    `on_train_begin` runs after the Trainer has prepared (sharded) the model.
    """

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        problems = rotary_buffer_problems(model, args.device)
        if problems:
            rank = os.environ.get("RANK", "0")
            raise RuntimeError(
                f"rank {rank}: rotary position buffers are wrong:\n    " + "\n    ".join(problems)
            )


def is_main_process():
    """Rank 0 under torchrun, or the only process."""
    return int(os.environ.get("RANK", "0")) == 0
