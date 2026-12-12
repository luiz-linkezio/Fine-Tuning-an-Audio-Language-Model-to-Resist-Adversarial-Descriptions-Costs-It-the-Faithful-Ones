"""Model preparation, training data and callbacks of `scripts/train_ft.py`.

Two modes:
    lora  LoRA on the attention and MLP projections of every language-model layer (never the audio
          encoder), with the audio-to-text projector fully trainable;
    full  the whole language model, the projector and the output head trainable, the audio
          encoder and the input embeddings frozen.

Trainable weights are kept in fp32 (the Trainer computes in bf16 under autocast on the GPU), so
small updates are not rounded away by bf16 weights. In both modes the key/value cache is off in
training (`disable_kv_cache`, D31).

Callbacks: `TimeBudgetCallback` stops training at the time budget, on SIGUSR1 or when a stop
file appears, at the same step on every process; `FullCheckpointCallback` writes the whole
model every few steps in full mode; `RotaryBufferCheck` checks the rotary buffers before the
first step; `JsonlLogCallback` keeps the log.
"""

import json
import math
import os
import re
import resource
import shutil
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
from lwim.ft.trainer import answer_lookup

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


def answer_token_paths(items, tokenizer):
    """{task: {answer: token ids}} of the answers of the training items, tokenized as
    `encode_example` does (without the end of turn): where the support mix of models M13 and
    M14 reads the model's confidence in its own answer (`lwim.ft.trainer.own_confidence`).

    Raises when two answers of one task share their first two tokens, or when two tasks have
    answers with the same first token (`lwim.ft.trainer.answer_lookup`). Sigh and Sneeze in VSC
    share their first token only, which `own_confidence` resolves at the second position."""
    paths = {}
    for task, answers in items.groupby("task")["answer"]:
        paths[str(task)] = {
            answer: [
                int(token) for token in tokenizer(answer, add_special_tokens=False)["input_ids"]
            ]
            for answer in sorted(set(answers))
        }
    answer_lookup(paths)
    return paths


def disable_kv_cache(model):
    """Turns the key/value cache off for training (D31: under activation checkpointing the
    recomputed forward appended its keys to the cache of the first one, "expanded size of the
    tensor (1682) must match the existing size (841)").

    Sets `use_cache` False on the model's config, on its `text_config` when there is one and on
    the config of every submodule that has the attribute. Returns {"use_cache": value,
    "text_config": value} with the values before (None where the config had no attribute), for
    `restore_use_cache` on a saved config.
    """
    config = model.config
    original = {"use_cache": getattr(config, "use_cache", None)}
    config.use_cache = False
    text_config = getattr(config, "text_config", None)
    if text_config is not None:
        original["text_config"] = getattr(text_config, "use_cache", None)
        text_config.use_cache = False
    for module in model.modules():
        module_config = getattr(module, "config", None)
        if module_config is not None and hasattr(module_config, "use_cache"):
            module_config.use_cache = False
    return original


def restore_use_cache(config_path, original):
    """Writes back into a saved config.json the `use_cache` values `disable_kv_cache` returned,
    so a saved model loads with the cache settings of the base model (a None removes the key)."""
    config = json.loads(Path(config_path).read_text())
    places = [(config, original.get("use_cache"))]
    if "text_config" in original and isinstance(config.get("text_config"), dict):
        places.append((config["text_config"], original["text_config"]))
    for place, value in places:
        if value is None:
            place.pop("use_cache", None)
        else:
            place["use_cache"] = value
    Path(config_path).write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")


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


STOP_REASONS = ("signal", "time_budget", "stop_file")


class TimeBudgetCallback(TrainerCallback):
    """Stops training when less than `margin_s` seconds are left before `deadline_unix`, on a
    request, or when the stop file exists.

    `request_stop` (installed as the SIGUSR1 handler by `install_signal`) stops at the end of the
    current step as well. With `stop_file`, the main process checks after every optimizer step
    whether that path exists. With several processes the decision is shared (an all-reduce of
    the three flags with MAX, which also carries the main process's stop-file check to the
    others): if any process wants to stop, all stop at the same step, so none waits forever in a
    collective. The first stop is recorded in `stopped_by` (the reasons, in `STOP_REASONS`
    order) and `stop_step`. The same all-reduce shares `near_deadline`: less than twice the
    margin is left, which `FullCheckpointCallback` reads to skip a periodic checkpoint that
    would eat into the margin of the final save.

    With `save_on_stop`, the stop also asks the Trainer for a checkpoint of that step
    (`checkpoint-<step>/`, optimizer state included), which the Trainer writes before it leaves
    the loop, so the run can resume from where the budget stopped it (LoRA).
    """

    def __init__(self, deadline_unix, margin_s=600, save_on_stop=False, stop_file=None):
        self.deadline_unix = deadline_unix
        self.margin_s = margin_s
        self.save_on_stop = save_on_stop
        self.stop_file = None if stop_file is None else Path(stop_file)
        self.stop_requested = False
        self.stopped_by = None
        self.stop_step = None
        self.near_deadline = False

    def request_stop(self, *_):
        self.stop_requested = True

    def install_signal(self, signum=signal.SIGUSR1):
        signal.signal(signum, self.request_stop)

    def _stop_reasons(self, is_main=True):
        """The reasons to stop now, the same on every process."""
        now = time.time()
        flags = [
            self.stop_requested,
            now >= self.deadline_unix - self.margin_s,
            is_main and self.stop_file is not None and self.stop_file.exists(),
            now >= self.deadline_unix - 2 * self.margin_s,  # near_deadline, not a stop reason
        ]
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            device = "cpu"
            if dist.get_backend() == "nccl":
                device = torch.device("cuda", torch.cuda.current_device())
            shared = torch.tensor([float(flag) for flag in flags], device=device)
            dist.all_reduce(shared, op=dist.ReduceOp.MAX)
            flags = [bool(flag) for flag in shared.tolist()]
        *flags, self.near_deadline = flags
        return [reason for reason, flag in zip(STOP_REASONS, flags, strict=True) if flag]

    def _should_stop(self):
        return bool(self._stop_reasons())

    def on_step_end(self, args, state, control, **kwargs):
        reasons = self._stop_reasons(state.is_world_process_zero)
        if reasons:
            control.should_training_stop = True
            if self.save_on_stop:
                control.should_save = True
            if self.stopped_by is None:
                self.stopped_by, self.stop_step = reasons, state.global_step
                if state.is_world_process_zero:
                    print(f"step {state.global_step}: training stops ({', '.join(reasons)})")
        return control


FULL_CHECKPOINT_MARKER = "checkpoint_complete.json"  # the last file of a full-mode checkpoint
FULL_CHECKPOINT_NAME = re.compile(r"checkpoint-(\d+)")


def complete_full_checkpoints(out):
    """{step: folder} of the checkpoint-<step>/ folders in `out` that hold the marker."""
    folders = {}
    for path in Path(out).glob("checkpoint-*"):
        match = FULL_CHECKPOINT_NAME.fullmatch(path.name)
        if match and path.is_dir() and (path / FULL_CHECKPOINT_MARKER).is_file():
            folders[int(match.group(1))] = path
    return folders


class FullCheckpointCallback(TrainerCallback):
    """Every `save_steps` optimizer steps, the whole model into `<out>/checkpoint-<step>/` (full
    mode; the Trainer's own checkpoints are off there).

    `save_fn(folder)` writes the weights and the config; it runs on every process, because
    under FSDP2 gathering the full state dict is a collective, and only the main process writes.
    Then the main process writes `FULL_CHECKPOINT_MARKER` last, so a folder without it was cut
    short, and keeps the newest `keep` complete checkpoints (0 keeps all of them); folders
    without the marker are left alone. No optimizer state: these checkpoints are for evaluation
    (`scripts/run_inference.py --checkpoint`), not for resuming. Nothing is written at the step
    where training stops (the planned end, the time budget or the stop file), since the final
    weights follow; this callback must therefore come after the ones that stop training. With
    `budget` (the run's `TimeBudgetCallback`), a checkpoint is also skipped when less than twice
    the save margin is left (`near_deadline`, the same on every process), so that the final save
    keeps its whole margin.
    """

    def __init__(self, out, save_steps, keep, save_fn, budget=None):
        if save_steps <= 0:
            raise ValueError(f"save_steps must be > 0, got {save_steps}")
        if keep < 0:
            raise ValueError(f"keep must be >= 0, got {keep}")
        self.out = Path(out)
        self.save_steps = save_steps
        self.keep = keep
        self.save_fn = save_fn
        self.budget = budget
        self.skipped = []  # steps whose checkpoint was skipped near the deadline

    def on_step_end(self, args, state, control, **kwargs):
        step = state.global_step
        if step % self.save_steps == 0 and not control.should_training_stop:
            if self.budget is not None and self.budget.near_deadline:
                self.skipped.append(step)
                if state.is_world_process_zero:
                    print(f"step {step}: checkpoint skipped, the deadline is near")
            else:
                self.save(step, state.is_world_process_zero)
        return control

    def save(self, step, is_main=True):
        folder = self.out / f"checkpoint-{step}"
        self.save_fn(folder)
        if not is_main:
            return
        marker = {"step": step, "time": time.time()}
        (folder / FULL_CHECKPOINT_MARKER).write_text(json.dumps(marker) + "\n")
        if self.keep:
            complete = sorted(complete_full_checkpoints(self.out).items())
            for _, old in complete[: -self.keep]:
                shutil.rmtree(old)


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
