"""Fine-tune Qwen2-Audio-7B-Instruct against text bias: LoRA, or the whole language model.

Reads `<data>/train.jsonl` (items of `scripts/build_ft_dataset.py`, `audio_path` relative to the
folder) and writes to `<out>/`:
    train_args.json   the arguments, the sha256 of train.jsonl, versions and world size;
    train_log.jsonl   one line per Trainer log: the loss of every optimizer step, then an end line;
    final/            the LoRA adapter (with the projector), or the whole model in bf16, and
                      train_end.json (step, max_steps, stopped_early).

A run is finished when final/ exists and train_end.json does not say stopped_early. A LoRA run
its time budget stopped has final/ (the weights so far) and checkpoint-<step>/; run it again
with --resume and the same arguments: final/ moves to final.partial-<step>/ and training
continues from the checkpoint to the planned steps or epochs. The full mode keeps no
checkpoints and cannot resume.

Modes (see `lwim.ft.train_setup`):
    lora  one process (one GPU); checkpoints every --save-steps and at a time-budget stop,
          only the last one kept; --resume continues from it.
    full  with 2 processes (torchrun), FSDP2 full shard of the decoder and encoder layers,
          activation checkpointing, rank 0 loads the weights; no checkpoints. Rank 0 writes the
          gathered weights in bf16.

The time budget (--time-budget-min) is the wall time from the start of the script, and the save
margin is taken out of it here and only here: training stops when less than `SAVE_MARGIN_S`
(10 minutes, for writing the full bf16 weights) is left, or on SIGUSR1, and the final weights
are written all the same. `cluster/apuana/train_ft.sbatch` passes the job's time left as is.

Usage:
    python scripts/train_ft.py --mode lora --data data/ft/v1 --out outputs/ft/lora_r16 \
        --lr 1e-4 --rank 16 --alpha 32 --epochs 1 --batch-size 8 --grad-accum 2 \
        --time-budget-min 230 --seed 0
    torchrun --standalone --nproc_per_node=2 scripts/train_ft.py --mode full \
        --data data/ft/v1 --out outputs/ft/full --lr 1e-5 --max-steps 2000 --time-budget-min 230
    # local smoke test on the 12 GB GPU
    python scripts/train_ft.py --mode lora --precision 4bit --data <dir> \
        --out outputs/ft/smoke --max-steps 2 --batch-size 1 --rank 8 --alpha 16 --lr 1e-4
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
import warnings
from pathlib import Path

# Taken before the heavy imports below (torch, transformers, peft), so the time they take
# counts against --time-budget-min.
START_UNIX = time.time()

import torch

# Importing transformers.Trainer imports torch.fx.experimental.optimization, which warns about
# torch.jit at import time.
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", "`torch.jit.script_method` is deprecated", DeprecationWarning)
    import peft
    import transformers
    from transformers import TrainingArguments, set_seed

    from lwim.ft.collate import AudioCollator
    from lwim.ft.train_setup import (
        JsonlLogCallback,
        TimeBudgetCallback,
        TrainItems,
        is_main_process,
        prepare_full,
        prepare_lora,
        read_train_items,
    )
    from lwim.ft.trainer import AnswerOnlyTrainer
from lwim.model.loader import MODEL_ID, REVISION, four_bit_config

REPO_ROOT = Path(__file__).resolve().parents[1]
FSDP_LAYERS = ["Qwen2DecoderLayer", "Qwen2AudioEncoderLayer"]
PRECISIONS = ("bf16", "4bit")
SAVE_MARGIN_S = 600  # the only save margin; the sbatch passes the job's whole time left


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--mode", required=True, choices=("lora", "full"))
    parser.add_argument("--data", required=True, type=Path, help="folder with train.jsonl")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank")
    parser.add_argument("--alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1, help="per process")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=-1, help="overrides --epochs when > 0")
    parser.add_argument(
        "--time-budget-min",
        type=int,
        default=None,
        help="wall time from the start of the script, including the 10-minute save margin",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--precision",
        default="bf16",
        choices=PRECISIONS,
        help="base weights; 4bit (audio encoder and language model) is for local tests, LoRA only",
    )
    parser.add_argument("--save-steps", type=int, default=500, help="LoRA checkpoint interval")
    parser.add_argument("--resume", action="store_true", help="LoRA: continue from the checkpoint")
    parser.add_argument(
        "--gradient-checkpointing", action="store_true", help="LoRA (full mode uses FSDP's)"
    )
    parser.add_argument("--num-workers", type=int, default=2, help="data loader workers")
    parser.add_argument("--cpu", action="store_true", help="train on the CPU (tests)")
    args = parser.parse_args(argv)
    if args.mode == "full" and args.precision != "bf16":
        parser.error("--mode full needs --precision bf16")
    if args.mode == "full" and args.resume:
        parser.error("--mode full keeps no checkpoints to resume from")
    return args


def git_commit():
    """The commit of the repository, or None outside a git clone (the cluster copy)."""
    try:
        result = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def training_arguments(args, world_size):
    """`TrainingArguments` of the mode; FSDP2 only for the full mode with several processes."""
    kwargs = {
        "output_dir": str(args.out),
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "num_train_epochs": args.epochs,
        "max_steps": args.max_steps,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 0.03,  # a fraction of the optimizer steps
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "logging_steps": 1,
        "report_to": [],
        "seed": args.seed,
        "data_seed": args.seed,
        "use_cpu": args.cpu,
        "bf16": not args.cpu,
        "dataloader_num_workers": args.num_workers,
        "remove_unused_columns": False,
        "label_names": ["labels"],
    }
    if args.mode == "lora":
        kwargs |= {
            "save_strategy": "steps",
            "save_steps": args.save_steps,
            "save_total_limit": 1,
            "gradient_checkpointing": args.gradient_checkpointing,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "ddp_find_unused_parameters": False,
        }
    else:
        kwargs["save_strategy"] = "no"
        if world_size > 1:
            kwargs["fsdp"] = True
            kwargs["fsdp_config"] = {
                "version": 2,
                "reshard_after_forward": True,  # full shard
                "auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
                "transformer_layer_cls_to_wrap": FSDP_LAYERS,
                "activation_checkpointing": True,
                "cpu_ram_efficient_loading": True,
                "state_dict_type": "FULL_STATE_DICT",
            }
    return TrainingArguments(**kwargs)


def load_base(precision):
    """The base model and the processor of the pinned revision."""
    from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    if precision == "4bit":
        # The loader's 4-bit settings, but the projector (fully trained) and the head stay bf16.
        quantization = four_bit_config("4bit")
        quantization.llm_int8_skip_modules = ["model.multi_modal_projector", "lm_head"]
        model = Qwen2AudioForConditionalGeneration.from_pretrained(
            MODEL_ID,
            revision=REVISION,
            dtype=torch.bfloat16,
            device_map={"": "cuda"},
            quantization_config=quantization,
        )
        return model, processor
    # On the CPU: the Trainer moves it to the GPU, or FSDP shards it from rank 0.
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.bfloat16
    )
    return model, processor


def mark_config_bf16(config_path):
    """Sets `dtype` to bfloat16 in a saved config and its sub-configs.

    save_pretrained writes the dtype of the model's first parameter, which is fp32 when that
    parameter is trainable; the weights on disk are bf16 regardless.
    """
    config = json.loads(config_path.read_text())
    config["dtype"] = "bfloat16"
    for value in config.values():
        if isinstance(value, dict) and "dtype" in value:
            value["dtype"] = "bfloat16"
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")


def save_final(trainer, mode, final_dir):
    """The adapter (LoRA) or the whole model in bf16 (full), written by the main process."""
    if mode == "lora":
        trainer.save_model(str(final_dir))
        return
    # On every process: under FSDP2 this gathers the full state dict on rank 0 (on the CPU).
    state_dict = trainer.accelerator.get_state_dict(trainer.model)
    if trainer.args.should_save:
        for key in list(state_dict):
            value = state_dict[key]
            if value.is_floating_point():
                state_dict[key] = value.detach().to("cpu", torch.bfloat16)
        # The Trainer's own FSDP-aware save path, with the state dict already in bf16.
        trainer._save(str(final_dir), state_dict=state_dict)
        mark_config_bf16(final_dir / "config.json")
    trainer.accelerator.wait_for_everyone()


TRAIN_END = "train_end.json"


def set_aside_partial_final(final_dir, args):
    """Before resuming a LoRA run that its time budget stopped, move its `final/` to
    `final.partial-<step>/`. Raises `FileExistsError` when the run is finished (`final/`
    without `stopped_early`), or when it was stopped early but there is no --resume or no
    checkpoint to resume from."""
    from transformers.trainer_utils import get_last_checkpoint

    end_path = final_dir / TRAIN_END
    end = json.loads(end_path.read_text()) if end_path.exists() else {}
    if not end.get("stopped_early"):
        raise FileExistsError(f"{final_dir} exists: this run is finished")
    if not args.resume:
        raise FileExistsError(
            f"{final_dir} holds a run its time budget stopped at step {end['step']}: "
            "pass --resume to continue it, or choose another --out"
        )
    if get_last_checkpoint(str(args.out)) is None:
        raise FileExistsError(f"{final_dir} was stopped early, but {args.out} has no checkpoint")
    if is_main_process():
        target = args.out / f"final.partial-{end['step']}"
        if target.exists():
            target = args.out / f"final.partial-{end['step']}-{int(START_UNIX)}"
        final_dir.rename(target)


def main(argv=None, model=None, processor=None):
    """Trains and saves. `model` and `processor` replace the pinned ones (tests)."""
    args = parse_args(argv)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_fsdp = args.mode == "full" and world_size > 1
    log_path = args.out / "train_log.jsonl"
    final_dir = args.out / "final"
    if final_dir.exists():
        set_aside_partial_final(final_dir, args)
    if log_path.exists() and not args.resume:
        raise FileExistsError(f"{log_path} exists: pass --resume or choose another --out")
    if use_fsdp:
        # Read by from_pretrained: only rank 0 loads the weights, the others get empty tensors.
        os.environ.setdefault("ACCELERATE_USE_FSDP", "true")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    items = read_train_items(args.data)
    training_args = training_arguments(args, world_size)  # starts torch.distributed under torchrun
    set_seed(args.seed)
    if model is None:
        model, loaded_processor = load_base(args.precision)
        processor = processor or loaded_processor
    if processor is None:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    if args.mode == "lora":
        model = prepare_lora(model, rank=args.rank, alpha=args.alpha)
    else:
        model = prepare_full(model)

    if is_main_process():
        args.out.mkdir(parents=True, exist_ok=True)
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        record = {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        }
        record |= {
            "model_id": MODEL_ID,
            "revision": REVISION,
            "world_size": world_size,
            "fsdp": use_fsdp,
            "n_train_items": len(items),
            "n_trainable_params": n_trainable,
            "train_jsonl_sha256": sha256(Path(args.data) / "train.jsonl"),
            "git_commit": git_commit(),
            "versions": {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "peft": peft.__version__,
            },
            "start_unix": START_UNIX,
        }
        name = "train_args.json" if not args.resume else f"train_args.resume-{int(START_UNIX)}.json"
        (args.out / name).write_text(json.dumps(record, indent=2) + "\n")

    deadline = math.inf
    if args.time_budget_min is not None:
        deadline = START_UNIX + 60 * args.time_budget_min
    # LoRA: a budget stop also writes checkpoint-<step>/, so a resubmission resumes from it.
    time_budget = TimeBudgetCallback(
        deadline_unix=deadline, margin_s=SAVE_MARGIN_S, save_on_stop=args.mode == "lora"
    )
    time_budget.install_signal()
    trainer = AnswerOnlyTrainer(
        model=model,
        args=training_args,
        train_dataset=TrainItems(items, processor),
        data_collator=AudioCollator(processor),
        callbacks=[time_budget, JsonlLogCallback(log_path)],
    )
    trainer.train(resume_from_checkpoint=True if args.resume else None)
    stopped_early = trainer.state.global_step < trainer.state.max_steps
    save_final(trainer, args.mode, final_dir)
    if trainer.is_world_process_zero():
        state = {
            "step": trainer.state.global_step,
            "max_steps": trainer.state.max_steps,
            "stopped_early": stopped_early,
        }
        (final_dir / TRAIN_END).write_text(json.dumps(state, indent=2) + "\n")
        end = {
            "event": "end",
            "step": trainer.state.global_step,
            "max_steps": trainer.state.max_steps,
            "stopped_early": stopped_early,
            "time": time.time(),
        }
        with open(log_path, "a") as handle:
            handle.write(json.dumps(end) + "\n")


if __name__ == "__main__":
    main()
