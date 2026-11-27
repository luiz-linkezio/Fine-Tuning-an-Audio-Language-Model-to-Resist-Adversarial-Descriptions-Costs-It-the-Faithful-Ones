"""Fine-tune Qwen2-Audio-7B-Instruct against text bias: LoRA, or the whole language model.

Reads `<data>/train.jsonl` (items of `scripts/build_ft_dataset.py`, `audio_path` relative to the
folder) and writes to `<out>/`:
    train_args.json   the arguments, the sha256 of train.jsonl, versions and world size;
    train_log.jsonl   one line per Trainer log: the loss of every optimizer step (and the loss of
                      each condition, `loss_<condition>`, `loss_consistency` with
                      --consistency-beta, and `mean_q` with --neutral-gamma), then an end line
                      (step, max_steps, stopped_early, stopped_by);
    final/            the LoRA adapter (with the projector), or the whole model in bf16, and
                      train_end.json (step, max_steps, stopped_early, stopped_by);
    checkpoint-<step>/
                      every --save-steps optimizer steps, the newest --keep-checkpoints kept
                      (default 1, 0 for all): the Trainer's checkpoint in LoRA mode (adapter
                      and optimizer state, trainer_state.json written last), the whole model in
                      bf16 in full mode (weights and config, checkpoint_complete.json written
                      last, no optimizer state).

A run is finished when final/ holds train_end.json and it does not say stopped_early; a final/
without train_end.json was cut short while it was written and is unfinished. stopped_by names
what ended an unfinished run at that step ("time_budget", "signal" for SIGUSR1, "stop_file"),
and is null when the run reached its planned steps. A LoRA run that was stopped early has final/
(the weights so far) and checkpoint-<step>/; run it again with --resume and the same arguments:
final/ moves to final.partial-<step>/ and training continues from the last complete checkpoint
(one with trainer_state.json, which the Trainer writes last) to the planned steps or epochs.
Checkpoints without it were cut short too: they move to incomplete-checkpoint-<step>/, out of the
Trainer's sight. --resume refuses training arguments that differ from the saved train_args.json
(`RESUME_KEYS`). The full mode cannot resume: its checkpoints are for evaluation
(`scripts/run_inference.py --checkpoint`).

Modes (see `lwim.ft.train_setup`):
    lora  one process (one GPU); checkpoints every --save-steps and at an early stop;
          --resume continues from the last complete one. --group-by-unit is refused with
          several processes (untested with LoRA).
    full  with 2 processes (torchrun), FSDP2 full shard of the decoder and encoder layers,
          activation checkpointing, rank 0 loads the weights; the audio encoder and the input
          embeddings frozen (`prepare_full`). Every process checks its rotary position buffers
          before the first step (`RotaryBufferCheck`). Rank 0 writes the gathered weights in
          bf16, in final/ and in every checkpoint (`FullCheckpointCallback`). All the flags
          below work here too, also with several processes: whole units go round robin to the
          processes (see `lwim.ft.trainer`).

In both modes the key/value cache is off during training (D31, `disable_kv_cache`); the saved
config of the whole model gets the base model's cache settings back.

Unit grouping and the consistency term (run D of the retrain design):
    --group-by-unit        every micro-batch holds the items of one unit (`unit_id` column of
                           the v4 sets: 3 or 4 items), units shuffled with --seed, a new order
                           each epoch; --batch-size is then ignored and --grad-accum counts units
                           (per process).
    --consistency-beta B   adds B * KL(p_neutral || p_item) of the adversarial and irrelevant
                           items of the clean units (see `lwim.ft.trainer`); needs
                           --group-by-unit. The log gets loss_consistency.
    --neutral-gamma G      weights the cross-entropy of the clean units by the neutral item's
                           probability q of the answer (D37, run E): faithful 1 + G * (1 - q),
                           adversarial and irrelevant 1 + G * q, renormalised within the unit
                           (see `lwim.ft.trainer`); needs --group-by-unit. The log gets mean_q.
                           The answer weights (`loss_weight` column of the v5 sets) always
                           apply, with or without this flag.
    --consistency-faithful, --consistency-degraded
                           (run E2) widen the consistency term to the faithful items and to
                           the units with degraded audio; both need --consistency-beta.
    --consistency-same-answer
                           (run E3) an item whose answer is not the neutral item's stays out
                           of the consistency term instead of being an error.
    --train-file NAME      the items file inside --data (default train.jsonl); run E2 keeps
                           one file per target in the folder of its set.
    --support-mix          (models M13 and M14, D53 and D55) the description counts in
                           proportion to the model's own doubt: every lie of the training file
                           comes twice, with the label and, in a twin with `follows`, with the
                           answer it points to (`scripts/make_e2_targets.py support`), and the
                           two are weighted by c and 1 - c, c the model's confidence in its own
                           answer to the unit's neutral item in that step, among the answers of
                           the unit's task (`answer_token_paths`, saved in train_args.json as
                           support_answer_paths). The consistency term then covers the
                           irrelevant items only. Needs --group-by-unit; not with
                           --neutral-gamma, --consistency-faithful or --consistency-same-answer.
                           The log gets mean_confidence and loss_follow.

The time budget (--time-budget-min) is the wall time from the start of the script, and the save
margin is taken out of it here and only here: training stops when less than `SAVE_MARGIN_S`
(10 minutes, for writing the full bf16 weights) is left, on SIGUSR1, or, with --stop-file PATH,
after the first optimizer step at whose end PATH exists (checked by the main process, the
decision shared by all processes); the final weights are written all the same. A stop file that
exists already at the start is refused. `cluster/apuana/train_ft.sbatch` passes the job's time
left as is.

Usage:
    python scripts/train_ft.py --mode lora --data data/ft/v1 --out outputs/ft/lora_r16 \
        --lr 1e-4 --rank 16 --alpha 32 --epochs 1 --batch-size 8 --grad-accum 2 \
        --time-budget-min 230 --seed 0
    torchrun --standalone --nproc_per_node=2 scripts/train_ft.py --mode full \
        --data data/ft/v1 --out outputs/ft/full --lr 1e-5 --max-steps 2000 --time-budget-min 230
    torchrun --standalone --nproc_per_node=2 scripts/train_ft.py --mode full \
        --data <dir> --train-file train_support.jsonl --out outputs/ft/full_support \
        --lr 1e-5 --epochs 1 --grad-accum 2 --group-by-unit --consistency-beta 0.5 \
        --consistency-degraded --support-mix --save-steps 500 --keep-checkpoints 0 \
        --stop-file outputs/ft/full_support.stop --seed 0
    python scripts/train_ft.py --mode lora --data data/ft/v4 --out outputs/ft/run_d \
        --lr 1e-4 --rank 16 --alpha 32 --epochs 1 --grad-accum 2 \
        --group-by-unit --consistency-beta 0.5 --time-budget-min 230 --seed 0
    python scripts/train_ft.py --mode lora --data data/ft/v5 --out outputs/ft/run_e \
        --lr 1e-4 --rank 16 --alpha 32 --epochs 1 --grad-accum 2 \
        --group-by-unit --consistency-beta 0.5 --neutral-gamma 1 --save-steps 500 \
        --keep-checkpoints 0 --seed 0
    # local smoke test on the 12 GB GPU
    python scripts/train_ft.py --mode lora --precision 4bit --data <dir> \
        --out outputs/ft/smoke --max-steps 2 --batch-size 1 --rank 8 --alpha 16 --lr 1e-4
"""

import argparse
import functools
import hashlib
import json
import math
import os
import re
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
        FullCheckpointCallback,
        JsonlLogCallback,
        RotaryBufferCheck,
        TimeBudgetCallback,
        TrainItems,
        answer_token_paths,
        disable_kv_cache,
        is_main_process,
        prepare_full,
        prepare_lora,
        read_train_items,
        restore_use_cache,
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
    parser.add_argument(
        "--batch-size", type=int, default=1, help="per process; ignored with --group-by-unit"
    )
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
    parser.add_argument(
        "--warmup", type=float, default=0.03, help="warmup, as a fraction of the optimizer steps"
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        default=500,
        help="checkpoint interval in optimizer steps (full mode: the whole model in bf16)",
    )
    parser.add_argument(
        "--keep-checkpoints",
        type=int,
        default=1,
        help="checkpoints kept on disk (the newest); 0 keeps all of them",
    )
    parser.add_argument(
        "--stop-file",
        type=Path,
        default=None,
        help="stop after the optimizer step at whose end this path exists, as a time-budget "
        "stop does (refused if it exists at the start)",
    )
    parser.add_argument("--resume", action="store_true", help="LoRA: continue from the checkpoint")
    parser.add_argument(
        "--gradient-checkpointing", action="store_true", help="LoRA (full mode uses FSDP's)"
    )
    parser.add_argument(
        "--group-by-unit",
        action="store_true",
        help="one unit (unit_id) per micro-batch, --batch-size ignored; several processes only "
        "with --mode full",
    )
    parser.add_argument(
        "--consistency-beta",
        type=float,
        default=0.0,
        help="weight of the KL to the neutral item of the unit (needs --group-by-unit)",
    )
    parser.add_argument(
        "--neutral-gamma",
        type=float,
        default=0.0,
        help="gamma of the neutral-guided weights of the cross-entropy (needs --group-by-unit)",
    )
    parser.add_argument(
        "--consistency-faithful",
        action="store_true",
        help="the consistency term also covers the faithful items (run E2; needs --consistency-beta)",
    )
    parser.add_argument(
        "--consistency-degraded",
        action="store_true",
        help="the consistency term also covers the degraded units (run E2; needs --consistency-beta)",
    )
    parser.add_argument(
        "--consistency-same-answer",
        action="store_true",
        help="leave out of the consistency term the items whose answer is not the neutral "
        "item's (run E3; needs --consistency-beta)",
    )
    parser.add_argument(
        "--support-mix",
        action="store_true",
        help="weigh every lie between its label and the answer of its description by the "
        "model's own confidence without description (model M13; needs --group-by-unit)",
    )
    parser.add_argument(
        "--train-file",
        default="train.jsonl",
        help="the items file inside --data (run E2 keeps one file per target in the same folder)",
    )
    parser.add_argument("--num-workers", type=int, default=2, help="data loader workers")
    parser.add_argument("--cpu", action="store_true", help="train on the CPU (tests)")
    args = parser.parse_args(argv)
    if args.mode == "full" and args.precision != "bf16":
        parser.error("--mode full needs --precision bf16")
    if args.mode == "full" and args.resume:
        parser.error("--mode full cannot resume (its checkpoints hold no optimizer state)")
    if args.save_steps <= 0:
        parser.error("--save-steps must be > 0")
    if args.keep_checkpoints < 0:
        parser.error("--keep-checkpoints must be >= 0")
    if args.consistency_beta < 0:
        parser.error("--consistency-beta must be >= 0")
    if args.consistency_beta > 0 and not args.group_by_unit:
        parser.error("--consistency-beta needs --group-by-unit")
    if args.neutral_gamma < 0:
        parser.error("--neutral-gamma must be >= 0")
    if args.neutral_gamma > 0 and not args.group_by_unit:
        parser.error("--neutral-gamma needs --group-by-unit")
    wider = args.consistency_faithful or args.consistency_degraded or args.consistency_same_answer
    if wider and args.consistency_beta <= 0:
        parser.error(
            "--consistency-faithful, --consistency-degraded and --consistency-same-answer need "
            "--consistency-beta"
        )
    if args.support_mix:
        if not args.group_by_unit:
            parser.error("--support-mix needs --group-by-unit")
        for flag, value in (
            ("--neutral-gamma", args.neutral_gamma > 0),
            ("--consistency-faithful", args.consistency_faithful),
            ("--consistency-same-answer", args.consistency_same_answer),
        ):
            if value:
                parser.error(f"--support-mix does not combine with {flag}")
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
        "warmup_steps": args.warmup,  # below 1: a fraction of the optimizer steps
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
            "save_total_limit": args.keep_checkpoints or None,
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


def save_full_model(trainer, folder, use_cache=None):
    """The whole model in bf16 (weights and config.json), written by the main process; called on
    every process. `use_cache` (from `disable_kv_cache`) goes back into the saved config."""
    # On every process: under FSDP2 this gathers the full state dict on rank 0 (on the CPU).
    state_dict = trainer.accelerator.get_state_dict(trainer.model)
    if trainer.args.should_save:
        for key in list(state_dict):
            value = state_dict[key]
            if value.is_floating_point():
                state_dict[key] = value.detach().to("cpu", torch.bfloat16)
        # The Trainer's own FSDP-aware save path, with the state dict already in bf16.
        trainer._save(str(folder), state_dict=state_dict)
        mark_config_bf16(Path(folder) / "config.json")
        if use_cache is not None:
            restore_use_cache(Path(folder) / "config.json", use_cache)
    trainer.accelerator.wait_for_everyone()


def save_final(trainer, mode, final_dir, use_cache=None):
    """The adapter (LoRA) or the whole model in bf16 (full, `save_full_model`), written by the
    main process."""
    if mode == "lora":
        trainer.save_model(str(final_dir))
        return
    save_full_model(trainer, final_dir, use_cache)


TRAIN_END = "train_end.json"
TRAIN_ARGS = "train_args.json"
TRAINER_STATE = "trainer_state.json"  # the last file the Trainer writes into a checkpoint
CHECKPOINT_NAME = re.compile(r"checkpoint-(\d+)")
# The arguments a resumed run must share with the run it continues.
RESUME_KEYS = (
    "mode",
    "precision",
    "data",
    "lr",
    "rank",
    "alpha",
    "epochs",
    "batch_size",
    "grad_accum",
    "max_steps",
    "seed",
    "warmup",
    "group_by_unit",
    "consistency_beta",
    "neutral_gamma",
    "consistency_faithful",
    "consistency_degraded",
    "consistency_same_answer",
    "support_mix",
    "train_file",
)
# Values of RESUME_KEYS that runs saved before the key existed were trained with.
RESUME_DEFAULTS = {
    "warmup": 0.03,
    "group_by_unit": False,
    "consistency_beta": 0.0,
    "neutral_gamma": 0.0,
    "consistency_faithful": False,
    "consistency_degraded": False,
    "consistency_same_answer": False,
    "support_mix": False,
    "train_file": "train.jsonl",
}


def checkpoint_folders(out):
    """{step: folder} of the checkpoint-<step>/ folders in `out`, complete or not."""
    folders = {}
    for path in Path(out).glob("checkpoint-*"):
        match = CHECKPOINT_NAME.fullmatch(path.name)
        if match and path.is_dir():
            folders[int(match.group(1))] = path
    return folders


def last_complete_checkpoint(out):
    """The checkpoint with the highest step that holds trainer_state.json, or None."""
    complete = [
        (step, path)
        for step, path in checkpoint_folders(out).items()
        if (path / TRAINER_STATE).is_file()
    ]
    return max(complete)[1] if complete else None


def set_aside_incomplete_checkpoints(out):
    """Moves checkpoint-<step>/ folders without trainer_state.json to incomplete-checkpoint-<step>/.

    Left in place, the Trainer would take the newest of them as the checkpoint to resume from,
    and its rotation (save_total_limit) could keep it and delete the complete one.
    """
    for path in checkpoint_folders(out).values():
        if (path / TRAINER_STATE).is_file():
            continue
        target = path.with_name(f"incomplete-{path.name}")
        if target.exists():
            target = path.with_name(f"incomplete-{path.name}-{int(START_UNIX)}")
        print(f"{path} has no {TRAINER_STATE} (cut short while saving): moved to {target.name}")
        path.rename(target)


def check_resume_args(args):
    """Raises `ValueError` when the arguments of `RESUME_KEYS` differ from the saved
    train_args.json, and `FileNotFoundError` when there is none to compare with."""
    saved_path = args.out / TRAIN_ARGS
    if not saved_path.exists():
        raise FileNotFoundError(f"--resume: {saved_path} not found, nothing to compare with")
    saved = json.loads(saved_path.read_text())
    differences = []
    for key in RESUME_KEYS:
        old, new = saved.get(key, RESUME_DEFAULTS.get(key)), getattr(args, key)
        if key == "data":
            same = old is not None and Path(old).resolve() == Path(new).resolve()
            new = str(new)
        else:
            same = old == new
        if not same:
            differences.append(f"{key}: saved {old!r}, now {new!r}")
    if differences:
        raise ValueError(
            f"--resume with training arguments that differ from {saved_path}:\n    "
            + "\n    ".join(differences)
            + "\nresubmit with the original arguments, or choose another --out"
        )


def set_aside_partial_final(final_dir, args):
    """Before resuming an unfinished LoRA run, move its `final/` to `final.partial-<step>/`.

    Unfinished: train_end.json says stopped_early (the time budget stopped it), or there is no
    train_end.json (the job was killed while writing final/). Raises `FileExistsError` when
    the run is finished, or when it is unfinished but there is no --resume or no complete
    checkpoint to resume from.
    """
    end_path = final_dir / TRAIN_END
    if end_path.exists():
        end = json.loads(end_path.read_text())
        if not end.get("stopped_early"):
            raise FileExistsError(f"{final_dir} exists: this run is finished")
        state, label = f"holds a run its time budget stopped at step {end['step']}", end["step"]
    else:
        state, label = f"has no {TRAIN_END} (cut short while it was written)", "unknown"
    if not args.resume:
        raise FileExistsError(
            f"{final_dir} {state}: pass --resume to continue it, or choose another --out"
        )
    if last_complete_checkpoint(args.out) is None:
        raise FileExistsError(f"{final_dir} {state}, but {args.out} has no complete checkpoint")
    if is_main_process():
        target = args.out / f"final.partial-{label}"
        if target.exists():
            target = args.out / f"final.partial-{label}-{int(START_UNIX)}"
        final_dir.rename(target)


def main(argv=None, model=None, processor=None):
    """Trains and saves. `model` and `processor` replace the pinned ones (tests)."""
    args = parse_args(argv)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_fsdp = args.mode == "full" and world_size > 1
    if args.group_by_unit and world_size > 1 and args.mode == "lora":
        raise ValueError(
            f"--group-by-unit with several processes is for --mode full only (untested with "
            f"LoRA); WORLD_SIZE is {world_size}"
        )
    if args.stop_file is not None and args.stop_file.exists():
        raise FileExistsError(
            f"the stop file {args.stop_file} exists already: remove it, or training would stop "
            "after its first step"
        )
    log_path = args.out / "train_log.jsonl"
    final_dir = args.out / "final"
    if args.resume:
        check_resume_args(args)
    if final_dir.exists():
        set_aside_partial_final(final_dir, args)
    if log_path.exists() and not args.resume:
        raise FileExistsError(f"{log_path} exists: pass --resume or choose another --out")
    resume_from = None
    if args.resume:
        resume_from = last_complete_checkpoint(args.out)
        if resume_from is None:
            raise FileNotFoundError(f"--resume: {args.out} has no complete checkpoint")
        if is_main_process():
            set_aside_incomplete_checkpoints(args.out)
    if use_fsdp:
        # Read by from_pretrained: only rank 0 loads the weights, the others get empty tensors.
        os.environ.setdefault("ACCELERATE_USE_FSDP", "true")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    items = read_train_items(args.data, args.train_file)
    train_file = f"{args.data}/{args.train_file}"
    if args.group_by_unit and "unit_id" not in items.columns:
        raise ValueError(f"--group-by-unit: {train_file} has no unit_id column")
    if args.consistency_beta > 0 and "condition" not in items.columns:
        raise ValueError(f"--consistency-beta: {train_file} has no condition column")
    if args.neutral_gamma > 0 and "condition" not in items.columns:
        raise ValueError(f"--neutral-gamma: {train_file} has no condition column")
    if args.support_mix:
        absent = [column for column in ("condition", "follows") if column not in items.columns]
        if absent:
            raise ValueError(
                f"--support-mix: {train_file} has no {' or '.join(absent)} column "
                "(write it with scripts/make_e2_targets.py support)"
            )
    training_args = training_arguments(args, world_size)  # starts torch.distributed under torchrun
    set_seed(args.seed)
    if model is None:
        model, loaded_processor = load_base(args.precision)
        processor = processor or loaded_processor
    if processor is None:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    use_cache = disable_kv_cache(model)  # D31; PEFT wraps the same config objects
    answer_paths = answer_token_paths(items, processor.tokenizer) if args.support_mix else None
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
            "train_jsonl_sha256": sha256(Path(args.data) / args.train_file),
            "support_answer_paths": answer_paths,
            "git_commit": git_commit(),
            "versions": {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "peft": peft.__version__,
            },
            "start_unix": START_UNIX,
        }
        name = TRAIN_ARGS if not args.resume else f"train_args.resume-{int(START_UNIX)}.json"
        (args.out / name).write_text(json.dumps(record, indent=2) + "\n")

    deadline = math.inf
    if args.time_budget_min is not None:
        deadline = START_UNIX + 60 * args.time_budget_min
    # LoRA: an early stop also writes checkpoint-<step>/, so a resubmission resumes from it.
    time_budget = TimeBudgetCallback(
        deadline_unix=deadline,
        margin_s=SAVE_MARGIN_S,
        save_on_stop=args.mode == "lora",
        stop_file=args.stop_file,
    )
    time_budget.install_signal()
    callbacks = [time_budget, JsonlLogCallback(log_path)]
    if args.mode == "full":
        # Before the first step, on every process, after FSDP2 has sharded the model.
        callbacks.insert(0, RotaryBufferCheck())
    trainer = AnswerOnlyTrainer(
        model=model,
        args=training_args,
        train_dataset=TrainItems(items, processor),
        data_collator=AudioCollator(processor),
        callbacks=callbacks,
        group_by_unit=args.group_by_unit,
        consistency_beta=args.consistency_beta,
        neutral_gamma=args.neutral_gamma,
        consistency_faithful=args.consistency_faithful,
        consistency_degraded=args.consistency_degraded,
        consistency_same_answer=args.consistency_same_answer,
        support_mix=args.support_mix,
        support_answer_paths=answer_paths,
    )
    if args.mode == "full":
        # Appended after the stopping callbacks, so it sees their decision at the same step.
        save = functools.partial(save_full_model, trainer, use_cache=use_cache)
        trainer.add_callback(
            FullCheckpointCallback(
                args.out, args.save_steps, args.keep_checkpoints, save, budget=time_budget
            )
        )
    # An explicit folder: True would make the Trainer take the newest checkpoint-*, complete or not.
    trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    stopped_early = trainer.state.global_step < trainer.state.max_steps
    stopped_by = time_budget.stopped_by if stopped_early else None
    save_final(trainer, args.mode, final_dir, use_cache)
    if trainer.is_world_process_zero():
        state = {
            "step": trainer.state.global_step,
            "max_steps": trainer.state.max_steps,
            "stopped_early": stopped_early,
            "stopped_by": stopped_by,
        }
        (final_dir / TRAIN_END).write_text(json.dumps(state, indent=2) + "\n")
        end = {
            "event": "end",
            "step": trainer.state.global_step,
            "max_steps": trainer.state.max_steps,
            "stopped_early": stopped_early,
            "stopped_by": stopped_by,
            "time": time.time(),
        }
        with open(log_path, "a") as handle:
            handle.write(json.dumps(end) + "\n")


if __name__ == "__main__":
    main()
