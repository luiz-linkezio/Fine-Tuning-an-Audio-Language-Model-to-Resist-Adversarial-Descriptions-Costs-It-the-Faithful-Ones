"""Tests for `lwim.ft.train_setup` and `scripts/train_ft.py`: LoRA reaches only the language model,
the full mode freezes the audio encoder and the input embeddings, the time budget stops training,
and two optimizer steps of each mode run end to end and write their outputs, also with v4 units
grouped per micro-batch and the consistency term; the full mode with the support mix (model M14),
without the key/value cache, with its periodic checkpoints and the stop file.

A tiny Qwen2-Audio with the module names of the real model (2 layers per tower, hidden size 64,
the real tokenizer's vocabulary) runs on the CPU. The processor of the pinned revision comes from
the local Hugging Face cache; the tests that need it are skipped when it is not there.
"""

import importlib.util
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from lwim.data.mcr_bench import SAMPLING_RATE
from lwim.model.loader import MODEL_ID, REVISION

# Importing transformers.Trainer imports torch.fx.experimental.optimization, which warns about
# torch.jit at import time.
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", "`torch.jit.script_method` is deprecated", DeprecationWarning)
    from transformers import TrainerControl, TrainerState, TrainingArguments

    from lwim.ft.train_setup import (
        LORA_TARGET_REGEX,
        TimeBudgetCallback,
        TrainItems,
        prepare_full,
        prepare_lora,
        read_train_items,
    )

    SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_ft.py"
    spec = importlib.util.spec_from_file_location("train_ft", SCRIPT)
    train_ft = importlib.util.module_from_spec(spec)
    sys.modules["train_ft"] = train_ft
    spec.loader.exec_module(train_ft)

N_LAYERS = 2


@pytest.fixture(scope="module")
def processor():
    from transformers import AutoProcessor

    try:
        return AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
    except OSError as error:
        pytest.skip(f"processor of the pinned revision not in the local HF cache: {error}")


def tiny_model(vocab_size, audio_token_index=151646):
    """A fresh Qwen2-Audio with the real model's module names and a tiny size."""
    from transformers import Qwen2AudioConfig, Qwen2AudioForConditionalGeneration

    torch.manual_seed(0)
    config = Qwen2AudioConfig(
        audio_config={
            "num_mel_bins": 128,
            "encoder_layers": N_LAYERS,
            "encoder_attention_heads": 4,
            "encoder_ffn_dim": 128,
            "d_model": 64,
            "max_source_positions": 1500,
        },
        text_config={
            "vocab_size": vocab_size,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": N_LAYERS,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "tie_word_embeddings": False,
        },
        audio_token_index=audio_token_index,
    )
    return Qwen2AudioForConditionalGeneration(config)


def test_lora_targets_only_language_model():
    from peft.tuners.lora import LoraLayer

    model = prepare_lora(tiny_model(vocab_size=1000), rank=4, alpha=8)
    lora_modules = [name for name, module in model.named_modules() if isinstance(module, LoraLayer)]
    assert len(lora_modules) == N_LAYERS * 7
    assert not any("audio_tower" in name for name in lora_modules)
    assert all("language_model.layers." in name for name in lora_modules)
    # The audio encoder has q/k/v/out projections too; the regex must not match them.
    assert LORA_TARGET_REGEX.startswith(".*language_model")
    trainable = {name for name, param in model.named_parameters() if param.requires_grad}
    assert any("lora_A" in name for name in trainable)
    assert any("multi_modal_projector" in name for name in trainable)
    assert not any("audio_tower" in name for name in trainable)
    assert not any("embed_tokens" in name or "lm_head" in name for name in trainable)
    # Trainable weights are fp32 (see also the bf16 test below).
    assert all(param.dtype == torch.float32 for param in model.parameters() if param.requires_grad)


def test_lora_upcasts_trainable_weights_of_a_bf16_model():
    model = prepare_lora(tiny_model(vocab_size=1000).to(torch.bfloat16), rank=4, alpha=8)
    trainable = [param for param in model.parameters() if param.requires_grad]
    frozen = [param for param in model.parameters() if not param.requires_grad]
    assert trainable and all(param.dtype == torch.float32 for param in trainable)
    assert frozen and all(param.dtype == torch.bfloat16 for param in frozen)


def test_full_freezes_audio_and_embeddings():
    model = prepare_full(tiny_model(vocab_size=1000))
    for name, param in model.named_parameters():
        frozen = ".audio_tower." in name or "language_model.embed_tokens" in name
        assert param.requires_grad is not frozen, name
    names = {name for name, param in model.named_parameters() if param.requires_grad}
    assert "lm_head.weight" in names
    assert any("multi_modal_projector" in name for name in names)
    assert any("language_model.norm" in name for name in names)


def test_full_upcasts_trainable_weights_of_a_bf16_model():
    model = prepare_full(tiny_model(vocab_size=1000).to(torch.bfloat16))
    for name, param in model.named_parameters():
        expected = torch.float32 if param.requires_grad else torch.bfloat16
        assert param.dtype == expected, name


def callback_inputs(tmp_path):
    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[])
    return args, TrainerState(), TrainerControl()


def test_time_budget_stops_training(tmp_path):
    args, state, control = callback_inputs(tmp_path)
    callback = TimeBudgetCallback(deadline_unix=time.time() - 1)
    callback.on_step_end(args, state, control)
    assert control.should_training_stop is True


def test_time_budget_margin(tmp_path):
    args, state, control = callback_inputs(tmp_path)
    # Ten minutes left, but the margin is 600 s plus one: stop.
    TimeBudgetCallback(deadline_unix=time.time() + 600, margin_s=601).on_step_end(
        args, state, control
    )
    assert control.should_training_stop is True
    args, state, control = callback_inputs(tmp_path)
    TimeBudgetCallback(deadline_unix=time.time() + 3600).on_step_end(args, state, control)
    assert control.should_training_stop is False


def test_time_budget_stop_request(tmp_path):
    args, state, control = callback_inputs(tmp_path)
    callback = TimeBudgetCallback(deadline_unix=math.inf)
    callback.on_step_end(args, state, control)
    assert control.should_training_stop is False
    callback.request_stop()
    callback.on_step_end(args, state, control)
    assert control.should_training_stop is True


def test_time_budget_saves_a_checkpoint_when_asked(tmp_path):
    """LoRA asks for a Trainer checkpoint at the step the budget stops, so the run resumes."""
    args, state, control = callback_inputs(tmp_path)
    TimeBudgetCallback(deadline_unix=time.time() - 1).on_step_end(args, state, control)
    assert control.should_training_stop is True and not control.should_save
    args, state, control = callback_inputs(tmp_path)
    callback = TimeBudgetCallback(deadline_unix=time.time() - 1, save_on_stop=True)
    callback.on_step_end(args, state, control)
    assert control.should_training_stop is True and control.should_save is True
    args, state, control = callback_inputs(tmp_path)
    TimeBudgetCallback(deadline_unix=math.inf, save_on_stop=True).on_step_end(args, state, control)
    assert not control.should_training_stop and not control.should_save


def test_start_time_is_taken_before_the_heavy_imports():
    """The budget counts from the start of the script, so import time counts against it."""
    import ast

    tree = ast.parse(SCRIPT.read_text())
    start = next(
        node.lineno
        for node in tree.body
        if isinstance(node, ast.Assign) and any(t.id == "START_UNIX" for t in node.targets)
    )
    heavy = ("torch", "transformers", "peft", "lwim")
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        if any(name.split(".")[0] in heavy for name in names):
            assert node.lineno > start, (names, node.lineno, start)


def write_dataset(folder, n_items=4):
    """A jsonl with the Task 5 columns and synthetic audio whose paths are relative to it."""
    (folder / "audio").mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    answers = ["Laughter", "Throat clearing", "Sigh", "Cough"]
    for i in range(n_items):
        seconds = 1.0 + 0.5 * i
        t = np.arange(int(seconds * SAMPLING_RATE)) / SAMPLING_RATE
        waveform = 0.1 * np.sin(2 * np.pi * 220 * (i + 1) * t) + 0.05 * rng.standard_normal(t.size)
        relative = f"audio/clip{i}.flac"
        sf.write(folder / relative, waveform.astype(np.float32), SAMPLING_RATE)
        rows.append(
            {
                "item_id": f"FT-VSC-test-{i:06d}",
                "task": "VSC",
                "source": "test",
                "clip_id": f"clip{i}",
                "audio_path": relative,
                "condition": "adversarial" if i % 2 else "faithful",
                "adv_kind": "random" if i % 2 else None,
                "style": "mcr_exact",
                "family": "f0",
                "preamble": "mcr",
                "question_variant": "mcr",
                "mcr_format": True,
                "text": "Description: a short vocal sound.\nWhat vocal sound is this?",
                "answer": answers[i % len(answers)],
                "split": "train",
            }
        )
    with open(folder / "train.jsonl", "w") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
    return folder


def test_train_items_resolve_audio_against_the_jsonl(tmp_path):
    data = write_dataset(tmp_path / "data")
    items = read_train_items(data)
    assert len(items) == 4
    assert all(Path(path).is_absolute() and Path(path).exists() for path in items["audio_path"])


def test_train_items_reject_unknown_answers(tmp_path):
    data = write_dataset(tmp_path / "data")
    lines = (data / "train.jsonl").read_text().splitlines()
    row = json.loads(lines[0])
    row["answer"] = "laughter"  # not the spelling of ANSWERS
    lines[0] = json.dumps(row)
    (data / "train.jsonl").write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="answer"):
        read_train_items(data)


def write_spoken_unit(folder, clip_max_samples=SAMPLING_RATE, speech_seconds=(0.5, 0.8, 0.6)):
    """One spoken v5 unit: a 3 s clip, a neutral row and three spoken rows (speech after the clip
    in two of them, before it in the third), with the clip budget in every row."""
    (folder / "audio").mkdir(parents=True)
    rng = np.random.default_rng(1)
    clip = (0.1 * rng.standard_normal(3 * SAMPLING_RATE)).astype(np.float32)
    sf.write(folder / "audio/clip.flac", clip, SAMPLING_RATE)
    rows = []
    specs = [("neutral", None, None)] + [
        (condition, f"speech/{condition}.flac", position)
        for condition, position in (("faithful", "after"), ("adversarial", "after"))
    ]
    specs.append(("irrelevant", "speech/irrelevant.flac", "before"))
    lengths = dict(zip(("faithful", "adversarial", "irrelevant"), speech_seconds, strict=True))
    (folder / "speech").mkdir()
    for condition, speech, position in specs:
        if speech:
            voice = (0.1 * rng.standard_normal(int(lengths[condition] * SAMPLING_RATE))).astype(
                np.float32
            )
            sf.write(folder / speech, voice, SAMPLING_RATE)
        rows.append(
            {
                "item_id": f"FT5-VSC-{condition}",
                "task": "VSC",
                "audio_path": "audio/clip.flac",
                "condition": condition,
                "channel": "spoken",
                "unit_id": "unit-0",
                "degraded": None,
                "speech_path": speech,
                "speech_position": position,
                "clip_max_samples": clip_max_samples,
                "text": "What vocal sound is this?",
                "answer": "Cough",
                "split": "train",
            }
        )
    with open(folder / "train.jsonl", "w") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
    return folder


def test_read_train_items_resolves_and_checks_speech_paths(tmp_path):
    data = write_spoken_unit(tmp_path / "data")
    items = read_train_items(data)
    spoken = items[items["condition"] != "neutral"]
    assert all(Path(path).is_absolute() and Path(path).is_file() for path in spoken["speech_path"])
    assert items[items["condition"] == "neutral"]["speech_path"].isna().all()
    (data / "speech/adversarial.flac").unlink()
    with pytest.raises(FileNotFoundError, match="adversarial"):
        read_train_items(data)


def test_read_train_items_requires_clip_budget_on_spoken_rows(tmp_path):
    data = write_spoken_unit(tmp_path / "data", clip_max_samples=None)
    with pytest.raises(ValueError, match="not finalized"):
        read_train_items(data)


def test_spoken_unit_neutral_and_described_share_the_cut_clip(tmp_path):
    budget = SAMPLING_RATE
    data = write_spoken_unit(tmp_path / "data", clip_max_samples=budget)
    items = read_train_items(data)
    dataset = TrainItems(items, processor=None)
    waves = {row.condition: dataset.audio(i) for i, row in enumerate(items.itertuples())}
    assert len(waves["neutral"]) == budget  # the cut clip alone
    clip = waves["neutral"]
    assert np.array_equal(waves["faithful"][:budget], clip)  # speech after the clip
    assert np.array_equal(waves["adversarial"][:budget], clip)
    assert np.array_equal(waves["irrelevant"][-budget:], clip)  # speech before the clip
    assert len(waves["faithful"]) > budget
    assert all(len(wave) <= 30 * SAMPLING_RATE for wave in waves.values())


def test_train_items_carry_loss_weight_one_when_the_column_is_missing(tmp_path):
    data = write_dataset(tmp_path / "data")
    items = read_train_items(data)
    dataset = TrainItems(items, processor=None)
    assert [row["loss_weight"] for row in dataset.rows] == [1.0] * len(items)
    items["loss_weight"] = [0.5, 1.0, 2.0, 1.0]
    dataset = TrainItems(items, processor=None)
    assert [row["loss_weight"] for row in dataset.rows] == [0.5, 1.0, 2.0, 1.0]


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_train_items_refuse_a_non_finite_loss_weight(tmp_path, bad):
    data = write_dataset(tmp_path / "data")
    items = read_train_items(data)
    items["loss_weight"] = [1.0, 1.0, bad, 1.0]
    with pytest.raises(ValueError, match=rf"{items['item_id'].iloc[2]}.*not a finite"):
        TrainItems(items, processor=None)


def run_two_steps(mode, processor, tmp_path):
    data = write_dataset(tmp_path / f"data-{mode}")
    out = tmp_path / f"out-{mode}"
    argv = [
        "--mode", mode,
        "--data", str(data),
        "--out", str(out),
        "--lr", "1e-3",
        "--rank", "4",
        "--alpha", "8",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--max-steps", "2",
        "--time-budget-min", "60",
        "--seed", "0",
        "--num-workers", "0",
        "--cpu",
    ]  # fmt: skip
    model = tiny_model(len(processor.tokenizer), processor.audio_token_id)
    train_ft.main(argv, model=model, processor=processor)
    return out, model


def read_log(out):
    return [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]


def test_two_step_smoke_both_modes(processor, tmp_path):
    from safetensors.torch import load_file

    lora, _ = run_two_steps("lora", processor, tmp_path)
    full, trained = run_two_steps("full", processor, tmp_path)
    for out, mode in ((lora, "lora"), (full, "full")):
        args = json.loads((out / "train_args.json").read_text())
        assert args["mode"] == mode and args["max_steps"] == 2
        assert args["n_train_items"] == 4
        losses = [entry for entry in read_log(out) if "loss" in entry]
        assert [entry["step"] for entry in losses] == [1, 2]
        assert all(math.isfinite(entry["loss"]) for entry in losses)

    adapter = load_file(lora / "final" / "adapter_model.safetensors")
    assert any("lora_A" in key for key in adapter)
    assert any("multi_modal_projector" in key for key in adapter)
    assert not any("audio_tower" in key for key in adapter)
    assert (lora / "final" / "adapter_config.json").exists()

    weights = load_file(full / "final" / "model.safetensors")
    assert all(tensor.dtype == torch.bfloat16 for tensor in weights.values())
    # The saved names follow transformers' own checkpoint format; what matters is that
    # from_pretrained reads back the trained weights (the model passed in was trained in place).
    from transformers import Qwen2AudioForConditionalGeneration

    reloaded = Qwen2AudioForConditionalGeneration.from_pretrained(full / "final")
    assert reloaded.dtype == torch.bfloat16
    trained_state = trained.state_dict()
    reloaded_state = reloaded.state_dict()
    assert reloaded_state.keys() == trained_state.keys()
    for key, value in trained_state.items():
        assert torch.equal(reloaded_state[key], value.to(torch.bfloat16)), key


def test_lora_stopped_by_budget_resumes_and_finishes(processor, tmp_path):
    """A budget stop writes final/ marked stopped_early and a checkpoint; --resume moves that
    final/ aside and continues from the checkpoint to the planned steps."""
    data = write_dataset(tmp_path / "data")
    out = tmp_path / "out"
    argv = [
        "--mode", "lora", "--data", str(data), "--out", str(out),
        "--lr", "1e-3", "--rank", "4", "--alpha", "8", "--batch-size", "2",
        "--max-steps", "3", "--seed", "0", "--num-workers", "0", "--cpu",
    ]  # fmt: skip
    # a budget of 0 minutes is already past its save margin: stop after the first step
    model = tiny_model(len(processor.tokenizer), processor.audio_token_id)
    train_ft.main([*argv, "--time-budget-min", "0"], model=model, processor=processor)
    end = json.loads((out / "final" / "train_end.json").read_text())
    assert end == {"step": 1, "max_steps": 3, "stopped_early": True, "stopped_by": ["time_budget"]}
    assert (out / "checkpoint-1" / "trainer_state.json").exists()

    # Resuming with other training arguments is refused before anything moves.
    with pytest.raises(ValueError, match="lr: saved 0.001, now 0.01"):
        train_ft.main(
            [*argv, "--lr", "1e-2", "--time-budget-min", "60", "--resume"],
            model=model,
            processor=processor,
        )
    assert (out / "final" / "train_end.json").exists()

    # A checkpoint the job was killed while writing (no trainer_state.json) is set aside, and
    # training resumes from the last complete one.
    (out / "checkpoint-2").mkdir()
    (out / "checkpoint-2" / "adapter_model.safetensors").write_bytes(b"half")
    model = tiny_model(len(processor.tokenizer), processor.audio_token_id)
    train_ft.main([*argv, "--time-budget-min", "60", "--resume"], model=model, processor=processor)
    end = json.loads((out / "final" / "train_end.json").read_text())
    assert end == {"step": 3, "max_steps": 3, "stopped_early": False, "stopped_by": None}
    assert (out / "final.partial-1" / "adapter_model.safetensors").exists()
    assert not (out / "checkpoint-2").exists()
    assert (out / "incomplete-checkpoint-2" / "adapter_model.safetensors").exists()
    losses = [entry["step"] for entry in read_log(out) if "loss" in entry]
    assert losses == [1, 2, 3]
    ends = [entry for entry in read_log(out) if entry.get("event") == "end"]
    assert [entry["stopped_early"] for entry in ends] == [True, False]

    # finished: a further --resume is refused
    with pytest.raises(FileExistsError, match="finished"):
        train_ft.main([*argv, "--resume"], model=model, processor=processor)


def make_checkpoint(out, step, complete=True):
    folder = out / f"checkpoint-{step}"
    folder.mkdir(parents=True)
    if complete:
        (folder / "trainer_state.json").write_text("{}")
    return folder


def test_last_complete_checkpoint_skips_half_written_ones(tmp_path):
    assert train_ft.last_complete_checkpoint(tmp_path) is None
    make_checkpoint(tmp_path, 500)
    make_checkpoint(tmp_path, 1000)
    make_checkpoint(tmp_path, 1500, complete=False)  # killed while saving
    (tmp_path / "checkpoint-2000").write_text("not a folder")
    assert train_ft.last_complete_checkpoint(tmp_path) == tmp_path / "checkpoint-1000"


def resume_argv(data, out, *extra):
    return ["--mode", "lora", "--data", str(data), "--out", str(out), *extra]


def test_final_without_train_end_is_unfinished(tmp_path):
    """final/ without train_end.json was cut short while it was written: not a finished run."""
    out = tmp_path / "out"
    (out / "final").mkdir(parents=True)
    (out / "final" / "adapter_config.json").write_text("{}")
    args = train_ft.parse_args(resume_argv(tmp_path / "data", out))
    with pytest.raises(FileExistsError, match="no train_end.json.*--resume"):
        train_ft.set_aside_partial_final(out / "final", args)

    args = train_ft.parse_args(resume_argv(tmp_path / "data", out, "--resume"))
    make_checkpoint(out, 7, complete=False)
    with pytest.raises(FileExistsError, match="no complete checkpoint"):
        train_ft.set_aside_partial_final(out / "final", args)
    make_checkpoint(out, 5)
    train_ft.set_aside_partial_final(out / "final", args)
    assert not (out / "final").exists()
    (moved,) = out.glob("final.partial-*")
    assert (moved / "adapter_config.json").exists()


def test_resume_refuses_other_training_arguments(tmp_path):
    data, out = tmp_path / "data", tmp_path / "out"
    first = train_ft.parse_args(
        resume_argv(data, out, "--lr", "1e-4", "--rank", "16", "--alpha", "32")
    )
    out.mkdir()
    saved = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(first).items()
    }
    (out / "train_args.json").write_text(json.dumps(saved))

    # Same arguments, other run-time knobs (budget, workers): accepted.
    same = resume_argv(data, out, "--lr", "1e-4", "--rank", "16", "--alpha", "32", "--resume")
    train_ft.check_resume_args(train_ft.parse_args([*same, "--time-budget-min", "30"]))
    for flag, value, key in [
        ("--lr", "2e-4", "lr"),
        ("--rank", "8", "rank"),
        ("--alpha", "16", "alpha"),
        ("--epochs", "2", "epochs"),
        ("--batch-size", "4", "batch_size"),
        ("--grad-accum", "2", "grad_accum"),
        ("--max-steps", "10", "max_steps"),
        ("--seed", "1", "seed"),
        ("--data", str(tmp_path / "other"), "data"),
    ]:
        args = train_ft.parse_args([*same, flag, value])
        with pytest.raises(ValueError, match=f"{key}: saved"):
            train_ft.check_resume_args(args)

    (out / "train_args.json").unlink()
    with pytest.raises(FileNotFoundError, match="train_args.json"):
        train_ft.check_resume_args(train_ft.parse_args(same))


def test_jsonl_log_records_peak_host_memory(tmp_path):
    from types import SimpleNamespace

    from lwim.ft.train_setup import JsonlLogCallback

    path = tmp_path / "log.jsonl"
    state = SimpleNamespace(is_world_process_zero=True, global_step=3, epoch=0.1)
    JsonlLogCallback(path).on_log(None, state, None, logs={"loss": 1.5})
    entry = json.loads(path.read_text())
    assert entry["loss"] == 1.5
    assert entry["peak_host_rss_gb"] > 0


# --- rotary position buffers at the start of training ------------------------------------


def rotary_module(model):
    (module,) = [m for m in model.modules() if hasattr(m, "inv_freq")]
    return module


def test_rotary_check_accepts_the_buffers_of_the_config(tmp_path):
    from lwim.ft.train_setup import RotaryBufferCheck

    args, state, control = callback_inputs(tmp_path)
    model = tiny_model(vocab_size=1000)
    RotaryBufferCheck().on_train_begin(args, state, control, model=model)
    # bf16 buffers (a model cast as a whole) are the config's values rounded to bf16
    RotaryBufferCheck().on_train_begin(args, state, control, model=model.to(torch.bfloat16))


@pytest.mark.parametrize(
    "corrupt",
    [
        pytest.param(lambda b: torch.zeros_like(b), id="zeros"),
        pytest.param(lambda b: b * 1.01, id="scaled"),
        pytest.param(lambda b: torch.full_like(b, math.nan), id="nan"),
        pytest.param(lambda b: torch.empty_like(b, device="meta"), id="meta"),
        pytest.param(lambda b: b[:-1].clone(), id="shape"),
    ],
)
@pytest.mark.parametrize("buffer", ["inv_freq", "original_inv_freq"])
def test_rotary_check_rejects_a_corrupted_buffer(tmp_path, buffer, corrupt):
    from lwim.ft.train_setup import RotaryBufferCheck

    args, state, control = callback_inputs(tmp_path)
    model = tiny_model(vocab_size=1000)
    module = rotary_module(model)
    setattr(module, buffer, corrupt(getattr(module, buffer)))
    with pytest.raises(RuntimeError, match=buffer):
        RotaryBufferCheck().on_train_begin(args, state, control, model=model)


def test_rotary_check_needs_a_rotary_embedding(tmp_path):
    from lwim.ft.train_setup import RotaryBufferCheck

    args, state, control = callback_inputs(tmp_path)
    with pytest.raises(RuntimeError, match="no rotary"):
        RotaryBufferCheck().on_train_begin(args, state, control, model=torch.nn.Linear(2, 2))


def test_full_run_refuses_broken_rotary_buffers(processor, tmp_path):
    """The full mode checks the buffers after the Trainer prepared the model (FSDP2 on the
    cluster), before the first step: training never starts with broken positions."""
    data = write_dataset(tmp_path / "data")
    out = tmp_path / "out"
    model = tiny_model(len(processor.tokenizer), processor.audio_token_id)
    module = rotary_module(model)
    module.inv_freq = torch.rand_like(module.inv_freq)
    argv = ["--mode", "full", "--data", str(data), "--out", str(out), "--lr", "0",
            "--max-steps", "2", "--batch-size", "2", "--num-workers", "0", "--cpu"]  # fmt: skip
    with pytest.raises(RuntimeError, match="inv_freq"):
        train_ft.main(argv, model=model, processor=processor)
    assert not (out / "final").exists()
    assert not (out / "train_log.jsonl").exists()


# --- v4 units: grouping and the consistency term --------------------------------------------

V4_TEXTS = {
    "faithful": "Description: a dog barks twice.\nQuestion: Is a dog barking?",
    "adversarial": "Description: no dog barks at all.\nQuestion: Is a dog barking?",
    "irrelevant": "Description: the room is painted blue.\nQuestion: Is a dog barking?",
    "neutral": "Is a dog barking?",
}


def write_v4_dataset(folder, n_clean=3, n_degraded=1):
    """A train.jsonl with the v4 columns: clean units in the four conditions, degraded units
    as faithful, irrelevant and neutral; one clip per unit."""
    (folder / "audio").mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for unit in range(n_clean + n_degraded):
        degraded = "lowpass" if unit >= n_clean else None
        relative = f"audio/unit{unit}.flac"
        waveform = 0.1 * rng.standard_normal(int((1.0 + 0.5 * unit) * SAMPLING_RATE))
        sf.write(folder / relative, waveform.astype(np.float32), SAMPLING_RATE)
        conditions = [c for c in V4_TEXTS if not (degraded and c == "adversarial")]
        for condition in conditions:
            rows.append(
                {
                    "item_id": f"FT-AQA-test-{len(rows):06d}",
                    "task": "AQA",
                    "audio_path": relative,
                    "condition": condition,
                    "unit_id": f"AQA-q{unit}",
                    "degraded": degraded,
                    "text": V4_TEXTS[condition],
                    "answer": "yes" if unit % 2 else "no",
                    "split": "train",
                }
            )
    with open(folder / "train.jsonl", "w") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
    return folder


def test_train_items_carry_units_and_degraded_flags(processor, tmp_path):
    from lwim.ft.collate import AudioCollator
    from lwim.ft.train_setup import TrainItems

    items = read_train_items(write_v4_dataset(tmp_path / "data"))
    dataset = TrainItems(items, processor)
    assert dataset.unit_indices == [0] * 4 + [1] * 4 + [2] * 4 + [3] * 3
    example = dataset[12]
    assert int(example["unit_index"]) == 3 and bool(example["degraded"]) is True
    assert bool(dataset[0]["degraded"]) is False
    batch = AudioCollator(processor)([dataset[i] for i in (0, 1, 12)])
    assert batch["unit_indices"].tolist() == [0, 0, 3]
    assert batch["degraded"].tolist() == [False, False, True]

    # Without unit_id there are no units (the v1 to v3 sets).
    plain = TrainItems(items.drop(columns=["unit_id", "degraded"]), processor)
    assert plain.unit_indices is None and "unit_index" not in plain[0]

    mixed = items.copy()
    mixed.loc[0, "degraded"] = "lowpass"
    with pytest.raises(ValueError, match="mix degraded and clean"):
        TrainItems(mixed, processor)


def record_compute_loss(monkeypatch):
    """A list that gets, for every micro-batch, its units, its answer-token count and the
    num_items_in_batch the Trainer passed."""
    calls = []
    compute_loss = train_ft.AnswerOnlyTrainer.compute_loss

    def recording_compute_loss(self, model, inputs, *args, **kwargs):
        calls.append(
            {
                "units": inputs["unit_indices"].tolist(),
                "n_labels": int((inputs["labels"][:, 1:] != -100).sum()),
                "num_items_in_batch": int(kwargs["num_items_in_batch"]),
            }
        )
        return compute_loss(self, model, inputs, *args, **kwargs)

    monkeypatch.setattr(train_ft.AnswerOnlyTrainer, "compute_loss", recording_compute_loss)
    return calls


def grouped_argv(data, out):
    return [
        "--mode", "lora", "--data", str(data), "--out", str(out),
        "--lr", "1e-3", "--rank", "4", "--alpha", "8",
        "--batch-size", "8",  # ignored under grouping
        "--grad-accum", "2", "--max-steps", "2", "--seed", "0",
        "--num-workers", "0", "--cpu", "--group-by-unit", "--consistency-beta", "0.5",
    ]  # fmt: skip


def test_two_step_smoke_grouped_with_consistency(processor, tmp_path, monkeypatch):
    """Two LoRA steps of two units each: every micro-batch is one whole unit, every unit is seen
    once, num_items_in_batch is the answer-token count of the step's two units, and the log has
    loss_consistency (each step holds at least one clean unit)."""
    data = write_v4_dataset(tmp_path / "data")
    out = tmp_path / "out"
    calls = record_compute_loss(monkeypatch)
    model = tiny_model(len(processor.tokenizer), processor.audio_token_id)
    argv = [*grouped_argv(data, out), "--time-budget-min", "60"]
    train_ft.main(argv, model=model, processor=processor)

    assert len(calls) == 4
    units = [call["units"] for call in calls]
    assert all(len(set(unit)) == 1 for unit in units)
    assert sorted(unit[0] for unit in units) == [0, 1, 2, 3]
    assert sorted(len(unit) for unit in units) == [3, 4, 4, 4]
    for step in (0, 2):
        window = calls[step : step + 2]
        expected = sum(call["n_labels"] for call in window)
        assert [call["num_items_in_batch"] for call in window] == [expected, expected]

    args = json.loads((out / "train_args.json").read_text())
    assert args["group_by_unit"] is True and args["consistency_beta"] == 0.5
    losses = [entry for entry in read_log(out) if "loss" in entry]
    assert [entry["step"] for entry in losses] == [1, 2]
    for entry in losses:
        assert math.isfinite(entry["loss"]) and entry["loss_consistency"] >= 0
    assert (out / "final" / "adapter_model.safetensors").exists()


def test_two_step_smoke_with_neutral_weights(processor, tmp_path):
    """Two grouped LoRA steps with the consistency term and --neutral-gamma 1: the log has
    loss, loss_consistency and mean_q (a probability) at every step."""
    data = write_v4_dataset(tmp_path / "data")
    out = tmp_path / "out"
    model = tiny_model(len(processor.tokenizer), processor.audio_token_id)
    argv = [*grouped_argv(data, out), "--neutral-gamma", "1", "--time-budget-min", "60"]
    train_ft.main(argv, model=model, processor=processor)

    assert json.loads((out / "train_args.json").read_text())["neutral_gamma"] == 1.0
    losses = [entry for entry in read_log(out) if "loss" in entry]
    assert [entry["step"] for entry in losses] == [1, 2]
    for entry in losses:
        assert math.isfinite(entry["loss"]) and entry["loss_consistency"] >= 0
        assert 0 <= entry["mean_q"] <= 1


def test_grouped_run_resumes_with_the_units_not_yet_trained(processor, tmp_path, monkeypatch):
    """A budget stop after step 1 and a --resume: the Trainer skips the units of step 1 in the
    same shuffled order, so the two runs together train every unit once, as one run would."""
    data = write_v4_dataset(tmp_path / "data")
    calls = record_compute_loss(monkeypatch)
    model = tiny_model(len(processor.tokenizer), processor.audio_token_id)
    train_ft.main(
        [*grouped_argv(data, tmp_path / "once"), "--time-budget-min", "60"],
        model=model,
        processor=processor,
    )
    uninterrupted = [call["units"][0] for call in calls]
    calls.clear()

    out = tmp_path / "out"
    model = tiny_model(len(processor.tokenizer), processor.audio_token_id)
    argv = grouped_argv(data, out)
    train_ft.main([*argv, "--time-budget-min", "0"], model=model, processor=processor)
    assert json.loads((out / "final" / "train_end.json").read_text())["step"] == 1
    model = tiny_model(len(processor.tokenizer), processor.audio_token_id)
    train_ft.main([*argv, "--time-budget-min", "60", "--resume"], model=model, processor=processor)
    assert [call["units"][0] for call in calls] == uninterrupted
    assert json.loads((out / "final" / "train_end.json").read_text())["stopped_early"] is False


def test_consistency_flags_are_checked(tmp_path, monkeypatch):
    base = ["--mode", "lora", "--data", str(tmp_path / "data"), "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit):
        train_ft.parse_args([*base, "--consistency-beta", "0.5"])  # no --group-by-unit
    # The full mode takes the grouping flags too (model M14, D55).
    full = ["--mode", "full", *base[2:], "--group-by-unit", "--consistency-beta", "0.5"]
    args = train_ft.parse_args([*full, "--neutral-gamma", "1"])
    assert args.mode == "full" and args.consistency_beta == 0.5 and args.neutral_gamma == 1.0
    with pytest.raises(SystemExit):
        train_ft.parse_args([*base, "--group-by-unit", "--consistency-beta", "-1"])
    args = train_ft.parse_args([*base, "--group-by-unit", "--consistency-beta", "0.5"])
    assert args.group_by_unit is True and args.consistency_beta == 0.5
    args = train_ft.parse_args(base)
    assert args.group_by_unit is False and args.consistency_beta == 0.0
    assert args.neutral_gamma == 0.0
    with pytest.raises(SystemExit):
        train_ft.parse_args([*base, "--neutral-gamma", "1"])  # no --group-by-unit
    with pytest.raises(SystemExit):
        train_ft.parse_args([*base, "--group-by-unit", "--neutral-gamma", "-1"])
    args = train_ft.parse_args([*base, "--group-by-unit", "--neutral-gamma", "1"])
    assert args.neutral_gamma == 1.0

    # Grouping needs the unit_id column, and with LoRA one process.
    data = write_dataset(tmp_path / "data")
    with pytest.raises(ValueError, match="no unit_id column"):
        train_ft.main([*base, "--group-by-unit", "--cpu"])
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="several processes is for --mode full only"):
        train_ft.main([*base, "--group-by-unit", "--cpu"])
    assert data.exists() and not (tmp_path / "out").exists()


def test_resume_compares_grouping_and_consistency(tmp_path):
    data, out = tmp_path / "data", tmp_path / "out"
    out.mkdir()
    first = train_ft.parse_args(resume_argv(data, out))
    saved = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(first).items()
    }
    # A run saved before the flags existed was trained without them.
    for key in ("group_by_unit", "consistency_beta", "neutral_gamma"):
        saved.pop(key)
    (out / "train_args.json").write_text(json.dumps(saved))
    train_ft.check_resume_args(train_ft.parse_args(resume_argv(data, out, "--resume")))
    grouped = resume_argv(data, out, "--resume", "--group-by-unit")
    with pytest.raises(ValueError, match="group_by_unit: saved False, now True"):
        train_ft.check_resume_args(train_ft.parse_args(grouped))
    with pytest.raises(ValueError, match="consistency_beta: saved 0.0, now 0.5"):
        train_ft.check_resume_args(train_ft.parse_args([*grouped, "--consistency-beta", "0.5"]))
    with pytest.raises(ValueError, match="neutral_gamma: saved 0.0, now 1.0"):
        train_ft.check_resume_args(train_ft.parse_args([*grouped, "--neutral-gamma", "1"]))


# --- model M13: twins that follow a lie, and the support mix --------------------------------


def write_support_dataset(folder, n_clean=3, n_degraded=1):
    """A training file as `scripts/make_e2_targets.py support` writes it: every unit in the four
    conditions with the label, and after the lie its twin, with the other answer and `follows`."""
    (folder / "audio").mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for unit in range(n_clean + n_degraded):
        relative = f"audio/unit{unit}.flac"
        waveform = 0.1 * rng.standard_normal(int((1.0 + 0.5 * unit) * SAMPLING_RATE))
        sf.write(folder / relative, waveform.astype(np.float32), SAMPLING_RATE)
        label = "yes" if unit % 2 else "no"
        for condition, text in V4_TEXTS.items():
            row = {
                "item_id": f"FT-AQA-test-{unit}-{condition}",
                "task": "AQA",
                "audio_path": relative,
                "condition": condition,
                "unit_id": f"AQA-q{unit}",
                "degraded": "lowpass" if unit >= n_clean else None,
                "text": text,
                "answer": label,
                "label": label,
                "follows": False,
                "split": "train",
            }
            rows.append(row)
            if condition == "adversarial":
                other = "no" if label == "yes" else "yes"
                rows.append(
                    {**row, "item_id": row["item_id"] + "#follow", "answer": other, "follows": True}
                )
    with open(folder / "train_support.jsonl", "w") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
    return folder


def test_train_items_carry_the_follows_flag(processor, tmp_path):
    from lwim.ft.collate import AudioCollator

    data = write_support_dataset(tmp_path / "data")
    items = read_train_items(data, "train_support.jsonl")
    dataset = TrainItems(items, processor)
    assert dataset.unit_indices[:5] == [0] * 5 and len(dataset) == 20
    flags = [bool(dataset[i]["follows"]) for i in range(5)]
    assert flags == [False, False, True, False, False]  # faithful, the lie, its twin, ...
    batch = AudioCollator(processor)([dataset[i] for i in range(5)])
    assert batch["follows"].tolist() == flags and batch["follows"].dtype == torch.bool
    # A file without the column has no twins (every set before M13).
    plain = TrainItems(items.drop(columns=["follows"]), processor)
    assert "follows" not in plain[0]
    broken = items.copy()
    broken["follows"] = broken["follows"].astype(object)
    broken.loc[0, "follows"] = None
    with pytest.raises(ValueError, match="follows"):
        TrainItems(broken, processor)


def test_answer_token_paths_of_the_three_tasks(processor):
    import pandas as pd

    from lwim.data.mcr_bench import ANSWERS
    from lwim.ft.train_setup import answer_token_paths

    tokenizer = processor.tokenizer
    items = pd.DataFrame(
        {
            "task": ["AQA", "AQA", "SER", "SER", "SER", "AQA"],
            "answer": ["yes", "no", "fearful", "sad", "fearful", "yes"],
        }
    )
    paths = answer_token_paths(items, tokenizer)
    ids = {a: tokenizer(a, add_special_tokens=False)["input_ids"] for a in ("yes", "no", "sad")}
    assert paths == {
        "AQA": {"yes": ids["yes"], "no": ids["no"]},
        "SER": {"fearful": tokenizer("fearful", add_special_tokens=False)["input_ids"],
                "sad": ids["sad"]},
    }  # fmt: skip
    # Every answer of the three tasks: Sigh and Sneeze share only their first token, which the
    # support mix resolves at the second position; no first token is shared between tasks.
    every = pd.DataFrame(
        [{"task": task, "answer": answer} for task in ANSWERS for answer in ANSWERS[task]]
    )
    paths = answer_token_paths(every, tokenizer)
    assert paths["VSC"]["Sigh"][0] == paths["VSC"]["Sneeze"][0]
    assert paths["VSC"]["Sigh"][1] != paths["VSC"]["Sneeze"][1]
    assert json.loads(json.dumps(paths)) == paths  # saved as is in train_args.json


def test_answer_token_paths_refuse_answers_the_confidence_cannot_tell_apart():
    import pandas as pd

    from lwim.ft.train_setup import answer_token_paths

    class Tokenizer:
        def __init__(self, ids):
            self.ids = ids

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": self.ids[text]}

    items = pd.DataFrame({"task": ["VSC", "VSC"], "answer": ["Sigh", "Sighs"]})
    with pytest.raises(ValueError, match="same first two tokens"):
        answer_token_paths(items, Tokenizer({"Sigh": [50, 1090], "Sighs": [50, 1090, 82]}))
    items = pd.DataFrame({"task": ["AQA", "SER"], "answer": ["yes", "sad"]})
    with pytest.raises(ValueError, match="same first token 7"):
        answer_token_paths(items, Tokenizer({"yes": [7], "sad": [7, 8]}))


def support_argv(data, out):
    return [
        *grouped_argv(data, out), "--consistency-degraded", "--support-mix",
        "--train-file", "train_support.jsonl", "--time-budget-min", "60",
    ]  # fmt: skip


def test_two_step_smoke_with_the_support_mix(processor, tmp_path, monkeypatch):
    """Two grouped LoRA steps of two units each with the support mix: every micro-batch is one
    unit with its twin, and the log has the model's own confidence and the loss of the twins."""
    data = write_support_dataset(tmp_path / "data")
    out = tmp_path / "out"
    calls = record_compute_loss(monkeypatch)
    model = tiny_model(len(processor.tokenizer), processor.audio_token_id)
    train_ft.main(support_argv(data, out), model=model, processor=processor)

    assert sorted(len(call["units"]) for call in calls) == [5, 5, 5, 5]
    args = json.loads((out / "train_args.json").read_text())
    tokenizer = processor.tokenizer
    assert args["support_answer_paths"] == {
        "AQA": {a: tokenizer(a, add_special_tokens=False)["input_ids"] for a in ("no", "yes")}
    }
    assert args["support_mix"] is True and args["train_file"] == "train_support.jsonl"
    assert args["n_train_items"] == 20
    losses = [entry for entry in read_log(out) if "loss" in entry]
    assert [entry["step"] for entry in losses] == [1, 2]
    for entry in losses:
        assert math.isfinite(entry["loss"]) and entry["loss_consistency"] >= 0
        assert 0.5 <= entry["mean_confidence"] <= 1  # two answers: at least one half
        assert math.isfinite(entry["loss_follow"]) and entry["loss_follow"] > 0
    assert (out / "final" / "adapter_model.safetensors").exists()


def test_support_mix_refuses_other_flags_and_a_file_without_twins(processor, tmp_path, capsys):
    data = write_support_dataset(tmp_path / "data")
    out = tmp_path / "out"
    argv = support_argv(data, out)
    for extra, message in (
        (["--neutral-gamma", "1"], "--neutral-gamma"),
        (["--consistency-faithful"], "--consistency-faithful"),
        (["--consistency-same-answer"], "--consistency-same-answer"),
    ):
        with pytest.raises(SystemExit):
            train_ft.parse_args([*argv, *extra])
        assert message in capsys.readouterr().err
    with pytest.raises(SystemExit):
        train_ft.parse_args(resume_argv(data, out, "--support-mix"))  # without --group-by-unit
    assert "--support-mix needs --group-by-unit" in capsys.readouterr().err
    full = train_ft.parse_args(["--mode", "full", *argv[2:]])  # model M14 (D55)
    assert full.mode == "full" and full.support_mix is True
    # The plain file of the same set has no twins.
    rows = [json.loads(line) for line in (data / "train_support.jsonl").read_text().splitlines()]
    plain = [{k: v for k, v in row.items() if k != "follows"} for row in rows if not row["follows"]]
    (data / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in plain))
    model = tiny_model(len(processor.tokenizer), processor.audio_token_id)
    with pytest.raises(ValueError, match="follows"):
        train_ft.main(
            [*grouped_argv(data, out), "--support-mix", "--time-budget-min", "60"],
            model=model,
            processor=processor,
        )
    assert not (out / "final").exists()


def test_resume_compares_the_support_mix(tmp_path):
    data, out = tmp_path / "data", tmp_path / "out"
    out.mkdir()
    grouped = resume_argv(data, out, "--group-by-unit")
    first = train_ft.parse_args(grouped)
    saved = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(first).items()
    }
    saved.pop("support_mix")  # a run saved before the flag existed was trained without it
    (out / "train_args.json").write_text(json.dumps(saved))
    train_ft.check_resume_args(train_ft.parse_args([*grouped, "--resume"]))
    with pytest.raises(ValueError, match="support_mix: saved False, now True"):
        train_ft.check_resume_args(train_ft.parse_args([*grouped, "--resume", "--support-mix"]))


# --- the whole model with the support mix (model M14, D55): cache, checkpoints, stop file -----


def test_kv_cache_is_turned_off_and_restored_in_a_saved_config(tmp_path):
    from lwim.ft.train_setup import disable_kv_cache, restore_use_cache

    model = tiny_model(vocab_size=1000)
    assert model.config.text_config.use_cache is True
    original = disable_kv_cache(model)
    assert original == {"use_cache": None, "text_config": True}
    assert model.config.use_cache is False and model.config.text_config.use_cache is False
    language_model = model.model.language_model
    assert language_model.config.use_cache is False
    # A PEFT model shares the configs, so turning the cache off before prepare_lora is enough.
    assert prepare_lora(model, rank=4, alpha=8).config.text_config.use_cache is False

    path = tmp_path / "config.json"
    path.write_text(json.dumps({"use_cache": False, "text_config": {"use_cache": False}}))
    restore_use_cache(path, original)
    assert json.loads(path.read_text()) == {"text_config": {"use_cache": True}}


def test_time_budget_callback_stops_on_the_stop_file(tmp_path):
    stop = tmp_path / "stop"
    callback = TimeBudgetCallback(deadline_unix=math.inf, stop_file=stop)
    args, state, control = callback_inputs(tmp_path)
    state.global_step = 4
    callback.on_step_end(args, state, control)
    assert not control.should_training_stop and callback.stopped_by is None
    stop.touch()
    # Only the main process looks at the file; with one process there is nobody to share with.
    state.is_world_process_zero = False
    callback.on_step_end(args, state, control)
    assert not control.should_training_stop
    state.is_world_process_zero, state.global_step = True, 5
    callback.on_step_end(args, state, control)
    assert control.should_training_stop is True and not control.should_save
    assert callback.stopped_by == ["stop_file"] and callback.stop_step == 5
    # The first stop is the one recorded; LoRA also asks for a checkpoint of that step.
    callback = TimeBudgetCallback(deadline_unix=0, stop_file=stop, save_on_stop=True)
    args, state, control = callback_inputs(tmp_path)
    callback.on_step_end(args, state, control)
    assert callback.stopped_by == ["time_budget", "stop_file"] and control.should_save is True


def test_full_checkpoint_callback_writes_the_marker_last_and_keeps_the_newest(tmp_path):
    from lwim.ft.train_setup import (
        FULL_CHECKPOINT_MARKER,
        FullCheckpointCallback,
        complete_full_checkpoints,
    )

    written = []

    def save(folder):
        assert not (folder / FULL_CHECKPOINT_MARKER).exists()  # the marker comes after the weights
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "model.safetensors").write_bytes(b"weights")
        written.append(folder.name)

    (tmp_path / "checkpoint-1").mkdir()  # cut short by an earlier crash: left alone
    callback = FullCheckpointCallback(tmp_path, save_steps=2, keep=2, save_fn=save)
    args, state, control = callback_inputs(tmp_path)
    for step in range(1, 9):
        state.global_step = step
        callback.on_step_end(args, state, control)
    assert written == ["checkpoint-2", "checkpoint-4", "checkpoint-6", "checkpoint-8"]
    assert sorted(complete_full_checkpoints(tmp_path)) == [6, 8]
    assert not (tmp_path / "checkpoint-2").exists() and (tmp_path / "checkpoint-1").is_dir()
    marker = json.loads((tmp_path / "checkpoint-8" / FULL_CHECKPOINT_MARKER).read_text())
    assert marker["step"] == 8
    # At the step where training stops nothing is written: the final weights follow.
    state.global_step, control.should_training_stop = 10, True
    callback.on_step_end(args, state, control)
    assert written[-1] == "checkpoint-8"
    # keep 0 keeps all of them; a process other than the main one writes no marker.
    every = FullCheckpointCallback(tmp_path / "all", save_steps=1, keep=0, save_fn=save)
    for step in (1, 2, 3):
        every.save(step)
    every.save(4, is_main=False)
    assert sorted(complete_full_checkpoints(tmp_path / "all")) == [1, 2, 3]
    with pytest.raises(ValueError, match="save_steps"):
        FullCheckpointCallback(tmp_path, save_steps=0, keep=1, save_fn=save)
    with pytest.raises(ValueError, match="keep"):
        FullCheckpointCallback(tmp_path, save_steps=1, keep=-1, save_fn=save)


def test_full_checkpoint_is_skipped_near_the_deadline(tmp_path):
    import time

    from lwim.ft.train_setup import FullCheckpointCallback, TimeBudgetCallback

    written = []

    def save(folder):
        folder.mkdir(parents=True, exist_ok=True)
        written.append(folder.name)

    # 15 minutes left with a 10-minute margin: no stop yet, but less than twice the margin.
    budget = TimeBudgetCallback(deadline_unix=time.time() + 900, margin_s=600)
    callback = FullCheckpointCallback(tmp_path, save_steps=1, keep=0, save_fn=save, budget=budget)
    args, state, control = callback_inputs(tmp_path)
    state.global_step = 1
    budget.on_step_end(args, state, control)
    assert not control.should_training_stop and budget.near_deadline
    callback.on_step_end(args, state, control)
    assert written == [] and callback.skipped == [1]
    # With an hour left the checkpoint is written.
    budget.deadline_unix = time.time() + 3600
    state.global_step = 2
    budget.on_step_end(args, state, control)
    assert not budget.near_deadline
    callback.on_step_end(args, state, control)
    assert written == ["checkpoint-2"]


def test_full_mode_with_the_support_mix_saves_checkpoints_without_the_cache(processor, tmp_path):
    """Three steps of the whole model with grouping, the consistency term and the support mix
    (one process): no key/value cache in any forward, a checkpoint every step but the last one
    (only the newest kept), each loadable with from_pretrained like final/, with the base model's
    cache settings in the saved config."""
    from safetensors.torch import load_file
    from transformers import Qwen2AudioForConditionalGeneration

    from lwim.ft.train_setup import FULL_CHECKPOINT_MARKER
    from lwim.model.loader import weights_sha256

    data = write_support_dataset(tmp_path / "data")
    out = tmp_path / "out"
    model = tiny_model(len(processor.tokenizer), processor.audio_token_id)
    caches = []
    model.model.language_model.register_forward_hook(
        lambda module, args, output: caches.append(output.past_key_values)
    )
    argv = [
        "--mode", "full", "--data", str(data), "--out", str(out), "--lr", "1e-3",
        "--grad-accum", "1", "--max-steps", "3", "--seed", "0", "--num-workers", "0", "--cpu",
        "--group-by-unit", "--consistency-beta", "0.5", "--consistency-degraded",
        "--support-mix", "--train-file", "train_support.jsonl", "--time-budget-min", "60",
        "--save-steps", "1", "--keep-checkpoints", "1",
    ]  # fmt: skip
    train_ft.main(argv, model=model, processor=processor)

    assert len(caches) == 3 and all(cache is None for cache in caches)
    assert model.config.text_config.use_cache is False
    losses = [entry for entry in read_log(out) if "loss" in entry]
    assert [entry["step"] for entry in losses] == [1, 2, 3]
    assert all(0.5 <= entry["mean_confidence"] <= 1 for entry in losses)
    assert sorted(path.name for path in out.glob("checkpoint-*")) == ["checkpoint-2"]
    checkpoint = out / "checkpoint-2"
    assert json.loads((checkpoint / FULL_CHECKPOINT_MARKER).read_text())["step"] == 2
    assert weights_sha256(checkpoint=checkpoint).keys() == {"model.safetensors"}
    for folder in (checkpoint, out / "final"):
        weights = load_file(folder / "model.safetensors")
        assert all(tensor.dtype == torch.bfloat16 for tensor in weights.values())
        config = json.loads((folder / "config.json").read_text())
        assert "use_cache" not in config and config["text_config"]["use_cache"] is True
        reloaded = Qwen2AudioForConditionalGeneration.from_pretrained(folder)
        assert reloaded.dtype == torch.bfloat16
        assert reloaded.state_dict().keys() == model.state_dict().keys()
    final = load_file(out / "final" / "model.safetensors")
    middle = load_file(checkpoint / "model.safetensors")
    assert any(not torch.equal(final[key], middle[key]) for key in final)  # step 3 trained on
    end = json.loads((out / "final" / "train_end.json").read_text())
    assert end == {"step": 3, "max_steps": 3, "stopped_early": False, "stopped_by": None}


def test_stop_file_stops_a_run_at_the_step_it_appears(processor, tmp_path, monkeypatch):
    data = write_dataset(tmp_path / "data")
    out, stop = tmp_path / "out", tmp_path / "stop"
    argv = [
        "--mode", "full", "--data", str(data), "--out", str(out), "--lr", "1e-3",
        "--batch-size", "1", "--max-steps", "3", "--seed", "0", "--num-workers", "0", "--cpu",
        "--time-budget-min", "60", "--stop-file", str(stop),
    ]  # fmt: skip
    compute_loss = train_ft.AnswerOnlyTrainer.compute_loss

    def touch_on_the_second_micro_batch(self, model, inputs, *args, **kwargs):
        if self.state.global_step == 1:
            stop.touch()
        return compute_loss(self, model, inputs, *args, **kwargs)

    monkeypatch.setattr(train_ft.AnswerOnlyTrainer, "compute_loss", touch_on_the_second_micro_batch)
    model = tiny_model(len(processor.tokenizer), processor.audio_token_id)
    train_ft.main(argv, model=model, processor=processor)

    end = json.loads((out / "final" / "train_end.json").read_text())
    assert end == {"step": 2, "max_steps": 3, "stopped_early": True, "stopped_by": ["stop_file"]}
    (line,) = [entry for entry in read_log(out) if entry.get("event") == "end"]
    assert line["stopped_by"] == ["stop_file"] and line["step"] == 2
    assert [entry["step"] for entry in read_log(out) if "loss" in entry] == [1, 2]
    # A stop file left from an earlier run is refused before anything starts.
    with pytest.raises(FileExistsError, match="stop file"):
        train_ft.main([*argv[:5], str(tmp_path / "other"), *argv[6:]], model=model)
    assert not (tmp_path / "other").exists()
