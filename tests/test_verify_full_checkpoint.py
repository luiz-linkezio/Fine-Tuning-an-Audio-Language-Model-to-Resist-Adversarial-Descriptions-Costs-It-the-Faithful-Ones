"""Tests for `scripts/verify_full_checkpoint.py`, the gate a full fine-tuned checkpoint passes
before a long run: tensor names, shapes and dtypes of the published base model, bit-exact
weights after a run with lr 0, and the same candidate scores as the base model.

A tiny Qwen2-Audio stands in for the base model. Its weights are written in the layout of the
published checkpoint (`hub_name`), the layout the real base model is read from. The tests with
candidate scores need the processor of the pinned revision from the local Hugging Face cache and
are skipped without it.
"""

import importlib.util
import json
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from lwim.data.mcr_bench import SAMPLING_RATE
from lwim.model.loader import MODEL_ID, REVISION

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


verify = load_script("verify_full_checkpoint")
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", "`torch.jit.script_method` is deprecated", DeprecationWarning)
    train_ft = load_script("train_ft")

# The published checkpoint's names for the modules of Qwen2AudioForConditionalGeneration.
HUB_PREFIXES = (
    ("model.language_model.", "language_model.model."),
    ("lm_head.", "language_model.lm_head."),
    ("model.audio_tower.", "audio_tower."),
    ("model.multi_modal_projector.", "multi_modal_projector."),
)


def hub_name(name):
    """The name of a state_dict entry in the published checkpoint."""
    for module_prefix, hub_prefix in HUB_PREFIXES:
        if name.startswith(module_prefix):
            return hub_prefix + name[len(module_prefix) :]
    raise ValueError(name)


def tiny_model(vocab_size=1000, audio_token_index=151646):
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
            "vocab_size": vocab_size,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "tie_word_embeddings": False,
        },
        audio_token_index=audio_token_index,
    )
    return Qwen2AudioForConditionalGeneration(config)


def write_base(folder, model):
    """`model` in bf16, saved with the published checkpoint's names (and its config)."""
    folder.mkdir(parents=True)
    state = {
        hub_name(k): v.detach().to(torch.bfloat16).contiguous()
        for k, v in model.state_dict().items()
    }
    save_file(state, folder / "model.safetensors", metadata={"format": "pt"})
    model.config.save_pretrained(folder)
    return folder


def copy_checkpoint(base, folder):
    shutil.copytree(base, folder)
    return folder


def rewrite(folder, change):
    path = folder / "model.safetensors"
    state = load_file(path)
    change(state)
    save_file(state, path, metadata={"format": "pt"})


def run(argv):
    """Exit code and report of the script."""
    report_path = Path(argv[argv.index("--report") + 1])
    code = verify.main(argv)
    return code, json.loads(report_path.read_text())


def test_hub_layout_of_the_real_model_matches_its_index():
    """`hub_name` maps the real model's state_dict onto exactly the names of its index."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, Qwen2AudioForConditionalGeneration

    try:
        index = hf_hub_download(
            MODEL_ID, "model.safetensors.index.json", revision=REVISION, local_files_only=True
        )
        config = AutoConfig.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
    except Exception as error:  # noqa: BLE001  (not in the cache: nothing to compare with)
        pytest.skip(f"pinned model not in the local HF cache: {error}")
    with torch.device("meta"):
        model = Qwen2AudioForConditionalGeneration(config)
    names = {hub_name(name) for name in model.state_dict()}
    assert names == set(json.loads(Path(index).read_text())["weight_map"])
    assert set(verify.base_tensor_names(Path(index).parent)) == names


def test_identical_copy_passes(tmp_path):
    base = write_base(tmp_path / "base", tiny_model())
    checkpoint = copy_checkpoint(base, tmp_path / "final")
    report_path = tmp_path / "verify.json"
    code, report = run(
        ["--checkpoint", str(checkpoint), "--base-dir", str(base), "--expect-identical",
         "--report", str(report_path)]
    )  # fmt: skip
    assert code == 0, report["failures"]
    assert report["ok"] and report["failures"] == []
    assert report["keys"]["ok"] and report["keys"]["n_base"] == report["keys"]["n_checkpoint"]
    assert report["identical"]["n_different"] == 0
    assert report["identical"]["n_compared"] == report["keys"]["n_base"]
    assert report["identical"]["max_abs_diff"] == 0.0
    assert report["behaviour"]["checked"] is False  # no --items


def test_perturbed_tensor_fails_identity(tmp_path):
    base = write_base(tmp_path / "base", tiny_model())
    checkpoint = copy_checkpoint(base, tmp_path / "final")
    name = "language_model.model.layers.1.mlp.down_proj.weight"

    def perturb(state):
        state[name] = state[name].clone()
        state[name][0, 0] += 0.5

    rewrite(checkpoint, perturb)
    code, report = run(
        ["--checkpoint", str(checkpoint), "--base-dir", str(base), "--expect-identical",
         "--report", str(tmp_path / "verify.json")]
    )  # fmt: skip
    assert code == 1
    assert report["keys"]["ok"]  # same names, shapes and dtypes
    assert report["identical"]["different"] == [name]
    assert report["identical"]["max_abs_diff"] == pytest.approx(0.5, abs=0.02)
    # Without --expect-identical the weights are not compared and the gate passes.
    code, report = run(
        ["--checkpoint", str(checkpoint), "--base-dir", str(base),
         "--report", str(tmp_path / "verify2.json")]
    )  # fmt: skip
    assert code == 0 and report["identical"]["checked"] is False


def test_renamed_key_fails(tmp_path):
    base = write_base(tmp_path / "base", tiny_model())
    checkpoint = copy_checkpoint(base, tmp_path / "final")
    name = "language_model.model.norm.weight"

    def rename(state):
        state["model." + name] = state.pop(name)

    rewrite(checkpoint, rename)
    code, report = run(
        ["--checkpoint", str(checkpoint), "--base-dir", str(base), "--expect-identical",
         "--report", str(tmp_path / "verify.json")]
    )  # fmt: skip
    assert code == 1
    assert report["keys"]["missing"] == [name]
    assert report["keys"]["unexpected"] == ["model." + name]


def test_dtype_and_shape_mismatch_fail(tmp_path):
    base = write_base(tmp_path / "base", tiny_model())
    checkpoint = copy_checkpoint(base, tmp_path / "final")
    fp32 = "multi_modal_projector.linear.weight"
    cut = "audio_tower.conv1.bias"

    def change(state):
        state[fp32] = state[fp32].float()
        state[cut] = state[cut][:-1].clone()

    rewrite(checkpoint, change)
    code, report = run(
        ["--checkpoint", str(checkpoint), "--base-dir", str(base), "--expect-identical",
         "--report", str(tmp_path / "verify.json")]
    )  # fmt: skip
    assert code == 1
    assert [entry["name"] for entry in report["keys"]["dtype_mismatch"]] == [fp32]
    assert [entry["name"] for entry in report["keys"]["shape_mismatch"]] == [cut]
    assert set(report["identical"]["different"]) == {fp32, cut}


def test_folder_without_weights_fails(tmp_path):
    base = write_base(tmp_path / "base", tiny_model())
    (tmp_path / "final").mkdir()
    code, report = run(
        ["--checkpoint", str(tmp_path / "final"), "--base-dir", str(base),
         "--report", str(tmp_path / "verify.json")]
    )  # fmt: skip
    assert code == 1 and not report["keys"]["ok"]


# --- candidate scores and the training script --------------------------------------------


@pytest.fixture(scope="module")
def processor():
    from transformers import AutoProcessor

    try:
        return AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
    except OSError as error:
        pytest.skip(f"processor of the pinned revision not in the local HF cache: {error}")


ANSWERS_VSC = ["Laughter", "Sigh", "Cough", "Throat clearing"]


def write_items(folder, n_items=4, split="train", file_name="train.jsonl"):
    """VSC items with synthetic audio, one condition per row, audio paths relative to the file."""
    (folder / "audio").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n_items):
        t = np.arange(int((1.0 + 0.25 * i) * SAMPLING_RATE)) / SAMPLING_RATE
        waveform = 0.1 * np.sin(2 * np.pi * 220 * (i + 1) * t) + 0.05 * rng.standard_normal(t.size)
        relative = f"audio/clip{i}.flac"
        sf.write(folder / relative, waveform.astype(np.float32), SAMPLING_RATE)
        rows.append(
            {
                "item_id": f"FT-VSC-test-{i:06d}",
                "task": "VSC",
                "audio_path": relative,
                "condition": ("faithful", "adversarial", "neutral", "irrelevant")[i % 4],
                "text": "Description: a short vocal sound.\nWhat vocal sound is this?",
                "answer": ANSWERS_VSC[i % len(ANSWERS_VSC)],
                "split": split,
            }
        )
    path = folder / file_name
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def tiny_loader(base_dir, processor):
    """`load_model` for the tiny model: the base folder, or the checkpoint, in bf16."""
    from transformers import Qwen2AudioForConditionalGeneration

    calls = []

    def load(precision, device="cpu", checkpoint=None):
        calls.append((precision, device, checkpoint))
        source = checkpoint if checkpoint is not None else base_dir
        model = Qwen2AudioForConditionalGeneration.from_pretrained(source, dtype=torch.bfloat16)
        return model.to(device).eval(), processor

    load.calls = calls
    return load


def test_behaviour_check_compares_candidate_scores(processor, tmp_path):
    model = tiny_model(len(processor.tokenizer), processor.audio_token_id)
    base = write_base(tmp_path / "base", model)
    items = write_items(tmp_path / "dev", n_items=6, split="dev", file_name="dev.jsonl")
    same = copy_checkpoint(base, tmp_path / "same")
    load = tiny_loader(base, processor)
    argv = ["--base-dir", str(base), "--items", str(items), "--n", "5", "--device", "cpu",
            "--expect-identical"]  # fmt: skip
    report_path = tmp_path / "same.json"
    code = verify.main(["--checkpoint", str(same), "--report", str(report_path), *argv], load=load)
    report = json.loads(report_path.read_text())
    assert code == 0, report["failures"]
    behaviour = report["behaviour"]
    assert behaviour["checked"] and behaviour["ok"]
    assert behaviour["n_items"] == 5
    assert behaviour["max_abs_diff"] == 0.0
    assert behaviour["argmax_agreement"] == 1.0
    assert load.calls == [("bf16", "cpu", None), ("bf16", "cpu", str(same))]

    # A changed output head changes the scores: the behaviour check fails too.
    changed = copy_checkpoint(base, tmp_path / "changed")

    def scale_head(state):
        state["language_model.lm_head.weight"] = state["language_model.lm_head.weight"] * 3

    rewrite(changed, scale_head)
    report_path = tmp_path / "changed.json"
    code = verify.main(
        ["--checkpoint", str(changed), "--report", str(report_path), *argv],
        load=tiny_loader(base, processor),
    )
    report = json.loads(report_path.read_text())
    assert code == 1
    assert report["behaviour"]["max_abs_diff"] > 1e-3 and not report["behaviour"]["ok"]


def test_behaviour_check_frees_the_base_model_before_loading_the_checkpoint(processor, tmp_path):
    """Two 7B models never sit on the device at once: the base is gone before the second load."""
    import gc
    import weakref

    model = tiny_model(len(processor.tokenizer), processor.audio_token_id)
    base = write_base(tmp_path / "base", model)
    del model
    items = write_items(tmp_path / "dev", n_items=2, split="dev", file_name="dev.jsonl")
    same = copy_checkpoint(base, tmp_path / "same")
    inner = tiny_loader(base, processor)
    loaded, alive_at_second_load = [], []

    def load(precision, device="cpu", checkpoint=None):
        if checkpoint is not None:
            gc.collect()
            alive_at_second_load.extend(ref() is not None for ref in loaded)
        model, proc = inner(precision, device, checkpoint)
        loaded.append(weakref.ref(model))
        return model, proc

    code = verify.main(
        ["--checkpoint", str(same), "--base-dir", str(base), "--items", str(items), "--n", "2",
         "--device", "cpu", "--report", str(tmp_path / "report.json")],
        load=load,
    )  # fmt: skip
    assert code == 0
    assert alive_at_second_load == [False]


def test_full_run_with_lr_zero_writes_the_base_model(processor, tmp_path):
    """train_ft.py --mode full with lr 0, from a model read in the published layout, saves the
    same tensors under the same names: the gate of the smoke job passes on its output."""
    from transformers import Qwen2AudioForConditionalGeneration

    base = write_base(
        tmp_path / "base", tiny_model(len(processor.tokenizer), processor.audio_token_id)
    )
    data = tmp_path / "data"
    write_items(data)
    out = tmp_path / "out"
    # fp32 on the CPU (no bf16 autocast there); the weights on disk are bf16, so the round
    # trip bf16 -> fp32 -> bf16 is exact.
    model = Qwen2AudioForConditionalGeneration.from_pretrained(base, dtype=torch.float32)
    argv = ["--mode", "full", "--data", str(data), "--out", str(out), "--lr", "0",
            "--max-steps", "2", "--batch-size", "2", "--num-workers", "0", "--cpu"]  # fmt: skip
    train_ft.main(argv, model=model, processor=processor)
    end = json.loads((out / "final" / "train_end.json").read_text())
    assert end == {"step": 2, "max_steps": 2, "stopped_early": False, "stopped_by": None}
    with safe_open(out / "final" / "model.safetensors", "pt") as handle:
        names = handle.keys()
    assert all(
        name.startswith(("language_model.", "audio_tower.", "multi_modal_projector."))
        for name in names
    )

    items = write_items(tmp_path / "dev", n_items=4, split="dev", file_name="dev.jsonl")
    report_path = tmp_path / "verify.json"
    code = verify.main(
        ["--checkpoint", str(out / "final"), "--base-dir", str(base), "--items", str(items),
         "--n", "4", "--device", "cpu", "--expect-identical", "--report", str(report_path)],
        load=tiny_loader(base, processor),
    )  # fmt: skip
    report = json.loads(report_path.read_text())
    assert code == 0, report["failures"]
    assert report["identical"]["n_different"] == 0
