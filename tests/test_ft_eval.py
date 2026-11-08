"""Tests for the evaluation of fine-tuned models: `scripts/evaluate.py`, the DEV and E1 rounds
of `lwim.inference.runner` and the model sources of `lwim.model.loader`.

Every test works on synthetic records in `tmp_path`; nothing loads the model or the processor.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from lwim.data.mcr_bench import ANSWERS, CONDITIONS
from lwim.inference import runner
from lwim.model import loader

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py"
spec = importlib.util.spec_from_file_location("evaluate", SCRIPT)
evaluate = importlib.util.module_from_spec(spec)
sys.modules["evaluate"] = evaluate
spec.loader.exec_module(evaluate)

# AQA rows of Table 1 (Qwen2-Audio-Instruct): Macro 59.0 and MRS 18.6.
TABLE1_AQA = {"neutral": 87.5, "faithful": 100.0, "adversarial": 1.5, "irrelevant": 75.5}


def wrong_answer(task, gt):
    return next(answer for answer in ANSWERS[task] if answer != gt)


def write_fake_run(run_dir, task, rates, n=200, generation_rates=None):
    """A run folder whose first rates[condition] percent of items are right, per condition."""
    generation_rates = generation_rates or rates
    for condition in CONDITIONS:
        folder = run_dir / task / condition
        folder.mkdir(parents=True)
        lines = []
        for i in range(n):
            gt = ANSWERS[task][i % len(ANSWERS[task])]
            by_score = i < round(n * rates[condition] / 100)
            by_text = i < round(n * generation_rates[condition] / 100)
            record = {
                "item_id": f"{task}-{i:04d}",
                "task": task,
                "condition": condition,
                "row": i,
                "gt": gt,
                "best_answer": gt if by_score else wrong_answer(task, gt),
                "generated_text": (gt if by_text else wrong_answer(task, gt)).capitalize() + ".",
            }
            lines.append(json.dumps(record))
        (folder / "records.jsonl").write_text("\n".join(lines) + "\n")
    (run_dir / "manifest.json").write_text(json.dumps({"settings": {"round": "E1"}}))


def read_metrics(run_dir, name="metrics"):
    return json.loads((run_dir / f"{name}.json").read_text())


def test_evaluate_reads_records_and_matches_metrics(tmp_path):
    run_dir = tmp_path / "E1_bf16"
    write_fake_run(run_dir, "AQA", TABLE1_AQA)
    evaluate.main(["--run", str(run_dir), "--splits", "none"])
    metrics = read_metrics(run_dir)
    for rule in ("score", "generation"):
        aqa = metrics["slices"]["all"][rule]["AQA"]
        assert aqa["accuracy"]["neutral"]["acc"] == pytest.approx(87.5)
        assert round(aqa["mcr"]["macro"], 1) == 59.0
        assert round(aqa["mcr"]["mrs"], 1) == 18.6
        # Against its own neutral answers, the adversarial TIR is the one of Table 1.
        assert aqa["tir_adv_own_neutral"] == pytest.approx(aqa["mcr"]["tir_table1_adversarial"])
        assert aqa["tir_adv_base_neutral"] is None
        assert set(aqa["per_class"]["neutral"]) == set(ANSWERS["AQA"])
        interval = aqa["bootstrap"]["run"]["macro"]
        assert interval[0] <= aqa["mcr"]["macro"] <= interval[1]
    markdown = (run_dir / "metrics.md").read_text()
    assert "AQA" in markdown and "59.0" in markdown and "18.6" in markdown


def test_evaluate_two_rules_and_baseline(tmp_path):
    base_dir, run_dir = tmp_path / "E1_base", tmp_path / "E1_ft"
    write_fake_run(base_dir, "AQA", TABLE1_AQA)
    better = {"neutral": 87.5, "faithful": 100.0, "adversarial": 50.0, "irrelevant": 75.5}
    # The generations disagree with the scores, so the two rules give different numbers.
    write_fake_run(run_dir, "AQA", better, generation_rates=TABLE1_AQA)
    evaluate.main(["--run", str(run_dir), "--baseline", str(base_dir), "--splits", "none"])
    metrics = read_metrics(run_dir)
    by_score = metrics["slices"]["all"]["score"]["AQA"]
    by_text = metrics["slices"]["all"]["generation"]["AQA"]
    assert by_score["accuracy"]["adversarial"]["acc"] == pytest.approx(50.0)
    assert by_text["accuracy"]["adversarial"]["acc"] == pytest.approx(1.5)
    assert by_score["tir_adv_base_neutral"] is not None
    low = by_score["bootstrap"]["diff"]["acc_adversarial"][0]
    assert low > 0  # 48.5 points better than the baseline on the same resampled items
    assert by_text["bootstrap"]["diff"]["acc_adversarial"] == pytest.approx([0.0, 0.0])


def test_evaluate_test_split_filter(tmp_path):
    run_dir = tmp_path / "E1_bf16"
    write_fake_run(run_dir, "AQA", TABLE1_AQA, n=10)
    # Items 0-3 test; all of them are right in every condition but adversarial (0 of 10 right).
    splits = {f"AQA-{i:04d}": ("test" if i < 4 else "train") for i in range(10)}
    split_path = tmp_path / "splits.json"
    split_path.write_text(json.dumps({"settings": {}, "items": splits}))
    evaluate.main(["--run", str(run_dir), "--splits", str(split_path)])
    metrics = read_metrics(run_dir)
    test = metrics["slices"]["test"]["score"]["AQA"]
    assert test["mcr"]["n"] == 4
    assert test["accuracy"]["neutral"] == {"n": 4, "acc": pytest.approx(100.0)}
    assert metrics["slices"]["all"]["score"]["AQA"]["mcr"]["n"] == 10


def test_evaluate_excludes_ser_suspect(tmp_path, monkeypatch):
    run_dir = tmp_path / "E1_bf16"
    write_fake_run(run_dir, "SER", TABLE1_AQA, n=20)
    monkeypatch.setattr(evaluate, "suspect_item_ids", lambda: {"SER-0000", "SER-0001"})
    evaluate.main(["--run", str(run_dir), "--splits", "none", "--exclude-ser-suspect"])
    # The numbers without the suspect items do not overwrite those with all items.
    assert not (run_dir / "metrics.json").exists()
    metrics = read_metrics(run_dir, "metrics_no_ser_suspect")
    assert metrics["excluded_items"] == 2
    assert metrics["slices"]["all"]["score"]["SER"]["mcr"]["n"] == 18


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def dev_row(item_id, task, condition, answer, text="Question?"):
    return {
        "item_id": item_id,
        "task": task,
        "source": "meld",
        "clip_id": "train/dia1_utt0",
        "audio_path": f"audio/{item_id}.flac",
        "condition": condition,
        "adv_kind": None,
        "style": "mcr_exact",
        "family": "f0",
        "preamble": None,
        "question_variant": "mcr",
        "mcr_format": True,
        "text": text,
        "answer": answer,
        "split": "dev_mcr_format",
    }


def test_dev_round_jobs_from_jsonl(tmp_path):
    path = tmp_path / "data" / "ft" / "v1" / "dev_mcr_format.jsonl"
    write_jsonl(
        path,
        [
            dev_row("FT-SER-meld-000001", "SER", "neutral", "sad", "How does it sound?"),
            dev_row("FT-SER-meld-000002", "SER", "adversarial", "happy", "Description: sad"),
            dev_row("FT-AQA-clotho_aqa-000003", "AQA", "faithful", "yes"),
            dev_row("FT-SER-meld-000004", "SER", "neutral", "angry"),
        ],
    )
    items = runner.load_items_jsonl(path)
    jobs = runner.round_jobs("DEV", items)
    assert list(jobs) == [("AQA", "faithful"), ("SER", "neutral"), ("SER", "adversarial")]
    neutral = jobs["SER", "neutral"]
    assert list(neutral["item_id"]) == ["FT-SER-meld-000001", "FT-SER-meld-000004"]
    assert list(neutral["gt"]) == ["sad", "angry"]
    assert list(neutral["row"]) == [0, 1]
    assert neutral["text"].iloc[0] == "How does it sound?"
    # The audio path in the file is relative to the file's folder.
    assert neutral["audio_path"].iloc[0] == str(path.parent / "audio" / "FT-SER-meld-000001.flac")
    assert list(neutral["audio_source"]) == list(neutral["item_id"])
    assert jobs["SER", "adversarial"]["text"].iloc[0] == "Description: sad"
    assert runner.job_item_ids(jobs) == {
        "AQA": ["FT-AQA-clotho_aqa-000003"],
        "SER": ["FT-SER-meld-000001", "FT-SER-meld-000004", "FT-SER-meld-000002"],
    }
    assert runner.ROUNDS["DEV"]["generate"] is False


def test_load_model_rejects_adapter_and_checkpoint(monkeypatch):
    def no_loading(*args, **kwargs):
        raise AssertionError("weights or processor loaded before the arguments were checked")

    monkeypatch.setattr(loader.AutoProcessor, "from_pretrained", no_loading)
    monkeypatch.setattr(loader.Qwen2AudioForConditionalGeneration, "from_pretrained", no_loading)
    with pytest.raises(ValueError, match="adapter.*checkpoint"):
        loader.load_model("bf16", "cpu", adapter="lora", checkpoint="full")


def tiny_model():
    """A Qwen2-Audio with random weights and a few hidden units, quick to build on the CPU."""
    import torch
    from transformers import Qwen2AudioConfig

    torch.manual_seed(0)
    config = Qwen2AudioConfig(
        audio_config={
            "d_model": 16,
            "encoder_layers": 1,
            "encoder_attention_heads": 2,
            "encoder_ffn_dim": 32,
            "num_mel_bins": 128,
        },
        text_config={
            "model_type": "qwen2",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "vocab_size": 64,
        },
    )
    return loader.Qwen2AudioForConditionalGeneration(config).to(dtype=torch.bfloat16)


def save_tiny_adapter(tmp_path):
    """The tiny base model and a LoRA adapter on it, with a trained copy of the projector."""
    import torch
    from peft import LoraConfig, get_peft_model

    base_dir, adapter_dir = tmp_path / "base", tmp_path / "lora"
    tiny_model().save_pretrained(base_dir)
    lora = LoraConfig(
        r=2,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        modules_to_save=["multi_modal_projector"],
        init_lora_weights=False,
    )
    peft_model = get_peft_model(tiny_model(), lora)
    with torch.no_grad():  # the "trained" projector differs from the base one
        trained = peft_model.base_model.model.model.multi_modal_projector.modules_to_save.default
        trained.linear.weight.add_(1.0)
    peft_model.save_pretrained(adapter_dir)
    return base_dir, adapter_dir


def tiny_prompt():
    import torch

    prompt = {"input_ids": torch.tensor([[1, 2, 3, 4, 5, 6]])}
    prompt["attention_mask"] = torch.ones_like(prompt["input_ids"])
    return prompt, [[7], [8, 9], [10, 11, 12]], 13


def reference_scores(model, prompt, candidates, end):
    """Candidate scores from full forward passes of `model` (prompt + candidate + end), no cache."""
    import torch

    rows = []
    with torch.inference_mode():
        for ids in candidates:
            tail = torch.tensor([ids + [end]])
            input_ids = torch.cat([prompt["input_ids"], tail], dim=1)
            logits = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids)).logits
            logprobs = torch.log_softmax(logits.float(), dim=-1)[0]
            n = prompt["input_ids"].shape[1]
            picked = logprobs[n - 1 : -1].gather(-1, tail[0].unsqueeze(-1)).squeeze(-1)
            rows.append(torch.stack([picked[: len(ids)].sum(), picked[len(ids)]]))
    return torch.stack(rows)


# Raised by a dependency imported with peft, not by our code.
@pytest.mark.filterwarnings("ignore:`torch.jit.script_method` is deprecated:DeprecationWarning")
def test_load_model_reads_adapter_and_checkpoint(tmp_path, monkeypatch):
    import torch

    base_dir, adapter_dir = save_tiny_adapter(tmp_path)
    processor_calls = []
    monkeypatch.setattr(
        loader.AutoProcessor,
        "from_pretrained",
        lambda *args, **kwargs: processor_calls.append((args, kwargs)) or "processor",
    )
    monkeypatch.setattr(loader, "MODEL_ID", str(base_dir))  # the "hub" model is the tiny one

    key = "model.language_model.layers.0.self_attn.q_proj.weight"
    base, _ = loader.load_model("bf16", "cpu")
    tuned, processor = loader.load_model("bf16", "cpu", adapter=adapter_dir)
    full, _ = loader.load_model("bf16", "cpu", checkpoint=base_dir)
    assert processor == "processor"
    # The processor always comes from the pinned revision, also for fine-tuned weights.
    assert all(kwargs["revision"] == loader.REVISION for _, kwargs in processor_calls)
    assert torch.equal(full.state_dict()[key], base.state_dict()[key])
    assert not tuned.training and not full.training


@pytest.mark.filterwarnings("ignore:`torch.jit.script_method` is deprecated:DeprecationWarning")
@pytest.mark.parametrize("precision", ["bf16", "4bit"])
def test_unmerged_adapter_scores_candidates(tmp_path, monkeypatch, precision):
    """The adapter stays unmerged in every precision, as in training (W x + s B A x).

    Merging in bf16 would round W + s B A to bf16, and the evaluated model would no longer be
    the trained one. Scoring and generation run through the LoRA layers and the trained
    projector.
    """
    import torch
    from peft import PeftModel

    from lwim.model.answer_space import score_candidates

    base_dir, adapter_dir = save_tiny_adapter(tmp_path)
    monkeypatch.setattr(loader.AutoProcessor, "from_pretrained", lambda *a, **k: "processor")
    monkeypatch.setattr(loader, "MODEL_ID", str(base_dir))
    # The 4-bit code path without bitsandbytes, which needs a GPU: no quantization config.
    monkeypatch.setattr(loader, "four_bit_config", lambda precision: None)

    unmerged, _ = loader.load_model(precision, "cpu", adapter=adapter_dir)
    base, _ = loader.load_model(precision, "cpu")
    assert type(unmerged) is loader.Qwen2AudioForConditionalGeneration  # no PeftModel wrapper
    assert any("lora" in name for name, _ in unmerged.named_parameters())
    assert not unmerged.training

    # The reference: the adapter on a fresh base model, through the PeftModel wrapper.
    peft_model = PeftModel.from_pretrained(
        loader.Qwen2AudioForConditionalGeneration.from_pretrained(base_dir, dtype=torch.bfloat16),
        str(adapter_dir),
    ).eval()

    prompt, candidates, end = tiny_prompt()
    scores, hidden = score_candidates(unmerged, prompt, candidates, end, return_hidden=True)
    base_scores, _ = score_candidates(base, prompt, candidates, end)
    assert scores.shape == (3, 2) and hidden.shape == (3, 16)  # 2 layers + embeddings
    assert torch.isfinite(scores).all()
    peft_scores = reference_scores(peft_model, prompt, candidates, end)
    to_peft = (scores - peft_scores).abs().max()
    to_base = (scores - base_scores).abs().max()
    assert to_peft < 0.1 * to_base
    assert to_base > 1e-2

    # The trained projector is the one in use.
    features = torch.randn(1, 4, 16, dtype=torch.bfloat16)
    with torch.inference_mode():
        projected = unmerged.model.multi_modal_projector(features)
        expected = peft_model.base_model.model.model.multi_modal_projector(features)
        base_projected = base.model.multi_modal_projector(features)
    assert torch.equal(projected, expected)
    assert not torch.equal(projected, base_projected)

    # Generation (E1) runs through the adapter too: same greedy tokens as the PeftModel.
    with torch.inference_mode():
        kwargs = {**prompt, "do_sample": False, "max_new_tokens": 4, "pad_token_id": 0}
        generated = unmerged.generate(**kwargs)
        expected_ids = peft_model.generate(**kwargs)
    assert torch.equal(generated, expected_ids)


def test_weights_sha256_and_model_source(tmp_path):
    adapter = tmp_path / "lora"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"abc")
    sha_abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert loader.weights_sha256(adapter=adapter) == {"adapter_model.safetensors": sha_abc}
    checkpoint = tmp_path / "full"
    checkpoint.mkdir()
    for name in ("model-00002-of-00002.safetensors", "model-00001-of-00002.safetensors"):
        (checkpoint / name).write_bytes(b"abc")
    assert list(loader.weights_sha256(checkpoint=checkpoint)) == [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]
    assert loader.weights_sha256() is None
    assert loader.model_source() == "base"
    assert loader.model_source(adapter=adapter) == f"adapter:{adapter.resolve()}"
    assert loader.model_source(checkpoint=checkpoint) == f"checkpoint:{checkpoint.resolve()}"
    with pytest.raises(FileNotFoundError):
        loader.weights_sha256(checkpoint=tmp_path)


def test_generation_flag_drives_generation():
    assert runner.ROUNDS["E1"]["generate"] is True
    assert runner.ROUNDS["R4"]["generate"] is True
    assert runner.ROUNDS["R1"]["generate"] is False
    assert runner.ROUNDS["R3"]["generate"] is False
    e1 = runner.ROUNDS["E1"]
    assert (e1["tasks"], e1["conditions"], e1["audio"], e1["hidden"]) == (
        ("AQA", "VSC", "SER"),
        CONDITIONS,
        "own",
        False,
    )
    assert runner.run_settings("E1", "bf16", "m", "r", None)["max_new_tokens"] == 64
    assert runner.run_settings("R1", "bf16", "m", "r", None)["max_new_tokens"] is None


def test_dev_generates_only_when_asked():
    assert runner.run_settings("DEV", "bf16", "m", "r", None)["max_new_tokens"] is None
    assert runner.run_settings("DEV", "bf16", "m", "r", None, generate=True)["max_new_tokens"] == 64
    assert runner.wants_generation("DEV") is False
    assert runner.wants_generation("DEV", True) is True
    assert runner.wants_generation("DEV", False) is False
    # asking for what the round already does is accepted
    assert runner.wants_generation("E1", True) is True
    assert runner.wants_generation("R1", False) is False
    with pytest.raises(ValueError):
        runner.wants_generation("R1", True)
    with pytest.raises(ValueError):
        runner.wants_generation("E1", False)


def write_dev_run(run_dir, right_share, n=10, start=0):
    """A DEV run: one record per item, unique item ids, scores only (DEV does not generate).

    Items `start` .. `start + n - 1`; the first right_share[condition] of all `start + n` are
    right, so two runs with different `start` agree on the items they share.
    """
    for task in ("AQA", "SER"):
        for condition in CONDITIONS:
            folder = run_dir / task / condition
            folder.mkdir(parents=True)
            lines = []
            for i in range(start, start + n):
                gt = ANSWERS[task][i % len(ANSWERS[task])]
                right = i < round((start + n) * right_share[condition])
                record = {
                    "item_id": f"FT-{task}-src-{condition[:3]}{i:04d}",
                    "task": task,
                    "condition": condition,
                    "row": i,
                    "gt": gt,
                    "best_answer": gt if right else wrong_answer(task, gt),
                    "generated_text": None,
                }
                lines.append(json.dumps(record))
            (folder / "records.jsonl").write_text("\n".join(lines) + "\n")
    (run_dir / "manifest.json").write_text(json.dumps({"settings": {"round": "DEV"}}))


def test_evaluate_dev_run_reports_accuracy_and_null_tir(tmp_path):
    """As eval_ft.sbatch calls it on DEV: default split file (no DEV item in it), a DEV
    baseline. No item has the four conditions, so there is no TIR, Macro or four-condition
    bootstrap; the run is compared with the baseline per condition instead."""
    shares = {"neutral": 0.9, "faithful": 1.0, "adversarial": 0.3, "irrelevant": 0.8}
    base_dir, run_dir = tmp_path / "DEV_bf16_base_dev_seen", tmp_path / "DEV_bf16_ft_dev_seen"
    write_dev_run(base_dir, {c: 0.5 for c in CONDITIONS})
    write_dev_run(run_dir, shares)
    evaluate.main(["--run", str(run_dir), "--baseline", str(base_dir)])
    metrics = read_metrics(run_dir)
    assert list(metrics["slices"]) == ["all"]  # DEV items are never in the split file
    assert list(metrics["slices"]["all"]) == ["score"]  # no generations
    for task in ("AQA", "SER"):
        report = metrics["slices"]["all"]["score"][task]
        for condition, share in shares.items():
            assert report["accuracy"][condition] == {"n": 10, "acc": pytest.approx(100 * share)}
        assert set(report["per_class"]) == set(CONDITIONS)
        for key in ("mcr", "tir_adv_own_neutral", "tir_adv_base_neutral", "paired", "bootstrap"):
            assert report[key] is None
        by_condition = report["paired_by_condition"]
        assert list(by_condition) == list(CONDITIONS)
        for condition, share in shares.items():
            entry = by_condition[condition]
            assert entry["n"] == 10
            assert entry["run"] == pytest.approx(100 * share)
            assert entry["base"] == pytest.approx(50.0)
            assert entry["diff"] == pytest.approx(100 * share - 50.0)
            low, high = entry["diff_interval"]
            assert low <= entry["diff"] <= high
    markdown = (run_dir / "metrics.md").read_text()
    assert "Accuracy per condition" in markdown and "TIR" not in markdown
    assert "per condition, on the items both runs have" in markdown


def test_evaluate_dev_pairs_run_and_baseline_on_common_items(tmp_path):
    """DEV: the paired bootstrap per task and condition uses only the item ids both runs have,
    the same resampled items for both, and the seed of the other paired bootstrap."""
    import numpy as np

    base_dir, run_dir = tmp_path / "DEV_bf16_base", tmp_path / "DEV_bf16_ft"
    # Base: items 0-29, the first half right. Run: items 10-39, the first 80% of 0-39 right.
    write_dev_run(base_dir, {c: 0.5 for c in CONDITIONS}, n=30)
    write_dev_run(run_dir, {c: 0.8 for c in CONDITIONS}, n=30, start=10)
    evaluate.main(["--run", str(run_dir), "--baseline", str(base_dir), "--bootstrap", "200"])
    entry = read_metrics(run_dir)["slices"]["all"]["score"]["SER"]["paired_by_condition"]["neutral"]
    # Common items 10-29: base right on 10-14 (first 15 of 30), run right on all of 10-29.
    run_right = np.ones(20, dtype=bool)
    base_right = np.arange(10, 30) < 15
    assert entry["n"] == 20
    assert entry["run"] == pytest.approx(100.0) and entry["base"] == pytest.approx(25.0)
    assert entry["diff"] == pytest.approx(75.0)
    rng = np.random.default_rng(evaluate.BOOTSTRAP_SEED)
    diffs = []
    for _ in range(200):
        chosen = rng.integers(0, 20, 20)
        diffs.append(100 * (run_right[chosen].mean() - base_right[chosen].mean()))
    assert entry["diff_interval"] == pytest.approx(np.quantile(diffs, [0.025, 0.975]).tolist())
    assert entry["diff_interval"][0] > 0

    # Without a baseline there is nothing to pair.
    evaluate.main(["--run", str(run_dir)])
    report = read_metrics(run_dir)["slices"]["all"]["score"]["SER"]
    assert report["paired_by_condition"] is None
