"""Load Qwen2-Audio-7B-Instruct and its processor.

The precisions are those of `notebooks/reproduction.ipynb` (Section 3):
    "bf16"             the weights as published, for the cluster (24 GB or more);
    "4bit"             4-bit audio encoder, projector and language model;
    "4bit-audio-bf16"  4-bit language model only, the audio path in bf16 (local 12 GB GPU).
Unlike the notebook, no hook trims the output head: the scoring code computes logits only
at the positions it needs.

A fine-tuned model comes either as a LoRA adapter (`adapter`, a folder with
`adapter_model.safetensors`) or as a full checkpoint (`checkpoint`, a folder saved with
`save_pretrained`). The processor always comes from the pinned revision.
"""

import hashlib
from pathlib import Path

import torch
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2AudioForConditionalGeneration

MODEL_ID = "Qwen/Qwen2-Audio-7B-Instruct"
REVISION = "0a095220c30b7b31434169c3086508ef3ea5bf0a"  # same as configs/base.yaml
PRECISIONS = ("bf16", "4bit", "4bit-audio-bf16")


def four_bit_config(precision):
    """The BitsAndBytes settings of "4bit" and "4bit-audio-bf16"."""
    keep_in_bf16 = None  # library default: only lm_head stays unquantized
    if precision == "4bit-audio-bf16":
        keep_in_bf16 = ["model.audio_tower", "model.multi_modal_projector", "lm_head"]
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=keep_in_bf16,
    )


def load_model(precision, device="cuda", adapter=None, checkpoint=None):
    """The model in eval mode on one device, and its processor.

    With `adapter`, the LoRA adapter is applied to the base model; in bf16 it is merged into
    the weights (`merge_and_unload`), in 4 bits it stays as separate layers on top of the
    quantized base. Either way the result is a plain `Qwen2AudioForConditionalGeneration`:
    in 4 bits the PeftModel wrapper is dropped (`get_base_model`) and the injected LoRA layers
    stay active, because the scoring code calls `model.model` and `model.lm_head`, which on
    the wrapper resolve to the whole model. With `checkpoint`, the weights come from that
    folder, without revision.
    """
    if adapter is not None and checkpoint is not None:
        raise ValueError("give an adapter or a checkpoint, not both")
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, not {precision!r}")
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    kwargs = {"dtype": torch.bfloat16, "device_map": {"": device}}
    if precision != "bf16":
        kwargs["quantization_config"] = four_bit_config(precision)
    if checkpoint is not None:
        source = str(checkpoint)
    else:
        source, kwargs["revision"] = MODEL_ID, REVISION
    model = Qwen2AudioForConditionalGeneration.from_pretrained(source, **kwargs)
    if adapter is not None:
        from peft import PeftModel

        peft_model = PeftModel.from_pretrained(model, str(adapter))
        if precision == "bf16":
            model = peft_model.merge_and_unload()
        else:
            model = peft_model.get_base_model()
    return model.eval(), processor


def model_source(adapter=None, checkpoint=None):
    """Where the weights come from: "base", "adapter:<folder>" or "checkpoint:<folder>"."""
    if adapter is not None:
        return f"adapter:{Path(adapter).resolve()}"
    if checkpoint is not None:
        return f"checkpoint:{Path(checkpoint).resolve()}"
    return "base"


def file_sha256(path):
    """sha256 of a file, read in 16 MB blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


def weights_sha256(adapter=None, checkpoint=None):
    """{file name: sha256} of the adapter or of the checkpoint shards; None for the base model."""
    if adapter is not None:
        files = [Path(adapter) / "adapter_model.safetensors"]
    elif checkpoint is not None:
        files = sorted(Path(checkpoint).glob("*.safetensors"))
    else:
        return None
    missing = [str(path) for path in files if not path.is_file()]
    if not files or missing:
        raise FileNotFoundError(f"no weights in {adapter or checkpoint}: {missing}")
    return {path.name: file_sha256(path) for path in files}


def model_shape(model):
    """Number of decoder layers and hidden size of the language model."""
    text_config = model.config.text_config
    return text_config.num_hidden_layers, text_config.hidden_size
