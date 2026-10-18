"""Load Qwen2-Audio-7B-Instruct and its processor.

The precisions are those of `notebooks/reproduction.ipynb` (Section 3):
    "bf16"             the weights as published, for the cluster (24 GB or more);
    "4bit"             4-bit audio encoder, projector and language model;
    "4bit-audio-bf16"  4-bit language model only, the audio path in bf16 (local 12 GB GPU).
Unlike the notebook, no hook trims the output head: the scoring code computes logits only
at the positions it needs.
"""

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


def load_model(precision, device="cuda"):
    """The model in eval mode on one device, and its processor."""
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, not {precision!r}")
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    kwargs = {"revision": REVISION, "dtype": torch.bfloat16, "device_map": {"": device}}
    if precision != "bf16":
        kwargs["quantization_config"] = four_bit_config(precision)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(MODEL_ID, **kwargs).eval()
    return model, processor


def model_shape(model):
    """Number of decoder layers and hidden size of the language model."""
    text_config = model.config.text_config
    return text_config.num_hidden_layers, text_config.hidden_size
