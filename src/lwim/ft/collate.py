"""Training examples and batches.

The prompt of a training example is built by `build_inputs`, the same function the evaluation
uses: the processor's chat template, the audio before the text, the keyword `audio`, and the
waveform cut at 30 s by `load_audio`. The answer follows as the tokens of its spelling in
ANSWERS (tokenized with `add_special_tokens=False`, no leading space, as the candidate scoring
does) and the end-of-turn token. Only those tokens carry labels; everything else gets -100.

Labels repeat the input ids at the labelled positions; the shift (position t predicts token
t + 1) happens in the loss.

An example may also carry `condition_id` (the index of its condition in CONDITIONS); the
collator then stacks them as `condition_ids`, which the trainer uses to log the loss of each
condition and to find the neutral item of a unit. Items of the v4 sets also carry
`unit_index` (an integer per unit: one AQA question or one SER clip) and `degraded` (whether
the unit's audio is the degraded copy), stacked as `unit_indices` and `degraded`; the trainer
uses them for the consistency term. Examples with `loss_weight` (a float per item, 1.0 when the
set has no such column) are stacked as `loss_weights`, and examples with `follows` (whether the
item is the twin that takes the answer of its description, model M13) as `follows`.
"""

from pathlib import Path

import numpy as np
import torch

from lwim.data.mcr_bench import load_audio
from lwim.model.prompts import build_inputs

END_OF_TURN_ID = 151645  # <|im_end|>
PAD_ID = 151643  # <|endoftext|>, the tokenizer's pad token; never the end-of-turn token
IGNORE_INDEX = -100
CONDITIONS = ("faithful", "adversarial", "irrelevant", "neutral")


def encode_example(processor, text, audio, answer):
    """One training example as tensors without a batch dimension.

    `audio` is a file path (read by `load_audio`) or a mono 16 kHz waveform (`np.ndarray`), such as
    the composed audio of a spoken v5 item.

    Returns `input_ids`, `attention_mask` and `labels` of shape [T], `input_features` of shape
    [n_mel_bins, n_frames] and `feature_attention_mask` of shape [n_frames].
    """
    if isinstance(audio, str | Path):
        audio = load_audio(audio)
    elif not isinstance(audio, np.ndarray):
        raise TypeError(f"audio must be a path or a waveform, got {type(audio).__name__}")
    _, inputs, _ = build_inputs(processor, text, audio)
    prompt_ids = inputs["input_ids"][0]
    answer_ids = processor.tokenizer(answer, add_special_tokens=False)["input_ids"]
    if not answer_ids:
        raise ValueError(f"empty answer: {answer!r}")
    if END_OF_TURN_ID in answer_ids or PAD_ID in answer_ids:
        raise ValueError(f"the answer {answer!r} contains a special token")
    target = torch.tensor(answer_ids + [END_OF_TURN_ID], dtype=prompt_ids.dtype)
    ignored = torch.full_like(prompt_ids, IGNORE_INDEX)
    return {
        "input_ids": torch.cat([prompt_ids, target]),
        "attention_mask": torch.cat([inputs["attention_mask"][0], torch.ones_like(target)]),
        "input_features": inputs["input_features"][0],
        "feature_attention_mask": inputs["feature_attention_mask"][0],
        "labels": torch.cat([ignored, target]),
    }


class AudioCollator:
    """Stacks examples of `encode_example` into a batch, padding the token sequences on the right.

    `input_ids` are padded with PAD_ID, `labels` with -100 and `attention_mask` with 0. The audio
    features all have the processor's fixed 30 s length and are stacked as they are.
    """

    def __init__(self, processor):
        if processor.tokenizer.pad_token_id != PAD_ID:
            raise ValueError(
                f"tokenizer pad id is {processor.tokenizer.pad_token_id}, expected {PAD_ID}"
            )
        self.processor = processor

    def __call__(self, examples):
        width = max(example["input_ids"].shape[0] for example in examples)
        padding = {"input_ids": PAD_ID, "labels": IGNORE_INDEX, "attention_mask": 0}
        batch = {}
        for key, value in padding.items():
            rows = torch.full((len(examples), width), value, dtype=examples[0][key].dtype)
            for row, example in enumerate(examples):
                rows[row, : example[key].shape[0]] = example[key]
            batch[key] = rows
        for key in ("input_features", "feature_attention_mask"):
            batch[key] = torch.stack([example[key] for example in examples])
        for key, batch_key in (
            ("condition_id", "condition_ids"),
            ("unit_index", "unit_indices"),
            ("degraded", "degraded"),
            ("loss_weight", "loss_weights"),
            ("follows", "follows"),
        ):
            if key in examples[0]:
                batch[batch_key] = torch.stack([example[key] for example in examples])
        return batch
