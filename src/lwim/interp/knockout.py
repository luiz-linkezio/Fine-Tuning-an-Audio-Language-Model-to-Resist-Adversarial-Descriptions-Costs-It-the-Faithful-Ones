"""Attention knockout: stop chosen heads from reading chosen prompt positions.

`notebooks/interpretability.ipynb` (Section 5) found heads in layers 16 to 21 whose last-position
attention goes mostly to the description. Knockout tests whether that reading causes the text
answer: for the blocked (layer, head) pairs, the queries at or after `query_start` get a score of
minus infinity on the blocked key positions, so their attention there becomes zero and the rest of
the row is renormalized by the softmax.

The knockout is an attention function registered with transformers (`AttentionInterface`) and set
on the language model only; the audio encoder keeps its own attention. With nothing blocked, the
function is the library's SDPA attention with an additive mask.

Layer and head indices are 0-based here, as in `module.layer_idx`; the notebook prints layers
1-based (its "layer 17" is index 16).
"""

import copy
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import torch
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, eager_mask

from lwim.data.mcr_bench import PROMPT_PREFIX, split_prompt
from lwim.model.answer_space import candidate_tails, sum_candidate_logprobs

IMPLEMENTATION = "lwim_knockout"
SEGMENTS = ("first", "template", "audio_markers", "audio", "preamble", "description", "question")


@dataclass
class Blocks:
    """What to block in one forward pass.

    heads: {layer index: list of head indices, or None for every head of that layer}.
    query_start: absolute position of the first query that is blocked; later queries too.
    keys: absolute positions of the keys those queries may no longer read.
    """

    heads: dict = field(default_factory=dict)
    query_start: int = 0
    keys: torch.Tensor | None = None


class KnockoutState:
    """The blocks of the pass in progress; empty outside `active`."""

    def __init__(self):
        self.blocks = None

    @contextmanager
    def active(self, blocks):
        self.blocks = blocks if blocks is not None and blocks.heads else None
        try:
            yield
        finally:
            self.blocks = None


STATE = KnockoutState()


def block_mask(attention_mask, n_heads, heads, query_positions, query_start, keys):
    """The additive mask [batch, heads, queries, keys] with the blocked entries at the dtype minimum."""
    batch, _, n_queries, n_keys = attention_mask.shape
    mask = attention_mask.expand(batch, n_heads, n_queries, n_keys).clone()
    rows = torch.nonzero(query_positions >= query_start).flatten()
    if rows.numel() == 0:
        return mask
    head_index = torch.arange(n_heads) if heads is None else torch.as_tensor(heads)
    head_index = head_index.to(mask.device)
    keys = keys.to(mask.device)
    keys = keys[keys < n_keys]
    blocked = torch.zeros(n_heads, n_queries, n_keys, dtype=torch.bool, device=mask.device)
    blocked[head_index[:, None, None], rows[None, :, None], keys[None, None, :]] = True
    return mask.masked_fill(blocked.unsqueeze(0), torch.finfo(mask.dtype).min)


def knockout_attention(
    module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs
):
    """SDPA attention; for the layers in `STATE.blocks`, with the blocked entries masked out."""
    blocks = STATE.blocks
    layer = getattr(module, "layer_idx", None)
    if blocks is not None and layer in blocks.heads:
        n_queries, n_keys = query.shape[2], key.shape[2]
        if attention_mask is None:  # the eager mask function always gives one; keep a safe fallback
            causal = torch.ones(n_queries, n_keys, dtype=torch.bool, device=query.device).tril(
                n_keys - n_queries
            )
            attention_mask = torch.zeros(
                1, 1, n_queries, n_keys, dtype=query.dtype, device=query.device
            )
            attention_mask = attention_mask.masked_fill(~causal, torch.finfo(query.dtype).min)
        # With a cache, the queries are the last n_queries of the n_keys positions (no left padding).
        query_positions = torch.arange(n_keys - n_queries, n_keys, device=query.device)
        attention_mask = block_mask(
            attention_mask[:, :, :, :n_keys],
            query.shape[1],
            blocks.heads[layer],
            query_positions,
            blocks.query_start,
            blocks.keys,
        )
    return sdpa_attention_forward(
        module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs
    )


def install(language_model):
    """Register the knockout attention and set it on the language model (a `PreTrainedModel`)."""
    AttentionInterface.register(IMPLEMENTATION, knockout_attention)
    AttentionMaskInterface.register(IMPLEMENTATION, eager_mask)
    language_model.set_attn_implementation(IMPLEMENTATION)
    if language_model.config._attn_implementation != IMPLEMENTATION:
        raise RuntimeError(
            f"attention is {language_model.config._attn_implementation!r}, not the knockout"
        )
    return STATE


def text_pieces(text, task, condition):
    """The parts of the MCR-Bench text, in the order they appear in the prompt."""
    if condition == "neutral":  # the neutral text is the question alone
        return {"question": text}
    description, question = split_prompt(text, task)
    return {"preamble": PROMPT_PREFIX, "description": description, "question": question}


def segment_labels(tokenizer, input_ids, text, task, condition, audio_token_id):
    """One segment name per prompt position, as in Section 5.1 of the interpretability notebook."""
    ids = [int(token) for token in input_ids]
    marker_ids = tokenizer.convert_tokens_to_ids(["<|audio_bos|>", "<|audio_eos|>"])
    pieces = [tokenizer.decode([token]) for token in ids]
    lengths = np.array([len(piece) for piece in pieces])
    ends = np.cumsum(lengths)
    starts = ends - lengths
    glued = "".join(pieces)

    labels = np.array(["template"] * len(ids), dtype=object)
    audio_like = [
        i for i, token in enumerate(ids) if token in marker_ids or token == audio_token_id
    ]
    cursor = int(ends[max(audio_like)]) if audio_like else 0
    spans = {}
    for name, piece in text_pieces(text, task, condition).items():
        start = glued.find(piece, cursor)
        if start < 0:
            raise ValueError(f"{task} {condition}: {name} not found in the prompt")
        spans[name] = (start, start + len(piece))
        cursor = start + len(piece)
    # A token that crosses a boundary (" More" after "Description:") goes to the description.
    for name in ("description", "question", "preamble"):
        if name in spans:
            low, high = spans[name]
            touches = (starts < high) & (ends > low) & (labels == "template")
            labels[touches] = name
    labels[np.isin(ids, marker_ids)] = "audio_markers"
    labels[np.array(ids) == audio_token_id] = "audio"
    labels[0] = "first"
    return labels


@torch.inference_mode()
def prefix_cache(model, prompt_inputs, prefix_length):
    """The attention cache of the first `prefix_length` prompt positions (audio included)."""
    inputs = {key: value.to(model.device) for key, value in prompt_inputs.items()}
    inputs["input_ids"] = inputs["input_ids"][:, :prefix_length]
    inputs["attention_mask"] = inputs["attention_mask"][:, :prefix_length]
    with STATE.active(None):
        out = model.model(**inputs, use_cache=True)
    return out.past_key_values


@torch.inference_mode()
def score_from_prefix(
    model, prompt_inputs, cache, prefix_length, candidates, end_token_id, blocks=None, max_batch=4
):
    """Scores [n_candidates, 2] of all candidates, running only the prompt after the prefix.

    The cache of the prefix is copied, so one prefix serves every set of blocks. Blocks must not
    touch queries inside the prefix (`blocks.query_start >= prefix_length`); those positions were
    computed without them. The candidates run `max_batch` at a time: each one needs its own copy
    of the prompt's cache, and 14 copies of a 30 s prompt do not fit in 12 GB.
    """
    if blocks is not None and blocks.heads and blocks.query_start < prefix_length:
        raise ValueError("the blocks start inside the cached prefix")
    input_ids = prompt_inputs["input_ids"].to(model.device)
    attention_mask = prompt_inputs["attention_mask"].to(model.device)
    tail, tail_mask = candidate_tails(candidates, end_token_id)
    tail, tail_mask = tail.to(model.device), tail_mask.to(model.device)
    with STATE.active(blocks):
        out = model.model(
            input_ids=input_ids[:, prefix_length:],
            attention_mask=attention_mask,
            past_key_values=copy.deepcopy(cache),
            use_cache=True,
        )
        first = torch.log_softmax(model.lm_head(out.last_hidden_state[:, -1, :]).float(), dim=-1)[0]
        rest_rows = []
        for start in range(0, len(candidates), max_batch):
            rows = slice(start, min(start + max_batch, len(candidates)))
            batch = rows.stop - rows.start
            chunk_cache = copy.deepcopy(out.past_key_values)
            chunk_cache.batch_repeat_interleave(batch)
            step = model.model(
                input_ids=tail[rows, :-1],
                attention_mask=torch.cat(
                    [attention_mask.repeat(batch, 1), tail_mask[rows, :-1]], dim=1
                ),
                past_key_values=chunk_cache,
                use_cache=True,
            )
            rest = torch.log_softmax(model.lm_head(step.last_hidden_state).float(), dim=-1)
            rest_rows.append(rest.gather(-1, tail[rows, 1:].unsqueeze(-1)).squeeze(-1))
            del chunk_cache, step, rest
    token_logprobs = torch.cat([first[tail[:, 0]].unsqueeze(1), torch.cat(rest_rows, dim=0)], dim=1)
    return sum_candidate_logprobs(token_logprobs, candidates).cpu()
