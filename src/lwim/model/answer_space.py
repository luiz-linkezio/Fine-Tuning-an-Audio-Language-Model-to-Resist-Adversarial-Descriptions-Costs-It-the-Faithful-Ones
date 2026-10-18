"""Closed answer sets and candidate scoring (z_AT and z_A of the arbitration rule).

Several answers span more than one token, and in VSC "Sigh" and "Sneeze" share their first
token, so first-token logits are not enough (pending decision P05, option b). Each candidate
is scored by teacher forcing: the prompt followed by the candidate's tokens and the end-of-turn
token. The prompt runs once; the candidates run as one batch on top of its attention cache.

The spelling the model would use is not fixed (it answers "Neutral" as often as "neutral"),
and the decision on spelling is still open. So every answer is scored in two spellings, the
one of the data and the one with the first letter's case flipped, and for each the sum of the
answer's token log-probabilities and, separately, the log-probability of the end-of-turn token
after it. Which combination becomes z is decided offline.

Score array of one item: float32 [n_answers, 2 spellings, 2 parts], parts = (answer, end).
"""

import torch

END_OF_TURN = "<|im_end|>"
SPELLINGS = ("as_in_data", "case_flipped")
PARTS = ("answer", "end")


def flip_first_letter(text):
    """The text with the case of its first letter swapped ("Sigh" -> "sigh", "yes" -> "Yes")."""
    return text[:1].swapcase() + text[1:]


def spellings(answer):
    """The two spellings of an answer, in the order of SPELLINGS."""
    return [answer, flip_first_letter(answer)]


def candidate_token_ids(tokenizer, answers):
    """Token ids of every (answer, spelling), flattened answer-major: [a0s0, a0s1, a1s0, ...]."""
    return [
        tokenizer(text, add_special_tokens=False)["input_ids"]
        for answer in answers
        for text in spellings(answer)
    ]


def candidate_tails(candidates, end_token_id):
    """[n_candidates, width] token ids: each candidate's tokens, then the end token, right-padded.

    Also returns the mask of the real tokens. Padding repeats the end token and comes after
    every real token of its row, so it never changes their positions or their scores.
    """
    width = max(len(ids) for ids in candidates) + 1
    tail = torch.full((len(candidates), width), end_token_id, dtype=torch.long)
    mask = torch.zeros((len(candidates), width), dtype=torch.long)
    for row, ids in enumerate(candidates):
        tail[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        mask[row, : len(ids) + 1] = 1
    return tail, mask


def sum_candidate_logprobs(token_logprobs, candidates):
    """[n_candidates, 2]: summed log-probabilities of the answer tokens, and of the end token.

    `token_logprobs[k, t]` is the log-probability of the t-th tail token of candidate k.
    """
    rows = []
    for row, ids in enumerate(candidates):
        rows.append(
            torch.stack([token_logprobs[row, : len(ids)].sum(), token_logprobs[row, len(ids)]])
        )
    return torch.stack(rows)


@torch.inference_mode()
def score_candidates(model, prompt_inputs, candidates, end_token_id, return_hidden=False):
    """Scores of all candidates for one prompt, and optionally its last-prompt-token states.

    The prompt (with its audio) goes through the model once; its attention cache is then
    copied once per candidate and the candidates' tokens run as one batch on top of it.

    Returns (scores [n_candidates, 2] float32 on the CPU, hidden [layers + 1, d] float32 or None).
    The hidden states are those of the last prompt position, the same vectors that
    `last_prompt_hidden` of the reproduction notebook stores.
    """
    inputs = {key: value.to(model.device) for key, value in prompt_inputs.items()}
    tail, tail_mask = candidate_tails(candidates, end_token_id)
    tail, tail_mask = tail.to(model.device), tail_mask.to(model.device)
    batch = len(candidates)

    out = model.model(**inputs, use_cache=True, output_hidden_states=return_hidden)
    hidden = None
    if return_hidden:
        hidden = torch.stack([layer[0, -1, :] for layer in out.hidden_states]).float().cpu()
    # The last prompt position predicts the first tail token, the same for every candidate.
    first = torch.log_softmax(model.lm_head(out.last_hidden_state[:, -1, :]).float(), dim=-1)[0]
    token_logprobs = [first[tail[:, 0]].unsqueeze(1)]

    # Tail tokens 0 .. width-2 on top of the copied cache predict tail tokens 1 .. width-1.
    cache = out.past_key_values
    cache.batch_repeat_interleave(batch)
    attention_mask = torch.cat(
        [inputs["attention_mask"].repeat(batch, 1), tail_mask[:, :-1]], dim=1
    )
    step = model.model(
        input_ids=tail[:, :-1], attention_mask=attention_mask, past_key_values=cache, use_cache=True
    )
    rest = torch.log_softmax(model.lm_head(step.last_hidden_state).float(), dim=-1)
    token_logprobs.append(rest.gather(-1, tail[:, 1:].unsqueeze(-1)).squeeze(-1))
    scores = sum_candidate_logprobs(torch.cat(token_logprobs, dim=1), candidates).cpu()
    return scores, hidden


def reshape_scores(flat_scores, n_answers):
    """[n_answers * 2, 2] (answer-major, as in `candidate_token_ids`) -> [n_answers, 2, 2]."""
    return flat_scores.reshape(n_answers, len(SPELLINGS), len(PARTS))
