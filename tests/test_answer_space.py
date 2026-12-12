"""Tests for `lwim.model.answer_space` that need no model: spellings, the candidate tails and
the summing of token log-probabilities.
"""

import torch

from lwim.model.answer_space import (
    candidate_tails,
    flip_first_letter,
    spellings,
    sum_candidate_logprobs,
)


def test_spellings():
    assert spellings("Sigh") == ["Sigh", "sigh"]
    assert spellings("yes") == ["yes", "Yes"]
    assert flip_first_letter("Throat clearing") == "throat clearing"


def test_candidate_tails_pad_after_the_end_token():
    tail, mask = candidate_tails([[5], [6, 7, 8]], end_token_id=0)
    assert tail.tolist() == [[5, 0, 0, 0], [6, 7, 8, 0]]
    assert mask.tolist() == [[1, 1, 0, 0], [1, 1, 1, 1]]


def test_sum_candidate_logprobs_stops_at_each_candidate():
    token_logprobs = torch.tensor([[-1.0, -0.5, -9.0, -9.0], [-1.0, -2.0, -3.0, -0.25]])
    summed = sum_candidate_logprobs(token_logprobs, [[5], [6, 7, 8]])
    assert summed.tolist() == [[-1.0, -0.5], [-6.0, -0.25]]
