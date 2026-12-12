import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from lwim.interp.knockout import STATE, Blocks, install, prefix_cache, score_from_prefix
from lwim.model.answer_space import score_candidates

N_LAYERS, N_HEADS = 3, 4


def tiny_model(implementation="sdpa"):
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=N_HEADS,
        num_key_value_heads=N_HEADS,
        max_position_embeddings=64,
        attn_implementation=implementation,
    )
    return Qwen2ForCausalLM(config).eval()


def knockout_model():
    model = tiny_model()
    install(model.model)
    return model


def last_states(model, ids, blocks=None):
    with torch.inference_mode(), STATE.active(blocks):
        return model.model(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state


IDS = torch.tensor([[1, 5, 9, 12, 7, 3, 20, 21, 30, 31]])
ALL_LAYERS = {layer: None for layer in range(N_LAYERS)}


def test_no_block_matches_sdpa():
    reference = last_states(tiny_model(), IDS)
    assert torch.allclose(last_states(knockout_model(), IDS), reference, atol=1e-5)


def test_blocked_queries_do_not_read_the_blocked_keys():
    # Keys 6 and 7 are read only by themselves and by queries 8 and 9. With queries >= 8 blocked
    # from them in every layer, positions 8 and 9 cannot depend on the tokens at 6 and 7.
    model = knockout_model()
    blocks = Blocks(heads=ALL_LAYERS, query_start=8, keys=torch.tensor([6, 7]))
    changed = IDS.clone()
    changed[0, 6:8] = torch.tensor([40, 41])
    a = last_states(model, IDS, blocks)[0, 8:]
    b = last_states(model, changed, blocks)[0, 8:]
    assert torch.allclose(a, b, atol=1e-5)
    # Without the block they do depend on them.
    assert not torch.allclose(last_states(model, IDS)[0, 8:], last_states(model, changed)[0, 8:], atol=1e-3)


def test_queries_before_the_start_are_untouched():
    model = knockout_model()
    blocks = Blocks(heads=ALL_LAYERS, query_start=8, keys=torch.tensor([6, 7]))
    assert torch.allclose(last_states(model, IDS, blocks)[0, :8], last_states(model, IDS)[0, :8], atol=1e-6)


def test_one_head_changes_the_output_and_empty_blocks_do_not():
    model = knockout_model()
    base = last_states(model, IDS)[0, -1]
    one = Blocks(heads={1: [2]}, query_start=9, keys=torch.tensor([3, 4, 5]))
    assert not torch.allclose(last_states(model, IDS, one)[0, -1], base, atol=1e-4)
    late = Blocks(heads=ALL_LAYERS, query_start=50, keys=torch.tensor([3, 4, 5]))  # no query that late
    assert torch.allclose(last_states(model, IDS, late)[0, -1], base, atol=1e-6)


CANDIDATES = [[11, 12], [13], [14, 15, 16]]
END = 2


def test_prefix_scoring_matches_full_scoring():
    model = knockout_model()
    inputs = {"input_ids": IDS, "attention_mask": torch.ones_like(IDS)}
    full, _ = score_candidates(model, inputs, CANDIDATES, END)
    cache = prefix_cache(model, inputs, prefix_length=6)
    split = score_from_prefix(model, inputs, cache, 6, CANDIDATES, END)
    assert torch.allclose(split, full, atol=1e-4)
    # The cache is copied: a second call gives the same scores.
    assert torch.allclose(score_from_prefix(model, inputs, cache, 6, CANDIDATES, END), split, atol=1e-6)
    # Candidates in smaller groups give the same scores.
    one_by_one = score_from_prefix(model, inputs, cache, 6, CANDIDATES, END, max_batch=1)
    assert torch.allclose(one_by_one, split, atol=1e-4)


def test_blocks_reach_the_candidate_tokens():
    # Block every head from the last prompt position on: the candidates' own tokens are blocked too,
    # so changing the hidden keys leaves every candidate score unchanged.
    model = knockout_model()
    blocks = Blocks(heads=ALL_LAYERS, query_start=IDS.shape[1] - 1, keys=torch.arange(1, IDS.shape[1] - 1))
    changed = IDS.clone()
    changed[0, 1:-1] = 50
    scores = []
    for ids in (IDS, changed):
        inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        cache = prefix_cache(model, inputs, prefix_length=ids.shape[1] - 1)
        scores.append(score_from_prefix(model, inputs, cache, ids.shape[1] - 1, CANDIDATES, END, blocks))
    assert torch.allclose(scores[0], scores[1], atol=1e-4)


def test_blocks_inside_the_prefix_are_refused():
    model = knockout_model()
    inputs = {"input_ids": IDS, "attention_mask": torch.ones_like(IDS)}
    cache = prefix_cache(model, inputs, prefix_length=6)
    with pytest.raises(ValueError):
        score_from_prefix(model, inputs, cache, 6, CANDIDATES, END, Blocks({0: None}, 5, torch.tensor([1])))
