"""Single-pass inference runner.

For each (task, condition, prompt variant) it runs the model once per item and collects:
    - the generated answer (greedy decoding, pending decision P04);
    - log-probabilities of every candidate answer (see `model.answer_space`);
    - hidden states of the last prompt token for every layer (embedding output included);
    - the maximum probability of the first generated token (confidence analysis);
    - prompt length and wall-clock latency.

Supports resuming an interrupted run by skipping item ids already written.
"""
