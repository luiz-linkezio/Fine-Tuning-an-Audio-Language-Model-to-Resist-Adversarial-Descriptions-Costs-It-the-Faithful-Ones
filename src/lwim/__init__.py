"""Listen When It Matters: text bias in Qwen2-Audio, measured, located and trained against.

Package layout:
    data         MCR-Bench loading, audio-grouped splits, audio-swap pairs, MELD label check.
    model        Qwen2-Audio loading (bf16 or 4-bit), prompt building, closed answer sets.
    inference    Single-pass runner that stores generations, answer scores and hidden states.
    eval         Answer parsing and MCR-Bench metrics; paired validation, balanced general
                 evaluation, lie pairs and the selection rules of the fine-tuned models.
    ft           Fine-tuning: training sources, leakage guard, text banks, item recipes v1 to
                 v6, audio degradation, spoken descriptions, targets, collator, answer-only
                 loss, LoRA and full-model setup.
    interp       Interpretability: attention knockout and the description-form variants.
    probes       Per-layer linear conflict probes on saved hidden states.

eval and probes run offline on saved files and do not need a GPU.
"""
