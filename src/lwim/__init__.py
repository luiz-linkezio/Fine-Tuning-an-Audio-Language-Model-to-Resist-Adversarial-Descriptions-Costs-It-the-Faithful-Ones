"""Listen When It Matters: conflict-gated arbitration to reduce text bias in audio-language models.

Package layout:
    data         MCR-Bench loading, audio-grouped splits, audio-swap control pairs.
    model        Qwen2-Audio loading (bf16 or 4-bit), prompt building, closed answer sets.
    inference    Single-pass runner that stores generations, answer scores and hidden states.
    probes       Per-layer linear probes and style controls.
    arbitration  Logit arbitration rule and reference methods (always-audio, oracle).
    eval         Answer parsing, MCR-Bench metrics, paired bootstrap.
    reporting    Tables and figures for the final report.
    ft           Fine-tuning: training sources, leakage guard, text banks, item fabrication,
                 collator, answer-only loss, LoRA and full-model setup, the v4 recipe.
    interp       Interpretability: attention knockout and the description-form variants.

probes, arbitration, eval and reporting run offline on saved files and do not need a GPU.
"""
