"""Prompt construction.

Wraps the MCR-Bench prompt text and the audio in the processor's chat template (ChatML,
audio placed before the text in the user turn, as in the model card example). Supports:
    - the base prompts released with MCR-Bench (neutral, faithful, adversarial, irrelevant);
    - mitigation variants from Appendix B of the base paper (CoT, Audio Priority,
      Bias Awareness), appended to the user text;
    - text-only prompts (no audio) for the style control (run R3);
    - silenced-audio prompts for the optional contrastive decoding run (R5).
"""
