"""Style controls for the conflict probe (hypothesis H1).

    1. Text-only probe: same prompts without audio (run R3). If it matches the audio probe,
       the signal comes from the text, not from the audio-text conflict.
    2. Audio-swap probe: fixed faithful text with a matching or a swapped audio (runs R1
       and R4, SER and VSC). Text is identical across labels.

Also computes the text-only lower bounds documented in `docs/dados-mcr-bench.md`
(class word only, negation only) as reference lines for the plots.
"""
