"""Reference methods computed offline from saved scores.

    base:          argmax of z_AT (lambda = 0)
    always_audio:  argmax of z_A (lambda = 1 for every item)
    oracle:        lambda = true conflict label (upper bound for the gating)
    vcd:           optional contrastive decoding between real and silenced audio (run R5)

Prompting baselines come from run R2; the LoRA fine-tuning numbers are the values
reported in Table 4 of the base paper and live in `reporting`.
"""
