"""Conflict-gated arbitration rule.

    z = (1 - lambda) * z_AT + lambda * z_A

z_AT are the candidate scores with audio and text, z_A the scores with audio only (the
neutral condition of the same item) and p the probe's conflict probability.
    soft:   lambda = p
    binary: lambda = 1 if p > tau else 0
The answer is the argmax of z over the closed answer set. Also reports the fraction of
items with p > tau, which is the fraction that would need the extra audio-only pass.
"""
