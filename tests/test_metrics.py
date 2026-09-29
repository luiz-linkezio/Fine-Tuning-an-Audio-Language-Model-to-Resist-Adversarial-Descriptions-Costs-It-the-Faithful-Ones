"""Tests for `lwim.eval.metrics`.

Sanity checks against the base paper: recomputing Macro and MRS from Table 1 values must
reproduce the reported numbers (Qwen2-Audio-Instruct on AQA: neutral 87.5, faithful 100.0,
adversarial 1.5, irrelevant 75.5 give Macro 59.0 and MRS 18.6). Also small hand-made cases
for both TIR variants.
"""
