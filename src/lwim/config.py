"""Configuration loading.

Reads `configs/base.yaml` and merges an environment override on top
(`configs/local.yaml` for 4-bit development on the RTX 5070, `configs/apuana.yaml`
for bf16 runs on the cluster). Exposes a typed, read-only config object used by the
scripts, and serialises the resolved config into each run's `manifest.json`.
"""
