"""Load Qwen2-Audio-7B-Instruct and its processor.

Two modes, selected by config:
    - bf16 for the final experiments (cluster GPU with 24 GB or more);
    - 4-bit quantisation for local development on the 12 GB RTX 5070.

Records the model revision, dtype, quantisation settings and device in the run manifest.
Also reports the number of decoder layers and hidden size read from the loaded config,
since the published `config.json` does not state them explicitly.
"""
