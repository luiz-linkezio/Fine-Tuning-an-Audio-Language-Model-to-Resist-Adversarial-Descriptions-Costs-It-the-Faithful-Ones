#!/usr/bin/env bash
# Create the Python environment on Apuana.
#
# TODO: verify on the cluster before first use (docs/decisoes.md, P11 and P12):
#   - whether uv is available or must be installed in the home directory;
#   - which modules (CUDA, Python) must be loaded;
#   - whether the CUDA driver supports torch cu128 wheels;
#   - where the Hugging Face cache should live (quota of the home directory).
set -euo pipefail

# export HF_HOME=TODO/path/with/enough/space
# module load TODO

uv sync
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
