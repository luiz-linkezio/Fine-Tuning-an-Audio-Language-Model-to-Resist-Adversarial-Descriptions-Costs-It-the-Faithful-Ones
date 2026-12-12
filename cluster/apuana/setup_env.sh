#!/usr/bin/env bash
# Prepare the project folder on an Apuana LOGIN node (not inside a job):
#   1. install uv in ~/.local/bin if it is missing;
#   2. create .venv from uv.lock (Python 3.12 is downloaded by uv itself);
#   3. add nbconvert and ipykernel, which run the notebook without a browser;
#   4. download Qwen2-Audio-7B-Instruct at the pinned revision into $SCRATCH,
#      because compute nodes may have no internet and jobs run with HF_HUB_OFFLINE=1.
# Safe to run again: every step skips what is already done.
#     cd ~/listen-when-it-matters && bash cluster/apuana/setup_env.sh

set -euo pipefail
cd "$(dirname "$0")/../.."

MODEL_ID="Qwen/Qwen2-Audio-7B-Instruct"
REVISION="0a095220c30b7b31434169c3086508ef3ea5bf0a"   # same as REVISION in src/lwim/model/loader.py

# The docs describe a $SCRATCH file system, but on 2026-10-15 it did not exist:
# $SCRATCH was unset and everything lives in the NFS home (/home/CIN). Use it
# when it appears; until then the caches stay in ~/.cache.
CACHE_BASE="${SCRATCH:-$HOME/.cache}"
export HF_HOME="${HF_HOME:-$CACHE_BASE/huggingface}"
if [[ -n "${SCRATCH:-}" ]]; then
    export UV_CACHE_DIR="${UV_CACHE_DIR:-$SCRATCH/uv-cache}"
    export UV_LINK_MODE=copy   # cache and venv on different file systems
fi

if ! command -v uv >/dev/null 2>&1; then
    export PATH="$HOME/.local/bin:$PATH"
fi
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
echo "uv $(uv --version) | HF_HOME=$HF_HOME | UV_CACHE_DIR=${UV_CACHE_DIR:-default}"

# --frozen: install exactly what uv.lock says, never re-resolve on the cluster.
# No extras: bitsandbytes (extra "local") is only for 4-bit runs on the 12 GB GPU.
uv sync --frozen
uv pip install --python .venv/bin/python nbconvert ipykernel

.venv/bin/python - <<'PY'
import sys, peft, torch, transformers
print(f"python {sys.version.split()[0]} | torch {torch.__version__} (CUDA {torch.version.cuda}) "
      f"| transformers {transformers.__version__} | peft {peft.__version__}")
# get_arch_list() is empty without a visible GPU (always the case on the login
# node), so read the compiled arch flags directly.
archs = torch._C._cuda_getArchFlags() if torch.version.cuda else ""
print("archs in this torch build:", archs or "none (CPU-only build!)")
PY

.venv/bin/hf download "$MODEL_ID" --revision "$REVISION"

mkdir -p cluster/apuana/logs outputs
echo "environment ready. Submit with: sbatch cluster/apuana/run_reproduction.sbatch"
echo "fine-tuning: cluster/apuana/train_ft.sbatch and eval_ft.sbatch (usage in their headers)"
