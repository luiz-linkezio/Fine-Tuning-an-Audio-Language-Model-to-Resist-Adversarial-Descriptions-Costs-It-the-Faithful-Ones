#!/bin/bash
#SBATCH --job-name=lwim-repro
#SBATCH --partition=short-simple          # half node, 2 days, priority 100
#SBATCH --gres=gpu:1                      # the notebook is sequential: one GPU
#SBATCH --exclude=cluster-node[1-6]       # "large" tier: A100 80G (node7/9), L40S 48G (node8), PRO 6000 96G (node10)
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8                 # audio decoding (librosa) and the sklearn sections
#SBATCH --mem=48G                         # bf16 checkpoint (~16 GB) passes through host RAM
#SBATCH --time=08:00:00                   # ~3.5 h for the whole notebook on the local RTX 5070 in 4 bits (2026-10-11)
#SBATCH --output=cluster/apuana/logs/%x-%j.out

# Run notebooks/reproduction.ipynb headless on one GPU, in bf16, and keep the
# executed copy next to the results. Submit from the project folder:
#     sbatch cluster/apuana/run_reproduction.sbatch
#
# Knobs (environment variables):
#     PRECISION=bf16|4bit|4bit-audio-bf16   default bf16 (4-bit needs bitsandbytes, not installed here)
#     LIMIT=20                              items per task, for a smoke test (outputs go to *_n20)
#     MIN_VRAM_GB=40                        abort if the GPU we got is smaller
# Smoke test on any GPU of 24 GB or more:
#     LIMIT=20 MIN_VRAM_GB=20 sbatch --exclude=cluster-node6 --time=00:40:00 cluster/apuana/run_reproduction.sbatch
#
# The notebook resumes by itself: records.jsonl and hidden.npy are written item by
# item and skipped on the next run. A preempted or timed-out job is resubmitted as is.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

NODE="${SLURMD_NODENAME:-$(hostname 2>/dev/null || echo unknown)}"
echo "job ${SLURM_JOB_ID:-?} | node $NODE | partition ${SLURM_JOB_PARTITION:-?} | $(date '+%F %T')"
[[ -f SOURCE.txt ]] && sed 's/^/source | /' SOURCE.txt

PRECISION="${PRECISION:-bf16}"
LIMIT="${LIMIT:-}"
MIN_VRAM_GB="${MIN_VRAM_GB:-40}"
VENV="${VENV:-$SLURM_SUBMIT_DIR/.venv}"
export HF_HOME="${HF_HOME:-${SCRATCH:-$HOME/.cache}/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}"

# --- environment and GPU guards -------------------------------------------------
if [[ ! -f "$VENV/bin/activate" ]]; then
    echo "ERROR: no environment at $VENV. On the login node: bash cluster/apuana/setup_env.sh"
    exit 1
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
command -v python >/dev/null 2>&1 || { echo "ERROR: python not on PATH (folder moved after uv sync?)"; exit 1; }
command -v jupyter >/dev/null 2>&1 || { echo "ERROR: nbconvert missing. Run cluster/apuana/setup_env.sh again"; exit 1; }

nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || echo "WARNING: nvidia-smi failed"
if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "ERROR: torch cannot use the GPU (it would run on CPU)."
    python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'archs', torch.cuda.get_arch_list())" || true
    exit 1
fi
VRAM_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null \
          | sort -n | head -1 | awk '{print int($1/1024)}')
if [[ "$VRAM_GB" =~ ^[0-9]+$ ]] && [[ "$VRAM_GB" -lt "$MIN_VRAM_GB" ]]; then
    echo "ERROR: got a ${VRAM_GB} GB GPU, below MIN_VRAM_GB=${MIN_VRAM_GB}."
    exit 1
fi
if ! python -c "
from transformers import AutoConfig
AutoConfig.from_pretrained('Qwen/Qwen2-Audio-7B-Instruct', revision='0a095220c30b7b31434169c3086508ef3ea5bf0a')
" >/dev/null 2>&1; then
    echo "ERROR: the model is not in HF_HOME=$HF_HOME. On the login node: bash cluster/apuana/setup_env.sh"
    exit 1
fi

# --- data on the node's local disk (fastest storage, wiped at the end of the job)
DATA_SRC="$SLURM_SUBMIT_DIR/data/MCR-Bench"
if [[ -n "${SLURM_TMPDIR:-}" && -d "$SLURM_TMPDIR" ]]; then
    rsync -a "$DATA_SRC/" "$SLURM_TMPDIR/MCR-Bench/"
    export MCR_BENCH_ROOT="$SLURM_TMPDIR/MCR-Bench"
else
    export MCR_BENCH_ROOT="$DATA_SRC"
fi
echo "data: $MCR_BENCH_ROOT | HF_HOME=$HF_HOME | precision $PRECISION | limit ${LIMIT:-all}"

# --- notebook with this job's settings -------------------------------------------
# The notebook hardcodes PRECISION and LIMIT. Rewrite those two lines in a copy, and
# fail if they are not found exactly once, rather than run with the wrong settings.
TAG="${PRECISION}${LIMIT:+_n$LIMIT}"
PARAM_NB="notebooks/reproduction_${TAG}.ipynb"
python - "$PRECISION" "$LIMIT" "$PARAM_NB" <<'PY'
import json, re, sys
precision, limit, out = sys.argv[1], sys.argv[2], sys.argv[3]
nb = json.load(open("notebooks/reproduction.ipynb"))
rules = {
    r'^PRECISION = "[^"]*"': f'PRECISION = "{precision}"',
    r"^LIMIT = \S+": f"LIMIT = {limit or None}",
}
for pattern, value in rules.items():
    hits = 0
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        lines = "".join(cell["source"]).split("\n")
        for i, line in enumerate(lines):
            if re.match(pattern, line):
                lines[i] = re.sub(pattern, value, line)
                hits += 1
        cell["source"] = "\n".join(lines)
    if hits != 1:
        sys.exit(f"ERROR: expected one line matching {pattern!r} in the notebook, found {hits}")
json.dump(nb, open(out, "w"), indent=1)
print("parameters written to", out)
PY

mkdir -p outputs/notebooks
EXECUTED="reproduction_${TAG}_${SLURM_JOB_ID:-local}.ipynb"
# timeout=-1: a cell may run for hours (the inference loops). The kernel's working
# directory is notebooks/, and the notebook finds the project root from there.
status=0
jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=-1 \
    --ExecutePreprocessor.kernel_name=python3 \
    --output-dir outputs/notebooks --output "$EXECUTED" \
    "$PARAM_NB" || status=$?

echo "executed notebook: outputs/notebooks/$EXECUTED (exit $status) | $(date '+%F %T')"
du -sh outputs/runs/repro_"${PRECISION}"_* 2>/dev/null || true
exit "$status"
