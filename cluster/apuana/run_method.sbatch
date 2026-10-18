#!/bin/bash
#SBATCH --job-name=lwim-method
#SBATCH --partition=short-simple          # half node, 2 days, priority 100
#SBATCH --gres=gpu:1
#SBATCH --exclude=cluster-node6           # any whole GPU (node6 is the A100 cut in MIG slices)
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8                 # audio decoding (librosa)
#SBATCH --mem=48G                         # bf16 checkpoint (~16 GB) passes through host RAM
#SBATCH --time=06:00:00                   # TODO: verificar; 23,000 calls without generation (except R4)
#SBATCH --output=cluster/apuana/logs/%x-%j.out

# Inference rounds of the method on one GPU, in bf16 (lwim.inference.runner):
#   R1  candidate scores for the 4 conditions, checked against the baseline run's hidden states;
#   R3  the 3 text conditions without audio: scores and hidden states;
#   R4  SER and VSC faithful text with another class's audio: scores, hidden states, answers.
# Submit from the project folder (after cluster/apuana/push.sh and setup_env.sh):
#     sbatch cluster/apuana/run_method.sbatch
#
# Knobs (environment variables):
#     ROUNDS="R1 R3 R4"       which rounds, in this order (ROUNDS="" runs none)
#     LIMIT=5                 first N items per task, for a smoke test (outputs go to *_n5)
#     MIN_VRAM_GB=20          abort if the GPU we got is smaller (bf16 fits in a 24 GB RTX 3090)
#     CHECK=1                 first run scripts/check_scoring.py and stop if it fails
#     CHECK_DTYPES="bfloat16 float32"   dtypes of the check (float32 needs about 32 GB)
# Smoke test:
#     CHECK=1 LIMIT=5 sbatch --time=00:30:00 cluster/apuana/run_method.sbatch
# Check only, on the 80 GB A100:
#     CHECK=1 ROUNDS="" sbatch --time=00:30:00 --nodelist=cluster-node9 cluster/apuana/run_method.sbatch
#
# Every round resumes by itself: a preempted or timed-out job is resubmitted as is.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

NODE="${SLURMD_NODENAME:-$(hostname 2>/dev/null || echo unknown)}"
echo "job ${SLURM_JOB_ID:-?} | node $NODE | partition ${SLURM_JOB_PARTITION:-?} | $(date '+%F %T')"
[[ -f SOURCE.txt ]] && sed 's/^/source | /' SOURCE.txt

PRECISION=bf16
ROUNDS="${ROUNDS-R1 R3 R4}"
LIMIT="${LIMIT:-}"
MIN_VRAM_GB="${MIN_VRAM_GB:-20}"
VENV="${VENV:-$SLURM_SUBMIT_DIR/.venv}"
REFERENCE="outputs/runs/repro_${PRECISION}_greedy_base"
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
python -c "import lwim" 2>/dev/null || { echo "ERROR: package lwim not importable. Run cluster/apuana/setup_env.sh again"; exit 1; }

nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || echo "WARNING: nvidia-smi failed"
if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "ERROR: torch cannot use the GPU (it would run on CPU)."
    exit 1
fi
VRAM_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null \
          | sort -n | head -1 | awk '{print int($1/1024)}')
if [[ "$VRAM_GB" =~ ^[0-9]+$ ]] && [[ "$VRAM_GB" -lt "$MIN_VRAM_GB" ]]; then
    echo "ERROR: got a ${VRAM_GB} GB GPU, below MIN_VRAM_GB=${MIN_VRAM_GB}."
    exit 1
fi
if [[ " $ROUNDS " == *" R1 "* && ! -f "$REFERENCE/manifest.json" ]]; then
    echo "ERROR: R1 compares against $REFERENCE, which is not here (run_reproduction.sbatch makes it)."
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
echo "data: $MCR_BENCH_ROOT | HF_HOME=$HF_HOME | rounds $ROUNDS | limit ${LIMIT:-all}"

# --- the rounds --------------------------------------------------------------------
if [[ "${CHECK:-0}" == "1" ]]; then
    CHECK_FAILED=0
    for DTYPE in ${CHECK_DTYPES:-bfloat16 float32}; do
        echo "=== check_scoring $DTYPE | $(date '+%F %T')"
        python scripts/check_scoring.py --precision "$PRECISION" --dtype "$DTYPE" \
            --reference "$REFERENCE" || CHECK_FAILED=1
    done
    [[ "$CHECK_FAILED" == "0" ]] || { echo "ERROR: scoring check failed"; exit 1; }
fi
for ROUND in $ROUNDS; do
    ARGS=(--round "$ROUND" --precision "$PRECISION")
    [[ -n "$LIMIT" ]] && ARGS+=(--limit "$LIMIT")
    [[ "$ROUND" == "R1" ]] && ARGS+=(--reference "$REFERENCE")
    echo "=== $ROUND | $(date '+%F %T')"
    python scripts/run_inference.py "${ARGS[@]}"
done
echo "done | $(date '+%F %T')"
du -sh outputs/runs/R[134]_"${PRECISION}"* 2>/dev/null || true
