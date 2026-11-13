#!/bin/bash
#SBATCH --job-name=lwim-eval-ckpts
#SBATCH --partition=short-simple          # half node, 2 days, priority 100
#SBATCH --gres=gpu:1
#SBATCH --exclude=cluster-node[1-6,8]     # "top" tier; --exclude=cluster-node6 MIN_VRAM_GB=20 widens to any whole GPU
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8                 # audio decoding (librosa)
#SBATCH --mem=32G
#SBATCH --time=08:00:00                   # set --time per submission: about 31 min per weight with generation on an A100
#SBATCH --output=cluster/apuana/logs/%x-%j.out

# DEV rounds of several saved weights of one LoRA training run, one after the other, in one job:
# the job keeps its GPU between weights instead of going back to the queue for each one.
# Submit from the project folder:
#     # the watch on the VSC answers (D49), every saved weight of run E2.1, scores only
#     RUN=E2_1_base PREFIX=E2_1 STEPS="500 1000 1500 final" ITEMS=data/ft/v6/dev_vsc_watch.jsonl \
#         sbatch --time=01:00:00 cluster/apuana/eval_ckpts.sbatch
#     # the paired validation with generated answers (D47), the even thousands and the final weights
#     RUN=E2_1_base PREFIX=E2_1 STEPS="1000 2000 final" ITEMS=data/ft/v6/dev_paired.jsonl GENERATE=1 \
#         sbatch --time=05:00:00 cluster/apuana/eval_ckpts.sbatch
#
# Knobs (environment variables):
#     RUN=<name>        the training run, outputs/ft/<RUN> (required)
#     STEPS="..."       the weights: checkpoint steps and/or "final" (required)
#     ITEMS="a b"       the items files, each scored for every weight (required)
#     PREFIX=<name>     run folders outputs/runs/DEV_bf16_<PREFIX>_ckpt<step>[_gen]_<file stem>
#                       (default RUN); "final" gives <PREFIX>_final[_gen]_<file stem>
#     GENERATE=1        also store the greedy answer of every item (the tag gets _gen)
#     MIN_VRAM_GB=40    abort if the GPU we got is smaller
# A weight whose folder is missing is skipped with a warning (the training may not have reached
# it). Every round resumes by itself: a timed-out job is resubmitted as is.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

NODE="${SLURMD_NODENAME:-$(hostname 2>/dev/null || echo unknown)}"
echo "job ${SLURM_JOB_ID:-?} | node $NODE | partition ${SLURM_JOB_PARTITION:-?} | $(date '+%F %T')"
[[ -f SOURCE.txt ]] && sed 's/^/source | /' SOURCE.txt

RUN="${RUN:-}"
STEPS="${STEPS:-}"
ITEMS="${ITEMS:-}"
PREFIX="${PREFIX:-$RUN}"
GENERATE="${GENERATE:-0}"
MIN_VRAM_GB="${MIN_VRAM_GB:-40}"
RUNS_DIR="outputs/runs"
VENV="${VENV:-$SLURM_SUBMIT_DIR/.venv}"
export HF_HOME="${HF_HOME:-${SCRATCH:-$HOME/.cache}/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}"

[[ -n "$RUN" && -n "$STEPS" && -n "$ITEMS" ]] || { echo "ERROR: RUN, STEPS and ITEMS are required."; exit 1; }
[[ -d "outputs/ft/$RUN" ]] || { echo "ERROR: outputs/ft/$RUN not found."; exit 1; }
read -r -a ITEM_FILES <<< "$ITEMS"
for file in "${ITEM_FILES[@]}"; do
    [[ -f "$file" ]] || { echo "ERROR: $file not found (push it with cluster/apuana/push.sh)"; exit 1; }
    dir="$(dirname -- "$file")"
    sha="$(sha256sum "$dir/manifest.json" 2>/dev/null | cut -d' ' -f1)" || sha=""
    echo "dataset read by this job | $dir, manifest sha256 ${sha:-not computed}"
done

if [[ ! -f "$VENV/bin/activate" ]]; then
    echo "ERROR: no environment at $VENV. On the login node: bash cluster/apuana/setup_env.sh"
    exit 1
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -c "import lwim, peft" 2>/dev/null || { echo "ERROR: lwim or peft not importable."; exit 1; }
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

SUFFIX=""
[[ "$GENERATE" == "1" ]] && SUFFIX="_gen"
for step in $STEPS; do
    if [[ "$step" == "final" ]]; then
        adapter="outputs/ft/$RUN/final"
        name="${PREFIX}_final"
    else
        adapter="outputs/ft/$RUN/checkpoint-$step"
        name="${PREFIX}_ckpt${step}"
    fi
    if [[ ! -f "$adapter/adapter_config.json" ]]; then
        echo "WARNING: $adapter/adapter_config.json not found; skipping $step"
        continue
    fi
    for file in "${ITEM_FILES[@]}"; do
        tag="${name}${SUFFIX}_$(basename "$file" .jsonl)"
        ARGS=(--round DEV --precision bf16 --out "$RUNS_DIR" --items "$file" --tag "$tag" --adapter "$adapter")
        [[ "$GENERATE" == "1" ]] && ARGS+=(--generate)
        echo "=== run_inference ${ARGS[*]} | $(date '+%F %T')"
        python scripts/run_inference.py "${ARGS[@]}"
    done
done
echo "done | $(date '+%F %T')"
