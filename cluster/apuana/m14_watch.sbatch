#!/bin/bash
#SBATCH --job-name=lwim-m14-watch
#SBATCH --partition=short-simple
#SBATCH --gres=gpu:1                      # any whole GPU of 24 GB or more: one bf16 model, batch 1
#SBATCH --exclude=cluster-node6           # node6: MIG slices
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=cluster/apuana/logs/%x-%j.out

# The watch on the VSC answers (D49) of model M14 (D55), in a job of its own: the training holds
# both GPUs of its node. Submit it from the same folder as cluster/apuana/m14_full.sbatch, to
# start once the training job has started (TRAIN_JOB is required):
#     TRAIN=$(sbatch --parsable cluster/apuana/m14_full.sbatch)
#     TRAIN_JOB=$TRAIN sbatch --dependency=after:$TRAIN cluster/apuana/m14_watch.sbatch
#
# The training job publishes what to watch in outputs/ft/M14.current (its job id, RUN and TAG)
# just before its long run; the watch waits for that file with TRAIN_JOB's id, so the two jobs
# always look at the same folder. Then, in a loop: every complete periodic checkpoint
# (checkpoint-<step>/ with checkpoint_complete.json, written last by FullCheckpointCallback) not
# yet scored is scored on data/ft/v6/dev_vsc_watch.jsonl (the validation of v7 is that of v6),
# and the mean probability mass outside the six VSC labels goes to outputs/ft/<RUN>/watch/<step>.txt.
# The watch fails closed: above the limit, when a round cannot be run or read, or when Slurm
# cannot be asked about the training job for WATCH_UNKNOWN_MIN minutes, it creates the stop file
# outputs/ft/<RUN>/STOP, and train_ft.py (--stop-file) stops both processes at the next step.
# A checkpoint the training rotated away before it was scored is recorded as skipped. Every
# loop touches outputs/ft/<RUN>/watch/heartbeat, which the training job checks.
# The loop ends when every checkpoint is scored and final/train_end.json exists, or when the
# training job has left the queue (three answers in a row); then without train_end.json the
# watch writes STOP too, which is harmless (an unfinished full run cannot be used or resumed).
#
# Knobs: TRAIN_JOB (required), WATCH_LIMIT=10 (percent), POLL_S=60, WATCH_UNKNOWN_MIN=30.

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
NODE="${SLURMD_NODENAME:-$(hostname 2>/dev/null || echo unknown)}"
echo "job ${SLURM_JOB_ID:-?} | node $NODE | partition ${SLURM_JOB_PARTITION:-?} | $(date '+%F %T')"
[[ -f SOURCE.txt ]] && sed 's/^/source | /' SOURCE.txt

TRAIN_JOB="${TRAIN_JOB:-}"
WATCH_LIMIT="${WATCH_LIMIT:-10}"
POLL_S="${POLL_S:-60}"
WATCH_UNKNOWN_MIN="${WATCH_UNKNOWN_MIN:-30}"
POINTER=outputs/ft/M14.current
WATCH_ITEMS=data/ft/v6/dev_vsc_watch.jsonl
[[ "$TRAIN_JOB" =~ ^[0-9]+$ ]] || { echo "ERROR: set TRAIN_JOB to the training job id"; exit 1; }

export HF_HOME="${HF_HOME:-${SCRATCH:-$HOME/.cache}/huggingface}"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
# shellcheck disable=SC1091
source .venv/bin/activate
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || echo "WARNING: nvidia-smi failed"

# train_state sets STATE to "running", "gone" (three successful empty answers in a row) or
# "unknown" (squeue failed). It must not run in a subshell: it keeps counters between calls.
GONE_COUNT=0
UNKNOWN_SINCE=""
STATE=running
train_state() {
    local out status
    out="$(squeue -h -j "$TRAIN_JOB" -o %T 2>&1)"
    status=$?
    if [[ "$status" -eq 0 && -n "$out" ]]; then
        GONE_COUNT=0; UNKNOWN_SINCE=""; STATE=running; return
    fi
    if [[ "$status" -eq 0 || "$out" == *"Invalid job id"* ]]; then
        UNKNOWN_SINCE=""; GONE_COUNT=$(( GONE_COUNT + 1 ))
        if [[ "$GONE_COUNT" -ge 3 ]]; then STATE=gone; else STATE=running; fi
        return
    fi
    [[ -n "$UNKNOWN_SINCE" ]] || UNKNOWN_SINCE=$(date +%s)
    STATE=unknown
}
unknown_too_long() {
    [[ -n "$UNKNOWN_SINCE" ]] && (( $(date +%s) - UNKNOWN_SINCE > 60 * WATCH_UNKNOWN_MIN ))
}

# --- the training job's run ---------------------------------------------------------
echo "waiting for $POINTER of job $TRAIN_JOB | $(date '+%F %T')"
RUN="" TAG=""
while true; do
    if [[ -f "$POINTER" ]]; then
        read -r job RUN TAG < "$POINTER"
        [[ "$job" == "$TRAIN_JOB" && -n "$RUN" && -n "$TAG" ]] && break
    fi
    train_state
    if [[ "$STATE" == gone ]]; then
        echo "the training job $TRAIN_JOB left the queue before its long run: nothing to watch | $(date '+%F %T')"
        exit 0
    fi
    unknown_too_long && { echo "ERROR: Slurm did not answer for ${WATCH_UNKNOWN_MIN} min before the long run"; exit 1; }
    sleep "$POLL_S"
done
OUT="outputs/ft/$RUN"
STOP="$OUT/STOP"
RESULTS="$OUT/watch"
mkdir -p "$RESULTS"
echo "watching $OUT (tag $TAG, limit ${WATCH_LIMIT}%) | $(date '+%F %T')"

stop_training() {  # REASON
    echo "VSC WATCH STOPS THE TRAINING: $1 | $(date '+%F %T')"
    echo "$1" > "$STOP"
}

if [[ ! -f "$WATCH_ITEMS" ]]; then
    stop_training "$WATCH_ITEMS not found"; exit 4
fi
if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    stop_training "torch cannot use the GPU of the watch job"; exit 4
fi

outside() {  # RUN_DIR: mean percent of the probability mass outside the six VSC labels
    python - "$1" <<'PY'
import sys
import numpy as np
from lwim.eval.e2_rule import mass_outside
print(f"{float(mass_outside(np.load(sys.argv[1] + '/VSC/neutral/scores.npy')).mean()):.2f}")
PY
}

score() {  # STEP: the watch round of checkpoint-STEP; 0 below the limit, 3 above, 1 on errors
    local step="$1" ckpt="$OUT/checkpoint-$1" tag="${TAG}_ckpt$1_dev_vsc_watch" value
    local run="outputs/runs/DEV_bf16_$tag"   # run_inference.py names the folder DEV_<precision>_<tag>
    python scripts/run_inference.py --round DEV --precision bf16 --out outputs/runs \
        --items "$WATCH_ITEMS" --tag "$tag" --checkpoint "$ckpt" || return 1
    [[ -f "$run/VSC/neutral/scores.npy" ]] || { echo "ERROR: $run has no scores"; return 1; }
    value="$(outside "$run")" || return 1
    [[ "$value" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "ERROR: unreadable value '$value'"; return 1; }
    echo "$value" > "$RESULTS/$step.txt"
    echo "vsc watch | checkpoint $step | ${value}% of the mass outside the VSC labels (limit ${WATCH_LIMIT}%) | $(date '+%F %T')"
    python -c "import sys; sys.exit(0 if float('$value') <= $WATCH_LIMIT else 3)"
}

while true; do
    touch "$RESULTS/heartbeat"
    for marker in "$OUT"/checkpoint-*/checkpoint_complete.json; do
        [[ -f "$marker" ]] || continue
        folder="$(dirname "$marker")"
        step="${folder##*checkpoint-}"
        [[ "$step" =~ ^[0-9]+$ && ! -f "$RESULTS/$step.txt" ]] || continue
        status=0
        score "$step" || status=$?
        if [[ "$status" -eq 3 ]]; then
            stop_training "checkpoint $step is above ${WATCH_LIMIT}%"; exit 3
        elif [[ "$status" -ne 0 ]]; then
            if [[ ! -d "$folder" ]]; then
                echo "skipped" > "$RESULTS/$step.txt"
                echo "vsc watch | checkpoint $step | skipped: rotated away before it was scored"
                continue
            fi
            stop_training "the watch round of checkpoint $step failed (status $status)"; exit 4
        fi
        touch "$RESULTS/heartbeat"
    done
    pending=0
    for marker in "$OUT"/checkpoint-*/checkpoint_complete.json; do
        [[ -f "$marker" ]] || continue
        step="$(dirname "$marker")"; step="${step##*checkpoint-}"
        [[ -f "$RESULTS/$step.txt" ]] || pending=1
    done
    if [[ -f "$OUT/final/train_end.json" && "$pending" -eq 0 ]]; then
        echo "the training wrote final/train_end.json and every checkpoint is scored: the watch ends | $(date '+%F %T')"
        exit 0
    fi
    train_state
    if [[ "$STATE" == gone && ! -f "$OUT/final/train_end.json" ]]; then
        stop_training "the training job $TRAIN_JOB left the queue without final/train_end.json"; exit 0
    fi
    if unknown_too_long; then
        stop_training "Slurm did not answer about job $TRAIN_JOB for ${WATCH_UNKNOWN_MIN} min"; exit 4
    fi
    sleep "$POLL_S"
done
