#!/bin/bash
#SBATCH --job-name=lwim-m13
#SBATCH --partition=short-simple
#SBATCH --gres=gpu:1
#SBATCH --exclude=cluster-node[1-6,8]     # a GPU of 80 GB or more: the watch and the evaluations run beside each other
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=16:00:00
#SBATCH --signal=B:USR1@600              # tell this shell 10 minutes before --time
#SBATCH --output=cluster/apuana/logs/%x-%j.out

# Model M13 (decision D53) in one allocation, so the GPU is not lost between steps:
#   1. the training (cluster/apuana/train_ft.sbatch run as a child, --support-mix, the v6 set
#      without the VocalSound anchor), with the watch on the VSC answers (D49) beside it: every
#      saved checkpoint is scored on dev_vsc_watch.jsonl, and above 10% of the probability mass
#      outside the six VSC labels the training is told to stop (SIGUSR1) and nothing else runs;
#   2. when the training ends: the MCR-Bench round (E1) of the final checkpoint beside the rounds
#      on the v6 validation (paired file, spoken control, degraded copies, with generation).
# A training stopped by its time budget leaves a checkpoint: submit this file again and it
# resumes. Every evaluation round resumes by itself.
# Submit from the project folder: sbatch cluster/apuana/m13_support.sbatch
#
# Provenance: this file was written for this one run and lived outside the repository
# (~/.cache/lwim_m13.sbatch on the cluster); it was copied here on 2026-12-12. It is the corrected
# file. Job 30246, which trained M13 on 2026-11-13, ran an earlier version with three differences
# (docs/results-finetuning.md, section 23.1): (1) watch_round read the watch result from a folder
# with another name than the one run_inference.py writes; (2) a watch round that failed only
# printed a warning and the training went on, where this file stops the training; (3) the three
# validation rounds of the final checkpoint shared one tag, so the second and the third were
# refused by the manifest check.

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
NODE="${SLURMD_NODENAME:-$(hostname 2>/dev/null || echo unknown)}"
echo "job ${SLURM_JOB_ID:-?} | node $NODE | partition ${SLURM_JOB_PARTITION:-?} | $(date '+%F %T')"
[[ -f SOURCE.txt ]] && sed 's/^/source | /' SOURCE.txt
echo "--- job script"; sed 's/^/script | /' "$0"; echo "--- end of the job script"

RUN="${RUN:-M13_support}"
TAG="${TAG:-M13}"
TRAIN_BUDGET_MIN="${TRAIN_BUDGET_MIN:-660}"   # 11 h for the training; about 5.5 h expected on an A100 of node9, more on node7 (slow CPUs)
WATCH_LIMIT=10
TRAIN_ARGS="--rank 16 --alpha 32 --lr 1e-4 --epochs 1 --grad-accum 2 --gradient-checkpointing --save-steps 500 --keep-checkpoints 0 --group-by-unit --consistency-beta 0.5 --consistency-degraded --support-mix --train-file train_support.jsonl --num-workers 6"
OUT="outputs/ft/$RUN"
LOGS="cluster/apuana/logs/${SLURM_JOB_NAME:-lwim-m13}-${SLURM_JOB_ID:-0}"
WATCH_ITEMS=data/ft/v6/dev_vsc_watch.jsonl

export HF_HOME="${HF_HOME:-${SCRATCH:-$HOME/.cache}/huggingface}"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export MELD_CSV_DIR="$SLURM_SUBMIT_DIR/data/meld_csv"
export MCR_BENCH_ROOT="$SLURM_SUBMIT_DIR/data/MCR-Bench"
# shellcheck disable=SC1091
source .venv/bin/activate
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || echo "WARNING: nvidia-smi failed"
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "ERROR: torch cannot use the GPU"; exit 1; }
VRAM_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | sort -n | head -1 | awk '{print int($1/1024)}')
[[ "$VRAM_GB" =~ ^[0-9]+$ && "$VRAM_GB" -ge 75 ]] || { echo "ERROR: got a ${VRAM_GB} GB GPU; this job needs 75 GB"; exit 1; }
for f in "data/ft/v6/train_support.jsonl" "$WATCH_ITEMS" "outputs/runs/E1_bf16_base/manifest.json" \
         "$MELD_CSV_DIR/test_sent_emo.csv" "$MELD_CSV_DIR/dev_sent_emo.csv"; do
    [[ -f "$f" ]] || { echo "ERROR: $f not found"; exit 1; }
done

outside() {  # RUN_DIR: mean percent of the probability mass outside the six VSC labels
    python - "$1" <<'PY'
import sys
import numpy as np
from lwim.eval.e2_rule import mass_outside
print(f"{float(mass_outside(np.load(sys.argv[1] + '/VSC/neutral/scores.npy')).mean()):.2f}")
PY
}

watch_round() {  # NAME ADAPTER: the watch round of one adapter; prints "NAME <percent>" on the last line
    local name="$1" adapter="$2" tag="${TAG}_$1_dev_vsc_watch" value
    local run="outputs/runs/DEV_bf16_$tag"   # run_inference.py names the folder after the tag alone
    python scripts/run_inference.py --round DEV --precision bf16 --out outputs/runs \
        --items "$WATCH_ITEMS" --tag "$tag" --adapter "$adapter" || return 1
    [[ -f "$run/VSC/neutral/scores.npy" ]] || { echo "ERROR: $run has no scores"; return 1; }
    value="$(outside "$run")" || return 1
    echo "vsc watch | $name | ${value}% of the mass outside the VSC labels (limit ${WATCH_LIMIT}%) | $(date '+%F %T')"
    python -c "import sys; sys.exit(0 if float('$value') <= $WATCH_LIMIT else 3)"
}

watch_training() {  # scores every checkpoint as the training saves it; stops the training above the limit
    local step status
    for step in 500 1000 1500 2000 2500 3000 3500 4000 4500 5000 5500; do
        until [[ -f "$OUT/checkpoint-$step/trainer_state.json" ]]; do
            kill -0 "$TRAIN" 2>/dev/null || return 0     # the training ended before this checkpoint
            sleep 20
        done
        status=0
        watch_round "ckpt$step" "$OUT/checkpoint-$step" || status=$?
        if [[ "$status" -eq 3 ]]; then
            echo "VSC WATCH TRIPPED at checkpoint $step: the training is told to stop | $(date '+%F %T')"
            touch "$OUT/vsc_watch_tripped"
            pkill -USR1 -o -f "scripts/train_ft.py" || echo "WARNING: no training process to signal"
            return 3
        elif [[ "$status" -ne 0 ]]; then
            # A watch that cannot be read is not a watch: stop the training rather than run blind.
            echo "VSC WATCH FAILED at checkpoint $step (status $status): the training is told to stop | $(date '+%F %T')"
            touch "$OUT/vsc_watch_tripped"
            pkill -USR1 -o -f "scripts/train_ft.py" || echo "WARNING: no training process to signal"
            return 4
        fi
    done
}

e1() {  # the MCR-Bench round of the final adapter, then the metrics
    local adapter="$OUT/final" tag="${TAG}_final"
    local args=(--round E1 --precision bf16 --out outputs/runs --tag "$tag" --adapter "$adapter")
    echo "round E1 | model adapter $adapter | limit all | HF_HOME=$HF_HOME"
    echo "=== run_inference ${args[*]} | $(date '+%F %T')"
    python scripts/run_inference.py "${args[@]}" || { echo "ERROR: the E1 round of $tag failed"; return 1; }
    local eval_args=(--run "outputs/runs/E1_bf16_$tag" --baseline outputs/runs/E1_bf16_base --splits splits/mcr_bench.json)
    echo "=== evaluate ${eval_args[*]} | $(date '+%F %T')"
    python scripts/evaluate.py "${eval_args[@]}"
    echo "=== evaluate ${eval_args[*]} --exclude-ser-suspect | $(date '+%F %T')"
    python scripts/evaluate.py "${eval_args[@]}" --exclude-ser-suspect
    echo "done | $(date '+%F %T')"
}

dev_rounds() {  # the final adapter on the v6 validation, with generation, and its watch round
    local file
    watch_round final "$OUT/final" || echo "WARNING: the watch round of the final adapter is above the limit or failed"
    for file in dev_paired dev_spoken_control dev_paired_degraded; do
        local args=(--round DEV --precision bf16 --out outputs/runs --items "data/ft/v6/$file.jsonl"
                    --tag "${TAG}_final_gen_$file" --generate --adapter "$OUT/final")
        echo "=== run_inference ${args[*]} | $(date '+%F %T')"
        python scripts/run_inference.py "${args[@]}" || echo "WARNING: the round on $file stopped with an error"
    done
    echo "done | $(date '+%F %T')"
}

# Phase 1: the training and, beside it, the watch.
trap 'echo "USR1 at $(date "+%F %T"): the job is near its time limit; the training is told to stop"; pkill -USR1 -o -f "scripts/train_ft.py" || true' USR1
if [[ -f "$OUT/final/train_end.json" ]] && ! grep -Eq '"stopped_early": *true' "$OUT/final/train_end.json"; then
    echo "phase 1: the training of $RUN is already finished | $(date '+%F %T')"
else
    rm -f "$OUT/vsc_watch_tripped"
    echo "phase 1: training $RUN (budget $TRAIN_BUDGET_MIN min) with the VSC watch | $(date '+%F %T')"
    MODE=lora RUN="$RUN" FT_VERSION=v6 TRAIN_ARGS="$TRAIN_ARGS" TIME_BUDGET_MIN="$TRAIN_BUDGET_MIN" \
        bash cluster/apuana/train_ft.sbatch > "$LOGS-train.out" 2>&1 &
    TRAIN=$!
    watch_training > "$LOGS-watch.out" 2>&1 &
    WATCH=$!
    status=0
    while true; do
        status=0
        wait "$TRAIN" || status=$?
        if [[ "$status" -gt 128 ]] && kill -0 "$TRAIN" 2>/dev/null; then continue; fi   # a trapped signal
        break
    done
    echo "training: exit $status | $(date '+%F %T')"
    wait "$WATCH"; echo "watch: exit $? | $(date '+%F %T')"
    grep -h "vsc watch\|TRIPPED\|WARNING" "$LOGS-watch.out" || true
fi
if [[ -f "$OUT/vsc_watch_tripped" ]]; then
    echo "STOPPED: the VSC watch tripped (D49). No evaluation was run. | $(date '+%F %T')"
    exit 3
fi
if [[ ! -f "$OUT/final/train_end.json" ]] || grep -Eq '"stopped_early": *true' "$OUT/final/train_end.json"; then
    echo "The training of $RUN did not finish in this job. Submit this file again to resume. | $(date '+%F %T')"
    exit 2
fi

# Phase 2: the final checkpoint on MCR-Bench beside its rounds on the v6 validation.
echo "phase 2: E1 of ${TAG}_final and the rounds on the v6 validation | $(date '+%F %T')"
e1 > "$LOGS-e1.out" 2>&1 &
P1=$!
sleep 180   # the first process loads its model before the second starts
dev_rounds > "$LOGS-dev.out" 2>&1 &
P2=$!
wait "$P1"; echo "E1 of ${TAG}_final: exit $? | $(date '+%F %T')"
wait "$P2"; echo "rounds on the v6 validation: exit $? | $(date '+%F %T')"
echo "done | $(date '+%F %T')"
