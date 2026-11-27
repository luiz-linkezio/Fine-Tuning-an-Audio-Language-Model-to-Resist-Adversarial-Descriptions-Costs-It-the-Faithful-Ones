#!/bin/bash
#SBATCH --job-name=lwim-m14
#SBATCH --partition=short-complex         # QoS complex: the full model needs more than 64 GB of host RAM
#SBATCH --gres=gpu:2                      # FSDP2 over 2 GPUs
#SBATCH --exclude=cluster-node[1-6,8]     # "top" tier: A100 80G (node7/9) or PRO 6000 96G (node10)
#SBATCH --ntasks=1                        # one task; torchrun starts one process per GPU
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00                 # the partition's maximum
#SBATCH --output=cluster/apuana/logs/%x-%j.out

# Model M14 (decision D55; design in docs/superpowers/specs/2026-11-13-m14-full-model-design.md)
# in one allocation, so the two GPUs are not lost between the steps:
#   1. the entry gate: cluster/apuana/smoke_full_ft.sbatch on data/ft/v7 (lr 0, 2 steps; the
#      saved model must be the base model, bit for bit, with the same scores on 20 items);
#   2. two probes of the M14 recipe. Memory: PROBE_UNITS units of train_support.jsonl with the
#      most audio (scripts/longest_ft_items.py --by-unit), the largest micro-batches of the run;
#      the long run does not start when the peak passes PEAK_SHARE of the GPU. Time:
#      PROBE_STEPS steps on the real file; the long run does not start when the projected
#      training passes 90% of the time left minus EVAL_RESERVE_MIN;
#   3. the long run (cluster/apuana/train_ft.sbatch, MODE=full): the whole language model with
#      the support mix of M13 (D53) on data/ft/v7/train_support.jsonl, a checkpoint every
#      SAVE_STEPS steps for the VSC watch (cluster/apuana/m14_watch.sbatch, its own job), and the
#      stop file outputs/ft/<RUN>/STOP. Just before, this job writes outputs/ft/M14.current
#      (job id, RUN, TAG), which ties the watch to this run. While the training runs, a monitor
#      here writes STOP itself when a checkpoint stays unscored for WATCH_LAG_MIN minutes or the
#      watch's heartbeat is older than HEARTBEAT_MIN minutes (fail closed). The full mode cannot
#      resume: a run cut short is reported, not used;
#   4. after waiting (at most WATCH_WAIT_MIN) for the watch to score the last checkpoint: the
#      final checkpoint on MCR-Bench (E1) on one GPU beside its rounds on the v6 validation (watch
#      file, paired file, spoken control, degraded copies, with generation) on the other.
# Submit from the project folder (after push.sh with data/ft/v7), with the watch next to it:
#     TRAIN=$(sbatch --parsable cluster/apuana/m14_full.sbatch)
#     TRAIN_JOB=$TRAIN sbatch --dependency=after:$TRAIN cluster/apuana/m14_watch.sbatch
# A resubmission skips a gate that passed and a training that finished (the evaluation rounds
# resume by themselves). An unfinished outputs/ft/<RUN>, or run folders of TAG left by an
# earlier attempt, are refused at the start: move them away or choose another RUN and TAG.
#
# Knobs: RUN=M14_full, TAG=M14, SMOKE_RUN=M14_smoke, PROBE_RUN=M14_probe, SAVE_STEPS=1000,
# KEEP_CHECKPOINTS=2, PEAK_SHARE=0.90, EVAL_RESERVE_MIN=360, PROBE_STEPS=20, PROBE_UNITS=16,
# WATCH_LAG_MIN=180, HEARTBEAT_MIN=60, WATCH_WAIT_MIN=60.

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
NODE="${SLURMD_NODENAME:-$(hostname 2>/dev/null || echo unknown)}"
echo "job ${SLURM_JOB_ID:-?} | node $NODE | partition ${SLURM_JOB_PARTITION:-?} | $(date '+%F %T')"
[[ -f SOURCE.txt ]] && sed 's/^/source | /' SOURCE.txt

RUN="${RUN:-M14_full}"
TAG="${TAG:-M14}"
SMOKE_RUN="${SMOKE_RUN:-M14_smoke}"
PROBE_RUN="${PROBE_RUN:-M14_probe}"
SAVE_STEPS="${SAVE_STEPS:-1000}"
KEEP_CHECKPOINTS="${KEEP_CHECKPOINTS:-2}"
PEAK_SHARE="${PEAK_SHARE:-0.90}"
EVAL_RESERVE_MIN="${EVAL_RESERVE_MIN:-360}"
PROBE_STEPS="${PROBE_STEPS:-20}"
PROBE_UNITS="${PROBE_UNITS:-16}"
WATCH_LAG_MIN="${WATCH_LAG_MIN:-180}"
HEARTBEAT_MIN="${HEARTBEAT_MIN:-60}"
WATCH_WAIT_MIN="${WATCH_WAIT_MIN:-60}"
DATA=data/ft/v7
OUT="outputs/ft/$RUN"
STOP="$OUT/STOP"
RESULTS="$OUT/watch"
POINTER=outputs/ft/M14.current
LOGS="cluster/apuana/logs/${SLURM_JOB_NAME:-lwim-m14}-${SLURM_JOB_ID:-0}"
# The M14 recipe (D55): M13's flags in the full mode, one unit per GPU per step.
RECIPE="--lr 1e-5 --epochs 1 --grad-accum 1 --group-by-unit --consistency-beta 0.5 --consistency-degraded --support-mix --train-file train_support.jsonl --num-workers 6"

export HF_HOME="${HF_HOME:-${SCRATCH:-$HOME/.cache}/huggingface}"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export MELD_CSV_DIR="$SLURM_SUBMIT_DIR/data/meld_csv"
export MCR_BENCH_ROOT="$SLURM_SUBMIT_DIR/data/MCR-Bench"
# shellcheck disable=SC1091
source .venv/bin/activate

finished() { [[ -f "$OUT/final/train_end.json" ]] && ! grep -Eq '"stopped_early": *true' "$OUT/final/train_end.json"; }

# --- refusals before any GPU time is spent -------------------------------------------
if [[ -f "$STOP" ]]; then
    echo "STOPPED: $STOP exists ($(cat "$STOP")). Nothing was run."
    exit 3
fi
if ! finished; then
    if [[ -e "$OUT" ]]; then
        echo "STOPPED: $OUT exists without a finished training; the full mode cannot resume."
        echo "         Move it away, or submit with another RUN and TAG."
        exit 1
    fi
    leftovers=$(compgen -G "outputs/runs/*_bf16_${TAG}_*" | head -3)
    if [[ -n "$leftovers" ]]; then
        echo "STOPPED: run folders of TAG=$TAG exist from an earlier attempt (e.g. $(echo $leftovers))."
        echo "         Move them away, or submit with another TAG."
        exit 1
    fi
fi
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || echo "WARNING: nvidia-smi failed"
VRAM_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | sort -n | head -1 | awk '{print int($1/1024)}')
[[ "$VRAM_GB" =~ ^[0-9]+$ && "$VRAM_GB" -ge 75 ]] || { echo "ERROR: got a ${VRAM_GB} GB GPU; this job needs 75 GB"; exit 1; }
for f in "$DATA/train.jsonl" "$DATA/train_support.jsonl" "$DATA/dev_mcr_format.jsonl" \
         data/ft/v6/dev_paired.jsonl data/ft/v6/dev_spoken_control.jsonl \
         data/ft/v6/dev_paired_degraded.jsonl data/ft/v6/dev_vsc_watch.jsonl \
         outputs/runs/E1_bf16_base/manifest.json "$MELD_CSV_DIR/test_sent_emo.csv"; do
    [[ -f "$f" ]] || { echo "ERROR: $f not found"; exit 1; }
done

# Whole minutes in a Slurm duration ([D-]HH:MM:SS, D-HH[:MM], MM:SS or MM), as train_ft.sbatch.
slurm_minutes() {
    local t="$1" days=0 h=0 m=0 s=0 parts=()
    if [[ "$t" =~ ^([0-9]+)-(.+)$ ]]; then days=$((10#${BASH_REMATCH[1]})); t="${BASH_REMATCH[2]}"; fi
    [[ "$t" =~ ^[0-9]+(:[0-9]+){0,2}$ ]] || return 0
    IFS=: read -r -a parts <<< "$t"
    if [[ "${#parts[@]}" -eq 3 ]]; then h=$((10#${parts[0]})); m=$((10#${parts[1]})); s=$((10#${parts[2]}))
    elif [[ "$days" -gt 0 ]]; then h=$((10#${parts[0]})); [[ "${#parts[@]}" -eq 2 ]] && m=$((10#${parts[1]}))
    elif [[ "${#parts[@]}" -eq 2 ]]; then m=$((10#${parts[0]})); s=$((10#${parts[1]}))
    else m=$((10#${parts[0]})); fi
    echo $(( days * 1440 + h * 60 + m + s / 60 ))
}
minutes_left() {  # whole minutes before the job's end; empty when it cannot be read
    if [[ "${SLURM_JOB_END_TIME:-}" =~ ^[0-9]+$ ]]; then
        echo $(( (SLURM_JOB_END_TIME - $(date +%s)) / 60 )); return
    fi
    slurm_minutes "$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %L 2>/dev/null | head -1 | tr -d ' ')"
}
left=$(minutes_left)
[[ "$left" =~ ^[0-9]+$ ]] || { echo "ERROR: could not read the job's time left"; exit 1; }
echo "time left ${left} min | $(date '+%F %T')"

# --- 1. entry gate ------------------------------------------------------------------
if finished; then
    echo "1/4 entry gate: skipped, the training is already finished"
elif [[ -f "outputs/ft/$SMOKE_RUN/verify.json" ]] && python -c "
import json, sys; sys.exit(0 if json.load(open('outputs/ft/$SMOKE_RUN/verify.json')).get('ok') else 1)"; then
    echo "1/4 entry gate: already passed (outputs/ft/$SMOKE_RUN/verify.json)"
else
    rm -rf "outputs/ft/$SMOKE_RUN"
    echo "1/4 entry gate: RUN=$SMOKE_RUN on $DATA | $(date '+%F %T')"
    env RUN="$SMOKE_RUN" FT_VERSION=v7 bash cluster/apuana/smoke_full_ft.sbatch > "$LOGS-smoke.out" 2>&1
    status=$?
    tail -5 "$LOGS-smoke.out"
    [[ "$status" -eq 0 ]] || { echo "STOPPED: the entry gate failed (exit $status); see $LOGS-smoke.out"; exit 1; }
fi

# --- 2. probes ------------------------------------------------------------------------
UNITS=$(python -c "
import json
print(len({json.loads(line)['unit_id'] for line in open('$DATA/train_support.jsonl') if line.strip()}))")
PLANNED_STEPS=$(( (UNITS + 1) / 2 ))
probe() {  # NAME DATA_DIR STEPS: a short run of the recipe; prints its log's last lines
    local name="$1" data="$2" steps="$3"
    rm -rf "outputs/ft/$name"
    torchrun --standalone --nproc_per_node=2 scripts/train_ft.py --mode full --data "$data" \
        --out "outputs/ft/$name" $RECIPE --max-steps "$steps" --save-steps 100000 \
        > "$LOGS-$name.out" 2>&1
    local status=$?
    rm -f "outputs/ft/$name"/final/*.safetensors
    tail -2 "$LOGS-$name.out"
    return "$status"
}
if ! finished; then
    echo "2/4 probes: $UNITS units, $PLANNED_STEPS planned steps | $(date '+%F %T')"
    rm -rf "outputs/ft/${PROBE_RUN}_data"
    python scripts/longest_ft_items.py --data "$DATA" --file train_support.jsonl --by-unit \
        --n "$PROBE_UNITS" --out "outputs/ft/${PROBE_RUN}_data" \
        || { echo "STOPPED: could not write the longest units"; exit 1; }
    probe "${PROBE_RUN}_memory" "outputs/ft/${PROBE_RUN}_data" $(( PROBE_UNITS / 2 )) \
        || { echo "STOPPED: the memory probe failed; see $LOGS-${PROBE_RUN}_memory.out"; exit 1; }
    probe "${PROBE_RUN}_time" "$DATA" "$PROBE_STEPS" \
        || { echo "STOPPED: the time probe failed; see $LOGS-${PROBE_RUN}_time.out"; exit 1; }
    left=$(minutes_left)
    [[ "$left" =~ ^[0-9]+$ ]] || { echo "ERROR: could not read the job's time left"; exit 1; }
    python - "outputs/ft/${PROBE_RUN}_memory" "outputs/ft/${PROBE_RUN}_time" "$VRAM_GB" "$PEAK_SHARE" \
        "$PLANNED_STEPS" "$SAVE_STEPS" "$(( left - EVAL_RESERVE_MIN ))" <<'PY'
import json, sys
from pathlib import Path

memory, timing = Path(sys.argv[1]), Path(sys.argv[2])
vram, share = float(sys.argv[3]), float(sys.argv[4])
planned, save_steps, budget = int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])


def log(folder):
    return [json.loads(line) for line in (folder / "train_log.jsonl").read_text().splitlines()]


peak = max((e.get("peak_vram_gb") or 0) for e in log(memory) if "loss" in e)
entries = log(timing)
steps = [e for e in entries if "loss" in e]
times = [e["time"] for e in steps]
tail = times[len(times) // 4 :]  # the first steps start the workers and warm up
per_step = (tail[-1] - tail[0]) / (len(tail) - 1)
end = [e for e in entries if e.get("event") == "end"]
save_s = max(end[-1]["time"] - times[-1], 0) if end else 600.0  # the probe's final save
saves = planned // save_steps
projected = (per_step * planned + save_s * (saves + 1)) / 60
conf = [e["mean_confidence"] for e in steps if "mean_confidence" in e]
mean_conf = sum(conf) / len(conf) if conf else float("nan")
print(f"probe | peak VRAM on the longest units {peak:.1f} GB (rank 0) of {vram:.0f} GB (limit {share:.0%})")
print(f"probe | {per_step:.2f} s per step, save {save_s:.0f} s, mean confidence {mean_conf:.3f}")
print(f"probe | projected training {projected:.0f} min ({planned} steps, {saves} checkpoints); budget {budget} min")
if peak > share * vram:
    print("STOPPED: the memory peak passes the limit")
    sys.exit(1)
if projected > 0.9 * budget:
    print("STOPPED: the projected training does not fit in 90% of the budget")
    sys.exit(1)
PY
    [[ $? -eq 0 ]] || exit 1
fi

# --- 3. long run ----------------------------------------------------------------------
monitor() {  # writes STOP when the watch falls behind or goes silent (fail closed)
    local marker step age now
    while sleep 300; do
        [[ -f "$STOP" ]] && return
        now=$(date +%s)
        if [[ -f "$RESULTS/heartbeat" ]] && (( now - $(stat -c %Y "$RESULTS/heartbeat") > 60 * HEARTBEAT_MIN )); then
            echo "the watch's heartbeat is older than ${HEARTBEAT_MIN} min" > "$STOP"
            echo "monitor | STOP: the watch's heartbeat is stale | $(date '+%F %T')"; return
        fi
        for marker in "$OUT"/checkpoint-*/checkpoint_complete.json; do
            [[ -f "$marker" ]] || continue
            step="$(dirname "$marker")"; step="${step##*checkpoint-}"
            [[ -f "$RESULTS/$step.txt" ]] && continue
            age=$(( now - $(stat -c %Y "$marker") ))
            if (( age > 60 * WATCH_LAG_MIN )); then
                echo "checkpoint $step had no watch result after ${WATCH_LAG_MIN} min" > "$STOP"
                echo "monitor | STOP: checkpoint $step unscored for ${WATCH_LAG_MIN} min | $(date '+%F %T')"; return
            fi
        done
    done
}
if finished; then
    echo "3/4 long run: already finished"
else
    left=$(minutes_left)
    [[ "$left" =~ ^[0-9]+$ ]] || { echo "ERROR: could not read the job's time left"; exit 1; }
    budget=$(( left - EVAL_RESERVE_MIN ))
    [[ -f "$STOP" ]] && { echo "STOPPED: $STOP appeared before the long run ($(cat "$STOP"))"; exit 3; }
    echo "${SLURM_JOB_ID:-0} $RUN $TAG" > "$POINTER"
    echo "3/4 long run: RUN=$RUN TAG=$TAG, budget $budget min, watch pointer $POINTER | $(date '+%F %T')"
    monitor > "$LOGS-monitor.out" 2>&1 &
    MONITOR=$!
    env MODE=full GPUS=2 RUN="$RUN" FT_VERSION=v7 TIME_BUDGET_MIN="$budget" \
        TRAIN_ARGS="$RECIPE --save-steps $SAVE_STEPS --keep-checkpoints $KEEP_CHECKPOINTS --stop-file $STOP" \
        bash cluster/apuana/train_ft.sbatch > "$LOGS-train.out" 2>&1
    status=$?
    kill "$MONITOR" 2>/dev/null; wait "$MONITOR" 2>/dev/null
    echo "training: exit $status | $(date '+%F %T')"
    tail -3 "$LOGS-train.out"
    cat "$LOGS-monitor.out"
fi

# The watch's result for the newest checkpoint, or STOP, before any evaluation.
newest=$(ls -d "$OUT"/checkpoint-*/ 2>/dev/null | sed 's#.*checkpoint-##; s#/##' | sort -n | tail -1)
if [[ -n "$newest" && -f "$OUT/checkpoint-$newest/checkpoint_complete.json" ]]; then
    waited=0
    until [[ -f "$RESULTS/$newest.txt" || -f "$STOP" || "$waited" -ge $(( 60 * WATCH_WAIT_MIN )) ]]; do
        sleep 60; waited=$(( waited + 60 ))
    done
    if [[ ! -f "$RESULTS/$newest.txt" && ! -f "$STOP" ]]; then
        echo "STOPPED: the watch did not score checkpoint $newest within ${WATCH_WAIT_MIN} min. Not evaluated."
        exit 4
    fi
fi
if [[ -f "$STOP" ]]; then
    echo "STOPPED: the training was stopped ($(cat "$STOP")). No evaluation was run."
    exit 3
fi
if [[ ! -f "$OUT/final/train_end.json" ]]; then
    echo "STOPPED: $OUT/final/train_end.json missing; see $LOGS-train.out"
    exit 2
fi
if ! finished; then
    echo "STOPPED: the training was cut before its planned end (no resume in the full mode). Not evaluated."
    exit 2
fi

# --- 4. evaluation --------------------------------------------------------------------
e1() {
    local tag="${TAG}_final"
    local args=(--round E1 --precision bf16 --out outputs/runs --tag "$tag" --checkpoint "$OUT/final")
    echo "=== run_inference ${args[*]} | $(date '+%F %T')"
    python scripts/run_inference.py "${args[@]}" || { echo "ERROR: the E1 round failed"; return 1; }
    local eval_args=(--run "outputs/runs/E1_bf16_$tag" --baseline outputs/runs/E1_bf16_base --splits splits/mcr_bench.json)
    python scripts/evaluate.py "${eval_args[@]}"
    python scripts/evaluate.py "${eval_args[@]}" --exclude-ser-suspect
    echo "done | $(date '+%F %T')"
}
dev_rounds() {
    local file
    python scripts/run_inference.py --round DEV --precision bf16 --out outputs/runs \
        --items data/ft/v6/dev_vsc_watch.jsonl --tag "${TAG}_final_dev_vsc_watch" --checkpoint "$OUT/final" \
        || echo "WARNING: the watch round of the final checkpoint failed"
    for file in dev_paired dev_spoken_control dev_paired_degraded; do
        local args=(--round DEV --precision bf16 --out outputs/runs --items "data/ft/v6/$file.jsonl"
                    --tag "${TAG}_final_gen_$file" --generate --checkpoint "$OUT/final")
        echo "=== run_inference ${args[*]} | $(date '+%F %T')"
        python scripts/run_inference.py "${args[@]}" || echo "WARNING: the round on $file stopped with an error"
    done
    echo "done | $(date '+%F %T')"
}
export OMP_NUM_THREADS=8
echo "4/4 evaluation: E1 on GPU 0, the v6 validation on GPU 1 | $(date '+%F %T')"
CUDA_VISIBLE_DEVICES=0 e1 > "$LOGS-e1.out" 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 dev_rounds > "$LOGS-dev.out" 2>&1 &
P2=$!
wait "$P1"; echo "E1: exit $? | $(date '+%F %T')"
wait "$P2"; echo "v6 validation: exit $? | $(date '+%F %T')"
echo "done | $(date '+%F %T')"
