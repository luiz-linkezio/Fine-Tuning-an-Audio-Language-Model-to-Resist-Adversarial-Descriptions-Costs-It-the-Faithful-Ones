#!/bin/bash
#SBATCH --job-name=lwim-train-ft
#SBATCH --partition=short-simple          # half node, 2 days, priority 100
#SBATCH --gres=gpu:1                      # LoRA; the full model needs --gres=gpu:2 (see below)
#SBATCH --exclude=cluster-node[1-6,8]     # "top" tier: A100 80G (node7/9) or PRO 6000 96G (node10)
#SBATCH --ntasks=1                        # one task; torchrun starts one process per GPU
#SBATCH --cpus-per-task=8                 # audio decoding in the data loader; 16 with 2 GPUs
#SBATCH --mem=30G                         # LoRA (see the note on memory below); full model: 62G or 200G
#SBATCH --time=08:00:00                   # the LoRA pilot ran (job 18284); set --time per run on the command line
#SBATCH --signal=B:USR1@300               # tell this shell 5 minutes before --time
#SBATCH --output=cluster/apuana/logs/%x-%j.out

# Fine-tune Qwen2-Audio-7B-Instruct with scripts/train_ft.py, in bf16:
#   MODE=lora  LoRA on the language model plus the projector, 1 GPU;
#   MODE=full  the whole language model, FSDP2 over 2 GPUs (torchrun).
# Submit from the project folder (after cluster/apuana/push.sh and setup_env.sh):
#     MODE=lora RUN=lora_r16_lr1e-4 TRAIN_ARGS="--rank 16 --alpha 32 --lr 1e-4 --epochs 1 --batch-size 4" \
#         sbatch cluster/apuana/train_ft.sbatch
#     MODE=full GPUS=2 RUN=full_lr1e-5 TRAIN_ARGS="--lr 1e-5 --max-steps 1000 --batch-size 2" \
#         sbatch --gres=gpu:2 --cpus-per-task=16 --mem=62G cluster/apuana/train_ft.sbatch
#     # full model when the host needs more than 64 GB of RAM (QoS complex, 1 job per user):
#     MODE=full GPUS=2 RUN=full_lr1e-5 TRAIN_ARGS="..." \
#         sbatch -p short-complex --gres=gpu:2 --cpus-per-task=16 --mem=200G cluster/apuana/train_ft.sbatch
# Before the first long MODE=full run: smoke_full_ft.sbatch (lr 0, 2 steps, then the checkpoint
# gate), with the long run queued after it with --dependency=afterok (see that file's header).
# MODE=full and smoke_full_ft.sbatch were unused from D31 (2026-11-05) until M14 (D55), whose job
# is m14_full.sbatch; full_ft_gated.sbatch is unused since D31.
# Evaluate the result after it ends (eval_ft.sbatch), queued now:
#     ADAPTER=outputs/ft/<RUN>/final TAG=<RUN> ROUND=DEV sbatch --dependency=afterok:<job id> cluster/apuana/eval_ft.sbatch
#     (MODE=full: CHECKPOINT=outputs/ft/<RUN>/final instead of ADAPTER)
# Memory: QoS simple caps the host RAM at 64 GB per user over all running jobs. A LoRA training
# peaks at 5.4 GB, and with --mem=30G it runs beside an evaluation job (32G); with the 60G this
# file asked for until 2026-11-11, a training blocked every other job of the user (job 29791).
#
# Knobs (environment variables):
#     MODE=lora|full          required
#     GPUS=1|2                processes; must match --gres=gpu:N (default 1)
#     RUN=<name>              output folder outputs/ft/<RUN> (default <MODE>_<job id>)
#     FT_VERSION=v1           dataset folder data/ft/<FT_VERSION> (pushed by push.sh)
#     TRAIN_ARGS="..."        the other train_ft.py flags: --lr --rank --alpha --epochs
#                             --batch-size --grad-accum --max-steps --seed --warmup
#                             --gradient-checkpointing (D22: the LoRA runs on RTX 3090s use it)
#                             --save-steps --keep-checkpoints (0 keeps every checkpoint)
#                             --group-by-unit --consistency-beta (run D of the retrain, D32:
#                             one unit per micro-batch, LoRA on one GPU only)
#                             --consistency-faithful --consistency-degraded --train-file
#                             (run E2, D46: the consistency term over every described item
#                             and the degraded units; the items file inside the dataset
#                             folder, train_base.jsonl or train_label.jsonl)
#     MIN_VRAM_GB=75          abort if the GPU we got is smaller
#     TIME_BUDGET_MIN=<int>   override the budget computed from the job's time left (wall minutes
#                             for train_ft.py, its 10-minute save margin included)
# The job passes --mode, --data, --out, --time-budget-min and --resume itself; TRAIN_ARGS
# must not.
# --time-budget-min is the time left in the job, measured just before the launch, with no
# margin taken here: train_ft.py keeps the last 10 minutes of it for writing the final
# weights (TimeBudgetCallback, margin_s=600, the only save margin), so it stops by itself
# before Slurm kills it.
#
# Output: train_ft.py writes the final weights to outputs/ft/<RUN>/final (the LoRA adapter,
# or the whole model in bf16); eval_ft.sbatch takes that folder as ADAPTER or CHECKPOINT.
# Resubmission (same RUN and TRAIN_ARGS): when the time budget stops a LoRA run, train_ft.py
# writes final/ (weights so far, final/train_end.json with "stopped_early": true) and
# checkpoint-<step>/. Submitted again, the job passes --resume: train_ft.py moves final/ to
# final.partial-<step>/ and continues from the checkpoint to the planned steps or epochs.
# A LoRA run killed without final/, or killed while writing it (final/ without
# train_end.json), resumes the same way from its last checkpoint. Only complete checkpoints
# count (checkpoint-<step>/trainer_state.json, the Trainer's last file); train_ft.py moves the
# others to incomplete-checkpoint-<step>/. train_ft.py refuses a resubmission whose TRAIN_ARGS
# change the training (lr, rank, alpha, epochs, batch size, grad accum, max steps, seed). A
# run is finished when final/train_end.json exists without stopped_early; it is refused.
# MODE=full never resumes (its checkpoints, one every --save-steps, are there to be scored, as
# in the VSC watch of M14): a full run stopped by its budget keeps its
# partial final/, and a folder with an unfinished full run is refused (choose another RUN).

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

NODE="${SLURMD_NODENAME:-$(hostname 2>/dev/null || echo unknown)}"
echo "job ${SLURM_JOB_ID:-?} | node $NODE | partition ${SLURM_JOB_PARTITION:-?} | $(date '+%F %T')"
[[ -f SOURCE.txt ]] && sed 's/^/source | /' SOURCE.txt

MODE="${MODE:-}"
GPUS="${GPUS:-1}"
RUN="${RUN:-${MODE}_${SLURM_JOB_ID:-local}}"
FT_VERSION="${FT_VERSION:-v1}"
TRAIN_ARGS="${TRAIN_ARGS:-}"
MIN_VRAM_GB="${MIN_VRAM_GB:-75}"
DATA_DIR="data/ft/$FT_VERSION"
OUT_DIR="outputs/ft/$RUN"
VENV="${VENV:-$SLURM_SUBMIT_DIR/.venv}"
export HF_HOME="${HF_HOME:-${SCRATCH:-$HOME/.cache}/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PYTHONUNBUFFERED=1

# The dataset this job reads and the sha256 of its manifest.json as it is on the cluster
# now. The "source |" lines of the log describe the last push, whose dataset may be another
# one. manifest_note <dataset folder> never fails the job.
manifest_note() {
    local manifest="$1/manifest.json" sha=""
    [[ -f "$manifest" ]] || { echo "manifest not found"; return 0; }
    sha="$(sha256sum "$manifest" 2>/dev/null | cut -d' ' -f1)" || sha=""
    if [[ -n "$sha" ]]; then
        echo "manifest sha256 $sha"
    else
        echo "manifest sha256 not computed"
    fi
}
echo "dataset read by this job | $DATA_DIR, $(manifest_note "$DATA_DIR")"

# --- arguments ----------------------------------------------------------------------
if [[ "$MODE" != "lora" && "$MODE" != "full" ]]; then
    echo "ERROR: MODE must be lora or full (got '${MODE}')."
    exit 1
fi
if [[ ! "$GPUS" =~ ^[12]$ ]]; then
    echo "ERROR: GPUS must be 1 or 2 (got '${GPUS}'); QoS simple allows 2 GPUs per user."
    exit 1
fi
read -r -a EXTRA_ARGS <<< "$TRAIN_ARGS"
# ${arr[@]+"${arr[@]}"}: an empty array under set -u is an error in bash before 4.4.
for arg in ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}; do
    case "$arg" in
        --mode|--mode=*|--data|--data=*|--out|--out=*|--time-budget-min|--time-budget-min=*|--resume)
            echo "ERROR: TRAIN_ARGS sets $arg, which this job passes itself (MODE, FT_VERSION, RUN)."
            exit 1 ;;
    esac
done
if [[ ! -f "$DATA_DIR/train.jsonl" ]]; then
    echo "ERROR: $DATA_DIR/train.jsonl not found. Build it locally and run cluster/apuana/push.sh"
    exit 1
fi
# Resubmission of the same RUN: LoRA resumes from its checkpoint, anything else is refused
# here, before the model is loaded (train_ft.py would refuse it too).
# The checkpoint-<step> folder with the highest step that holds trainer_state.json (the
# Trainer writes it last, so a folder without it was cut short), or nothing.
last_complete_checkpoint() {
    local dir step best="" best_step=-1
    for dir in "$1"/checkpoint-*/; do
        [[ -f "${dir}trainer_state.json" ]] || continue
        step="${dir%/}"
        step="${step##*/checkpoint-}"
        [[ "$step" =~ ^[0-9]+$ ]] || continue
        if (( 10#$step > best_step )); then
            best_step=$((10#$step))
            best="${dir%/}"
        fi
    done
    echo "$best"
}
RESUME=()
LAST_CHECKPOINT="$(last_complete_checkpoint "$OUT_DIR")"
HAS_CHECKPOINT=0
[[ -n "$LAST_CHECKPOINT" ]] && HAS_CHECKPOINT=1
if [[ -d "$OUT_DIR/final" ]]; then
    if [[ ! -f "$OUT_DIR/final/train_end.json" ]]; then
        FINAL_STATE="was cut short while final/ was written (no final/train_end.json)"
    elif grep -Eq '"stopped_early": *true' "$OUT_DIR/final/train_end.json"; then
        FINAL_STATE="was stopped by its time budget: $(tr -d '\n' < "$OUT_DIR/final/train_end.json")"
    else
        echo "ERROR: $OUT_DIR/final exists: run $RUN is finished. Choose another RUN."
        exit 1
    fi
    if [[ "$MODE" != "lora" || "$HAS_CHECKPOINT" != "1" ]]; then
        echo "ERROR: run $RUN $FINAL_STATE, but only MODE=lora with a complete"
        echo "       checkpoint resumes (full mode keeps none). Choose another RUN."
        exit 1
    fi
    echo "run $RUN $FINAL_STATE"
fi
if [[ "$HAS_CHECKPOINT" == "1" ]]; then
    if [[ "$MODE" != "lora" ]]; then
        echo "ERROR: $OUT_DIR has checkpoints, but only MODE=lora resumes. Choose another RUN."
        exit 1
    fi
    RESUME=(--resume)
    echo "resuming from $LAST_CHECKPOINT"
elif [[ -f "$OUT_DIR/train_log.jsonl" ]]; then
    echo "ERROR: $OUT_DIR/train_log.jsonl exists but there is no complete checkpoint to resume from"
    echo "       (MODE=full, or LoRA stopped before its first --save-steps). Choose another RUN"
    echo "       or move that folder away."
    exit 1
fi
MEM_MB="${SLURM_MEM_PER_NODE:-}"
if [[ "$MODE" == "full" && "$MEM_MB" =~ ^[0-9]+$ && "$MEM_MB" -lt $((62 * 1024)) ]]; then
    echo "WARNING: MODE=full with ${MEM_MB} MB of host RAM; submit with --mem=62G (short-simple)"
    echo "         or -p short-complex --mem=200G."
fi

# --- environment and GPU guards -------------------------------------------------
if [[ ! -f "$VENV/bin/activate" ]]; then
    echo "ERROR: no environment at $VENV. On the login node: bash cluster/apuana/setup_env.sh"
    exit 1
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
command -v python >/dev/null 2>&1 || { echo "ERROR: python not on PATH (folder moved after uv sync?)"; exit 1; }
python -c "import lwim, peft" 2>/dev/null || { echo "ERROR: lwim or peft not importable. Run cluster/apuana/setup_env.sh again"; exit 1; }
if [[ "$GPUS" -gt 1 ]]; then
    command -v torchrun >/dev/null 2>&1 || { echo "ERROR: torchrun not on PATH"; exit 1; }
fi

nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || echo "WARNING: nvidia-smi failed"
if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "ERROR: torch cannot use the GPU (it would run on CPU)."
    python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'archs', torch._C._cuda_getArchFlags() if torch.version.cuda else 'none')" || true
    echo "       Blackwell GPUs (RTX PRO 6000) need a torch build for CUDA 12.8+."
    exit 1
fi
VRAM_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null \
          | sort -n | head -1 | awk '{print int($1/1024)}')
if [[ "$VRAM_GB" =~ ^[0-9]+$ ]] && [[ "$VRAM_GB" -lt "$MIN_VRAM_GB" ]]; then
    echo "ERROR: got a ${VRAM_GB} GB GPU, below MIN_VRAM_GB=${MIN_VRAM_GB}."
    exit 1
fi

# GPUs actually allocated. String test, not arithmetic: under set -u a non-numeric
# value would abort the script instead of falling back.
ALLOCATED="${SLURM_GPUS_ON_NODE:-}"
[[ -n "$ALLOCATED" ]] || ALLOCATED=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ') || ALLOCATED=0
if [[ "$ALLOCATED" != "$GPUS" ]]; then
    echo "ERROR: GPUS=$GPUS but the job has $ALLOCATED GPU(s). Submit with --gres=gpu:$GPUS."
    exit 1
fi
# DDP across MIG slices of the same card is impossible (NCCL: Duplicate GPU detected).
if [[ "$GPUS" -gt 1 ]]; then
    PHYSICAL=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ') || PHYSICAL=0
    if [[ "$PHYSICAL" =~ ^[0-9]+$ ]] && [[ "$PHYSICAL" -lt "$GPUS" ]]; then
        echo "ERROR: $GPUS GPUs on $PHYSICAL physical card(s): MIG slices cannot do DDP."
        exit 1
    fi
fi

if ! python -c "
from transformers import AutoConfig
AutoConfig.from_pretrained('Qwen/Qwen2-Audio-7B-Instruct', revision='0a095220c30b7b31434169c3086508ef3ea5bf0a')
" >/dev/null 2>&1; then
    echo "ERROR: the model is not in HF_HOME=$HF_HOME. On the login node: bash cluster/apuana/setup_env.sh"
    exit 1
fi

if [[ -z "${OMP_NUM_THREADS:-}" ]]; then
    CPUS="${SLURM_CPUS_PER_TASK:-4}"
    [[ "$CPUS" =~ ^[1-9][0-9]*$ ]] || CPUS=4
    OMP_NUM_THREADS=$(( CPUS / GPUS )); [[ "$OMP_NUM_THREADS" -ge 1 ]] || OMP_NUM_THREADS=1
    export OMP_NUM_THREADS
fi

# --- time budget --------------------------------------------------------------------
# Whole minutes in a Slurm duration: [D-]HH:MM:SS, D-HH[:MM], HH:MM:SS, MM:SS or MM.
# Prints nothing for anything else (UNLIMITED, INVALID, empty).
slurm_minutes() {
    local t="$1" days=0 h=0 m=0 s=0 parts=()
    if [[ "$t" =~ ^([0-9]+)-(.+)$ ]]; then
        days=$((10#${BASH_REMATCH[1]})); t="${BASH_REMATCH[2]}"
    fi
    [[ "$t" =~ ^[0-9]+(:[0-9]+){0,2}$ ]] || return 0
    IFS=: read -r -a parts <<< "$t"
    if [[ "${#parts[@]}" -eq 3 ]]; then
        h=$((10#${parts[0]})); m=$((10#${parts[1]})); s=$((10#${parts[2]}))
    elif [[ "$days" -gt 0 ]]; then             # D-HH or D-HH:MM
        h=$((10#${parts[0]})); [[ "${#parts[@]}" -eq 2 ]] && m=$((10#${parts[1]}))
    elif [[ "${#parts[@]}" -eq 2 ]]; then      # MM:SS
        m=$((10#${parts[0]})); s=$((10#${parts[1]}))
    else                                       # MM
        m=$((10#${parts[0]}))
    fi
    echo $(( days * 1440 + h * 60 + m + s / 60 ))
}

if [[ -n "${TIME_BUDGET_MIN:-}" ]]; then
    BUDGET_MIN="$TIME_BUDGET_MIN"
    BUDGET_SOURCE="TIME_BUDGET_MIN"
else
    LEFT_MIN=""
    # SLURM_JOB_END_TIME (unix time) exists in recent Slurm versions; TODO: verificar on Apuana.
    if [[ "${SLURM_JOB_END_TIME:-}" =~ ^[0-9]+$ ]]; then
        LEFT_MIN=$(( (SLURM_JOB_END_TIME - $(date +%s)) / 60 ))
        BUDGET_SOURCE="SLURM_JOB_END_TIME"
    fi
    if [[ -z "$LEFT_MIN" && -n "${SLURM_JOB_ID:-}" ]]; then
        LEFT_MIN=$(slurm_minutes "$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null | head -1 | tr -d ' ')")
        BUDGET_SOURCE="squeue time left"
    fi
    if [[ -z "$LEFT_MIN" ]]; then
        echo "ERROR: could not read the job's time left. Set TIME_BUDGET_MIN."
        exit 1
    fi
    # No margin here: train_ft.py keeps the last 10 minutes for writing the weights.
    BUDGET_MIN="$LEFT_MIN"
fi
if [[ ! "$BUDGET_MIN" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: training budget '${BUDGET_MIN}' minutes (from $BUDGET_SOURCE); ask for a longer --time."
    exit 1
fi

echo "mode $MODE | GPUs $GPUS (min VRAM ${VRAM_GB} GB) | data $DATA_DIR | out $OUT_DIR"
echo "budget ${BUDGET_MIN} min incl. 10 min to save ($BUDGET_SOURCE) | OMP_NUM_THREADS=$OMP_NUM_THREADS | HF_HOME=$HF_HOME"

# The bf16 save writes about 16 GB (full model) at the very end: check the disk first.
mkdir -p "$(dirname "$OUT_DIR")"
FREE_GB=$(df --output=avail -BG "$(dirname "$OUT_DIR")" | tail -1 | tr -dc 0-9)
if [[ "$MODE" == full && "${FREE_GB:-0}" -lt 25 ]]; then
    echo "ERROR: only ${FREE_GB:-?} GB free under $(dirname "$OUT_DIR"); the full model needs about 16 GB to save"
    exit 1
fi

# --- training -----------------------------------------------------------------------
ARGS=(--mode "$MODE" --data "$DATA_DIR" --out "$OUT_DIR" --time-budget-min "$BUDGET_MIN")
ARGS+=(${RESUME[@]+"${RESUME[@]}"} ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"})
if [[ "$GPUS" -gt 1 ]]; then
    CMD=(torchrun --standalone --nproc_per_node="$GPUS" scripts/train_ft.py "${ARGS[@]}")
else
    CMD=(python scripts/train_ft.py "${ARGS[@]}")
fi
echo "=== ${CMD[*]} | $(date '+%F %T')"

# Run in the background so this shell can take USR1 (--signal=B:USR1@300) while the
# training runs. The signal reaches only this shell, never python: the time budget is
# what stops the training, and USR1 only leaves a mark in the log if it is still running.
# shellcheck disable=SC2329  # invoked by the trap below
on_usr1() {
    echo "WARNING: USR1 at $(date '+%F %T'): 5 minutes left and training is still running."
}
trap on_usr1 USR1
"${CMD[@]}" &
CHILD=$!
while true; do
    status=0
    wait "$CHILD" || status=$?
    # wait returns >128 when a trapped signal interrupts it; keep waiting if the child lives.
    if [[ "$status" -gt 128 ]] && kill -0 "$CHILD" 2>/dev/null; then
        continue
    fi
    break
done

echo "training exit $status | $(date '+%F %T')"
du -sh "$OUT_DIR" 2>/dev/null || true
exit "$status"
