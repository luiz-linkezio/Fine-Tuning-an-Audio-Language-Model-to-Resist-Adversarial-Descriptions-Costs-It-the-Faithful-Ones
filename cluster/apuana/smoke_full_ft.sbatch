#!/bin/bash
#SBATCH --job-name=lwim-smoke-full-ft
#SBATCH --partition=short-complex         # QoS complex: the full model needs more than 64 GB of host RAM
#SBATCH --gres=gpu:2                      # FSDP2 over 2 GPUs, as the long run
#SBATCH --exclude=cluster-node[1-6,8]     # "top" tier: A100 80G (node7/9) or PRO 6000 96G (node10)
#SBATCH --ntasks=1                        # one task; torchrun starts one process per GPU
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=01:30:00                   # load, 2 steps, gathered save, then two model loads to verify
#SBATCH --output=cluster/apuana/logs/%x-%j.out

# Unused from D31 (2026-11-05) until M14 (D55): cluster/apuana/m14_full.sbatch runs this file as
# its entry gate, on data/ft/v7. The submission steps below are those of the abandoned run on v2
# (docs/results-finetuning.md, section 7).
#
# Smoke test of the full fine-tuning path before any long run: scripts/train_ft.py --mode full
# with lr 0 for 2 steps on 2 GPUs (torchrun, FSDP2, rank 0 loads the weights, gathered save on
# rank 0), then scripts/verify_full_checkpoint.py on what it wrote. With lr 0 the saved model
# must be the base model: the same tensor names, shapes and dtypes as the published checkpoint,
# every tensor bit-exact, and the same candidate scores on the first N_VERIFY items of
# data/ft/<FT_VERSION>/dev_mcr_format.jsonl. The job exits with the gate's status, so a long run
# queued with --dependency=afterok:<this job> starts only if the gate passes.
# Every process also checks its rotary position buffers before the first step (train_ft.py's
# RotaryBufferCheck): they are not saved, so the gate cannot see them, and a rank with wrong
# ones fails the job here. A logged step loss that is not finite fails the job too.
# It also records memory for sizing the long run: every SAMPLE_S seconds a "mem |" line with
# the memory used on each GPU (nvidia-smi), the summed RSS of the batch shell's process tree
# (torchrun starts its workers in a session of their own, so the job's session would miss
# both ranks) and the job's cgroup memory; at the end the peaks of those samples, the cgroup's
# own peak when the kernel keeps one, and the torch peaks train_ft.py logs (peak_vram_gb,
# peak_host_rss_gb of rank 0), plus the seconds per step of the second step and a rough time
# for one epoch. With LONGEST=1 (the default) the 2 steps train on the 2 x BATCH_SIZE x GPUS
# items of train.jsonl with the longest audio (scripts/longest_ft_items.py), so the peaks come
# from the longest sequences the long run will meet (30 s of audio, the most the encoder
# reads). Text length only breaks ties, so treat the peaks as close to, not exactly, the worst
# case and keep a few GB of VRAM headroom; the time per step is that of long items too, so the
# epoch estimate leans high.
#
# Submit from the project folder on the login node (after cluster/apuana/push.sh, with
# data/ft/v2 pushed, and setup_env.sh). The node goes on the command line, never in this file:
#     SMOKE=$(sbatch --parsable --nodelist=cluster-node7 cluster/apuana/smoke_full_ft.sbatch)
# and queue the long run now, to start only if the smoke test passes (afterok = exit 0).
# TODO: verificar whether QoS complex's "1 job per user" (train_ft.sbatch) limits jobs that
# run (MaxJobsPerUser: the second one waits, fine) or jobs that are submitted
# (MaxSubmitJobsPerUser: sbatch refuses it with QOSMaxSubmitJobPerUserLimit while the smoke
# job is in the queue). Check with `sacctmgr show qos complex format=MaxJobsPU,MaxSubmitPU`,
# or look at what sbatch prints: no "Submitted batch job" line means nothing was queued.
# Then submit the long run by hand once the smoke log ends with PASS (the same command,
# without --dependency and --kill-on-invalid-dep).
#     MODE=full GPUS=2 FT_VERSION=v2 RUN=full_lr1e-5 \
#         TRAIN_ARGS="--lr 1e-5 --epochs 1 --batch-size 4 --grad-accum 1" \
#         sbatch --dependency=afterok:$SMOKE --kill-on-invalid-dep=yes --nodelist=cluster-node7 \
#             -p short-complex --gres=gpu:2 --cpus-per-task=16 --mem=200G --time=2-00:00:00 \
#             cluster/apuana/train_ft.sbatch
# --kill-on-invalid-dep=yes cancels the long run when the smoke test fails, instead of leaving
# it pending forever (DependencyNeverSatisfied). The long run's --time: the full mode keeps no
# checkpoints and cannot resume, so ask for the partition's maximum (2 days) and, once the smoke
# log prints its time per step, lower it while the job still waits:
#     scontrol update JobId=<long run id> TimeLimit=<hh:mm:ss>
# (TODO: verificar the throughput; the 2 smoke steps only give a rough number.) Then evaluate it
# (eval_ft.sbatch), queued after the long run:
#     ROUND=DEV CHECKPOINT=outputs/ft/full_lr1e-5/final TAG=full_lr1e-5 BASELINE_TAG=base FT_VERSION=v2 \
#         sbatch --dependency=afterok:<long run id> cluster/apuana/eval_ft.sbatch
# Follow it with: squeue -u $USER; tail -f cluster/apuana/logs/lwim-smoke-full-ft-<id>.out
#
# Knobs (environment variables):
#     RUN=full_smoke       output folder outputs/ft/<RUN>; must not exist (train_ft.py refuses a
#                          folder with train_log.jsonl or final/): resubmit with a new RUN
#     FT_VERSION=v2        dataset folder data/ft/<FT_VERSION> (train.jsonl, dev_mcr_format.jsonl)
#     BATCH_SIZE=4         per GPU, as the long run
#     N_VERIFY=20          items of dev_mcr_format.jsonl for the behaviour check
#     MIN_VRAM_GB=75       abort if the GPU we got is smaller
#     SAMPLE_S=5           seconds between memory samples
#     LONGEST=1            1 trains the 2 steps on the longest-audio items (memory peaks of
#                          the long run); 0 on 2 random batches of the whole train.jsonl
#     KEEP_WEIGHTS=0       1 keeps final/*.safetensors after a pass; by default they are deleted
#                          then (a bit-exact copy of the base model, 16 GB in the shared $HOME).
#                          After a failure they are always kept.
# Output in outputs/ft/<RUN>/: train_args.json, train_log.jsonl, final/ (train_end.json, config),
# memory_samples.csv, verify.json (the gate's report) and, with LONGEST=1, longest/train.jsonl.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

NODE="${SLURMD_NODENAME:-$(hostname 2>/dev/null || echo unknown)}"
echo "job ${SLURM_JOB_ID:-?} | node $NODE | partition ${SLURM_JOB_PARTITION:-?} | $(date '+%F %T')"
[[ -f SOURCE.txt ]] && sed 's/^/source | /' SOURCE.txt

GPUS=2
RUN="${RUN:-full_smoke}"
FT_VERSION="${FT_VERSION:-v2}"
BATCH_SIZE="${BATCH_SIZE:-4}"
N_VERIFY="${N_VERIFY:-20}"
MIN_VRAM_GB="${MIN_VRAM_GB:-75}"
SAMPLE_S="${SAMPLE_S:-5}"
KEEP_WEIGHTS="${KEEP_WEIGHTS:-0}"
LONGEST="${LONGEST:-1}"
DATA_DIR="data/ft/$FT_VERSION"
DEV_ITEMS="$DATA_DIR/dev_mcr_format.jsonl"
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
for knob in BATCH_SIZE N_VERIFY MIN_VRAM_GB SAMPLE_S; do
    if [[ ! "${!knob}" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: $knob must be a positive integer (got '${!knob}')."
        exit 1
    fi
done
if [[ "$LONGEST" != "0" && "$LONGEST" != "1" ]]; then
    echo "ERROR: LONGEST must be 0 or 1 (got '$LONGEST')."
    exit 1
fi
for file in "$DATA_DIR/train.jsonl" "$DEV_ITEMS"; do
    if [[ ! -f "$file" ]]; then
        echo "ERROR: $file not found. Build it locally and run cluster/apuana/push.sh"
        exit 1
    fi
done
if [[ -e "$OUT_DIR" ]]; then
    echo "ERROR: $OUT_DIR exists. The smoke test needs a fresh folder: submit with another RUN"
    echo "       (RUN=full_smoke2 ...) or move that folder away."
    exit 1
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
command -v torchrun >/dev/null 2>&1 || { echo "ERROR: torchrun not on PATH"; exit 1; }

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
    echo "ERROR: the smoke test needs $GPUS GPUs but the job has $ALLOCATED. Submit with --gres=gpu:$GPUS."
    exit 1
fi
# FSDP across MIG slices of the same card is impossible (NCCL: Duplicate GPU detected).
PHYSICAL=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ') || PHYSICAL=0
if [[ "$PHYSICAL" =~ ^[0-9]+$ ]] && [[ "$PHYSICAL" -lt "$GPUS" ]]; then
    echo "ERROR: $GPUS GPUs on $PHYSICAL physical card(s): MIG slices cannot do FSDP."
    exit 1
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

# --- memory sampling ----------------------------------------------------------------
# The cgroup holding this job's memory accounting: the job_<id> level when the path has one,
# cgroup v2 first, then v1. TODO: verificar the cgroup layout of Apuana's Slurm.
memory_cgroup() {
    local rel dir
    # The path may itself hold ':' (systemd unit names), so only the first two fields are cut.
    rel=$(sed -n 's/^0:://p' /proc/self/cgroup 2>/dev/null) || rel=""
    if [[ -n "$rel" ]]; then
        dir="/sys/fs/cgroup$rel"
        [[ "$dir" == *"/job_${SLURM_JOB_ID:-none}/"* ]] && dir="${dir%%/job_${SLURM_JOB_ID}/*}/job_${SLURM_JOB_ID}"
        [[ -f "$dir/memory.current" ]] && { echo "v2 $dir"; return; }
    fi
    rel=$(awk -F: '$2 ~ /(^|,)memory(,|$)/ {sub(/^[^:]*:[^:]*:/, ""); print}' /proc/self/cgroup 2>/dev/null) || rel=""
    if [[ -n "$rel" ]]; then
        dir="/sys/fs/cgroup/memory$rel"
        [[ "$dir" == *"/job_${SLURM_JOB_ID:-none}/"* ]] && dir="${dir%%/job_${SLURM_JOB_ID}/*}/job_${SLURM_JOB_ID}"
        [[ -f "$dir/memory.usage_in_bytes" ]] && { echo "v1 $dir"; return; }
    fi
    echo "none"
}
read -r CGROUP_VERSION CGROUP_DIR <<< "$(memory_cgroup) "
echo "memory cgroup: ${CGROUP_VERSION} ${CGROUP_DIR:-}"

bytes_to_gb() { awk -v b="$1" 'BEGIN {printf "%.1f", b / 2^30}'; }
cgroup_current_gb() {
    case "$CGROUP_VERSION" in
        v2) bytes_to_gb "$(cat "$CGROUP_DIR/memory.current" 2>/dev/null || echo 0)" ;;
        v1) bytes_to_gb "$(cat "$CGROUP_DIR/memory.usage_in_bytes" 2>/dev/null || echo 0)" ;;
        *) echo "NA" ;;
    esac
}
cgroup_peak_gb() {
    local file=""
    [[ "$CGROUP_VERSION" == "v2" ]] && file="$CGROUP_DIR/memory.peak"   # kernel 5.19+
    [[ "$CGROUP_VERSION" == "v1" ]] && file="$CGROUP_DIR/memory.max_usage_in_bytes"
    if [[ -n "$file" && -r "$file" ]]; then bytes_to_gb "$(cat "$file")"; else echo "NA"; fi
}

# Summed RSS (GB) of process $1 and all its descendants. Not the session: torchrun starts
# its workers with start_new_session=True, so `ps --sid` would leave out both ranks. Shared
# pages count once per process.
tree_rss_gb() {
    ps -e -o pid=,ppid=,rss= 2>/dev/null | awk -v root="$1" '
        { parent[$1] = $2; rss[$1] = $3 }
        END {
            for (pid in parent) {
                p = pid
                for (depth = 0; p != root && p in parent && depth < 64; depth++) p = parent[p]
                if (p == root) total += rss[pid]
            }
            printf "%.1f", total / 2^20
        }'
}
JOB_SHELL=$$
SAMPLES="$OUT_DIR/memory_samples.csv"
mkdir -p "$OUT_DIR"
echo "time,gpu_used_mib,rss_tree_gb,cgroup_gb" > "$SAMPLES"
# GPU memory used per GPU (MiB, ';' between GPUs), the summed RSS of the batch shell's process
# tree (torchrun, both ranks, their data loader workers, later the gate) and the cgroup's
# memory (page cache included).
sample_memory() {
    local now gpu rss cgroup
    while true; do
        now=$(date +%T)
        gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null \
              | tr -d ' ' | paste -sd ';') || gpu=""
        rss=$(tree_rss_gb "$JOB_SHELL") || rss="NA"
        cgroup=$(cgroup_current_gb)
        echo "$now,${gpu:-NA},$rss,$cgroup" >> "$SAMPLES"
        echo "mem | $now | gpu MiB ${gpu:-NA} | rss process tree ${rss} GB | cgroup ${cgroup} GB"
        sleep "$SAMPLE_S"
    done
}
sample_memory &
SAMPLER=$!
trap 'kill "$SAMPLER" 2>/dev/null || true' EXIT

memory_peaks() {
    echo "--- memory peaks ($1)"
    awk -F, 'NR > 1 {
        n = split($2, g, ";")
        for (i = 1; i <= n; i++) if (g[i] ~ /^[0-9]+$/ && g[i] + 0 > gpu[i]) gpu[i] = g[i] + 0
        if (n > ngpu) ngpu = n
        if ($3 ~ /^[0-9.]+$/ && $3 + 0 > rss) rss = $3 + 0
        if ($4 ~ /^[0-9.]+$/ && $4 + 0 > cg) cg = $4 + 0
    } END {
        for (i = 1; i <= ngpu; i++) printf "sampled peak | GPU %d: %d MiB (%.1f GB)\n", i - 1, gpu[i], gpu[i] / 1024
        printf "sampled peak | host RSS of the process tree %.1f GB | cgroup %.1f GB\n", rss, cg
    }' "$SAMPLES"
    echo "cgroup peak (kernel) | $(cgroup_peak_gb) GB"
    # sstat reads the running step from slurmd (sacct is down on Apuana); best effort.
    sstat --noheader -j "${SLURM_JOB_ID:-0}.batch" --format=MaxRSS,MaxRSSTask 2>/dev/null \
        | sed 's/^/sstat batch MaxRSS | /' || true
}

# --- training: lr 0, 2 steps ----------------------------------------------------------
N_TRAIN=$(grep -c . "$DATA_DIR/train.jsonl") || N_TRAIN=0
TRAIN_DIR="$DATA_DIR"
if [[ "$LONGEST" == "1" ]]; then
    # exactly the items of the 2 steps: each is used once, so both batches are long ones
    TRAIN_DIR="$OUT_DIR/longest"
    python scripts/longest_ft_items.py --data "$DATA_DIR" --n $(( 2 * BATCH_SIZE * GPUS )) \
        --out "$TRAIN_DIR"
fi
# The bf16 save writes about 16 GB (full model) at the very end: check the disk first.
mkdir -p "$(dirname "$OUT_DIR")"
FREE_GB=$(df --output=avail -BG "$(dirname "$OUT_DIR")" | tail -1 | tr -dc 0-9)
if [[ "${FREE_GB:-0}" -lt 25 ]]; then
    echo "ERROR: only ${FREE_GB:-?} GB free under $(dirname "$OUT_DIR"); the full model needs about 16 GB to save"
    exit 1
fi
echo "smoke | GPUs $GPUS (min VRAM ${VRAM_GB} GB) | data $TRAIN_DIR | out $OUT_DIR | batch $BATCH_SIZE per GPU"
echo "OMP_NUM_THREADS=$OMP_NUM_THREADS | HF_HOME=$HF_HOME"
CMD=(torchrun --standalone --nproc_per_node="$GPUS" scripts/train_ft.py --mode full
     --data "$TRAIN_DIR" --out "$OUT_DIR" --lr 0 --max-steps 2 --batch-size "$BATCH_SIZE"
     --grad-accum 1)
echo "=== ${CMD[*]} | $(date '+%F %T')"
status=0
"${CMD[@]}" || status=$?
echo "training exit $status | $(date '+%F %T')"

# torch peaks and time per step from train_ft.py's log; exit 2 when a step loss is not finite
# (the log writes nan and inf as strings)
loss_status=0
python - "$OUT_DIR" "$BATCH_SIZE" "$GPUS" "$N_TRAIN" "$LONGEST" <<'EOF' || loss_status=$?
import json, math, sys
from pathlib import Path

out, batch, gpus, n_items = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
longest = sys.argv[5] == "1"
log = out / "train_log.jsonl"
if not log.exists():
    sys.exit(print("train_log.jsonl not written"))
entries = [json.loads(line) for line in log.read_text().splitlines()]
steps = [e for e in entries if "loss" in e]
for e in steps:
    print(f"step {e['step']} | loss {e['loss']} | peak_vram_gb (rank 0) {e.get('peak_vram_gb')}"
          f" | peak_host_rss_gb (rank 0) {e.get('peak_host_rss_gb')}")
if len(steps) >= 2:
    per_step = steps[1]["time"] - steps[0]["time"]
    epoch_steps = math.ceil(n_items / (batch * gpus))
    hours = per_step * epoch_steps / 3600
    kind = "one step of the longest items, so it leans high" if longest else "one step measured"
    print(f"time per step {per_step:.1f} s (step 2) | 1 epoch = {epoch_steps} steps of {batch} x {gpus}"
          f" items: about {hours:.1f} h (rough: {kind})")
bad = [e["step"] for e in steps if not isinstance(e["loss"], (int, float)) or not math.isfinite(e["loss"])]
if bad:
    print(f"non-finite loss at steps {bad}")
    sys.exit(2)
EOF
memory_peaks "after training"
if [[ "$status" -ne 0 ]]; then
    echo "FAIL: training exited with $status; see the traceback above."
    exit "$status"
fi
if [[ "$loss_status" -ne 0 && "$loss_status" -ne 2 ]]; then
    echo "WARNING: the step-loss check itself failed (exit $loss_status); loss not checked."
fi
if [[ "$loss_status" -eq 2 ]]; then
    echo "FAIL: a step loss is not finite (see above)."
    exit 1
fi
if [[ ! -f "$OUT_DIR/final/train_end.json" ]]; then
    echo "FAIL: $OUT_DIR/final/train_end.json missing after a clean exit."
    exit 1
fi
sed 's/^/train_end | /' "$OUT_DIR/final/train_end.json"
du -sh "$OUT_DIR/final" 2>/dev/null || true

# --- the gate -----------------------------------------------------------------------
VERIFY=(python scripts/verify_full_checkpoint.py --checkpoint "$OUT_DIR/final"
        --items "$DEV_ITEMS" --n "$N_VERIFY" --expect-identical
        --report "$OUT_DIR/verify.json" --device cuda)
echo "=== ${VERIFY[*]} | $(date '+%F %T')"
verify_status=0
"${VERIFY[@]}" || verify_status=$?
echo "verify exit $verify_status | $(date '+%F %T')"
memory_peaks "end of job"

if [[ "$verify_status" -eq 0 && "$KEEP_WEIGHTS" != "1" ]]; then
    rm -f "$OUT_DIR"/final/*.safetensors
    echo "deleted $OUT_DIR/final/*.safetensors (bit-exact copy of the base model); KEEP_WEIGHTS=1 keeps them"
fi
if [[ "$verify_status" -eq 0 ]]; then
    echo "PASS: the full path writes the base model unchanged at lr 0. The long run may start."
else
    echo "FAIL: see $OUT_DIR/verify.json. A long run queued with afterok will not start."
fi
exit "$verify_status"
