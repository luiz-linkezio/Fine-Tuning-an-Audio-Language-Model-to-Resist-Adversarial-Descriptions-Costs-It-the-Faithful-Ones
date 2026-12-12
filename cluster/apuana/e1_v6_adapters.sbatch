#!/bin/bash
#SBATCH --job-name=lwim-e1-v6
#SBATCH --partition=short-simple
#SBATCH --gres=gpu:1
#SBATCH --exclude=cluster-node[1-6,8]     # a GPU of 80 GB or more: two processes run side by side
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=09:00:00
#SBATCH --output=cluster/apuana/logs/%x-%j.out

# One allocation for the MCR-Bench rounds (E1) of the three v6 adapters and the short validation
# rounds that were queued as separate jobs, two processes at a time on one GPU. Decision D52.
# Same commands as cluster/apuana/eval_ft.sbatch (ROUND=E1, BASELINE_TAG=base,
# EXCLUDE_SER_SUSPECT=1) and eval_ckpts.sbatch / eval_ft.sbatch with GENERATE=1 (DEV rounds).
# Every round resumes by itself: a timed-out job is resubmitted as is.
# Submit from the project folder: sbatch cluster/apuana/e1_v6_adapters.sbatch
#
# Provenance: this file was written for job 30098 (2026-11-12) and lived outside the repository
# (~/.cache/lwim_e1_all.sbatch on the cluster); it was copied here on 2026-12-12 as found there,
# with only the line above changed.

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
NODE="${SLURMD_NODENAME:-$(hostname 2>/dev/null || echo unknown)}"
echo "job ${SLURM_JOB_ID:-?} | node $NODE | partition ${SLURM_JOB_PARTITION:-?} | $(date '+%F %T')"
[[ -f SOURCE.txt ]] && sed 's/^/source | /' SOURCE.txt
export HF_HOME="${HF_HOME:-${SCRATCH:-$HOME/.cache}/huggingface}"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export MELD_CSV_DIR="$SLURM_SUBMIT_DIR/data/meld_csv"
export MCR_BENCH_ROOT="$SLURM_SUBMIT_DIR/data/MCR-Bench"
# shellcheck disable=SC1091
source .venv/bin/activate
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || echo "WARNING: nvidia-smi failed"
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "ERROR: torch cannot use the GPU"; exit 1; }
VRAM_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | sort -n | head -1 | awk '{print int($1/1024)}')
[[ "$VRAM_GB" =~ ^[0-9]+$ && "$VRAM_GB" -ge 60 ]] || { echo "ERROR: got a ${VRAM_GB} GB GPU; two processes need 60 GB"; exit 1; }
for f in test dev; do [[ -f "$MELD_CSV_DIR/${f}_sent_emo.csv" ]] || { echo "ERROR: $MELD_CSV_DIR/${f}_sent_emo.csv not found"; exit 1; }; done
[[ -f outputs/runs/E1_bf16_base/manifest.json ]] || { echo "ERROR: baseline run E1_bf16_base not found"; exit 1; }
echo "data: $MCR_BENCH_ROOT"
LOGS="cluster/apuana/logs/${SLURM_JOB_NAME:-lwim-e1-v6}-${SLURM_JOB_ID:-0}"

e1() {  # RUN TAG: the E1 round of the final adapter of RUN, then the metrics
    local adapter="outputs/ft/$1/final" tag="$2"
    [[ -f "$adapter/adapter_config.json" ]] || { echo "ERROR: $adapter/adapter_config.json not found"; return 1; }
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

dev_rounds() {  # the spoken control and the degraded copies of the v6 validation
    local C=data/ft/v6/dev_spoken_control.jsonl D=data/ft/v6/dev_paired_degraded.jsonl
    local plan=(
        "-|base_gen_v6_dev_spoken_control|$C"
        "outputs/ft/E2_1_base/final|E2_1_final_gen_dev_spoken_control|$C"
        "outputs/ft/E3_follow/final|E3_final_gen_dev_spoken_control|$C"
        "outputs/ft/E2_2_label/final|E2_2_final_gen_dev_paired_degraded|$D"
        "outputs/ft/E2_1_base/final|E2_1_final_gen_dev_paired_degraded|$D"
        "-|base_gen_v6_dev_paired_degraded|$D"
        "outputs/ft/E3_follow/final|E3_final_gen_dev_paired_degraded|$D"
        "outputs/ft/lora_r16_lr1e-4/final|lora_r16_gen_v6_dev_spoken_control|$C"
        "outputs/ft/retrain_D_v4_consistency/final|retrain_D_gen_v6_dev_spoken_control|$C"
        "outputs/ft/E_v5/final|E_v5_final_gen_v6_dev_spoken_control|$C"
    )
    local entry adapter tag items
    for entry in "${plan[@]}"; do
        IFS='|' read -r adapter tag items <<< "$entry"
        local args=(--round DEV --precision bf16 --out outputs/runs --items "$items" --tag "$tag" --generate)
        if [[ "$adapter" != "-" ]]; then
            [[ -f "$adapter/adapter_config.json" ]] || { echo "WARNING: $adapter not found; skipping"; continue; }
            args+=(--adapter "$adapter")
        fi
        echo "=== run_inference ${args[*]} | $(date '+%F %T')"
        python scripts/run_inference.py "${args[@]}" || echo "WARNING: the round of $tag stopped with an error"
    done
    echo "done | $(date '+%F %T')"
}

# Phase 1: M11 (the recorded exception, D52) and M10 side by side.
echo "phase 1: E1 of E2_2_final and E2_1_final | $(date '+%F %T')"
e1 E2_2_label E2_2_final > "$LOGS-E2_2.out" 2>&1 &
P1=$!
sleep 180   # the first process loads its model before the second starts
e1 E2_1_base E2_1_final > "$LOGS-E2_1.out" 2>&1 &
P2=$!
wait "$P1"; echo "E1 of E2_2_final: exit $? | $(date '+%F %T')"
wait "$P2"; echo "E1 of E2_1_final: exit $? | $(date '+%F %T')"

# Phase 2: M12 beside the short validation rounds.
echo "phase 2: E1 of E3_final and the DEV rounds | $(date '+%F %T')"
e1 E3_follow E3_final > "$LOGS-E3.out" 2>&1 &
P3=$!
sleep 180
dev_rounds > "$LOGS-dev.out" 2>&1 &
P4=$!
wait "$P3"; echo "E1 of E3_final: exit $? | $(date '+%F %T')"
wait "$P4"; echo "DEV rounds: exit $? | $(date '+%F %T')"
echo "done | $(date '+%F %T')"
