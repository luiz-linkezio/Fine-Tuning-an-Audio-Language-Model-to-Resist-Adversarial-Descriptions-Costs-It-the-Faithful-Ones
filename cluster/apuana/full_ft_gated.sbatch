#!/bin/bash
#SBATCH --job-name=lwim-full-ft-gated
#SBATCH --partition=short-complex         # QoS complex: the full model needs more than 64 GB of host RAM
#SBATCH --gres=gpu:2                      # FSDP2 over 2 GPUs
#SBATCH --exclude=cluster-node[1-6,8]     # "top" tier: A100 80G (node7/9) or PRO 6000 96G (node10)
#SBATCH --ntasks=1                        # one task; torchrun starts one process per GPU
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00                 # the partition's maximum: smoke gate plus the long run
#SBATCH --output=cluster/apuana/logs/%x-%j.out

# Unused since D31 (2026-11-05). If the full model comes back, turn off the key/value cache in
# training (docs/resultados-finetuning.md, section 7).
#
# The smoke gate and the long full fine-tuning run in one allocation. Queued as two jobs
# (smoke, then the long run with --dependency=afterok), the node is free for a moment between
# them and another user's job can take it; here the long run starts on the same GPUs as soon as
# the gate passes, and does not start at all when it fails.
#
# Runs cluster/apuana/smoke_full_ft.sbatch and then cluster/apuana/train_ft.sbatch as plain bash
# scripts (their #SBATCH lines are comments there); each keeps its own checks and log lines.
# The long run measures its time budget just before its launch, so the minutes the gate used
# come off it by themselves.
#
# Knobs (environment; the defaults are the run planned in docs/decisoes.md):
#     FT_VERSION=v2                         dataset folder data/ft/<FT_VERSION>
#     SMOKE_RUN=full_smoke                  the gate's output folder outputs/ft/<SMOKE_RUN> (must not exist)
#     RUN=full_lr1e-5                       the long run's output folder outputs/ft/<RUN> (must not exist)
#     TRAIN_ARGS="--lr 1e-5 --epochs 1 --batch-size 4 --grad-accum 1"
#
# Submit from the project folder on the login node; the node goes on the command line:
#     sbatch --nodelist=cluster-node7 cluster/apuana/full_ft_gated.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
FT_VERSION="${FT_VERSION:-v2}"
SMOKE_RUN="${SMOKE_RUN:-full_smoke}"
LONG_RUN="${RUN:-full_lr1e-5}"
LONG_ARGS="${TRAIN_ARGS:---lr 1e-5 --epochs 1 --batch-size 4 --grad-accum 1}"

echo "=== gated full fine-tuning | job ${SLURM_JOB_ID:-?} | $(date '+%F %T') ==="
echo "=== 1/2 smoke gate: RUN=$SMOKE_RUN FT_VERSION=$FT_VERSION ==="
env RUN="$SMOKE_RUN" FT_VERSION="$FT_VERSION" bash cluster/apuana/smoke_full_ft.sbatch
status=$?
if [[ $status -ne 0 ]]; then
    echo "=== smoke gate FAILED (exit $status): the long run was not started ==="
    exit "$status"
fi

echo "=== 2/2 long run: RUN=$LONG_RUN TRAIN_ARGS=$LONG_ARGS | $(date '+%F %T') ==="
env MODE=full GPUS=2 RUN="$LONG_RUN" FT_VERSION="$FT_VERSION" TRAIN_ARGS="$LONG_ARGS" \
    bash cluster/apuana/train_ft.sbatch
status=$?
echo "=== long run finished with exit $status | $(date '+%F %T') ==="
exit "$status"
