#!/usr/bin/env bash
# Bring the cluster results to this machine. Run locally, with the CIn VPN on:
#     bash cluster/apuana/pull_results.sh
#
# outputs/ is copied into the local outputs/: the rounds in outputs/runs/<run>/ (the
# reproduction, R1/R3/R4, and the fine-tuning evaluations E1_bf16_<tag>/ and
# DEV_bf16_<tag>/), outputs/notebooks/, and the fine-tuning runs in outputs/ft/<run>/
# (final/ with the LoRA adapter or the bf16 weights of the full model, the folder that
# eval_ft.sbatch takes as ADAPTER or CHECKPOINT; train_args.json, train_log.jsonl).
# Cluster run names carry the precision (repro_bf16_...), so the local 4-bit runs
# (repro_4bit-audio-bf16_...) are never overwritten. Nothing is deleted on either side.
#
# The intermediate Trainer checkpoints (outputs/ft/<run>/checkpoint-*/, optimizer state
# included) stay on the cluster unless PULL_CHECKPOINTS=1.

set -euo pipefail

HOST="${APUANA_HOST:-apuana}"
REMOTE_DIR="${REMOTE_DIR:-listen-when-it-matters}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"

EXCLUDES=()
[[ "${PULL_CHECKPOINTS:-0}" == "1" ]] || EXCLUDES+=(--exclude '/ft/*/checkpoint-*/')

mkdir -p "$REPO/outputs" "$REPO/cluster/apuana/logs"
rsync -azP ${EXCLUDES[@]+"${EXCLUDES[@]}"} "$HOST:$REMOTE_DIR/outputs/" "$REPO/outputs/"
rsync -azP "$HOST:$REMOTE_DIR/cluster/apuana/logs/" "$REPO/cluster/apuana/logs/"
echo "results in $REPO/outputs"
du -sh "$REPO"/outputs/ft/*/ "$REPO"/outputs/runs/E1_* "$REPO"/outputs/runs/DEV_* 2>/dev/null || true
