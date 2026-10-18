#!/usr/bin/env bash
# Bring the cluster results to this machine. Run locally, with the CIn VPN on:
#     bash cluster/apuana/pull_results.sh
#
# outputs/runs/<run>/ and outputs/notebooks/ are copied into the local outputs/.
# Cluster run names carry the precision (repro_bf16_...), so the local 4-bit runs
# (repro_4bit-audio-bf16_...) are never overwritten. Nothing is deleted on either side.

set -euo pipefail

HOST="${APUANA_HOST:-apuana}"
REMOTE_DIR="${REMOTE_DIR:-listen-when-it-matters}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"

mkdir -p "$REPO/outputs" "$REPO/cluster/apuana/logs"
rsync -azP "$HOST:$REMOTE_DIR/outputs/" "$REPO/outputs/"
rsync -azP "$HOST:$REMOTE_DIR/cluster/apuana/logs/" "$REPO/cluster/apuana/logs/"
echo "results in $REPO/outputs"
