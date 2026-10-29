#!/usr/bin/env bash
# Copy to Apuana only what the cluster needs to run the reproduction notebook and the
# fine-tuning: the environment definition, the package, the scripts, splits and
# resources, the notebook, the cluster scripts, the MCR-Bench data and our fine-tuning
# dataset (data/ft/<version>/). Run on your machine, from anywhere, with the CIn VPN on:
#     bash cluster/apuana/push.sh
#
# The cluster folder is not a git clone. SOURCE.txt records the commit and the
# local changes the copy came from, so a run can be traced back to the code.
#
# Overrides: APUANA_HOST (ssh alias, default "apuana"), REMOTE_DIR (default
# "listen-when-it-matters", relative to the remote home), MCR_BENCH_ROOT (local data),
# FT_VERSION (dataset version under data/ft/, default v1; FT_VERSION="" skips it).

set -euo pipefail

HOST="${APUANA_HOST:-apuana}"
REMOTE_DIR="${REMOTE_DIR:-listen-when-it-matters}"
DATA="${MCR_BENCH_ROOT:-$HOME/Datasets/MCR-Bench/MCR-Bench}"
FT_VERSION="${FT_VERSION-v1}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"

for task in AQA SER VSC; do
    [[ -f "$DATA/$task/$task.json" ]] || { echo "ERROR: $DATA/$task/$task.json not found (set MCR_BENCH_ROOT)"; exit 1; }
done
FT_DATA="$REPO/data/ft/$FT_VERSION"
if [[ -n "$FT_VERSION" && ! -f "$FT_DATA/manifest.json" ]]; then
    echo "ERROR: $FT_DATA/manifest.json not found (build it with scripts/build_ft_dataset.py, or FT_VERSION= to skip)"
    exit 1
fi

FILES=(
    pyproject.toml uv.lock .python-version README.md
    src/
    scripts/
    splits/
    resources/
    notebooks/reproduction.ipynb
    cluster/apuana/setup_env.sh
    cluster/apuana/run_reproduction.sbatch
    cluster/apuana/run_method.sbatch
    cluster/apuana/train_ft.sbatch
    cluster/apuana/eval_ft.sbatch
)

SOURCE_TMP="$(mktemp)"
trap 'rm -f "$SOURCE_TMP"' EXIT
{
    echo "pushed: $(date '+%F %T %z')"
    echo "commit: $(git -C "$REPO" rev-parse HEAD)"
    echo "branch: $(git -C "$REPO" rev-parse --abbrev-ref HEAD)"
    echo "local changes in the pushed files:"
    git -C "$REPO" status --short -- "${FILES[@]}" | sed 's/^/  /'
    if [[ -n "$FT_VERSION" ]]; then
        echo "ft dataset: data/ft/$FT_VERSION, manifest sha256 $(sha256sum "$FT_DATA/manifest.json" | cut -d' ' -f1)"
    fi
} > "$SOURCE_TMP"

ssh "$HOST" "mkdir -p '$REMOTE_DIR/cluster/apuana/logs' '$REMOTE_DIR/data/MCR-Bench' '$REMOTE_DIR/data/ft' '$REMOTE_DIR/outputs'"

# --relative keeps the paths (src/..., notebooks/...) under the remote folder.
(cd "$REPO" && rsync -azP --relative --exclude '__pycache__' "${FILES[@]}" "$HOST:$REMOTE_DIR/")
rsync -az "$SOURCE_TMP" "$HOST:$REMOTE_DIR/SOURCE.txt"

# The docs ask for --bwlimit on large transfers so the shared link is not saturated.
rsync -azP --bwlimit="${BWLIMIT:-10000}" "$DATA/" "$HOST:$REMOTE_DIR/data/MCR-Bench/"
# Only the processed dataset goes up (jsonl, manifest and the 16 kHz clips it uses);
# the raw sources stay on this machine. Nothing is deleted on the remote side.
if [[ -n "$FT_VERSION" ]]; then
    rsync -azP --bwlimit="${BWLIMIT:-10000}" "$FT_DATA/" "$HOST:$REMOTE_DIR/data/ft/$FT_VERSION/"
fi

echo "done: $HOST:$REMOTE_DIR"
