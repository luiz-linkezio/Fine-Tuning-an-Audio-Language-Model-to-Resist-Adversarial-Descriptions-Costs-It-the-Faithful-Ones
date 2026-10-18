#!/usr/bin/env bash
# Copy to Apuana only what the cluster needs to run the reproduction notebook:
# the environment definition, the package, the scripts and splits, the notebook,
# the cluster scripts and the MCR-Bench data. Run on your machine, from anywhere, with the CIn VPN on:
#     bash cluster/apuana/push.sh
#
# The cluster folder is not a git clone. SOURCE.txt records the commit and the
# local changes the copy came from, so a run can be traced back to the code.
#
# Overrides: APUANA_HOST (ssh alias, default "apuana"), REMOTE_DIR (default
# "listen-when-it-matters", relative to the remote home), MCR_BENCH_ROOT (local data).

set -euo pipefail

HOST="${APUANA_HOST:-apuana}"
REMOTE_DIR="${REMOTE_DIR:-listen-when-it-matters}"
DATA="${MCR_BENCH_ROOT:-$HOME/Datasets/MCR-Bench/MCR-Bench}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"

for task in AQA SER VSC; do
    [[ -f "$DATA/$task/$task.json" ]] || { echo "ERROR: $DATA/$task/$task.json not found (set MCR_BENCH_ROOT)"; exit 1; }
done

FILES=(
    pyproject.toml uv.lock .python-version README.md
    src/
    scripts/
    splits/
    notebooks/reproduction.ipynb
    cluster/apuana/setup_env.sh
    cluster/apuana/run_reproduction.sbatch
    cluster/apuana/run_method.sbatch
)

SOURCE_TMP="$(mktemp)"
trap 'rm -f "$SOURCE_TMP"' EXIT
{
    echo "pushed: $(date '+%F %T %z')"
    echo "commit: $(git -C "$REPO" rev-parse HEAD)"
    echo "branch: $(git -C "$REPO" rev-parse --abbrev-ref HEAD)"
    echo "local changes in the pushed files:"
    git -C "$REPO" status --short -- "${FILES[@]}" | sed 's/^/  /'
} > "$SOURCE_TMP"

ssh "$HOST" "mkdir -p '$REMOTE_DIR/cluster/apuana/logs' '$REMOTE_DIR/data/MCR-Bench' '$REMOTE_DIR/outputs'"

# --relative keeps the paths (src/..., notebooks/...) under the remote folder.
(cd "$REPO" && rsync -azP --relative --exclude '__pycache__' "${FILES[@]}" "$HOST:$REMOTE_DIR/")
rsync -az "$SOURCE_TMP" "$HOST:$REMOTE_DIR/SOURCE.txt"

# The docs ask for --bwlimit on large transfers so the shared link is not saturated.
rsync -azP --bwlimit="${BWLIMIT:-10000}" "$DATA/" "$HOST:$REMOTE_DIR/data/MCR-Bench/"

echo "done: $HOST:$REMOTE_DIR"
