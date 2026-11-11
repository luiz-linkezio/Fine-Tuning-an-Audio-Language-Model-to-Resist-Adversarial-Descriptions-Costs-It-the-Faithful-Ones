#!/usr/bin/env bash
# Copy to Apuana only what the cluster needs to run the reproduction notebook and the
# fine-tuning: the environment definition, the package, the scripts (train_ft.py,
# run_inference.py, evaluate.py, build_ft_dataset.py, ...), configs, splits and resources
# (resources/ft/ included), the notebook, the cluster scripts, the MCR-Bench data, our
# fine-tuning dataset (data/ft/<version>/: jsonl, manifest, removed.csv and audio/*.flac)
# and the MELD test and dev CSVs (data/meld_csv/, read by evaluate.py
# --exclude-ser-suspect). Run on your machine, from anywhere, with the CIn VPN on:
#     bash cluster/apuana/push.sh
#
# The cluster folder is not a git clone. SOURCE.txt records the commit and the
# local changes the copy came from, so a run can be traced back to the code. Every push
# rewrites it, and the jobs copy it to the top of their logs (the "source | ..." lines).
# Its last line names the fine-tuning dataset this push copied (FT_VERSION; no such line
# when the push skips it), which is not necessarily what a job reads: the datasets of
# earlier pushes stay on the cluster, and a job chooses its own when it is submitted
# (FT_VERSION or ITEMS). The jobs that read one print it themselves, with the sha256 of
# its manifest.json at job time, in a "dataset read by this job | ..." line
# (train_ft.sbatch, eval_ft.sbatch, smoke_full_ft.sbatch).
#
# Overrides: APUANA_HOST (ssh alias, default "apuana"), REMOTE_DIR (default
# "listen-when-it-matters", relative to the remote home), MCR_BENCH_ROOT (local data),
# FT_VERSION (dataset version under data/ft/, default v1; FT_VERSION="" skips it),
# MELD_CSV_DIR (local MELD CSVs, default ~/Datasets/ft-sources/meld/csv; skipped with a
# warning when missing).

set -euo pipefail

HOST="${APUANA_HOST:-apuana}"
REMOTE_DIR="${REMOTE_DIR:-listen-when-it-matters}"
DATA="${MCR_BENCH_ROOT:-$HOME/Datasets/MCR-Bench/MCR-Bench}"
FT_VERSION="${FT_VERSION-v1}"
MELD_CSV="${MELD_CSV_DIR:-$HOME/Datasets/ft-sources/meld/csv}"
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
    configs/
    splits/
    resources/
    notebooks/reproduction.ipynb
    cluster/apuana/
)

SOURCE_TMP="$(mktemp)"
trap 'rm -f "$SOURCE_TMP"' EXIT
{
    echo "pushed: $(date '+%F %T %z')"
    echo "commit: $(git -C "$REPO" rev-parse HEAD)"
    echo "branch: $(git -C "$REPO" rev-parse --abbrev-ref HEAD)"
    echo "local changes in the pushed files:"
    git -C "$REPO" status --short -- "${FILES[@]}" | sed 's/^/  /'
    # What this push copied, not what a job reads: the fine-tuning jobs print their own line.
    if [[ -n "$FT_VERSION" ]]; then
        echo "last ft dataset pushed (not necessarily what a job reads): data/ft/$FT_VERSION," \
            "manifest sha256 $(sha256sum "$FT_DATA/manifest.json" | cut -d' ' -f1)"
    fi
} > "$SOURCE_TMP"

ssh "$HOST" "mkdir -p '$REMOTE_DIR/cluster/apuana/logs' '$REMOTE_DIR/data/MCR-Bench' '$REMOTE_DIR/data/ft' '$REMOTE_DIR/data/meld_csv' '$REMOTE_DIR/outputs'"

# --relative keeps the paths (src/..., notebooks/...) under the remote folder.
# The local job logs (pulled from the cluster) do not go back up.
(cd "$REPO" && rsync -azP --relative --exclude '__pycache__' --exclude 'cluster/apuana/logs/' \
    "${FILES[@]}" "$HOST:$REMOTE_DIR/")
rsync -az "$SOURCE_TMP" "$HOST:$REMOTE_DIR/SOURCE.txt"

# The docs ask for --bwlimit on large transfers so the shared link is not saturated.
rsync -azP --bwlimit="${BWLIMIT:-10000}" "$DATA/" "$HOST:$REMOTE_DIR/data/MCR-Bench/"
# Only the processed dataset goes up (jsonl, manifest and the 16 kHz clips it uses);
# the raw sources stay on this machine. Nothing is deleted on the remote side.
if [[ -n "$FT_VERSION" ]]; then
    rsync -azP --bwlimit="${BWLIMIT:-10000}" "$FT_DATA/" "$HOST:$REMOTE_DIR/data/ft/$FT_VERSION/"
fi

if [[ -f "$MELD_CSV/test_sent_emo.csv" && -f "$MELD_CSV/dev_sent_emo.csv" ]]; then
    rsync -az "$MELD_CSV/test_sent_emo.csv" "$MELD_CSV/dev_sent_emo.csv" "$HOST:$REMOTE_DIR/data/meld_csv/"
else
    echo "WARNING: MELD CSVs not found in $MELD_CSV; eval_ft.sbatch EXCLUDE_SER_SUSPECT=1 will refuse to run"
fi

echo "done: $HOST:$REMOTE_DIR"
