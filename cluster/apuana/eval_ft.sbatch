#!/bin/bash
#SBATCH --job-name=lwim-eval-ft
#SBATCH --partition=short-simple          # half node, 2 days, priority 100
#SBATCH --gres=gpu:1
#SBATCH --exclude=cluster-node[1-6,8]     # "top" tier; --exclude=cluster-node6 MIN_VRAM_GB=20 widens to any whole GPU
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8                 # audio decoding (librosa)
#SBATCH --mem=32G                         # bf16 checkpoint (~16 GB) passes through host RAM; QoS simple caps 64 GB per user, so 2 evals fit
#SBATCH --time=12:00:00                   # TODO: verificar; E1 is 3,000 x 4 calls with generation
#SBATCH --output=cluster/apuana/logs/%x-%j.out

# Evaluate the base model or a fine-tuned one, in bf16: scripts/run_inference.py and then
# scripts/evaluate.py on the run it wrote. Submit from the project folder:
#     # base model on our three validation sets, then on MCR-Bench
#     # every DEV uses the v2 validation files (D23): pass FT_VERSION=v2, the default is v1
#     ROUND=DEV TAG=base_v2 FT_VERSION=v2 sbatch cluster/apuana/eval_ft.sbatch
#     ROUND=E1 TAG=base sbatch cluster/apuana/eval_ft.sbatch
#     # a LoRA adapter and the full model, compared with the base model (the full model is
#     # unused since D31, 2026-11-05)
#     ROUND=DEV ADAPTER=outputs/ft/lora_r16_lr1e-4/final TAG=lora_r16_lr1e-4_v2 FT_VERSION=v2 BASELINE_TAG=base_v2 \
#         sbatch cluster/apuana/eval_ft.sbatch
#     ROUND=E1 CHECKPOINT=outputs/ft/full_lr1e-5/final TAG=full BASELINE_TAG=base EXCLUDE_SER_SUSPECT=1 \
#         sbatch cluster/apuana/eval_ft.sbatch
#     # smoke test: 5 items per task
#     ROUND=E1 TAG=smoke LIMIT=5 sbatch --time=00:30:00 cluster/apuana/eval_ft.sbatch
#
# Knobs (environment variables):
#     ROUND=DEV|E1|R3|R4      required (R1 needs --reference; use run_method.sbatch)
#     ADAPTER=<dir>           LoRA adapter folder written by train_ft.py (outputs/ft/<run>/final), or
#     CHECKPOINT=<dir>        full fine-tuned model folder (outputs/ft/<run>/final); not both.
#                             Either one needs TAG. The checkpoint-*/ folders are Trainer state.
#     TAG=<name>              run folder outputs/runs/<ROUND>_bf16_<TAG>
#     ITEMS="a.jsonl b.jsonl" DEV only: one run per file, tagged <TAG>_<file stem>
#                             (default: the three dev_*.jsonl of data/ft/<FT_VERSION>, plus
#                             dev_spoken_control.jsonl (v5 on) and dev_paired.jsonl when the
#                             folder has them, from v4 on: run DEV_bf16_<TAG>_dev_paired, then
#                             scripts/shortcut_report.py into <run>/shortcuts/, with the spoken
#                             control of DEV_bf16_<TAG>_dev_spoken_control when it exists)
#     FT_VERSION=v1           dataset folder for the default ITEMS (DEV evaluations use v2, D23)
#     LIMIT=5                 first N items per task (smoke test). Without TAG the run is *_n5;
#                             DEV tags get the suffix _n5 too (<TAG>_<file stem>_n5), so a
#                             smoke run never shares the folder of a full run
#     BASELINE_TAG=<name>     evaluate.py --baseline outputs/runs/<ROUND>_bf16_<BASELINE_TAG>[_<file stem>][_n<LIMIT>]
#     EXCLUDE_SER_SUSPECT=1   also evaluate.py --exclude-ser-suspect, after the run with all
#                             items (metrics_no_ser_suspect.*; not DEV: only MCR-Bench SER
#                             items can be suspect). Needs the MELD test and dev CSVs in
#                             MELD_CSV_DIR (default data/meld_csv, pushed by push.sh)
#     EVALUATE=0|1            run evaluate.py (default 1 for DEV and E1, 0 for R3 and R4)
#     GENERATE=1              DEV only: also store the greedy answer of every item
#                             (run_inference.py --generate), as E1 does. The settings differ
#                             from a score-only run, so give it a TAG of its own: on a
#                             score-only folder the run stops at the manifest check
#     MIN_VRAM_GB=40          abort if the GPU we got is smaller
#     ALLOW_PARTIAL=1         evaluate weights of an unfinished training run anyway. Without it
#                             the job exits before loading the model when ADAPTER/CHECKPOINT
#                             holds train_end.json with "stopped_early": true (the time budget
#                             stopped the run), or is a final/ folder without train_end.json
#                             (cut short while train_ft.py wrote it)
#
# Every round resumes by itself: a timed-out job is resubmitted as is.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

NODE="${SLURMD_NODENAME:-$(hostname 2>/dev/null || echo unknown)}"
echo "job ${SLURM_JOB_ID:-?} | node $NODE | partition ${SLURM_JOB_PARTITION:-?} | $(date '+%F %T')"
[[ -f SOURCE.txt ]] && sed 's/^/source | /' SOURCE.txt

PRECISION=bf16
ROUND="${ROUND:-}"
ADAPTER="${ADAPTER:-}"
CHECKPOINT="${CHECKPOINT:-}"
TAG="${TAG:-}"
FT_VERSION="${FT_VERSION:-v1}"
ITEMS="${ITEMS:-}"
LIMIT="${LIMIT:-}"
BASELINE_TAG="${BASELINE_TAG:-}"
EXCLUDE_SER_SUSPECT="${EXCLUDE_SER_SUSPECT:-0}"
ALLOW_PARTIAL="${ALLOW_PARTIAL:-0}"
GENERATE="${GENERATE:-0}"
export MELD_CSV_DIR="${MELD_CSV_DIR:-$SLURM_SUBMIT_DIR/data/meld_csv}"
MIN_VRAM_GB="${MIN_VRAM_GB:-40}"
RUNS_DIR="outputs/runs"
VENV="${VENV:-$SLURM_SUBMIT_DIR/.venv}"
export HF_HOME="${HF_HOME:-${SCRATCH:-$HOME/.cache}/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}"

# --- arguments ----------------------------------------------------------------------
case "$ROUND" in
    DEV|E1) EVALUATE="${EVALUATE:-1}" ;;
    R3|R4)  EVALUATE="${EVALUATE:-0}" ;;
    *) echo "ERROR: ROUND must be DEV, E1, R3 or R4 (got '${ROUND}')."; exit 1 ;;
esac
if [[ "$GENERATE" == "1" && "$ROUND" != "DEV" ]]; then
    echo "ERROR: GENERATE only applies to ROUND=DEV (E1 and R4 always generate)."
    exit 1
fi
if [[ -n "$ADAPTER" && -n "$CHECKPOINT" ]]; then
    echo "ERROR: set ADAPTER or CHECKPOINT, not both."
    exit 1
fi
if [[ -n "$ADAPTER$CHECKPOINT" && -z "$TAG" ]]; then
    echo "ERROR: a fine-tuned model needs TAG, or its run would land in the base model's folder."
    exit 1
fi
if [[ -n "$ADAPTER" && ! -f "$ADAPTER/adapter_config.json" ]]; then
    echo "ERROR: $ADAPTER/adapter_config.json not found."
    [[ -f "$ADAPTER/final/adapter_config.json" ]] && echo "       train_ft.py writes the adapter to final/: ADAPTER=$ADAPTER/final"
    exit 1
fi
if [[ -n "$CHECKPOINT" && ! -f "$CHECKPOINT/config.json" ]]; then
    echo "ERROR: $CHECKPOINT/config.json not found."
    [[ -f "$CHECKPOINT/final/config.json" ]] && echo "       train_ft.py writes the model to final/: CHECKPOINT=$CHECKPOINT/final"
    exit 1
fi
# Weights of an unfinished training run (train_ft.py: final/train_end.json says stopped_early,
# or final/ has no train_end.json) are refused unless ALLOW_PARTIAL=1.
WEIGHTS="${ADAPTER:-$CHECKPOINT}"
if [[ -n "$WEIGHTS" ]]; then
    PARTIAL=""
    if [[ -f "$WEIGHTS/train_end.json" ]]; then
        if grep -Eq '"stopped_early": *true' "$WEIGHTS/train_end.json"; then
            PARTIAL="is from a run its time budget stopped: $(tr -d '\n' < "$WEIGHTS/train_end.json")"
        fi
    elif [[ "$(basename "$(cd "$WEIGHTS" && pwd -P)")" == "final" ]]; then
        PARTIAL="has no train_end.json: train_ft.py was cut short while writing it"
    fi
    if [[ -n "$PARTIAL" ]]; then
        if [[ "$ALLOW_PARTIAL" != "1" ]]; then
            echo "ERROR: $WEIGHTS $PARTIAL"
            echo "       Resume the training (resubmit train_ft.sbatch with the same RUN), or set"
            echo "       ALLOW_PARTIAL=1 to evaluate these weights anyway."
            exit 1
        fi
        echo "WARNING: $WEIGHTS $PARTIAL (ALLOW_PARTIAL=1)"
    fi
fi
if [[ "$EXCLUDE_SER_SUSPECT" == "1" ]]; then
    if [[ "$ROUND" == "DEV" ]]; then
        echo "ERROR: EXCLUDE_SER_SUSPECT only applies to MCR-Bench rounds; DEV has no suspect items."
        exit 1
    fi
    for split in test dev; do
        [[ -f "$MELD_CSV_DIR/${split}_sent_emo.csv" ]] || {
            echo "ERROR: $MELD_CSV_DIR/${split}_sent_emo.csv not found (push.sh copies it to data/meld_csv)."
            exit 1
        }
    done
fi
if [[ -n "$LIMIT" && ! "$LIMIT" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: LIMIT must be a positive integer (got '${LIMIT}')."
    exit 1
fi

# Folder name written by run_inference.py (run_folder_name): <round>_<precision>_<tag>, or
# <round>_<precision>_n<limit> without a tag, or <round>_<precision> with neither.
run_name() {
    local tag="$1" suffix
    suffix="${tag:-${LIMIT:+n$LIMIT}}"
    echo "${ROUND}_${PRECISION}${suffix:+_$suffix}"
}

# One entry per run: "<items file or ->|<tag>|<baseline tag>".
PLAN=()
if [[ "$ROUND" == "DEV" ]]; then
    if [[ -z "$ITEMS" ]]; then
        ITEMS="data/ft/$FT_VERSION/dev_seen.jsonl data/ft/$FT_VERSION/dev_heldout.jsonl data/ft/$FT_VERSION/dev_mcr_format.jsonl"
        # v5 on: the spoken control (the neutral item with a neutral sentence spoken after the
        # clip). It goes before dev_paired, whose report reads the control run.
        CONTROL="data/ft/$FT_VERSION/dev_spoken_control.jsonl"
        [[ -f "$CONTROL" ]] && ITEMS="$ITEMS $CONTROL"
        # v4 on: the paired validation (every unit in the four conditions, clean and degraded).
        PAIRED="data/ft/$FT_VERSION/dev_paired.jsonl"
        [[ -f "$PAIRED" ]] && ITEMS="$ITEMS $PAIRED"
    fi
    read -r -a ITEM_FILES <<< "$ITEMS"
    [[ "${#ITEM_FILES[@]}" -gt 0 ]] || { echo "ERROR: ITEMS is empty."; exit 1; }
    for file in "${ITEM_FILES[@]}"; do
        [[ -f "$file" ]] || { echo "ERROR: $file not found (push it with cluster/apuana/push.sh)"; exit 1; }
        # The tag always holds the file stem, so run_inference.py would ignore LIMIT in the
        # folder name: add it here.
        stem="$(basename "$file" .jsonl)${LIMIT:+_n$LIMIT}"
        PLAN+=("$file|${TAG:+${TAG}_}$stem|${BASELINE_TAG:+${BASELINE_TAG}_$stem}")
    done
else
    [[ -z "$ITEMS" ]] || { echo "ERROR: ITEMS only applies to ROUND=DEV."; exit 1; }
    PLAN+=("-|$TAG|$BASELINE_TAG")
fi

# The data this job reads. DEV: the folder of every items file (ITEMS may name files of
# several datasets), with the sha256 of its manifest.json as it is on the cluster now. The
# other rounds read MCR-Bench only, whatever FT_VERSION says. The "source |" lines of the
# log describe the last push, whose dataset may be another one.
# manifest_note <dataset folder> never fails the job.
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
if [[ "$ROUND" == "DEV" ]]; then
    SEEN_DIRS=" "
    for file in "${ITEM_FILES[@]}"; do
        dir="$(dirname -- "$file")"
        if [[ "$SEEN_DIRS" != *" $dir "* ]]; then
            SEEN_DIRS+="$dir "
            echo "dataset read by this job | $dir, $(manifest_note "$dir")"
        fi
    done
else
    echo "dataset read by this job | data/MCR-Bench (no data/ft dataset in round $ROUND)"
fi

if [[ "$EVALUATE" == "1" ]]; then
    for entry in "${PLAN[@]}"; do
        IFS='|' read -r _ tag baseline_tag <<< "$entry"
        [[ -n "$baseline_tag" && "$baseline_tag" != "$tag" ]] || continue
        baseline="$RUNS_DIR/$(run_name "$baseline_tag")"
        if [[ ! -f "$baseline/manifest.json" ]]; then
            echo "ERROR: baseline run $baseline not found (run the base model with TAG=$BASELINE_TAG first)."
            exit 1
        fi
    done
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

nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || echo "WARNING: nvidia-smi failed"
if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "ERROR: torch cannot use the GPU (it would run on CPU)."
    python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'archs', torch._C._cuda_getArchFlags() if torch.version.cuda else 'none')" || true
    exit 1
fi
VRAM_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null \
          | sort -n | head -1 | awk '{print int($1/1024)}')
if [[ "$VRAM_GB" =~ ^[0-9]+$ ]] && [[ "$VRAM_GB" -lt "$MIN_VRAM_GB" ]]; then
    echo "ERROR: got a ${VRAM_GB} GB GPU, below MIN_VRAM_GB=${MIN_VRAM_GB}."
    exit 1
fi
# The processor (and, without CHECKPOINT, the weights) always come from the pinned revision.
if ! python -c "
from transformers import AutoConfig
AutoConfig.from_pretrained('Qwen/Qwen2-Audio-7B-Instruct', revision='0a095220c30b7b31434169c3086508ef3ea5bf0a')
" >/dev/null 2>&1; then
    echo "ERROR: the model is not in HF_HOME=$HF_HOME. On the login node: bash cluster/apuana/setup_env.sh"
    exit 1
fi

# --- MCR-Bench on the node's local disk (fastest storage, wiped at the end of the job)
# Our DEV files are read in place: their audio_path is relative to the jsonl folder.
if [[ "$ROUND" != "DEV" ]]; then
    DATA_SRC="$SLURM_SUBMIT_DIR/data/MCR-Bench"
    if [[ -n "${SLURM_TMPDIR:-}" && -d "$SLURM_TMPDIR" ]]; then
        rsync -a "$DATA_SRC/" "$SLURM_TMPDIR/MCR-Bench/"
        export MCR_BENCH_ROOT="$SLURM_TMPDIR/MCR-Bench"
    else
        export MCR_BENCH_ROOT="$DATA_SRC"
    fi
    echo "data: $MCR_BENCH_ROOT"
fi
MODEL_DESC="base"
[[ -n "$ADAPTER" ]] && MODEL_DESC="adapter $ADAPTER"
[[ -n "$CHECKPOINT" ]] && MODEL_DESC="checkpoint $CHECKPOINT"
echo "round $ROUND | model $MODEL_DESC | limit ${LIMIT:-all} | HF_HOME=$HF_HOME"

# --- inference, then metrics ---------------------------------------------------------
for entry in "${PLAN[@]}"; do
    IFS='|' read -r items tag baseline_tag <<< "$entry"
    ARGS=(--round "$ROUND" --precision "$PRECISION" --out "$RUNS_DIR")
    [[ "$items" != "-" ]] && ARGS+=(--items "$items")
    [[ -n "$tag" ]] && ARGS+=(--tag "$tag")
    [[ -n "$LIMIT" ]] && ARGS+=(--limit "$LIMIT")
    [[ -n "$ADAPTER" ]] && ARGS+=(--adapter "$ADAPTER")
    [[ -n "$CHECKPOINT" ]] && ARGS+=(--checkpoint "$CHECKPOINT")
    [[ "$GENERATE" == "1" ]] && ARGS+=(--generate)
    echo "=== run_inference ${ARGS[*]} | $(date '+%F %T')"
    python scripts/run_inference.py "${ARGS[@]}"

    [[ "$EVALUATE" == "1" ]] || continue
    RUN_DIR="$RUNS_DIR/$(run_name "$tag")"
    EVAL_ARGS=(--run "$RUN_DIR")
    if [[ -n "$baseline_tag" && "$baseline_tag" != "$tag" ]]; then
        EVAL_ARGS+=(--baseline "$RUNS_DIR/$(run_name "$baseline_tag")")
    fi
    # The MCR-Bench split file only cuts MCR items (E1); our DEV items are not in it.
    [[ "$ROUND" != "DEV" ]] && EVAL_ARGS+=(--splits splits/mcr_bench.json)
    echo "=== evaluate ${EVAL_ARGS[*]} | $(date '+%F %T')"
    python scripts/evaluate.py "${EVAL_ARGS[@]}"
    # Both numbers are reported (design, Section 8): all items (metrics.*) and without the
    # suspect SER items (metrics_no_ser_suspect.*).
    if [[ "$EXCLUDE_SER_SUSPECT" == "1" ]]; then
        echo "=== evaluate ${EVAL_ARGS[*]} --exclude-ser-suspect | $(date '+%F %T')"
        python scripts/evaluate.py "${EVAL_ARGS[@]}" --exclude-ser-suspect
    fi
    # dev_paired: rescue, harm, corruption and the selection numbers of this run alone, in
    # <run>/shortcuts/. The choice between runs is made afterwards with shortcut_report.py
    # over all candidates. A LIMIT run leaves units incomplete, hence --allow-partial.
    if [[ "$items" != "-" && "$(basename "$items" .jsonl)" == "dev_paired" ]]; then
        SHORTCUT_ARGS=(--runs "$RUN_DIR" --items "$items" --out "$RUN_DIR/shortcuts")
        if [[ -n "$baseline_tag" && "$baseline_tag" != "$tag" ]]; then
            SHORTCUT_ARGS+=(--baseline "$RUNS_DIR/$(run_name "$baseline_tag")")
        fi
        # v5: the control run of the same model, when this job (or an earlier one) made it.
        control_items="$(dirname "$items")/dev_spoken_control.jsonl"
        control_run="$RUNS_DIR/$(run_name "${tag/dev_paired/dev_spoken_control}")"
        if [[ -f "$control_items" && -f "$control_run/manifest.json" ]]; then
            SHORTCUT_ARGS+=(--control-items "$control_items" --control-runs "$control_run")
        fi
        [[ -n "$LIMIT" ]] && SHORTCUT_ARGS+=(--allow-partial)
        echo "=== shortcut_report ${SHORTCUT_ARGS[*]} | $(date '+%F %T')"
        python scripts/shortcut_report.py "${SHORTCUT_ARGS[@]}"
    fi
done
echo "done | $(date '+%F %T')"
