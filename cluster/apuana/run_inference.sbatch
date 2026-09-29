#!/usr/bin/env bash
# Inference job for one round on Apuana.
#
# ASSUMPTION: Apuana uses SLURM. TODO: verify the scheduler, partition names, GPU type
# names, time limits and account (docs/decisoes.md, P12). Every #SBATCH value below is
# a placeholder.
#
# Usage (from the repository root; SLURM does not create the log directory):
#   mkdir -p cluster/apuana/logs
#   sbatch cluster/apuana/run_inference.sbatch R1
#
#SBATCH --job-name=lwim-infer
#SBATCH --partition=TODO
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=TODO
#SBATCH --output=cluster/apuana/logs/%x-%j.out

set -euo pipefail
ROUND="${1:?usage: sbatch run_inference.sbatch <round>}"

# export HF_HOME=TODO/path/with/enough/space

uv run python scripts/run_inference.py --config configs/apuana.yaml --round "$ROUND"
