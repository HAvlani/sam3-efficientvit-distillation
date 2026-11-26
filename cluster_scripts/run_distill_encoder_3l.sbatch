#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:15:00
#SBATCH --job-name=enc3l
#SBATCH --output=/home/harshila/tinyml_sam3/logs/enc3l_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/enc3l_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

"$PY" -u "$ROOT/src/train_distill_encoder_3l.py"
