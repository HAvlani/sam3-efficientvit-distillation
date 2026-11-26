#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:25:00
#SBATCH --job-name=dec4_500
#SBATCH --output=/home/harshila/tinyml_sam3/logs/dec4_500_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/dec4_500_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

"$PY" -u "$ROOT/src/eval_dec4l_500.py"
