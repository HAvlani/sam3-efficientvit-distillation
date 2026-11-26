#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:35:00
#SBATCH --job-name=zoom_3c
#SBATCH --output=/home/harshila/tinyml_sam3/logs/zoom_3c_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/zoom_3c_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

"$PY" -u "$ROOT/src/eval_crop_zoom_3click.py"
