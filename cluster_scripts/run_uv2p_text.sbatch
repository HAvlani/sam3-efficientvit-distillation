#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --job-name=uv2_text_v2p
#SBATCH --output=/home/harshila/tinyml_sam3/logs/uv2_text_v2p_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/uv2_text_v2p_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

nvidia-smi
"$PY" -u "$ROOT/src/train_compact_openclip_text_v2.py"
