#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --job-name=txt_dist
#SBATCH --output=/home/harshila/tinyml_sam3/logs/txt_dist_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/txt_dist_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export HF_HOME=/home/harshila/orcd/pool/tinyml_sam3/checkpoints/openclip_cache

"$PY" -u "$ROOT/src/train_distill_text_encoder.py"
