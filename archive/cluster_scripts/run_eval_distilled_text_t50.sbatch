#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --job-name=txt_t50
#SBATCH --output=/home/harshila/tinyml_sam3/logs/txt_t50_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/txt_t50_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export HF_HOME=/home/harshila/orcd/pool/tinyml_sam3/checkpoints/openclip_cache

echo "=== Evaluating Unified Dual-Neck L1 + Distilled Text Encoders at Default tau=0.50 (6L & 4L) ==="
nvidia-smi

"$PY" -u "$ROOT/src/eval_distilled_text_default_t50.py"

echo "=== Done Default tau=0.50 Eval at $(date) ==="
