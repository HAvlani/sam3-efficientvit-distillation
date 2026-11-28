#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --job-name=acc_500
#SBATCH --output=/home/harshila/tinyml_sam3/logs/acc_500_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/acc_500_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
"$ROOT/venv/bin/python" -u "$ROOT/src/bench_text_v2_accel_and_500.py"
