#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --job-name=d1a_3b
#SBATCH --output=/home/harshila/tinyml_sam3/logs/d1a_3b_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/d1a_3b_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
"$ROOT/venv/bin/python" -u "$ROOT/src/run_diag_1a_and_3b.py"
