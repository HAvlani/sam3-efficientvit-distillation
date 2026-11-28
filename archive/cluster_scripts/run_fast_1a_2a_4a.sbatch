#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=00:45:00
#SBATCH --job-name=f_1a2a4a
#SBATCH --output=/home/harshila/tinyml_sam3/logs/f_1a2a4a_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/f_1a2a4a_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

"$PY" -u "$ROOT/src/run_fast_1a_2a_4a.py"
