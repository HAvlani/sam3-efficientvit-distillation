#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --job-name=h100_speed
#SBATCH --output=/home/harshila/tinyml_sam3/logs/h100_speed_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/h100_speed_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
nvidia-smi
"$PY" "$ROOT/src/bench_h100_speed.py"
