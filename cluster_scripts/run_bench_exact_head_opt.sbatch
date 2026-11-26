#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --job-name=head_opt
#SBATCH --output=/home/harshila/tinyml_sam3/logs/head_opt_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/head_opt_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

"$PY" -u "$ROOT/src/bench_exact_head_optimizations.py"
