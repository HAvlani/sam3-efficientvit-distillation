#!/bin/bash
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --requeue
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:18:00
#SBATCH --job-name=h100_tiny
#SBATCH --output=/home/harshila/tinyml_sam3/logs/h100_tiny_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/h100_tiny_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
"$ROOT/venv/bin/python" -u "$ROOT/src/bench_h100_tinyml.py"
