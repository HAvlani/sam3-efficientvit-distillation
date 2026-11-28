#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:25:00
#SBATCH --job-name=bat_mc
#SBATCH --output=/home/harshila/tinyml_sam3/logs/bat_mc_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/bat_mc_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

"$PY" -u "$ROOT/src/bench_batched_multiconcept.py"
