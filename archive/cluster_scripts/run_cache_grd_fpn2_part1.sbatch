#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=cgrd_p1
#SBATCH --output=/home/harshila/tinyml_sam3/logs/cgrd_p1_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/cgrd_p1_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

"$ROOT/venv/bin/python" -u "$ROOT/src/cache_sam3_grounding_fpn2.py" \
    --data_dir "$DATA" --repos_dir "$ROOT/repos" \
    --out_dir "$DATA/cache_grd_fpn2" \
    --start_chunk 25 --end_chunk 50 --batch_size 16
