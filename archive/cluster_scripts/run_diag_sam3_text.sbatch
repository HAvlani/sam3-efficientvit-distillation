#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=node4004,node4007,node4008,node5003,node5004,node5005,node5101,node5103,node5104,node5106,node5202,node5203,node5204,node5500-c1,node5501-c1,node5502-c1,node5600-c1,node5601-c1,node5602-c1,node5603,node5700-c1,node5701-c1,node5702-c1,node5800-c1,node5801-c1,node5802-c1,node5900-c1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --job-name=diag_sam3_txt
#SBATCH --output=/home/harshila/tinyml_sam3/logs/diag_sam3_txt_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/diag_sam3_txt_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== SAM 3 Text Diagnostic on $(hostname) at $(date) ==="
nvidia-smi

"$PY" -u "$ROOT/src/diag_sam3_text.py" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --num_val_images 150 \
    --out_json "$DATA/results/diag_sam3_text.json"

echo "=== Complete at $(date) ==="
