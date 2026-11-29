#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --exclude=node4004,node4007,node4008,node5003,node5004,node5005,node5101,node5103,node5104,node5106,node5202,node5203,node5204,node5500-c1,node5501-c1,node5502-c1,node5600-c1,node5601-c1,node5602-c1,node5603,node5700-c1,node5701-c1,node5702-c1,node5800-c1,node5801-c1,node5802-c1,node5900-c1
#SBATCH --job-name=sam3_eval_t
#SBATCH --output=/home/harshila/tinyml_sam3/logs/sam3_teacher_eval_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/sam3_teacher_eval_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== Evaluating SAM 3 Teacher Upper Bound on $(hostname) at $(date) ==="
nvidia-smi

"$PY" "$ROOT/src/eval_suite.py" \
    --tag sam3_teacher \
    --model_type sam3 \
    --ckpt "$DATA/checkpoints/sam3.pt" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_json "$DATA/results/eval_sam3_teacher.json"

echo "=== Finished SAM 3 Teacher Eval at $(date) ==="
