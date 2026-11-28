#!/bin/bash
#SBATCH --partition=mit_preemptable,mit_normal_gpu
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH --time=03:00:00
#SBATCH --exclude=node4004,node4007,node4008,node5003,node5004,node5005,node5101,node5103,node5104,node5106,node5202,node5203,node5204,node5500-c1,node5501-c1,node5502-c1,node5600-c1,node5601-c1,node5602-c1,node5603,node5700-c1,node5701-c1,node5702-c1,node5800-c1,node5801-c1,node5802-c1,node5900-c1
#SBATCH --array=0-7
#SBATCH --job-name=sam3_cache
#SBATCH --output=/home/harshila/tinyml_sam3/logs/sam3_cache_%A_%a.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/sam3_cache_%A_%a.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== Worker ${SLURM_ARRAY_TASK_ID}/8 on $(hostname) at $(date) ==="
nvidia-smi

"$PY" "$ROOT/src/cache_sam3_features.py" \
    --sam3_ckpt "$DATA/checkpoints/sam3.pt" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --target_total 50000 \
    --chunk_size 1000 \
    --batch_size 8 \
    --worker_id "${SLURM_ARRAY_TASK_ID}" \
    --num_workers_array 8
