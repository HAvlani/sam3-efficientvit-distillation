#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --job-name=uv2_s2b_v2
#SBATCH --output=/home/harshila/tinyml_sam3/logs/uv2_s2b_v2_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/uv2_s2b_v2_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

nvidia-smi
"$PY" -u "$ROOT/src/train_unified_v2_step2b_grounding.py" \
    --step1_ckpt "$DATA/checkpoints/unified_v2/step1_ready.pt" \
    --init_evit_ckpt "$DATA/checkpoints/dereg_kd_l1/dereg_kd_best.pt" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_dir "$DATA/checkpoints/unified_v2" \
    --img_size 768 \
    --max_train_images 6000 \
    --epochs 2 \
    --batch_size 2 \
    --lr_neck 4.0e-5
