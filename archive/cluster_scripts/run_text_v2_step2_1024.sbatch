#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=cal2_1024
#SBATCH --output=/home/harshila/tinyml_sam3/logs/cal2_1024_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/cal2_1024_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== Step 2 Frozen-Head Vision Calibration (L1 @ 1024x1024, SAM 3 Head 100% FROZEN) on $(hostname) at $(date) ==="
nvidia-smi

"$ROOT/venv/bin/python" -u "$ROOT/src/train_text_v2_frozen_head_step2.py" \
    --step1_ckpt "$DATA/checkpoints/text_v2_l1_1024/step1_frozen_head_ready.pt" \
    --evit_model efficientvit-sam-l1 \
    --init_ckpt "$DATA/checkpoints/dereg_kd_l1/dereg_kd_best.pt" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_dir "$DATA/checkpoints/text_v2_l1_1024_step2" \
    --img_size 1024 \
    --max_train_images 6000 \
    --epochs 2 \
    --batch_size 2 \
    --lr_neck 4e-5

echo "=== Done 1024 Step 2 Calibration at $(date) ==="
