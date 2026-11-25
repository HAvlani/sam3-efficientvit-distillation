#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:45:00
#SBATCH --job-name=txtv2_1024
#SBATCH --output=/home/harshila/tinyml_sam3/logs/txtv2_1024_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/txtv2_1024_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== Offline Full-Backbone Grounding Distillation: EfficientViT-L1 @ 1024x1024 (5-ep cosine resume) on $(hostname) at $(date) ==="
nvidia-smi

"$ROOT/venv/bin/python" -u "$ROOT/src/train_text_step1_offline_fpn2.py" \
    --evit_model efficientvit-sam-l1 \
    --init_ckpt "$DATA/checkpoints/dereg_kd_l1/dereg_kd_best.pt" \
    --resume_fpn2 "$DATA/checkpoints/text_v2_l1_1024/best_fpn2.pt" \
    --data_dir "$DATA" \
    --cache_dir "$DATA/cache_grd_fpn2" \
    --repos_dir "$ROOT/repos" \
    --out_dir "$DATA/checkpoints/text_v2_l1_1024" \
    --img_size 1024 \
    --epochs 5 \
    --batch_size 16 \
    --lr 2.5e-4 \
    --fpn01_steps 400

echo "=== Done EfficientViT-L1 @ 1024x1024 at $(date) ==="
