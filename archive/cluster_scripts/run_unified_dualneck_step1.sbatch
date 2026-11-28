#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:30:00
#SBATCH --job-name=uni_s1
#SBATCH --output=/home/harshila/tinyml_sam3/logs/uni_s1_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/uni_s1_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== Target #2: Unified Single-Backbone Dual-Neck EfficientViT-L1 Step 1 on $(hostname) at $(date) ==="
nvidia-smi

"$ROOT/venv/bin/python" -u "$ROOT/src/train_unified_dualneck_step1.py" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --init_int_ckpt "$DATA/checkpoints/dereg_kd_l1/dereg_kd_best.pt" \
    --init_grd_ckpt "$DATA/checkpoints/text_v2_l1_768/step1_frozen_head_ready.pt" \
    --out_dir "$DATA/checkpoints/unified_dualneck_l1" \
    --grd_img_size 768 \
    --epochs 5 \
    --batch_size 16 \
    --lr 2e-4 \
    --w_int 1.5 \
    --w_grd 1.0

echo "=== Done Unified Dual-Neck Step 1 at $(date) ==="
