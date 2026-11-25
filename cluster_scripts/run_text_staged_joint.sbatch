#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --job-name=txt_stgj
#SBATCH --output=/home/harshila/tinyml_sam3/logs/txt_stgj_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/txt_stgj_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== Staged Joint-L0 Fine-Tuning (from converged Frozen-L0 best, gentle stage3/4 lr=5e-6 + interactive anchor) on $(hostname) at $(date) ==="
nvidia-smi

"$PY" -u "$ROOT/src/train_text_step2_realign.py" \
    --resume_ckpt "$DATA/checkpoints/text_step2_frozen_l0/best.pt" \
    --data_seed 4096 \
    --base_l0_ckpt "$DATA/checkpoints/dereg_kd_l0/dereg_kd_best.pt" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_dir "$DATA/checkpoints/text_step2_staged_joint_l0" \
    --neck_warmup_steps 0 \
    --max_train_images 8000 \
    --epochs 2 \
    --batch_size 2 \
    --lr_head 3e-5 \
    --lr_neck 5e-5 \
    --lr_backbone 5e-6 \
    --lambda_interactive_anchor 1.0 \
    --val_images 100

echo "=== Staged Joint-L0 Complete at $(date) ==="
