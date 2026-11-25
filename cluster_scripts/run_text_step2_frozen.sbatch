#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --job-name=txt2_frz
#SBATCH --output=/home/harshila/tinyml_sam3/logs/txt2_frz_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/txt2_frz_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== Text-Grounding Step 1+2 (Frozen Ours-L0 Backbone, Zero Interactive Regression) on $(hostname) at $(date) ==="
nvidia-smi

"$PY" -u "$ROOT/src/train_text_step2_realign.py" \
    --base_l0_ckpt "$DATA/checkpoints/dereg_kd_l0/dereg_kd_best.pt" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_dir "$DATA/checkpoints/text_step2_frozen_l0" \
    --freeze_backbone \
    --neck_warmup_steps 200 \
    --max_train_images 8000 \
    --epochs 2 \
    --batch_size 2 \
    --lr_head 1e-4 \
    --lr_neck 1.5e-4 \
    --val_images 100

echo "=== Frozen-L0 Text-Grounding Complete at $(date) ==="
