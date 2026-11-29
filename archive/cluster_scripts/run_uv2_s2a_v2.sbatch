#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=uv2_s2a_v2
#SBATCH --output=/home/harshila/tinyml_sam3/logs/uv2_s2a_v2_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/uv2_s2a_v2_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

nvidia-smi
"$PY" -u "$ROOT/src/train_unified_v2_step2a_interactive.py" \
    --step1_ckpt "$DATA/checkpoints/unified_v2/step1_ready.pt" \
    --init_evit_ckpt "$DATA/checkpoints/dereg_kd_l1/dereg_kd_best.pt" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_dir "$DATA/checkpoints/unified_v2" \
    --img_size 768 \
    --prewarm_steps 600 \
    --max_steps 10000 \
    --encoder_freeze_steps 1000 \
    --batch_size 4 \
    --lr_decoder 1.5e-4 \
    --lr_adapter 6.0e-5 \
    --tau 2.0 \
    --lambda_kd 0.25 \
    --lambda_iou 1.0 \
    --lambda_feat_reg 1.5 \
    --val_every_steps 1000
