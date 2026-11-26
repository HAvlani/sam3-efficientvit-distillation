#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=l0_pkd
#SBATCH --output=/home/harshila/tinyml_sam3/logs/l0_pkd_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/l0_pkd_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== Zero-Heuristic Pure SAM 3 KD on EfficientViT-SAM-L0 ==="
nvidia-smi

"$PY" -u "$ROOT/src/train_mask_kd.py" \
    --model_name efficientvit-sam-l0 \
    --init_ckpt "$DATA/checkpoints/feat_kd_l0/feat_kd_best.pt" \
    --sam3_ckpt "$DATA/checkpoints/sam3.pt" \
    --manifest "$DATA/cache/manifest_50000.json" \
    --repos_dir "$ROOT/repos" \
    --out_dir "$DATA/checkpoints/pure_kd_l0" \
    --train_offset 0 \
    --max_train_images 16000 \
    --epochs 1 \
    --batch_size 4 \
    --lr_decoder 1.5e-4 \
    --lr_backbone_mult 0.1 \
    --encoder_freeze_steps 600 \
    --tau 2.0 \
    --lambda_kd 0.25 \
    --lambda_feat_reg 0.5 \
    --pure_sam3_argmax

"$PY" -u "$ROOT/src/eval_suite.py" \
    --tag l0_pure_kd \
    --model_type efficientvit-sam-l0 \
    --ckpt "$DATA/checkpoints/pure_kd_l0/mask_kd_best.pt" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_json "$DATA/results/eval_l0_pure_kd.json" \
    --skip_speed

echo "=== Done L0 Pure KD at $(date) ==="
