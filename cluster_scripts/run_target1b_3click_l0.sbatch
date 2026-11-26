#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=t1b_l0
#SBATCH --output=/home/harshila/tinyml_sam3/logs/t1b_l0_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/t1b_l0_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== Target #1B: 3-Click Interactive Refinement on Ours (L0) + Full Eval ==="
nvidia-smi

"$PY" -u "$ROOT/src/train_stage3_dereg.py" \
    --model_name efficientvit-sam-l0 \
    --init_ckpt "$DATA/checkpoints/dereg_kd_l0/dereg_kd_best.pt" \
    --sam3_ckpt "$DATA/checkpoints/sam3.pt" \
    --sam1_anchor_ckpt "$DATA/checkpoints/efficientvit_sam_l0.pt" \
    --sam1_anchor_model efficientvit-sam-l0 \
    --manifest "$DATA/cache/manifest_50000.json" \
    --repos_dir "$ROOT/repos" \
    --out_dir "$DATA/checkpoints/dereg_kd_l0_3click" \
    --train_offset 24000 \
    --max_train_images 12000 \
    --epochs 1 \
    --batch_size 4 \
    --lr_decoder 4e-5 \
    --lr_backbone_mult 0.08 \
    --encoder_freeze_steps 500 \
    --lambda_feat_reg 0.25 \
    --roi_weight 0.65 \
    --enable_3click

"$PY" -u "$ROOT/src/eval_suite.py" \
    --tag dereg_kd_l0_3click \
    --model_type efficientvit-sam-l0 \
    --ckpt "$DATA/checkpoints/dereg_kd_l0_3click/dereg_kd_best.pt" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_json "$DATA/results/eval_dereg_kd_l0_3click.json" \
    --skip_speed

echo "=== Done Target #1B at $(date) ==="
