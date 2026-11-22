#!/bin/bash
#SBATCH --partition=mit_preemptable,mit_normal_gpu
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=05:55:00
#SBATCH --exclude=node4004,node4007,node4008,node5003,node5004,node5005,node5101,node5103,node5104,node5106,node5202,node5203,node5204,node5500-c1,node5501-c1,node5502-c1,node5600-c1,node5601-c1,node5602-c1,node5603,node5700-c1,node5701-c1,node5702-c1,node5800-c1,node5801-c1,node5802-c1,node5900-c1
#SBATCH --job-name=s2_hard_l0
#SBATCH --output=/home/harshila/tinyml_sam3/logs/s2_hard_l0_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/s2_hard_l0_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== Stage 2 Hard Pseudo-Mask Ablation (lambda_kd=0, L0) on $(hostname) at $(date) ==="
nvidia-smi

FEAT_CKPT="$DATA/checkpoints/feat_kd_l0/feat_kd_best.pt"
HARD_DIR="$DATA/checkpoints/hard_mask_kd_l0"

"$PY" -u "$ROOT/src/train_mask_kd.py" \
    --model_name "efficientvit-sam-l0" \
    --init_ckpt "$FEAT_CKPT" \
    --sam3_ckpt "$DATA/checkpoints/sam3.pt" \
    --manifest "$DATA/cache/manifest_50000.json" \
    --repos_dir "$ROOT/repos" \
    --out_dir "$HARD_DIR" \
    --max_train_images 24000 \
    --epochs 2 \
    --batch_size 4 \
    --lr_decoder 1.5e-4 \
    --lr_backbone_mult 0.1 \
    --encoder_freeze_steps 1200 \
    --lambda_feat_reg 1.0 \
    --tau 2.0 \
    --lambda_kd 0.0 \
    --lambda_iou 1.0 \
    --save_every_steps 500 \
    --val_every_steps 2000 \
    --resume

if [ ! -s "$DATA/results/eval_hard_mask_kd_l0.json" ]; then
    echo "=== Evaluating Hard Pseudo-Mask Ablation (efficientvit-sam-l0) ==="
    "$PY" -u "$ROOT/src/eval_suite.py" \
        --tag "hard_mask_kd_l0" \
        --model_type "efficientvit-sam-l0" \
        --ckpt "$HARD_DIR/mask_kd_best.pt" \
        --data_dir "$DATA" \
        --repos_dir "$ROOT/repos" \
        --out_json "$DATA/results/eval_hard_mask_kd_l0.json"
fi

echo "=== Stage 2 Hard Ablation + Eval Complete at $(date) ==="
