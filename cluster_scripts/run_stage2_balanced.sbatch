#!/bin/bash
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:25:00
#SBATCH --exclude=node4004,node4007,node4008,node5003,node5004,node5005,node5101,node5103,node5104,node5106,node5202,node5203,node5204,node5500-c1,node5501-c1,node5502-c1,node5600-c1,node5601-c1,node5602-c1,node5603,node5700-c1,node5701-c1,node5702-c1,node5800-c1,node5801-c1,node5802-c1,node5900-c1
#SBATCH --job-name=s2_bal_l0
#SBATCH --output=/home/harshila/tinyml_sam3/logs/s2_bal_%x_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/s2_bal_%x_%j.err
set -euo pipefail

MODEL_VARIANT="${MODEL_VARIANT:-l0}"
INIT_CKPT="${INIT_CKPT:?}"
LR_DEC="${LR_DEC:-3e-5}"
BB_MULT="${BB_MULT:-0.1}"
MODEL_NAME="efficientvit-sam-${MODEL_VARIANT}"
ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== Balanced Soft-Logit KD (lambda_kd=0.15, ${MODEL_NAME}) on $(hostname) at $(date) ==="
nvidia-smi

MASK_DIR="$DATA/checkpoints/mask_kd_bal_${MODEL_VARIANT}"
mkdir -p "$MASK_DIR"

"$PY" -u "$ROOT/src/train_mask_kd.py" \
    --model_name "$MODEL_NAME" \
    --init_ckpt "$INIT_CKPT" \
    --sam3_ckpt "$DATA/checkpoints/sam3.pt" \
    --manifest "$DATA/cache/manifest_50000.json" \
    --repos_dir "$ROOT/repos" \
    --out_dir "$MASK_DIR" \
    --train_offset 24000 \
    --max_train_images 16000 \
    --epochs 1 \
    --batch_size 4 \
    --lr_decoder "$LR_DEC" \
    --lr_backbone_mult "$BB_MULT" \
    --encoder_freeze_steps 0 \
    --lambda_feat_reg 0.5 \
    --tau 2.0 \
    --lambda_kd 0.15 \
    --lambda_iou 1.0 \
    --save_every_steps 500 \
    --val_every_steps 1000 \
    --resume

echo "=== Evaluating Balanced Full Feature + Mask KD (${MODEL_NAME}) ==="
"$PY" -u "$ROOT/src/eval_suite.py" \
    --tag "full_kd_${MODEL_VARIANT}" \
    --model_type "$MODEL_NAME" \
    --ckpt "$MASK_DIR/mask_kd_best.pt" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_json "$DATA/results/eval_full_kd_${MODEL_VARIANT}.json"

cp "$MASK_DIR/mask_kd_best.pt" "$DATA/checkpoints/mask_kd_${MODEL_VARIANT}/mask_kd_best.pt"

"$PY" -u "$ROOT/src/plot_and_export_results.py" \
    --results_dir "$DATA/results" \
    --ckpt_root "$DATA/checkpoints" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --logs_dir "$ROOT/logs"

echo "=== Balanced Stage 2 + Eval Complete for ${MODEL_NAME} at $(date) ==="
