#!/bin/bash
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --exclude=node4004,node4007,node4008,node5003,node5004,node5005,node5101,node5103,node5104,node5106,node5202,node5203,node5204,node5500-c1,node5501-c1,node5502-c1,node5600-c1,node5601-c1,node5602-c1,node5603,node5700-c1,node5701-c1,node5702-c1,node5800-c1,node5801-c1,node5802-c1,node5900-c1
#SBATCH --job-name=dereg_l1
#SBATCH --output=/home/harshila/tinyml_sam3/logs/dereg_l1_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/dereg_l1_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

OUT_DIR="$DATA/checkpoints/dereg_kd_l1"
mkdir -p "$OUT_DIR"

echo "=== Stage 3 Dual-Teacher RoI De-Regression (L1) on $(hostname) at $(date) ==="
nvidia-smi

"$PY" -u "$ROOT/src/train_stage3_dereg.py" \
    --model_name "efficientvit-sam-l1" \
    --init_ckpt "$DATA/checkpoints/mask_kd_l1/mask_kd_best.pt" \
    --sam3_ckpt "$DATA/checkpoints/sam3.pt" \
    --sam1_anchor_ckpt "$DATA/checkpoints/efficientvit_sam_l1.pt" \
    --sam1_anchor_model "efficientvit-sam-l1" \
    --manifest "$DATA/cache/manifest_50000.json" \
    --repos_dir "$ROOT/repos" \
    --out_dir "$OUT_DIR" \
    --train_offset 16000 \
    --max_train_images 16000 \
    --epochs 1 \
    --batch_size 4 \
    --lr_decoder 4.5e-5 \
    --lr_backbone_mult 0.1 \
    --encoder_freeze_steps 0 \
    --lambda_feat_reg 0.25 \
    --tau 2.0 \
    --lambda_kd 0.15 \
    --roi_weight 0.65 \
    --save_every_steps 500 \
    --val_every_steps 1000 \
    --resume

BEST_PT="$OUT_DIR/dereg_kd_best.pt"

echo "=== Evaluating Float De-Regressed L1 ==="
"$PY" -u "$ROOT/src/compress_and_eval_tinyml.py" \
    --tag "dereg_kd_l1" \
    --model_type "efficientvit-sam-l1" \
    --ckpt "$BEST_PT" \
    --quant_mode "none" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_json "$DATA/results/eval_dereg_kd_l1.json"

echo "=== Compressing & Evaluating INT8 (W8A8 + BN-Fused) L1 ==="
"$PY" -u "$ROOT/src/compress_and_eval_tinyml.py" \
    --tag "quant_int8_l1" \
    --model_type "efficientvit-sam-l1" \
    --ckpt "$BEST_PT" \
    --quant_mode "int8" \
    --save_packed_ckpt "$DATA/checkpoints/compressed/quant_int8_l1.pt" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_json "$DATA/results/eval_quant_int8_l1.json"

echo "=== L1 De-Regression + Quantization Complete at $(date) ==="
