#!/bin/bash
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:45:00
#SBATCH --exclude=node4004,node4007,node4008,node5003,node5004,node5005,node5101,node5103,node5104,node5106,node5202,node5203,node5204,node5500-c1,node5501-c1,node5502-c1,node5600-c1,node5601-c1,node5602-c1,node5603,node5700-c1,node5701-c1,node5702-c1,node5800-c1,node5801-c1,node5802-c1,node5900-c1
#SBATCH --job-name=tiny_b0
#SBATCH --output=/home/harshila/tinyml_sam3/logs/tiny_b0_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/tiny_b0_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== Ultra-Compact EfficientViT-SAM-B0 (5.14M Params, 2.00 GMACs) Pipeline on $(hostname) at $(date) ==="
nvidia-smi

B0_CLS="$DATA/checkpoints/efficientvit_b0_r224.pt"
if [ ! -f "$B0_CLS" ]; then
    curl -sSL "https://huggingface.co/han-cai/efficientvit/resolve/main/classification/b0-r224.pt" -o "$B0_CLS" || true
fi

FEAT_B0="$DATA/checkpoints/feat_kd_b0"
mkdir -p "$FEAT_B0"

echo "=== [1/3] Stage 1 Feature Distillation for EfficientViT-SAM-B0 (Reusing 50-Shard SAM 3 Cache) ==="
"$PY" -u "$ROOT/src/train_tiny_feat_kd.py" \
    --model_name "efficientvit-sam-b0" \
    --cls_backbone_ckpt "$B0_CLS" \
    --decoder_donor_ckpt "$DATA/checkpoints/mask_kd_l0/mask_kd_best.pt" \
    --manifest "$DATA/cache/manifest_50000.json" \
    --cache_dir "$DATA/cache" \
    --repos_dir "$ROOT/repos" \
    --out_dir "$FEAT_B0" \
    --epochs 10 \
    --batch_size 48 \
    --lr 4e-4 \
    --resume

MASK_B0="$DATA/checkpoints/dereg_kd_b0"
mkdir -p "$MASK_B0"

echo "=== [2/3] Stage 2/3 Dual-Teacher RoI Mask Distillation for EfficientViT-SAM-B0 ==="
"$PY" -u "$ROOT/src/train_stage3_dereg.py" \
    --model_name "efficientvit-sam-b0" \
    --init_ckpt "$FEAT_B0/feat_kd_best.pt" \
    --sam3_ckpt "$DATA/checkpoints/sam3.pt" \
    --sam1_anchor_ckpt "$DATA/checkpoints/efficientvit_sam_l0.pt" \
    --sam1_anchor_model "efficientvit-sam-l0" \
    --manifest "$DATA/cache/manifest_50000.json" \
    --repos_dir "$ROOT/repos" \
    --out_dir "$MASK_B0" \
    --train_offset 0 \
    --max_train_images 24000 \
    --epochs 1 \
    --batch_size 4 \
    --lr_decoder 1.5e-4 \
    --lr_backbone_mult 0.25 \
    --encoder_freeze_steps 800 \
    --lambda_feat_reg 0.4 \
    --tau 2.0 \
    --lambda_kd 0.15 \
    --roi_weight 0.65 \
    --save_every_steps 500 \
    --val_every_steps 1000 \
    --resume

BEST_B0="$MASK_B0/dereg_kd_best.pt"

echo "=== [3/3] Evaluating Float, INT8 (~5.2 MB), and W4A8 (~3.2 MB) EfficientViT-SAM-B0 ==="
"$PY" -u "$ROOT/src/compress_and_eval_tinyml.py" \
    --tag "dereg_kd_b0" \
    --model_type "efficientvit-sam-b0" \
    --ckpt "$BEST_B0" \
    --quant_mode "none" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_json "$DATA/results/eval_dereg_kd_b0.json"

"$PY" -u "$ROOT/src/compress_and_eval_tinyml.py" \
    --tag "quant_int8_b0" \
    --model_type "efficientvit-sam-b0" \
    --ckpt "$BEST_B0" \
    --quant_mode "int8" \
    --save_packed_ckpt "$DATA/checkpoints/compressed/quant_int8_b0.pt" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_json "$DATA/results/eval_quant_int8_b0.json"

"$PY" -u "$ROOT/src/compress_and_eval_tinyml.py" \
    --tag "quant_w4a8_b0" \
    --model_type "efficientvit-sam-b0" \
    --ckpt "$BEST_B0" \
    --quant_mode "w4a8" \
    --save_packed_ckpt "$DATA/checkpoints/compressed/quant_w4a8_b0.pt" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_json "$DATA/results/eval_quant_w4a8_b0.json"

echo "=== Tiny B0 Pipeline Complete at $(date) ==="
