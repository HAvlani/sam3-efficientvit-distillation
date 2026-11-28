#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --exclude=node4004,node4007,node4008,node5003,node5004,node5005,node5101,node5103,node5104,node5106,node5202,node5203,node5204,node5500-c1,node5501-c1,node5502-c1,node5600-c1,node5601-c1,node5602-c1,node5603,node5700-c1,node5701-c1,node5702-c1,node5800-c1,node5801-c1,node5802-c1,node5900-c1
#SBATCH --job-name=kd_evit_l0
#SBATCH --output=/home/harshila/tinyml_sam3/logs/distill_l0_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/distill_l0_%j.err
set -euo pipefail

MODEL_VARIANT="${MODEL_VARIANT:-l0}"
MODEL_NAME="efficientvit-sam-${MODEL_VARIANT}"
ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== Distilling SAM 3 -> ${MODEL_NAME} on $(hostname) at $(date) ==="
nvidia-smi

# Step 1: Feature Distillation (§2.2)
FEAT_DIR="$DATA/checkpoints/feat_kd_${MODEL_VARIANT}"
"$PY" "$ROOT/src/train_feature_kd.py" \
    --model_name "$MODEL_NAME" \
    --init_ckpt "$DATA/checkpoints/efficientvit_sam_${MODEL_VARIANT}.pt" \
    --manifest "$DATA/cache/manifest_50000.json" \
    --cache_dir "$DATA/cache" \
    --repos_dir "$ROOT/repos" \
    --out_dir "$FEAT_DIR" \
    --epochs 12 \
    --batch_size 32 \
    --lr 1.5e-4 \
    --resume

# Evaluate Feature-Distillation-Only Ablation
if [ ! -s "$DATA/results/eval_feat_kd_${MODEL_VARIANT}.json" ]; then
    echo "=== Evaluating Feature-KD-Only Ablation (${MODEL_NAME}) ==="
    "$PY" "$ROOT/src/eval_suite.py" \
        --tag "feat_kd_${MODEL_VARIANT}" \
        --model_type "$MODEL_NAME" \
        --ckpt "$FEAT_DIR/feat_kd_best.pt" \
        --data_dir "$DATA" \
        --repos_dir "$ROOT/repos" \
        --out_json "$DATA/results/eval_feat_kd_${MODEL_VARIANT}.json"
fi

# Step 2: End-to-End Mask Distillation (§2.3)
MASK_DIR="$DATA/checkpoints/mask_kd_${MODEL_VARIANT}"
"$PY" "$ROOT/src/train_mask_kd.py" \
    --model_name "$MODEL_NAME" \
    --init_ckpt "$FEAT_DIR/feat_kd_best.pt" \
    --sam3_ckpt "$DATA/checkpoints/sam3.pt" \
    --manifest "$DATA/cache/manifest_50000.json" \
    --repos_dir "$ROOT/repos" \
    --out_dir "$MASK_DIR" \
    --max_train_images 30000 \
    --epochs 2 \
    --batch_size 4 \
    --lr_decoder 2e-5 \
    --lr_backbone_mult 0.1 \
    --tau 2.0 \
    --lambda_kd 2.0 \
    --lambda_iou 1.0 \
    --resume

# Evaluate Full Feature + Mask Distillation Model
if [ ! -s "$DATA/results/eval_full_kd_${MODEL_VARIANT}.json" ]; then
    echo "=== Evaluating Full Feature + Mask KD (${MODEL_NAME}) ==="
    "$PY" "$ROOT/src/eval_suite.py" \
        --tag "full_kd_${MODEL_VARIANT}" \
        --model_type "$MODEL_NAME" \
        --ckpt "$MASK_DIR/mask_kd_best.pt" \
        --data_dir "$DATA" \
        --repos_dir "$ROOT/repos" \
        --out_json "$DATA/results/eval_full_kd_${MODEL_VARIANT}.json"
fi

# Export updated tables & plots
"$PY" "$ROOT/src/plot_and_export_results.py" \
    --results_dir "$DATA/results" \
    --ckpt_root "$DATA/checkpoints" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --with_qualitative

echo "=== Full Distillation & Evaluation for ${MODEL_NAME} Complete at $(date) ==="
