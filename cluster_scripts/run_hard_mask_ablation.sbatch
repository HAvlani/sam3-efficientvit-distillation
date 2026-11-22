#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --exclude=node4004,node4007,node4008,node5003,node5004,node5005,node5101,node5103,node5104,node5106,node5202,node5203,node5204,node5500-c1,node5501-c1,node5502-c1,node5600-c1,node5601-c1,node5602-c1,node5603,node5700-c1,node5701-c1,node5702-c1,node5800-c1,node5801-c1,node5802-c1,node5900-c1
#SBATCH --job-name=kd_hard_l0
#SBATCH --output=/home/harshila/tinyml_sam3/logs/distill_hard_l0_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/distill_hard_l0_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== Hard Pseudo-Mask Ablation (L_feat + L_seg, lambda_kd=0) on $(hostname) at $(date) ==="
nvidia-smi

FEAT_CKPT="$DATA/checkpoints/feat_kd_l0/feat_kd_best.pt"
CAL_MARK="$DATA/checkpoints/feat_kd_l0/.bn_calibrated_done"
if [ ! -s "$FEAT_CKPT" ] || [ ! -f "$CAL_MARK" ]; then
    echo "ERROR: Calibrated $FEAT_CKPT not ready yet!"
    exit 1
fi

HARD_DIR="$DATA/checkpoints/hard_mask_kd_l0"
"$PY" "$ROOT/src/train_mask_kd.py" \
    --model_name "efficientvit-sam-l0" \
    --init_ckpt "$FEAT_CKPT" \
    --sam3_ckpt "$DATA/checkpoints/sam3.pt" \
    --manifest "$DATA/cache/manifest_50000.json" \
    --repos_dir "$ROOT/repos" \
    --out_dir "$HARD_DIR" \
    --max_train_images 30000 \
    --epochs 2 \
    --batch_size 4 \
    --lr_decoder 2e-5 \
    --lr_backbone_mult 0.1 \
    --tau 2.0 \
    --lambda_kd 0.0 \
    --lambda_iou 1.0 \
    --resume

if [ ! -s "$DATA/results/eval_hard_mask_kd_l0.json" ]; then
    echo "=== Evaluating Hard Pseudo-Mask Ablation (efficientvit-sam-l0) ==="
    "$PY" "$ROOT/src/eval_suite.py" \
        --tag "hard_mask_kd_l0" \
        --model_type "efficientvit-sam-l0" \
        --ckpt "$HARD_DIR/mask_kd_best.pt" \
        --data_dir "$DATA" \
        --repos_dir "$ROOT/repos" \
        --out_json "$DATA/results/eval_hard_mask_kd_l0.json"
fi

"$PY" "$ROOT/src/plot_and_export_results.py" \
    --results_dir "$DATA/results" \
    --ckpt_root "$DATA/checkpoints" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos"

echo "=== Hard Pseudo-Mask Ablation Complete at $(date) ==="
