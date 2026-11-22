#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=evitsam_base
#SBATCH --output=/home/harshila/tinyml_sam3/logs/baselines_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/baselines_%j.err
set -euo pipefail

echo "=== Starting Smoke Test + Baseline Evals on $(hostname) at $(date) ==="
nvidia-smi

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

# 1. Run full pipeline smoke test (verifies SAM 3 arch + Feature KD + Mask KD + Zip loaders)
echo "=== Running End-to-End Pipeline Smoke Test ==="
"$PY" "$ROOT/src/smoke_test_pipeline.py"

mkdir -p "$DATA/results"

# 2. Evaluate Pretrained EfficientViT-SAM-L0 Baseline
if [ ! -s "$DATA/results/eval_baseline_l0.json" ]; then
    echo "=== Evaluating Baseline EfficientViT-SAM-L0 ==="
    "$PY" "$ROOT/src/eval_suite.py" \
        --tag baseline_l0 \
        --model_type efficientvit-sam-l0 \
        --ckpt "$DATA/checkpoints/efficientvit_sam_l0.pt" \
        --data_dir "$DATA" \
        --repos_dir "$ROOT/repos" \
        --out_json "$DATA/results/eval_baseline_l0.json"
fi

# 3. Evaluate Pretrained EfficientViT-SAM-L1 Baseline
if [ ! -s "$DATA/results/eval_baseline_l1.json" ]; then
    echo "=== Evaluating Baseline EfficientViT-SAM-L1 ==="
    "$PY" "$ROOT/src/eval_suite.py" \
        --tag baseline_l1 \
        --model_type efficientvit-sam-l1 \
        --ckpt "$DATA/checkpoints/efficientvit_sam_l1.pt" \
        --data_dir "$DATA" \
        --repos_dir "$ROOT/repos" \
        --out_json "$DATA/results/eval_baseline_l1.json"
fi

echo "=== Smoke Test & Baselines Complete at $(date) ==="
