#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --job-name=eval_tv2
#SBATCH --output=/home/harshila/tinyml_sam3/logs/eval_tv2_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/eval_tv2_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== Full 500-Image v2 Text-Prompted Evaluation (Frozen SAM 3 Head) on $(hostname) at $(date) ==="
nvidia-smi

"$ROOT/venv/bin/python" -u "$ROOT/src/eval_sam3_text_v2.py" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --v1_ckpt "$DATA/checkpoints/text_step2_frozen_l0_ep4/best.pt" \
    --v2_step1_768 "$DATA/checkpoints/text_v2_l1_768/step1_frozen_head_ready.pt" \
    --v2_cal_768 "$DATA/checkpoints/text_v2_l1_768_step2/best_frozen_head.pt" \
    --v2_cal_1024 "$DATA/checkpoints/text_v2_l1_1024_step2/best_frozen_head.pt" \
    --num_val_images 500 \
    --out_json "$DATA/results/eval_sam3_text_v2.json" \
    --out_fig_dir "$DATA/results/academic_figs"

echo "=== Done v2 Text Evaluation at $(date) ==="
