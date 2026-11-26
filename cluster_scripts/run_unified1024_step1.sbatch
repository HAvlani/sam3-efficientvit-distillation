#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:15:00
#SBATCH --job-name=u1024_s1
#SBATCH --output=/home/harshila/tinyml_sam3/logs/u1024_s1_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/u1024_s1_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== Target #1: Unified Single-Backbone Dual-Neck L1 Upgraded to 1024x1024 Grounding + 512x512 Interactive ==="
nvidia-smi

"$PY" -u "$ROOT/src/train_unified_dualneck_step1.py" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --init_int_ckpt "$DATA/checkpoints/unified_dualneck_l1/step2a_interactive_neck/dereg_kd_best_bitexact.pt" \
    --init_grd_ckpt "$DATA/checkpoints/unified_dualneck_l1/unified_step1_ready.pt" \
    --out_dir "$DATA/checkpoints/unified_dualneck_l1_1024" \
    --grd_img_size 1024 \
    --epochs 3 \
    --batch_size 8 \
    --lr 1.0e-4 \
    --w_int 1.5 \
    --w_grd 1.0

echo "=== Done Unified 1024 Step 1 at $(date) ==="
