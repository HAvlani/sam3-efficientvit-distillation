#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=eval_txt
#SBATCH --output=/home/harshila/tinyml_sam3/logs/eval_txt_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/eval_txt_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== Full Text-Prompted Concept Evaluation + Joint Interactive Retention on $(hostname) at $(date) ==="
nvidia-smi

# 1. Text-prompted concept segmentation (500 COCO val + 20 strictly held-out open-vocab phrases + GPU latency + figures)
"$PY" -u "$ROOT/src/eval_sam3_text.py" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --frozen_ckpt "$DATA/checkpoints/text_step2_frozen_l0_ep4/best.pt" \
    --joint_ckpt "$DATA/checkpoints/text_step2_staged_joint_l0/best.pt" \
    --sim_joint_ckpt "$DATA/checkpoints/text_step2_joint_l0/best.pt" \
    --num_val_images 500 \
    --out_json "$DATA/results/eval_sam3_text.json" \
    --out_fig_dir "$DATA/results/academic_figs"

# 2. Extract Staged Joint-L0's evit_sam weights & evaluate interactive point/box retention via eval_suite.py
"$PY" -u -c "
import torch
from pathlib import Path
ckpt = torch.load('$DATA/checkpoints/text_step2_staged_joint_l0/best.pt', map_location='cpu', weights_only=False)
out = Path('$DATA/checkpoints/text_step2_staged_joint_l0/evit_sam_only.pt')
torch.save({'state_dict': ckpt['evit_sam_state_dict']}, out)
print('Extracted interactive weights to', out)
"

"$PY" -u "$ROOT/src/eval_suite.py" \
    --tag text_staged_joint_l0_interactive \
    --model_type efficientvit-sam-l0 \
    --ckpt "$DATA/checkpoints/text_step2_staged_joint_l0/evit_sam_only.pt" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_json "$DATA/results/eval_text_joint_interactive.json" \
    --skip_speed

echo "=== All Text & Interactive Retention Evaluations Complete at $(date) ==="
