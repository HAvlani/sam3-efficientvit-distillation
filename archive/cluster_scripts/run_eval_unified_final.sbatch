#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:35:00
#SBATCH --job-name=uni_eval
#SBATCH --output=/home/harshila/tinyml_sam3/logs/uni_eval_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/uni_eval_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== Final Bit-Exact Unified Dual-Neck L1 Interactive + 4L-Decoder Text Eval ==="
"$PY" -u "$ROOT/src/eval_suite.py" \
    --tag unified_dualneck_l1_interactive_neck \
    --model_type efficientvit-sam-l1 \
    --ckpt "$DATA/checkpoints/unified_dualneck_l1/step2a_interactive_neck/dereg_kd_best_bitexact.pt" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_json "$DATA/results/eval_unified_interactive_neck.json"

"$PY" -u "$ROOT/src/eval_single_v2_text.py" \
    --ckpt "$DATA/checkpoints/unified_dualneck_l1/step2b_grounding/best_frozen_head.pt" \
    --tag unified_dualneck_l1_768_dec4L \
    --dec_layers 4 \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_json "$DATA/results/eval_unified_text_dec4l.json"

echo "=== Done Final Unified Eval at $(date) ==="
