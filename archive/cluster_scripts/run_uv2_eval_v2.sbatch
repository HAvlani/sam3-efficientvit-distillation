#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --job-name=uv2_eval_v2
#SBATCH --output=/home/harshila/tinyml_sam3/logs/uv2_eval_v2_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/uv2_eval_v2_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

nvidia-smi
"$PY" -u "$ROOT/src/merge_unified_v2.py" \
    --step1_ckpt "$DATA/checkpoints/unified_v2/step1_ready.pt" \
    --step2b_ckpt "$DATA/checkpoints/unified_v2/step2b_grounding_best.pt" \
    --step2a_ckpt "$DATA/checkpoints/unified_v2/step2a_best.pt" \
    --init_evit_ckpt "$DATA/checkpoints/dereg_kd_l1/dereg_kd_best.pt" \
    --repos_dir "$ROOT/repos" \
    --out_ckpt "$DATA/checkpoints/unified_v2/unified_v2_final.pt"

"$PY" -u "$ROOT/src/eval_unified_v2_all.py"
