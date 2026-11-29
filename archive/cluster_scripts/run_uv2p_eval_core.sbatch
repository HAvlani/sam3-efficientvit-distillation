#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=uv2p_eval_core
#SBATCH --output=/home/harshila/tinyml_sam3/logs/uv2p_eval_core_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/uv2p_eval_core_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

nvidia-smi
"$PY" -u "$ROOT/src/eval_unified_v2_all.py" \
    --unified_ckpt "$DATA/checkpoints/unified_v2_plus/unified_v2_plus_final.pt" \
    --text_ckpt_v2p "$DATA/checkpoints/unified_v2_plus/text/OpenCLIP_SVD192_6L_best.pt" \
    --img_size 768 \
    --out_json "$DATA/results/eval_unified_v2_all.json"

"$PY" -u "$ROOT/src/eval_unified_v2_supp.py" \
    --unified_ckpt "$DATA/checkpoints/unified_v2_plus/unified_v2_plus_final.pt" \
    --text_ckpt_v2p "$DATA/checkpoints/unified_v2_plus/text/OpenCLIP_SVD192_6L_best.pt" \
    --out_json "$DATA/results/eval_unified_v2_supp.json"

"$PY" -u "$ROOT/src/eval_unified_v2_all.py" \
    --unified_ckpt "$DATA/checkpoints/unified_v2_plus/unified_v2_plus_final.pt" \
    --text_ckpt_v2p "$DATA/checkpoints/unified_v2_plus/text/OpenCLIP_SVD192_6L_best.pt" \
    --img_size 1024 \
    --out_json "$DATA/results/eval_unified_multires_1024.json"
