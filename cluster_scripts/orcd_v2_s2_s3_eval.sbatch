#!/bin/bash
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --job-name=v2_l40s
#SBATCH --output=/home/harshila/tinyml_sam3/logs/v2_l40s_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/v2_l40s_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:$ROOT/repos/sam3:$ROOT/repos/efficientvit:${PYTHONPATH:-}"
export TINYML_REPOS_DIR="$ROOT/repos"
export TINYML_DATA_DIR="$DATA"
export HF_HUB_OFFLINE=1
export HF_HOME="$DATA/checkpoints/openclip_cache"
export PYTHONUNBUFFERED=1

nvidia-smi

"$PY" -u "$ROOT/src/v2_train_vision_detr.py" \
  --data_dir "$DATA" \
  --repos_dir "$ROOT/repos" \
  --text_ckpt "$DATA/checkpoints/v2/text_12l_svd192_v2.pt" \
  --out_ckpt "$DATA/checkpoints/v2/v2_stage2_vision_detr.pt" \
  --steps 4000 --batch_size 4 --lr 2.0e-4

"$PY" -u "$ROOT/src/v2_train_mask_decoder.py" \
  --data_dir "$DATA" \
  --repos_dir "$ROOT/repos" \
  --stage2_ckpt "$DATA/checkpoints/v2/v2_stage2_vision_detr.pt" \
  --out_ckpt "$DATA/checkpoints/v2/v2_unified_896_bf16.pt" \
  --steps 6000 --lr 1.5e-4

"$PY" -u "$ROOT/src/v2_eval_and_export.py" \
  --data_dir "$DATA" \
  --repos_dir "$ROOT/repos" \
  --ckpt "$DATA/checkpoints/v2/v2_unified_896_bf16.pt" \
  --out_json "$DATA/results/eval_v2_896.json" \
  --num_coco_imgs 500
