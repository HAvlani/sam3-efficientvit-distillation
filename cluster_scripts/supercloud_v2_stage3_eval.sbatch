#!/bin/bash
#SBATCH --job-name=v2_s3_maskeval
#SBATCH --partition=xeon-g6-volta
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --output=/home/gridsan/havlani/tinyml_sam3/logs/v2_s3_maskeval_%j.out
#SBATCH --error=/home/gridsan/havlani/tinyml_sam3/logs/v2_s3_maskeval_%j.err

set -eo pipefail
source /etc/profile
module load conda/Python-ML-2026a-pytorch
source ~/tinyml_sam3/venv/bin/activate
set -u

export DATA_DIR=~/tinyml_sam3
export REPOS_DIR=~/tinyml_sam3/repos
export PYTHONPATH="$HOME/tinyml_sam3/src:$REPOS_DIR/sam3:$REPOS_DIR/efficientvit:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export HF_HOME="$DATA_DIR/checkpoints/openclip_cache"
export PYTHONUNBUFFERED=1

python -u "$HOME/tinyml_sam3/src/v2_train_mask_decoder.py" \
  --data_dir "$DATA_DIR" \
  --repos_dir "$REPOS_DIR" \
  --stage2_ckpt "$DATA_DIR/checkpoints/v2/v2_stage2_vision_detr.pt" \
  --out_ckpt "$DATA_DIR/checkpoints/v2/v2_unified_896_bf16.pt" \
  --steps 6000 --lr 1.5e-4

python -u "$HOME/tinyml_sam3/src/v2_eval_and_export.py" \
  --data_dir "$DATA_DIR" \
  --repos_dir "$REPOS_DIR" \
  --ckpt "$DATA_DIR/checkpoints/v2/v2_unified_896_bf16.pt" \
  --out_json "$DATA_DIR/results/eval_v2_896.json" \
  --num_coco_imgs 500
