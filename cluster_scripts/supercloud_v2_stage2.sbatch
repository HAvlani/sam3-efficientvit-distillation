#!/bin/bash
#SBATCH --job-name=v2_s2_visdetr
#SBATCH --partition=xeon-g6-volta
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=8
#SBATCH --time=10:00:00
#SBATCH --output=/home/gridsan/havlani/tinyml_sam3/logs/v2_s2_visdetr_%j.out
#SBATCH --error=/home/gridsan/havlani/tinyml_sam3/logs/v2_s2_visdetr_%j.err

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

python -u "$HOME/tinyml_sam3/src/v2_train_vision_detr.py" \
  --data_dir "$DATA_DIR" \
  --repos_dir "$REPOS_DIR" \
  --text_ckpt "$DATA_DIR/checkpoints/v2/text_12l_svd192_v2.pt" \
  --out_ckpt "$DATA_DIR/checkpoints/v2/v2_stage2a_feat.pt" \
  --steps 3000 --batch_size 4 --lr 2.0e-4

python -u "$HOME/tinyml_sam3/src/v2_train_stage2b_functional.py" \
  --data_dir "$DATA_DIR" \
  --repos_dir "$REPOS_DIR" \
  --stage2a_ckpt "$DATA_DIR/checkpoints/v2/v2_stage2a_feat.pt" \
  --out_ckpt "$DATA_DIR/checkpoints/v2/v2_stage2_vision_detr.pt" \
  --steps 2500 --lr 6.0e-5
