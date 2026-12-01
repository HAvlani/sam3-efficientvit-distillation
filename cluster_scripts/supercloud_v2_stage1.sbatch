#!/bin/bash
#SBATCH --job-name=v2_s1_text
#SBATCH --partition=debug-gpu
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=/home/gridsan/havlani/tinyml_sam3/logs/v2_s1_text_%j.out
#SBATCH --error=/home/gridsan/havlani/tinyml_sam3/logs/v2_s1_text_%j.err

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

python -u "$HOME/tinyml_sam3/src/v2_train_text.py" \
  --data_dir "$DATA_DIR" \
  --repos_dir "$REPOS_DIR" \
  --out_ckpt "$DATA_DIR/checkpoints/v2/text_12l_svd192_v2.pt" \
  --epochs 3 --batch_size 512 --lr 2.5e-4
