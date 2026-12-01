#!/bin/bash
#SBATCH --job-name=v2_diag_abd
#SBATCH --partition=debug-gpu
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:45:00
#SBATCH --output=/home/gridsan/havlani/tinyml_sam3/logs/v2_diag_abd_%j.out
#SBATCH --error=/home/gridsan/havlani/tinyml_sam3/logs/v2_diag_abd_%j.err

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

python -u "$HOME/tinyml_sam3/src/v2_diag_swaps.py" \
  --data_dir "$DATA_DIR" \
  --repos_dir "$REPOS_DIR" \
  --text_ckpt "$DATA_DIR/checkpoints/v2/text_12l_svd192_v2.pt" \
  --out_json "$DATA_DIR/results/diag_v2_swaps_abd.json" \
  --num_imgs 100
