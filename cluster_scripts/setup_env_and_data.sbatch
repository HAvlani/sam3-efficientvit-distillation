#!/bin/bash
#SBATCH --partition=mit_data_transfer
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=tinyml_data
#SBATCH --output=/home/harshila/tinyml_sam3/logs/setup_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/setup_%j.err
set -euo pipefail

echo "=== Starting Env + Data Setup on $(hostname) at $(date) ==="

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
export PIP_CACHE_DIR="/tmp/pip_cache_${SLURM_JOB_ID:-local}"
mkdir -p "$PIP_CACHE_DIR" "$DATA/checkpoints" "$DATA/datasets/annotations"

# 1. Create clean Python 3.12 venv
if [ ! -f "$ROOT/venv/bin/python" ]; then
    echo "=== Creating Python 3.12 venv ==="
    /home/harshila/miniconda3/bin/python3 -m venv "$ROOT/venv"
fi

PY="$ROOT/venv/bin/python"
PIP="$ROOT/venv/bin/pip"

echo "=== Installing Python dependencies ==="
"$PIP" install -q --upgrade pip "setuptools<81" wheel
"$PIP" install -q torch torchvision --index-url https://download.pytorch.org/whl/cu124
"$PIP" install -q \
    "numpy>=1.26,<2" \
    "timm>=1.0.17" \
    einops \
    omegaconf \
    opencv-python-headless \
    tqdm \
    scipy \
    scikit-image \
    matplotlib \
    pandas \
    huggingface_hub \
    safetensors \
    "ftfy==6.1.1" \
    regex \
    "iopath>=0.1.10" \
    typing_extensions \
    pycocotools \
    lvis \
    torchprofile \
    torchmetrics \
    "git+https://github.com/facebookresearch/segment-anything.git"

"$PIP" install -q --no-deps -e "$ROOT/repos/sam3"
"$PIP" install -q --no-deps -e "$ROOT/repos/efficientvit"

echo "=== Verifying imports ==="
"$PY" -c "
import torch, sam3, efficientvit
from sam3.model_builder import build_sam3_image_model
from efficientvit.sam_model_zoo import create_efficientvit_sam_model
print('Imports OK! PyTorch:', torch.__version__)
"

# 2. Download EfficientViT-SAM checkpoints & ViTDet boxes
echo "=== Downloading EfficientViT-SAM checkpoints & ViTDet detections ==="
cd "$DATA/checkpoints"
[ -s efficientvit_sam_l0.pt ] || curl -sSL -o efficientvit_sam_l0.pt https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/efficientvit_sam_l0.pt
[ -s efficientvit_sam_l1.pt ] || curl -sSL -o efficientvit_sam_l1.pt https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/efficientvit_sam_l1.pt
[ -s distilled_efficientvit_sam_l0.pt ] || curl -sSL -o distilled_efficientvit_sam_l0.pt https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/distilled_model/efficientvit_sam_l0.pt

cd "$DATA/datasets"
[ -s coco_vitdet.json ] || curl -sSL -o coco_vitdet.json https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/source_json_file/coco_vitdet.json

# 3. Download COCO 2017 & HQSeg-44K in parallel (kept as .zip archives!)
echo "=== Downloading COCO 2017 & HQSeg-44K archives in parallel ==="
([ -s val2017.zip ] || curl -sSL -o val2017.zip http://images.cocodataset.org/zips/val2017.zip) &
P1=$!
([ -s annotations_trainval2017.zip ] || curl -sSL -o annotations_trainval2017.zip http://images.cocodataset.org/annotations/annotations_trainval2017.zip) &
P2=$!
([ -s thin_object_detection.zip ] || curl -sSL -o thin_object_detection.zip https://huggingface.co/sam-hq-team/sam-hq-training/resolve/main/data/thin_object_detection.zip) &
P3=$!
([ -s DIS5K.zip ] || curl -sSL -o DIS5K.zip https://huggingface.co/sam-hq-team/sam-hq-training/resolve/main/data/DIS5K.zip) &
P4=$!
([ -s cascade_psp.zip ] || curl -sSL -o cascade_psp.zip https://huggingface.co/sam-hq-team/sam-hq-training/resolve/main/data/cascade_psp.zip) &
P5=$!
([ -s train2017.zip ] || curl -sSL -o train2017.zip http://images.cocodataset.org/zips/train2017.zip) &
P6=$!

wait $P1 $P2
if [ ! -s "$DATA/datasets/annotations/instances_val2017.json" ]; then
    "$PY" -c "
import zipfile
with zipfile.ZipFile('$DATA/datasets/annotations_trainval2017.zip') as zf:
    for m in ['annotations/instances_val2017.json', 'annotations/instances_train2017.json']:
        zf.extract(m, '$DATA/datasets')
print('Extracted COCO instances JSONs')
"
fi
touch "$ROOT/VAL_DATA_READY"

wait $P3 $P4 $P5 $P6
rm -rf "$PIP_CACHE_DIR"
touch "$ROOT/ENV_AND_DATA_READY"
ls -lh "$DATA/checkpoints" "$DATA/datasets"
echo "=== Setup Complete at $(date) ==="
