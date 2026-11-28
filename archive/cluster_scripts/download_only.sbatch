#!/bin/bash
#SBATCH --partition=mit_data_transfer
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=tinyml_dl
#SBATCH --output=/home/harshila/tinyml_sam3/logs/dl_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/dl_%j.err
set -euo pipefail

echo "=== Starting Parallel Dataset & Checkpoint Downloads on $(hostname) at $(date) ==="
ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
mkdir -p "$DATA/checkpoints" "$DATA/datasets/annotations"

cd "$DATA/checkpoints"
([ -s efficientvit_sam_l0.pt ] || curl -sSL -o efficientvit_sam_l0.pt https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/efficientvit_sam_l0.pt) &
C1=$!
([ -s efficientvit_sam_l1.pt ] || curl -sSL -o efficientvit_sam_l1.pt https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/efficientvit_sam_l1.pt) &
C2=$!
([ -s distilled_efficientvit_sam_l0.pt ] || curl -sSL -o distilled_efficientvit_sam_l0.pt https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/distilled_model/efficientvit_sam_l0.pt) &
C3=$!

cd "$DATA/datasets"
([ -s coco_vitdet.json ] || curl -sSL -o coco_vitdet.json https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/source_json_file/coco_vitdet.json) &
D0=$!
([ -s val2017.zip ] || curl -sSL -o val2017.zip http://images.cocodataset.org/zips/val2017.zip) &
D1=$!
([ -s annotations_trainval2017.zip ] || curl -sSL -o annotations_trainval2017.zip http://images.cocodataset.org/annotations/annotations_trainval2017.zip) &
D2=$!
([ -s thin_object_detection.zip ] || curl -sSL -o thin_object_detection.zip https://huggingface.co/sam-hq-team/sam-hq-training/resolve/main/data/thin_object_detection.zip) &
D3=$!
([ -s DIS5K.zip ] || curl -sSL -o DIS5K.zip https://huggingface.co/sam-hq-team/sam-hq-training/resolve/main/data/DIS5K.zip) &
D4=$!
([ -s cascade_psp.zip ] || curl -sSL -o cascade_psp.zip https://huggingface.co/sam-hq-team/sam-hq-training/resolve/main/data/cascade_psp.zip) &
D5=$!
([ -s train2017.zip ] || curl -sSL -o train2017.zip http://images.cocodataset.org/zips/train2017.zip) &
D6=$!

wait $C1 $C2 $C3 $D0 $D1 $D2 $D3 $D4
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
echo "=== All Eval Datasets & Checkpoints Ready at $(date)! Waiting for train2017 + cascade_psp... ==="

wait $D5 $D6
touch "$ROOT/ENV_AND_DATA_READY"
ls -lh "$DATA/checkpoints" "$DATA/datasets"
echo "=== All Downloads Complete at $(date) ==="
