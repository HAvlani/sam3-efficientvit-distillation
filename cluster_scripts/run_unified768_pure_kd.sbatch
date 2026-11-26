#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=uni_pkd
#SBATCH --output=/home/harshila/tinyml_sam3/logs/uni_pkd_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/uni_pkd_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== Zero-Heuristic Pure SAM 3 KD on Unified Dual-Neck L1 (Frozen 38.04M Trunk + SamNeck & Decoder) ==="
nvidia-smi

"$PY" -u "$ROOT/src/train_mask_kd.py" \
    --model_name efficientvit-sam-l1 \
    --init_ckpt "$DATA/checkpoints/unified_dualneck_l1/unified_step1_evit_only.pt" \
    --sam3_ckpt "$DATA/checkpoints/sam3.pt" \
    --manifest "$DATA/cache/manifest_50000.json" \
    --repos_dir "$ROOT/repos" \
    --out_dir "$DATA/checkpoints/unified_dualneck_l1/step2a_pure_kd" \
    --train_offset 0 \
    --max_train_images 12000 \
    --epochs 1 \
    --batch_size 4 \
    --lr_decoder 1.5e-4 \
    --lr_backbone_mult 0.5 \
    --encoder_freeze_steps 300 \
    --tau 2.0 \
    --lambda_kd 0.25 \
    --lambda_feat_reg 0.0 \
    --freeze_backbone_only \
    --pure_sam3_argmax

"$PY" -u -c "
import torch
s1 = torch.load('$DATA/checkpoints/unified_dualneck_l1/unified_step1_evit_only.pt', map_location='cpu', weights_only=False)['state_dict']
s2 = torch.load('$DATA/checkpoints/unified_dualneck_l1/step2a_pure_kd/mask_kd_best.pt', map_location='cpu', weights_only=False)
diffs = [k for k in s1 if k.startswith('image_encoder.backbone.') and not torch.equal(s1[k], s2[k])]
assert len(diffs) == 0, f'Backbone mutated: {diffs[:5]}'
print('VERIFIED BIT-EXACT SHARED TRUNK INVARIANCE (0 mutated tensors across image_encoder.backbone)!')
"

"$PY" -u "$ROOT/src/eval_suite.py" \
    --tag unified768_pure_kd \
    --model_type efficientvit-sam-l1 \
    --ckpt "$DATA/checkpoints/unified_dualneck_l1/step2a_pure_kd/mask_kd_best.pt" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_json "$DATA/results/eval_unified768_pure_kd.json" \
    --skip_speed

echo "=== Done Unified Pure KD at $(date) ==="
