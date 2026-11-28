#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=uni_s2a
#SBATCH --output=/home/harshila/tinyml_sam3/logs/uni_s2a_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/uni_s2a_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== Target #2 Symmetric Step 2A: Frozen 38.04M Shared Trunk + Trainable Interactive SamNeck (5.55M) & Decoder (4.06M) ==="
nvidia-smi

"$PY" -u "$ROOT/src/train_stage3_dereg.py" \
    --model_name efficientvit-sam-l1 \
    --init_ckpt "$DATA/checkpoints/unified_dualneck_l1/unified_step1_evit_only.pt" \
    --sam3_ckpt "$DATA/checkpoints/sam3.pt" \
    --sam1_anchor_ckpt "$DATA/checkpoints/efficientvit_sam_l1.pt" \
    --sam1_anchor_model efficientvit-sam-l1 \
    --manifest "$DATA/cache/manifest_50000.json" \
    --repos_dir "$ROOT/repos" \
    --out_dir "$DATA/checkpoints/unified_dualneck_l1/step2a_interactive_neck" \
    --train_offset 0 \
    --max_train_images 12000 \
    --epochs 1 \
    --batch_size 4 \
    --lr_decoder 1e-4 \
    --lr_backbone_mult 0.5 \
    --encoder_freeze_steps 200 \
    --freeze_backbone_only \
    --lambda_feat_reg 0.0 \
    --roi_weight 0.65 \
    --enable_3click

# Verify bit-exact shared trunk invariance before evaluation
"$PY" -u -c "
import torch
s1 = torch.load('$DATA/checkpoints/unified_dualneck_l1/unified_step1_evit_only.pt', map_location='cpu', weights_only=False)['state_dict']
s2 = torch.load('$DATA/checkpoints/unified_dualneck_l1/step2a_interactive_neck/dereg_kd_best.pt', map_location='cpu', weights_only=False)
diffs = [k for k in s1 if k.startswith('image_encoder.backbone.') and not torch.equal(s1[k], s2[k])]
assert len(diffs) == 0, f'Backbone mutated: {diffs[:5]}'
print('VERIFIED BIT-EXACT SHARED TRUNK INVARIANCE (0 mutated tensors across image_encoder.backbone)!')
"

"$PY" -u "$ROOT/src/eval_suite.py" \
    --tag unified_dualneck_l1_interactive_neck \
    --model_type efficientvit-sam-l1 \
    --ckpt "$DATA/checkpoints/unified_dualneck_l1/step2a_interactive_neck/dereg_kd_best.pt" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_json "$DATA/results/eval_unified_interactive_neck.json" \
    --skip_speed

echo "=== Done Symmetric Step 2A at $(date) ==="
