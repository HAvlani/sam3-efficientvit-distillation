#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:30:00
#SBATCH --job-name=u1024_s2
#SBATCH --output=/home/harshila/tinyml_sam3/logs/u1024_s2_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/u1024_s2_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== Target #1 Step 2: Symmetric Frozen-Trunk Interactive Neck (512) + Grounding Neck (1024) ==="
nvidia-smi

# 1. Extract unified interactive init
"$PY" -u -c "
import torch
from pathlib import Path
ck = torch.load('$DATA/checkpoints/unified_dualneck_l1_1024/unified_step1_ready.pt', map_location='cpu', weights_only=False)
out = Path('$DATA/checkpoints/unified_dualneck_l1_1024/unified_step1_evit_only.pt')
torch.save({'state_dict': ck['evit_sam_state_dict']}, out)
print('Extracted unified 1024 interactive init to', out)
"

# 2. Step 2A: Frozen 38.04M Shared Trunk + Trainable Interactive SamNeck (5.55M) & Decoder (4.06M) + 3-Click
"$PY" -u "$ROOT/src/train_stage3_dereg.py" \
    --model_name efficientvit-sam-l1 \
    --init_ckpt "$DATA/checkpoints/unified_dualneck_l1_1024/unified_step1_evit_only.pt" \
    --sam3_ckpt "$DATA/checkpoints/sam3.pt" \
    --sam1_anchor_ckpt "$DATA/checkpoints/efficientvit_sam_l1.pt" \
    --sam1_anchor_model efficientvit-sam-l1 \
    --manifest "$DATA/cache/manifest_50000.json" \
    --repos_dir "$ROOT/repos" \
    --out_dir "$DATA/checkpoints/unified_dualneck_l1_1024/step2a_interactive_neck" \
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

# Enforce & verify 100% bit-exact shared trunk invariance (weights + BN buffers)
"$PY" -u -c "
import torch
s1 = torch.load('$DATA/checkpoints/unified_dualneck_l1_1024/unified_step1_evit_only.pt', map_location='cpu', weights_only=False)['state_dict']
s2 = torch.load('$DATA/checkpoints/unified_dualneck_l1_1024/step2a_interactive_neck/dereg_kd_best.pt', map_location='cpu', weights_only=False)
w_diffs = [k for k in s1 if k.startswith('image_encoder.backbone.') and not any(x in k for x in ('running_mean','running_var','num_batches_tracked')) and not torch.equal(s1[k], s2[k])]
assert len(w_diffs) == 0, f'Weight diffs: {w_diffs[:5]}'
for k in s1:
    if k.startswith('image_encoder.backbone.'):
        s2[k] = s1[k].clone()
out = '$DATA/checkpoints/unified_dualneck_l1_1024/step2a_interactive_neck/dereg_kd_best_bitexact.pt'
torch.save(s2, out)
print('Verified 0 weight diffs and saved bit-exact interactive ckpt to', out)
"

# 3. Full interactive eval
"$PY" -u "$ROOT/src/eval_suite.py" \
    --tag unified_dualneck_l1_1024_interactive \
    --model_type efficientvit-sam-l1 \
    --ckpt "$DATA/checkpoints/unified_dualneck_l1_1024/step2a_interactive_neck/dereg_kd_best_bitexact.pt" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_json "$DATA/results/eval_unified1024_interactive.json" \
    --skip_speed

# 4. Step 2B: Calibrate ONLY FastGroundingFPNNeck (11.32M) at 1024x1024 on 100% frozen trunk & head
"$PY" -u "$ROOT/src/train_text_v2_frozen_head_step2.py" \
    --step1_ckpt "$DATA/checkpoints/unified_dualneck_l1_1024/unified_step1_ready.pt" \
    --evit_model efficientvit-sam-l1 \
    --init_ckpt "$DATA/checkpoints/dereg_kd_l1/dereg_kd_best.pt" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_dir "$DATA/checkpoints/unified_dualneck_l1_1024/step2b_grounding" \
    --img_size 1024 \
    --max_train_images 6000 \
    --epochs 2 \
    --batch_size 2 \
    --lr_neck 4e-5

# 5. Evaluate 1024 grounding branch (6L + 4L decoder early-exit) on 500 COCO Val + 600 Unseen Prompts
"$PY" -u "$ROOT/src/eval_single_v2_text.py" \
    --ckpt "$DATA/checkpoints/unified_dualneck_l1_1024/step2b_grounding/best_frozen_head.pt" \
    --tag unified_dualneck_l1_1024_6L \
    --dec_layers 6 \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_json "$DATA/results/eval_unified1024_text.json"

"$PY" -u "$ROOT/src/eval_single_v2_text.py" \
    --ckpt "$DATA/checkpoints/unified_dualneck_l1_1024/step2b_grounding/best_frozen_head.pt" \
    --tag unified_dualneck_l1_1024_4L \
    --dec_layers 4 \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_json "$DATA/results/eval_unified1024_text_dec4l.json"

echo "=== Done Unified 1024 Step 2A + 2B + Full Eval at $(date) ==="
