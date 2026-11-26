#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:30:00
#SBATCH --job-name=uni_s2
#SBATCH --output=/home/harshila/tinyml_sam3/logs/uni_s2_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/uni_s2_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== Target #2 Step 2: Unified Single-Backbone Dual-Neck L1 (Frozen Shared Trunk -> Interactive + Grounding) ==="
nvidia-smi

# 1. Extract unified interactive weights (shared trunk + interactive neck + mask decoder)
"$PY" -u -c "
import torch
from pathlib import Path
ck = torch.load('$DATA/checkpoints/unified_dualneck_l1/unified_step1_ready.pt', map_location='cpu', weights_only=False)
out = Path('$DATA/checkpoints/unified_dualneck_l1/unified_step1_evit_only.pt')
torch.save({'state_dict': ck['evit_sam_state_dict']}, out)
print('Extracted unified interactive init to', out)
"

# 2. Step 2A: Realign ONLY interactive prompt_encoder + mask_decoder (shared trunk 100% FROZEN!)
"$PY" -u "$ROOT/src/train_stage3_dereg.py" \
    --model_name efficientvit-sam-l1 \
    --init_ckpt "$DATA/checkpoints/unified_dualneck_l1/unified_step1_evit_only.pt" \
    --sam3_ckpt "$DATA/checkpoints/sam3.pt" \
    --sam1_anchor_ckpt "$DATA/checkpoints/efficientvit_sam_l1.pt" \
    --sam1_anchor_model efficientvit-sam-l1 \
    --manifest "$DATA/cache/manifest_50000.json" \
    --repos_dir "$ROOT/repos" \
    --out_dir "$DATA/checkpoints/unified_dualneck_l1/step2a_interactive" \
    --train_offset 0 \
    --max_train_images 16000 \
    --epochs 1 \
    --batch_size 4 \
    --lr_decoder 1e-4 \
    --lr_backbone_mult 0.0 \
    --encoder_freeze_steps 999999 \
    --lambda_feat_reg 0.0 \
    --roi_weight 0.65 \
    --enable_3click

# 3. Evaluate unified model's interactive branch via eval_suite.py
"$PY" -u "$ROOT/src/eval_suite.py" \
    --tag unified_dualneck_l1_interactive \
    --model_type efficientvit-sam-l1 \
    --ckpt "$DATA/checkpoints/unified_dualneck_l1/step2a_interactive/dereg_kd_best.pt" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_json "$DATA/results/eval_unified_interactive.json" \
    --skip_speed

# 4. Step 2B: Calibrate ONLY FastGroundingFPNNeck through SAM 3's 100% FROZEN grounding head (shared trunk 100% FROZEN!)
"$PY" -u "$ROOT/src/train_text_v2_frozen_head_step2.py" \
    --step1_ckpt "$DATA/checkpoints/unified_dualneck_l1/unified_step1_ready.pt" \
    --evit_model efficientvit-sam-l1 \
    --init_ckpt "$DATA/checkpoints/dereg_kd_l1/dereg_kd_best.pt" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_dir "$DATA/checkpoints/unified_dualneck_l1/step2b_grounding" \
    --img_size 768 \
    --max_train_images 6000 \
    --epochs 2 \
    --batch_size 2 \
    --lr_neck 4e-5

# 5. Evaluate unified model's 100%-frozen-head grounding branch on 500 COCO Val + 600 Unseen Prompts
"$PY" -u "$ROOT/src/eval_single_v2_text.py" \
    --ckpt "$DATA/checkpoints/unified_dualneck_l1/step2b_grounding/best_frozen_head.pt" \
    --tag unified_dualneck_l1_768 \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_json "$DATA/results/eval_unified_text.json"

echo "=== Done Unified Single-Backbone Dual-Neck Step 2A + 2B + Full Eval at $(date) ==="
