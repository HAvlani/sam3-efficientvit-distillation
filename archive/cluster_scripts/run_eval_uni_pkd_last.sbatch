#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --job-name=eval_upkd
#SBATCH --output=/home/harshila/tinyml_sam3/logs/eval_upkd_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/eval_upkd_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

echo "=== Evaluating Converged EndEpoch Unified L1 (Pure SAM 3 KD, mask_kd_last.pt) ==="
nvidia-smi

"$PY" -u -c "
import torch
s1 = torch.load('$DATA/checkpoints/unified_dualneck_l1/unified_step1_evit_only.pt', map_location='cpu', weights_only=False)['state_dict']
s2 = torch.load('$DATA/checkpoints/unified_dualneck_l1/step2a_pure_kd/mask_kd_last.pt', map_location='cpu', weights_only=False)
diffs = [k for k in s1 if k.startswith('image_encoder.backbone.') and not torch.equal(s1[k], s2[k])]
assert len(diffs) == 0, f'Backbone mutated: {diffs[:5]}'
print('VERIFIED BIT-EXACT SHARED TRUNK INVARIANCE on mask_kd_last.pt (0 mutated tensors)!')
"

"$PY" -u "$ROOT/src/eval_suite.py" \
    --tag unified768_pure_kd_last \
    --model_type efficientvit-sam-l1 \
    --ckpt "$DATA/checkpoints/unified_dualneck_l1/step2a_pure_kd/mask_kd_last.pt" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_json "$DATA/results/eval_unified768_pure_kd.json" \
    --skip_speed

echo "=== Done Evaluating mask_kd_last.pt at $(date) ==="
