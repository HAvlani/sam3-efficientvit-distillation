#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:45:00
#SBATCH --job-name=uv3_all
#SBATCH --output=/home/harshila/tinyml_sam3/logs/uv3_all_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/uv3_all_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export HF_HOME="$DATA/checkpoints/openclip_cache"

nvidia-smi
"$PY" -c 'import torch; print("GPU:", torch.cuda.get_device_name(0), "VRAM:", round(torch.cuda.get_device_properties(0).total_memory/1e9, 1), "GB")'

CKPT_V3="$DATA/checkpoints/unified_v3/unified_v3_final.pt"
CKPT_S1="$DATA/checkpoints/unified_v3/step1_sam3_int.pt"
TEXT_500K="$DATA/checkpoints/unified_v2_plus/text/OpenCLIP_SVD192_6L_best.pt"

echo "=== [1/5] Pure-SAM3 Interactive KD (Resuming Phase 2 from step1_sam3_int.pt) ==="
"$PY" -u "$ROOT/src/train_unified_sam3_interactive.py" \
    --init_unified_ckpt "$DATA/checkpoints/unified_v2/unified_v2_final.pt" \
    --init_evit_ckpt "$DATA/checkpoints/efficientvit_sam_l1.pt" \
    --skip_phase1_ckpt "$CKPT_S1" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --out_dir "$DATA/checkpoints/unified_v3" \
    --phase1_steps 2500 \
    --phase2_steps 5500 \
    --batch_size_p1 8 \
    --batch_size_p2 4 \
    --val_every 500

echo "=== [2/5] Full Unified Eval @ 768^2 (Default) ==="
"$PY" -u "$ROOT/src/eval_unified_v2_all.py" \
    --unified_ckpt "$CKPT_V3" \
    --text_ckpt_v2p "$TEXT_500K" \
    --img_size 768 \
    --out_json "$DATA/results/eval_unified_v2_all.json"

echo "=== [3/5] Full Unified Eval @ 1024^2 (Multi-Res) ==="
"$PY" -u "$ROOT/src/eval_unified_v2_all.py" \
    --unified_ckpt "$CKPT_V3" \
    --text_ckpt_v2p "$TEXT_500K" \
    --img_size 1024 \
    --out_json "$DATA/results/eval_unified_multires_1024.json"

echo "=== [4/5] Supplemental Evals (Multi-Tau, L40S Speed, Frozen-Decoder Ablation) ==="
"$PY" -u "$ROOT/src/eval_unified_v2_supp.py" \
    --unified_ckpt "$CKPT_V3" \
    --stage1_ckpt "$CKPT_S1" \
    --text_ckpt_v2p "$TEXT_500K" \
    --img_size 768 \
    --out_json "$DATA/results/eval_unified_v2_supp.json"

echo "=== [5/5] Standalone 106.2M Checkpoint Export & Parity Audit ==="
"$PY" -u "$ROOT/src/export_standalone_unified.py" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --unified_ckpt "$CKPT_V3" \
    --text_ckpt "$TEXT_500K" \
    --out_ckpt "$DATA/checkpoints/unified_efficientvit_sam3_fp16.pt" \
    --out_json "$DATA/results/standalone_predictor_parity.json" \
    --num_dec_layers 4

echo "=== ALL 5 PIPELINE STAGES COMPLETED SUCCESSFULLY ==="
