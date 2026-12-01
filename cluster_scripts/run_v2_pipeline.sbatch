#!/bin/bash
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --exclude=node2000,node2001,node2104,node2119,node2304,node2434,node2802,node2906,node3009,node3101,node3401-c1,node3804,node3907,node3911,node4000,node4004,node4007,node4008,node4301,node4309,node4500,node4501,node4507,node4900,node5003,node5004,node5005,node5101,node5103,node5104,node5106,node5201,node5202,node5203,node5204,node[5500-5502]-c1,node[5600-5602]-c1,node5603,node[5700-5702]-c1,node[5800-5802]-c1,node5900-c1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --job-name=v2_pipe
#SBATCH --output=/home/harshila/tinyml_sam3/logs/v2_pipe_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/v2_pipe_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
export TINYML_REPOS_DIR="$ROOT/repos"
export TINYML_DATA_DIR="$DATA"
export HF_HUB_OFFLINE=1
export HF_HOME="$DATA/checkpoints/openclip_cache"

if ! (nvidia-smi && "$PY" -c "import torch; assert torch.cuda.is_available(); torch.zeros(1, device='cuda'); print('CUDA OK:', torch.cuda.get_device_name(0))"); then
    BAD_NODE=$(hostname -s)
    CUR_EXC=$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/.*ExcNodeList=\([^ ]*\).*/\1/p')
    if [ -n "$CUR_EXC" ] && [ "$CUR_EXC" != "(null)" ]; then
        scontrol update JobId="$SLURM_JOB_ID" ExcNodeList="${CUR_EXC},${BAD_NODE}" || true
    else
        scontrol update JobId="$SLURM_JOB_ID" ExcNodeList="${BAD_NODE}" || true
    fi
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
fi

echo "=== [1/3] Stage 1: Balanced Image-Free 12L SVD-192 Text Alignment (LVIS + Control Tokens) ==="
"$PY" -u "$ROOT/src/v2_train_text.py" \
    --data_dir "$DATA" --repos_dir "$ROOT/repos" \
    --out_ckpt "$DATA/checkpoints/v2/text_12l_svd192_v2.pt"

echo "=== [2/3] Stage 2: Native-Grid 896^2 Letterbox Vision + 4E/3D DETR Distillation ==="
"$PY" -u "$ROOT/src/v2_train_vision_detr.py" \
    --data_dir "$DATA" --repos_dir "$ROOT/repos" \
    --text_ckpt "$DATA/checkpoints/v2/text_12l_svd192_v2.pt" \
    --out_ckpt "$DATA/checkpoints/v2/v2_stage2_vision_detr.pt"

echo "=== [3/3] Stage 3: Locked-Pyramid Query-Conditioned Single-Decoder Mask KD ==="
"$PY" -u "$ROOT/src/v2_train_mask_decoder.py" \
    --data_dir "$DATA" --repos_dir "$ROOT/repos" \
    --stage2_ckpt "$DATA/checkpoints/v2/v2_stage2_vision_detr.pt" \
    --out_ckpt "$DATA/checkpoints/v2/v2_unified_896_bf16.pt"
