#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=node2000,node2001,node2104,node2119,node2304,node2434,node2802,node2906,node3009,node3101,node3401-c1,node3804,node3907,node3911,node4000,node4004,node4007,node4008,node4301,node4309,node4500,node4501,node4507,node4900,node5003,node5004,node5005,node5101,node5103,node5104,node5106,node5201,node5202,node5203,node5204,node[5500-5502]-c1,node[5600-5602]-c1,node5603,node[5700-5702]-c1,node[5800-5802]-c1,node5900-c1
#SBATCH --cpus-per-task=2
#SBATCH --mem=22G
#SBATCH --time=00:15:00
#SBATCH --requeue
#SBATCH --job-name=sd_tinyml
#SBATCH --output=/home/harshila/tinyml_sam3/logs/sd_tinyml_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/sd_tinyml_%j.err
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

CKPT_CLEAN="$DATA/checkpoints/unified_clean/unified_768_clean.pt"
CKPT_BF16="$DATA/checkpoints/unified_efficientvit_sam3_bf16.pt"

if [ ! -s "$DATA/results/standalone_predictor_parity.json" ]; then
    echo "=== [1/2] Export Single-Decoder 5-Mode BF16 Checkpoint & Verify Strict Parity ==="
    "$PY" -u "$ROOT/src/export_standalone_unified.py" \
        --data_dir "$DATA" \
        --repos_dir "$ROOT/repos" \
        --unified_ckpt "$CKPT_CLEAN" \
        --text_scaling_json "$DATA/results/eval_text_scaling_clean.json" \
        --out_ckpt "$CKPT_BF16" \
        --out_json "$DATA/results/standalone_predictor_parity.json" \
        --num_dec_layers 6
fi

STAGE="${1:-all}"
echo "=== [2/2] Run Canonical Suite (stage=$STAGE) ==="
"$PY" -u "$ROOT/src/eval_single_decoder_and_tinyml.py" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --unified_ckpt "$CKPT_CLEAN" \
    --standalone_ckpt "$CKPT_BF16" \
    --out_json "$DATA/results/eval_single_decoder_and_tinyml.json" \
    --stage "$STAGE"

echo "=== COMPLETED SINGLE-DECODER + TINYML SUITE ==="
