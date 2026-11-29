#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=node2000,node2001,node2104,node2119,node2304,node2434,node2802,node2906,node3009,node3101,node3401-c1,node3804,node3907,node3911,node4000,node4301,node4309,node4500,node4501,node4507,node4900,node5201,node5204,node[5500-5502]-c1,node[5600-5602]-c1,node[5700-5702]-c1,node[5800-5802]-c1,node5900-c1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=00:45:00
#SBATCH --requeue
#SBATCH --job-name=train_text_v5
#SBATCH --output=/home/harshila/tinyml_sam3/logs/train_text_v5_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/train_text_v5_%j.err
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
export TINYML_REPOS_DIR="$ROOT/repos"
export TINYML_DATA_DIR="$DATA"
export HF_HUB_OFFLINE=1
export HF_HOME="$DATA/checkpoints/openclip_cache"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

if ! (nvidia-smi && "$PY" -c "import torch; assert torch.cuda.is_available(); torch.zeros(1, device='cuda'); print('CUDA OK:', torch.cuda.get_device_name(0))"); then
    BAD_NODE=$(hostname -s)
    echo "NVML/CUDA init failed on ${BAD_NODE}; adding to ExcNodeList and requeuing..."
    CUR_EXC=$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/.*ExcNodeList=\([^ ]*\).*/\1/p')
    if [ -n "$CUR_EXC" ] && [ "$CUR_EXC" != "(null)" ]; then
        scontrol update JobId="$SLURM_JOB_ID" ExcNodeList="${CUR_EXC},${BAD_NODE}" || true
    else
        scontrol update JobId="$SLURM_JOB_ID" ExcNodeList="${BAD_NODE}" || true
    fi
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
fi

if [ -s "$DATA/checkpoints/unified_v4/text/OpenCLIP_SVD192_12L_done.pt" ] && [ -s "$DATA/checkpoints/unified_v4/text/OpenCLIP_SVD192_6L_stageA_traj_done.pt" ]; then
    echo "Text v5 (12L SVD + 6L Trajectory) already complete"
    exit 0
fi

"$PY" -u "$ROOT/src/train_text_encoder.py" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --init_text_ckpt "$DATA/checkpoints/unified_v4/text/OpenCLIP_SVD192_6L_best.pt" \
    --student_ckpt "$DATA/checkpoints/unified_v4/unified_v4_final.pt" \
    --out_dir "$DATA/checkpoints/unified_v4/text" \
    --target_phrases 500000 \
    --epochs_12l 6 \
    --stage_a_epochs 8 \
    --stage_b_steps 1000 \
    --batch_size_a 512 \
    --lr_12l 8.0e-5 \
    --lr_a 8.0e-5 \
    --lr_b 2.0e-5
