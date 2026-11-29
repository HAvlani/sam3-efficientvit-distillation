#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node2000,node2001,node2104,node2119,node2304,node2434,node2802,node2906,node3009,node3101,node3401-c1,node3804,node3907,node3911,node4000,node4301,node4309,node4500,node4501,node4507,node4900,node5201,node5204,node[5500-5502]-c1,node[5600-5602]-c1,node[5700-5702]-c1,node[5800-5802]-c1,node5900-c1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=00:55:00
#SBATCH --requeue
#SBATCH --job-name=uni_txt_law
#SBATCH --output=/home/harshila/tinyml_sam3/logs/uni_txt_law_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/uni_txt_law_%j.err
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
    CUR_EXC=$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/.*ExcNodeList=\([^ ]*\).*/\1/p')
    if [ -n "$CUR_EXC" ] && [ "$CUR_EXC" != "(null)" ]; then
        scontrol update JobId="$SLURM_JOB_ID" ExcNodeList="${CUR_EXC},${BAD_NODE}" || true
    else
        scontrol update JobId="$SLURM_JOB_ID" ExcNodeList="${BAD_NODE}" || true
    fi
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
fi

if [ -s "$DATA/results/eval_text_scaling_clean.json" ]; then
    echo "Clean 9-tower text scaling evaluation already complete"
    exit 0
fi

"$PY" -u "$ROOT/src/train_text_encoder.py" \
    --data_dir "$DATA" \
    --repos_dir "$ROOT/repos" \
    --student_ckpt "$DATA/checkpoints/unified_v4/unified_v4_final.pt" \
    --out_dir "$DATA/checkpoints/unified_clean/text" \
    --out_json "$DATA/results/eval_text_scaling_clean.json" \
    --epochs 6 \
    --batch_size 512
