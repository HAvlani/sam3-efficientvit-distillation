#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node2000,node2001,node2104,node2119,node2304,node2434,node2802,node2906,node3009,node3101,node3401-c1,node3804,node3907,node3911,node4000,node4301,node4309,node4500,node4501,node4507,node4900,node5201,node5204,node[5500-5502]-c1,node[5600-5602]-c1,node[5700-5702]-c1,node[5800-5802]-c1,node5900-c1
#SBATCH --cpus-per-task=4
#SBATCH --mem=22G
#SBATCH --time=00:55:00
#SBATCH --requeue
#SBATCH --job-name=eval_exp_v5
#SBATCH --output=/home/harshila/tinyml_sam3/logs/eval_exp_v5_%j.out
#SBATCH --error=/home/harshila/tinyml_sam3/logs/eval_exp_v5_%j.err
set -euo pipefail

EVAL_PART="${1:-all}"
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

CKPT_V5="$DATA/checkpoints/unified_v4/unified_v5_final.pt"
CKPT_S1="$DATA/checkpoints/unified_v4/step1_frozen_decoder.pt"
TXT_V5="$DATA/checkpoints/unified_v4/text/OpenCLIP_SVD192_6L_best.pt"

LOCK_DIRS=()
cleanup_locks() {
    for d in "${LOCK_DIRS[@]:-}"; do
        [ -n "$d" ] && rmdir "$d" 2>/dev/null || true
    done
}
trap cleanup_locks EXIT

if [ "$EVAL_PART" = "export_only" ]; then
    if [ ! -s "$DATA/results/standalone_predictor_parity.json" ] || [ ! -s "$DATA/checkpoints/unified_efficientvit_sam3_bf16.pt" ]; then
        echo "=== [4/4] Standalone BF16 Export & Parity Audit ==="
        "$PY" -u "$ROOT/src/export_standalone_unified.py" \
            --data_dir "$DATA" \
            --repos_dir "$ROOT/repos" \
            --unified_ckpt "$CKPT_V5" \
            --text_ckpt "$TXT_V5" \
            --out_ckpt "$DATA/checkpoints/unified_efficientvit_sam3_bf16.pt" \
            --out_json "$DATA/results/standalone_predictor_parity.json" \
            --num_dec_layers 4
    fi
    exit 0
fi

if [ "$EVAL_PART" = "l40s_speed_only" ]; then
    if [ ! -s "$DATA/results/eval_l40s_speed_v5.json" ] && mkdir "$DATA/results/.lock_sec_spd" 2>/dev/null; then
        LOCK_DIRS+=("$DATA/results/.lock_sec_spd")
        echo "=== Fast L40S Latency & Throughput Benchmark (768^2 & 1024^2) ==="
        "$PY" -u "$ROOT/src/bench_l40s_v5.py" \
            --data_dir "$DATA" \
            --repos_dir "$ROOT/repos" \
            --unified_ckpt "$CKPT_V5" \
            --ref_supp_json "$DATA/results/eval_v4_ref_supp.json" \
            --out_json "$DATA/results/eval_l40s_speed_v5.json"
    fi
    exit 0
fi

if [ "$EVAL_PART" = "supp_only" ]; then
    if [ ! -s "$DATA/results/eval_unified_supp.json" ] && mkdir "$DATA/results/.lock_sec_supp" 2>/dev/null; then
        LOCK_DIRS+=("$DATA/results/.lock_sec_supp")
        echo "=== [3/4] Supplemental Evals (Multi-Tau 5 Towers + Speed + Frozen-Decoder Ablation) ==="
        "$PY" -u "$ROOT/src/eval_unified_supp.py" \
            --data_dir "$DATA" \
            --repos_dir "$ROOT/repos" \
            --unified_ckpt "$CKPT_V5" \
            --stage1_ckpt "$CKPT_S1" \
            --text_ckpt "$TXT_V5" \
            --reuse_supp_json "$DATA/results/eval_v4_ref_supp.json" \
            --img_size 768 \
            --out_json "$DATA/results/eval_unified_supp.json"
    fi
    exit 0
fi

if [ "$EVAL_PART" = "all" ] || [ "$EVAL_PART" = "768_supp_export" ] || [ "$EVAL_PART" = "768_only" ]; then
    if [ ! -s "$DATA/results/eval_unified_768.json" ] && mkdir "$DATA/results/.lock_sec_768" 2>/dev/null; then
        LOCK_DIRS+=("$DATA/results/.lock_sec_768")
        echo "=== [1/4] Canonical Unified Eval @ 768^2 (Trained 4-Slot Decoder + 5 Text Towers + Cross-Head Synergy) ==="
        "$PY" -u "$ROOT/src/eval_unified_all.py" \
            --data_dir "$DATA" \
            --repos_dir "$ROOT/repos" \
            --unified_ckpt "$CKPT_V5" \
            --text_ckpt "$TXT_V5" \
            --img_size 768 \
            --out_json "$DATA/results/eval_unified_768.json"
    fi
fi

if [ "$EVAL_PART" = "all" ] || [ "$EVAL_PART" = "1024_only" ]; then
    if [ ! -s "$DATA/results/eval_unified_1024.json" ] && mkdir "$DATA/results/.lock_sec_1024" 2>/dev/null; then
        LOCK_DIRS+=("$DATA/results/.lock_sec_1024")
        echo "=== [2/4] Canonical Unified Eval @ 1024^2 (Trained 4-Slot Decoder + Scale-Covariant Adapter + Cross-Head Synergy) ==="
        "$PY" -u "$ROOT/src/eval_unified_all.py" \
            --data_dir "$DATA" \
            --repos_dir "$ROOT/repos" \
            --unified_ckpt "$CKPT_V5" \
            --text_ckpt "$TXT_V5" \
            --img_size 1024 \
            --out_json "$DATA/results/eval_unified_1024.json"
    fi
fi

if [ "$EVAL_PART" = "all" ] || [ "$EVAL_PART" = "768_supp_export" ] || [ "$EVAL_PART" = "supp_export_only" ]; then
    if ( [ ! -s "$DATA/results/eval_unified_supp.json" ] || [ ! -s "$DATA/results/standalone_predictor_parity.json" ] ) && mkdir "$DATA/results/.lock_sec_supp" 2>/dev/null; then
        LOCK_DIRS+=("$DATA/results/.lock_sec_supp")
        if [ ! -s "$DATA/results/eval_unified_supp.json" ]; then
            echo "=== [3/4] Supplemental Evals (Multi-Tau 5 Towers + L40S Speed + Frozen-Decoder Ablation) ==="
            "$PY" -u "$ROOT/src/eval_unified_supp.py" \
                --data_dir "$DATA" \
                --repos_dir "$ROOT/repos" \
                --unified_ckpt "$CKPT_V5" \
                --stage1_ckpt "$CKPT_S1" \
                --text_ckpt "$TXT_V5" \
                --reuse_supp_json "$DATA/results/eval_v4_ref_supp.json" \
                --img_size 768 \
                --out_json "$DATA/results/eval_unified_supp.json"
        fi

        if [ ! -s "$DATA/results/standalone_predictor_parity.json" ] || [ ! -s "$DATA/checkpoints/unified_efficientvit_sam3_bf16.pt" ]; then
            echo "=== [4/4] Standalone BF16 Export & Parity Audit ==="
            "$PY" -u "$ROOT/src/export_standalone_unified.py" \
                --data_dir "$DATA" \
                --repos_dir "$ROOT/repos" \
                --unified_ckpt "$CKPT_V5" \
                --text_ckpt "$TXT_V5" \
                --out_ckpt "$DATA/checkpoints/unified_efficientvit_sam3_bf16.pt" \
                --out_json "$DATA/results/standalone_predictor_parity.json" \
                --num_dec_layers 4
        fi
    fi
fi

echo "=== COMPLETED EVAL_PART=${EVAL_PART} ==="
