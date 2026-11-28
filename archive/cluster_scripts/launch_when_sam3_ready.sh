#!/bin/bash
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"

echo "=== Downloading SAM 3 checkpoint from Hugging Face ==="
"$PY" -c "
import pathlib, shutil
from huggingface_hub import hf_hub_download

tok = pathlib.Path('/home/harshila/.cache/huggingface/token').read_text().strip()
dst = pathlib.Path('$DATA/checkpoints/sam3.pt')
if not dst.exists() or dst.stat().st_size < 100_000_000:
    p = hf_hub_download(repo_id='facebook/sam3', filename='sam3.pt', token=tok, cache_dir='/tmp/hf_sam3_dl')
    shutil.copy2(p, dst)
    shutil.rmtree('/tmp/hf_sam3_dl', ignore_errors=True)
print('SAM 3 checkpoint ready:', dst, dst.stat().st_size)
"

# Ensure 50K manifest exists before launching 8-worker array
if [ ! -s "$DATA/cache/manifest_50000.json" ]; then
    echo "=== Building manifest_50000.json ==="
    PYTHONPATH="$ROOT/src" "$PY" -c "
import json, pathlib
from datasets_zip import build_50k_distill_manifest
p = pathlib.Path('$DATA/cache/manifest_50000.json')
p.parent.mkdir(parents=True, exist_ok=True)
m = build_50k_distill_manifest('$DATA', 50000, 42)
p.write_text(json.dumps(m))
print('Built manifest:', len(m))
"
fi

# 1. Submit SAM 3 Teacher Upper-Bound Evaluation
TEACH_JID=$(sbatch --parsable "$ROOT/src/eval_sam3_teacher.sbatch")
echo "Submitted SAM 3 Teacher Eval Job: $TEACH_JID"

# 2. Submit 8-GPU Feature Caching Array on mit_normal_gpu
CACHE_JID=$(sbatch --parsable --partition=mit_normal_gpu "$ROOT/src/cache_sam3_array.sbatch")
echo "Submitted 8-GPU SAM 3 Feature Caching Array: $CACHE_JID"

# 3. Chain L0 and L1 Full Distillation + Ablation Eval Jobs in parallel
KD_L0_JID=$(sbatch --parsable --dependency=afterok:${CACHE_JID} --export=ALL,MODEL_VARIANT=l0 --job-name=kd_evit_l0 --output="$ROOT/logs/distill_l0_%j.out" --error="$ROOT/logs/distill_l0_%j.err" "$ROOT/src/run_distill.sbatch")
KD_L1_JID=$(sbatch --parsable --dependency=afterok:${CACHE_JID} --export=ALL,MODEL_VARIANT=l1 --job-name=kd_evit_l1 --output="$ROOT/logs/distill_l1_%j.out" --error="$ROOT/logs/distill_l1_%j.err" "$ROOT/src/run_distill.sbatch")
echo "Chained L0 Distillation Job: $KD_L0_JID and L1 Distillation Job: $KD_L1_JID"

squeue -u harshila
