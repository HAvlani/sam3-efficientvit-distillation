#!/usr/bin/env bash
# Push-the-button reproduction script for EfficientViT-SAM3.
#
# Usage:
#   ./reproduce.sh --self-test    # Verify all 5 prompt modes + latency on CUDA/MPS/CPU (~30s)
#   ./reproduce.sh --demo         # Launch live 5-mode interactive Gradio studio on :7860
#   ./reproduce.sh --showcase     # Export comparative 2x3 qualitative card (docs/figs/fig_demo_showcase.png)
#   ./reproduce.sh --eval         # Run full protocol-matched 7-benchmark + SA-Co/Gold evaluation
#   ./reproduce.sh --train        # Run full 3-stage zero-label distillation pipeline (requires SAM 3 + datasets)
#   ./reproduce.sh --all          # Run --self-test, --showcase, and --eval

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
    PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi
if [[ -d "$ROOT_DIR/.venv/lib" ]]; then
  SITE_PKGS="$(find "$ROOT_DIR/.venv/lib" -maxdepth 2 -name site-packages | head -n 1 || true)"
  if [[ -n "$SITE_PKGS" ]]; then
    export PYTHONPATH="${SITE_PKGS}:${ROOT_DIR}/src:${PYTHONPATH:-}"
  fi
fi
export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"

CKPT="${CKPT:-checkpoints/efficientvit_sam3_136m.pt}"
DATA_DIR="${DATA_DIR:-data}"
OUT_DIR="${OUT_DIR:-results}"
PORT="${PORT:-7860}"

usage() {
  sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
}

run_self_test() {
  echo "=== [1/3] Running 5-mode demo self-test ($CKPT) ==="
  "$PYTHON_BIN" demo.py --ckpt "$CKPT" --self-test
}

run_showcase() {
  echo "=== [2/3] Generating 2x3 comparative showcase figure ==="
  "$PYTHON_BIN" demo.py --ckpt "$CKPT" --showcase --out docs/figs/fig_demo_showcase.png
}

run_demo() {
  echo "=== Launching live 5-mode interactive demo on http://127.0.0.1:${PORT} ==="
  "$PYTHON_BIN" demo.py --ckpt "$CKPT" --port "$PORT"
}

run_eval() {
  echo "=== [3/3] Running full protocol-matched raw evaluation ($CKPT) ==="
  mkdir -p "$OUT_DIR"
  "$PYTHON_BIN" src/eval.py \
    --mode full \
    --ckpt "$CKPT" \
    --data_dir "$DATA_DIR" \
    --out_json "$OUT_DIR/eval_full_reproduced.json" \
    --saco_out_json "$OUT_DIR/eval_saco_reproduced.json"
}

run_train() {
  echo "=== Running 3-stage zero-label distillation pipeline ==="
  mkdir -p checkpoints "$DATA_DIR/sam3_tcache"
  "$PYTHON_BIN" src/train.py --build_teacher_cache --data_dir "$DATA_DIR" --teacher_cache_dir "$DATA_DIR/sam3_tcache"
  "$PYTHON_BIN" src/train.py --phase pyramid --img_size 1024 --neck_variant dual \
    --data_dir "$DATA_DIR" --teacher_cache_dir "$DATA_DIR/sam3_tcache" \
    --out_ckpt checkpoints/repro_stage1_pyramid.pt
  "$PYTHON_BIN" src/train.py --phase grounding --img_size 1024 --neck_variant dual_global \
    --warmstart_student_ckpt checkpoints/repro_stage1_pyramid.pt \
    --vocab_file data/zero_label_vocab_broad.txt --vocab_pool_size 16 \
    --aux_dec_weight 0.4 --aux_enc_weight 0.4 \
    --data_dir "$DATA_DIR" --teacher_cache_dir "$DATA_DIR/sam3_tcache" \
    --out_ckpt checkpoints/repro_stage2_grounding.pt
  "$PYTHON_BIN" src/train.py --phase interactive --img_size 1024 \
    --init_ckpt checkpoints/repro_stage2_grounding.pt --num_rollout_clicks 4 \
    --data_dir "$DATA_DIR" --teacher_cache_dir "$DATA_DIR/sam3_tcache" \
    --out_ckpt checkpoints/repro_stage3_final.pt
}

if [[ $# -eq 0 ]]; then
  usage
  exit 0
fi

case "$1" in
  --self-test) run_self_test ;;
  --showcase)  run_showcase ;;
  --demo)      run_demo ;;
  --eval)      run_eval ;;
  --train)     run_train ;;
  --all)       run_self_test; run_showcase; run_eval ;;
  -h|--help)   usage ;;
  *)           echo "Unknown option: $1"; usage; exit 1 ;;
esac
