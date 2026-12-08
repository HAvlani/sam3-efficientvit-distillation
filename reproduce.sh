#!/usr/bin/env bash
# Reproduction entrypoint for EfficientViT-SAM3:
#   ./reproduce.sh --self-test | --demo | --eval | --train | --all
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
PYTHON_BIN="${PYTHON_BIN:-$([[ -x "$ROOT_DIR/.venv/bin/python" ]] && echo "$ROOT_DIR/.venv/bin/python" || echo python3)}"
SITE_PKGS="$([[ -d "$ROOT_DIR/.venv/lib" ]] && find "$ROOT_DIR/.venv/lib" -maxdepth 2 -name site-packages | head -n 1 || true)"
export PYTHONPATH="${SITE_PKGS:+${SITE_PKGS}:}${ROOT_DIR}/src:${PYTHONPATH:-}"

CKPT="${CKPT:-checkpoints/efficientvit_sam3_136m.pt}"
DATA_DIR="${DATA_DIR:-data}"
OUT_DIR="${OUT_DIR:-results}"
PORT="${PORT:-7860}"
STEPS="${STEPS:-3000}"

run_self_test() { echo "=== [1/2] Running 5-mode demo self-test ($CKPT) ==="; "$PYTHON_BIN" demo.py --ckpt "$CKPT" --self-test; }
run_demo()      { echo "=== Launching live demo on http://127.0.0.1:${PORT} ==="; "$PYTHON_BIN" demo.py --ckpt "$CKPT" --port "$PORT"; }
run_eval() {
  echo "=== [2/2] Running core evaluation (COCO Interactive, HQSeg-44K, COCO Concept, latency) ($CKPT) ==="
  mkdir -p "$OUT_DIR"
  "$PYTHON_BIN" src/eval.py --mode full --ckpt "$CKPT" --data_dir "$DATA_DIR" \
    --out_json "$OUT_DIR/eval_core_reproduced.json"
}
run_train() {
  echo "=== Running 3-stage label-free distillation (+ WiSE-FT merge, steps=$STEPS) ==="
  mkdir -p checkpoints
  "$PYTHON_BIN" src/train.py --phase text_align --img_size 1024 --neck_variant dual --steps "$STEPS" --vocab_file data/zero_label_vocab_broad.txt --out_ckpt checkpoints/repro_stage1_text.pt
  "$PYTHON_BIN" src/train.py --phase pyramid --img_size 1024 --neck_variant dual --steps "$STEPS" --init_ckpt checkpoints/repro_stage1_text.pt --data_dir "$DATA_DIR" --out_ckpt checkpoints/repro_stage1_pyramid.pt
  "$PYTHON_BIN" src/train.py --phase grounding --img_size 1024 --neck_variant dual --steps "$STEPS" --init_ckpt checkpoints/repro_stage1_pyramid.pt --vocab_file data/zero_label_vocab_broad.txt --aux_dec_weight 0.4 --data_dir "$DATA_DIR" --out_ckpt checkpoints/repro_stage2_conv.pt
  "$PYTHON_BIN" src/train.py --phase grounding --img_size 1024 --neck_variant dual_global --freeze_trunk --steps "$STEPS" --warmstart_student_ckpt checkpoints/repro_stage2_conv.pt --vocab_file data/zero_label_vocab_broad.txt --aux_dec_weight 0.4 --data_dir "$DATA_DIR" --out_ckpt checkpoints/repro_stage2_global.pt
  "$PYTHON_BIN" src/train.py --phase wiseft --wiseft_a checkpoints/repro_stage2_conv.pt --wiseft_b checkpoints/repro_stage2_global.pt --alpha 0.50 --out_ckpt checkpoints/repro_stage2_wiseft.pt
  "$PYTHON_BIN" src/train.py --phase interactive --img_size 1024 --steps "$STEPS" --init_ckpt checkpoints/repro_stage2_wiseft.pt --num_rollout_clicks 4 --data_dir "$DATA_DIR" --out_ckpt checkpoints/repro_stage3_final.pt
}

case "${1:-}" in
  --self-test) run_self_test ;;
  --demo)      run_demo ;;
  --eval)      run_eval ;;
  --train)     run_train ;;
  --all)       run_self_test; run_eval ;;
  *)           sed -n '2,3p' "$0" | sed 's/^# \{0,1\}//'; [[ "${1:-}" == "-h" || "${1:-}" == "--help" || $# -eq 0 ]] || exit 1 ;;
esac
