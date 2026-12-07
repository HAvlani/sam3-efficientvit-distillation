#!/usr/bin/env bash
# Reproduction entrypoint for EfficientViT-SAM3:
#   ./reproduce.sh --self-test | --demo | --showcase | --eval | --train | --all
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

run_self_test() { echo "=== [1/3] Running 5-mode demo self-test ($CKPT) ==="; "$PYTHON_BIN" demo.py --ckpt "$CKPT" --self-test; }
run_showcase()  { echo "=== [2/3] Generating 2x3 comparative showcase ==="; "$PYTHON_BIN" demo.py --ckpt "$CKPT" --showcase --out docs/figs/fig_demo_showcase.png; }
run_demo()      { echo "=== Launching live demo on http://127.0.0.1:${PORT} ==="; "$PYTHON_BIN" demo.py --ckpt "$CKPT" --port "$PORT"; }
run_eval() {
  echo "=== [3/3] Running full evaluation ($CKPT) ==="
  mkdir -p "$OUT_DIR"
  "$PYTHON_BIN" src/eval.py --mode full --ckpt "$CKPT" --data_dir "$DATA_DIR" \
    --out_json "$OUT_DIR/eval_full_reproduced.json" --saco_out_json "$OUT_DIR/eval_saco_reproduced.json"
}
run_train() {
  echo "=== Running 3-stage label-free distillation ==="
  mkdir -p checkpoints
  "$PYTHON_BIN" src/train.py --phase pyramid --img_size 1024 --neck_variant dual --data_dir "$DATA_DIR" --out_ckpt checkpoints/repro_stage1_pyramid.pt
  "$PYTHON_BIN" src/train.py --phase grounding --img_size 1024 --neck_variant dual_global --warmstart_student_ckpt checkpoints/repro_stage1_pyramid.pt --vocab_file data/zero_label_vocab_broad.txt --aux_dec_weight 0.4 --data_dir "$DATA_DIR" --out_ckpt checkpoints/repro_stage2_grounding.pt
  "$PYTHON_BIN" src/train.py --phase interactive --img_size 1024 --init_ckpt checkpoints/repro_stage2_grounding.pt --num_rollout_clicks 4 --data_dir "$DATA_DIR" --out_ckpt checkpoints/repro_stage3_final.pt
}

case "${1:-}" in
  --self-test) run_self_test ;;
  --showcase)  run_showcase ;;
  --demo)      run_demo ;;
  --eval)      run_eval ;;
  --train)     run_train ;;
  --all)       run_self_test; run_showcase; run_eval ;;
  *)           sed -n '2,3p' "$0" | sed 's/^# \{0,1\}//'; [[ "${1:-}" == "-h" || "${1:-}" == "--help" || $# -eq 0 ]] || exit 1 ;;
esac
