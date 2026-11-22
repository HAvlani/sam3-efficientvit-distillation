#!/bin/bash
set -euo pipefail

ROOT=/home/harshila/tinyml_sam3
DATA=/home/harshila/orcd/pool/tinyml_sam3
PY="$ROOT/venv/bin/python"
EXCL="node4004,node4007,node4008,node5003,node5004,node5005,node5101,node5103,node5104,node5106,node5202,node5203,node5204,node5500-c1,node5501-c1,node5502-c1,node5600-c1,node5601-c1,node5602-c1,node5603,node5700-c1,node5701-c1,node5702-c1,node5800-c1,node5801-c1,node5802-c1,node5900-c1"
COMMON_FLAGS="--partition=mit_normal_gpu,mit_preemptable --requeue --gres=gpu:1 --cpus-per-task=4 --mem=32G --exclude=$EXCL"

# 1. L0 Train (<= 70m backfill) + Eval/Quant (<= 55m backfill)
J_L0_TR=$(sbatch --parsable $COMMON_FLAGS --time=01:10:00 --job-name=dereg_l0_tr \
  --output="$ROOT/logs/dereg_l0_tr_%j.out" --error="$ROOT/logs/dereg_l0_tr_%j.err" \
  --wrap="export PYTHONPATH=$ROOT/src; mkdir -p $DATA/checkpoints/dereg_kd_l0; $PY -u $ROOT/src/train_stage3_dereg.py --model_name efficientvit-sam-l0 --init_ckpt $DATA/checkpoints/mask_kd_l0/mask_kd_best.pt --sam3_ckpt $DATA/checkpoints/sam3.pt --sam1_anchor_ckpt $DATA/checkpoints/efficientvit_sam_l0.pt --sam1_anchor_model efficientvit-sam-l0 --manifest $DATA/cache/manifest_50000.json --repos_dir $ROOT/repos --out_dir $DATA/checkpoints/dereg_kd_l0 --train_offset 16000 --max_train_images 16000 --epochs 1 --batch_size 4 --lr_decoder 5e-5 --lr_backbone_mult 0.15 --encoder_freeze_steps 0 --lambda_feat_reg 0.25 --tau 2.0 --lambda_kd 0.15 --roi_weight 0.65 --save_every_steps 500 --val_every_steps 1000 --resume")

J_L0_EV=$(sbatch --parsable $COMMON_FLAGS --time=00:55:00 --dependency=afterok:$J_L0_TR --job-name=dereg_l0_ev \
  --output="$ROOT/logs/dereg_l0_ev_%j.out" --error="$ROOT/logs/dereg_l0_ev_%j.err" \
  --wrap="export PYTHONPATH=$ROOT/src; CK=$DATA/checkpoints/dereg_kd_l0/dereg_kd_best.pt; $PY -u $ROOT/src/compress_and_eval_tinyml.py --tag dereg_kd_l0 --model_type efficientvit-sam-l0 --ckpt \$CK --quant_mode none --data_dir $DATA --repos_dir $ROOT/repos --out_json $DATA/results/eval_dereg_kd_l0.json && $PY -u $ROOT/src/compress_and_eval_tinyml.py --tag quant_int8_l0 --model_type efficientvit-sam-l0 --ckpt \$CK --quant_mode int8 --save_packed_ckpt $DATA/checkpoints/compressed/quant_int8_l0.pt --data_dir $DATA --repos_dir $ROOT/repos --out_json $DATA/results/eval_quant_int8_l0.json && $PY -u $ROOT/src/compress_and_eval_tinyml.py --tag quant_w4a8_l0 --model_type efficientvit-sam-l0 --ckpt \$CK --quant_mode w4a8 --save_packed_ckpt $DATA/checkpoints/compressed/quant_w4a8_l0.pt --data_dir $DATA --repos_dir $ROOT/repos --out_json $DATA/results/eval_quant_w4a8_l0.json")

# 2. L1 Train (<= 70m backfill) + Eval/Quant (<= 45m backfill)
J_L1_TR=$(sbatch --parsable $COMMON_FLAGS --time=01:10:00 --job-name=dereg_l1_tr \
  --output="$ROOT/logs/dereg_l1_tr_%j.out" --error="$ROOT/logs/dereg_l1_tr_%j.err" \
  --wrap="export PYTHONPATH=$ROOT/src; mkdir -p $DATA/checkpoints/dereg_kd_l1; $PY -u $ROOT/src/train_stage3_dereg.py --model_name efficientvit-sam-l1 --init_ckpt $DATA/checkpoints/mask_kd_l1/mask_kd_best.pt --sam3_ckpt $DATA/checkpoints/sam3.pt --sam1_anchor_ckpt $DATA/checkpoints/efficientvit_sam_l1.pt --sam1_anchor_model efficientvit-sam-l1 --manifest $DATA/cache/manifest_50000.json --repos_dir $ROOT/repos --out_dir $DATA/checkpoints/dereg_kd_l1 --train_offset 16000 --max_train_images 16000 --epochs 1 --batch_size 4 --lr_decoder 4.5e-5 --lr_backbone_mult 0.1 --encoder_freeze_steps 0 --lambda_feat_reg 0.25 --tau 2.0 --lambda_kd 0.15 --roi_weight 0.65 --save_every_steps 500 --val_every_steps 1000 --resume")

J_L1_EV=$(sbatch --parsable $COMMON_FLAGS --time=00:45:00 --dependency=afterok:$J_L1_TR --job-name=dereg_l1_ev \
  --output="$ROOT/logs/dereg_l1_ev_%j.out" --error="$ROOT/logs/dereg_l1_ev_%j.err" \
  --wrap="export PYTHONPATH=$ROOT/src; CK=$DATA/checkpoints/dereg_kd_l1/dereg_kd_best.pt; $PY -u $ROOT/src/compress_and_eval_tinyml.py --tag dereg_kd_l1 --model_type efficientvit-sam-l1 --ckpt \$CK --quant_mode none --data_dir $DATA --repos_dir $ROOT/repos --out_json $DATA/results/eval_dereg_kd_l1.json && $PY -u $ROOT/src/compress_and_eval_tinyml.py --tag quant_int8_l1 --model_type efficientvit-sam-l1 --ckpt \$CK --quant_mode int8 --save_packed_ckpt $DATA/checkpoints/compressed/quant_int8_l1.pt --data_dir $DATA --repos_dir $ROOT/repos --out_json $DATA/results/eval_quant_int8_l1.json")

# 3. Tiny B0 Stage 1 (<= 30m backfill!) -> Stage 2/3 Train (<= 65m backfill!) -> Eval/Quant (<= 55m backfill!)
J_B0_S1=$(sbatch --parsable $COMMON_FLAGS --time=00:35:00 --job-name=tiny_b0_s1 \
  --output="$ROOT/logs/tiny_b0_s1_%j.out" --error="$ROOT/logs/tiny_b0_s1_%j.err" \
  --wrap="export PYTHONPATH=$ROOT/src; B0_CLS=$DATA/checkpoints/efficientvit_b0_r224.pt; [ -f \$B0_CLS ] || curl -sSL https://huggingface.co/han-cai/efficientvit/resolve/main/classification/b0-r224.pt -o \$B0_CLS || true; mkdir -p $DATA/checkpoints/feat_kd_b0; $PY -u $ROOT/src/train_tiny_feat_kd.py --model_name efficientvit-sam-b0 --cls_backbone_ckpt \$B0_CLS --decoder_donor_ckpt $DATA/checkpoints/mask_kd_l0/mask_kd_best.pt --manifest $DATA/cache/manifest_50000.json --cache_dir $DATA/cache --repos_dir $ROOT/repos --out_dir $DATA/checkpoints/feat_kd_b0 --epochs 10 --batch_size 48 --lr 4e-4 --resume")

J_B0_S2=$(sbatch --parsable $COMMON_FLAGS --time=01:10:00 --dependency=afterok:$J_B0_S1 --job-name=tiny_b0_s2 \
  --output="$ROOT/logs/tiny_b0_s2_%j.out" --error="$ROOT/logs/tiny_b0_s2_%j.err" \
  --wrap="export PYTHONPATH=$ROOT/src; mkdir -p $DATA/checkpoints/dereg_kd_b0; $PY -u $ROOT/src/train_stage3_dereg.py --model_name efficientvit-sam-b0 --init_ckpt $DATA/checkpoints/feat_kd_b0/feat_kd_best.pt --sam3_ckpt $DATA/checkpoints/sam3.pt --sam1_anchor_ckpt $DATA/checkpoints/efficientvit_sam_l0.pt --sam1_anchor_model efficientvit-sam-l0 --manifest $DATA/cache/manifest_50000.json --repos_dir $ROOT/repos --out_dir $DATA/checkpoints/dereg_kd_b0 --train_offset 0 --max_train_images 18000 --epochs 1 --batch_size 4 --lr_decoder 1.5e-4 --lr_backbone_mult 0.25 --encoder_freeze_steps 600 --lambda_feat_reg 0.4 --tau 2.0 --lambda_kd 0.15 --roi_weight 0.65 --save_every_steps 500 --val_every_steps 1000 --resume")

J_B0_EV=$(sbatch --parsable $COMMON_FLAGS --time=00:55:00 --dependency=afterok:$J_B0_S2 --job-name=tiny_b0_ev \
  --output="$ROOT/logs/tiny_b0_ev_%j.out" --error="$ROOT/logs/tiny_b0_ev_%j.err" \
  --wrap="export PYTHONPATH=$ROOT/src; CK=$DATA/checkpoints/dereg_kd_b0/dereg_kd_best.pt; $PY -u $ROOT/src/compress_and_eval_tinyml.py --tag dereg_kd_b0 --model_type efficientvit-sam-b0 --ckpt \$CK --quant_mode none --data_dir $DATA --repos_dir $ROOT/repos --out_json $DATA/results/eval_dereg_kd_b0.json && $PY -u $ROOT/src/compress_and_eval_tinyml.py --tag quant_int8_b0 --model_type efficientvit-sam-b0 --ckpt \$CK --quant_mode int8 --save_packed_ckpt $DATA/checkpoints/compressed/quant_int8_b0.pt --data_dir $DATA --repos_dir $ROOT/repos --out_json $DATA/results/eval_quant_int8_b0.json && $PY -u $ROOT/src/compress_and_eval_tinyml.py --tag quant_w4a8_b0 --model_type efficientvit-sam-b0 --ckpt \$CK --quant_mode w4a8 --save_packed_ckpt $DATA/checkpoints/compressed/quant_w4a8_b0.pt --data_dir $DATA --repos_dir $ROOT/repos --out_json $DATA/results/eval_quant_w4a8_b0.json")

echo "Submitted backfill chains: L0=($J_L0_TR -> $J_L0_EV), L1=($J_L1_TR -> $J_L1_EV), B0=($J_B0_S1 -> $J_B0_S2 -> $J_B0_EV)"
