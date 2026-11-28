"""Evaluate float or compressed (Conv+BN fused FP16, INT8 W8A8, W4A8) EfficientViT-SAM models
on the full COCO 2017 + HQSeg-44K zero-shot suite and export genuine bit-packed TinyML checkpoints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from datasets_zip import COCOZipValDataset, index_hqseg_zip_splits
from eval_suite import (
    evaluate_coco_points_and_gtbox,
    evaluate_coco_vitdet_boxes,
    evaluate_hqseg_suite,
)
from models_wrapper import EfficientViTSamWrapper, benchmark_speed_and_complexity
from tinyml_models import quantize_sam_model, register_tiny_sam_models


def main() -> None:
    parser = argparse.ArgumentParser(description="TinyML Compression & Zero-Shot Evaluation")
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--model_type", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--quant_mode", type=str, default="none", choices=["none", "fp16_fused", "int8", "w4a8"])
    parser.add_argument("--save_packed_ckpt", type=str, default="", help="Optional path to save bit-packed checkpoint")
    parser.add_argument("--data_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3")
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    t0 = time.time()
    register_tiny_sam_models(args.repos_dir)
    from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor

    data_dir = Path(args.data_dir)
    wrapper = EfficientViTSamWrapper(args.model_type, args.ckpt, repos_dir=args.repos_dir)

    packed_size_mb = round(Path(args.ckpt).stat().st_size / (1024.0 * 1024.0), 2)
    n_fused_bn = 0

    if args.quant_mode != "none":
        qmodel, packed_payload = quantize_sam_model(
            wrapper.model, mode=args.quant_mode, group_size=64, quant_activations=(args.quant_mode in ("int8", "w4a8"))
        )
        qmodel = qmodel.cuda().eval()
        wrapper.model = qmodel
        wrapper.predictor = EfficientViTSamPredictor(qmodel)
        n_fused_bn = int(packed_payload.get("n_fused_bn", 0))
        if args.save_packed_ckpt:
            sp = Path(args.save_packed_ckpt)
            sp.parent.mkdir(parents=True, exist_ok=True)
            torch.save(packed_payload, sp)
            packed_size_mb = round(sp.stat().st_size / (1024.0 * 1024.0), 2)
            print(f"[{args.tag}] Saved bit-packed `{args.quant_mode}` checkpoint ({packed_size_mb:.2f} MB, {n_fused_bn} BNs fused) -> {sp}")

    print(f"=== [{args.tag}] Benchmarking GPU Speed & Complexity (mode={args.quant_mode}) ===")
    eff = benchmark_speed_and_complexity(wrapper)
    eff["quant_mode"] = args.quant_mode
    eff["checkpoint_size_MB"] = packed_size_mb
    eff["fused_bn_layers"] = n_fused_bn
    print("Efficiency:", eff)

    coco_ds = COCOZipValDataset(
        val_zip_path=data_dir / "datasets" / "val2017.zip",
        instances_json_path=data_dir / "datasets" / "annotations" / "instances_val2017.json",
        vitdet_json_path=data_dir / "datasets" / "coco_vitdet.json",
    )
    print(f"=== [{args.tag}] Evaluating COCO 2017 val ViTDet Box AP (5000 images) ===")
    coco_box_ap = evaluate_coco_vitdet_boxes(
        wrapper, coco_ds, data_dir / "datasets" / "annotations" / "instances_val2017.json"
    )
    print("COCO ViTDet Box AP:", coco_box_ap)

    print(f"=== [{args.tag}] Evaluating COCO 2017 val Point & GT-Box (first 1000 images) ===")
    coco_pts = evaluate_coco_points_and_gtbox(wrapper, coco_ds, max_clicks=3, max_images=1000)
    print("COCO Interactive:", coco_pts)

    print(f"=== [{args.tag}] Evaluating HQSeg-44K Fine-Grained Suite ===")
    splits = index_hqseg_zip_splits(
        data_dir / "datasets" / "DIS5K.zip",
        data_dir / "datasets" / "thin_object_detection.zip",
        None,
    )
    hq_res = evaluate_hqseg_suite(wrapper, splits)
    print("HQSeg MacroAvg:", hq_res.get("HQSeg_MacroAvg"))

    report = {
        "tag": args.tag,
        "model_type": args.model_type,
        "checkpoint": args.save_packed_ckpt or args.ckpt,
        "quant_mode": args.quant_mode,
        "efficiency": eff,
        "coco_vitdet_box": coco_box_ap,
        "coco_interactive": coco_pts,
        "hqseg": hq_res,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"=== Saved evaluation report to {out_p} ===")


if __name__ == "__main__":
    main()
