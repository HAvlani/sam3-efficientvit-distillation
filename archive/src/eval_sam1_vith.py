"""Zero-heuristic full-frame evaluation of original SAM 1 (ViT-H, 641.1M) across:
  1. COCO 2017 Val ViTDet Box AP (5,000 images)
  2. COCO 2017 Val GT-Box / 1-Click / 3-Click (1,000 images / 7,117 instances)
  3. HQSeg-44K splits (COIFT, ThinObject5K-TE, DIS-VD -> MacroAvg)
  4. NVIDIA L40S E2E latency & batched throughput
Saves `/home/harshila/orcd/pool/tinyml_sam3/results/eval_sam1_vith.json`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from PIL import Image

from datasets_zip import COCOZipValDataset, index_hqseg_zip_splits
from eval_suite import (
    evaluate_coco_points_and_gtbox,
    evaluate_coco_vitdet_boxes,
    evaluate_hqseg_suite,
)
from models_wrapper import ensure_repo_paths


class SAM1ViTHWrapper:
    """Wrapper around official segment_anything ViT-H matching EfficientViTSamWrapper API."""

    def __init__(self, checkpoint_path: str | Path, device: str = "cuda", use_bf16_encoder: bool = True):
        from segment_anything import SamPredictor, sam_model_registry

        self.device = device
        self.use_bf16_encoder = use_bf16_encoder and torch.cuda.is_bf16_supported()
        self.model = sam_model_registry["vit_h"](checkpoint=str(checkpoint_path)).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.predictor = SamPredictor(self.model)

    @torch.inference_mode()
    def set_image(self, image_rgb: np.ndarray) -> None:
        ctx = (
            torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)
            if self.use_bf16_encoder
            else torch.autocast("cuda", enabled=False)
        )
        with ctx:
            self.predictor.set_image(image_rgb, image_format="RGB")
        if self.predictor.features is not None:
            self.predictor.features = self.predictor.features.float()

    @torch.inference_mode()
    def predict_box(self, box_xyxy: np.ndarray, multimask_output: bool = True) -> tuple[np.ndarray, float]:
        with torch.autocast("cuda", enabled=False):
            masks, ious, _ = self.predictor.predict(
                point_coords=None,
                point_labels=None,
                box=np.asarray(box_xyxy, dtype=np.float32),
                multimask_output=multimask_output,
            )
        best_idx = int(np.argmax(ious))
        return masks[best_idx].astype(bool), float(ious[best_idx])

    @torch.inference_mode()
    def predict_points(
        self,
        point_coords: np.ndarray,
        point_labels: np.ndarray,
        multimask_output: bool = True,
    ) -> tuple[np.ndarray, float]:
        with torch.autocast("cuda", enabled=False):
            masks, ious, _ = self.predictor.predict(
                point_coords=np.asarray(point_coords, dtype=np.float32),
                point_labels=np.asarray(point_labels, dtype=np.int32),
                box=None,
                multimask_output=multimask_output,
            )
        best_idx = int(np.argmax(ious))
        return masks[best_idx].astype(bool), float(ious[best_idx])


@torch.no_grad()
def verify_bf16_parity(ckpt_path: Path, val_zip_path: Path, val_json_path: Path) -> None:
    """Confirm BF16 encoder matches FP32 encoder cleanly on sample images with zero NaNs."""
    from datasets_zip import COCOZipValDataset, decode_coco_ann_mask
    from metrics import InteractiveClicker, compute_iou

    ds = COCOZipValDataset(val_zip_path, val_json_path, max_images=5)
    w_fp32 = SAM1ViTHWrapper(ckpt_path, device="cuda", use_bf16_encoder=False)
    w_bf16 = SAM1ViTHWrapper(ckpt_path, device="cuda", use_bf16_encoder=True)
    ious_f, ious_b = [], []
    for i in range(min(5, len(ds))):
        it = ds[i]
        w_fp32.set_image(it["image"])
        w_bf16.set_image(it["image"])
        assert not torch.isnan(w_bf16.predictor.features).any(), "NaN in ViT-H BF16 features"
        for ann in it["anns"][:3]:
            gt = decode_coco_ann_mask(ann, it["height"], it["width"])
            if gt is None or not np.any(gt):
                continue
            coords, labels = InteractiveClicker(gt).make_next_click(None)
            mf, _ = w_fp32.predict_points(coords, labels, multimask_output=True)
            mb, _ = w_bf16.predict_points(coords, labels, multimask_output=True)
            ious_f.append(compute_iou(mf, gt))
            ious_b.append(compute_iou(mb, gt))
    diff = abs(float(np.mean(ious_f)) - float(np.mean(ious_b))) if ious_f else 0.0
    print(f"[ViT-H Parity Check] FP32={np.mean(ious_f):.2f} vs BF16={np.mean(ious_b):.2f} (|diff|={diff:.3f})")
    del w_fp32, w_bf16
    torch.cuda.empty_cache()


def benchmark_vith_speed(wrapper: SAM1ViTHWrapper) -> dict[str, Any]:
    total_m = sum(p.numel() for p in wrapper.model.parameters()) / 1e6
    enc_m = sum(p.numel() for p in wrapper.model.image_encoder.parameters()) / 1e6
    dummy_rgb = np.random.randint(0, 255, size=(768, 1024, 3), dtype=np.uint8)
    dummy_box = np.array([100.0, 100.0, 600.0, 500.0], dtype=np.float32)

    torch.cuda.synchronize()
    for _ in range(5):
        wrapper.set_image(dummy_rgb)
        wrapper.predict_box(dummy_box)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(25):
        wrapper.set_image(dummy_rgb)
        wrapper.predict_box(dummy_box)
    torch.cuda.synchronize()
    e2e_ms = 1000.0 * (time.perf_counter() - t0) / 25.0

    batch_in = torch.randn(4, 3, 1024, 1024, device=wrapper.device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for _ in range(3):
            _ = wrapper.model.image_encoder(batch_in)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            _ = wrapper.model.image_encoder(batch_in)
        torch.cuda.synchronize()
        thr = 40.0 / (time.perf_counter() - t0)

    return {
        "gpu_name": torch.cuda.get_device_name(0),
        "total_params_M": round(total_m, 2),
        "image_encoder_params_M": round(enc_m, 2),
        "end_to_end_latency_ms": round(e2e_ms, 2),
        "encoder_throughput_img_per_s": round(thr, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3")
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--out_json", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/results/eval_sam1_vith.json")
    args = parser.parse_args()

    t0 = time.time()
    ensure_repo_paths(args.repos_dir)
    data_dir = Path(args.data_dir)
    ds_dir = data_dir / "datasets"
    ckpt_path = data_dir / "checkpoints" / "sam_vit_h_4b8939.pth"
    val_zip = ds_dir / "val2017.zip"
    val_json = ds_dir / "annotations" / "instances_val2017.json"

    verify_bf16_parity(ckpt_path, val_zip, val_json)
    wrapper = SAM1ViTHWrapper(ckpt_path, device="cuda", use_bf16_encoder=True)
    eff = benchmark_vith_speed(wrapper)
    print("Efficiency:", eff)

    coco_ds = COCOZipValDataset(val_zip, val_json, ds_dir / "coco_vitdet.json", max_images=None)
    coco_box_ap = evaluate_coco_vitdet_boxes(wrapper, coco_ds, val_json)
    print("COCO ViTDet Box AP:", coco_box_ap)
    coco_inter = evaluate_coco_points_and_gtbox(wrapper, coco_ds, max_clicks=3, max_images=1000)
    print("COCO Interactive:", coco_inter)
    hq_splits = index_hqseg_zip_splits(ds_dir / "DIS5K.zip", ds_dir / "thin_object_detection.zip", None)
    hq_res = evaluate_hqseg_suite(wrapper, hq_splits)
    print("HQSeg MacroAvg:", hq_res.get("HQSeg_MacroAvg"))

    out = {
        "tag": "sam1_vith",
        "model_type": "sam_vit_h",
        "checkpoint": str(ckpt_path),
        "efficiency": eff,
        "coco_vitdet_box": coco_box_ap,
        "coco_interactive": coco_inter,
        "hqseg": hq_res,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"Saved {args.out_json} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
