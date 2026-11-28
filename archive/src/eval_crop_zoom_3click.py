"""Selective Crop-and-Zoom evaluation on dereg_kd_l0_3click across all 5,000 COCO Val ViTDet images
at side_thresh = {32, 48, 64} px (pad 2.5x), plus exact GPU per-crop latency measurement.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from pycocotools import mask as mask_util
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
from tqdm import tqdm

from datasets_zip import COCOZipValDataset
from models_wrapper import EfficientViTSamWrapper, ensure_repo_paths


def main() -> None:
    data_dir = Path("/home/harshila/orcd/pool/tinyml_sam3")
    repos_dir = "/home/harshila/tinyml_sam3/repos"
    ensure_repo_paths(repos_dir)
    device = "cuda"

    ckpt = data_dir / "checkpoints" / "dereg_kd_l0_3click" / "dereg_kd_best.pt"
    predictor = EfficientViTSamWrapper("efficientvit-sam-l0", ckpt, repos_dir, device)
    ds_dir = data_dir / "datasets"
    coco_ds = COCOZipValDataset(
        val_zip_path=ds_dir / "val2017.zip",
        instances_json_path=ds_dir / "annotations" / "instances_val2017.json",
        vitdet_json_path=ds_dir / "coco_vitdet.json",
    )

    # Measure exact pure-GPU cost of 1 image encode + 1 box decode
    dummy_img = np.random.randint(0, 255, size=(512, 512, 3), dtype=np.uint8)
    dummy_box = np.array([150.0, 150.0, 350.0, 350.0], dtype=np.float32)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(15):
            predictor.set_image(dummy_img)
            predictor.predict_box(dummy_box, multimask_output=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(80):
            predictor.set_image(dummy_img)
            predictor.predict_box(dummy_box, multimask_output=True)
        torch.cuda.synchronize()
        ms_per_zoom_crop = 1000.0 * (time.perf_counter() - t0) / 80.0

    results: dict[str, Any] = {
        "checkpoint": str(ckpt),
        "gpu_ms_per_zoom_crop": round(ms_per_zoom_crop, 2),
        "configs": {},
    }

    for cfg_name, side_thresh, pad_mult in [
        ("zoom_max32_pad2.5", 32.0, 2.5),
        ("zoom_max48_pad2.5", 48.0, 2.5),
        ("zoom_max64_pad2.5", 64.0, 2.5),
    ]:
        coco_results = []
        eval_ids = []
        n_total_boxes, n_zoomed = 0, 0
        t0 = time.perf_counter()

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            for idx in tqdm(range(len(coco_ds)), desc=cfg_name):
                item = coco_ds[idx]
                dets = item["dets"]
                eval_ids.append(item["image_id"])
                if not dets:
                    continue
                img = item["image"]
                H, W = img.shape[:2]

                normal_dets, small_dets = [], []
                for d in dets:
                    n_total_boxes += 1
                    _, _, bw, bh = d["bbox"]
                    if max(bw, bh) < side_thresh and min(H, W) >= 160:
                        small_dets.append(d)
                    else:
                        normal_dets.append(d)

                if normal_dets:
                    predictor.set_image(img)
                    for det in normal_dets:
                        x, y, w, h = det["bbox"]
                        m, _ = predictor.predict_box(np.array([x, y, x + w, y + h], dtype=np.float32), multimask_output=True)
                        rle = mask_util.encode(np.array(m[:, :, None], dtype=np.uint8, order="F"))[0]
                        rle["counts"] = rle["counts"].decode("utf-8")
                        coco_results.append({
                            "image_id": det["image_id"], "category_id": det["category_id"],
                            "segmentation": rle, "score": float(det["score"]),
                        })

                for det in small_dets:
                    n_zoomed += 1
                    x, y, w, h = det["bbox"]
                    cx, cy = x + 0.5 * w, y + 0.5 * h
                    half = max(0.5 * max(w, h) * pad_mult, 64.0)
                    x0 = max(0, int(round(cx - half)))
                    y0 = max(0, int(round(cy - half)))
                    x1 = min(W, int(round(cx + half)))
                    y1 = min(H, int(round(cy + half)))
                    crop = img[y0:y1, x0:x1]
                    predictor.set_image(crop)
                    m_crop, _ = predictor.predict_box(
                        np.array([x - x0, y - y0, x + w - x0, y + h - y0], dtype=np.float32),
                        multimask_output=True,
                    )
                    m_full = np.zeros((H, W), dtype=np.uint8)
                    m_full[y0:y1, x0:x1] = m_crop.astype(np.uint8)
                    rle = mask_util.encode(np.array(m_full[:, :, None], dtype=np.uint8, order="F"))[0]
                    rle["counts"] = rle["counts"].decode("utf-8")
                    coco_results.append({
                        "image_id": det["image_id"], "category_id": det["category_id"],
                        "segmentation": rle, "score": float(det["score"]),
                    })

        dt = time.perf_counter() - t0
        coco_gt = COCO(str(ds_dir / "annotations" / "instances_val2017.json"))
        coco_dt = coco_gt.loadRes(coco_results)
        ev = COCOeval(coco_gt, coco_dt, "segm")
        ev.params.imgIds = eval_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        s = ev.stats
        row = {
            "AP": round(float(s[0]) * 100, 2),
            "AP50": round(float(s[1]) * 100, 2),
            "AP75": round(float(s[2]) * 100, 2),
            "APS": round(float(s[3]) * 100, 2),
            "APM": round(float(s[4]) * 100, 2),
            "APL": round(float(s[5]) * 100, 2),
            "zoomed_boxes_pct": round(100.0 * n_zoomed / max(1, n_total_boxes), 1),
            "avg_zooms_per_img": round(n_zoomed / max(1, len(eval_ids)), 2),
            "wall_sec": round(dt, 1),
        }
        results["configs"][cfg_name] = row
        print(f"==> [{cfg_name}] {row}")

    out_p = data_dir / "results" / "eval_crop_zoom_l0_3click.json"
    out_p.write_text(json.dumps(results, indent=2))
    print("Saved results to", out_p)


if __name__ == "__main__":
    main()
