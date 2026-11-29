"""Unified zero-shot evaluation suite across COCO 2017 val, HQSeg-44K, and GPU speed/MACs."""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from pycocotools import mask as mask_util
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
from tqdm import tqdm

from datasets_zip import COCOZipValDataset, HQSegZipDataset, decode_coco_ann_mask, index_hqseg_zip_splits
from metrics import InteractiveClicker, compute_boundary_iou, compute_iou
from models_wrapper import (
    EfficientViTSamWrapper,
    SAM3TeacherWrapper,
    benchmark_speed_and_complexity,
    channel_layer_norm_2d,
    preprocess_for_efficientvit_sam,
    recalibrate_encoder_bn_stats,
)


def maybe_recalibrate_stage1_ckpt(
    tag: str,
    model_type: str,
    ckpt_path: Path,
    data_dir: Path,
    repos_dir: str | Path,
) -> None:
    """
    Ensure Stage-1 feature-distilled checkpoint (`feat_kd_*`) uses exact stationary BatchNorm
    running stats on the final cosine-decayed Epoch 12 weights (`feat_kd_last.pt`), and save
    the calibrated weights back to `ckpt_path` (`feat_kd_best.pt`) for both evaluation and Stage 2.
    """
    if not tag.startswith("feat_kd_"):
        return
    ckpt_dir = ckpt_path.parent
    marker = ckpt_dir / ".bn_calibrated_done"
    if marker.exists() and ckpt_path.exists():
        return

    manifest_p = data_dir / "cache" / "manifest_50000.json"
    val_chunk_p = data_dir / "cache" / "sam3_ln_feats_chunk_049.pt"
    if not manifest_p.exists():
        return

    src_ckpt = ckpt_dir / "feat_kd_last.pt"
    if not src_ckpt.exists():
        src_ckpt = ckpt_path
    if not src_ckpt.exists():
        return

    print(f"=== [{tag}] Recalibrating stationary BatchNorm stats on {src_ckpt.name} ===")
    with open(manifest_p, "r") as f:
        manifest = json.load(f)

    wrapper = EfficientViTSamWrapper(model_type, src_ckpt, repos_dir=repos_dir, device="cuda")
    img_sz = wrapper.model.image_size[1]
    recalibrate_encoder_bn_stats(
        wrapper.model.image_encoder,
        manifest,
        train_indices=list(range(min(512, len(manifest) - 1000))),
        target_img_size=img_sz,
        num_images=512,
        batch_size=32,
        device="cuda",
    )

    # Measure true calibrated validation LN-MSE on held-out chunk 049
    if val_chunk_p.exists():
        from datasets_zip import LazyZipReader

        blob = torch.load(val_chunk_p, map_location="cpu", weights_only=False)
        ln_z_t = blob["ln_z_t_64"]
        fhw = blob["feat_hw_64"]
        indices = blob["indices"]
        readers: dict[str, LazyZipReader] = {}
        tot_mse, tot_n = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(indices), 32):
                loc_slice = list(range(s, min(len(indices), s + 32)))
                xs = []
                for loc in loc_slice:
                    rec = manifest[indices[loc]]
                    zp = rec["zip_path"]
                    if zp not in readers:
                        readers[zp] = LazyZipReader(zp)
                    xs.append(preprocess_for_efficientvit_sam(readers[zp].read_rgb(rec["img_member"]), img_sz)["tensor"])
                xt = torch.stack(xs).cuda(non_blocking=True)
                zs = channel_layer_norm_2d(wrapper.model.image_encoder(xt).float())
                zt = ln_z_t[loc_slice].cuda(non_blocking=True).float()
                for bi, loc in enumerate(loc_slice):
                    fh, fw = int(fhw[loc, 0].item()), int(fhw[loc, 1].item())
                    tot_mse += float(((zs[bi, :, :fh, :fw] - zt[bi, :, :fh, :fw]) ** 2).mean().item())
                    tot_n += 1
        cal_val = tot_mse / max(1, tot_n)
        print(f"=== [{tag}] Calibrated Held-Out Val LN-MSE: {cal_val:.5f} ===")
        hist_p = ckpt_dir / "feat_kd_history.json"
        if hist_p.exists():
            hist = json.loads(hist_p.read_text())
            if hist:
                hist[-1]["calibrated_val_loss"] = round(cal_val, 6)
                hist_p.write_text(json.dumps(hist, indent=2))

    tmp_p = str(ckpt_path) + ".cal.tmp"
    torch.save(wrapper.model.state_dict(), tmp_p)
    os.replace(tmp_p, ckpt_path)
    marker.write_text("ok\n")
    print(f"=== [{tag}] Saved BN-calibrated Stage 1 checkpoint to {ckpt_path} ===")


def evaluate_coco_vitdet_boxes(
    predictor: EfficientViTSamWrapper | SAM3TeacherWrapper,
    coco_ds: COCOZipValDataset,
    instances_json_path: str | Path,
) -> dict[str, float]:
    """Evaluate zero-shot COCO Mask AP conditioned on ViTDet bounding boxes (exact EfficientViT-SAM protocol)."""
    coco_results = []
    evaluated_img_ids = []
    amp_dtype = getattr(predictor, "amp_dtype", torch.bfloat16 if isinstance(predictor, SAM3TeacherWrapper) else torch.float16)

    with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype):
        for idx in tqdm(range(len(coco_ds)), desc="COCO ViTDet Box AP"):
            item = coco_ds[idx]
            dets = item["dets"]
            evaluated_img_ids.append(item["image_id"])
            if not dets:
                continue
            predictor.set_image(item["image"])
            if hasattr(predictor, "predict_boxes_batch"):
                xyxy_arr = np.array(
                    [[d["bbox"][0], d["bbox"][1], d["bbox"][0] + d["bbox"][2], d["bbox"][1] + d["bbox"][3]] for d in dets],
                    dtype=np.float32,
                )
                pred_masks, _ = predictor.predict_boxes_batch(xyxy_arr, multimask_output=True)
                for det, pred_mask in zip(dets, pred_masks):
                    rle = mask_util.encode(np.array(pred_mask[:, :, None], dtype=np.uint8, order="F"))[0]
                    rle["counts"] = rle["counts"].decode("utf-8")
                    coco_results.append(
                        {
                            "image_id": det["image_id"],
                            "category_id": det["category_id"],
                            "segmentation": rle,
                            "score": float(det["score"]),
                        }
                    )
            else:
                for det in dets:
                    x, y, w, h = det["bbox"]
                    xyxy = np.array([x, y, x + w, y + h], dtype=np.float32)
                    pred_mask, _ = predictor.predict_box(xyxy, multimask_output=True)
                    rle = mask_util.encode(np.array(pred_mask[:, :, None], dtype=np.uint8, order="F"))[0]
                    rle["counts"] = rle["counts"].decode("utf-8")
                    coco_results.append(
                        {
                            "image_id": det["image_id"],
                            "category_id": det["category_id"],
                            "segmentation": rle,
                            "score": float(det["score"]),
                        }
                    )

    coco_gt = COCO(str(instances_json_path))
    coco_dt = coco_gt.loadRes(coco_results)
    coco_eval = COCOeval(coco_gt, coco_dt, "segm")
    coco_eval.params.imgIds = evaluated_img_ids
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    s = coco_eval.stats
    return {
        "AP": round(float(s[0]) * 100.0, 2),
        "AP50": round(float(s[1]) * 100.0, 2),
        "AP75": round(float(s[2]) * 100.0, 2),
        "APS": round(float(s[3]) * 100.0, 2),
        "APM": round(float(s[4]) * 100.0, 2),
        "APL": round(float(s[5]) * 100.0, 2),
    }


def evaluate_coco_points_and_gtbox(
    predictor: EfficientViTSamWrapper | SAM3TeacherWrapper,
    coco_ds: COCOZipValDataset,
    max_clicks: int = 3,
    max_images: int | None = None,
) -> dict[str, Any]:
    """Evaluate COCO 2017 val GT-Box mIoU/BIoU and interactive 1-click & 3-click mIoU/BIoU."""
    n_imgs = min(len(coco_ds), max_images) if max_images is not None else len(coco_ds)
    amp_dtype = getattr(predictor, "amp_dtype", torch.bfloat16 if isinstance(predictor, SAM3TeacherWrapper) else torch.float16)

    records = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype):
        for idx in tqdm(range(n_imgs), desc="COCO Point & GT-Box"):
            item = coco_ds[idx]
            anns = item["anns"]
            if not anns:
                continue
            h, w = item["height"], item["width"]
            predictor.set_image(item["image"])

            for ann in anns:
                gt_mask = decode_coco_ann_mask(ann, h, w)
                if gt_mask is None or not np.any(gt_mask):
                    continue
                area = float(ann["area"])
                bx, by, bw, bh = ann["bbox"]
                xyxy = np.array([bx, by, bx + bw, by + bh], dtype=np.float32)

                box_pred, _ = predictor.predict_box(xyxy, multimask_output=True)
                box_iou = compute_iou(box_pred, gt_mask)
                box_biou = compute_boundary_iou(box_pred, gt_mask)

                clicker = InteractiveClicker(gt_mask)
                pred_m = None
                click_ious = {}
                click_bious = {}
                for k in range(1, max_clicks + 1):
                    coords, labels = clicker.make_next_click(pred_m)
                    pred_m, _ = predictor.predict_points(
                        coords, labels, multimask_output=(k == 1)
                    )
                    if k in (1, max_clicks):
                        click_ious[k] = compute_iou(pred_m, gt_mask)
                        click_bious[k] = compute_boundary_iou(pred_m, gt_mask)

                records.append(
                    {
                        "area": area,
                        "box_iou": box_iou,
                        "box_biou": box_biou,
                        "1click_iou": click_ious[1],
                        "1click_biou": click_bious[1],
                        f"{max_clicks}click_iou": click_ious[max_clicks],
                        f"{max_clicks}click_biou": click_bious[max_clicks],
                    }
                )

    def _agg(sub: list[dict[str, float]], key: str) -> float:
        return round(float(np.mean([r[key] for r in sub])), 2) if sub else float("nan")

    small = [r for r in records if r["area"] < 32**2]
    medium = [r for r in records if 32**2 <= r["area"] < 96**2]
    large = [r for r in records if r["area"] >= 96**2]

    return {
        "num_instances": len(records),
        "gt_box_mIoU": _agg(records, "box_iou"),
        "gt_box_BIoU": _agg(records, "box_biou"),
        "1click_mIoU": _agg(records, "1click_iou"),
        "1click_BIoU": _agg(records, "1click_biou"),
        "1click_mIoU_S": _agg(small, "1click_iou"),
        "1click_mIoU_M": _agg(medium, "1click_iou"),
        "1click_mIoU_L": _agg(large, "1click_iou"),
        f"{max_clicks}click_mIoU": _agg(records, f"{max_clicks}click_iou"),
        f"{max_clicks}click_BIoU": _agg(records, f"{max_clicks}click_biou"),
    }


def evaluate_hqseg_suite(
    predictor: EfficientViTSamWrapper | SAM3TeacherWrapper,
    splits: dict[str, list[tuple[str, str, str]]],
    eval_split_names: tuple[str, ...] = ("COIFT", "ThinObject5K-TE", "HRSOD-TE", "DIS-VD"),
) -> dict[str, Any]:
    """Evaluate mIoU and Boundary IoU (BIoU) across all 4 HQSeg-44K fine-grained test sets."""
    amp_dtype = getattr(predictor, "amp_dtype", torch.bfloat16 if isinstance(predictor, SAM3TeacherWrapper) else torch.float16)
    results: dict[str, Any] = {}

    for sp_name in eval_split_names:
        pairs = splits.get(sp_name, [])
        if not pairs:
            continue
        ds = HQSegZipDataset(pairs)
        box_ious, box_bious = [], []
        c1_ious, c1_bious = [], []
        c3_ious, c3_bious = [], []

        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype):
            for idx in tqdm(range(len(ds)), desc=f"HQSeg {sp_name}"):
                item = ds[idx]
                gt_mask = item["gt_mask"]
                bbox = item["bbox"]
                if bbox is None:
                    continue
                predictor.set_image(item["image"])

                b_pred, _ = predictor.predict_box(bbox, multimask_output=False)
                box_ious.append(compute_iou(b_pred, gt_mask))
                box_bious.append(compute_boundary_iou(b_pred, gt_mask))

                clicker = InteractiveClicker(gt_mask)
                pm = None
                for k in range(1, 4):
                    coords, labels = clicker.make_next_click(pm)
                    pm, _ = predictor.predict_points(coords, labels, multimask_output=(k == 1))
                    if k == 1:
                        c1_ious.append(compute_iou(pm, gt_mask))
                        c1_bious.append(compute_boundary_iou(pm, gt_mask))
                    elif k == 3:
                        c3_ious.append(compute_iou(pm, gt_mask))
                        c3_bious.append(compute_boundary_iou(pm, gt_mask))

        results[sp_name] = {
            "count": len(box_ious),
            "box_mIoU": round(float(np.mean(box_ious)), 2),
            "box_BIoU": round(float(np.mean(box_bious)), 2),
            "1click_mIoU": round(float(np.mean(c1_ious)), 2),
            "1click_BIoU": round(float(np.mean(c1_bious)), 2),
            "3click_mIoU": round(float(np.mean(c3_ious)), 2),
            "3click_BIoU": round(float(np.mean(c3_bious)), 2),
        }

    # Compute macro-average across available fine-grained benchmarks
    valid = [v for v in results.values() if isinstance(v, dict)]
    if valid:
        results["HQSeg_MacroAvg"] = {
            metric: round(float(np.mean([v[metric] for v in valid])), 2)
            for metric in ["box_mIoU", "box_BIoU", "1click_mIoU", "1click_BIoU", "3click_mIoU", "3click_BIoU"]
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified zero-shot evaluation suite")
    parser.add_argument("--tag", type=str, required=True, help="Experiment tag for saving JSON results")
    parser.add_argument(
        "--model_type",
        type=str,
        choices=["efficientvit-sam-l0", "efficientvit-sam-l1", "sam3"],
        required=True,
    )
    parser.add_argument("--ckpt", type=str, required=True, help="Checkpoint file path")
    parser.add_argument("--data_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3")
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--coco_max_images_box_ap", type=int, default=None)
    parser.add_argument("--coco_max_images_points", type=int, default=1000, help="Images for interactive multi-click COCO")
    parser.add_argument("--skip_coco_box_ap", action="store_true")
    parser.add_argument("--skip_speed", action="store_true")
    args = parser.parse_args()

    t_start = time.time()
    data_dir = Path(args.data_dir)
    ds_dir = data_dir / "datasets"

    if args.model_type == "sam3":
        predictor = SAM3TeacherWrapper(args.ckpt, repos_dir=args.repos_dir)
    else:
        maybe_recalibrate_stage1_ckpt(
            args.tag, args.model_type, Path(args.ckpt), data_dir, args.repos_dir
        )
        predictor = EfficientViTSamWrapper(args.model_type, args.ckpt, repos_dir=args.repos_dir)

    report: dict[str, Any] = {
        "tag": args.tag,
        "model_type": args.model_type,
        "checkpoint": args.ckpt,
    }

    if not args.skip_speed:
        print(f"=== [{args.tag}] Benchmarking GPU Speed & Complexity ===")
        report["efficiency"] = benchmark_speed_and_complexity(predictor)
        print("Efficiency:", report["efficiency"])

    coco_ds = COCOZipValDataset(
        val_zip_path=ds_dir / "val2017.zip",
        instances_json_path=ds_dir / "annotations" / "instances_val2017.json",
        vitdet_json_path=ds_dir / "coco_vitdet.json",
        max_images=args.coco_max_images_box_ap,
    )

    if not args.skip_coco_box_ap:
        print(f"=== [{args.tag}] Evaluating COCO 2017 val ViTDet Box AP ({len(coco_ds)} images) ===")
        report["coco_vitdet_box"] = evaluate_coco_vitdet_boxes(
            predictor, coco_ds, ds_dir / "annotations" / "instances_val2017.json"
        )
        print("COCO ViTDet Box AP:", report["coco_vitdet_box"])

    print(f"=== [{args.tag}] Evaluating COCO 2017 val Point & GT-Box (first {args.coco_max_images_points} images) ===")
    report["coco_interactive"] = evaluate_coco_points_and_gtbox(
        predictor, coco_ds, max_clicks=3, max_images=args.coco_max_images_points
    )
    print("COCO Interactive:", report["coco_interactive"])

    print(f"=== [{args.tag}] Evaluating HQSeg-44K Fine-Grained Suite ===")
    hq_splits = index_hqseg_zip_splits(
        ds_dir / "DIS5K.zip",
        ds_dir / "thin_object_detection.zip",
        None,
    )
    report["hqseg"] = evaluate_hqseg_suite(predictor, hq_splits)
    print("HQSeg MacroAvg:", report["hqseg"].get("HQSeg_MacroAvg"))

    report["elapsed_sec"] = round(time.time() - t_start, 1)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"=== Saved full evaluation report to {args.out_json} ===")


if __name__ == "__main__":
    main()
