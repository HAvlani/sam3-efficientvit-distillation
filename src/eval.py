"""Evaluation suite for EfficientViT-SAM3 across interactive, open-vocabulary, and latency benchmarks."""
from __future__ import annotations

import argparse
import json
import random
import time
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from model import AUTO_DATA_DIR, AUTO_REPOS_DIR, LazyZipReader, SAM3StudentPredictor

Image.MAX_IMAGE_PIXELS = None


def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    u = float(np.logical_or(pred, gt).sum())
    return float(np.logical_and(pred, gt).sum()) / u if u > 0.0 else 0.0


def boundary_iou(pred: np.ndarray, gt: np.ndarray, ratio: float = 0.02) -> float:
    d = max(1, int(round(ratio * np.hypot(*gt.shape))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
    bnd = lambda m: (m.astype(np.uint8) - cv2.erode(m.astype(np.uint8), k)) > 0
    return mask_iou(bnd(pred), bnd(gt))


def next_error_click(gt: np.ndarray, pred: np.ndarray | None) -> tuple[list[float], int]:
    h, w = gt.shape
    fn, fp = (gt, np.zeros_like(gt)) if pred is None else (gt & (~pred), (~gt) & pred)
    def _peak(reg):
        if not reg.any():
            return 0.0, w * 0.5, h * 0.5
        dt = cv2.distanceTransform(np.pad(reg.astype(np.uint8), 1), cv2.DIST_L2, 0)[1 : h + 1, 1 : w + 1]
        y, x = divmod(int(np.argmax(dt)), w)
        return float(dt[y, x]), float(x), float(y)
    d_fn, fx, fy = _peak(fn)
    d_fp, bx, by = _peak(fp)
    return ([fx, fy], 1) if (d_fn >= d_fp and d_fn > 0.0) else ([bx, by], 0)


def _sync(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def eval_interactive_items(pred_api: SAM3StudentPredictor, items: list[tuple[np.ndarray, list[np.ndarray]]], compute_biou: bool = False) -> dict[str, float]:
    m1, m1_o3, m2, m3, mbox, b3, bbox = [], [], [], [], [], [], []
    for rgb, gt_masks in items:
        pred_api.set_image(rgb)
        for gt in gt_masks:
            if gt.sum() < 4:
                continue
            pts, lbls, cur, lr = [], [], None, None
            for step in range(3):
                pt, lb = next_error_click(gt, cur)
                pts.append(pt)
                lbls.append(lb)
                if step == 0:
                    all_m, _, best, lr = pred_api.predict_points(np.array(pts, np.float32), np.array(lbls, np.int64), multimask_output=True, return_all_masks=True)
                    cur = all_m[best]
                    m1.append(mask_iou(cur, gt))
                    m1_o3.append(max(mask_iou(all_m[k], gt) for k in range(len(all_m))))
                else:
                    cur, _, lr = pred_api.predict_points(np.array(pts, np.float32), np.array(lbls, np.int64), mask_input=lr, multimask_output=False)
                    (m2 if step == 1 else m3).append(mask_iou(cur, gt))
                    if step == 2 and compute_biou:
                        b3.append(boundary_iou(cur, gt))
            ys, xs = np.nonzero(gt)
            bm, _ = pred_api.predict_box(np.array([xs.min(), ys.min(), xs.max() + 1.0, ys.max() + 1.0], np.float32))
            mbox.append(mask_iou(bm, gt))
            if compute_biou:
                bbox.append(boundary_iou(bm, gt))
    out = {"n_instances": len(m1), **{k: round(100.0 * float(np.mean(v)), 2) if v else 0.0 for k, v in (("1c_miou", m1), ("1c_oracle3", m1_o3), ("2c_miou", m2), ("3c_miou", m3), ("box_miou", mbox))}}
    if compute_biou and b3:
        out.update({"3c_biou": round(100.0 * float(np.mean(b3)), 2), "box_biou": round(100.0 * float(np.mean(bbox)), 2)})
    return out


def load_coco_interactive_items(data_dir: Path, max_imgs: int = 1000, seed: int = 42) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    ann, zp = data_dir / "annotations" / "instances_val2017.json", data_dir / "val2017.zip"
    if not ann.exists() or not zp.exists():
        return []
    coco, reader = COCO(str(ann)), LazyZipReader(zp)
    img_ids = sorted(coco.getImgIds())
    random.Random(seed).shuffle(img_ids)
    items = []
    for iid in img_ids[:max_imgs]:
        anns = [a for a in coco.loadAnns(coco.getAnnIds(imgIds=iid)) if not a.get("iscrowd", 0)]
        if anns:
            items.append((reader.read_rgb(f"val2017/{coco.loadImgs(iid)[0]['file_name']}"), [coco.annToMask(a).astype(bool) for a in anns]))
    return items


def load_hqseg_items(data_dir: Path) -> dict[str, list[tuple[np.ndarray, list[np.ndarray]]]]:
    splits = {}
    for name, zname in (("COIFT", "coift.zip"), ("ThinObject5K", "thin_object_detection.zip"), ("DIS-VD", "DIS5K.zip")):
        zp = data_dir / zname
        if not zp.exists():
            continue
        reader = LazyZipReader(zp)
        names = sorted(reader.namelist())
        mask_map = {Path(n).stem: n for n in names if n.lower().endswith(".png")}
        cur = [(reader.read_rgb(im), [reader.read_mask(mask_map[Path(im).stem])]) for im in names if im.lower().endswith((".jpg", ".jpeg")) and ("te" in im.lower() or "vd" in im.lower() or "coift" in zname) and Path(im).stem in mask_map]
        if cur:
            splits[name] = cur
    return splits


def eval_coco_concept(pred_api: SAM3StudentPredictor, data_dir: Path, max_imgs: int = 500, threshold: float = 0.40) -> dict[str, float]:
    ann, zp = data_dir / "annotations" / "instances_val2017.json", data_dir / "val2017.zip"
    if not ann.exists() or not zp.exists():
        return {}
    coco, reader = COCO(str(ann)), LazyZipReader(zp)
    cats = coco.loadCats(coco.getCatIds())
    cat_names, cat_ids = [c["name"] for c in cats], [c["id"] for c in cats]
    img_ids = sorted(coco.getImgIds())
    random.Random(42).shuffle(img_ids)
    eval_ids, det_res, seg_res = img_ids[:max_imgs], [], []
    for iid in eval_ids:
        pred_api.set_image(reader.read_rgb(f"val2017/{coco.loadImgs(iid)[0]['file_name']}"))
        outs = pred_api.predict_text(cat_names, threshold=threshold)
        for cname, cid in zip(cat_names, cat_ids):
            r = outs[cname]
            for (x1, y1, x2, y2), m_bin, sc in zip(r["boxes"], r["masks"], r["scores"]):
                det_res.append({"image_id": iid, "category_id": cid, "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], "score": float(sc)})
                rle = mask_utils.encode(np.asfortranarray(m_bin.astype(np.uint8)))
                rle["counts"] = rle["counts"].decode("ascii")
                seg_res.append({"image_id": iid, "category_id": cid, "segmentation": rle, "score": float(sc)})
    metrics: dict[str, float] = {}
    for kind, res in (("det", det_res), ("seg", seg_res)):
        if not res:
            metrics[f"{kind}_ap"] = 0.0
            continue
        ev = COCOeval(coco, coco.loadRes(res), "bbox" if kind == "det" else "segm")
        ev.params.imgIds = eval_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        metrics[f"{kind}_ap"] = round(100.0 * float(ev.stats[0]), 2)
    return metrics


def bench_latency(pred_api: SAM3StudentPredictor, n_warm: int = 10, n_run: int = 30) -> dict[str, float]:
    rgb, pt, lb = np.zeros((480, 640, 3), np.uint8), np.array([[320.0, 240.0]], np.float32), np.array([1], np.int64)
    def _time(fn) -> float:
        for _ in range(n_warm):
            fn()
        _sync(pred_api.device)
        t0 = time.perf_counter()
        for _ in range(n_run):
            fn()
        _sync(pred_api.device)
        return round(1000.0 * (time.perf_counter() - t0) / n_run, 2)
    if str(pred_api.device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(pred_api.device)
    res = {
        "1click_ms": _time(lambda: (pred_api.set_image(rgb), pred_api.predict_points(pt, lb, multimask_output=True))),
        "1prompt_text_ms": _time(lambda: (pred_api.set_image(rgb), pred_api.predict_text(["car"]))),
        "4prompt_text_ms": _time(lambda: (pred_api.set_image(rgb), pred_api.predict_text(["car", "person", "bicycle", "traffic light"]))),
    }
    if str(pred_api.device).startswith("cuda"):
        res["peak_vram_mb"] = round(torch.cuda.max_memory_allocated(pred_api.device) / (1024 * 1024), 1)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="EfficientViT-SAM3 Evaluation Suite")
    p.add_argument("--mode", default="full", choices=("dev", "full"))
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tag", default="efficientvit_sam3_136m")
    p.add_argument("--data_dir", default=AUTO_DATA_DIR)
    p.add_argument("--repos_dir", default=AUTO_REPOS_DIR)
    p.add_argument("--out_json", required=True)
    p.add_argument("--saco_out_json", default="")
    p.add_argument("--num_coco_imgs", type=int, default=500)
    p.add_argument("--num_interactive_imgs", type=int, default=1000)
    args = p.parse_args()
    pred_api = SAM3StudentPredictor.from_pretrained(args.ckpt, repos_dir=args.repos_dir)
    data_dir = Path(args.data_dir)
    n_int, n_con = (min(150, args.num_interactive_imgs), min(150, args.num_coco_imgs)) if args.mode == "dev" else (args.num_interactive_imgs, args.num_coco_imgs)
    results: dict[str, Any] = {"tag": args.tag, "ckpt": args.ckpt, "device": pred_api.device, "img_size": pred_api.model.img_size, "latency": bench_latency(pred_api)}
    if coco_int := load_coco_interactive_items(data_dir, max_imgs=n_int):
        results["coco_interactive"] = eval_interactive_items(pred_api, coco_int)
    if hq := load_hqseg_items(data_dir):
        results["hqseg"] = {k: eval_interactive_items(pred_api, v, compute_biou=True) for k, v in hq.items()}
    results["coco_concept"] = eval_coco_concept(pred_api, data_dir, max_imgs=n_con)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
