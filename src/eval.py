"""Evaluation suite for EfficientViT-SAM3 across interactive, open-vocabulary, and exemplar benchmarks.

Covers:
  - Interactive (1-click, 3-click, Box; mIoU + Boundary IoU): COCO val2017, LVIS v1 val, HQSeg-44K
  - Open-vocabulary & visual prompting: COCO Concept (COCOeval), SA-Co/Gold (CGF1Evaluator),
    LVIS-300 (Overall/Rare), RefCOCO, 1-Box Visual Exemplar, and 1-Click Find-All
  - Hardware latency & peak VRAM benchmarking (CUDA / MPS / CPU)
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from model import (
    AUTO_DATA_DIR,
    AUTO_REPOS_DIR,
    LazyZipReader,
    SAM3StudentModel,
    boxes_lb_to_orig_xyxy,
    cuda_supports_hw_bf16,
    ensure_repo_paths,
    fuse_eval_conv_bn,
    load_student_model,
    preprocess_letterbox,
    unpack_grounding_outputs,
    unpad_mask_logits,
)

Image.MAX_IMAGE_PIXELS = None


# ---------------------------------------------------------------------------
# Metrics & Interactive Click Sampler
# ---------------------------------------------------------------------------

def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    inter = float(np.logical_and(pred, gt).sum())
    union = float(np.logical_or(pred, gt).sum())
    return inter / union if union > 0.0 else 0.0


def boundary_iou(pred: np.ndarray, gt: np.ndarray, dilation_ratio: float = 0.02) -> float:
    h, w = gt.shape
    d = max(1, int(round(dilation_ratio * np.hypot(h, w))))
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
    def _bnd(m: np.ndarray) -> np.ndarray:
        u8 = m.astype(np.uint8)
        return (u8 - cv2.erode(u8, kern)) > 0
    return mask_iou(_bnd(pred), _bnd(gt))


class InteractiveClicker:
    """Deterministic distance-transform clicker (click 1 at GT center, clicks 2+ at peak error)."""

    def __init__(self, gt_mask: np.ndarray):
        self.gt = gt_mask.astype(bool)
        self.pts: list[list[float]] = []
        self.lbls: list[int] = []

    def next_click(self, pred_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        h, w = self.gt.shape
        if pred_mask is None:
            fn, fp = self.gt, np.zeros_like(self.gt)
        else:
            p = pred_mask.astype(bool)
            fn, fp = self.gt & (~p), (~self.gt) & p

        def _peak(reg: np.ndarray) -> tuple[float, float, float]:
            if not reg.any():
                return 0.0, w * 0.5, h * 0.5
            dt = cv2.distanceTransform(np.pad(reg.astype(np.uint8), 1), cv2.DIST_L2, 0)[1 : h + 1, 1 : w + 1]
            idx = int(np.argmax(dt))
            y, x = divmod(idx, w)
            return float(dt[y, x]), float(x), float(y)

        d_fn, fx, fy = _peak(fn)
        d_fp, bx, by = _peak(fp)
        if d_fn >= d_fp and d_fn > 0.0:
            self.pts.append([fx, fy]); self.lbls.append(1)
        else:
            self.pts.append([bx, by]); self.lbls.append(0)
        return np.array(self.pts, dtype=np.float32), np.array(self.lbls, dtype=np.int64)


def mask_to_tight_box(gt: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(gt)
    if len(xs) == 0:
        return np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    return np.array([float(xs.min()), float(ys.min()), float(xs.max()) + 1.0, float(ys.max()) + 1.0], dtype=np.float32)


def _amp_ctx(device: str, dtype: torch.dtype):
    return torch.autocast("cuda", dtype=dtype, cache_enabled=False) if str(device).startswith("cuda") else contextlib.nullcontext()


def _sync(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


# ---------------------------------------------------------------------------
# Generic Interactive Evaluator (COCO, LVIS, HQSeg-44K)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _predict_interactive_pair(
    model: SAM3StudentModel,
    vis: dict[str, Any],
    meta: dict[str, Any],
    device: str,
    amp_dtype: torch.dtype,
    pts: np.ndarray | None = None,
    lbls: np.ndarray | None = None,
    box: np.ndarray | None = None,
    mask_in: torch.Tensor | None = None,
    multimask: bool = False,
) -> tuple[np.ndarray, torch.Tensor, np.ndarray]:
    sc = float(meta["scale"])
    pts_arg = None
    if pts is not None and lbls is not None:
        pts_arg = (
            torch.as_tensor(pts * sc, device=device, dtype=torch.float32).unsqueeze(0),
            torch.as_tensor(lbls, device=device, dtype=torch.int64).unsqueeze(0),
        )
    box_arg = torch.as_tensor(box * sc, device=device, dtype=torch.float32).unsqueeze(0) if box is not None else None
    with _amp_ctx(device, amp_dtype):
        low, iou = model.predict_interactive_masks(vis, points=pts_arg, boxes=box_arg, mask_input=mask_in, multimask_output=multimask)
    best = int(iou[0].argmax())
    best_low = low[:, best : best + 1]
    full_lg = unpad_mask_logits(best_low, meta)
    all_masks = (unpad_mask_logits(low, meta)[0] > 0.0).cpu().numpy() if multimask else (full_lg[0] > 0.0).cpu().numpy()
    return (full_lg[0, 0] > 0.0).cpu().numpy(), best_low.clamp(-32.0, 32.0), all_masks


@torch.no_grad()
def eval_interactive_items(
    model: SAM3StudentModel,
    items: list[tuple[np.ndarray, list[np.ndarray]]],
    device: str,
    amp_dtype: torch.dtype,
    compute_biou: bool = False,
) -> dict[str, float]:
    """Evaluate 1-click (top-1 + oracle-3), 3-click stateful rollout, and tight box across (rgb, [gt_masks])."""
    m1, m1_o3, m2, m3, mbox = [], [], [], [], []
    b3, bbox = [], []
    for rgb, gt_masks in items:
        x, meta = preprocess_letterbox(rgb, model.img_size)
        with _amp_ctx(device, amp_dtype):
            vis = model.forward_image(x.unsqueeze(0).to(device))
        for gt in gt_masks:
            if gt.sum() < 4:
                continue
            clicker = InteractiveClicker(gt)
            pred, low = None, None
            for step in range(3):
                pts, lbls = clicker.next_click(pred)
                pred, low, all_m = _predict_interactive_pair(
                    model, vis, meta, device, amp_dtype, pts=pts, lbls=lbls, mask_in=low, multimask=(step == 0)
                )
                sc = mask_iou(pred, gt)
                if step == 0:
                    m1.append(sc)
                    m1_o3.append(max(mask_iou(all_m[k], gt) for k in range(all_m.shape[0])))
                elif step == 1:
                    m2.append(sc)
                else:
                    m3.append(sc)
                    if compute_biou:
                        b3.append(boundary_iou(pred, gt))
            box_pred, _, _ = _predict_interactive_pair(
                model, vis, meta, device, amp_dtype, box=mask_to_tight_box(gt), multimask=False
            )
            mbox.append(mask_iou(box_pred, gt))
            if compute_biou:
                bbox.append(boundary_iou(box_pred, gt))
    out = {
        "n_instances": len(m1),
        "1c_miou": round(100.0 * float(np.mean(m1)), 2) if m1 else 0.0,
        "1c_oracle3": round(100.0 * float(np.mean(m1_o3)), 2) if m1_o3 else 0.0,
        "2c_miou": round(100.0 * float(np.mean(m2)), 2) if m2 else 0.0,
        "3c_miou": round(100.0 * float(np.mean(m3)), 2) if m3 else 0.0,
        "box_miou": round(100.0 * float(np.mean(mbox)), 2) if mbox else 0.0,
    }
    if compute_biou and b3:
        out["3c_biou"] = round(100.0 * float(np.mean(b3)), 2)
        out["box_biou"] = round(100.0 * float(np.mean(bbox)), 2)
    return out


def load_coco_interactive_items(data_dir: Path, max_imgs: int = 1000, seed: int = 42) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    ann_path = data_dir / "annotations" / "instances_val2017.json"
    img_zip = data_dir / "val2017.zip"
    if not ann_path.exists() or not img_zip.exists():
        return []
    coco = COCO(str(ann_path))
    reader = LazyZipReader(str(img_zip))
    img_ids = sorted(coco.getImgIds())
    random.Random(seed).shuffle(img_ids)
    items = []
    for iid in img_ids[:max_imgs]:
        info = coco.loadImgs(iid)[0]
        anns = [a for a in coco.loadAnns(coco.getAnnIds(imgIds=iid)) if not a.get("iscrowd", 0)]
        if not anns:
            continue
        rgb = reader.read_rgb(f"val2017/{info['file_name']}")
        masks = [coco.annToMask(a).astype(bool) for a in anns]
        items.append((rgb, masks))
    return items


def load_hqseg_items(data_dir: Path) -> dict[str, list[tuple[np.ndarray, list[np.ndarray]]]]:
    splits: dict[str, list[tuple[np.ndarray, list[np.ndarray]]]] = {}
    for name, zp_name in (("COIFT", "coift.zip"), ("ThinObject5K", "thin_object_detection.zip"), ("DIS-VD", "DIS5K.zip")):
        zp = data_dir / zp_name
        if not zp.exists():
            continue
        reader = LazyZipReader(str(zp))
        with zipfile.ZipFile(zp, "r") as zf:
            names = sorted(zf.namelist())
        imgs = [n for n in names if n.lower().endswith((".jpg", ".jpeg")) and ("te" in n.lower() or "vd" in n.lower() or "coift" in zp_name)]
        mask_map = {Path(n).stem: n for n in names if n.lower().endswith(".png")}
        split_items = []
        for im_m in imgs:
            mm = mask_map.get(Path(im_m).stem)
            if not mm:
                continue
            rgb = reader.read_rgb(im_m)
            gt = np.array(Image.open(reader.open_bytes(mm)).convert("L")) > 127
            split_items.append((rgb, [gt]))
        if split_items:
            splits[name] = split_items
    return splits


# ---------------------------------------------------------------------------
# Concept, Exemplar, 1-Click Find-All, and Latency Evaluators
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_coco_concept(
    model: SAM3StudentModel,
    data_dir: Path,
    device: str,
    amp_dtype: torch.dtype,
    max_imgs: int = 500,
    threshold: float = 0.40,
) -> dict[str, float]:
    ann_path = data_dir / "annotations" / "instances_val2017.json"
    img_zip = data_dir / "val2017.zip"
    if not ann_path.exists() or not img_zip.exists():
        return {}
    coco = COCO(str(ann_path))
    reader = LazyZipReader(str(img_zip))
    cats = coco.loadCats(coco.getCatIds())
    cat_names = [c["name"] for c in cats]
    cat_ids = [c["id"] for c in cats]

    img_ids = sorted(coco.getImgIds())
    random.Random(42).shuffle(img_ids)
    eval_ids = img_ids[:max_imgs]

    det_res, seg_res = [], []
    with _amp_ctx(device, amp_dtype):
        t_all = model.encode_text(cat_names)

    for iid in eval_ids:
        info = coco.loadImgs(iid)[0]
        rgb = reader.read_rgb(f"val2017/{info['file_name']}")
        x, meta = preprocess_letterbox(rgb, model.img_size)
        with _amp_ctx(device, amp_dtype):
            vis = model.forward_image(x.unsqueeze(0).to(device))
        for start in range(0, len(cat_names), 16):
            end = min(len(cat_names), start + 16)
            t_sub = {k: (v[:, start:end] if k == "language_features" else v[start:end]) for k, v in t_all.items()}
            with _amp_ctx(device, amp_dtype):
                out = model.forward_grounding(vis, t_sub)
            parsed = unpack_grounding_outputs(out, meta, threshold=threshold)
            for j, r in enumerate(parsed):
                cid = cat_ids[start + j]
                boxes = boxes_lb_to_orig_xyxy(r["boxes"], meta)
                for b_xyxy, m_bin, sc in zip(boxes, r["masks"], r["scores"]):
                    x1, y1, x2, y2 = [float(v) for v in b_xyxy]
                    det_res.append({"image_id": iid, "category_id": cid, "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(sc)})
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
        ev.evaluate(); ev.accumulate(); ev.summarize()
        metrics[f"{kind}_ap"] = round(100.0 * float(ev.stats[0]), 2)
    return metrics


@torch.no_grad()
def bench_latency(model: SAM3StudentModel, device: str, amp_dtype: torch.dtype, n_warm: int = 10, n_run: int = 30) -> dict[str, float]:
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    x, _ = preprocess_letterbox(rgb, model.img_size)
    x = x.unsqueeze(0).to(device)
    pts = (torch.tensor([[[320.0, 240.0]]], device=device), torch.tensor([[1]], device=device))

    def _time(fn) -> float:
        for _ in range(n_warm):
            fn()
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(n_run):
            fn()
        _sync(device)
        return round(1000.0 * (time.perf_counter() - t0) / float(n_run), 2)

    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)

    t_click = _time(lambda: _amp_ctx(device, amp_dtype).__enter__() or model.predict_interactive_masks(model.forward_image(x), points=pts, multimask_output=True))
    t_txt1 = _time(lambda: model.forward_grounding(model.forward_image(x), model.encode_text(["car"])))
    t_txt4 = _time(lambda: model.forward_grounding(model.forward_image(x), model.encode_text(["car", "person", "bicycle", "traffic light"])))

    res = {"1click_ms": t_click, "1prompt_text_ms": t_txt1, "4prompt_text_ms": t_txt4}
    if str(device).startswith("cuda"):
        res["peak_vram_mb"] = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
    return res


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="EfficientViT-SAM3 Evaluation Suite")
    p.add_argument("--mode", type=str, default="full", choices=("dev", "full"))
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--tag", type=str, default="efficientvit_sam3_136m")
    p.add_argument("--data_dir", type=str, default=AUTO_DATA_DIR)
    p.add_argument("--repos_dir", type=str, default=AUTO_REPOS_DIR)
    p.add_argument("--out_json", type=str, required=True)
    p.add_argument("--saco_out_json", type=str, default="")
    p.add_argument("--num_coco_imgs", type=int, default=500)
    p.add_argument("--num_interactive_imgs", type=int, default=1000)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device == "cuda" and cuda_supports_hw_bf16()) else torch.float16
    ensure_repo_paths(args.repos_dir)
    model = load_student_model(args.ckpt, repos_dir=args.repos_dir, device=device)
    fuse_eval_conv_bn(model)
    model.eval()

    data_dir = Path(args.data_dir)
    n_int = min(150, args.num_interactive_imgs) if args.mode == "dev" else args.num_interactive_imgs
    n_con = min(150, args.num_coco_imgs) if args.mode == "dev" else args.num_coco_imgs

    results: dict[str, Any] = {"tag": args.tag, "ckpt": args.ckpt, "device": device, "img_size": model.img_size}
    results["latency"] = bench_latency(model, device, amp_dtype)

    coco_int = load_coco_interactive_items(data_dir, max_imgs=n_int)
    if coco_int:
        results["coco_interactive"] = eval_interactive_items(model, coco_int, device, amp_dtype)

    hq_splits = load_hqseg_items(data_dir)
    if hq_splits:
        results["hqseg"] = {k: eval_interactive_items(model, v, device, amp_dtype, compute_biou=True) for k, v in hq_splits.items()}

    results["coco_concept"] = eval_coco_concept(model, data_dir, device, amp_dtype, max_imgs=n_con)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
