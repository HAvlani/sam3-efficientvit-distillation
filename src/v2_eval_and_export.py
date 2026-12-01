"""Comprehensive v2 evaluation script for `UnifiedV2Model` (`896²` letterbox, `4E/3D` DETR, single `MaskDecoder`).
Evaluates and saves `results/eval_v2_896.json` without overwriting any v1 results.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from datasets_zip import LazyZipReader
from models_wrapper import ensure_repo_paths
from unified_student import DEFAULT_DATA_DIR, DEFAULT_REPOS_DIR, reset_leaked_cuda_autocast
from v2_model import UnifiedV2Model, preprocess_letterbox


def unpad_mask_logits(logits_224: torch.Tensor, nh: int, nw: int, orig_h: int, orig_w: int) -> np.ndarray:
    """Crop letterbox `(nh/4, nw/4)` from `224×224` mask logits and resize to `(orig_h, orig_w)`."""
    nh_224 = max(1, round(nh / 4.0))
    nw_224 = max(1, round(nw / 4.0))
    cropped = logits_224[:, :nh_224, :nw_224].unsqueeze(1).float()
    up = F.interpolate(cropped, size=(orig_h, orig_w), mode="bilinear", align_corners=False).squeeze(1)
    return (up > 0.0).cpu().numpy()


def box_lb_to_orig_xyxy(bx_norm: torch.Tensor, nh: int, nw: int, orig_h: int, orig_w: int) -> np.ndarray:
    """Convert `[0, 1]` letterbox-normalized `xyxy` boxes to original image pixel `[x1, y1, x2, y2]`."""
    sx = 896.0 / max(1, nw)
    sy = 896.0 / max(1, nh)
    b = bx_norm.float().cpu().numpy().copy()
    b[:, 0] = np.clip(b[:, 0] * sx * orig_w, 0.0, orig_w)
    b[:, 2] = np.clip(b[:, 2] * sx * orig_w, 0.0, orig_w)
    b[:, 1] = np.clip(b[:, 1] * sy * orig_h, 0.0, orig_h)
    b[:, 3] = np.clip(b[:, 3] * sy * orig_h, 0.0, orig_h)
    return b


def run_coco_eval(coco_gt: COCO, preds: list[dict], iou_type: str, img_ids: list[int]) -> dict[str, float]:
    if not preds:
        return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "AP_S": 0.0, "AP_M": 0.0, "AP_L": 0.0}
    coco_dt = coco_gt.loadRes(preds)
    ev = COCOeval(coco_gt, coco_dt, iou_type)
    ev.params.imgIds = img_ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    s = ev.stats
    return {
        "AP": round(float(s[0]) * 100.0, 2),
        "AP50": round(float(s[1]) * 100.0, 2),
        "AP75": round(float(s[2]) * 100.0, 2),
        "AP_S": round(float(s[3]) * 100.0, 2),
        "AP_M": round(float(s[4]) * 100.0, 2),
        "AP_L": round(float(s[5]) * 100.0, 2),
    }


def eval_interactive_coco(
    model: UnifiedV2Model,
    coco_gt: COCO,
    reader: LazyZipReader,
    img_ids: list[int],
    device: str,
    amp_dtype: torch.dtype,
    max_instances: int = 400,
) -> dict[str, float]:
    ious_1pt, ious_3pt, ious_box = [], [], []
    count = 0
    for img_id in img_ids:
        if count >= max_instances:
            break
        im_info = coco_gt.loadImgs([img_id])[0]
        anns = [a for a in coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[img_id])) if a.get("iscrowd", 0) == 0 and a.get("area", 0) > 64]
        if not anns:
            continue
        rgb = reader.read_rgb(f"val2017/{im_info['file_name']}")
        h, w = rgb.shape[:2]
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=896)
        x_s = x_s.unsqueeze(0).to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
            _, emb2, hr_feats = model.encode_vision(x_s)

        sx, sy = float(nw) / max(1, w), float(nh) / max(1, h)
        for ann in anns[:3]:
            if count >= max_instances:
                break
            gt = coco_gt.annToMask(ann).astype(bool)
            ys, xs = np.where(gt)
            if len(ys) < 16:
                continue
            cy, cx = float(np.median(ys)), float(np.median(xs))
            if not gt[int(round(cy)), int(round(cx))]:
                mid = len(ys) // 2
                cy, cx = float(ys[mid]), float(xs[mid])
            p1 = torch.tensor([[[cx * sx, cy * sy]]], device=device, dtype=torch.float32)
            l1 = torch.ones((1, 1), device=device, dtype=torch.int64)
            with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                m1, iou1 = model.decode_masks(emb2, hr_feats, points=(p1, l1), multimask_output=True)
            best1 = int(iou1[0].argmax().item())
            pred1 = unpad_mask_logits(m1[0, best1 : best1 + 1], nh, nw, h, w)[0]
            ious_1pt.append(float((pred1 & gt).sum()) / max(1, int((pred1 | gt).sum())))

            # 3-click iterative refinement on errors
            pts = [[cx * sx, cy * sy]]
            lbls = [1]
            cur_pred = pred1
            cur_logits = m1[0, best1 : best1 + 1].unsqueeze(0)
            for _ in range(2):
                fn = gt & (~cur_pred)
                fp = cur_pred & (~gt)
                if fn.sum() >= fp.sum() and fn.any():
                    fys, fxs = np.where(fn)
                    idx = len(fys) // 2
                    pts.append([float(fxs[idx]) * sx, float(fys[idx]) * sy])
                    lbls.append(1)
                elif fp.any():
                    fys, fxs = np.where(fp)
                    idx = len(fys) // 2
                    pts.append([float(fxs[idx]) * sx, float(fys[idx]) * sy])
                    lbls.append(0)
                else:
                    pts.append([cx * sx, cy * sy])
                    lbls.append(1)
                pt_t = torch.tensor([pts], device=device, dtype=torch.float32)
                lb_t = torch.tensor([lbls], device=device, dtype=torch.int64)
                with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                    m3, _ = model.decode_masks(emb2, hr_feats, points=(pt_t, lb_t), mask_input=cur_logits, multimask_output=False)
                cur_logits = m3
                cur_pred = unpad_mask_logits(m3[0], nh, nw, h, w)[0]
            ious_3pt.append(float((cur_pred & gt).sum()) / max(1, int((cur_pred | gt).sum())))

            bx, by, bw, bh = ann["bbox"]
            box_t = torch.tensor([[bx * sx, by * sy, (bx + bw) * sx, (by + bh) * sy]], device=device, dtype=torch.float32)
            with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                mb, _ = model.decode_masks(emb2, hr_feats, boxes=box_t, multimask_output=False)
            predb = unpad_mask_logits(mb[0], nh, nw, h, w)[0]
            ious_box.append(float((predb & gt).sum()) / max(1, int((predb | gt).sum())))
            count += 1

    return {
        "instances": count,
        "1pt_mIoU": round(float(np.mean(ious_1pt)) * 100.0, 2),
        "3pt_mIoU": round(float(np.mean(ious_3pt)) * 100.0, 2),
        "box_mIoU": round(float(np.mean(ious_box)) * 100.0, 2),
    }


def eval_coco_concept(
    model: UnifiedV2Model,
    coco_gt: COCO,
    reader: LazyZipReader,
    img_ids: list[int],
    tokenizer,
    device: str,
    amp_dtype: torch.dtype,
    score_thresh: float = 0.25,
) -> dict:
    from sam3.model.box_ops import box_cxcywh_to_xyxy

    cats = coco_gt.loadCats(coco_gt.getCatIds())
    cat_names = [c["name"] for c in cats]
    cat_id_by_name = {c["name"]: c["id"] for c in cats}

    with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
        tok_cats = tokenizer(cat_names, context_length=32).to(device)
        cf, cm = model.text_encoder.forward_tokens(tok_cats)
        tok_vis = tokenizer(["visual"], context_length=32).to(device)
        vf, vm = model.text_encoder.forward_tokens(tok_vis)

    det_preds, seg_preds = [], []
    ex_ious, click_ious = [], []

    for idx_im, img_id in enumerate(img_ids):
        im_info = coco_gt.loadImgs([img_id])[0]
        rgb = reader.read_rgb(f"val2017/{im_info['file_name']}")
        h, w = rgb.shape[:2]
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=896)
        x_s = x_s.unsqueeze(0).to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
            fpn2, emb2, hr_feats = model.encode_vision(x_s)

        # Text-prompted detection + segmentation for present GT categories + 5 distractors
        anns = coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[img_id]))
        present_cids = sorted({a["category_id"] for a in anns})
        present_idx = [i for i, c in enumerate(cats) if c["id"] in present_cids]
        # Evaluate all 80 categories in batches of 16 for honest COCO AP
        for s in range(0, len(cats), 16):
            e = min(len(cats), s + 16)
            with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                out, hs = model.forward_grounding(fpn2, cf[:, s:e], cm[s:e])
            pres = out["presence_logit_dec"].float().sigmoid()
            probs = (out["pred_logits"].float().sigmoid() * pres.unsqueeze(1)).squeeze(-1)
            boxes_norm = (
                out["pred_boxes_xyxy"].float()
                if "pred_boxes_xyxy" in out
                else box_cxcywh_to_xyxy(out["pred_boxes"].float())
            ).clamp(0.0, 1.0)

            for bi in range(e - s):
                cid = cats[s + bi]["id"]
                keep = probs[bi] > score_thresh
                if not keep.any():
                    continue
                k_idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
                if len(k_idx) > 25:
                    k_idx = k_idx[torch.topk(probs[bi, k_idx], 25).indices]
                b_orig = box_lb_to_orig_xyxy(boxes_norm[bi, k_idx], nh, nw, h, w)
                b_896 = boxes_norm[bi, k_idx] * 896.0
                with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                    q_tok = model.query_to_mask_proj(hs[bi, k_idx]).unsqueeze(1)
                    f_map = model.extract_fused_map(out, prompt_idx=bi)
                    pred_m, _ = model.decode_masks(emb2, hr_feats, boxes=b_896, extra_sparse_tokens=q_tok, fused_feats=f_map, multimask_output=False)
                masks_bin = unpad_mask_logits(pred_m[:, 0], nh, nw, h, w)
                for j, qi in enumerate(k_idx.tolist()):
                    sc = float(probs[bi, qi].item())
                    x1, y1, x2, y2 = b_orig[j].tolist()
                    det_preds.append({
                        "image_id": img_id,
                        "category_id": cid,
                        "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                        "score": sc,
                    })
                    rle = mask_utils.encode(np.asfortranarray(masks_bin[j].astype(np.uint8)))
                    rle["counts"] = rle["counts"].decode("utf-8")
                    seg_preds.append({
                        "image_id": img_id,
                        "category_id": cid,
                        "segmentation": rle,
                        "score": sc,
                    })

        # 1-Box Exemplar & 1-Click Find-All on first non-crowd annotation (subset of 100 images for speed)
        if idx_im < 100 and present_idx:
            valid_anns = [a for a in anns if a.get("iscrowd", 0) == 0 and a.get("area", 0) > 100]
            if valid_anns:
                a0 = valid_anns[0]
                gt_union = np.zeros((h, w), dtype=bool)
                for a in valid_anns:
                    if a["category_id"] == a0["category_id"]:
                        gt_union |= coco_gt.annToMask(a).astype(bool)
                sx, sy = float(nw) / max(1, w), float(nh) / max(1, h)
                bx, by, bw, bh = a0["bbox"]
                cx_lb = (bx + 0.5 * bw) * sx / 896.0
                cy_lb = (by + 0.5 * bh) * sy / 896.0
                bw_lb = max(1e-3, bw * sx / 896.0)
                bh_lb = max(1e-3, bh * sy / 896.0)
                ex_box = torch.tensor([[[cx_lb, cy_lb, bw_lb, bh_lb]]], device=device, dtype=torch.float32)

                with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                    oe, hse = model.forward_grounding(fpn2, vf, vm, boxes_cxcywh=ex_box, box_labels=torch.ones((1, 1), dtype=torch.bool, device=device))
                pe = (oe["pred_logits"].float().sigmoid() * oe["presence_logit_dec"].float().sigmoid().unsqueeze(1)).squeeze(-1)[0]
                bxe = (oe["pred_boxes_xyxy"][0].float() if "pred_boxes_xyxy" in oe else box_cxcywh_to_xyxy(oe["pred_boxes"][0].float())).clamp(0.0, 1.0)
                ke = pe > 0.30
                if ke.any():
                    with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                        qe = model.query_to_mask_proj(hse[0, ke]).unsqueeze(1)
                        fe = model.extract_fused_map(oe, prompt_idx=0)
                        me, _ = model.decode_masks(emb2, hr_feats, boxes=bxe[ke] * 896.0, extra_sparse_tokens=qe, fused_feats=fe, multimask_output=False)
                    ex_u = unpad_mask_logits(me[:, 0], nh, nw, h, w).any(axis=0)
                    ex_ious.append(float((ex_u & gt_union).sum()) / max(1, int((ex_u | gt_union).sum())))
                else:
                    ex_ious.append(0.0)

                # 1-Click Find-All: click -> MaskDecoder tight box -> exemplar grounding -> all masks
                gt0 = coco_gt.annToMask(a0).astype(bool)
                ys, xs = np.where(gt0)
                if len(ys) > 0:
                    mid = len(ys) // 2
                    p1 = torch.tensor([[[float(xs[mid]) * sx, float(ys[mid]) * sy]]], device=device, dtype=torch.float32)
                    l1 = torch.ones((1, 1), device=device, dtype=torch.int64)
                    with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                        m1, i1 = model.decode_masks(emb2, hr_feats, points=(p1, l1), multimask_output=True)
                    b1 = int(i1[0].argmax().item())
                    pm1 = (m1[0, b1] > 0.0)
                    py, px = torch.where(pm1)
                    if len(py) > 0:
                        x1_n, x2_n = float(px.min().item()) / 224.0, float(px.max().item() + 1) / 224.0
                        y1_n, y2_n = float(py.min().item()) / 224.0, float(py.max().item() + 1) / 224.0
                        c_box = torch.tensor([[[0.5 * (x1_n + x2_n), 0.5 * (y1_n + y2_n), max(1e-3, x2_n - x1_n), max(1e-3, y2_n - y1_n)]]], device=device)
                        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                            oc, hsc = model.forward_grounding(fpn2, vf, vm, boxes_cxcywh=c_box, box_labels=torch.ones((1, 1), dtype=torch.bool, device=device))
                        pc = (oc["pred_logits"].float().sigmoid() * oc["presence_logit_dec"].float().sigmoid().unsqueeze(1)).squeeze(-1)[0]
                        bxc = (oc["pred_boxes_xyxy"][0].float() if "pred_boxes_xyxy" in oc else box_cxcywh_to_xyxy(oc["pred_boxes"][0].float())).clamp(0.0, 1.0)
                        kc = pc > 0.30
                        if kc.any():
                            with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                                qc = model.query_to_mask_proj(hsc[0, kc]).unsqueeze(1)
                                fc = model.extract_fused_map(oc, prompt_idx=0)
                                mc, _ = model.decode_masks(emb2, hr_feats, boxes=bxc[kc] * 896.0, extra_sparse_tokens=qc, fused_feats=fc, multimask_output=False)
                            cu = unpad_mask_logits(mc[:, 0], nh, nw, h, w).any(axis=0)
                            click_ious.append(float((cu & gt_union).sum()) / max(1, int((cu | gt_union).sum())))
                        else:
                            click_ious.append(0.0)

    return {
        "det": run_coco_eval(coco_gt, det_preds, "bbox", img_ids),
        "seg": run_coco_eval(coco_gt, seg_preds, "segm", img_ids),
        "exemplar_mIoU_100": round(float(np.mean(ex_ious)) * 100.0, 2) if ex_ious else 0.0,
        "one_click_findall_mIoU_100": round(float(np.mean(click_ious)) * 100.0, 2) if click_ious else 0.0,
    }


def eval_lvis_subset(
    model: UnifiedV2Model,
    data_dir: Path,
    reader: LazyZipReader,
    tokenizer,
    device: str,
    amp_dtype: torch.dtype,
    max_images: int = 250,
) -> dict[str, float]:
    from sam3.model.box_ops import box_cxcywh_to_xyxy

    lvis_path = data_dir / "datasets" / "annotations" / "lvis_v1_val.json"
    if not lvis_path.exists():
        return {}
    lvis = json.loads(lvis_path.read_text())
    cat_by_id = {c["id"]: c for c in lvis["categories"]}
    anns_by_img = defaultdict(list)
    for a in lvis["annotations"]:
        anns_by_img[a["image_id"]].append(a)
    imgs = [im for im in lvis["images"] if anns_by_img[im["id"]]][:max_images]

    freq_ious = {"r": [], "c": [], "f": []}
    for im in imgs:
        fname = im.get("coco_url", "").split("/")[-1]
        if not fname:
            continue
        rgb = reader.read_rgb(f"val2017/{fname}")
        h, w = rgb.shape[:2]
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=896)
        x_s = x_s.unsqueeze(0).to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
            fpn2, _, _ = model.encode_vision(x_s)

        gt_by_cid = defaultdict(list)
        for a in anns_by_img[im["id"]]:
            gt_by_cid[a["category_id"]].append(a["bbox"])  # xywh
        cids = list(gt_by_cid.keys())
        names = [cat_by_id[c]["name"].replace("_", " ") for c in cids]
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
            tok = tokenizer(names, context_length=32).to(device)
            lf, lm = model.text_encoder.forward_tokens(tok)
            out, _ = model.forward_grounding(fpn2, lf, lm)
        pres = out["presence_logit_dec"].float().sigmoid()
        probs = (out["pred_logits"].float().sigmoid() * pres.unsqueeze(1)).squeeze(-1)
        boxes_norm = (out["pred_boxes_xyxy"].float() if "pred_boxes_xyxy" in out else box_cxcywh_to_xyxy(out["pred_boxes"].float())).clamp(0.0, 1.0)

        for bi, cid in enumerate(cids):
            freq = cat_by_id[cid].get("frequency", "f")
            keep = probs[bi] > 0.25
            top_b = box_lb_to_orig_xyxy(boxes_norm[bi, keep] if keep.any() else boxes_norm[bi, probs[bi].argmax():probs[bi].argmax()+1], nh, nw, h, w)
            best_iou = 0.0
            for gx, gy, gw, gh in gt_by_cid[cid]:
                gx2, gy2 = gx + gw, gy + gh
                for px1, py1, px2, py2 in top_b:
                    ix1, iy1 = max(gx, px1), max(gy, py1)
                    ix2, iy2 = min(gx2, px2), min(gy2, py2)
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    union = gw * gh + max(0.0, px2 - px1) * max(0.0, py2 - py1) - inter
                    if union > 0:
                        best_iou = max(best_iou, inter / union)
            freq_ious[freq].append(best_iou)

    return {
        f"lvis_{k}_top_box_mIoU": round(float(np.mean(v)) * 100.0, 2) if v else 0.0
        for k, v in freq_ious.items()
    }


def eval_refcoco(
    model: UnifiedV2Model,
    coco_gt: COCO,
    data_dir: Path,
    reader: LazyZipReader,
    tokenizer,
    device: str,
    amp_dtype: torch.dtype,
    max_refs: int = 300,
) -> dict[str, float]:
    from sam3.model.box_ops import box_cxcywh_to_xyxy

    rp = next((data_dir / "datasets" / "refcoco").glob("**/refs(unc).p"), None)
    if rp is None:
        return {}
    with open(rp, "rb") as f:
        refs = [r for r in pickle.load(f) if r.get("split") == "val"][:max_refs]

    tr_ann_path = data_dir / "datasets" / "annotations" / "instances_train2017.json"
    tr_zip_path = data_dir / "datasets" / "train2017.zip"
    coco_tr = COCO(str(tr_ann_path)) if tr_ann_path.exists() else None
    tr_reader = LazyZipReader(str(tr_zip_path)) if tr_zip_path.exists() else None

    ious = []
    for r in refs:
        ann_id, img_id = r["ann_id"], r["image_id"]
        if ann_id in coco_gt.anns and img_id in coco_gt.imgs:
            ann = coco_gt.loadAnns([ann_id])[0]
            im_info = coco_gt.loadImgs([img_id])[0]
            rgb = reader.read_rgb(f"val2017/{im_info['file_name']}")
        elif coco_tr is not None and tr_reader is not None and ann_id in coco_tr.anns and img_id in coco_tr.imgs:
            ann = coco_tr.loadAnns([ann_id])[0]
            im_info = coco_tr.loadImgs([img_id])[0]
            rgb = tr_reader.read_rgb(f"train2017/{im_info['file_name']}")
        else:
            continue
        sent = r["sentences"][0]["sent"]
        h, w = rgb.shape[:2]
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=896)
        x_s = x_s.unsqueeze(0).to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
            fpn2, _, _ = model.encode_vision(x_s)
            tok = tokenizer([sent], context_length=32).to(device)
            lf, lm = model.text_encoder.forward_tokens(tok)
            out, _ = model.forward_grounding(fpn2, lf, lm)
        probs = (out["pred_logits"].float().sigmoid() * out["presence_logit_dec"].float().sigmoid().unsqueeze(1)).squeeze(-1)[0]
        top_i = int(probs.argmax().item())
        boxes_norm = (out["pred_boxes_xyxy"][0].float() if "pred_boxes_xyxy" in out else box_cxcywh_to_xyxy(out["pred_boxes"][0].float())).clamp(0.0, 1.0)
        px1, py1, px2, py2 = box_lb_to_orig_xyxy(boxes_norm[top_i : top_i + 1], nh, nw, h, w)[0]
        gx, gy, gw, gh = ann["bbox"]
        inter = max(0.0, min(gx + gw, px2) - max(gx, px1)) * max(0.0, min(gy + gh, py2) - max(gy, py1))
        union = gw * gh + max(0.0, px2 - px1) * max(0.0, py2 - py1) - inter
        ious.append(inter / union if union > 0 else 0.0)

    return {"refcoco_top1_mIoU": round(float(np.mean(ious)) * 100.0, 2) if ious else 0.0, "refcoco_n": len(ious)}


def bench_latency_v2(model: UnifiedV2Model, tokenizer, device: str, amp_dtype: torch.dtype, runs: int = 30) -> dict[str, float]:
    """Measure per-component inference latency (ms) and peak VRAM (MB)."""
    x = torch.randn(1, 3, 896, 896, device=device)
    tok = tokenizer(["person"], context_length=32).to(device)
    pt = (torch.tensor([[[448.0, 448.0]]], device=device), torch.ones((1, 1), device=device, dtype=torch.int64))
    bx = torch.tensor([[100.0, 100.0, 400.0, 400.0]], device=device)

    def _sync():
        if device == "cuda":
            torch.cuda.synchronize()

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
        for _ in range(5):
            fpn2, emb2, hrs = model.encode_vision(x)
            lf, lm = model.text_encoder.forward_tokens(tok)
            out, hs = model.forward_grounding(fpn2, lf, lm)
            q = model.query_to_mask_proj(hs[0, :1]).unsqueeze(1)
            model.decode_masks(emb2, hrs, points=pt, multimask_output=True)
            model.decode_masks(emb2, hrs, boxes=bx, extra_sparse_tokens=q, multimask_output=False)
        _sync()

        def _time(fn):
            t0 = time.perf_counter()
            for _ in range(runs):
                fn()
            _sync()
            return round((time.perf_counter() - t0) * 1000.0 / runs, 2)

        t_vis = _time(lambda: model.encode_vision(x))
        t_txt = _time(lambda: model.text_encoder.forward_tokens(tok))
        t_grd = _time(lambda: model.forward_grounding(fpn2, lf, lm))
        t_dec = _time(lambda: model.decode_masks(emb2, hrs, points=pt, multimask_output=True))
        f_map0 = model.extract_fused_map(out, prompt_idx=0)
        many_obj_ms = {}
        for k_obj in (1, 5, 10, 25, 50, 100):
            bx_k = bx.repeat(k_obj, 1)
            q_k = model.query_to_mask_proj(hs[0, :k_obj]).unsqueeze(1)
            many_obj_ms[f"K={k_obj}"] = _time(lambda bx_k=bx_k, q_k=q_k: model.decode_masks(emb2, hrs, boxes=bx_k, extra_sparse_tokens=q_k, fused_feats=f_map0, multimask_output=False))

    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if device == "cuda" else 0.0
    return {
        "device": torch.cuda.get_device_name(0) if device == "cuda" else device,
        "encode_vision_ms": t_vis,
        "text_encoder_ms": t_txt,
        "detr_grounding_ms": t_grd,
        "mask_decoder_ms": t_dec,
        "many_object_mask_decoder_ms": many_obj_ms,
        "interactive_total_ms": round(t_vis + t_dec, 2),
        "text_total_ms": round(t_vis + t_txt + t_grd + t_dec, 2),
        "peak_vram_mb": peak_mb,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=DEFAULT_REPOS_DIR)
    parser.add_argument("--ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/v2/v2_unified_896_bf16.pt"))
    parser.add_argument("--out_json", type=str, default=os.path.join(DEFAULT_DATA_DIR, "results/eval_v2_896.json"))
    parser.add_argument("--num_coco_imgs", type=int, default=500)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    data_dir = Path(args.data_dir)
    os.environ["HF_HOME"] = str(data_dir / "checkpoints" / "openclip_cache")
    ensure_repo_paths(args.repos_dir)

    from efficientvit.sam_model_zoo import create_efficientvit_sam_model
    from sam3.model_builder import build_sam3_image_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    sam3_tok_src = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False, device="cpu", eval_mode=True,
        enable_segmentation=False, enable_inst_interactivity=False,
    )
    tokenizer = sam3_tok_src.backbone.language_backbone.tokenizer
    del sam3_tok_src

    evit = create_efficientvit_sam_model("efficientvit-sam-l1", pretrained=False)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    num_enc = int(ck.get("num_enc_layers", 6))
    num_dec = int(ck.get("num_dec_layers", 6))
    model = UnifiedV2Model(evit, img_size=896, num_enc_layers=num_enc, num_dec_layers=num_dec, text_rank=192, text_layers=12, repos_dir=args.repos_dir)
    model.load_state_dict(ck["state_dict"], strict=True)
    model = model.to(device).eval()

    coco_gt = COCO(str(data_dir / "datasets" / "annotations" / "instances_val2017.json"))
    img_ids = sorted(coco_gt.getImgIds())[: args.num_coco_imgs]
    reader = LazyZipReader(str(data_dir / "datasets" / "val2017.zip"))

    t0 = time.perf_counter()
    results = {
        "model": "UnifiedV2Model",
        "img_size": 896,
        "detr_layers": f"{num_enc}E/{num_dec}D",
        "text_encoder": "12L_SVD192",
        "num_coco_imgs": len(img_ids),
        "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
    }
    results["interactive_coco"] = eval_interactive_coco(model, coco_gt, reader, img_ids, device, amp_dtype)
    print("Interactive COCO:", results["interactive_coco"], flush=True)
    results["coco_concept"] = eval_coco_concept(model, coco_gt, reader, img_ids, tokenizer, device, amp_dtype)
    print("COCO Concept:", results["coco_concept"], flush=True)
    results["lvis_val_subset"] = eval_lvis_subset(model, data_dir, reader, tokenizer, device, amp_dtype)
    print("LVIS subset:", results["lvis_val_subset"], flush=True)
    results["refcoco_val_subset"] = eval_refcoco(model, coco_gt, data_dir, reader, tokenizer, device, amp_dtype)
    print("RefCOCO subset:", results["refcoco_val_subset"], flush=True)
    results["latency"] = bench_latency_v2(model, tokenizer, device, amp_dtype)
    print("Latency:", results["latency"], flush=True)
    results["eval_seconds"] = round(time.perf_counter() - t0, 1)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(f"Saved v2 evaluation JSON to {out_p}")


if __name__ == "__main__":
    main()
