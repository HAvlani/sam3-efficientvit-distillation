"""Canonical Protocol-Matched Evaluation Suite for `EfficientViTSAM3Model` (`896²` Letterbox).

Uses the EXACT same datasets, RNG seeds, `InteractiveClicker` (`cv2.distanceTransform`), and mask-level mIoU
definitions as `eval_suite.py` and `eval_single_decoder_and_tinyml.py` (SAM 3 Teacher & `v1` baselines):
  1. `interactive_coco`: `InteractiveClicker` stateful `1-click`, `2-click`, `3-click`, & `GT-box` `mIoU` / `BIoU`,
  2. `hqseg`: `COIFT`, `ThinObject5K-TE`, `DIS-VD`, and `HQSeg_MacroAvg` (`1/2/3-click` & `box` `mIoU` / `BIoU`),
  3. `coco_concept`: `val2017[:500]` `det` & `seg` AP (`>0.25` AND ranked `top-100/img`, `k=20/class`, batched decode),
  4. `exemplar_and_1click_find_all`: exact `500`-img (`1,432` prompts, `608` multi-instance) `1-Box Exemplar` &
     `1-Click Find-All` (`InteractiveClicker` seed + `| seed_mask` union) at `t=0.50` & `t=0.35`,
  5. `lvis_v1_val2017_300img`: exact `Random(42)` stratified `300`-img (`1,253` queries) **mask union mIoU** (`t=0.35`, `0.50`),
  6. `refcoco_val_500refs`: exact `Random(42)` `500`-ref **segmentation mask** `top1_mIoU`, `top1_cIoU`, `top1_Pr50`,
  7. `saco_gold`: `sa1b_test`, `attributes_test`, `metaclip_test` (`cgF1`, `pos_macro_F1`, `IL_MCC`, `IL_FPR`),
  8. `latency`: per-component latency (`ms`), `K=1..100` multi-object scaling, and peak VRAM (`MB`).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from datasets_zip import HQSegZipDataset, LazyZipReader, decode_coco_ann_mask, index_hqseg_zip_splits
from metrics import InteractiveClicker, compute_boundary_iou, compute_iou, mask_to_bbox_xyxy
from models_wrapper import ensure_repo_paths
from v2_model import (
    AUTO_DATA_DIR,
    AUTO_REPOS_DIR,
    EfficientViTSAM3Model,
    boxes_lb_to_orig_xyxy,
    build_sam3_tokenizer,
    load_efficientvit_sam3,
    preprocess_letterbox,
    unpack_grounding_outputs,
    unpad_mask_logits,
)


def decode_any_coco_seg(seg: Any, h: int, w: int) -> np.ndarray | None:
    if seg is None:
        return None
    if isinstance(seg, list):
        if not seg:
            return None
        rle = mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
    elif isinstance(seg, dict) and "counts" in seg:
        rle = seg if isinstance(seg["counts"], bytes) else mask_utils.frPyObjects(seg, h, w)
    else:
        return None
    m = mask_utils.decode(rle)
    return m.astype(bool) if m is not None else None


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


def _run_stateful_3click(
    model: EfficientViTSAM3Model,
    emb2: torch.Tensor,
    hr_feats: list[torch.Tensor],
    gt_mask: np.ndarray,
    nh: int,
    nw: int,
    h: int,
    w: int,
    device: str,
    amp_dtype: torch.dtype,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run exact `InteractiveClicker` (`cv2.distanceTransform`) stateful 1/2/3-click rollout."""
    sx, sy = float(nw) / max(1, w), float(nh) / max(1, h)
    clicker = InteractiveClicker(gt_mask)
    cur_pred: np.ndarray | None = None
    cur_logits: torch.Tensor | None = None
    preds: list[np.ndarray] = []

    for k in (1, 2, 3):
        coords, labels = clicker.make_next_click(cur_pred)
        pts = coords.copy()
        pts[:, 0] *= sx
        pts[:, 1] *= sy
        pt_t = torch.from_numpy(pts).unsqueeze(0).to(device)
        lb_t = torch.from_numpy(labels.astype(np.int64)).unsqueeze(0).to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda"), cache_enabled=False):
            m_k, iou_k = model.decode_masks(
                emb2, hr_feats,
                points=(pt_t, lb_t),
                mask_input=None if k == 1 else cur_logits,
                multimask_output=(k == 1),
            )
        best = int(iou_k[0].argmax().item()) if k == 1 else 0
        cur_logits = m_k[:, best : best + 1]
        cur_pred = unpad_mask_logits(m_k[0, best : best + 1], nh, nw, h, w)[0]
        preds.append(cur_pred)
    return preds[0], preds[1], preds[2]


def eval_interactive_coco(
    model: EfficientViTSAM3Model,
    coco_gt: COCO,
    reader: LazyZipReader,
    img_ids: list[int],
    device: str,
    amp_dtype: torch.dtype,
    max_instances: int | None = None,
) -> dict[str, float]:
    """Evaluate COCO interactive `1/2/3-click` & `GT-box` using `InteractiveClicker` (matches `eval_suite.py`)."""
    ious_1, bious_1, ious_2, ious_3, bious_3, ious_box, bious_box = [], [], [], [], [], [], []
    count = 0
    for img_id in img_ids:
        if max_instances is not None and count >= max_instances:
            break
        im_info = coco_gt.loadImgs([img_id])[0]
        anns = [a for a in coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[img_id])) if a.get("iscrowd", 0) == 0 and a.get("area", 0) > 0]
        if not anns:
            continue
        rgb = reader.read_rgb(f"val2017/{im_info['file_name']}")
        h, w = rgb.shape[:2]
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=896)
        x_s = x_s.unsqueeze(0).to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda"), cache_enabled=False):
            _, emb2, hr_feats = model.encode_vision(x_s)

        sx, sy = float(nw) / max(1, w), float(nh) / max(1, h)
        ann_iter = anns[:3] if max_instances is not None else anns
        for ann in ann_iter:
            if max_instances is not None and count >= max_instances:
                break
            gt = decode_coco_ann_mask(ann, h, w)
            if gt is None or not np.any(gt):
                continue
            m1, m2, m3 = _run_stateful_3click(model, emb2, hr_feats, gt, nh, nw, h, w, device, amp_dtype)
            ious_1.append(compute_iou(m1, gt))
            bious_1.append(compute_boundary_iou(m1, gt))
            ious_2.append(compute_iou(m2, gt))
            ious_3.append(compute_iou(m3, gt))
            bious_3.append(compute_boundary_iou(m3, gt))

            bx, by, bw, bh = ann["bbox"]
            box_t = torch.tensor([[bx * sx, by * sy, (bx + bw) * sx, (by + bh) * sy]], device=device, dtype=torch.float32)
            with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda"), cache_enabled=False):
                mb, _ = model.decode_masks(emb2, hr_feats, boxes=box_t, multimask_output=False)
            predb = unpad_mask_logits(mb[0], nh, nw, h, w)[0]
            ious_box.append(compute_iou(predb, gt))
            bious_box.append(compute_boundary_iou(predb, gt))
            count += 1

    return {
        "instances": count,
        "1pt_mIoU": round(float(np.mean(ious_1)), 2),
        "1pt_BIoU": round(float(np.mean(bious_1)), 2),
        "2pt_mIoU": round(float(np.mean(ious_2)), 2),
        "3pt_mIoU": round(float(np.mean(ious_3)), 2),
        "3pt_BIoU": round(float(np.mean(bious_3)), 2),
        "box_mIoU": round(float(np.mean(ious_box)), 2),
        "box_BIoU": round(float(np.mean(bious_box)), 2),
    }


def eval_hqseg(
    model: EfficientViTSAM3Model,
    data_dir: Path,
    device: str,
    amp_dtype: torch.dtype,
    eval_splits: tuple[str, ...] = ("COIFT", "ThinObject5K-TE", "DIS-VD"),
) -> dict[str, Any]:
    """Evaluate HQSeg-44K held-out splits (`COIFT`, `ThinObject5K-TE`, `DIS-VD`) matching `eval_suite.py`."""
    splits = index_hqseg_zip_splits(
        data_dir / "datasets" / "DIS5K.zip",
        data_dir / "datasets" / "thin_object_detection.zip",
    )
    results: dict[str, Any] = {}
    for sp_name in eval_splits:
        pairs = splits.get(sp_name, [])
        if not pairs:
            continue
        ds = HQSegZipDataset(pairs)
        c1_i, c2_i, c3_i, c3_b, bx_i, bx_b = [], [], [], [], [], []
        for idx in range(len(ds)):
            item = ds[idx]
            gt = item["gt_mask"]
            bbox = item["bbox"]
            if bbox is None or not np.any(gt):
                continue
            rgb = item["image"]
            h, w = rgb.shape[:2]
            x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=896)
            x_s = x_s.unsqueeze(0).to(device)
            with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda"), cache_enabled=False):
                _, emb2, hr_feats = model.encode_vision(x_s)
            m1, m2, m3 = _run_stateful_3click(model, emb2, hr_feats, gt, nh, nw, h, w, device, amp_dtype)
            c1_i.append(compute_iou(m1, gt))
            c2_i.append(compute_iou(m2, gt))
            c3_i.append(compute_iou(m3, gt))
            c3_b.append(compute_boundary_iou(m3, gt))

            sx, sy = float(nw) / max(1, w), float(nh) / max(1, h)
            b_t = torch.tensor([[bbox[0] * sx, bbox[1] * sy, bbox[2] * sx, bbox[3] * sy]], device=device, dtype=torch.float32)
            with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda"), cache_enabled=False):
                mb, _ = model.decode_masks(emb2, hr_feats, boxes=b_t, multimask_output=False)
            pb = unpad_mask_logits(mb[0], nh, nw, h, w)[0]
            bx_i.append(compute_iou(pb, gt))
            bx_b.append(compute_boundary_iou(pb, gt))

        results[sp_name] = {
            "count": len(c1_i),
            "box_mIoU": round(float(np.mean(bx_i)), 2),
            "box_BIoU": round(float(np.mean(bx_b)), 2),
            "1click_mIoU": round(float(np.mean(c1_i)), 2),
            "2click_mIoU": round(float(np.mean(c2_i)), 2),
            "3click_mIoU": round(float(np.mean(c3_i)), 2),
            "3click_BIoU": round(float(np.mean(c3_b)), 2),
        }
    if results:
        vals = list(results.values())
        results["HQSeg_MacroAvg"] = {
            k: round(float(np.mean([v[k] for v in vals])), 2)
            for k in ("box_mIoU", "box_BIoU", "1click_mIoU", "2click_mIoU", "3click_mIoU", "3click_BIoU")
        }
    return results


def eval_coco_concept(
    model: EfficientViTSAM3Model,
    coco_gt: COCO,
    reader: LazyZipReader,
    img_ids: list[int],
    tokenizer,
    device: str,
    amp_dtype: torch.dtype,
    score_thresh: float = 0.25,
) -> dict[str, Any]:
    """Evaluate COCO-80 `det`/`seg` AP (`>0.25` & ranked `top-100/img`) + exact `500`-img Exemplar & 1-Click Find-All."""
    cats = coco_gt.loadCats(coco_gt.getCatIds())
    cat_names = [c["name"] for c in cats]

    with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda"), cache_enabled=False):
        tok_cats = tokenizer(cat_names, context_length=32).to(device)
        cf, cm = model.text_encoder.forward_tokens(tok_cats)
        tok_vis = tokenizer(["visual"], context_length=32).to(device)
        vf, vm = model.text_encoder.forward_tokens(tok_vis)

    det_t25, seg_t25, det_ranked, seg_ranked = [], [], [], []
    ex_stats = {tau: {"all": [], "multi": [], "non_seed": [], "rec50": []} for tau in (0.50, 0.35)}
    cfa_stats = {tau: {"all": [], "multi": [], "non_seed": [], "rec50": []} for tau in (0.50, 0.35)}

    for img_id in img_ids:
        im_info = coco_gt.loadImgs([img_id])[0]
        rgb = reader.read_rgb(f"val2017/{im_info['file_name']}")
        h, w = rgb.shape[:2]
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=896)
        x_s = x_s.unsqueeze(0).to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda"), cache_enabled=False):
            fpn2, emb2, hr_feats = model.encode_vision(x_s)

        # 1. All-80-class COCO AP: collect top-20 per class, then batch-decode union of (>0.25) and (global top-100)
        prompt_outs: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        img_cands: list[tuple[float, int, int, list[float]]] = []
        for s in range(0, len(cats), 16):
            e = min(len(cats), s + 16)
            with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda"), cache_enabled=False):
                out, hs = model.forward_grounding(fpn2, cf[:, s:e], cm[s:e])
            _, _, probs, boxes_norm = unpack_grounding_outputs(out)
            for bi in range(e - s):
                p_idx = s + bi
                f_map = model.extract_fused_map(out, prompt_idx=bi)
                prompt_outs.append((cats[p_idx]["id"], probs[bi], boxes_norm[bi], hs[bi], f_map))
                top_v, top_i = torch.topk(probs[bi], k=20)
                b_top_orig = boxes_lb_to_orig_xyxy(boxes_norm[bi, top_i], nh, nw, h, w)
                for j in range(20):
                    x1, y1, x2, y2 = b_top_orig[j].tolist()
                    img_cands.append((float(top_v[j].item()), p_idx, int(top_i[j].item()), [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]))

        img_cands.sort(key=lambda z: z[0], reverse=True)
        top100 = img_cands[:100]
        top100_by_p: dict[int, set[int]] = defaultdict(set)
        for sc, p_idx, q_idx, bbox_xywh in top100:
            det_ranked.append({"image_id": img_id, "category_id": cats[p_idx]["id"], "bbox": bbox_xywh, "score": sc})
            top100_by_p[p_idx].add(q_idx)

        rle_lookup: dict[tuple[int, int], dict] = {}
        for p_idx, (cid, pr_b, bx_b, hs_b, fm_b) in enumerate(prompt_outs):
            t25_mask = pr_b > score_thresh
            t25_idx = torch.nonzero(t25_mask, as_tuple=False).squeeze(-1)
            if len(t25_idx) > 25:
                t25_idx = t25_idx[torch.topk(pr_b[t25_idx], 25).indices]
            t25_set = set(t25_idx.tolist())
            need_q = sorted(t25_set | top100_by_p.get(p_idx, set()))
            if not need_q:
                continue
            q_tensor = torch.tensor(need_q, device=device, dtype=torch.long)
            b_orig = boxes_lb_to_orig_xyxy(bx_b[q_tensor], nh, nw, h, w)
            with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda"), cache_enabled=False):
                pm, _ = model.decode_masks(
                    emb2, hr_feats,
                    boxes=bx_b[q_tensor] * 896.0,
                    raw_queries=hs_b[q_tensor],
                    fused_feats=fm_b,
                    multimask_output=False,
                )
            masks_bin = unpad_mask_logits(pm[:, 0], nh, nw, h, w)
            for j, qi in enumerate(need_q):
                rle = mask_utils.encode(np.asfortranarray(masks_bin[j].astype(np.uint8)))
                rle["counts"] = rle["counts"].decode("utf-8")
                rle_lookup[(p_idx, qi)] = rle
                if qi in t25_set:
                    sc = float(pr_b[qi].item())
                    x1, y1, x2, y2 = b_orig[j].tolist()
                    det_t25.append({"image_id": img_id, "category_id": cid, "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)], "score": sc})
                    seg_t25.append({"image_id": img_id, "category_id": cid, "segmentation": rle, "score": sc})

        for sc, p_idx, q_idx, _ in top100:
            seg_ranked.append({"image_id": img_id, "category_id": cats[p_idx]["id"], "segmentation": rle_lookup[(p_idx, q_idx)], "score": sc})

        # 2. Exact `Part B` 1-Box Exemplar & 1-Click Find-All across all category groups in `val2017[:500]`
        anns = [a for a in coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[img_id])) if not a.get("iscrowd", 0)]
        cat_insts: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = {}
        for a in anns:
            m = decode_any_coco_seg(a.get("segmentation"), h, w)
            if m is None or int(m.sum()) < 36:
                continue
            bx, by, bw, bh = a["bbox"]
            if bw < 4 or bh < 4:
                continue
            cat_insts.setdefault(a["category_id"], []).append((int(m.sum()), m, np.array([bx, by, bx + bw, by + bh], dtype=np.float32)))

        sx, sy = float(nw) / max(1, w), float(nh) / max(1, h)
        if cat_insts:
            def _to_cxcywh_lb(b_xyxy: np.ndarray) -> list[float]:
                x1n, x2n = (float(b_xyxy[0]) * sx) / 896.0, (float(b_xyxy[2]) * sx) / 896.0
                y1n, y2n = (float(b_xyxy[1]) * sy) / 896.0, (float(b_xyxy[3]) * sy) / 896.0
                return [0.5 * (x1n + x2n), 0.5 * (y1n + y2n), max(1e-4, x2n - x1n), max(1e-4, y2n - y1n)]

            cat_records = []
            box_batch_list = []
            for cid, inst_list in cat_insts.items():
                inst_list.sort(key=lambda z: z[0], reverse=True)
                _, seed_gt, seed_xyxy = inst_list[0]
                gt_union = np.logical_or.reduce([z[1] for z in inst_list])
                is_multi = len(inst_list) >= 2
                gt_others = np.logical_or.reduce([z[1] for z in inst_list[1:]]) if is_multi else None

                c_pt, c_lb = InteractiveClicker(seed_gt).make_next_click(None)
                p1_lb = torch.tensor([[[float(c_pt[0, 0]) * sx, float(c_pt[0, 1]) * sy]]], device=device, dtype=torch.float32)
                l1_lb = torch.tensor([[int(c_lb[0])]], device=device, dtype=torch.int64)
                with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda"), cache_enabled=False):
                    m1_c, i1_c = model.decode_masks(emb2, hr_feats, points=(p1_lb, l1_lb), multimask_output=True)
                best_c = int(i1_c[0].argmax().item())
                m_stu_seed = unpad_mask_logits(m1_c[0, best_c : best_c + 1], nh, nw, h, w)[0]
                b_stu_seed = mask_to_bbox_xyxy(m_stu_seed)
                if b_stu_seed is None:
                    x0, y0 = float(c_pt[0, 0]), float(c_pt[0, 1])
                    b_stu_seed = np.array([max(0.0, x0 - 8.0), max(0.0, y0 - 8.0), min(float(w), x0 + 8.0), min(float(h), y0 + 8.0)], dtype=np.float32)

                box_batch_list.append(_to_cxcywh_lb(seed_xyxy))
                box_batch_list.append(_to_cxcywh_lb(b_stu_seed))
                cat_records.append((seed_gt, gt_union, is_multi, gt_others, m_stu_seed))

            n_ex = len(box_batch_list)
            ex_c_all = torch.tensor([box_batch_list], device=device, dtype=torch.float32)
            with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda"), cache_enabled=False):
                oe_all, hse_all = model.forward_grounding(
                    fpn2,
                    vf.expand(-1, n_ex, -1),
                    vm.expand(n_ex, -1),
                    boxes_cxcywh=ex_c_all,
                    box_labels=torch.ones((1, n_ex), dtype=torch.long, device=device),
                )
            _, _, pe_all, bxe_all = unpack_grounding_outputs(oe_all)

            def _dec_ex(idx_p: int) -> tuple[np.ndarray, np.ndarray]:
                pr_p = pe_all[idx_p]
                k35 = pr_p > 0.35
                if not k35.any():
                    z = np.zeros((h, w), dtype=bool)
                    return z, z
                k_i = torch.nonzero(k35, as_tuple=False).squeeze(-1)
                if len(k_i) > 25:
                    k_i = k_i[torch.topk(pr_p[k_i], 25).indices]
                with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda"), cache_enabled=False):
                    me, _ = model.decode_masks(
                        emb2, hr_feats,
                        boxes=bxe_all[idx_p, k_i] * 896.0,
                        raw_queries=hse_all[idx_p, k_i],
                        fused_feats=model.extract_fused_map(oe_all, prompt_idx=idx_p),
                        multimask_output=False,
                    )
                mb = unpad_mask_logits(me[:, 0], nh, nw, h, w)
                sc_i = pr_p[k_i].cpu().numpy()
                u35 = mb.any(axis=0)
                u50 = mb[sc_i > 0.50].any(axis=0) if (sc_i > 0.50).any() else np.zeros((h, w), dtype=bool)
                return u50, u35

            for ci, (seed_gt, gt_union, is_multi, gt_others, m_stu_seed) in enumerate(cat_records):
                ex_u50, ex_u35 = _dec_ex(2 * ci)
                cf_u50_raw, cf_u35_raw = _dec_ex(2 * ci + 1)
                for tau, u_ex, u_cf in ((0.50, ex_u50, np.logical_or(cf_u50_raw, m_stu_seed)), (0.35, ex_u35, np.logical_or(cf_u35_raw, m_stu_seed))):
                    for st_d, pm_u in ((ex_stats[tau], u_ex), (cfa_stats[tau], u_cf)):
                        st_d["all"].append(compute_iou(pm_u, gt_union))
                        if is_multi and gt_others is not None and gt_others.any():
                            st_d["multi"].append(compute_iou(pm_u, gt_union))
                            ns = compute_iou(pm_u & (~seed_gt), gt_others)
                            st_d["non_seed"].append(ns)
                            st_d["rec50"].append(100.0 if ns >= 50.0 else 0.0)

    def _pack_ex(st: dict) -> dict:
        return {
            f"t{tau:.2f}": {
                "num_prompts": len(d["all"]),
                "all_union_mIoU": round(float(np.mean(d["all"])), 2) if d["all"] else 0.0,
                "multi_union_mIoU": round(float(np.mean(d["multi"])), 2) if d["multi"] else 0.0,
                "non_seed_discovery_mIoU": round(float(np.mean(d["non_seed"])), 2) if d["non_seed"] else 0.0,
                "non_seed_R50": round(float(np.mean(d["rec50"])), 2) if d["rec50"] else 0.0,
            }
            for tau, d in st.items()
        }

    ex_out = _pack_ex(ex_stats)
    cfa_out = _pack_ex(cfa_stats)
    return {
        "det": run_coco_eval(coco_gt, det_t25, "bbox", img_ids),
        "seg": run_coco_eval(coco_gt, seg_t25, "segm", img_ids),
        "det_ranked_top100": run_coco_eval(coco_gt, det_ranked, "bbox", img_ids),
        "seg_ranked_top100": run_coco_eval(coco_gt, seg_ranked, "segm", img_ids),
        "exemplar_500": ex_out,
        "one_click_findall_500": cfa_out,
        "exemplar_mIoU_t50": ex_out["t0.50"]["all_union_mIoU"],
        "one_click_findall_mIoU_t50": cfa_out["t0.50"]["all_union_mIoU"],
    }


def eval_lvis_subset(
    model: EfficientViTSAM3Model,
    data_dir: Path,
    reader: LazyZipReader,
    tokenizer,
    device: str,
    amp_dtype: torch.dtype,
) -> dict[str, Any]:
    """Exact `lvis_v1_val2017_300img` (`Random(42)` stratified 300 imgs, `1,253` queries) segmentation mask union mIoU."""
    lvis_path = data_dir / "datasets" / "annotations" / "lvis_v1_val.json"
    val_zip_path = data_dir / "datasets" / "val2017.zip"
    if not lvis_path.exists() or not val_zip_path.exists():
        return {}
    lvis = json.loads(lvis_path.read_text())
    va_names = set(zipfile.ZipFile(val_zip_path).namelist())
    cat_meta = {c["id"]: {"prompt": c["name"].replace("_", " "), "freq": c["frequency"]} for c in lvis["categories"]}
    im2anns: dict[int, list[dict]] = defaultdict(list)
    for a in lvis["annotations"]:
        im2anns[a["image_id"]].append(a)

    valid_imgs, has_rare = [], []
    for im in lvis["images"]:
        fn = "val2017/" + im["coco_url"].split("/")[-1]
        if fn in va_names and im["id"] in im2anns:
            if any(cat_meta[a["category_id"]]["freq"] == "r" for a in im2anns[im["id"]]):
                has_rare.append((im, fn))
            else:
                valid_imgs.append((im, fn))

    rng = random.Random(42)
    rng.shuffle(has_rare)
    rng.shuffle(valid_imgs)
    eval_imgs = (has_rare[:150] + valid_imgs[: (300 - min(150, len(has_rare)))])[:300]

    needed_cids = sorted({a["category_id"] for im, _ in eval_imgs for a in im2anns[im["id"]]})
    txt_map: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda"), cache_enabled=False):
        for s in range(0, len(needed_cids), 64):
            c_sub = needed_cids[s : s + 64]
            tok = tokenizer([cat_meta[c]["prompt"] for c in c_sub], context_length=32).to(device)
            lf, lm = model.text_encoder.forward_tokens(tok)
            for j, c in enumerate(c_sub):
                txt_map[c] = (lf[:, j : j + 1], lm[j : j + 1])

    stats = {tau: {"all": [], "r": [], "c": [], "f": [], "rec50": []} for tau in (0.35, 0.50)}
    for im, fn in eval_imgs:
        rgb = reader.read_rgb(fn)
        h, w = rgb.shape[:2]
        cat_gt: dict[int, np.ndarray] = {}
        for a in im2anns[im["id"]]:
            m = decode_any_coco_seg(a.get("segmentation"), h, w)
            if m is not None and m.any():
                cid = a["category_id"]
                cat_gt[cid] = m if cid not in cat_gt else (cat_gt[cid] | m)
        if not cat_gt:
            continue
        cids_im = sorted(cat_gt.keys())
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=896)
        x_s = x_s.unsqueeze(0).to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda"), cache_enabled=False):
            fpn2, emb2, hr_feats = model.encode_vision(x_s)
            lf_im = torch.cat([txt_map[c][0] for c in cids_im], dim=1)
            lm_im = torch.cat([txt_map[c][1] for c in cids_im], dim=0)
            out, hs = model.forward_grounding(fpn2, lf_im, lm_im)
        _, _, probs, bx = unpack_grounding_outputs(out)

        for qi, cid in enumerate(cids_im):
            gt_u = cat_gt[cid]
            fr = cat_meta[cid]["freq"]
            # Decode once for tau=0.35 (superset of tau=0.50!)
            k35 = probs[qi] > 0.35
            if k35.any():
                k_i = torch.nonzero(k35, as_tuple=False).squeeze(-1)
                if len(k_i) > 25:
                    k_i = k_i[torch.topk(probs[qi, k_i], 25).indices]
                with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda"), cache_enabled=False):
                    pm, _ = model.decode_masks(
                        emb2, hr_feats,
                        boxes=bx[qi, k_i] * 896.0,
                        raw_queries=hs[qi, k_i],
                        fused_feats=model.extract_fused_map(out, prompt_idx=qi),
                        multimask_output=False,
                    )
                mb = unpad_mask_logits(pm[:, 0], nh, nw, h, w)
                sc_i = probs[qi, k_i].cpu().numpy()
                u35 = mb.any(axis=0)
                u50 = mb[sc_i > 0.50].any(axis=0) if (sc_i > 0.50).any() else np.zeros((h, w), dtype=bool)
            else:
                u35 = np.zeros((h, w), dtype=bool)
                u50 = u35
            for tau, um in ((0.35, u35), (0.50, u50)):
                iou_v = compute_iou(um, gt_u)
                stats[tau]["all"].append(iou_v)
                stats[tau][fr].append(iou_v)
                stats[tau]["rec50"].append(100.0 if iou_v >= 50.0 else 0.0)

    out_d = {
        f"t{tau:.2f}": {
            "overall_mIoU": round(float(np.mean(d["all"])), 2),
            "rare_mIoU": round(float(np.mean(d["r"])), 2),
            "common_mIoU": round(float(np.mean(d["c"])), 2),
            "frequent_mIoU": round(float(np.mean(d["f"])), 2),
            "recall_at_50": round(float(np.mean(d["rec50"])), 2),
            "counts": {"all": len(d["all"]), "r": len(d["r"]), "c": len(d["c"]), "f": len(d["f"])},
        }
        for tau, d in stats.items()
    }
    return out_d


def eval_refcoco(
    model: EfficientViTSAM3Model,
    coco_gt: COCO,
    data_dir: Path,
    reader: LazyZipReader,
    tokenizer,
    device: str,
    amp_dtype: torch.dtype,
    max_refs: int = 500,
) -> dict[str, Any]:
    """Exact `refcoco_val_500refs` (`Random(42)` shuffled 500 val refs) segmentation mask `top1_mIoU` & `cIoU`."""
    rp = data_dir / "datasets" / "refcoco" / "refcoco" / "refs(unc).p"
    inst_p = data_dir / "datasets" / "refcoco" / "refcoco" / "instances.json"
    tr_zip = data_dir / "datasets" / "train2017.zip"
    if not rp.exists() or not inst_p.exists() or not tr_zip.exists():
        return {}
    refs = pickle.load(open(rp, "rb"))
    ref_inst = json.loads(inst_p.read_text())
    ann_by_id = {a["id"]: a for a in ref_inst["annotations"]}
    tr_reader = LazyZipReader(str(tr_zip))

    val_refs = [r for r in refs if r["split"] == "val" and r["ann_id"] in ann_by_id and r.get("sentences")]
    random.Random(42).shuffle(val_refs)
    eval_refs = val_refs[:max_refs]
    refs_by_img: dict[int, list[tuple[str, dict]]] = defaultdict(list)
    for r in eval_refs:
        refs_by_img[r["image_id"]].append((r["sentences"][0]["sent"].strip().lower(), ann_by_id[r["ann_id"]]))

    top1_ious, u35_ious = [], []
    top1_inter, top1_union = 0.0, 0.0
    for img_id, q_list in refs_by_img.items():
        rgb = tr_reader.read_rgb(f"train2017/{img_id:012d}.jpg")
        h, w = rgb.shape[:2]
        sents = [q[0] for q in q_list]
        gts = [decode_any_coco_seg(q[1].get("segmentation"), h, w) for q in q_list]
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=896)
        x_s = x_s.unsqueeze(0).to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda"), cache_enabled=False):
            fpn2, emb2, hr_feats = model.encode_vision(x_s)
            tok = tokenizer(sents, context_length=32).to(device)
            lf, lm = model.text_encoder.forward_tokens(tok)
            out, hs = model.forward_grounding(fpn2, lf, lm)
        _, _, probs, bx = unpack_grounding_outputs(out)

        for qi, gt_m in enumerate(gts):
            if gt_m is None or not gt_m.any():
                continue
            top_i = int(probs[qi].argmax().item())
            k35_idx = torch.nonzero(probs[qi] > 0.35, as_tuple=False).squeeze(-1)
            if len(k35_idx) > 15:
                k35_idx = k35_idx[torch.topk(probs[qi, k35_idx], 15).indices]
            q_ids = sorted(set(k35_idx.tolist()) | {top_i})
            q_t = torch.tensor(q_ids, device=device, dtype=torch.long)
            with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda"), cache_enabled=False):
                pm, _ = model.decode_masks(
                    emb2, hr_feats,
                    boxes=bx[qi, q_t] * 896.0,
                    raw_queries=hs[qi, q_t],
                    fused_feats=model.extract_fused_map(out, prompt_idx=qi),
                    multimask_output=False,
                )
            mb = unpad_mask_logits(pm[:, 0], nh, nw, h, w)
            top_pos = q_ids.index(top_i)
            m_top = mb[top_pos]
            sc_sub = probs[qi, q_t].cpu().numpy()
            m_u35 = mb[sc_sub > 0.35].any(axis=0) if (sc_sub > 0.35).any() else m_top
            top1_ious.append(compute_iou(m_top, gt_m))
            top1_inter += float(np.logical_and(m_top, gt_m).sum())
            top1_union += float(np.logical_or(m_top, gt_m).sum())
            u35_ious.append(compute_iou(m_u35, gt_m))

    return {
        "num_refs": len(top1_ious),
        "top1_mIoU": round(float(np.mean(top1_ious)), 2) if top1_ious else 0.0,
        "top1_cIoU": round(100.0 * top1_inter / max(1.0, top1_union), 2),
        "top1_Pr50": round(float(np.mean([100.0 if v >= 50.0 else 0.0 for v in top1_ious])), 2) if top1_ious else 0.0,
        "union_t35_mIoU": round(float(np.mean(u35_ious)), 2) if u35_ious else 0.0,
    }


def bench_latency_v2(model: EfficientViTSAM3Model, tokenizer, device: str, amp_dtype: torch.dtype, runs: int = 30) -> dict[str, Any]:
    """Measure per-component inference latency (ms), multi-object scaling (`K=1..100`), and peak VRAM (MB)."""
    x = torch.randn(1, 3, 896, 896, device=device)
    tok = tokenizer(["person"], context_length=32).to(device)
    pt = (torch.tensor([[[448.0, 448.0]]], device=device), torch.ones((1, 1), device=device, dtype=torch.int64))
    bx = torch.tensor([[100.0, 100.0, 400.0, 400.0]], device=device)

    def _sync():
        if device == "cuda":
            torch.cuda.synchronize()

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda"), cache_enabled=False):
        for _ in range(5):
            fpn2, emb2, hrs = model.encode_vision(x)
            lf, lm = model.text_encoder.forward_tokens(tok)
            out, hs = model.forward_grounding(fpn2, lf, lm)
            f_map0 = model.extract_fused_map(out, prompt_idx=0)
            model.decode_masks(emb2, hrs, points=pt, multimask_output=True)
            model.decode_masks(emb2, hrs, boxes=bx, raw_queries=hs[0, :1], fused_feats=f_map0, multimask_output=False)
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
        many_obj_ms = {}
        for k_obj in (1, 5, 10, 25, 50, 100):
            bx_k = bx.repeat(k_obj, 1)
            q_k = hs[0, :k_obj]
            many_obj_ms[f"K={k_obj}"] = _time(lambda bx_k=bx_k, q_k=q_k: model.decode_masks(emb2, hrs, boxes=bx_k, raw_queries=q_k, fused_feats=f_map0, multimask_output=False))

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
    parser.add_argument("--data_dir", type=str, default=AUTO_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=AUTO_REPOS_DIR)
    parser.add_argument("--ckpt", type=str, default=os.path.join(AUTO_DATA_DIR, "checkpoints/efficientvit_sam3.pt"))
    parser.add_argument("--saco_dir", type=str, default=os.path.join(AUTO_DATA_DIR, "datasets/saco_gold"))
    parser.add_argument("--out_json", type=str, default=os.path.join(AUTO_DATA_DIR, "results/eval_efficientvit_sam3.json"))
    parser.add_argument("--saco_out_json", type=str, default=os.path.join(AUTO_DATA_DIR, "results/eval_saco_gold.json"))
    parser.add_argument("--num_coco_imgs", type=int, default=500)
    parser.add_argument("--num_interactive_imgs", type=int, default=1000)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    data_dir = Path(args.data_dir)
    os.environ["HF_HOME"] = str(data_dir / "checkpoints" / "openclip_cache")
    ensure_repo_paths(args.repos_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    tokenizer = build_sam3_tokenizer(args.repos_dir)
    model, ck = load_efficientvit_sam3(args.ckpt, repos_dir=args.repos_dir, device=device, eval_mode=True)
    num_enc = int(ck.get("num_enc_layers", 6))
    num_dec = int(ck.get("num_dec_layers", 6))

    coco_gt = COCO(str(data_dir / "datasets" / "annotations" / "instances_val2017.json"))
    all_val_ids = sorted(coco_gt.getImgIds())
    img_ids_500 = all_val_ids[: args.num_coco_imgs]
    img_ids_int = all_val_ids[: args.num_interactive_imgs]
    reader = LazyZipReader(str(data_dir / "datasets" / "val2017.zip"))

    t0 = time.perf_counter()
    results: dict[str, Any] = {
        "model": "EfficientViTSAM3Model",
        "ckpt": str(args.ckpt),
        "img_size": 896,
        "detr_layers": f"{num_enc}E/{num_dec}D",
        "text_encoder": "12L_SVD192",
        "num_coco_imgs": len(img_ids_500),
        "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
    }
    results["interactive_coco"] = eval_interactive_coco(model, coco_gt, reader, img_ids_int, device, amp_dtype, max_instances=None)
    print("Interactive COCO:", results["interactive_coco"], flush=True)
    results["hqseg"] = eval_hqseg(model, data_dir, device, amp_dtype)
    print("HQSeg:", results["hqseg"], flush=True)
    results["coco_concept"] = eval_coco_concept(model, coco_gt, reader, img_ids_500, tokenizer, device, amp_dtype)
    print("COCO Concept & Exemplar:", results["coco_concept"], flush=True)
    results["lvis_v1_val2017_300img"] = eval_lvis_subset(model, data_dir, reader, tokenizer, device, amp_dtype)
    print("LVIS 300-img:", results["lvis_v1_val2017_300img"], flush=True)
    results["refcoco_val_500refs"] = eval_refcoco(model, coco_gt, data_dir, reader, tokenizer, device, amp_dtype)
    print("RefCOCO 500-ref:", results["refcoco_val_500refs"], flush=True)
    results["latency"] = bench_latency_v2(model, tokenizer, device, amp_dtype)
    print("Latency:", results["latency"], flush=True)

    saco_dir = Path(args.saco_dir)
    if (saco_dir / "annotations").exists():
        from v2_diag_rec_vs_loc import eval_saco_split_v2

        saco_out: dict[str, Any] = {}
        # Select single operating threshold `tau*` strictly on disjoint `sa1b_dev` (zero test-set peeking!)
        tau_star = 0.50
        if (saco_dir / "annotations" / "sa1b_dev_a.json").exists():
            dev_saco = eval_saco_split_v2(
                model, tokenizer, saco_dir, "sa1b_dev", "sa1b", device, amp_dtype,
                use_fused=True, cal=None, eval_thresholds=(0.30, 0.35, 0.40, 0.45, 0.50),
            )
            best_k = max(dev_saco["by_threshold"].items(), key=lambda kv: kv[1]["cgF1"])[0]
            tau_star = float(best_k[1:])
            saco_out["sa1b_dev_calibration"] = {"selected_tau": tau_star, **dev_saco}
            print(f"SA-Co sa1b_dev selected tau*={tau_star:.2f}:", dev_saco["by_threshold"][best_k], flush=True)

        eval_thrs = (0.50,) if abs(tau_star - 0.50) < 1e-6 else (0.50, tau_star)
        for split_name, img_sub in (("sa1b_test", "sa1b"), ("attributes_test", "metaclip"), ("metaclip_test", "metaclip")):
            if (saco_dir / "annotations" / f"{split_name}_a.json").exists():
                saco_out[split_name] = eval_saco_split_v2(
                    model, tokenizer, saco_dir, split_name, img_sub, device, amp_dtype,
                    use_fused=True, cal=None, eval_thresholds=eval_thrs,
                )
                print(f"SA-Co {split_name}:", saco_out[split_name], flush=True)
        if saco_out:
            results["saco_gold"] = saco_out
            sp = Path(args.saco_out_json)
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_text(json.dumps(saco_out, indent=2))

    results["eval_seconds"] = round(time.perf_counter() - t0, 1)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(f"Saved protocol-matched evaluation JSON to {out_p}", flush=True)


if __name__ == "__main__":
    main()
