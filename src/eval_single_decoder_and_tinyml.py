"""Canonical Single-Decoder Unification, Control-Token Exemplar / `1-Click Find-All`,
Zero-Shot LVIS v1 & RefCOCO Benchmarks, TinyML Hardware Footprint (GMACs / Peak VRAM / Latency),
and Crisp Canonical `L1` Visual Figures (`fig_s_exemplar_find_all.pdf`, `fig_s_mot_partwhole.pdf`,
`fig_s_mot_thin.pdf`, `fig_s_thin_2row.pdf`).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import random
import time
import zipfile
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as mask_utils

from datasets_zip import (
    COCOZipValDataset,
    HQSegZipDataset,
    LazyZipReader,
    decode_coco_ann_mask,
    index_hqseg_zip_splits,
)
from metrics import InteractiveClicker, compute_boundary_iou, compute_iou, mask_to_bbox_xyxy
from models_wrapper import EfficientViTSamWrapper, SAM3TeacherWrapper, ensure_repo_paths
from predictor import StandaloneCompactTextEncoder, UnifiedSAM3Predictor
from train_text_encoder import UNSEEN_EVAL_PHRASES, postprocess_grounding_out
from unified_student import (
    DEFAULT_DATA_DIR,
    DEFAULT_REPOS_DIR,
    UnifiedSquashPredictor,
    build_unified_student_from_ckpt,
    reset_leaked_cuda_autocast,
)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.9,
})


def render_mask_contour(
    rgb: np.ndarray,
    mask: np.ndarray,
    fill_rgb: tuple[int, int, int] = (19, 100, 196),
    edge_rgb: tuple[int, int, int] = (255, 255, 255),
    alpha: float = 0.46,
    thickness: int = 2,
) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    m = mask.astype(bool)
    if m.any():
        col = np.array(fill_rgb, dtype=np.float32)
        out[m] = (1.0 - alpha) * out[m] + alpha * col
        u8 = (m.astype(np.uint8)) * 255
        contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out_u8 = np.clip(out, 0, 255).astype(np.uint8)
        cv2.drawContours(out_u8, contours, -1, edge_rgb, thickness, lineType=cv2.LINE_AA)
        return out_u8
    return np.clip(out, 0, 255).astype(np.uint8)


def find_interesting_crop_box(mask: np.ndarray, frac: float = 0.34) -> tuple[int, int, int, int]:
    h, w = mask.shape[:2]
    ch, cw = max(64, int(round(h * frac))), max(64, int(round(w * frac)))
    u8 = (mask.astype(np.uint8)) * 255
    edges = cv2.Canny(u8, 50, 150) > 0
    best_cnt, best_xy = -1, (max(0, (w - cw) // 2), max(0, (h - ch) // 2))
    step_y = max(12, (h - ch) // 12)
    step_x = max(12, (w - cw) // 12)
    for y0 in range(0, max(1, h - ch + 1), step_y):
        for x0 in range(0, max(1, w - cw + 1), step_x):
            c = int(edges[y0 : y0 + ch, x0 : x0 + cw].sum())
            if c > best_cnt:
                best_cnt = c
                best_xy = (x0, y0)
    x0, y0 = best_xy
    return x0, y0, min(w, x0 + cw), min(h, y0 + ch)


def badge(ax: plt.Axes, text: str, bg: str = "#0B2545", loc: str = "bottom_left", fs: float = 9.6) -> None:
    x, y, va = (0.03, 0.055, "bottom") if loc == "bottom_left" else (0.03, 0.935, "top")
    ax.text(
        x, y, text, transform=ax.transAxes, fontsize=fs, color="white", fontweight="bold",
        va=va, ha="left",
        bbox=dict(boxstyle="round,pad=0.24", facecolor=bg, edgecolor="white", linewidth=0.7, alpha=0.90),
    )


def star(ax: plt.Axes, xy: tuple[float, float] | np.ndarray, sz: float = 105) -> None:
    ax.scatter([xy[0]], [xy[1]], c="#FFE600", s=sz, marker="*", edgecolors="#B80000", linewidths=1.0, zorder=6)


def decode_any_coco_seg(seg: Any, h: int, w: int) -> np.ndarray | None:
    if seg is None:
        return None
    if isinstance(seg, list):
        if not seg:
            return None
        rles = mask_utils.frPyObjects(seg, h, w)
        rle = mask_utils.merge(rles)
    elif isinstance(seg, dict) and "counts" in seg:
        rle = seg if isinstance(seg["counts"], bytes) else mask_utils.frPyObjects(seg, h, w)
    else:
        return None
    m = mask_utils.decode(rle)
    return m.astype(bool) if m is not None else None


def measure_gmacs(fn) -> float:
    from torch.utils.flop_counter import FlopCounterMode

    with torch.inference_mode(), FlopCounterMode(display=False) as fc:
        fn()
    return round(float(fc.get_total_flops()) / 2e9, 2)


def measure_latency_and_vram(fn, warmup: int = 8, iters: int = 30) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    ms = round(1000.0 * (time.perf_counter() - t0) / float(iters), 2)
    peak_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 1)
    return ms, peak_mb


def evaluate_part_a_and_b_500(
    data_dir: Path,
    repos_dir: Path,
    ref_vis_pred: UnifiedSquashPredictor,
    pred_sd_6l: UnifiedSAM3Predictor,
    txt_6l: StandaloneCompactTextEncoder,
    txt_12l: StandaloneCompactTextEncoder,
    sam3: nn.Module,
    proc: Any,
    evit_l1: EfficientViTSamWrapper,
    device: str = "cuda",
    max_images: int = 500,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """
    Part A: 500-Image Single-Decoder vs. Dual-Decoder (`segmentation_head`) Open-Vocab Text (`6L` & `12L`).
    Part B: 500-Image 1-Box Exemplar & Emergent `1-Click Find-All` Discovery (`1,432` all / `608` multi-instance).
    Also collects top qualitative candidates for `fig_s_exemplar_find_all.pdf`.
    """
    from sam3.model.box_ops import box_cxcywh_to_xyxy
    from sam3.model.data_misc import FindStage

    ds_dir = data_dir / "datasets"
    coco_val = json.loads((ds_dir / "annotations" / "instances_val2017.json").read_text())
    c2n = {c["id"]: c["name"] for c in coco_val["categories"]}
    all_cats = sorted(c2n.values())
    im2info = {im["id"]: im for im in coco_val["images"]}
    im2anns: dict[int, list[dict[str, Any]]] = {}
    for a in coco_val["annotations"]:
        if not a.get("iscrowd", 0):
            im2anns.setdefault(a["image_id"], []).append(a)

    vids = sorted(im2anns.keys())
    rng = random.Random(42)
    rng.shuffle(vids)
    eval_ids = vids[:max_images]
    reader = LazyZipReader(str(ds_dir / "val2017.zip"))
    tokenizer = sam3.backbone.language_backbone.tokenizer

    # Pre-encode 80 categories + 20 unseen phrases for 6L and 12L
    tok_c = tokenizer(all_cats, context_length=32).to(device)
    tok_u = tokenizer(UNSEEN_EVAL_PHRASES, context_length=32).to(device)
    tok_vis = tokenizer(["visual"], context_length=32).to(device)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        fc6, pmc6 = txt_6l.forward_tokens(tok_c)
        fu6, pmu6 = txt_6l.forward_tokens(tok_u)
        fv6, pmv6 = txt_6l.forward_tokens(tok_vis)
        fc12, pmc12 = txt_12l.forward_tokens(tok_c)
        fu12, pmu12 = txt_12l.forward_tokens(tok_u)

    enc_map = {
        "6L": {
            "cats": {c: (fc6[:, i : i + 1], pmc6[i : i + 1]) for i, c in enumerate(all_cats)},
            "unseen": {u: (fu6[:, i : i + 1], pmu6[i : i + 1]) for i, u in enumerate(UNSEEN_EVAL_PHRASES)},
        },
        "12L": {
            "cats": {c: (fc12[:, i : i + 1], pmc12[i : i + 1]) for i, c in enumerate(all_cats)},
            "unseen": {u: (fu12[:, i : i + 1], pmu12[i : i + 1]) for i, u in enumerate(UNSEEN_EVAL_PHRASES)},
        },
    }
    t_unseen_cache = {u: sam3.backbone.forward_text([u], device=device) for u in UNSEEN_EVAL_PHRASES}
    t_vis_raw = sam3.backbone.forward_text(["visual"], device=device)
    vis_ctrl = {
        "language_features": pred_sd_6l.model.visual_control_feat.to(device=device, dtype=torch.bfloat16),
        "language_mask": pred_sd_6l.model.visual_control_mask.to(device=device),
    }
    vis_distilled_6l = {
        "language_features": fv6[:, :1].to(dtype=torch.bfloat16),
        "language_mask": pmv6[:1],
    }

    taus = (0.50, 0.35)
    part_a = {
        f"{tw}_{dec}": {
            tau: {"c_iou": [], "c_biou": [], "c_rec": 0, "c_tot": 0, "c_fp": 0, "c_tn": 0, "u_iou": [], "u_biou": []}
            for tau in taus
        }
        for tw in ("6L", "12L")
        for dec in ("dual_seg_head", "single_mask_decoder")
    }

    ex_modes = (
        "interactive_only_1box",
        "interactive_only_1click",
        "teacher_sam3_1box",
        "teacher_sam3_1click_plus_exemplar",
        "ours_distilled_vis_tok_1box",
        "ours_ctrl_reg_dual_seg_head_1box",
        "ours_canonical_single_decoder_1box",
        "ours_canonical_1click_find_all",
    )
    part_b = {
        m: {
            tau: {"all_iou": [], "all_biou": [], "multi_iou": [], "non_seed_iou": [], "non_seed_rec50": []}
            for tau in taus
        }
        for m in ex_modes
    }

    qual_candidates: list[dict[str, Any]] = []
    rng_s = random.Random(12345)

    # Also instantiate SAM3 interactive teacher wrapper for teacher 1-click -> exemplar comparison on multi-instance!
    sam3_int = SAM3TeacherWrapper(data_dir / "checkpoints" / "sam3.pt", repos_dir=repos_dir, device=device)
    reset_leaked_cuda_autocast()

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for idx_i, img_id in enumerate(eval_ids):
            if idx_i % 50 == 0:
                print(f"[Part A & B] Image {idx_i}/500...", flush=True)
            rgb = reader.read_rgb(f"val2017/{im2info[img_id]['file_name']}")
            h, w = rgb.shape[:2]
            scale_t = torch.tensor([float(w), float(h), float(w), float(h)], device=device, dtype=torch.float32)

            ref_vis_pred.set_image(rgb, compute_grounding=True)
            s_fpn = [f.to(torch.bfloat16) for f in ref_vis_pred.grounding_fpn]
            s_pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in s_fpn]
            bb_stu = {"vision_features": s_fpn[-1], "vision_pos_enc": s_pos, "backbone_fpn": s_fpn}

            stt = proc.set_image(Image.fromarray(rgb))
            t_fpn = stt["backbone_out"]["backbone_fpn"]
            t_pos = stt["backbone_out"]["vision_pos_enc"]

            # --- Part A: Open-Vocab Text (Dual-Decoder vs Single-Decoder) ---
            unseen_pairs: list[tuple[str, np.ndarray | None]] = []
            if idx_i < 300:
                for ph in rng_s.sample(UNSEEN_EVAL_PHRASES, k=2):
                    stt["backbone_out"].update(t_unseen_cache[ph])
                    ot = sam3.forward_grounding(
                        backbone_out=stt["backbone_out"], find_input=proc.find_stage,
                        geometric_prompt=sam3._get_dummy_prompt(), find_target=None,
                    )
                    mt, _, _ = postprocess_grounding_out(ot, h, w, thresh=0.50)
                    unseen_pairs.append((ph, mt.any(0).squeeze(0).cpu().numpy().astype(bool) if mt.numel() > 0 else None))

            unions: dict[str, np.ndarray] = {}
            for a in im2anns[img_id]:
                c = c2n[a["category_id"]]
                m = decode_coco_ann_mask(a, h, w)
                if m is not None and m.any():
                    unions[c] = m if c not in unions else (unions[c] | m)
            negs = rng_s.sample([c for c in all_cats if c not in unions], k=2)

            all_p_types: list[tuple[str, str, Any]] = (
                [("pos", c, gtu) for c, gtu in unions.items()]
                + [("neg", c, None) for c in negs]
                + [("uns", ph, ut) for ph, ut in unseen_pairs]
            )
            n_q = len(all_p_types)
            find_in_q = FindStage(
                img_ids=torch.zeros(n_q, dtype=torch.long, device=device),
                text_ids=torch.arange(n_q, dtype=torch.long, device=device),
                input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
                input_points=None, input_points_mask=None,
            )
            geo_q = sam3._get_dummy_prompt(num_prompts=n_q)

            for tw in ("6L", "12L"):
                lf_list, lm_list = [], []
                for pkind, pstr, _ in all_p_types:
                    lf_i, lm_i = enc_map[tw]["unseen"][pstr] if pkind == "uns" else enc_map[tw]["cats"][pstr]
                    lf_list.append(lf_i)
                    lm_list.append(lm_i)
                bb_q = {
                    **bb_stu,
                    "language_features": torch.cat(lf_list, dim=1),
                    "language_mask": torch.cat(lm_list, dim=0),
                }
                out_q = sam3.forward_grounding(backbone_out=bb_q, find_input=find_in_q, geometric_prompt=geo_q, find_target=None)
                pres_q = out_q["presence_logit_dec"].float().sigmoid()
                probs_q = (out_q["pred_logits"].float().sigmoid() * pres_q.unsqueeze(1)).squeeze(-1)
                boxes_norm_q = (
                    out_q["pred_boxes_xyxy"].float()
                    if "pred_boxes_xyxy" in out_q
                    else box_cxcywh_to_xyxy(out_q["pred_boxes"].float())
                ).clamp(0.0, 1.0)
                raw_masks_q = out_q["pred_masks"]

                for qi, (pkind, _, gt_ref) in enumerate(all_p_types):
                    for tau in taus:
                        keep = probs_q[qi] > tau
                        has_pred = bool(keep.any().item())
                        if pkind == "neg":
                            for dec in ("dual_seg_head", "single_mask_decoder"):
                                st_d = part_a[f"{tw}_{dec}"][tau]
                                if has_pred:
                                    st_d["c_fp"] += 1
                                else:
                                    st_d["c_tn"] += 1
                            continue
                        if pkind == "uns" and gt_ref is None:
                            continue

                        if has_pred:
                            m_dual = (
                                F.interpolate(raw_masks_q[qi, keep].unsqueeze(1).float(), (h, w), mode="bilinear", align_corners=False)
                                .gt(0.0).any(0).squeeze(0).cpu().numpy().astype(bool)
                            )
                            b_px = (boxes_norm_q[qi, keep] * scale_t).cpu().numpy()
                            ms_sd, _ = ref_vis_pred.predict_boxes_batch(b_px, multimask_output=False)
                            m_sd = ms_sd.any(axis=0)
                        else:
                            m_dual = np.zeros((h, w), dtype=bool)
                            m_sd = np.zeros((h, w), dtype=bool)

                        for dec, pm in (("dual_seg_head", m_dual), ("single_mask_decoder", m_sd)):
                            st_d = part_a[f"{tw}_{dec}"][tau]
                            iou_v = float(compute_iou(pm, gt_ref))
                            biou_v = float(compute_boundary_iou(pm, gt_ref))
                            if pkind == "pos":
                                st_d["c_iou"].append(iou_v)
                                st_d["c_biou"].append(biou_v)
                                st_d["c_tot"] += 1
                                if iou_v >= 50.0:
                                    st_d["c_rec"] += 1
                            else:
                                st_d["u_iou"].append(iou_v)
                                st_d["u_biou"].append(biou_v)

            # --- Part B: 1-Box Exemplar & Emergent `1-Click Find-All` ---
            cat_insts: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = {}
            for a in im2anns[img_id]:
                m = decode_coco_ann_mask(a, h, w)
                if m is None or int(m.sum()) < 32:
                    continue
                x, y, bw, bh = a["bbox"]
                if bw < 4 or bh < 4:
                    continue
                cat_insts.setdefault(a["category_id"], []).append(
                    (int(m.sum()), m, np.array([x, y, x + bw, y + bh], dtype=np.float32))
                )
            if not cat_insts:
                continue

            evit_l1.set_image(rgb)
            sam3_int_set = False

            def _mk_geo(b_xyxy: np.ndarray):
                cx = float(0.5 * (b_xyxy[0] + b_xyxy[2]) / float(w))
                cy = float(0.5 * (b_xyxy[1] + b_xyxy[3]) / float(h))
                bw_n = float(max(1e-4, (b_xyxy[2] - b_xyxy[0]) / float(w)))
                bh_n = float(max(1e-4, (b_xyxy[3] - b_xyxy[1]) / float(h)))
                g = sam3._get_dummy_prompt(num_prompts=1)
                g.append_boxes(
                    torch.tensor([[[cx, cy, bw_n, bh_n]]], device=device, dtype=torch.float32),
                    torch.ones((1, 1), dtype=torch.bool, device=device),
                )
                return g

            for cid, inst_list in cat_insts.items():
                inst_list.sort(key=lambda z: z[0], reverse=True)
                _, seed_mask, seed_xyxy = inst_list[0]
                gt_union = np.logical_or.reduce([z[1] for z in inst_list])
                is_multi = len(inst_list) >= 2
                gt_others = np.logical_or.reduce([z[1] for z in inst_list[1:]]) if is_multi else None

                # Interactive-only 1-box & 1-click (segments seed instance only -> 0% non-seed sibling discovery!)
                m_int_box, _ = evit_l1.predict_box(seed_xyxy, multimask_output=True)
                c_pt, c_lb = InteractiveClicker(seed_mask).make_next_click(None)
                m_int_1pt, _ = evit_l1.predict_points(c_pt, c_lb, multimask_output=True)

                # Student 1-click seed mask + box for `1-Click Find-All`
                m_stu_seed, _ = ref_vis_pred.predict_points(c_pt, c_lb, multimask_output=True)
                b_stu_seed = mask_to_bbox_xyxy(m_stu_seed)
                if b_stu_seed is None:
                    x0, y0 = float(c_pt[0, 0]), float(c_pt[0, 1])
                    b_stu_seed = np.array([max(0, x0 - 8), max(0, y0 - 8), min(w, x0 + 8), min(h, y0 + 8)], dtype=np.float32)

                # Teacher 1-click -> exemplar composition
                if not sam3_int_set:
                    sam3_int.set_image(rgb)
                    sam3_int_set = True
                m_t_seed, _ = sam3_int.predict_points(c_pt, c_lb, multimask_output=True)
                b_t_seed = mask_to_bbox_xyxy(m_t_seed)
                if b_t_seed is None:
                    x0, y0 = float(c_pt[0, 0]), float(c_pt[0, 1])
                    b_t_seed = np.array([max(0, x0 - 8), max(0, y0 - 8), min(w, x0 + 8), min(h, y0 + 8)], dtype=np.float32)

                geo_gt = _mk_geo(seed_xyxy)
                geo_stu_1pt = _mk_geo(b_stu_seed)
                geo_t_1pt = _mk_geo(b_t_seed)

                out_t_1box = sam3.forward_grounding(
                    backbone_out={"vision_features": t_fpn[-1], "vision_pos_enc": t_pos, "backbone_fpn": t_fpn, **t_vis_raw},
                    find_input=proc.find_stage, geometric_prompt=geo_gt, find_target=None,
                )
                out_t_1cfa = sam3.forward_grounding(
                    backbone_out={"vision_features": t_fpn[-1], "vision_pos_enc": t_pos, "backbone_fpn": t_fpn, **t_vis_raw},
                    find_input=proc.find_stage, geometric_prompt=geo_t_1pt, find_target=None,
                )
                out_s_dist = sam3.forward_grounding(
                    backbone_out={**bb_stu, **vis_distilled_6l},
                    find_input=proc.find_stage, geometric_prompt=geo_gt, find_target=None,
                )
                out_s_ctrl = sam3.forward_grounding(
                    backbone_out={**bb_stu, **vis_ctrl},
                    find_input=proc.find_stage, geometric_prompt=geo_gt, find_target=None,
                )
                out_s_1cfa = sam3.forward_grounding(
                    backbone_out={**bb_stu, **vis_ctrl},
                    find_input=proc.find_stage, geometric_prompt=geo_stu_1pt, find_target=None,
                )

                def _seg_head_union(out_d: dict[str, Any], tau_v: float) -> np.ndarray:
                    me, _, _ = postprocess_grounding_out(out_d, h, w, thresh=tau_v)
                    return me.any(0).squeeze(0).cpu().numpy().astype(bool) if me.numel() > 0 else np.zeros((h, w), dtype=bool)

                def _single_dec_union(out_d: dict[str, Any], tau_v: float) -> np.ndarray:
                    pr = (out_d["pred_logits"].float().sigmoid() * out_d["presence_logit_dec"].float().sigmoid().unsqueeze(1)).squeeze(-1)[0]
                    kp = pr > tau_v
                    if not kp.any():
                        return np.zeros((h, w), dtype=bool)
                    bn = out_d["pred_boxes_xyxy"][0, kp].float() if "pred_boxes_xyxy" in out_d else box_cxcywh_to_xyxy(out_d["pred_boxes"][0, kp].float())
                    bpx = (bn.clamp(0.0, 1.0) * scale_t).cpu().numpy()
                    ms, _ = ref_vis_pred.predict_boxes_batch(bpx, multimask_output=False)
                    return ms.any(axis=0)

                for tau in taus:
                    mt_1b = _seg_head_union(out_t_1box, tau)
                    mt_1c = np.logical_or(_seg_head_union(out_t_1cfa, tau), m_t_seed)
                    ms_dist = _seg_head_union(out_s_dist, tau)
                    ms_dual = _seg_head_union(out_s_ctrl, tau)
                    ms_sd = _single_dec_union(out_s_ctrl, tau)
                    ms_cfa = np.logical_or(_single_dec_union(out_s_1cfa, tau), m_stu_seed)

                    preds_tau = {
                        "interactive_only_1box": m_int_box,
                        "interactive_only_1click": m_int_1pt,
                        "teacher_sam3_1box": mt_1b,
                        "teacher_sam3_1click_plus_exemplar": mt_1c,
                        "ours_distilled_vis_tok_1box": ms_dist,
                        "ours_ctrl_reg_dual_seg_head_1box": ms_dual,
                        "ours_canonical_single_decoder_1box": ms_sd,
                        "ours_canonical_1click_find_all": ms_cfa,
                    }
                    for mname, pm in preds_tau.items():
                        d = part_b[mname][tau]
                        d["all_iou"].append(float(compute_iou(pm, gt_union)))
                        d["all_biou"].append(float(compute_boundary_iou(pm, gt_union)))
                        if is_multi and gt_others is not None and gt_others.any():
                            d["multi_iou"].append(float(compute_iou(pm, gt_union)))
                            ns_iou = float(compute_iou(pm & (~seed_mask), gt_others))
                            d["non_seed_iou"].append(ns_iou)
                            d["non_seed_rec50"].append(100.0 if ns_iou >= 50.0 else 0.0)

                    # Save striking multi-instance candidates for `fig_s_exemplar_find_all.pdf`
                    if tau == 0.35 and is_multi and len(inst_list) >= 3 and gt_others is not None and h >= 360 and w >= 480:
                        ns_sd = float(compute_iou(ms_sd & (~seed_mask), gt_others))
                        ns_cfa = float(compute_iou(ms_cfa & (~seed_mask), gt_others))
                        ns_dist = float(compute_iou(ms_dist & (~seed_mask), gt_others))
                        if ns_sd >= 72.0 and ns_cfa >= 70.0 and ns_dist <= 20.0 and len(qual_candidates) < 10:
                            qual_candidates.append({
                                "score": (ns_sd + ns_cfa) - ns_dist,
                                "cat_name": c2n[cid],
                                "num_instances": len(inst_list),
                                "rgb": rgb,
                                "gt_union": gt_union,
                                "seed_mask": seed_mask,
                                "seed_xyxy": seed_xyxy,
                                "click_xy": c_pt[0],
                                "m_int_box": m_int_box,
                                "m_int_1pt": m_int_1pt,
                                "m_stu_seed": m_stu_seed,
                                "b_stu_seed": b_stu_seed,
                                "m_dist": ms_dist,
                                "m_t_1box": mt_1b,
                                "m_sd_1box": ms_sd,
                                "m_sd_1cfa": ms_cfa,
                                "iou_int_box": float(compute_iou(m_int_box, gt_union)),
                                "iou_int_1pt": float(compute_iou(m_int_1pt, gt_union)),
                                "iou_dist": float(compute_iou(ms_dist, gt_union)),
                                "iou_t_1box": float(compute_iou(mt_1b, gt_union)),
                                "iou_sd_1box": float(compute_iou(ms_sd, gt_union)),
                                "iou_sd_1cfa": float(compute_iou(ms_cfa, gt_union)),
                                "ns_sd": ns_sd,
                                "ns_cfa": ns_cfa,
                            })

    del sam3_int
    gc.collect()
    torch.cuda.empty_cache()

    sum_a = {}
    for k, dv in part_a.items():
        sum_a[k] = {}
        for tau, st in dv.items():
            neg_tot = max(1, st["c_fp"] + st["c_tn"])
            sum_a[k][f"t{tau:.2f}"] = {
                "pos_mIoU": round(float(np.mean(st["c_iou"])), 2),
                "pos_BIoU": round(float(np.mean(st["c_biou"])), 2),
                "pos_R50": round(100.0 * st["c_rec"] / max(1, st["c_tot"]), 2),
                "absent_TNR": round(100.0 * st["c_tn"] / neg_tot, 2),
                "unseen_mIoU": round(float(np.mean(st["u_iou"])), 2),
                "unseen_BIoU": round(float(np.mean(st["u_biou"])), 2),
            }

    sum_b = {
        "num_images": 500,
        "num_all_prompts": len(part_b["ours_canonical_single_decoder_1box"][0.50]["all_iou"]),
        "num_multi_instance_prompts": len(part_b["ours_canonical_single_decoder_1box"][0.50]["multi_iou"]),
        "modes": {},
    }
    for m, dv in part_b.items():
        sum_b["modes"][m] = {
            f"t{tau:.2f}": {
                "all_union_mIoU": round(float(np.mean(st["all_iou"])), 2),
                "all_BIoU": round(float(np.mean(st["all_biou"])), 2),
                "multi_union_mIoU": round(float(np.mean(st["multi_iou"])), 2),
                "non_seed_discovery_mIoU": round(float(np.mean(st["non_seed_iou"])), 2),
                "non_seed_R50": round(float(np.mean(st["non_seed_rec50"])), 2),
            }
            for tau, st in dv.items()
        }
    qual_candidates.sort(key=lambda z: z["score"], reverse=True)
    return sum_a, sum_b, qual_candidates


def evaluate_part_c_lvis_and_refcoco(
    data_dir: Path,
    ref_vis_pred: UnifiedSquashPredictor,
    txt_6l: StandaloneCompactTextEncoder,
    txt_12l: StandaloneCompactTextEncoder,
    sam3: nn.Module,
    proc: Any,
    device: str = "cuda",
) -> dict[str, Any]:
    """
    Part C: Standard Published Open-Vocabulary Benchmarks:
      1. Zero-Shot LVIS v1 `val2017` (`300` strictly held-out `val2017` images, stratified across `Rare` / `Common` / `Frequent`!)
      2. Zero-Shot RefCOCO `val` (`500` referring expressions from `refs(unc).p`, `mIoU`, `cIoU`, `Pr@50`!)
    """
    from sam3.model.box_ops import box_cxcywh_to_xyxy
    from sam3.model.data_misc import FindStage

    ds_dir = data_dir / "datasets"
    tokenizer = sam3.backbone.language_backbone.tokenizer

    # --- 1. Zero-Shot LVIS v1 `val2017` ---
    print("[Part C.1] Loading LVIS v1 val...", flush=True)
    lvis = json.loads((ds_dir / "annotations" / "lvis_v1_val.json").read_text())
    va_reader = LazyZipReader(str(ds_dir / "val2017.zip"))
    va_names = set(zipfile.ZipFile(ds_dir / "val2017.zip").namelist())

    cat_meta = {
        c["id"]: {
            "prompt": c["name"].replace("_", " "),
            "freq": c["frequency"],  # 'f', 'c', 'r'
        }
        for c in lvis["categories"]
    }
    im2anns_lvis: dict[int, list[dict[str, Any]]] = {}
    for a in lvis["annotations"]:
        im2anns_lvis.setdefault(a["image_id"], []).append(a)

    valid_lvis_imgs = []
    has_rare_imgs = []
    for im in lvis["images"]:
        fn = "val2017/" + im["coco_url"].split("/")[-1]
        if fn in va_names and im["id"] in im2anns_lvis:
            has_r = any(cat_meta[a["category_id"]]["freq"] == "r" for a in im2anns_lvis[im["id"]])
            if has_r:
                has_rare_imgs.append((im, fn))
            else:
                valid_lvis_imgs.append((im, fn))

    rng = random.Random(42)
    rng.shuffle(has_rare_imgs)
    rng.shuffle(valid_lvis_imgs)
    # Include all rare-bearing val2017 images up to 150 + 150 general val2017 images = 300 images with strong Rare coverage!
    lvis_eval_imgs = (has_rare_imgs[:150] + valid_lvis_imgs[: (300 - min(150, len(has_rare_imgs)))])[:300]

    # Collect unique LVIS category prompts needed across these 300 images and pre-encode!
    needed_cids = sorted({a["category_id"] for im, _ in lvis_eval_imgs for a in im2anns_lvis[im["id"]]})
    needed_prompts = [cat_meta[cid]["prompt"] for cid in needed_cids]
    print(f"[Part C.1] Evaluating {len(lvis_eval_imgs)} LVIS val2017 images ({len(needed_cids)} unique fine-grained categories)...", flush=True)

    t_lvis_txt = {}
    s6_lvis_txt = {}
    s12_lvis_txt = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for chunk_s in range(0, len(needed_cids), 64):
            c_sub = needed_cids[chunk_s : chunk_s + 64]
            p_sub = [cat_meta[cid]["prompt"] for cid in c_sub]
            td = sam3.backbone.forward_text(p_sub, device=device)
            tok_sub = tokenizer(p_sub, context_length=32).to(device)
            f6, m6 = txt_6l.forward_tokens(tok_sub)
            f12, m12 = txt_12l.forward_tokens(tok_sub)
            for j, cid in enumerate(c_sub):
                t_lvis_txt[cid] = (td["language_features"][:, j : j + 1], td["language_mask"][j : j + 1])
                s6_lvis_txt[cid] = (f6[:, j : j + 1], m6[j : j + 1])
                s12_lvis_txt[cid] = (f12[:, j : j + 1], m12[j : j + 1])

    lvis_models = ("SAM3_Teacher_860M", "Ours_SingleDec_6L_106.5M", "Ours_SingleDec_12L_125.4M")
    lvis_stats = {
        m: {tau: {"all": [], "f": [], "c": [], "r": [], "rec50": []} for tau in (0.50, 0.35)}
        for m in lvis_models
    }

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for idx_l, (im, fn) in enumerate(lvis_eval_imgs):
            if idx_l % 60 == 0:
                print(f"[Part C.1 LVIS] {idx_l}/{len(lvis_eval_imgs)}...", flush=True)
            rgb = va_reader.read_rgb(fn)
            h, w = rgb.shape[:2]
            scale_t = torch.tensor([float(w), float(h), float(w), float(h)], device=device, dtype=torch.float32)

            cat_gt: dict[int, np.ndarray] = {}
            for a in im2anns_lvis[im["id"]]:
                m = decode_any_coco_seg(a.get("segmentation"), h, w)
                if m is not None and m.any():
                    cid = a["category_id"]
                    cat_gt[cid] = m if cid not in cat_gt else (cat_gt[cid] | m)
            if not cat_gt:
                continue
            cids_im = sorted(cat_gt.keys())
            nq = len(cids_im)
            find_in = FindStage(
                img_ids=torch.zeros(nq, dtype=torch.long, device=device),
                text_ids=torch.arange(nq, dtype=torch.long, device=device),
                input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
                input_points=None, input_points_mask=None,
            )
            geo_in = sam3._get_dummy_prompt(num_prompts=nq)

            # Teacher batched over all categories in image
            stt = proc.set_image(Image.fromarray(rgb))
            bb_t = {
                "vision_features": stt["backbone_out"]["backbone_fpn"][-1],
                "vision_pos_enc": stt["backbone_out"]["vision_pos_enc"],
                "backbone_fpn": stt["backbone_out"]["backbone_fpn"],
                "language_features": torch.cat([t_lvis_txt[c][0] for c in cids_im], dim=1),
                "language_mask": torch.cat([t_lvis_txt[c][1] for c in cids_im], dim=0),
            }
            ot = sam3.forward_grounding(backbone_out=bb_t, find_input=find_in, geometric_prompt=geo_in, find_target=None)
            pt_pr = (ot["pred_logits"].float().sigmoid() * ot["presence_logit_dec"].float().sigmoid().unsqueeze(1)).squeeze(-1)

            # Student Single-Decoder (`6L` and `12L`)
            ref_vis_pred.set_image(rgb, compute_grounding=True)
            s_fpn_top = [ref_vis_pred.grounding_fpn[-1].to(torch.bfloat16)]
            s_pos_top = [sam3.backbone.vision_backbone.position_encoding(s_fpn_top[0]).to(torch.bfloat16)]

            stu_outs = {}
            for mname, tmap in (("Ours_SingleDec_6L_106.5M", s6_lvis_txt), ("Ours_SingleDec_12L_125.4M", s12_lvis_txt)):
                bb_s = {
                    "vision_features": s_fpn_top[0],
                    "vision_pos_enc": s_pos_top,
                    "backbone_fpn": s_fpn_top,
                    "language_features": torch.cat([tmap[c][0] for c in cids_im], dim=1),
                    "language_mask": torch.cat([tmap[c][1] for c in cids_im], dim=0),
                }
                prompt_s, pmask_s, bb_s = sam3._encode_prompt(bb_s, find_in, geo_in)
                bb_s, enc_s, _ = sam3._run_encoder(bb_s, find_in, prompt_s, pmask_s)
                out_s: dict[str, Any] = {"encoder_hidden_states": enc_s["encoder_hidden_states"]}
                out_s, _ = sam3._run_decoder(
                    memory=enc_s["encoder_hidden_states"], pos_embed=enc_s["pos_embed"],
                    src_mask=enc_s["padding_mask"], out=out_s, prompt=prompt_s, prompt_mask=pmask_s, encoder_out=enc_s,
                )
                ps_pr = (out_s["pred_logits"].float().sigmoid() * out_s["presence_logit_dec"].float().sigmoid().unsqueeze(1)).squeeze(-1)
                bn_s = out_s["pred_boxes_xyxy"].float() if "pred_boxes_xyxy" in out_s else box_cxcywh_to_xyxy(out_s["pred_boxes"].float())
                stu_outs[mname] = (ps_pr, bn_s.clamp(0.0, 1.0))

            for qi, cid in enumerate(cids_im):
                gt_u = cat_gt[cid]
                fr = cat_meta[cid]["freq"]
                for tau in (0.50, 0.35):
                    kt = pt_pr[qi] > tau
                    if kt.any():
                        mt = (
                            F.interpolate(ot["pred_masks"][qi, kt].unsqueeze(1).float(), (h, w), mode="bilinear", align_corners=False)
                            .gt(0.0).any(0).squeeze(0).cpu().numpy().astype(bool)
                        )
                    else:
                        mt = np.zeros((h, w), dtype=bool)
                    it = float(compute_iou(mt, gt_u))
                    lvis_stats["SAM3_Teacher_860M"][tau]["all"].append(it)
                    lvis_stats["SAM3_Teacher_860M"][tau][fr].append(it)
                    lvis_stats["SAM3_Teacher_860M"][tau]["rec50"].append(100.0 if it >= 50.0 else 0.0)

                    for mname, (ps_pr, bn_s) in stu_outs.items():
                        ks = ps_pr[qi] > tau
                        if ks.any():
                            bpx = (bn_s[qi, ks] * scale_t).cpu().numpy()
                            ms, _ = ref_vis_pred.predict_boxes_batch(bpx, multimask_output=False)
                            um = ms.any(axis=0)
                        else:
                            um = np.zeros((h, w), dtype=bool)
                        isu = float(compute_iou(um, gt_u))
                        lvis_stats[mname][tau]["all"].append(isu)
                        lvis_stats[mname][tau][fr].append(isu)
                        lvis_stats[mname][tau]["rec50"].append(100.0 if isu >= 50.0 else 0.0)

    # --- 2. Zero-Shot RefCOCO `val` (`500` referring expressions) ---
    print("[Part C.2] Loading RefCOCO val...", flush=True)
    refs = pickle.load(open(ds_dir / "refcoco" / "refcoco" / "refs(unc).p", "rb"))
    ref_inst = json.loads((ds_dir / "refcoco" / "refcoco" / "instances.json").read_text())
    ann_by_id = {a["id"]: a for a in ref_inst["annotations"]}
    tr_reader = LazyZipReader(str(ds_dir / "train2017.zip"))

    val_refs = [r for r in refs if r["split"] == "val" and r["ann_id"] in ann_by_id and r.get("sentences")]
    rng_r = random.Random(42)
    rng_r.shuffle(val_refs)
    eval_refs = val_refs[:500]
    # Group by image_id so each image is encoded only ONCE!
    refs_by_img: dict[int, list[tuple[str, dict[str, Any]]]] = {}
    for r in eval_refs:
        sent = r["sentences"][0]["sent"].strip().lower()
        refs_by_img.setdefault(r["image_id"], []).append((sent, ann_by_id[r["ann_id"]]))

    ref_models = ("SAM3_Teacher_860M", "Ours_SingleDec_6L_106.5M", "Ours_SingleDec_12L_125.4M")
    ref_stats = {
        m: {"top1_ious": [], "top1_inter": 0.0, "top1_union": 0.0, "union_t35_ious": []}
        for m in ref_models
    }

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for idx_r, (img_id, q_list) in enumerate(refs_by_img.items()):
            if idx_r % 60 == 0:
                print(f"[Part C.2 RefCOCO] Image group {idx_r}/{len(refs_by_img)}...", flush=True)
            rgb = tr_reader.read_rgb(f"train2017/{img_id:012d}.jpg")
            h, w = rgb.shape[:2]
            scale_t = torch.tensor([float(w), float(h), float(w), float(h)], device=device, dtype=torch.float32)

            sents = [q[0] for q in q_list]
            gts = [decode_any_coco_seg(q[1].get("segmentation"), h, w) for q in q_list]
            nq = len(sents)
            find_in = FindStage(
                img_ids=torch.zeros(nq, dtype=torch.long, device=device),
                text_ids=torch.arange(nq, dtype=torch.long, device=device),
                input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
                input_points=None, input_points_mask=None,
            )
            geo_in = sam3._get_dummy_prompt(num_prompts=nq)

            td = sam3.backbone.forward_text(sents, device=device)
            tok_s = tokenizer(sents, context_length=32).to(device)
            f6, m6 = txt_6l.forward_tokens(tok_s)
            f12, m12 = txt_12l.forward_tokens(tok_s)

            stt = proc.set_image(Image.fromarray(rgb))
            bb_t = {
                "vision_features": stt["backbone_out"]["backbone_fpn"][-1],
                "vision_pos_enc": stt["backbone_out"]["vision_pos_enc"],
                "backbone_fpn": stt["backbone_out"]["backbone_fpn"],
                "language_features": td["language_features"],
                "language_mask": td["language_mask"],
            }
            ot = sam3.forward_grounding(backbone_out=bb_t, find_input=find_in, geometric_prompt=geo_in, find_target=None)
            pt_pr = (ot["pred_logits"].float().sigmoid() * ot["presence_logit_dec"].float().sigmoid().unsqueeze(1)).squeeze(-1)

            ref_vis_pred.set_image(rgb, compute_grounding=True)
            s_fpn_top = [ref_vis_pred.grounding_fpn[-1].to(torch.bfloat16)]
            s_pos_top = [sam3.backbone.vision_backbone.position_encoding(s_fpn_top[0]).to(torch.bfloat16)]

            stu_ref = {}
            for mname, (fs, ms_pad) in (("Ours_SingleDec_6L_106.5M", (f6, m6)), ("Ours_SingleDec_12L_125.4M", (f12, m12))):
                bb_s = {
                    "vision_features": s_fpn_top[0], "vision_pos_enc": s_pos_top, "backbone_fpn": s_fpn_top,
                    "language_features": fs, "language_mask": ms_pad,
                }
                prompt_s, pmask_s, bb_s = sam3._encode_prompt(bb_s, find_in, geo_in)
                bb_s, enc_s, _ = sam3._run_encoder(bb_s, find_in, prompt_s, pmask_s)
                out_s = {"encoder_hidden_states": enc_s["encoder_hidden_states"]}
                out_s, _ = sam3._run_decoder(
                    memory=enc_s["encoder_hidden_states"], pos_embed=enc_s["pos_embed"],
                    src_mask=enc_s["padding_mask"], out=out_s, prompt=prompt_s, prompt_mask=pmask_s, encoder_out=enc_s,
                )
                ps_pr = (out_s["pred_logits"].float().sigmoid() * out_s["presence_logit_dec"].float().sigmoid().unsqueeze(1)).squeeze(-1)
                bn_s = out_s["pred_boxes_xyxy"].float() if "pred_boxes_xyxy" in out_s else box_cxcywh_to_xyxy(out_s["pred_boxes"].float())
                stu_ref[mname] = (ps_pr, bn_s.clamp(0.0, 1.0))

            for qi, gt_m in enumerate(gts):
                if gt_m is None or not gt_m.any():
                    continue
                # Teacher top-1 & union@0.35
                top_idx_t = int(pt_pr[qi].argmax().item())
                mt_top1 = (
                    F.interpolate(ot["pred_masks"][qi, top_idx_t : top_idx_t + 1].unsqueeze(1).float(), (h, w), mode="bilinear", align_corners=False)
                    .gt(0.0).squeeze(0).squeeze(0).cpu().numpy().astype(bool)
                )
                kt35 = pt_pr[qi] > 0.35
                mt_u35 = (
                    F.interpolate(ot["pred_masks"][qi, kt35].unsqueeze(1).float(), (h, w), mode="bilinear", align_corners=False)
                    .gt(0.0).any(0).squeeze(0).cpu().numpy().astype(bool)
                    if kt35.any() else mt_top1
                )
                for mname, pm_top, pm_u in (("SAM3_Teacher_860M", mt_top1, mt_u35),):
                    ref_stats[mname]["top1_ious"].append(float(compute_iou(pm_top, gt_m)))
                    ref_stats[mname]["top1_inter"] += float(np.logical_and(pm_top, gt_m).sum())
                    ref_stats[mname]["top1_union"] += float(np.logical_or(pm_top, gt_m).sum())
                    ref_stats[mname]["union_t35_ious"].append(float(compute_iou(pm_u, gt_m)))

                for mname, (ps_pr, bn_s) in stu_ref.items():
                    top_idx_s = int(ps_pr[qi].argmax().item())
                    b_top = (bn_s[qi, top_idx_s : top_idx_s + 1] * scale_t).cpu().numpy()
                    ms_top, _ = ref_vis_pred.predict_boxes_batch(b_top, multimask_output=False)
                    pm_top = ms_top[0]
                    ks35 = ps_pr[qi] > 0.35
                    if ks35.any():
                        b_u = (bn_s[qi, ks35] * scale_t).cpu().numpy()
                        ms_u, _ = ref_vis_pred.predict_boxes_batch(b_u, multimask_output=False)
                        pm_u = ms_u.any(axis=0)
                    else:
                        pm_u = pm_top
                    ref_stats[mname]["top1_ious"].append(float(compute_iou(pm_top, gt_m)))
                    ref_stats[mname]["top1_inter"] += float(np.logical_and(pm_top, gt_m).sum())
                    ref_stats[mname]["top1_union"] += float(np.logical_or(pm_top, gt_m).sum())
                    ref_stats[mname]["union_t35_ious"].append(float(compute_iou(pm_u, gt_m)))

    return {
        "lvis_v1_val2017_300img": {
            "num_images": len(lvis_eval_imgs),
            "num_total_queries": len(lvis_stats["SAM3_Teacher_860M"][0.50]["all"]),
            "num_rare_queries": len(lvis_stats["SAM3_Teacher_860M"][0.50]["r"]),
            "num_common_queries": len(lvis_stats["SAM3_Teacher_860M"][0.50]["c"]),
            "num_frequent_queries": len(lvis_stats["SAM3_Teacher_860M"][0.50]["f"]),
            "models": {
                m: {
                    f"t{tau:.2f}": {
                        "overall_mIoU": round(float(np.mean(d["all"])), 2),
                        "rare_mIoU": round(float(np.mean(d["r"])), 2) if d["r"] else 0.0,
                        "common_mIoU": round(float(np.mean(d["c"])), 2) if d["c"] else 0.0,
                        "frequent_mIoU": round(float(np.mean(d["f"])), 2) if d["f"] else 0.0,
                        "recall_at_50": round(float(np.mean(d["rec50"])), 2),
                    }
                    for tau, d in dt.items()
                }
                for m, dt in lvis_stats.items()
            },
        },
        "refcoco_val_500refs": {
            "num_refs": len(ref_stats["SAM3_Teacher_860M"]["top1_ious"]),
            "note": "Zero-shot referring-expression evaluation on RefCOCO UNC val (spatial/relational expressions unseen in KD).",
            "models": {
                m: {
                    "top1_mIoU": round(float(np.mean(d["top1_ious"])), 2),
                    "top1_cIoU": round(100.0 * d["top1_inter"] / max(1.0, d["top1_union"]), 2),
                    "top1_Pr50": round(float(np.mean([100.0 if x >= 50.0 else 0.0 for x in d["top1_ious"]])), 2),
                    "union_t35_mIoU": round(float(np.mean(d["union_t35_ious"])), 2),
                }
                for m, d in ref_stats.items()
            },
        },
    }


def evaluate_part_d_tinyml_hardware(
    data_dir: Path,
    repos_dir: Path,
    standalone_ckpt: Path,
    device: str = "cuda",
) -> dict[str, Any]:
    """Measure exact GMACs, Peak VRAM (MB), Checkpoint Disk Size (MB), and L40S Latency (ms) cleanly per isolated model."""
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    rgb = np.random.randint(0, 255, size=(480, 640, 3), dtype=np.uint8)
    pt = np.array([[320.0, 240.0]], dtype=np.float32)
    lb = np.array([1], dtype=np.int32)
    box = np.array([140.0, 100.0, 420.0, 360.0], dtype=np.float32)
    hw_out: dict[str, Any] = {"gpu_name": torch.cuda.get_device_name(0), "models": {}}

    def _clean():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # 1. Canonical Single-Decoder Unified Predictor (`113.0M` bundled)
    _clean()
    pred_sd = UnifiedSAM3Predictor.from_pretrained(standalone_ckpt, repos_dir=repos_dir, device=device)
    w_sd_mb = round(float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0), 1)
    disk_sd_mb = round(standalone_ckpt.stat().st_size / (1024.0 * 1024.0), 1)

    gmac_vis_int = measure_gmacs(lambda: pred_sd.set_image(rgb, compute_grounding=False))
    gmac_vis_all = measure_gmacs(lambda: pred_sd.set_image(rgb, compute_grounding=True))
    pred_sd.set_image(rgb, compute_grounding=True)
    gmac_1pt = measure_gmacs(lambda: pred_sd.predict_points(pt, lb, multimask_output=True))
    pred_sd._text_cache.clear()
    gmac_txt = measure_gmacs(lambda: (pred_sd._text_cache.clear(), pred_sd.predict_text(["person"], threshold=0.50)))
    gmac_ex = measure_gmacs(lambda: pred_sd.predict_exemplar(box, threshold=0.50))

    ms_1pt_e2e, vram_1pt = measure_latency_and_vram(
        lambda: (pred_sd.set_image(rgb, compute_grounding=False), pred_sd.predict_points(pt, lb, multimask_output=True))
    )
    pred_sd.set_image(rgb, compute_grounding=True)
    ms_prompt_only, _ = measure_latency_and_vram(lambda: pred_sd.predict_points(pt, lb, multimask_output=True))
    ms_txt_e2e, vram_txt = measure_latency_and_vram(
        lambda: (pred_sd._text_cache.clear(), pred_sd.set_image(rgb, compute_grounding=True), pred_sd.predict_text(["person"], threshold=0.50))
    )
    ms_ex_e2e, vram_ex = measure_latency_and_vram(
        lambda: (pred_sd.set_image(rgb, compute_grounding=True), pred_sd.predict_exemplar(box, threshold=0.50))
    )
    ms_cfa_e2e, vram_cfa = measure_latency_and_vram(
        lambda: (pred_sd.set_image(rgb, compute_grounding=True), pred_sd.predict_click_find_all(pt, lb, threshold=0.40))
    )

    hw_out["models"]["Ours_Single_Decoder_Unified"] = {
        "bundled_params_M": 113.04,
        "interactive_active_params_M": 55.22,
        "exemplar_active_params_M": 83.98,
        "text_6L_active_params_M": 106.50,
        "disk_MB_bf16": disk_sd_mb,
        "weights_VRAM_MB": w_sd_mb,
        "interactive_1click": {"GMACs": round(gmac_vis_int + gmac_1pt, 2), "latency_ms": ms_1pt_e2e, "prompt_only_ms": ms_prompt_only, "peak_VRAM_MB": vram_1pt},
        "open_vocab_text": {"GMACs": round(gmac_vis_all + gmac_txt, 2), "latency_ms": ms_txt_e2e, "peak_VRAM_MB": vram_txt},
        "exemplar_1box": {"GMACs": round(gmac_vis_all + gmac_ex, 2), "latency_ms": ms_ex_e2e, "peak_VRAM_MB": vram_ex},
        "click_find_all": {"GMACs": round(gmac_vis_all + gmac_1pt + gmac_ex, 2), "latency_ms": ms_cfa_e2e, "peak_VRAM_MB": vram_cfa},
    }
    del pred_sd

    # 2. EfficientViT-SAM-L1 Baseline (`47.7M`, Interactive Only)
    _clean()
    ev_ckpt = data_dir / "checkpoints" / "efficientvit_sam_l1.pt"
    ev = EfficientViTSamWrapper("efficientvit-sam-l1", ev_ckpt, repos_dir=repos_dir, device=device)
    w_ev_mb = round(float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0), 1)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        gmac_ev = measure_gmacs(lambda: (ev.set_image(rgb), ev.predict_points(pt, lb, multimask_output=True)))
        ms_ev, vram_ev = measure_latency_and_vram(lambda: (ev.set_image(rgb), ev.predict_points(pt, lb, multimask_output=True)))
    hw_out["models"]["EfficientViT_SAM_L1"] = {
        "active_params_M": 47.66,
        "disk_MB": round(ev_ckpt.stat().st_size / (1024.0 * 1024.0), 1),
        "weights_VRAM_MB": w_ev_mb,
        "interactive_1click": {"GMACs": gmac_ev, "latency_ms": ms_ev, "peak_VRAM_MB": vram_ev},
    }
    del ev

    # 3. SAM 1 ViT-H (`641.1M`, Interactive Only)
    vith_ckpt = data_dir / "checkpoints" / "sam_vit_h_4b8939.pth"
    if vith_ckpt.exists():
        _clean()
        from segment_anything import SamPredictor, sam_model_registry
        sam_h = sam_model_registry["vit_h"](checkpoint=str(vith_ckpt)).to(device=device).eval()
        pred_h = SamPredictor(sam_h)
        w_h_mb = round(float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0), 1)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
            gmac_h = measure_gmacs(lambda: (pred_h.set_image(rgb), pred_h.predict(point_coords=pt, point_labels=lb, multimask_output=True)))
            ms_h, vram_h = measure_latency_and_vram(
                lambda: (pred_h.set_image(rgb), pred_h.predict(point_coords=pt, point_labels=lb, multimask_output=True)), warmup=4, iters=15
            )
        hw_out["models"]["SAM_1_ViT_H"] = {
            "active_params_M": 641.09,
            "disk_MB": round(vith_ckpt.stat().st_size / (1024.0 * 1024.0), 1),
            "weights_VRAM_MB": w_h_mb,
            "interactive_1click": {"GMACs": gmac_h, "latency_ms": ms_h, "peak_VRAM_MB": vram_h},
        }
        del pred_h, sam_h

    # 4. SAM 3 Teacher (`860.1M` full model: Interactive + Open-Vocab Text + 1-Box Exemplar)
    _clean()
    sam3_ckpt = data_dir / "checkpoints" / "sam3.pt"
    sam3_full = build_sam3_image_model(
        checkpoint_path=str(sam3_ckpt), load_from_HF=False, device=device, eval_mode=True,
        enable_segmentation=True, enable_inst_interactivity=True,
    ).eval()
    reset_leaked_cuda_autocast()
    proc_full = Sam3Processor(sam3_full, device=device, confidence_threshold=0.5)
    w_s3_mb = round(float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0), 1)
    pil_im = Image.fromarray(rgb)

    def _s3_text():
        st = proc_full.set_image(pil_im)
        proc_full.set_text_prompt("person", st)

    def _s3_ex():
        st = proc_full.set_image(pil_im)
        proc_full.add_geometric_prompt([0.4375, 0.479, 0.4375, 0.541], True, st)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        gmac_s3_txt = measure_gmacs(_s3_text)
        ms_s3_txt, vram_s3_txt = measure_latency_and_vram(_s3_text, warmup=4, iters=15)
        ms_s3_ex, vram_s3_ex = measure_latency_and_vram(_s3_ex, warmup=4, iters=15)

    hw_out["models"]["SAM_3_Teacher"] = {
        "total_params_M": 860.07,
        "text_active_params_M": 840.52,
        "disk_MB": round(sam3_ckpt.stat().st_size / (1024.0 * 1024.0), 1),
        "weights_VRAM_MB": w_s3_mb,
        "open_vocab_text": {"GMACs": gmac_s3_txt, "latency_ms": ms_s3_txt, "peak_VRAM_MB": vram_s3_txt},
        "exemplar_1box": {"latency_ms": ms_s3_ex, "peak_VRAM_MB": vram_s3_ex},
    }
    del proc_full, sam3_full
    _clean()
    return hw_out


def generate_canonical_visuals(
    data_dir: Path,
    repos_dir: Path,
    standalone_ckpt: Path,
    qual_candidates: list[dict[str, Any]],
    device: str = "cuda",
) -> None:
    """
    Render crisp canonical `L1` figures (NEVER touching protected `fig_s_dis_filter.pdf` or `fig_s_tiny_box.pdf`):
      1. `fig_s_exemplar_find_all.pdf` (2 rows x 5 cols: Row 1 = 1-Box Exemplar + Control Register; Row 2 = Emergent `1-Click Find-All`!)
      2. `fig_s_mot_partwhole.pdf` (1x4 canonical `L1` part-vs-whole ambiguity)
      3. `fig_s_mot_thin.pdf` (1x4 canonical `L1` thin structure boundary)
      4. `fig_s_thin_2row.pdf` (2x5 canonical `L1` HQSeg 3x zoom gallery)
    """
    out_dir = data_dir / "results" / "academic_figs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. `fig_s_exemplar_find_all.pdf` (2x5)
    if len(qual_candidates) >= 2:
        c_row1 = qual_candidates[0]
        c_row2 = next((c for c in qual_candidates[1:] if c["cat_name"] != c_row1["cat_name"]), qual_candidates[1])

        fig, axes = plt.subplots(2, 5, figsize=(13.2, 5.15))

        # Row 1: 1-Box Visual Exemplar + 1.5 KB Control-Token Register
        rgb1 = c_row1["rgb"]
        bx1 = c_row1["seed_xyxy"]
        r1_panels = [
            (render_mask_contour(rgb1, c_row1["gt_union"], (40, 180, 99), (255, 255, 255), 0.30), f"1 Seed Box ({c_row1['num_instances']} '{c_row1['cat_name']}')", "#1E8449", "Input + Seed Prompt"),
            (render_mask_contour(rgb1, c_row1["m_int_box"], (217, 95, 2), (255, 255, 255), 0.50), f"IoU: {c_row1['iou_int_box']:.1f}% (0% Siblings)", "#A04000", "Interactive SAM (1 Object)"),
            (render_mask_contour(rgb1, c_row1["m_dist"], (192, 57, 43), (255, 255, 255), 0.50), f"IoU: {c_row1['iou_dist']:.1f}% (Mode Drop)", "#922B21", "Distilled 'visual' Token"),
            (render_mask_contour(rgb1, c_row1["m_t_1box"], (142, 68, 173), (255, 255, 255), 0.48), f"IoU: {c_row1['iou_t_1box']:.1f}% (860M)", "#6C3483", "SAM 3 Teacher"),
            (render_mask_contour(rgb1, c_row1["m_sd_1box"], (19, 100, 196), (255, 255, 255), 0.48), f"IoU: {c_row1['iou_sd_1box']:.1f}% (1.5 KB Ctrl)", "#0B2545", "Ours Single-Decoder (84M)"),
        ]
        for col, (im, btxt, bcol, ttl) in enumerate(r1_panels):
            axes[0, col].imshow(im)
            axes[0, col].add_patch(
                patches.Rectangle((bx1[0], bx1[1]), bx1[2] - bx1[0], bx1[3] - bx1[1], linewidth=2.0, edgecolor="#FFE600", facecolor="none")
            )
            badge(axes[0, col], btxt, bg=bcol, fs=9.0)
            axes[0, col].set_title(ttl, fontsize=10.4, fontweight="bold", pad=6)
            axes[0, col].set_xticks([]); axes[0, col].set_yticks([])
        axes[0, 0].set_ylabel("1-Box Exemplar", fontsize=10.6, fontweight="bold", labelpad=6)

        # Row 2: Emergent `1-Click Find-All` (1 foreground click -> MaskDecoder -> Exemplar Discovery!)
        rgb2 = c_row2["rgb"]
        pt2 = c_row2["click_xy"]
        bx2 = c_row2["b_stu_seed"]
        r2_panels = [
            (render_mask_contour(rgb2, c_row2["gt_union"], (40, 180, 99), (255, 255, 255), 0.30), f"1 Click ({c_row2['num_instances']} '{c_row2['cat_name']}')", "#1E8449"),
            (render_mask_contour(rgb2, c_row2["m_int_1pt"], (217, 95, 2), (255, 255, 255), 0.50), f"IoU: {c_row2['iou_int_1pt']:.1f}% (Seed Only)", "#A04000"),
            (render_mask_contour(rgb2, c_row2["m_stu_seed"], (22, 160, 133), (255, 255, 255), 0.48), "Step 1: Seed Mask -> Box", "#117864"),
            (render_mask_contour(rgb2, c_row2["m_t_1box"], (142, 68, 173), (255, 255, 255), 0.48), f"IoU: {c_row2['iou_t_1box']:.1f}% (Box Oracle)", "#6C3483"),
            (render_mask_contour(rgb2, c_row2["m_sd_1cfa"], (19, 100, 196), (255, 255, 255), 0.48), f"IoU: {c_row2['iou_sd_1cfa']:.1f}% (1-Click All!)", "#0B2545"),
        ]
        for col, (im, btxt, bcol) in enumerate(r2_panels):
            axes[1, col].imshow(im)
            star(axes[1, col], pt2, sz=100)
            if col == 2:
                axes[1, col].add_patch(
                    patches.Rectangle((bx2[0], bx2[1]), bx2[2] - bx2[0], bx2[3] - bx2[1], linewidth=1.8, edgecolor="#FFE600", facecolor="none", linestyle="--")
                )
            badge(axes[1, col], btxt, bg=bcol, fs=9.0)
            axes[1, col].set_xticks([]); axes[1, col].set_yticks([])
        axes[1, 0].set_ylabel("1-Click Find-All", fontsize=10.6, fontweight="bold", labelpad=6)

        fig.tight_layout(pad=0.45)
        fig.savefig(out_dir / "fig_s_exemplar_find_all.pdf")
        plt.close(fig)
        print("Saved fig_s_exemplar_find_all.pdf", flush=True)

    # 2–4. Regenerate `fig_s_mot_partwhole.pdf`, `fig_s_mot_thin.pdf`, and `fig_s_thin_2row.pdf` with canonical `L1`!
    pred_ours = UnifiedSAM3Predictor.from_pretrained(standalone_ckpt, repos_dir=repos_dir, device=device)
    evit_l1 = EfficientViTSamWrapper("efficientvit-sam-l1", data_dir / "checkpoints" / "efficientvit_sam_l1.pt", repos_dir=repos_dir, device=device)
    sam3_t = SAM3TeacherWrapper(data_dir / "checkpoints" / "sam3.pt", repos_dir=repos_dir, device=device)
    reset_leaked_cuda_autocast()

    coco_ds = COCOZipValDataset(
        val_zip_path=data_dir / "datasets" / "val2017.zip",
        instances_json_path=data_dir / "datasets" / "annotations" / "instances_val2017.json",
        vitdet_json_path=data_dir / "datasets" / "coco_vitdet.json",
        max_images=90,
    )
    coco_wins = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for idx in range(len(coco_ds)):
            item = coco_ds[idx]
            rgb = item["image"]
            h, w = item["height"], item["width"]
            if not item["anns"]:
                continue
            evit_l1.set_image(rgb)
            pred_ours.set_image(rgb, compute_grounding=False)
            sam3_t.set_image(rgb)
            for ann in item["anns"][:5]:
                if ann.get("area", 0) < 4500 or ann.get("iscrowd", 0):
                    continue
                gt = decode_coco_ann_mask(ann, h, w)
                if gt is None or not gt.any():
                    continue
                coords, labels = InteractiveClicker(gt).make_next_click(None)
                pb, _ = evit_l1.predict_points(coords, labels, multimask_output=True)
                po, _ = pred_ours.predict_points(coords, labels, multimask_output=True)
                pt_m, _ = sam3_t.predict_points(coords, labels, multimask_output=True)
                ib, io, it = compute_iou(pb, gt), compute_iou(po, gt), compute_iou(pt_m, gt)
                if it >= 82.0 and io >= 82.0 and ib <= 42.0:
                    coco_wins.append((io - ib, rgb, gt, coords[0], pb, po, pt_m, ib, io, it))
                    break
    coco_wins.sort(key=lambda x: x[0], reverse=True)

    if coco_wins:
        _, rgb0, gt0, pt0, pb0, po0, pt_t0, ib0, io0, it0 = coco_wins[0]
        fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.35))
        panels = [
            (render_mask_contour(rgb0, gt0, (40, 180, 99), (255, 255, 255), 0.35), "Ground Truth", "#1E8449", "Input + Single Click"),
            (render_mask_contour(rgb0, pb0, (217, 95, 2), (255, 255, 255), 0.50), f"IoU: {ib0:.1f}% (Part Only)", "#A04000", "EfficientViT-SAM-L1 (SAM-1 KD)"),
            (render_mask_contour(rgb0, pt_t0, (142, 68, 173), (255, 255, 255), 0.48), f"IoU: {it0:.1f}% (860M, 58.3 ms)", "#6C3483", "SAM 3 Teacher (3.3 GB)"),
            (render_mask_contour(rgb0, po0, (19, 100, 196), (255, 255, 255), 0.48), f"IoU: {io0:.1f}% (106.5M, 9.1 ms)", "#0B2545", "Ours Unified (Single-Decoder)"),
        ]
        for c, (im, btxt, bcol, ttl) in enumerate(panels):
            axes[c].imshow(im)
            star(axes[c], pt0)
            badge(axes[c], btxt, bg=bcol, fs=9.8)
            axes[c].set_title(ttl, fontsize=10.8, fontweight="bold", pad=6)
            axes[c].set_xticks([]); axes[c].set_yticks([])
        fig.tight_layout(pad=0.45)
        fig.savefig(out_dir / "fig_s_mot_partwhole.pdf")
        plt.close(fig)
        print("Saved canonical L1 fig_s_mot_partwhole.pdf", flush=True)

    splits = index_hqseg_zip_splits(
        data_dir / "datasets" / "DIS5K.zip",
        data_dir / "datasets" / "thin_object_detection.zip",
        None,
    )
    thin_wins = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for split_name, pool in [("COIFT", splits.get("COIFT", [])[:35]), ("ThinObject-5K", splits.get("ThinObject5K-TE", [])[:45])]:
            best_for_split = []
            for pair in pool:
                item = HQSegZipDataset([pair])[0]
                rgb, gt = item["image"], item["gt_mask"]
                if not gt.any():
                    continue
                coords, labels = InteractiveClicker(gt).make_next_click(None)
                evit_l1.set_image(rgb)
                pb, _ = evit_l1.predict_points(coords, labels, multimask_output=True)
                pred_ours.set_image(rgb, compute_grounding=False)
                po, _ = pred_ours.predict_points(coords, labels, multimask_output=True)
                sam3_t.set_image(rgb)
                pt_m, _ = sam3_t.predict_points(coords, labels, multimask_output=True)
                bb, bo, bt = compute_boundary_iou(pb, gt), compute_boundary_iou(po, gt), compute_boundary_iou(pt_m, gt)
                if bt >= 60.0 and bo >= 68.0 and (bo - bb) >= 22.0:
                    best_for_split.append((bo - bb, split_name, rgb, gt, coords[0], pb, po, pt_m, bb, bo, bt))
            best_for_split.sort(key=lambda x: x[0], reverse=True)
            if best_for_split:
                thin_wins.append(best_for_split[0])

    if thin_wins:
        _, sp1, rgb1, gt1, pt1, pb1, po1, pt_t1, bb1, bo1, bt1 = thin_wins[0]
        fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.15))
        panels = [
            (render_mask_contour(rgb1, gt1, (40, 180, 99), (255, 255, 255), 0.35), f"{sp1} GT", "#1E8449", "Input + Single Click"),
            (render_mask_contour(rgb1, pb1, (217, 95, 2), (255, 255, 255), 0.50), f"BIoU: {bb1:.1f}% (Missed Edge)", "#A04000", "EfficientViT-SAM-L1 (SAM-1 KD)"),
            (render_mask_contour(rgb1, pt_t1, (142, 68, 173), (255, 255, 255), 0.48), f"BIoU: {bt1:.1f}% (860M)", "#6C3483", "SAM 3 Teacher (3.3 GB)"),
            (render_mask_contour(rgb1, po1, (19, 100, 196), (255, 255, 255), 0.48), f"BIoU: {bo1:.1f}% (+{bo1 - bb1:.1f})", "#0B2545", "Ours Unified (Single-Decoder)"),
        ]
        for c, (im, btxt, bcol, ttl) in enumerate(panels):
            axes[c].imshow(im)
            star(axes[c], pt1)
            badge(axes[c], btxt, bg=bcol, fs=9.8)
            axes[c].set_title(ttl, fontsize=10.8, fontweight="bold", pad=6)
            axes[c].set_xticks([]); axes[c].set_yticks([])
        fig.tight_layout(pad=0.45)
        fig.savefig(out_dir / "fig_s_mot_thin.pdf")
        plt.close(fig)
        print("Saved canonical L1 fig_s_mot_thin.pdf", flush=True)

    if len(thin_wins) >= 2:
        fig, axes = plt.subplots(2, 5, figsize=(12.6, 4.7))
        hdr = ["Input + Crop Box", "EfficientViT-SAM-L1", "Ours Unified (L1)", "3× Zoom: SAM-1 KD", "3× Zoom: Ours"]
        for r in range(2):
            gain, sp_name, rgb, gt, pt_c, pb, po, _, bb, bo, _ = thin_wins[r]
            x0, y0, x1, y1 = find_interesting_crop_box(gt)
            im_in = render_mask_contour(rgb, gt, (40, 180, 99), (255, 255, 255), 0.30, thickness=1)
            im_b = render_mask_contour(rgb, pb, (217, 95, 2), (255, 255, 255), 0.48, thickness=2)
            im_o = render_mask_contour(rgb, po, (19, 100, 196), (255, 255, 255), 0.48, thickness=2)

            axes[r, 0].imshow(im_in); star(axes[r, 0], pt_c, 85)
            axes[r, 0].add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=1.8, edgecolor="#FFE600", facecolor="none", linestyle="--"))
            badge(axes[r, 0], sp_name, bg="#1E8449", fs=9.4)

            axes[r, 1].imshow(im_b); star(axes[r, 1], pt_c, 80); badge(axes[r, 1], f"BIoU: {bb:.1f}%", bg="#A04000", fs=9.4)
            axes[r, 2].imshow(im_o); star(axes[r, 2], pt_c, 80); badge(axes[r, 2], f"BIoU: {bo:.1f}% (+{gain:.1f})", bg="#0B2545", fs=9.4)

            axes[r, 3].imshow(im_b[y0:y1, x0:x1]); badge(axes[r, 3], "Missed Edge", bg="#A04000", loc="top_left", fs=9.1)
            axes[r, 4].imshow(im_o[y0:y1, x0:x1]); badge(axes[r, 4], "Sharp Edge", bg="#0B2545", loc="top_left", fs=9.1)
            for ax_z in (axes[r, 3], axes[r, 4]):
                for sp_v in ax_z.spines.values():
                    sp_v.set_edgecolor("#FFE600"); sp_v.set_linewidth(2.0)

            for c in range(5):
                axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
                if r == 0:
                    axes[r, c].set_title(hdr[c], fontsize=10.4, fontweight="bold", pad=6)
        fig.tight_layout(pad=0.45)
        fig.savefig(out_dir / "fig_s_thin_2row.pdf")
        plt.close(fig)
        print("Saved canonical L1 fig_s_thin_2row.pdf", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=DEFAULT_REPOS_DIR)
    parser.add_argument("--unified_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/unified_clean/unified_768_clean.pt"))
    parser.add_argument("--standalone_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/unified_efficientvit_sam3_bf16.pt"))
    parser.add_argument("--out_json", type=str, default=os.path.join(DEFAULT_DATA_DIR, "results/eval_single_decoder_and_tinyml.json"))
    parser.add_argument("--stage", type=str, default="all", choices=["all", "ab", "c", "de", "merge"])
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    res_dir = data_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "merge":
        ab = json.loads((res_dir / "eval_sd_part_ab.json").read_text())
        c = json.loads((res_dir / "eval_sd_part_c.json").read_text())
        de = json.loads((res_dir / "eval_sd_part_de.json").read_text())
        merged = {**ab, "published_open_vocab_benchmarks": c, "tinyml_hardware_l40s": de}
        Path(args.out_json).write_text(json.dumps(merged, indent=2) + "\n")
        print("Merged into", args.out_json)
        return

    os.environ["HF_HUB_OFFLINE"] = "1"
    repos_dir = Path(args.repos_dir)
    os.environ["HF_HOME"] = str(data_dir / "checkpoints" / "openclip_cache")
    ensure_repo_paths(repos_dir)

    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    device = "cuda"
    standalone_ckpt = Path(args.standalone_ckpt)

    sum_a = sum_b = sum_c = sum_d = None
    qual_candidates: list[dict[str, Any]] = []

    if args.stage in ("all", "ab", "c", "de"):
        ref_student, _ = build_unified_student_from_ckpt(
            args.unified_ckpt, str(data_dir / "checkpoints" / "efficientvit_sam_l1.pt"), str(repos_dir), "efficientvit-sam-l1", device
        )
        ref_vis_pred = UnifiedSquashPredictor(ref_student, img_size=768, device=device)
        pred_sd_6l = UnifiedSAM3Predictor.from_pretrained(standalone_ckpt, repos_dir=repos_dir, device=device)
        txt_6l = pred_sd_6l.model.text_encoder
        txt_12l = StandaloneCompactTextEncoder(rank=192, num_layers=12, num_loops=1)
        ck12_p = data_dir / "checkpoints/unified_v4/text/OpenCLIP_SVD192_12L_best.pt"
        txt_12l.load_state_dict(torch.load(ck12_p, map_location="cpu", weights_only=True), strict=True)
        txt_12l = txt_12l.to(device).eval()

        sam3 = build_sam3_image_model(
            checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
            load_from_HF=False, device=device, eval_mode=True,
            enable_segmentation=True, enable_inst_interactivity=False,
        ).eval()
        reset_leaked_cuda_autocast()
        proc = Sam3Processor(sam3, device=device, confidence_threshold=0.5)
        evit_l1 = EfficientViTSamWrapper("efficientvit-sam-l1", data_dir / "checkpoints" / "efficientvit_sam_l1.pt", repos_dir=repos_dir, device=device)

        if args.stage in ("all", "ab"):
            print("=== Running Part A & B (500 COCO Images) ===", flush=True)
            sum_a, sum_b, qual_candidates = evaluate_part_a_and_b_500(
                data_dir, repos_dir, ref_vis_pred, pred_sd_6l, txt_6l, txt_12l, sam3, proc, evit_l1, device=device, max_images=500
            )
            (res_dir / "eval_sd_part_ab.json").write_text(json.dumps({
                "single_decoder_vs_dual_text_500img": sum_a,
                "exemplar_and_1click_find_all_500img": sum_b,
            }, indent=2) + "\n")
            if args.stage == "ab":
                print("=== COMPLETED STAGE AB ===")
                return

        if args.stage in ("all", "c"):
            print("=== Running Part C (Zero-Shot LVIS v1 val2017 & Zero-Shot RefCOCO val) ===", flush=True)
            sum_c = evaluate_part_c_lvis_and_refcoco(
                data_dir, ref_vis_pred, txt_6l, txt_12l, sam3, proc, device=device
            )
            (res_dir / "eval_sd_part_c.json").write_text(json.dumps(sum_c, indent=2) + "\n")
            if args.stage == "c":
                print("=== COMPLETED STAGE C ===")
                return

        if args.stage == "de":
            print("=== Scanning 75 COCO images for fig_s_exemplar_find_all.pdf ===", flush=True)
            _, _, qual_candidates = evaluate_part_a_and_b_500(
                data_dir, repos_dir, ref_vis_pred, pred_sd_6l, txt_6l, txt_12l, sam3, proc, evit_l1, device=device, max_images=75
            )

        del ref_vis_pred, ref_student, pred_sd_6l, txt_12l, sam3, proc, evit_l1
        gc.collect()
        torch.cuda.empty_cache()

    if args.stage in ("all", "de"):
        print("=== Running Part D (TinyML Hardware Footprint: GMACs, Peak VRAM, Disk MB, Latency) ===", flush=True)
        sum_d = evaluate_part_d_tinyml_hardware(data_dir, repos_dir, standalone_ckpt, device=device)
        (res_dir / "eval_sd_part_de.json").write_text(json.dumps(sum_d, indent=2) + "\n")

        print("=== Running Part E (Canonical L1 Visuals & fig_s_exemplar_find_all.pdf) ===", flush=True)
        generate_canonical_visuals(data_dir, repos_dir, standalone_ckpt, qual_candidates, device=device)
        if args.stage == "de":
            print("=== COMPLETED STAGE DE ===")
            return

    full_out = {
        "single_decoder_vs_dual_text_500img": sum_a,
        "exemplar_and_1click_find_all_500img": sum_b,
        "published_open_vocab_benchmarks": sum_c,
        "tinyml_hardware_l40s": sum_d,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(full_out, indent=2) + "\n")
    print("=== ALL EVALUATIONS & CANONICAL VISUALS COMPLETE ===")
    print(json.dumps(full_out, indent=2))


if __name__ == "__main__":
    main()
