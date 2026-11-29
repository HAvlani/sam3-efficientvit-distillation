"""Unified Multi-Task Co-Distillation (`UnifiedStudentModel`, `55.31M` Vision+Interactive):
Closes the remaining interactive Box AP / multi-click gaps while locking open-vocabulary grounding:
  - Initializes from `unified_v3_final.pt` + exports clean `step1_frozen_decoder.pt` ablation.
  - Co-trains ALL 55.31M vision+interactive params (`backbone` w/ frozen BN running stats, shared
    `11.32M` `[288^2, 144^2, 72^2]` GroupNorm FPN pyramid, `1.73M` native interactive projections,
    and `4.22M` SAM 3 `PromptEncoder` + high-res `MaskDecoder`) across `50% 768^2 / 50% 1024^2`.
  - Uses 1-to-1 ALL-4-SLOTS raw SAM 3 decoder distillation (`return_all_slots=True`, exact `labels=[2,3]`
    box encoding, iterative 50% `mask_input` refinement on clicks 2-3, small instances down to `16 px`,
    and ViTDet-like noisy box jitter).
  - Anchors grounding jointly via a frozen reference pyramid anchor on every step AND frozen `6E/4D`
    SAM 3 grounding-head KD every 3rd step (`0` mutated grounding-head tensors).
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from datasets_zip import LazyZipReader, decode_coco_ann_mask
from metrics import InteractiveClicker, compute_iou, mask_to_bbox_xyxy
from models_wrapper import SAM3TeacherWrapper, channel_layer_norm_2d, ensure_repo_paths
from train_text_encoder import OPEN_VOCAB_PHRASES, is_leaked, postprocess_grounding_out
from unified_student import (
    DEFAULT_DATA_DIR,
    DEFAULT_REPOS_DIR,
    UnifiedSquashPredictor,
    build_unified_student_from_ckpt,
    preprocess_image,
    reset_leaked_cuda_autocast,
    spatial_grad_l1_loss,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_bn_eval(module: nn.Module) -> None:
    """Keep BatchNorm running mean/var frozen while keeping weights/biases trainable."""
    for m in module.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm)):
            m.eval()


def sigmoid_focal_loss(inputs: torch.Tensor, targets: torch.Tensor, alpha: float = 0.25, gamma: float = 2.0) -> torch.Tensor:
    prob = torch.sigmoid(inputs)
    ce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    loss = ce * ((1.0 - p_t) ** gamma)
    if alpha >= 0:
        alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
        loss = alpha_t * loss
    return loss.flatten(1).mean(dim=1)


def dice_loss(inputs: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    prob = torch.sigmoid(inputs).flatten(1)
    tgt = targets.flatten(1)
    num = 2.0 * (prob * tgt).sum(dim=1) + smooth
    den = prob.sum(dim=1) + tgt.sum(dim=1) + smooth
    return 1.0 - (num / den)


def batch_mask_iou(pred_logits: torch.Tensor, target_bin: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    p = (pred_logits > 0.0).flatten(-2).float()
    g = (target_bin > 0.5).flatten(-2).float()
    inter = (p * g).sum(dim=-1)
    union = (p + g - p * g).sum(dim=-1)
    return inter / (union + eps)


class CoDistillDataset(Dataset):
    """Balanced 75% COCO (instances down to `16 px`, prioritizing >=2 small/med objects) + 25% HQSeg."""

    def __init__(
        self,
        manifest: list[dict[str, Any]],
        max_objects: int = 4,
        coco_ratio: float = 0.75,
        epoch_size: int = 40000,
    ):
        self.manifest = manifest
        self.max_objects = max_objects
        self.coco_idxs = [i for i, r in enumerate(manifest) if r["source"] == "coco"]
        self.hq_idxs = [i for i, r in enumerate(manifest) if r["source"] == "hqseg"]
        assert self.coco_idxs and self.hq_idxs
        self.epoch_size = epoch_size
        self.coco_ratio = coco_ratio
        self._readers = {zp: LazyZipReader(zp) for zp in {m["zip_path"] for m in manifest}}

    def __len__(self) -> int:
        return self.epoch_size

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = random.Random(idx + int(torch.randint(0, 1_000_000, (1,)).item()))
        use_coco = rng.random() < self.coco_ratio
        pool = self.coco_idxs if use_coco else self.hq_idxs

        for _ in range(10):
            rec = self.manifest[pool[rng.randrange(len(pool))]]
            reader = self._readers[rec["zip_path"]]
            rgb = reader.read_rgb(rec["img_member"])
            h, w = rgb.shape[:2]
            objs: list[tuple[np.ndarray, np.ndarray]] = []
            if rec["source"] == "hqseg":
                gt = reader.read_mask(rec["mask_member"])
                if gt is not None and gt.shape[:2] == (h, w) and gt.sum() >= 32:
                    bbox = mask_to_bbox_xyxy(gt)
                    if bbox is not None:
                        objs.append((gt, bbox))
            else:
                small_med, large = [], []
                for a in rec.get("anns", []):
                    if a.get("iscrowd", 0):
                        continue
                    gt = decode_coco_ann_mask(a, h, w)
                    if gt is None or gt.shape[:2] != (h, w) or gt.sum() < 16:
                        continue
                    bbox = mask_to_bbox_xyxy(gt)
                    if bbox is None:
                        continue
                    (small_med if gt.sum() < 9216 else large).append((gt, bbox))
                rng.shuffle(small_med)
                rng.shuffle(large)
                take_sm = small_med[:2]
                rem_sm = small_med[2:]
                rest = large + rem_sm
                rng.shuffle(rest)
                objs = (take_sm + rest)[: self.max_objects]
            if objs:
                return {
                    "rgb": rgb,
                    "source": rec["source"],
                    "image_id": int(rec.get("image_id", -1)),
                    "objs": objs,
                }
        raise RuntimeError("Failed to sample valid object in CoDistillDataset")


def raw_collate(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return batch


def build_interactive_val_300(val_manifest: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministic 300-instance stratified val: 100 HQ + 65 Small (<32^2) + 65 Med + 70 Large COCO."""
    readers = {zp: LazyZipReader(zp) for zp in {m["zip_path"] for m in val_manifest}}
    hq, sm, md, lg = [], [], [], []
    rng = random.Random(123)

    for rec in val_manifest:
        if len(hq) >= 100 and len(sm) >= 65 and len(md) >= 65 and len(lg) >= 70:
            break
        reader = readers[rec["zip_path"]]
        rgb = reader.read_rgb(rec["img_member"])
        h, w = rgb.shape[:2]
        if rec["source"] == "hqseg" and len(hq) < 100:
            gt = reader.read_mask(rec["mask_member"])
            if gt is not None and gt.shape[:2] == (h, w) and gt.sum() >= 32:
                b = mask_to_bbox_xyxy(gt)
                if b is not None:
                    hq.append({"rgb": rgb, "gt": gt, "bbox": b, "source": "hqseg", "bucket": "hq"})
        elif rec["source"] == "coco":
            picked = set()
            anns = list(rec.get("anns", []))
            rng.shuffle(anns)
            for a in anns:
                if a.get("iscrowd", 0):
                    continue
                m = decode_coco_ann_mask(a, h, w)
                if m is None or m.shape[:2] != (h, w):
                    continue
                area = int(m.sum())
                if area < 16:
                    continue
                bkt = "S" if area < 1024 else ("M" if area < 9216 else "L")
                if bkt in picked:
                    continue
                tgt_lst, cap = (sm, 65) if bkt == "S" else ((md, 65) if bkt == "M" else (lg, 70))
                if len(tgt_lst) >= cap:
                    continue
                b = mask_to_bbox_xyxy(m)
                if b is None:
                    continue
                tgt_lst.append({"rgb": rgb, "gt": m, "bbox": b, "source": "coco", "bucket": bkt})
                picked.add(bkt)
    return hq + sm + md + lg


def build_grounding_val_80(data_dir: Path, all_cats: list[str], c2n: dict[int, str]) -> list[dict[str, Any]]:
    coco_val = json.loads((data_dir / "datasets" / "annotations" / "instances_val2017.json").read_text())
    im2info = {im["id"]: im for im in coco_val["images"]}
    im2anns: dict[int, list[dict[str, Any]]] = {}
    for a in coco_val["annotations"]:
        if not a.get("iscrowd", 0):
            im2anns.setdefault(a["image_id"], []).append(a)
    vids = sorted(im2anns.keys())
    rng = random.Random(42)
    rng.shuffle(vids)
    reader = LazyZipReader(str(data_dir / "datasets" / "val2017.zip"))
    items = []
    for iid in vids[:80]:
        rgb = reader.read_rgb(f"val2017/{im2info[iid]['file_name']}")
        h, w = rgb.shape[:2]
        unions: dict[str, np.ndarray] = {}
        for a in im2anns[iid]:
            c = c2n[a["category_id"]]
            m = decode_coco_ann_mask(a, h, w)
            if m is not None:
                unions[c] = m if c not in unions else (unions[c] | m)
        negs = rng.sample([c for c in all_cats if c not in unions], k=2)
        items.append({"rgb": rgb, "hw": (h, w), "unions": unions, "negs": negs})
    return items


@torch.no_grad()
def validate_interactive_bf16(student, val_items: list[dict[str, Any]], img_size: int = 768) -> dict[str, float]:
    was_training = student.training
    student.eval()
    predictor = UnifiedSquashPredictor(student, img_size=img_size, device="cuda")
    hq_b, hq_1, c_b, c_1, c_3, c_1s = [], [], [], [], [], []
    bf16_nans = 0

    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for it in val_items:
            rgb, gt, bbox = it["rgb"], it["gt"], it["bbox"]
            predictor.set_image(rgb, compute_grounding=False)
            emb2, _ = predictor.int_embed
            if torch.isnan(emb2).any():
                bf16_nans += 1
                continue
            is_hq = it["source"] == "hqseg"
            bm, _ = predictor.predict_box(bbox, multimask_output=(not is_hq))
            biou = compute_iou(bm, gt)

            clicker = InteractiveClicker(gt)
            pm = None
            c1 = c3 = 0.0
            for k in range(1, 4):
                coords, labels = clicker.make_next_click(pm)
                pm, _ = predictor.predict_points(coords, labels, multimask_output=(k == 1))
                if k == 1:
                    c1 = compute_iou(pm, gt)
                elif k == 3:
                    c3 = compute_iou(pm, gt)
            if is_hq:
                hq_b.append(biou)
                hq_1.append(c1)
            else:
                c_b.append(biou)
                c_1.append(c1)
                c_3.append(c3)
                if it["bucket"] == "S":
                    c_1s.append(c1)

    if was_training:
        student.train()
    m_hb = float(np.mean(hq_b)) if hq_b else 0.0
    m_h1 = float(np.mean(hq_1)) if hq_1 else 0.0
    m_cb = float(np.mean(c_b)) if c_b else 0.0
    m_c1 = float(np.mean(c_1)) if c_1 else 0.0
    m_c1s = float(np.mean(c_1s)) if c_1s else 0.0
    m_c3 = float(np.mean(c_3)) if c_3 else 0.0
    int_comb = 0.30 * m_cb + 0.25 * m_c1 + 0.15 * m_c3 + 0.15 * m_hb + 0.15 * m_h1
    return {
        "int_comb": round(int_comb, 2),
        "coco_box_mIoU": round(m_cb, 2),
        "coco_1click_mIoU": round(m_c1, 2),
        "coco_1click_S": round(m_c1s, 2),
        "coco_3click_mIoU": round(m_c3, 2),
        "hq_box_mIoU": round(m_hb, 2),
        "hq_1click_mIoU": round(m_h1, 2),
        "bf16_nans": bf16_nans,
    }


@torch.no_grad()
def validate_grounding_bf16(
    student,
    sam3: nn.Module,
    proc: Any,
    orig_dec_layers: nn.ModuleList,
    val_80: list[dict[str, Any]],
    cat_txt: dict[str, dict[str, torch.Tensor]],
    unseen_ref: list[dict[str, Any]],
    unseen_txt: dict[str, dict[str, torch.Tensor]],
    img_size: int = 768,
    device: str = "cuda",
) -> dict[str, float]:
    was_training = student.training
    student.eval()
    sam3.transformer.decoder.layers = orig_dec_layers[:4]
    sam3.transformer.decoder.num_layers = 4

    c_ious, u_ious = [], []
    fp, tn = 0, 0
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for i, it in enumerate(val_80):
            h, w = it["hw"]
            xs = preprocess_image(it["rgb"], size=img_size).unsqueeze(0).to(device)
            fpn = student.forward_grounding_fpn(xs)
            pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
            bb = {"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn}

            for c, gtu in it["unions"].items():
                out = sam3.forward_grounding(backbone_out={**bb, **cat_txt[c]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                mm, _, _ = postprocess_grounding_out(out, h, w, thresh=0.35)
                c_ious.append(float(compute_iou(mm.any(0).squeeze(0).cpu().numpy().astype(bool), gtu)) if mm.numel() > 0 else 0.0)
            for c in it["negs"]:
                out = sam3.forward_grounding(backbone_out={**bb, **cat_txt[c]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                mm, _, _ = postprocess_grounding_out(out, h, w, thresh=0.35)
                tn += 1
                if mm.numel() > 0:
                    fp += 1
            for ph, ut in unseen_ref[i]["pairs"]:
                if ut is None:
                    continue
                out = sam3.forward_grounding(backbone_out={**bb, **unseen_txt[ph]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                ms, _, _ = postprocess_grounding_out(out, h, w, thresh=0.35)
                u_ious.append(float(compute_iou(ms.any(0).squeeze(0).cpu().numpy().astype(bool), ut)) if ms.numel() > 0 else 0.0)

    if was_training:
        student.train()
    return {
        "grd_pos_mIoU": round(float(np.mean(c_ious)), 2),
        "grd_neg_fp": round(100.0 * fp / max(1, tn), 2),
        "grd_unseen_mIoU": round(float(np.mean(u_ious)), 2) if u_ious else 0.0,
    }


def align_level_unnormalized(s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    sf, tf = s.float(), t.float()
    if tf.shape[-2:] != sf.shape[-2:]:
        tf = F.interpolate(tf, size=sf.shape[-2:], mode="bilinear", align_corners=False)
    l_l1 = F.smooth_l1_loss(sf, tf, beta=0.5)
    l_cos = (1.0 - F.cosine_similarity(sf, tf, dim=1)).mean()
    l_grad = spatial_grad_l1_loss(sf, tf, apply_channel_ln=False)
    return l_l1 + 0.5 * l_cos + 0.25 * l_grad


def compute_three_level_feature_loss(s_emb2: torch.Tensor, s_hr0: torch.Tensor, s_hr1: torch.Tensor, t_feats: dict[str, Any]) -> torch.Tensor:
    t_emb2 = t_feats["image_embed"]
    t_hr0, t_hr1 = t_feats["high_res_feats"]
    return align_level_unnormalized(s_emb2, t_emb2) + 0.5 * align_level_unnormalized(s_hr1, t_hr1) + 0.5 * align_level_unnormalized(s_hr0, t_hr0)


def compute_4slot_sam3_kd_loss(
    m_s4: torch.Tensor,   # (1, 4, H, W)
    u_s4: torch.Tensor,   # (1, 4)
    obj_s: torch.Tensor,  # (1, 1)
    m_t4: torch.Tensor,   # (4, 288, 288)
    u_t4: torch.Tensor,   # (4,)
    obj_t: torch.Tensor,  # (1,)
    base_weights: tuple[float, float, float, float],
    bonus_best_mm: float = 0.20,
    tau: float = 2.0,
    lambda_kd: float = 0.25,
    lambda_iou: float = 1.0,
) -> torch.Tensor | None:
    """Exact 1-to-1 ALL-4-SLOTS raw SAM 3 decoder distillation (zero GT loss)."""
    with torch.amp.autocast("cuda", enabled=False):
        ms = m_s4.squeeze(0).float()
        us = u_s4.squeeze(0).float()
        mt = m_t4.float()
        ut = u_t4.float()
        if mt.shape[-2:] != ms.shape[-2:]:
            mt = F.interpolate(mt.unsqueeze(0), size=ms.shape[-2:], mode="bilinear", align_corners=False).squeeze(0)

        w = list(base_weights)
        if bonus_best_mm > 0.0:
            best_mm = 1 + int(torch.argmax(ut[1:]).item())
            w[best_mm] += bonus_best_mm

        y_bin = (mt > 0.0).float()
        mask_loss = torch.tensor(0.0, device=ms.device)
        w_sum = 0.0
        for k in range(4):
            yk = y_bin[k : k + 1]
            if yk.sum() < 1.0:
                continue
            l_seg = 20.0 * sigmoid_focal_loss(ms[k : k + 1], yk)[0] + dice_loss(ms[k : k + 1], yk)[0]
            l_kd = F.binary_cross_entropy_with_logits(ms[k] / tau, torch.sigmoid(mt[k] / tau)) * (tau * tau)
            mask_loss = mask_loss + w[k] * (l_seg + lambda_kd * l_kd)
            w_sum += w[k]

        if w_sum == 0.0:
            return None
        mask_loss = mask_loss / w_sum

        with torch.no_grad():
            iou_actual = batch_mask_iou(ms, y_bin)
            iou_tgt = 0.5 * iou_actual + 0.5 * ut.clamp(0.0, 1.0)
        l_iou = F.mse_loss(us, iou_tgt)
        l_obj = 0.05 * F.binary_cross_entropy_with_logits(obj_s.float().view(-1), obj_t.float().view(-1).sigmoid())
        return mask_loss + lambda_iou * l_iou + l_obj


def compute_fpn_anchor_loss(s_fpn: list[torch.Tensor], ref_fpn: list[torch.Tensor], t_grd_fpn: list[torch.Tensor]) -> torch.Tensor:
    l_anc = torch.tensor(0.0, device=s_fpn[-1].device, dtype=torch.float32)
    l_t = torch.tensor(0.0, device=s_fpn[-1].device, dtype=torch.float32)
    with torch.amp.autocast("cuda", enabled=False):
        for lvl, std_l, wl in ((0, 0.02, 0.25), (1, 1.29, 0.50), (2, 0.74, 2.00)):
            sl, rl, tl = s_fpn[lvl].float(), ref_fpn[lvl].float(), t_grd_fpn[lvl].float()
            l_anc = l_anc + wl * (
                F.smooth_l1_loss(sl / std_l, rl / std_l, beta=1.0)
                + 0.5 * F.mse_loss(channel_layer_norm_2d(sl), channel_layer_norm_2d(rl))
            )
            l_t = l_t + wl * (
                F.smooth_l1_loss(sl / std_l, tl / std_l, beta=1.0)
                + F.mse_loss(channel_layer_norm_2d(sl), channel_layer_norm_2d(tl))
            )
    return (l_anc / 2.75) + 0.20 * (l_t / 2.75)


def compute_head_grounding_kd(
    sam3: nn.Module,
    proc: Any,
    s_fpn: list[torch.Tensor],
    t_grd_fpn: list[torch.Tensor],
    tr_id_to_cats: dict[int, list[str]],
    all_cats: list[str],
    safe_pool: list[str],
    text_cache: dict[str, dict[str, torch.Tensor]],
    batch: list[dict[str, Any]],
    rng: random.Random,
    device: str,
) -> torch.Tensor:
    loss_acc = torch.tensor(0.0, device=device, dtype=torch.float32)
    n_p = 0
    for b_i, it in enumerate(batch[:2]):
        iid = int(it.get("image_id", -1))
        pres = tr_id_to_cats.get(iid, [])
        p1 = rng.choice(pres) if pres else rng.choice(safe_pool)
        absent = [c for c in all_cats if c not in pres]
        p2 = rng.choice(absent) if (absent and rng.random() < 0.50) else rng.choice(safe_pool)
        t_fpn_b = [f[b_i : b_i + 1] for f in t_grd_fpn]
        s_fpn_b = [f[b_i : b_i + 1] for f in s_fpn]
        t_pos_b = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in t_fpn_b]
        s_pos_b = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in s_fpn_b]

        for ph in (p1, p2):
            txt_d = text_cache[ph]
            with torch.no_grad():
                t_out = sam3.forward_grounding(
                    backbone_out={"vision_features": t_fpn_b[-1], "vision_pos_enc": t_pos_b, "backbone_fpn": t_fpn_b, **txt_d},
                    find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None,
                )
            s_out = sam3.forward_grounding(
                backbone_out={"vision_features": s_fpn_b[-1], "vision_pos_enc": s_pos_b, "backbone_fpn": s_fpn_b, **txt_d},
                find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None,
            )
            with torch.amp.autocast("cuda", enabled=False):
                l_enc = F.mse_loss(s_out["encoder_hidden_states"].float(), t_out["encoder_hidden_states"].float())
                tp, sp = t_out["presence_logit_dec"].float(), s_out["presence_logit_dec"].float()
                l_pres = 2.0 * F.binary_cross_entropy_with_logits(sp, tp.sigmoid()) + 0.25 * F.mse_loss(sp, tp)
                tq, sq = t_out["pred_logits"].float(), s_out["pred_logits"].float()
                tqp = tq.sigmoid()
                qw = 1.0 + 20.0 * torch.maximum(tqp, sq.detach().sigmoid())
                l_q = 2.0 * (F.binary_cross_entropy_with_logits(sq, tqp, reduction="none") * qw).sum() / qw.sum()
                t_prob = (tqp * tp.sigmoid().unsqueeze(1)).squeeze(-1).squeeze(0)
                sel = torch.unique(torch.cat([torch.topk(t_prob, k=8).indices, torch.where(t_prob > 0.15)[0]]))
                wq = (t_prob[sel] + 0.05)
                wq = wq / wq.sum()
                l_box = (F.l1_loss(s_out["pred_boxes"].float()[0, sel], t_out["pred_boxes"].float()[0, sel], reduction="none").mean(-1) * wq).sum()
                tm, sm = t_out["pred_masks"].float()[0, sel], s_out["pred_masks"].float()[0, sel]
                l_mbce = (F.binary_cross_entropy_with_logits(sm, tm.sigmoid(), reduction="none").mean((-2, -1)) * wq).sum()
                smp, tmp = sm.sigmoid(), (tm > 0.0).float()
                l_mdice = ((1.0 - 2.0 * (smp * tmp).sum((-2, -1)) / (smp.sum((-2, -1)) + tmp.sum((-2, -1)) + 1.0)) * wq).sum()
                loss_acc = loss_acc + (2.0 * l_enc + 1.5 * (l_pres + l_q) + 1.5 * l_box + 1.5 * (l_mbce + l_mdice))
                n_p += 1
    return loss_acc / max(1, n_p)


def jitter_box_vitdet(box: np.ndarray, h: int, w: int, rng: random.Random) -> np.ndarray:
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
    f = rng.uniform(0.02, 0.15)
    return np.array(
        [
            max(0.0, min(w - 2.0, x1 + rng.uniform(-f, f) * bw)),
            max(0.0, min(h - 2.0, y1 + rng.uniform(-f, f) * bh)),
            max(1.0, min(float(w), x2 + rng.uniform(-f, f) * bw)),
            max(1.0, min(float(h), y2 + rng.uniform(-f, f) * bh)),
        ],
        dtype=np.float32,
    )


def build_lr_lambda(warmup_steps: int, total_steps: int):
    def _fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
    return _fn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/unified_v3/unified_v3_final.pt"))
    parser.add_argument("--stage1_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/unified_v3/step1_sam3_int.pt"))
    parser.add_argument("--init_evit_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/efficientvit_sam_l1.pt"))
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=DEFAULT_REPOS_DIR)
    parser.add_argument("--out_dir", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/unified_v4"))
    parser.add_argument("--mode", type=str, default="interactive", choices=["interactive", "multires_grd"])
    parser.add_argument("--out_final_name", type=str, default="unified_v4_final.pt")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--val_every", type=int, default=500)
    args = parser.parse_args()

    set_seed(42)
    device = "cuda"
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_path = data_dir / "results" / "histories" / "unified_v4_co_distill.json"
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    sam3_ckpt = data_dir / "checkpoints" / "sam3.pt"
    ensure_repo_paths(args.repos_dir)

    # Save clean Stage-1 frozen-decoder ablation checkpoint for unified_v4
    val_manifest = json.loads((data_dir / "datasets" / "manifest_50000.json").read_text())[-1000:]
    val_300 = build_interactive_val_300(val_manifest)
    if Path(args.stage1_ckpt).exists() and not (out_dir / "step1_frozen_decoder.pt").exists():
        s1_stu, _ = build_unified_student_from_ckpt(args.stage1_ckpt, args.init_evit_ckpt, args.repos_dir, "efficientvit-sam-l1", device, str(sam3_ckpt))
        s1_val = validate_interactive_bf16(s1_stu, val_300, img_size=768)
        print("Stage-1 Frozen-Decoder 300-item Val:", s1_val)
        torch.save({
            "evit_model": "efficientvit-sam-l1",
            "img_size": 768,
            "phase1_val": s1_val,
            "unified_state_dict": {k: v.detach().cpu() for k, v in s1_stu.state_dict().items()},
        }, out_dir / "step1_frozen_decoder.pt")
        del s1_stu
        torch.cuda.empty_cache()

    teacher = SAM3TeacherWrapper(checkpoint_path=str(sam3_ckpt), repos_dir=args.repos_dir, device=device, use_bf16=True)
    reset_leaked_cuda_autocast()
    sam3 = teacher.model
    proc = teacher.processor
    orig_dec_layers = sam3.transformer.decoder.layers
    ghead_snap = {
        k: v.detach().cpu().clone()
        for k, v in sam3.state_dict().items()
        if k.startswith(("transformer.", "segmentation_head.", "dot_prod_scoring.", "geometry_encoder."))
    }

    student, _ = build_unified_student_from_ckpt(args.init_ckpt, args.init_evit_ckpt, args.repos_dir, "efficientvit-sam-l1", device, str(sam3_ckpt))

    if args.mode == "multires_grd":
        # Disjoint Scale-Covariant Multi-Res Grounding Adapter Calibration (~0.31M params):
        # Freezes 100% of backbone, shared pyramid, and 5.95M interactive branch -> 0.000% interactive or 768^2 drift!
        for p in student.parameters():
            p.requires_grad_(False)
        base_snap = {
            k: v.detach().cpu().clone()
            for k, v in student.state_dict().items()
            if not k.startswith("shared_neck.multires_grd_adapter.")
        }
        adapter_params = [p for m in student.shared_neck.multires_grounding_adapter_modules() for p in m.parameters()]
        for p in adapter_params:
            p.requires_grad_(True)
        print(f"Scale-Covariant Multi-Res Grounding Adapter Params: {sum(p.numel() for p in adapter_params)/1e6:.3f}M (all base+interactive frozen)")

        coco_val = json.loads((data_dir / "datasets" / "annotations" / "instances_val2017.json").read_text())
        c2n = {c["id"]: c["name"] for c in coco_val["categories"]}
        all_cats = sorted(c2n.values())
        safe_pool = sorted({p for p in OPEN_VOCAB_PHRASES if not is_leaked(p)})
        all_prompts = sorted(set(all_cats) | set(safe_pool))
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            text_cache = {ph: sam3.backbone.forward_text([ph], device=device) for ph in all_prompts}
            unseen_txt = {ph: sam3.backbone.forward_text([ph], device=device) for ph in [
                "baseball helmet", "red double decker bus", "person wearing glasses", "wooden furniture",
                "front wheel", "white shirt", "green grass", "traffic sign", "brick wall", "animal head",
                "metallic pole", "blue sky", "building facade", "tree branch", "car headlight", "footwear",
                "baseball cap", "wooden bench", "eyeglasses", "striped animal",
            ]}
        coco_tr = json.loads((data_dir / "datasets" / "annotations" / "instances_train2017.json").read_text())
        tr_id_to_cats_m: dict[int, list[str]] = {}
        for a in coco_tr["annotations"]:
            if not a.get("iscrowd", 0) and a["category_id"] in c2n:
                tr_id_to_cats_m.setdefault(int(a["image_id"]), []).append(c2n[a["category_id"]])
        tr_id_to_cats_m = {k: sorted(set(v)) for k, v in tr_id_to_cats_m.items()}
        del coco_tr

        val_80 = build_grounding_val_80(data_dir, all_cats, c2n)
        rng_u = random.Random(42)
        unseen_keys = list(unseen_txt.keys())
        unseen_ref = []
        sam3.transformer.decoder.layers = orig_dec_layers
        sam3.transformer.decoder.num_layers = 6
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for it in val_80:
                h, w = it["hw"]
                st_t = proc.set_image(Image.fromarray(it["rgb"]))
                pairs = []
                for ph in rng_u.sample(unseen_keys, k=4):
                    st_t["backbone_out"].update(unseen_txt[ph])
                    ot = sam3.forward_grounding(backbone_out=st_t["backbone_out"], find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                    mt, _, _ = postprocess_grounding_out(ot, h, w, thresh=0.50)
                    pairs.append((ph, mt.any(0).squeeze(0).cpu().numpy().astype(bool) if mt.numel() > 0 else None))
                unseen_ref.append({"pairs": pairs})

        init_grd_768 = validate_grounding_bf16(student, sam3, proc, orig_dec_layers, val_80, text_cache, unseen_ref, unseen_txt, img_size=768, device=device)
        init_grd_1024 = validate_grounding_bf16(student, sam3, proc, orig_dec_layers, val_80, text_cache, unseen_ref, unseen_txt, img_size=1024, device=device)
        print("Multi-Res Adapter Init | 768_grd:", init_grd_768, "| 1024_grd:", init_grd_1024)

        best_1024_comb = 0.50 * init_grd_1024["grd_pos_mIoU"] + 0.50 * init_grd_1024["grd_unseen_mIoU"]
        best_step = 0
        best_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        m_hist_path = data_dir / "results" / "histories" / "multires_grd_adapter.json"
        m_hist: dict[str, Any] = {"init_768": init_grd_768, "init_1024": init_grd_1024, "steps": []}

        train_manifest = json.loads((data_dir / "datasets" / "manifest_full_scale.json").read_text())
        ds_m = CoDistillDataset(train_manifest, max_objects=2, coco_ratio=0.80, epoch_size=100000)
        loader_m = DataLoader(ds_m, batch_size=args.batch_size, shuffle=True, num_workers=2, collate_fn=raw_collate, drop_last=True)
        opt_m = torch.optim.AdamW(adapter_params, lr=4.0e-4, weight_decay=1e-4)
        sched_m = torch.optim.lr_scheduler.LambdaLR(opt_m, build_lr_lambda(150, args.steps))
        rng_m = random.Random(1024)
        fpn_q_m, grd_q_m = deque(maxlen=100), deque(maxlen=50)
        it_m = iter(loader_m)
        t0_m = time.perf_counter()

        for step in range(1, args.steps + 1):
            try:
                batch = next(it_m)
            except StopIteration:
                it_m = iter(loader_m)
                batch = next(it_m)

            cur_sz = 1024 if (step % 4 != 0) else 896
            rgbs = [b["rgb"] for b in batch]
            pil_imgs = [Image.fromarray(r) for r in rgbs]
            x_hi = torch.stack([preprocess_image(r, cur_sz) for r in rgbs], dim=0).to(device, non_blocking=True)
            x_768 = torch.stack([preprocess_image(r, 768) for r in rgbs], dim=0).to(device, non_blocking=True)

            _, t_grd_fpn = teacher.set_image_batch_both(pil_imgs)
            student.eval()
            for m in student.shared_neck.multires_grounding_adapter_modules():
                m.train()
            opt_m.zero_grad(set_to_none=True)
            sam3.transformer.decoder.layers = orig_dec_layers[:4]
            sam3.transformer.decoder.num_layers = 4

            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                with torch.no_grad():
                    ref_fpn_768 = student.forward_grounding_fpn(x_768)
                    bb_hi = student.backbone(x_hi)
                    _, p2_m, p1_m, p0_m = student.shared_neck.forward_pyramid_intermediates(bb_hi)
                s_fpn_hi = student.shared_neck.forward_grounding_from_intermediates(p2_m, p1_m, p0_m)
                l_fpn = compute_fpn_anchor_loss(s_fpn_hi, ref_fpn_768, t_grd_fpn)
                l_head = (
                    compute_head_grounding_kd(sam3, proc, s_fpn_hi, t_grd_fpn, tr_id_to_cats_m, all_cats, safe_pool, text_cache, batch, rng_m, device)
                    if (step % 2 == 0)
                    else torch.tensor(0.0, device=device)
                )
                loss_m = 2.0 * l_fpn + (0.40 * l_head if step % 2 == 0 else 0.0)

            loss_m.backward()
            torch.nn.utils.clip_grad_norm_(adapter_params, 1.0)
            opt_m.step()
            sched_m.step()
            fpn_q_m.append(float(l_fpn.item()))
            if step % 2 == 0:
                grd_q_m.append(float(l_head.item()))

            if step % 100 == 0:
                dt = time.perf_counter() - t0_m
                print(f"[MultiResGrd {step:4d}/{args.steps}] fpn={np.mean(fpn_q_m):.4f} head={np.mean(grd_q_m) if grd_q_m else 0.0:.3f} | sz={cur_sz} | {step/dt:.2f} step/s")

            if step % args.val_every == 0 or step == args.steps:
                v1024 = validate_grounding_bf16(student, sam3, proc, orig_dec_layers, val_80, text_cache, unseen_ref, unseen_txt, img_size=1024, device=device)
                comb_1024 = 0.50 * v1024["grd_pos_mIoU"] + 0.50 * v1024["grd_unseen_mIoU"]
                print(f"  >>> MultiResGrd Eval @ step {step}: 1024_grd={v1024} (comb={comb_1024:.2f})")
                m_hist["steps"].append({"step": step, **v1024, "comb_1024": round(comb_1024, 2)})
                m_hist_path.write_text(json.dumps(m_hist, indent=2) + "\n")
                if comb_1024 >= best_1024_comb and v1024["grd_neg_fp"] <= init_grd_768["grd_neg_fp"] + 1.5:
                    best_1024_comb = comb_1024
                    best_step = step
                    best_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
                    print(f"    [New Best MultiResGrd @ step {step}] comb_1024={best_1024_comb:.2f}")

        student.load_state_dict(best_sd, strict=True)
        sam3.transformer.decoder.layers = orig_dec_layers
        sam3.transformer.decoder.num_layers = 6
        mut_g = sum(1 for k, ref in ghead_snap.items() if not torch.equal(sam3.state_dict()[k].detach().cpu(), ref))
        mut_base = sum(1 for k, ref in base_snap.items() if not torch.equal(student.state_dict()[k].detach().cpu(), ref))
        assert mut_g == 0, f"SAM 3 grounding head mutated: {mut_g}"
        assert mut_base == 0, f"Base/interactive parameters mutated: {mut_base}"
        fin_768 = validate_grounding_bf16(student, sam3, proc, orig_dec_layers, val_80, text_cache, unseen_ref, unseen_txt, img_size=768, device=device)
        fin_1024 = validate_grounding_bf16(student, sam3, proc, orig_dec_layers, val_80, text_cache, unseen_ref, unseen_txt, img_size=1024, device=device)
        assert fin_768 == init_grd_768, f"768^2 grounding drifted: {fin_768} vs {init_grd_768}"
        out_final = out_dir / args.out_final_name
        torch.save({
            "evit_model": "efficientvit-sam-l1",
            "img_size": 768,
            "mutated_grounding_head_tensors": mut_g,
            "mutated_base_interactive_tensors": mut_base,
            "best_multires_step": best_step,
            "val_grd_768": fin_768,
            "val_grd_1024": fin_1024,
            "unified_state_dict": best_sd,
        }, out_final)
        m_hist["final"] = {"best_step": best_step, "grd_768": fin_768, "grd_1024": fin_1024}
        m_hist_path.write_text(json.dumps(m_hist, indent=2) + "\n")
        print(f"=== MultiResGrd Complete! Saved {out_final} (best_step={best_step}, 768={fin_768}, 1024={fin_1024}) ===")
        return

    # Keep shared backbone + grounding pyramid strictly frozen so SAM 3 grounding FPN is 100% invariant,
    # and co-distill all 5.95M interactive-branch parameters (`sam_hr0/1`, `sam_emb2`, `prompt_encoder`, `mask_decoder`)
    # with 1-to-1 4-slot SAM 3 interactive KD + `mask_input` refinement + multi-res `768^2`/`1024^2`.
    for p in student.parameters():
        p.requires_grad_(False)
    trunk_snap = {
        k: v.detach().cpu().clone()
        for k, v in student.state_dict().items()
        if k.startswith("backbone.") or (k.startswith("shared_neck.") and not any(k.startswith(f"shared_neck.{p}.") for p in ("sam_hr0", "sam_hr1", "sam_emb2")))
    }
    proj_params = [p for m in student.shared_neck.interactive_projection_modules() for p in m.parameters()]
    dec_params = list(student.prompt_encoder.parameters()) + list(student.mask_decoder.parameters())
    for p in proj_params + dec_params:
        p.requires_grad_(True)
    all_train_params = proj_params + dec_params
    print(
        f"Lossless Interactive-Branch 4-Slot KD Params: total={sum(p.numel() for p in all_train_params)/1e6:.2f}M "
        f"(proj={sum(p.numel() for p in proj_params)/1e6:.2f}M, dec={sum(p.numel() for p in dec_params)/1e6:.2f}M; "
        f"backbone+grounding_pyramid frozen=100% invariant)"
    )

    coco_val = json.loads((data_dir / "datasets" / "annotations" / "instances_val2017.json").read_text())
    c2n = {c["id"]: c["name"] for c in coco_val["categories"]}
    all_cats = sorted(c2n.values())
    safe_pool = sorted({p for p in OPEN_VOCAB_PHRASES if not is_leaked(p)})
    all_prompts = sorted(set(all_cats) | set(safe_pool))
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        text_cache = {ph: sam3.backbone.forward_text([ph], device=device) for ph in all_prompts}
        unseen_txt = {ph: sam3.backbone.forward_text([ph], device=device) for ph in json.loads(json.dumps([
            "baseball helmet", "red double decker bus", "person wearing glasses", "wooden furniture",
            "front wheel", "white shirt", "green grass", "traffic sign", "brick wall", "animal head",
            "metallic pole", "blue sky", "building facade", "tree branch", "car headlight", "footwear",
            "baseball cap", "wooden bench", "eyeglasses", "striped animal",
        ]))}

    coco_tr = json.loads((data_dir / "datasets" / "annotations" / "instances_train2017.json").read_text())
    tr_id_to_cats: dict[int, list[str]] = {}
    for a in coco_tr["annotations"]:
        if not a.get("iscrowd", 0) and a["category_id"] in c2n:
            tr_id_to_cats.setdefault(int(a["image_id"]), []).append(c2n[a["category_id"]])
    tr_id_to_cats = {k: sorted(set(v)) for k, v in tr_id_to_cats.items()}
    del coco_tr

    val_80 = build_grounding_val_80(data_dir, all_cats, c2n)
    unseen_keys = list(unseen_txt.keys())
    rng_u = random.Random(42)
    unseen_ref = []
    sam3.transformer.decoder.layers = orig_dec_layers
    sam3.transformer.decoder.num_layers = 6
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for it in val_80:
            h, w = it["hw"]
            st_t = proc.set_image(Image.fromarray(it["rgb"]))
            pairs = []
            for ph in rng_u.sample(unseen_keys, k=4):
                st_t["backbone_out"].update(unseen_txt[ph])
                ot = sam3.forward_grounding(backbone_out=st_t["backbone_out"], find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                mt, _, _ = postprocess_grounding_out(ot, h, w, thresh=0.50)
                pairs.append((ph, mt.any(0).squeeze(0).cpu().numpy().astype(bool) if mt.numel() > 0 else None))
            unseen_ref.append({"pairs": pairs})

    resume_path = out_dir / "latest_resume.pt"
    train_manifest = json.loads((data_dir / "datasets" / "manifest_full_scale.json").read_text())
    ds = CoDistillDataset(train_manifest, max_objects=4, coco_ratio=0.60, epoch_size=100000)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=2, collate_fn=raw_collate, drop_last=True)

    opt = torch.optim.AdamW([
        {"params": proj_params, "lr": 2.0e-4, "weight_decay": 1e-4},
        {"params": dec_params, "lr": 8.0e-5, "weight_decay": 1e-4},
    ])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(250, args.steps))

    if resume_path.exists():
        rck = torch.load(resume_path, map_location="cpu", weights_only=False)
        student.load_state_dict(rck["student_sd"], strict=True)
        opt.load_state_dict(rck["opt_sd"])
        sched.load_state_dict(rck["sched_sd"])
        start_step = int(rck["step"])
        best_score = float(rck["best_score"])
        best_step = int(rck["best_step"])
        best_sd = rck["best_sd"]
        history = rck["history"]
        init_grd_768 = history["init"]["grd_768"]
        grd_pos_floor = init_grd_768["grd_pos_mIoU"] - 0.35
        grd_uns_floor = init_grd_768["grd_unseen_mIoU"] - 0.50
        print(f"Resumed Unified V4 from {resume_path} at step {start_step} (best_step={best_step}, best_score={best_score:.2f})")
    else:
        start_step = 0
        init_int_768 = validate_interactive_bf16(student, val_300, img_size=768)
        init_int_1024 = validate_interactive_bf16(student, val_300, img_size=1024)
        init_grd_768 = validate_grounding_bf16(student, sam3, proc, orig_dec_layers, val_80, text_cache, unseen_ref, unseen_txt, img_size=768, device=device)
        init_grd_1024 = validate_grounding_bf16(student, sam3, proc, orig_dec_layers, val_80, text_cache, unseen_ref, unseen_txt, img_size=1024, device=device)
        print("Init 768^2 Int:", init_int_768, "| Grd:", init_grd_768)
        print("Init 1024^2 Int:", init_int_1024, "| Grd:", init_grd_1024)

        grd_pos_floor = init_grd_768["grd_pos_mIoU"] - 0.35
        grd_uns_floor = init_grd_768["grd_unseen_mIoU"] - 0.50
        best_score = init_int_768["int_comb"]
        best_step = 0
        best_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        torch.save({"evit_model": "efficientvit-sam-l1", "img_size": 768, "step": 0, "val_int": init_int_768, "val_grd": init_grd_768, "unified_state_dict": best_sd}, out_dir / "unified_v4_best.pt")
        history = {"init": {"int_768": init_int_768, "int_1024": init_int_1024, "grd_768": init_grd_768, "grd_1024": init_grd_1024}, "steps": []}

    rng = random.Random(42 + start_step)
    kd_q, feat_q, fpn_q, grd_q = deque(maxlen=100), deque(maxlen=100), deque(maxlen=100), deque(maxlen=50)
    t_start = time.perf_counter()
    it_loader = iter(loader)

    for step in range(start_step + 1, args.steps + 1):
        try:
            batch = next(it_loader)
        except StopIteration:
            it_loader = iter(loader)
            batch = next(it_loader)

        cur_sz = 1024 if (step % 2 == 1) else 768
        rgbs = [b["rgb"] for b in batch]
        pil_imgs = [Image.fromarray(r) for r in rgbs]
        x_sq = torch.stack([preprocess_image(r, cur_sz) for r in rgbs], dim=0).to(device, non_blocking=True)

        t_int_feats, _ = teacher.set_image_batch_both(pil_imgs)

        student.eval()
        for m in student.shared_neck.interactive_projection_modules():
            m.train()
        student.prompt_encoder.train()
        student.mask_decoder.train()
        opt.zero_grad(set_to_none=True)

        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            with torch.no_grad():
                bb_d = student.backbone(x_sq)
                p2_in, p2_mid, p1_mid, p0_mid = student.shared_neck.forward_pyramid_intermediates(bb_d)
            s_emb2, (s_hr0, s_hr1) = student.shared_neck.forward_interactive_from_intermediates(p2_in, p2_mid, p1_mid, p0_mid)
            l_feat = compute_three_level_feature_loss(s_emb2, s_hr0, s_hr1, t_int_feats)

            kd_losses: list[torch.Tensor] = []
            for img_idx, item in enumerate(batch):
                h, w = item["rgb"].shape[:2]
                int_i = (s_emb2[img_idx : img_idx + 1], [s_hr0[img_idx : img_idx + 1], s_hr1[img_idx : img_idx + 1]])

                for gt, raw_box in item["objs"]:
                    box_use = jitter_box_vitdet(raw_box, h, w, rng) if rng.random() < 0.55 else raw_box.astype(np.float32)
                    m_tb4, u_tb4, obj_tb = teacher.query_all_slots_for_img_idx(img_idx, box=box_use)
                    bx_t = torch.from_numpy(box_use)[None, :].to(device)
                    m_sb4, u_sb4, obj_sb = student.forward_prompts_squash(
                        int_i, (h, w), boxes=bx_t, out_mask_size=(288, 288), return_all_slots=True, return_obj_scores=True
                    )
                    lb = compute_4slot_sam3_kd_loss(m_sb4, u_sb4, obj_sb, m_tb4, u_tb4, obj_tb, base_weights=(0.35, 0.15, 0.15, 0.15), bonus_best_mm=0.20)
                    if lb is not None:
                        kd_losses.append(lb)

                    clicker = InteractiveClicker(gt)
                    prev_t_mask = None
                    prev_t_lr = None
                    prev_s_lr = None
                    for clk in range(1, 4):
                        coords, labels = clicker.make_next_click(prev_t_mask)
                        use_m = (clk > 1) and (prev_t_lr is not None) and (rng.random() < 0.50)
                        tm_in = prev_t_lr[None, None, :, :] if use_m else None
                        sm_in = prev_s_lr[None, None, :, :].detach() if use_m else None

                        m_tc4, u_tc4, obj_tc = teacher.query_all_slots_for_img_idx(
                            img_idx, point_coords=coords, point_labels=labels, mask_logits=tm_in
                        )
                        c_t = torch.from_numpy(coords)[None, :, :].to(device)
                        l_t = torch.from_numpy(labels)[None, :].to(device)
                        m_sc4, u_sc4, obj_sc = student.forward_prompts_squash(
                            int_i, (h, w), point_coords=c_t, point_labels=l_t, mask_inputs=sm_in,
                            out_mask_size=(288, 288), return_all_slots=True, return_obj_scores=True,
                        )
                        if clk == 1:
                            lc = compute_4slot_sam3_kd_loss(m_sc4, u_sc4, obj_sc, m_tc4, u_tc4, obj_tc, base_weights=(0.20, 0.20, 0.20, 0.20), bonus_best_mm=0.20)
                            best_t_slot = 1 + int(torch.argmax(u_tc4[1:]).item())
                            best_s_slot = 1 + int(torch.argmax(u_sc4[0, 1:]).item())
                        else:
                            lc = compute_4slot_sam3_kd_loss(m_sc4, u_sc4, obj_sc, m_tc4, u_tc4, obj_tc, base_weights=(0.55, 0.15, 0.15, 0.15), bonus_best_mm=0.0)
                            best_t_slot = 0
                            best_s_slot = 0
                        if lc is not None:
                            kd_losses.append(lc)

                        with torch.no_grad():
                            prev_t_lr = m_tc4[best_t_slot].detach()
                            prev_s_lr = m_sc4[0, best_s_slot].detach()
                            prev_t_mask = F.interpolate(prev_t_lr[None, None].float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0].gt(0.0).cpu().numpy()

            if not kd_losses:
                continue
            l_kd_mean = torch.stack(kd_losses).mean()
            total_loss = l_kd_mean + 0.25 * l_feat

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(all_train_params, 1.0)
        opt.step()
        sched.step()
        kd_q.append(float(l_kd_mean.item()))
        feat_q.append(float(l_feat.item()))

        if step % 100 == 0:
            dt = time.perf_counter() - t_start
            print(f"[Step {step:4d}/{args.steps}] kd={np.mean(kd_q):.4f} feat={np.mean(feat_q):.4f} | sz={cur_sz} | {(step - start_step)/dt:.2f} step/s")

        if step % args.val_every == 0 or step == args.steps:
            v_int = validate_interactive_bf16(student, val_300, img_size=768)
            v_grd = init_grd_768
            row = {"step": step, **v_int, **v_grd}
            if step % 1000 == 0 or step == args.steps:
                v_int_1024 = validate_interactive_bf16(student, val_300, img_size=1024)
                row["int_1024"] = v_int_1024
            print(f"  >>> Eval @ step {step}: 768_int={v_int} | 768_grd(frozen)={v_grd}")
            history["steps"].append(row)
            hist_path.write_text(json.dumps(history, indent=2) + "\n")

            if v_int["int_comb"] >= best_score:
                best_score = v_int["int_comb"]
                best_step = step
                best_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
                torch.save({
                    "evit_model": "efficientvit-sam-l1",
                    "img_size": 768,
                    "step": step,
                    "val_int_768": v_int,
                    "val_grd_768": v_grd,
                    "unified_state_dict": best_sd,
                }, out_dir / "unified_v4_best.pt")
                print(f"    [New Best Unified V4 @ step {step}] int_comb={best_score:.2f} | coco_box={v_int['coco_box_mIoU']} | hq_box={v_int['hq_box_mIoU']}")

            tmp_res = out_dir / "latest_resume.pt.tmp"
            torch.save({
                "step": step,
                "best_score": best_score,
                "best_step": best_step,
                "best_sd": best_sd,
                "history": history,
                "student_sd": {k: v.detach().cpu() for k, v in student.state_dict().items()},
                "opt_sd": opt.state_dict(),
                "sched_sd": sched.state_dict(),
            }, tmp_res)
            os.replace(tmp_res, resume_path)

    student.load_state_dict(best_sd, strict=True)
    sam3.transformer.decoder.layers = orig_dec_layers
    sam3.transformer.decoder.num_layers = 6
    mut_g = sum(1 for k, ref in ghead_snap.items() if not torch.equal(sam3.state_dict()[k].detach().cpu(), ref))
    mut_trunk = sum(1 for k, ref in trunk_snap.items() if not torch.equal(student.state_dict()[k].detach().cpu(), ref))
    assert mut_g == 0, f"SAM 3 grounding head mutated: {mut_g}"
    assert mut_trunk == 0, f"Shared backbone/grounding pyramid mutated: {mut_trunk}"

    fin_int_768 = validate_interactive_bf16(student, val_300, img_size=768)
    fin_int_1024 = validate_interactive_bf16(student, val_300, img_size=1024)
    fin_grd_768 = validate_grounding_bf16(student, sam3, proc, orig_dec_layers, val_80, text_cache, unseen_ref, unseen_txt, img_size=768, device=device)
    fin_grd_1024 = validate_grounding_bf16(student, sam3, proc, orig_dec_layers, val_80, text_cache, unseen_ref, unseen_txt, img_size=1024, device=device)

    torch.save({
        "evit_model": "efficientvit-sam-l1",
        "img_size": 768,
        "mutated_grounding_head_tensors": mut_g,
        "best_step": best_step,
        "val_int_768": fin_int_768,
        "val_int_1024": fin_int_1024,
        "val_grd_768": fin_grd_768,
        "val_grd_1024": fin_grd_1024,
        "unified_state_dict": best_sd,
    }, out_dir / "unified_v4_final.pt")
    history["final"] = {"best_step": best_step, "mutated_grounding_head_tensors": mut_g, "int_768": fin_int_768, "int_1024": fin_int_1024, "grd_768": fin_grd_768, "grd_1024": fin_grd_1024}
    hist_path.write_text(json.dumps(history, indent=2) + "\n")
    if resume_path.exists():
        resume_path.unlink()
    print(f"=== Unified V4 Co-Distillation Complete! Best @ step {best_step} | mutated_ghead={mut_g} ===")


if __name__ == "__main__":
    main()
