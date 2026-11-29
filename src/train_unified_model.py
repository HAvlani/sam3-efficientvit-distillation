"""Clean Single-Resolution (`768^2`) Interface-Preserving Interactive Distillation (`UnifiedStudentModel`, `55.31M`):
- Keeps the Stage-1 aligned `38.04M` `EfficientViT-L1` trunk + `11.32M` `[288^2, 144^2, 72^2]`
  shared/grounding `GroupNorm` pyramid 100% bit-for-bit FROZEN (`0.00%` open-vocabulary / exemplar drift,
  preserving true single-pass encoding across all 4 modalities).
- Distills ONLY the disjoint `5.95M` interactive branch (`1.73M` projections + `4.22M` SAM 3
  `PromptEncoder` & high-res `MaskDecoder`) 100% at canonical `768^2` (`[288^2, 144^2, 72^2]`),
  purely from SAM 3 teacher predictions (`0` GT mask losses, `0` `ScaleAdapterBlock`):
    * Pure teacher `u_T` IoU regression + slot-ranking KL (no `batch_mask_iou(ms, mt)` corruption)
    * Balanced 45% box (exact + realistic ViTDet jitter) / 55% 1..3-click (with stateful `mask_input`)
    * Online 3-level `[288^2, 144^2, 72^2]` SAM 3 interactive feature alignment
"""
from __future__ import annotations

import argparse
from collections import deque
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
from models_wrapper import SAM3TeacherWrapper, ensure_repo_paths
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


class InteractiveKDDataset(Dataset):
    """Balanced 70% COCO (instances down to `16 px`, prioritizing small/med objects) + 30% HQSeg."""

    def __init__(
        self,
        manifest: list[dict[str, Any]],
        max_objects: int = 4,
        coco_ratio: float = 0.70,
        epoch_size: int = 100000,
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
        pool = self.coco_idxs if (rng.random() < self.coco_ratio) else self.hq_idxs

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
                objs = (small_med[:2] + large + small_med[2:])[: self.max_objects]
            if objs:
                return {"rgb": rgb, "source": rec["source"], "objs": objs}
        raise RuntimeError("Failed to sample valid object in InteractiveKDDataset")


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


@torch.no_grad()
def validate_interactive_bf16(student, val_items: list[dict[str, Any]]) -> dict[str, float]:
    was_training = student.training
    student.eval()
    predictor = UnifiedSquashPredictor(student, img_size=768, device="cuda")
    hq_b, hq_1, hq_3, c_b, c_1, c_3, c_1s = [], [], [], [], [], [], []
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
            pm = lr = None
            c1 = c3 = 0.0
            for k in range(1, 4):
                coords, labels = clicker.make_next_click(pm)
                pm, _, lr = predictor.predict_points(
                    coords, labels, multimask_output=(k == 1), mask_input=(lr if k > 1 else None), return_logits=True
                )
                if k == 1:
                    c1 = compute_iou(pm, gt)
                elif k == 3:
                    c3 = compute_iou(pm, gt)
            if is_hq:
                hq_b.append(biou)
                hq_1.append(c1)
                hq_3.append(c3)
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
    m_h3 = float(np.mean(hq_3)) if hq_3 else 0.0
    m_cb = float(np.mean(c_b)) if c_b else 0.0
    m_c1 = float(np.mean(c_1)) if c_1 else 0.0
    m_c1s = float(np.mean(c_1s)) if c_1s else 0.0
    m_c3 = float(np.mean(c_3)) if c_3 else 0.0
    int_comb = 0.35 * m_cb + 0.25 * m_c1 + 0.15 * m_c3 + 0.125 * m_hb + 0.125 * m_h1
    return {
        "int_comb": round(int_comb, 2),
        "coco_box_mIoU": round(m_cb, 2),
        "coco_1click_mIoU": round(m_c1, 2),
        "coco_1click_S": round(m_c1s, 2),
        "coco_3click_stateful": round(m_c3, 2),
        "hq_box_mIoU": round(m_hb, 2),
        "hq_1click_mIoU": round(m_h1, 2),
        "hq_3click_stateful": round(m_h3, 2),
        "bf16_nans": bf16_nans,
    }


def align_level_unnormalized(s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    sf, tf = s.float(), t.float()
    if tf.shape[-2:] != sf.shape[-2:]:
        tf = F.interpolate(tf, size=sf.shape[-2:], mode="bilinear", align_corners=False)
    l_l1 = F.smooth_l1_loss(sf, tf, beta=0.5)
    l_cos = (1.0 - F.cosine_similarity(sf, tf, dim=1)).mean()
    l_grad = spatial_grad_l1_loss(sf, tf, apply_channel_ln=False)
    return l_l1 + 0.5 * l_cos + 0.25 * l_grad


def compute_three_level_feature_loss(
    s_emb2: torch.Tensor, s_hr0: torch.Tensor, s_hr1: torch.Tensor, t_feats: dict[str, Any]
) -> torch.Tensor:
    t_emb2 = t_feats["image_embed"]
    t_hr0, t_hr1 = t_feats["high_res_feats"]
    return (
        align_level_unnormalized(s_emb2, t_emb2)
        + 0.5 * align_level_unnormalized(s_hr1, t_hr1)
        + 0.5 * align_level_unnormalized(s_hr0, t_hr0)
    )


def compute_4slot_sam3_kd_loss(
    m_s4: torch.Tensor,   # (1, 4, 288, 288)
    u_s4: torch.Tensor,   # (1, 4)
    obj_s: torch.Tensor,  # (1, 1)
    m_t4: torch.Tensor,   # (4, 288, 288)
    u_t4: torch.Tensor,   # (4,)
    obj_t: torch.Tensor,  # (1,)
    base_weights: tuple[float, float, float, float],
    bonus_best_mm: float = 0.25,
    tau: float = 2.0,
    lambda_kd: float = 0.25,
    lambda_iou: float = 1.5,
) -> torch.Tensor | None:
    """
    Exact 1-to-1 ALL-4-SLOTS SAM 3 decoder distillation with PURE teacher `u_T` ranking
    (no `batch_mask_iou(ms, mt)` distortion of multimask slot selection).
    """
    with torch.amp.autocast("cuda", enabled=False):
        ms = m_s4.squeeze(0).float()
        us = u_s4.squeeze(0).float()
        mt = m_t4.float()
        ut = u_t4.float().clamp(0.0, 1.0)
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

        # Pure teacher IoU regression + multimask slot-ranking KL so argmax(iou_preds[1:4]) matches SAM 3
        l_iou_mse = F.mse_loss(us, ut)
        rank_temp = 0.06
        p_t = F.softmax(ut[1:] / rank_temp, dim=0)
        log_p_s = F.log_softmax(us[1:] / rank_temp, dim=0)
        l_rank = F.kl_div(log_p_s, p_t, reduction="sum") * (rank_temp * rank_temp)

        l_obj = 0.05 * F.binary_cross_entropy_with_logits(obj_s.float().view(-1), obj_t.float().view(-1).sigmoid())
        return mask_loss + lambda_iou * (l_iou_mse + 0.5 * l_rank) + l_obj


def jitter_box_vitdet(box: np.ndarray, h: int, w: int, rng: random.Random) -> np.ndarray:
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
    f = rng.uniform(0.01, 0.08)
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
    parser.add_argument("--init_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/unified_v4/unified_v4_final.pt"))
    parser.add_argument("--init_evit_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/efficientvit_sam_l1.pt"))
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=DEFAULT_REPOS_DIR)
    parser.add_argument("--out_dir", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/unified_clean"))
    parser.add_argument("--out_final_name", type=str, default="unified_768_clean.pt")
    parser.add_argument("--steps", type=int, default=3500)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--val_every", type=int, default=500)
    args = parser.parse_args()

    set_seed(42)
    device = "cuda"
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_path = data_dir / "results" / "histories" / "unified_clean_interactive.json"
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    sam3_ckpt = data_dir / "checkpoints" / "sam3.pt"
    ensure_repo_paths(args.repos_dir)

    val_manifest = json.loads((data_dir / "datasets" / "manifest_50000.json").read_text())[-1000:]
    val_300 = build_interactive_val_300(val_manifest)

    teacher = SAM3TeacherWrapper(checkpoint_path=str(sam3_ckpt), repos_dir=args.repos_dir, device=device, use_bf16=True)
    reset_leaked_cuda_autocast()

    student, _ = build_unified_student_from_ckpt(
        args.init_ckpt, args.init_evit_ckpt, args.repos_dir, "efficientvit-sam-l1", device, str(sam3_ckpt)
    )

    for p in student.parameters():
        p.requires_grad_(False)
    trunk_snap = {
        k: v.detach().cpu().clone()
        for k, v in student.state_dict().items()
        if k.startswith("backbone.")
        or (k.startswith("shared_neck.") and not any(k.startswith(f"shared_neck.{p}.") for p in ("sam_hr0", "sam_hr1", "sam_emb2")))
    }
    proj_params = [p for m in student.shared_neck.interactive_projection_modules() for p in m.parameters()]
    dec_params = list(student.prompt_encoder.parameters()) + list(student.mask_decoder.parameters())
    for p in proj_params + dec_params:
        p.requires_grad_(True)
    all_train_params = proj_params + dec_params
    print(
        f"Clean 768^2 Interactive KD: trainable={sum(p.numel() for p in all_train_params)/1e6:.2f}M "
        f"(proj={sum(p.numel() for p in proj_params)/1e6:.2f}M, dec={sum(p.numel() for p in dec_params)/1e6:.2f}M; "
        f"total_student={sum(p.numel() for p in student.parameters())/1e6:.2f}M; shared pyramid 100% locked)"
    )

    train_manifest = json.loads((data_dir / "datasets" / "manifest_full_scale.json").read_text())
    ds = InteractiveKDDataset(train_manifest, max_objects=4, coco_ratio=0.70, epoch_size=100000)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=2, collate_fn=raw_collate, drop_last=True)

    opt = torch.optim.AdamW([
        {"params": proj_params, "lr": 8.0e-5, "weight_decay": 1e-4},
        {"params": dec_params, "lr": 3.5e-5, "weight_decay": 1e-4},
    ])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(150, args.steps))

    resume_path = out_dir / "latest_resume.pt"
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
        print(f"Resumed clean 768^2 interactive KD at step {start_step} (best={best_score:.2f} @ {best_step})")
    else:
        start_step = 0
        init_val = validate_interactive_bf16(student, val_300)
        print("Init 768^2 Val:", init_val)
        best_score = init_val["int_comb"]
        best_step = 0
        best_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        history = {"init": init_val, "steps": []}
        hist_path.write_text(json.dumps(history, indent=2) + "\n")

    rng = random.Random(42 + start_step)
    kd_q, feat_q = deque(maxlen=100), deque(maxlen=100)
    t_start = time.perf_counter()
    it_loader = iter(loader)

    for step in range(start_step + 1, args.steps + 1):
        try:
            batch = next(it_loader)
        except StopIteration:
            it_loader = iter(loader)
            batch = next(it_loader)

        rgbs = [b["rgb"] for b in batch]
        pil_imgs = [Image.fromarray(r) for r in rgbs]
        x_sq = torch.stack([preprocess_image(r, 768) for r in rgbs], dim=0).to(device, non_blocking=True)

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

            opt_losses: list[torch.Tensor] = []
            for img_idx, item in enumerate(batch):
                h, w = item["rgb"].shape[:2]
                int_i = (s_emb2[img_idx : img_idx + 1], [s_hr0[img_idx : img_idx + 1], s_hr1[img_idx : img_idx + 1]])

                for gt, raw_box in item["objs"]:
                    box_use = jitter_box_vitdet(raw_box, h, w, rng) if rng.random() < 0.50 else raw_box.astype(np.float32)
                    m_tb4, u_tb4, obj_tb = teacher.query_all_slots_for_img_idx(img_idx, box=box_use)
                    bx_t = torch.from_numpy(box_use)[None, :].to(device)
                    m_sb4, u_sb4, obj_sb = student.forward_prompts_squash(
                        int_i, (h, w), boxes=bx_t, out_mask_size=(288, 288), return_all_slots=True, return_obj_scores=True
                    )
                    lb = compute_4slot_sam3_kd_loss(
                        m_sb4, u_sb4, obj_sb, m_tb4, u_tb4, obj_tb,
                        base_weights=(0.40, 0.20, 0.20, 0.20), bonus_best_mm=0.25,
                    )
                    if lb is not None:
                        # Weight box prompts ~1.5x per prompt (= ~33% of total prompt weight alongside 3 clicks)
                        opt_losses.append(1.5 * lb)

                    clicker = InteractiveClicker(gt)
                    prev_t_mask = prev_t_lr = prev_s_lr = None
                    for clk in range(1, 4):
                        coords, labels = clicker.make_next_click(prev_t_mask)
                        use_m = (clk > 1) and (prev_t_lr is not None) and (rng.random() < 0.65)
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
                            lc = compute_4slot_sam3_kd_loss(
                                m_sc4, u_sc4, obj_sc, m_tc4, u_tc4, obj_tc,
                                base_weights=(0.20, 0.20, 0.20, 0.20), bonus_best_mm=0.25,
                            )
                            best_t_slot = 1 + int(torch.argmax(u_tc4[1:]).item())
                            best_s_slot = 1 + int(torch.argmax(u_sc4[0, 1:]).item())
                        else:
                            lc = compute_4slot_sam3_kd_loss(
                                m_sc4, u_sc4, obj_sc, m_tc4, u_tc4, obj_tc,
                                base_weights=(0.60, 0.15, 0.15, 0.10), bonus_best_mm=0.0,
                            )
                            best_t_slot = best_s_slot = 0
                        if lc is not None:
                            opt_losses.append(lc)

                        with torch.no_grad():
                            prev_t_lr = m_tc4[best_t_slot].detach()
                            prev_s_lr = m_sc4[0, best_s_slot].detach()
                            prev_t_mask = (
                                F.interpolate(prev_t_lr[None, None].float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0]
                                .gt(0.0).cpu().numpy()
                            )

            if not opt_losses:
                continue
            l_kd_mean = torch.stack(opt_losses).mean()
            total_loss = l_kd_mean + 0.20 * l_feat

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(all_train_params, 1.0)
        opt.step()
        sched.step()
        kd_q.append(float(l_kd_mean.item()))
        feat_q.append(float(l_feat.item()))

        if step % 100 == 0:
            dt = time.perf_counter() - t_start
            print(f"[Clean768 {step:4d}/{args.steps}] kd={np.mean(kd_q):.4f} feat={np.mean(feat_q):.4f} | {(step - start_step)/dt:.2f} step/s")

        if step % args.val_every == 0 or step == args.steps:
            v_int = validate_interactive_bf16(student, val_300)
            print(f"  >>> Eval @ step {step}: {v_int}")
            history["steps"].append({"step": step, **v_int})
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
                    "unified_state_dict": best_sd,
                }, out_dir / "unified_768_clean_best.pt")
                print(f"    [New Best Clean768 @ step {step}] int_comb={best_score:.2f} | c_box={v_int['coco_box_mIoU']} | c_1pt={v_int['coco_1click_mIoU']}")

            tmp_res = out_dir / "latest_resume.pt.tmp"
            torch.save({
                "step": step, "best_score": best_score, "best_step": best_step,
                "best_sd": best_sd, "history": history,
                "student_sd": {k: v.detach().cpu() for k, v in student.state_dict().items()},
                "opt_sd": opt.state_dict(), "sched_sd": sched.state_dict(),
            }, tmp_res)
            os.replace(tmp_res, resume_path)

    student.load_state_dict(best_sd, strict=True)
    mut_trunk = sum(1 for k, ref in trunk_snap.items() if not torch.equal(student.state_dict()[k].detach().cpu(), ref))
    assert mut_trunk == 0, f"Shared backbone/grounding pyramid mutated: {mut_trunk}"

    fin_int = validate_interactive_bf16(student, val_300)
    out_final = out_dir / args.out_final_name
    torch.save({
        "evit_model": "efficientvit-sam-l1",
        "img_size": 768,
        "mutated_shared_pyramid_tensors": mut_trunk,
        "best_step": best_step,
        "val_int_768": fin_int,
        "unified_state_dict": best_sd,
    }, out_final)
    history["final"] = {"best_step": best_step, "mutated_shared_pyramid_tensors": mut_trunk, "int_768": fin_int}
    hist_path.write_text(json.dumps(history, indent=2) + "\n")
    if resume_path.exists():
        resume_path.unlink()
    print(f"=== Clean 768^2 Interactive KD Complete! Saved {out_final} (best_step={best_step}, mutated_pyramid={mut_trunk}) ===")


if __name__ == "__main__":
    main()
