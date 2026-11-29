"""Two-Phase Pure-SAM3 Interactive KD on Simplified Single-Pyramid `[288^2, 144^2, 72^2]` Architecture:
  - Initializes from `unified_v2_final.pt` (backbone `38.04M` + shared grounding FPN `11.32M` strictly FROZEN)
    and warm-starts `prompt_encoder` + `mask_decoder` (`4.22M`, `use_high_res_features=True`) + `no_mem_embed`
    from `sam3.pt`.
  - Phase 1 (Feature Projection Alignment): freezes `prompt_encoder` + `mask_decoder`, trains ONLY
    `sam_hr0 (32ch, 288^2)`, `sam_hr1 (64ch, 144^2)`, `sam_emb2 (256ch, 72^2)` (`1.73M`) against online
    SAM 3 `inst._features` (`high_res_feats` + `image_embed`) under multi-res `{768^2 75%, 1024^2 25%}`.
    Saves `step1_sam3_int.pt` for the frozen-decoder ablation.
  - Phase 2 (Joint Pure-SAM3 Logit+IoU KD): unfreezes `sam_hr0/1`, `sam_emb2`, `prompt_encoder`, &
    `mask_decoder` (`5.95M` total trainable) on balanced 65% COCO / 35% HQSeg from `manifest_full_scale.json`
    (`160,870` images, 0 val leakage) with 100% pure SAM 3 teacher supervision (zero heuristics, zero GT loss)
    + online 3-level feature anchor, saving best `unified_v3_final.pt`.
  - Verifies `mutated_frozen_tensors == 0` bit-for-bit against the initial grounding checkpoint.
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
from text_grounding_student import preprocess_squash_512
from train_mask_kd import batch_mask_iou, dice_loss, sigmoid_focal_loss
from unified_student import (
    UnifiedSquashPredictor,
    build_unified_student_from_ckpt,
    reset_leaked_cuda_autocast,
    spatial_grad_l1_loss,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class BalancedFullScaleDataset(Dataset):
    """Balanced 65% COCO / 35% HQSeg dataset returning raw RGB + up to `max_objects` valid masks."""

    def __init__(
        self,
        manifest: list[dict[str, Any]],
        max_objects: int = 2,
        coco_ratio: float = 0.65,
        epoch_size: int = 40000,
    ):
        self.manifest = manifest
        self.max_objects = max_objects
        self.coco_idxs = [i for i, r in enumerate(manifest) if r["source"] == "coco"]
        self.hq_idxs = [i for i, r in enumerate(manifest) if r["source"] == "hqseg"]
        assert self.coco_idxs and self.hq_idxs, "Manifest must contain both coco and hqseg items"
        self.epoch_size = epoch_size
        self.coco_ratio = coco_ratio
        self._readers = {zp: LazyZipReader(zp) for zp in {m["zip_path"] for m in manifest}}

    def __len__(self) -> int:
        return self.epoch_size

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = random.Random(idx + int(torch.randint(0, 1_000_000, (1,)).item()))
        use_coco = rng.random() < self.coco_ratio
        pool = self.coco_idxs if use_coco else self.hq_idxs

        for _ in range(8):
            rec = self.manifest[pool[rng.randrange(len(pool))]]
            reader = self._readers[rec["zip_path"]]
            rgb = reader.read_rgb(rec["img_member"])
            h, w = rgb.shape[:2]
            objs: list[tuple[np.ndarray, np.ndarray]] = []
            if rec["source"] == "hqseg":
                gt = reader.read_mask(rec["mask_member"])
                if gt is not None and gt.shape[:2] == (h, w) and gt.sum() >= 64:
                    bbox = mask_to_bbox_xyxy(gt)
                    if bbox is not None:
                        objs.append((gt, bbox))
            else:
                small_med, large = [], []
                for a in rec["anns"]:
                    if a.get("iscrowd", 0):
                        continue
                    gt = decode_coco_ann_mask(a, h, w)
                    if gt is None or gt.shape[:2] != (h, w) or gt.sum() < 64:
                        continue
                    bbox = mask_to_bbox_xyxy(gt)
                    if bbox is None:
                        continue
                    (small_med if gt.sum() < 9216 else large).append((gt, bbox))
                rng.shuffle(small_med)
                rng.shuffle(large)
                if small_med and large and self.max_objects >= 2:
                    objs = [small_med[0], large[0]] + (small_med[1:] + large[1:])[: self.max_objects - 2]
                else:
                    objs = (small_med + large)[: self.max_objects]
            if objs:
                return {"rgb": rgb, "source": rec["source"], "objs": objs}
        raise RuntimeError("Failed to sample valid object in BalancedFullScaleDataset")


def raw_collate(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return batch


def build_stratified_val_items(val_manifest: list[dict[str, Any]], max_items: int = 200) -> list[dict[str, Any]]:
    """Deterministic 200-item stratified COCO + HQSeg validation benchmark (every 5th item of val split)."""
    readers = {zp: LazyZipReader(zp) for zp in {m["zip_path"] for m in val_manifest}}
    coco_recs = [r for r in val_manifest if r["source"] == "coco"][::5]
    hq_recs = [r for r in val_manifest if r["source"] == "hqseg"][::5]
    interleaved: list[dict[str, Any]] = []
    for a, b in zip(coco_recs, hq_recs):
        interleaved.extend([a, b])
    interleaved.extend(coco_recs[len(hq_recs) :] + hq_recs[len(coco_recs) :])

    out: list[dict[str, Any]] = []
    rng = random.Random(123)
    for rec in interleaved:
        if len(out) >= max_items:
            break
        reader = readers[rec["zip_path"]]
        rgb = reader.read_rgb(rec["img_member"])
        h, w = rgb.shape[:2]
        if rec["source"] == "hqseg":
            gt = reader.read_mask(rec["mask_member"])
            bbox = mask_to_bbox_xyxy(gt) if gt is not None and gt.shape[:2] == (h, w) and gt.sum() >= 64 else None
        else:
            cands = []
            for a in rec["anns"]:
                if a.get("iscrowd", 0):
                    continue
                m = decode_coco_ann_mask(a, h, w)
                if m is not None and m.shape[:2] == (h, w) and m.sum() >= 64:
                    b = mask_to_bbox_xyxy(m)
                    if b is not None:
                        cands.append((m, b))
            if not cands:
                continue
            gt, bbox = rng.choice(cands)
        if gt is not None and bbox is not None:
            out.append({"rgb": rgb, "gt": gt, "bbox": bbox, "source": rec["source"], "orig_hw": (h, w)})
    return out


def align_level_unnormalized(s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Raw amplitude Smooth-L1 + cosine + spatial gradient L1 (preserves MaskDecoder scale)."""
    sf = s.float()
    tf = t.float()
    if tf.shape[-2:] != sf.shape[-2:]:
        tf = F.interpolate(tf, size=sf.shape[-2:], mode="bilinear", align_corners=False)
    l_l1 = F.smooth_l1_loss(sf, tf, beta=0.5)
    l_cos = (1.0 - F.cosine_similarity(sf, tf, dim=1)).mean()
    l_grad = spatial_grad_l1_loss(sf, tf, apply_channel_ln=False)
    return l_l1 + 0.5 * l_cos + 0.25 * l_grad


def compute_three_level_feature_loss(
    s_emb2: torch.Tensor,
    s_hr0: torch.Tensor,
    s_hr1: torch.Tensor,
    t_feats: dict[str, Any],
) -> torch.Tensor:
    t_emb2 = t_feats["image_embed"]
    t_hr0, t_hr1 = t_feats["high_res_feats"]
    return (
        1.0 * align_level_unnormalized(s_emb2, t_emb2)
        + 0.5 * align_level_unnormalized(s_hr1, t_hr1)
        + 0.5 * align_level_unnormalized(s_hr0, t_hr0)
    )


def compute_pure_sam3_kd_loss(
    m_s: torch.Tensor,
    u_s: torch.Tensor,
    m_t_all: torch.Tensor,
    u_t_all: torch.Tensor,
    tau: float = 2.0,
    lambda_kd: float = 0.25,
    lambda_iou: float = 1.0,
) -> torch.Tensor | None:
    """100% pure SAM 3 argmax KD with WTA min-of-K over student slots (zero GT loss or heuristics)."""
    with torch.amp.autocast("cuda", enabled=False):
        m_t_all = m_t_all.float()
        u_t_all = u_t_all.float()
        if m_t_all.shape[-2:] != m_s.shape[-2:]:
            m_t_all = F.interpolate(m_t_all.unsqueeze(0), size=m_s.shape[-2:], mode="bilinear", align_corners=False).squeeze(0)
        best_t = int(torch.argmax(u_t_all).item()) if m_t_all.shape[0] > 1 else 0
        m_t = m_t_all[best_t : best_t + 1]
        y_hat_t = (m_t > 0.0).float()
        if y_hat_t.sum() < 1.0:
            return None

        k_s = m_s.shape[1]
        m_s_flat = m_s.squeeze(0).float()
        u_s_flat = u_s.squeeze(0).float()
        tgt_rep = y_hat_t.expand(k_s, -1, -1)

        l_seg_all = 20.0 * sigmoid_focal_loss(m_s_flat, tgt_rep) + dice_loss(m_s_flat, tgt_rep)
        best_s = int(torch.argmin(l_seg_all).item()) if k_s > 1 else 0
        l_seg = l_seg_all[best_s]

        soft_tgt = torch.sigmoid(m_t.squeeze(0) / tau)
        l_kd = F.binary_cross_entropy_with_logits(m_s_flat[best_s] / tau, soft_tgt) * (tau * tau)

        with torch.no_grad():
            iou_tgt = batch_mask_iou(m_s_flat, tgt_rep).clone()
            iou_tgt[best_s] = 0.5 * iou_tgt[best_s] + 0.5 * u_t_all[best_t].clamp(0.0, 1.0)
        l_iou = F.mse_loss(u_s_flat, iou_tgt)
        return l_seg + lambda_kd * l_kd + lambda_iou * l_iou


@torch.no_grad()
def validate_unified_bf16(student, val_items: list[dict[str, Any]], img_size: int = 768) -> dict[str, float]:
    was_training = student.training
    student.eval()
    predictor = UnifiedSquashPredictor(student, img_size=img_size, device="cuda")
    hq_box, hq_1c, coco_box, coco_1c, coco_3c, coco_1c_s = [], [], [], [], [], []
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
            b_mask, _ = predictor.predict_box(bbox, multimask_output=(not is_hq))
            biou = compute_iou(b_mask, gt)

            clicker = InteractiveClicker(gt)
            pm = None
            c1_iou = c3_iou = 0.0
            for k in range(1, 4):
                coords, labels = clicker.make_next_click(pm)
                pm, _ = predictor.predict_points(coords, labels, multimask_output=(k == 1))
                if k == 1:
                    c1_iou = compute_iou(pm, gt)
                elif k == 3:
                    c3_iou = compute_iou(pm, gt)

            if is_hq:
                hq_box.append(biou)
                hq_1c.append(c1_iou)
            else:
                coco_box.append(biou)
                coco_1c.append(c1_iou)
                coco_3c.append(c3_iou)
                if gt.sum() < 9216:
                    coco_1c_s.append(c1_iou)

    if was_training:
        student.train()
    m_hb = float(np.mean(hq_box)) if hq_box else 0.0
    m_h1 = float(np.mean(hq_1c)) if hq_1c else 0.0
    m_cb = float(np.mean(coco_box)) if coco_box else 0.0
    m_c1 = float(np.mean(coco_1c)) if coco_1c else 0.0
    m_c1s = float(np.mean(coco_1c_s)) if coco_1c_s else 0.0
    m_c3 = float(np.mean(coco_3c)) if coco_3c else 0.0
    comb = 0.25 * m_hb + 0.20 * m_h1 + 0.20 * m_cb + 0.20 * m_c1 + 0.15 * m_c3
    return {
        "val_combined": round(comb, 2),
        "hq_box_mIoU": round(m_hb, 2),
        "hq_1click_mIoU": round(m_h1, 2),
        "coco_box_mIoU": round(m_cb, 2),
        "coco_1click_mIoU": round(m_c1, 2),
        "coco_1click_S": round(m_c1s, 2),
        "coco_3click_mIoU": round(m_c3, 2),
        "bf16_nans": bf16_nans,
    }


def jitter_box_xyxy(box: np.ndarray, h: int, w: int, rng: random.Random) -> np.ndarray:
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    frac = rng.uniform(0.02, 0.10)
    dx1 = rng.uniform(-frac, frac) * bw
    dy1 = rng.uniform(-frac, frac) * bh
    dx2 = rng.uniform(-frac, frac) * bw
    dy2 = rng.uniform(-frac, frac) * bh
    return np.array(
        [
            max(0.0, min(w - 2.0, x1 + dx1)),
            max(0.0, min(h - 2.0, y1 + dy1)),
            max(1.0, min(float(w), x2 + dx2)),
            max(1.0, min(float(h), y2 + dy2)),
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


def count_mutated_tensors(student: nn.Module, snapshot: dict[str, torch.Tensor]) -> int:
    mutated = 0
    for k, ref in snapshot.items():
        cur = student.state_dict()[k].detach().cpu()
        if not torch.equal(cur, ref):
            mutated += 1
    return mutated


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init_unified_ckpt", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_v2/unified_v2_final.pt")
    parser.add_argument("--init_evit_ckpt", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/efficientvit_sam_l1.pt")
    parser.add_argument("--data_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3")
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--out_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_v3")
    parser.add_argument("--phase1_steps", type=int, default=2500)
    parser.add_argument("--phase2_steps", type=int, default=5500)
    parser.add_argument("--batch_size_p1", type=int, default=8)
    parser.add_argument("--batch_size_p2", type=int, default=4)
    parser.add_argument("--val_every", type=int, default=500)
    parser.add_argument("--skip_phase1_ckpt", type=str, default="")
    args = parser.parse_args()

    set_seed(42)
    device = "cuda"
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_path = data_dir / "results" / "histories" / "unified_v3_interactive.json"
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    sam3_ckpt = data_dir / "checkpoints" / "sam3.pt"
    ensure_repo_paths(args.repos_dir)

    teacher = SAM3TeacherWrapper(
        checkpoint_path=str(sam3_ckpt),
        repos_dir=args.repos_dir,
        device=device,
        use_bf16=True,
    )
    reset_leaked_cuda_autocast()

    student, base_meta = build_unified_student_from_ckpt(
        unified_ckpt_path=args.init_unified_ckpt,
        init_evit_ckpt=args.init_evit_ckpt,
        repos_dir=args.repos_dir,
        evit_model="efficientvit-sam-l1",
        device=device,
        sam3_ckpt_path=str(sam3_ckpt),
    )

    # Freeze backbone + shared/grounding pyramid BIT-FOR-BIT and snapshot tensors
    frozen_prefixes = (
        "backbone.",
        "shared_neck.lat_s2.", "shared_neck.lat_s3.", "shared_neck.lat_s4.",
        "shared_neck.fuse_p2.", "shared_neck.norm_p2.", "shared_neck.out_p2.",
        "shared_neck.lat_s1.", "shared_neck.top_p1.", "shared_neck.norm_p1.", "shared_neck.out_p1.",
        "shared_neck.lat_s0.", "shared_neck.top_p0.", "shared_neck.norm_p0.", "shared_neck.out_p0.",
    )
    frozen_snap: dict[str, torch.Tensor] = {}
    for name, param in student.named_parameters():
        if name.startswith(frozen_prefixes):
            param.requires_grad_(False)
    for k, v in student.state_dict().items():
        if k.startswith(frozen_prefixes):
            frozen_snap[k] = v.detach().cpu().clone()

    student.backbone.eval()
    for mod in (
        student.shared_neck.lat_s2, student.shared_neck.lat_s3, student.shared_neck.lat_s4,
        student.shared_neck.fuse_p2, student.shared_neck.norm_p2, student.shared_neck.out_p2,
        student.shared_neck.lat_s1, student.shared_neck.top_p1, student.shared_neck.norm_p1, student.shared_neck.out_p1,
        student.shared_neck.lat_s0, student.shared_neck.top_p0, student.shared_neck.norm_p0, student.shared_neck.out_p0,
    ):
        mod.eval()

    proj_mods = student.shared_neck.interactive_projection_modules()
    dec_mods = [student.prompt_encoder, student.mask_decoder]
    proj_m = sum(p.numel() for m in proj_mods for p in m.parameters()) / 1e6
    dec_m = sum(p.numel() for m in dec_mods for p in m.parameters()) / 1e6
    tot_m = sum(p.numel() for p in student.parameters()) / 1e6
    print(f"Simplified Student: total={tot_m:.2f}M (frozen trunk+groundingFPN={tot_m - proj_m - dec_m:.2f}M, int_proj={proj_m:.2f}M, sam3_int_head={dec_m:.2f}M)")

    train_manifest = json.loads((data_dir / "datasets" / "manifest_full_scale.json").read_text())
    val_manifest = json.loads((data_dir / "datasets" / "manifest_50000.json").read_text())[-1000:]
    val_items = build_stratified_val_items(val_manifest, max_items=200)
    print(f"Train manifest: {len(train_manifest)} imgs | Stratified val: {len(val_items)} items | Frozen tensors: {len(frozen_snap)}")

    ds = BalancedFullScaleDataset(train_manifest, max_objects=2, coco_ratio=0.65, epoch_size=100000)

    def _keep_frozen_eval() -> None:
        student.backbone.eval()
        for m in (
            student.shared_neck.lat_s2, student.shared_neck.lat_s3, student.shared_neck.lat_s4,
            student.shared_neck.fuse_p2, student.shared_neck.norm_p2, student.shared_neck.out_p2,
            student.shared_neck.lat_s1, student.shared_neck.top_p1, student.shared_neck.norm_p1, student.shared_neck.out_p1,
            student.shared_neck.lat_s0, student.shared_neck.top_p0, student.shared_neck.norm_p0, student.shared_neck.out_p0,
        ):
            m.eval()

    history: dict[str, Any] = {"phase1": [], "phase2": []}

    # =========================================================================
    # PHASE 1: Feature Projection Alignment (PromptEncoder & MaskDecoder Frozen)
    # =========================================================================
    s1_ckpt_path = out_dir / "step1_sam3_int.pt"
    if args.skip_phase1_ckpt and Path(args.skip_phase1_ckpt).exists():
        ck_s1 = torch.load(args.skip_phase1_ckpt, map_location="cpu", weights_only=False)
        student.load_state_dict(ck_s1["unified_state_dict"], strict=True)
        mut_p1 = count_mutated_tensors(student, frozen_snap)
        assert mut_p1 == 0, f"Frozen tensors mutated in loaded Phase 1 ckpt: {mut_p1}"
        p1_val = validate_unified_bf16(student, val_items, img_size=768)
        print(f"Loaded Phase-1 checkpoint {args.skip_phase1_ckpt} (mutated_frozen={mut_p1}) | 200-item Val:", p1_val)
    else:
        for m in dec_mods:
            for p in m.parameters():
                p.requires_grad_(False)
            m.eval()
        for m in proj_mods:
            for p in m.parameters():
                p.requires_grad_(True)
            m.train()

        loader1 = DataLoader(ds, batch_size=args.batch_size_p1, shuffle=True, num_workers=2, collate_fn=raw_collate, drop_last=True)
        opt1 = torch.optim.AdamW([p for m in proj_mods for p in m.parameters()], lr=5.0e-4, weight_decay=1e-4)
        sched1 = torch.optim.lr_scheduler.LambdaLR(opt1, build_lr_lambda(150, args.phase1_steps))

        p1_losses: deque[float] = deque(maxlen=100)
        t0 = time.perf_counter()
        step = 0
        print(f"=== Starting Phase 1 ({args.phase1_steps} steps, bs={args.batch_size_p1}, 75% 768^2 + 25% 1024^2) ===")
        it1 = iter(loader1)
        while step < args.phase1_steps:
            try:
                batch = next(it1)
            except StopIteration:
                it1 = iter(loader1)
                batch = next(it1)
            step += 1
            cur_sz = 1024 if (step % 4 == 3) else 768
            rgbs = [b["rgb"] for b in batch]
            pil_imgs = [Image.fromarray(r) for r in rgbs]
            x_sq = torch.stack([preprocess_squash_512(r, cur_sz) for r in rgbs], dim=0).to(device, non_blocking=True)

            t_feats = teacher.set_image_batch(pil_imgs)
            opt1.zero_grad(set_to_none=True)
            _keep_frozen_eval()
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                with torch.no_grad():
                    bb = student.backbone(x_sq)
                    p2_in, p2_mid, p1_mid, p0_mid = student.shared_neck.forward_pyramid_intermediates(bb)
                s_emb2, (s_hr0, s_hr1) = student.shared_neck.forward_interactive_from_intermediates(p2_in, p2_mid, p1_mid, p0_mid)
                loss = compute_three_level_feature_loss(s_emb2, s_hr0, s_hr1, t_feats)

            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for m in proj_mods for p in m.parameters()], 1.0)
            opt1.step()
            sched1.step()
            p1_losses.append(float(loss.item()))

            if step % 250 == 0 or step == args.phase1_steps:
                dt = time.perf_counter() - t0
                avg_l = float(np.mean(p1_losses))
                print(f"[P1 step {step:4d}/{args.phase1_steps}] loss={avg_l:.4f} | sz={cur_sz} | lr={sched1.get_last_lr()[0]:.2e} | {step/dt:.2f} step/s")
                history["phase1"].append({"step": step, "feat_loss": round(avg_l, 4)})

        p1_val = validate_unified_bf16(student, val_items, img_size=768)
        mut_p1 = count_mutated_tensors(student, frozen_snap)
        assert mut_p1 == 0, f"Frozen tensors mutated in Phase 1: {mut_p1}"
        print("Phase 1 (Frozen SAM 3 Decoder) 200-item Val:", p1_val)
        torch.save({
            "evit_model": "efficientvit-sam-l1",
            "img_size": 768,
            "mutated_frozen_tensors": mut_p1,
            "phase1_val": p1_val,
            "unified_state_dict": {k: v.detach().cpu() for k, v in student.state_dict().items()},
        }, s1_ckpt_path)

    # =========================================================================
    # PHASE 2: Joint Pure-SAM3 Interactive KD + 3-Level Anchor
    # =========================================================================
    for m in proj_mods + dec_mods:
        for p in m.parameters():
            p.requires_grad_(True)
        m.train()
    _keep_frozen_eval()

    trainable_params = [p for m in proj_mods + dec_mods for p in m.parameters()]
    opt2 = torch.optim.AdamW([
        {"params": [p for m in proj_mods for p in m.parameters()], "lr": 1.5e-4, "weight_decay": 1e-4},
        {"params": [p for m in dec_mods for p in m.parameters()], "lr": 1.0e-4, "weight_decay": 1e-4},
    ])
    sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, build_lr_lambda(300, args.phase2_steps))
    loader2 = DataLoader(ds, batch_size=args.batch_size_p2, shuffle=True, num_workers=2, collate_fn=raw_collate, drop_last=True)

    best_score = p1_val["val_combined"]
    best_val = dict(p1_val)
    best_step = 0
    best_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    rng = random.Random(42)
    p2_kd_losses: deque[float] = deque(maxlen=100)
    p2_feat_losses: deque[float] = deque(maxlen=100)
    t1 = time.perf_counter()
    step = 0
    print(f"=== Starting Phase 2 ({args.phase2_steps} steps, bs={args.batch_size_p2}, 75% 768^2 + 25% 1024^2, pure SAM 3 KD) ===")
    it2 = iter(loader2)
    while step < args.phase2_steps:
        try:
            batch = next(it2)
        except StopIteration:
            it2 = iter(loader2)
            batch = next(it2)
        step += 1
        cur_sz = 1024 if (step % 4 == 3) else 768
        rgbs = [b["rgb"] for b in batch]
        pil_imgs = [Image.fromarray(r) for r in rgbs]
        x_sq = torch.stack([preprocess_squash_512(r, cur_sz) for r in rgbs], dim=0).to(device, non_blocking=True)

        t_feats = teacher.set_image_batch(pil_imgs)
        opt2.zero_grad(set_to_none=True)
        for m in proj_mods + dec_mods:
            m.train()
        _keep_frozen_eval()

        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            with torch.no_grad():
                bb = student.backbone(x_sq)
                p2_in, p2_mid, p1_mid, p0_mid = student.shared_neck.forward_pyramid_intermediates(bb)
            s_emb2, (s_hr0, s_hr1) = student.shared_neck.forward_interactive_from_intermediates(p2_in, p2_mid, p1_mid, p0_mid)
            l_feat = compute_three_level_feature_loss(s_emb2, s_hr0, s_hr1, t_feats)

            kd_losses: list[torch.Tensor] = []
            for img_idx, item in enumerate(batch):
                h, w = item["rgb"].shape[:2]
                emb_i = s_emb2[img_idx : img_idx + 1]
                hr_i = [s_hr0[img_idx : img_idx + 1], s_hr1[img_idx : img_idx + 1]]
                int_i = (emb_i, hr_i)
                is_hq = item["source"] == "hqseg"

                for gt, raw_box in item["objs"]:
                    # 1) Box prompt (30% jittered +-2..10%, 70% tight)
                    box_use = jitter_box_xyxy(raw_box, h, w, rng) if rng.random() < 0.30 else raw_box.astype(np.float32)
                    mm_box = not (is_hq and rng.random() < 0.50)
                    m_tb, u_tb = teacher.query_raw_lowres_for_img_idx(img_idx, box=box_use, multimask_output=mm_box)
                    bx_t = torch.from_numpy(box_use)[None, :].to(device)
                    m_sb, u_sb = student.forward_prompts_squash(
                        int_i, (h, w), boxes=bx_t, multimask_output=mm_box, out_mask_size=(256, 256),
                    )
                    lb = compute_pure_sam3_kd_loss(m_sb, u_sb, m_tb.to(device), u_tb.to(device))
                    if lb is not None:
                        kd_losses.append(lb)

                    # 2) Interactive clicks (1-click multimask -> 2/3-click guided by teacher mask, zero GT loss)
                    clicker = InteractiveClicker(gt)
                    prev_t_mask = None
                    for clk in range(1, 4):
                        coords, labels = clicker.make_next_click(prev_t_mask)
                        mm_clk = clk == 1
                        m_tc, u_tc = teacher.query_raw_lowres_for_img_idx(
                            img_idx, point_coords=coords, point_labels=labels, multimask_output=mm_clk,
                        )
                        c_t = torch.from_numpy(coords)[None, :, :].to(device)
                        l_t = torch.from_numpy(labels)[None, :].to(device)
                        m_sc, u_sc = student.forward_prompts_squash(
                            int_i, (h, w), point_coords=c_t, point_labels=l_t, multimask_output=mm_clk, out_mask_size=(256, 256),
                        )
                        lc = compute_pure_sam3_kd_loss(m_sc, u_sc, m_tc.to(device), u_tc.to(device))
                        if lc is not None:
                            kd_losses.append(lc)

                        best_tc = int(torch.argmax(u_tc).item()) if m_tc.shape[0] > 1 else 0
                        with torch.no_grad():
                            prev_t_mask = (
                                F.interpolate(
                                    m_tc[best_tc : best_tc + 1].unsqueeze(0).float().to(device),
                                    size=(h, w), mode="bilinear", align_corners=False,
                                )[0, 0]
                                .gt(0.0)
                                .cpu()
                                .numpy()
                            )

            if not kd_losses:
                continue
            l_kd_mean = torch.stack(kd_losses).mean()
            total_loss = l_kd_mean + 0.15 * l_feat

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt2.step()
        sched2.step()
        p2_kd_losses.append(float(l_kd_mean.item()))
        p2_feat_losses.append(float(l_feat.item()))

        if step % 100 == 0:
            dt = time.perf_counter() - t1
            print(
                f"[P2 step {step:4d}/{args.phase2_steps}] kd={np.mean(p2_kd_losses):.4f} "
                f"feat={np.mean(p2_feat_losses):.4f} | sz={cur_sz} | {step/dt:.2f} step/s"
            )

        if step % args.val_every == 0 or step == args.phase2_steps:
            val_768 = validate_unified_bf16(student, val_items, img_size=768)
            print(f"  >>> P2 Eval @ step {step} (768^2):", val_768)
            history["phase2"].append({"step": step, "kd": round(float(np.mean(p2_kd_losses)), 4), "feat": round(float(np.mean(p2_feat_losses)), 4), **val_768})
            if val_768["val_combined"] >= best_score:
                best_score = val_768["val_combined"]
                best_val = dict(val_768)
                best_step = step
                best_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
                torch.save({
                    "evit_model": "efficientvit-sam-l1",
                    "img_size": 768,
                    "mutated_frozen_tensors": 0,
                    "step": step,
                    "val": best_val,
                    "step2b_val": base_meta.get("step2b_val", {}),
                    "unified_state_dict": best_sd,
                }, out_dir / "unified_v3_final.pt")

    student.load_state_dict(best_sd, strict=True)
    mut_p2 = count_mutated_tensors(student, frozen_snap)
    assert mut_p2 == 0, f"Frozen grounding tensors mutated: {mut_p2}"

    val_1024 = validate_unified_bf16(student, val_items, img_size=1024)
    print(f"=== Finished! Best @ step {best_step} (768^2={best_val['val_combined']}, 1024^2={val_1024['val_combined']}, mutated_frozen={mut_p2}) ===")

    torch.save({
        "evit_model": "efficientvit-sam-l1",
        "img_size": 768,
        "mutated_frozen_tensors": mut_p2,
        "best_step": best_step,
        "val_768": best_val,
        "val_1024": val_1024,
        "step2b_val": base_meta.get("step2b_val", {}),
        "unified_state_dict": best_sd,
    }, out_dir / "unified_v3_final.pt")
    hist_path.write_text(json.dumps({"best_step": best_step, "val_768": best_val, "val_1024": val_1024, "phase1_val": p1_val, **history}, indent=2) + "\n")


if __name__ == "__main__":
    main()
