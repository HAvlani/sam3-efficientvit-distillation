"""Unified v2 Stage-2A Interactive Pure SAM 3 KD (ZERO Heuristics, Single-Pass 768^2 Squash):
Starts directly from `step1_ready.pt` (parallelizable with Stage 2B!):
- Strictly FREEZES `backbone` (38.04M), shared `lat_s2/3/4` (0.34M), & all grounding neck modules (10.98M)
- Phase 0 (600 steps): pre-warms high-res stage1+stage2 interactive adapter skips on `cache_int_sq64`
- Phase 1 (10,000 steps): pure SAM 3 argmax KD (`tau=2.0, lambda_kd=0.25`) using `compute_pure_single_prompt_loss`
  with 1,000 decoder-only warmup steps followed by online `feat_reg_loss` (lambda=1.5)
- Selects best checkpoint on a stratified 200-instance FP16 validation set (80 HQ + 40 COCO S/M/L)
  and saves BOTH `step2a_best.pt` and `step2a_last.pt` with 0 mutated frozen tensors verified.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from datasets_zip import LazyZipReader, decode_coco_ann_mask
from metrics import InteractiveClicker, compute_iou, mask_to_bbox_xyxy
from models_wrapper import SAM3TeacherWrapper, channel_layer_norm_2d, ensure_repo_paths
from text_grounding_student import preprocess_squash_512
from train_mask_kd import (
    batch_mask_iou,
    collate_keep_list,
    dice_loss,
    jitter_box,
    sample_random_fg_point,
    set_requires_grad,
    sigmoid_focal_loss,
)
from unified_student import (
    UnifiedSquashPredictor,
    build_unified_student_from_ckpt,
    reset_leaked_cuda_autocast,
    spatial_grad_l1_loss,
)


class SquashMaskKDDataset(Dataset):
    """Loads 768^2 squash tensor + up to 3 objects (>=16 px), prioritizing >=1 small/medium instance."""

    def __init__(self, manifest: list[dict[str, Any]], max_objects: int = 3, img_size: int = 768):
        self.manifest = manifest
        self.max_objects = max_objects
        self.img_size = img_size
        self._readers = {zp: LazyZipReader(zp) for zp in {m["zip_path"] for m in manifest}}

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.manifest[idx]
        reader = self._readers[rec["zip_path"]]
        rgb = reader.read_rgb(rec["img_member"])
        h, w = rgb.shape[:2]
        gt_masks: list[np.ndarray] = []
        if rec["source"] == "hqseg":
            m = reader.read_mask(rec["mask_member"])
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            if np.any(m):
                gt_masks.append(m)
        else:
            sm, lg = [], []
            for ann in rec.get("anns", []):
                m = decode_coco_ann_mask(ann, h, w)
                if m is None:
                    continue
                area = int(np.count_nonzero(m))
                if area < 16:
                    continue
                if area < 4096:
                    sm.append(m)
                else:
                    lg.append(m)
            random.shuffle(sm)
            random.shuffle(lg)
            if sm:
                gt_masks.append(sm[0])
                rest = sm[1:] + lg
            else:
                rest = lg
            random.shuffle(rest)
            for m in rest:
                if len(gt_masks) >= self.max_objects:
                    break
                gt_masks.append(m)
        return {
            "rgb": rgb,
            "student_tensor": preprocess_squash_512(rgb, size=self.img_size),
            "orig_hw": (h, w),
            "gt_masks": gt_masks,
        }


class PreWarmIntChunkDataset(Dataset):
    def __init__(self, manifest: list[dict[str, Any]], int_blob: dict[str, Any], img_size: int = 768):
        self.manifest = manifest
        self.indices = int_blob["indices"]
        self.t_int = int_blob["ln_z_t_64"]
        self.img_size = img_size
        self._readers: dict[str, LazyZipReader] = {}

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, loc: int):
        rec = self.manifest[int(self.indices[loc])]
        zp = rec["zip_path"]
        if zp not in self._readers:
            self._readers[zp] = LazyZipReader(zp)
        rgb = self._readers[zp].read_rgb(rec["img_member"])
        return preprocess_squash_512(rgb, size=self.img_size), self.t_int[loc]


def build_stratified_val_items(
    val_manifest: list[dict[str, Any]],
    max_hq: int = 80,
    max_coco_s: int = 40,
    max_coco_m: int = 40,
    max_coco_l: int = 40,
) -> list[dict[str, Any]]:
    """Build stratified 200-instance held-out val set (80 HQSeg + 40 Small / 40 Medium / 40 Large COCO)."""
    readers: dict[str, LazyZipReader] = {}
    hq_items, s_items, m_items, l_items = [], [], [], []
    for rec in val_manifest:
        src = rec["source"]
        if src == "hqseg" and len(hq_items) >= max_hq:
            continue
        if src != "hqseg" and len(s_items) >= max_coco_s and len(m_items) >= max_coco_m and len(l_items) >= max_coco_l:
            continue
        zp = rec["zip_path"]
        if zp not in readers:
            readers[zp] = LazyZipReader(zp)
        rgb = readers[zp].read_rgb(rec["img_member"])
        h, w = rgb.shape[:2]
        if src == "hqseg":
            m = readers[zp].read_mask(rec["mask_member"])
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            if np.any(m):
                bbox = mask_to_bbox_xyxy(m)
                if bbox is not None:
                    hq_items.append({"source": src, "bucket": "hq", "rgb": rgb, "gt": m, "bbox": bbox})
        else:
            picked = set()
            for ann in rec.get("anns", []):
                m = decode_coco_ann_mask(ann, h, w)
                if m is None:
                    continue
                area = int(np.count_nonzero(m))
                if area < 16:
                    continue
                bkt = "S" if area < 1024 else ("M" if area < 9216 else "L")
                if bkt in picked:
                    continue
                target_list, cap = (
                    (s_items, max_coco_s) if bkt == "S" else ((m_items, max_coco_m) if bkt == "M" else (l_items, max_coco_l))
                )
                if len(target_list) >= cap:
                    continue
                bbox = mask_to_bbox_xyxy(m)
                if bbox is None:
                    continue
                target_list.append({"source": src, "bucket": bkt, "rgb": rgb, "gt": m, "bbox": bbox})
                picked.add(bkt)
        if (
            len(hq_items) >= max_hq
            and len(s_items) >= max_coco_s
            and len(m_items) >= max_coco_m
            and len(l_items) >= max_coco_l
        ):
            break
    print(f"Stratified Val Counts: HQ={len(hq_items)}, COCO_S={len(s_items)}, COCO_M={len(m_items)}, COCO_L={len(l_items)}")
    return hq_items + s_items + m_items + l_items


def compute_pure_single_prompt_loss(
    m_s: torch.Tensor,
    u_s: torch.Tensor,
    m_t_all: torch.Tensor,
    u_t_all: torch.Tensor,
    tau: float = 2.0,
    lambda_kd: float = 0.25,
    lambda_iou: float = 1.0,
) -> tuple[torch.Tensor | None, dict[str, float] | None]:
    """100% pure SAM 3 argmax KD with WTA min-of-K over student slots (zero GT fallback)."""
    with torch.amp.autocast("cuda", enabled=False):
        m_t_all = m_t_all.float()
        u_t_all = u_t_all.float()
        if m_t_all.shape[-2:] != m_s.shape[-2:]:
            m_t_all = F.interpolate(m_t_all.unsqueeze(0), size=m_s.shape[-2:], mode="bilinear", align_corners=False).squeeze(0)
        best_t = int(torch.argmax(u_t_all).item()) if m_t_all.shape[0] > 1 else 0
        m_t = m_t_all[best_t : best_t + 1]
        y_hat_t = (m_t > 0.0).float()
        if y_hat_t.sum() < 1.0:
            return None, None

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
        return l_seg + lambda_kd * l_kd + lambda_iou * l_iou, {
            "seg": float(l_seg.item()), "kd": float(l_kd.item()), "iou": float(l_iou.item()),
        }


@torch.no_grad()
def validate_unified_fp16(student, val_items: list[dict[str, Any]], img_size: int = 768) -> dict[str, float]:
    was_training = student.training
    student.eval()
    predictor = UnifiedSquashPredictor(student, img_size=img_size, device="cuda")
    hq_box, hq_1c, coco_box, coco_1c, coco_3c = [], [], [], [], []
    coco_1c_s = []
    fp16_nans = 0

    with torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
        for it in val_items:
            rgb, gt, bbox = it["rgb"], it["gt"], it["bbox"]
            predictor.set_image(rgb, compute_grounding=False)
            if torch.isnan(predictor.int_embed).any():
                fp16_nans += 1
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
                if it.get("bucket") == "S":
                    coco_1c_s.append(c1_iou)

    if was_training:
        student.train()
        student.backbone.eval()

    _m = lambda xs: round(float(np.mean(xs)), 2) if xs else 0.0
    hq_b, hq_1, co_b, co_1, co_3 = _m(hq_box), _m(hq_1c), _m(coco_box), _m(coco_1c), _m(coco_3c)
    return {
        "val_combined": round(0.20 * hq_b + 0.15 * hq_1 + 0.25 * co_b + 0.20 * co_1 + 0.20 * co_3, 2),
        "hq_box_mIoU": hq_b,
        "hq_1click_mIoU": hq_1,
        "coco_box_mIoU": co_b,
        "coco_1click_mIoU": co_1,
        "coco_1click_S": _m(coco_1c_s),
        "coco_3click_mIoU": co_3,
        "fp16_nans": fp16_nans,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step1_ckpt", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_v2/step1_ready.pt")
    parser.add_argument("--init_evit_ckpt", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/dereg_kd_l1/dereg_kd_best.pt")
    parser.add_argument("--data_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3")
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--out_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_v2")
    parser.add_argument("--img_size", type=int, default=768)
    parser.add_argument("--prewarm_steps", type=int, default=600)
    parser.add_argument("--max_steps", type=int, default=10000)
    parser.add_argument("--encoder_freeze_steps", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr_decoder", type=float, default=1.5e-4)
    parser.add_argument("--lr_adapter", type=float, default=6.0e-5)
    parser.add_argument("--tau", type=float, default=2.0)
    parser.add_argument("--lambda_kd", type=float, default=0.25)
    parser.add_argument("--lambda_iou", type=float, default=1.0)
    parser.add_argument("--lambda_feat_reg", type=float, default=1.5)
    parser.add_argument("--val_every_steps", type=int, default=1000)
    args = parser.parse_args()

    ensure_repo_paths(args.repos_dir)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    int_cache = data_dir / "cache_int_sq64"

    full_manifest = json.loads((data_dir / "cache" / "manifest_50000.json").read_text())
    train_manifest = full_manifest[:-1000]
    val_items = build_stratified_val_items(full_manifest[-1000:], max_hq=80, max_coco_s=40, max_coco_m=40, max_coco_l=40)

    student, _ = build_unified_student_from_ckpt(args.step1_ckpt, args.init_evit_ckpt, args.repos_dir, "efficientvit-sam-l1", "cuda")

    # Snapshot strictly frozen backbone + lat_s2/3/4 + grounding neck BEFORE Pre-Warm
    frozen_ref = {
        k: v.detach().clone().cpu()
        for k, v in student.state_dict().items()
        if k.startswith("backbone.")
        or k.startswith("shared_neck.lat_s2.")
        or k.startswith("shared_neck.lat_s3.")
        or k.startswith("shared_neck.lat_s4.")
        or (k.startswith("shared_neck.") and not k.startswith("shared_neck.int_"))
    }
    print(f"[Audit Snapshot] Frozen backbone/grounding tensors={len(frozen_ref)}")

    # Phase 0: Pre-Warm ONLY high-res interactive adapter skips on cached 50K squash targets (decoder & int_norm frozen)
    def eval_prewarm_chunk49() -> float:
        student.eval()
        blob = torch.load(int_cache / "int_sq64_chunk_049.pt", map_location="cpu", weights_only=False)
        vds = PreWarmIntChunkDataset(full_manifest, blob, img_size=args.img_size)
        vl = DataLoader(vds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)
        tot, n = 0.0, 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            for x_sq, t_int in vl:
                if n >= 16:
                    break
                x_sq = x_sq.cuda(non_blocking=True)
                t_int = t_int.cuda(non_blocking=True).float()
                raw_int, _ = student.forward_interactive_raw_and_norm(x_sq)
                tot += float(F.mse_loss(channel_layer_norm_2d(raw_int.float()), t_int).item())
                n += 1
        return tot / max(1, n)

    int_mods = student.shared_neck.interactive_modules()
    new_hr_mods = student.shared_neck.interactive_new_hr_modules()
    new_hr_ids = {id(p) for m in new_hr_mods for p in m.parameters()}
    new_hr_params = [p for m in new_hr_mods for p in m.parameters()]
    old_int_params = [p for m in int_mods for p in m.parameters() if id(p) not in new_hr_ids]

    if args.prewarm_steps > 0:
        t_pw = time.perf_counter()
        pw_before = eval_prewarm_chunk49()
        print(f"[PreWarm Start] chunk_049 val_int_ln={pw_before:.4f}")
        set_requires_grad(student, False)
        for m in int_mods:
            set_requires_grad(m, True)
            m.train()
        student.backbone.eval()

        pw_opt = torch.optim.AdamW(
            [{"params": new_hr_params, "lr": 1.5e-3}, {"params": old_int_params, "lr": 1.0e-4}],
            weight_decay=1e-4,
        )
        pw_warm = 30
        pw_sched = torch.optim.lr_scheduler.LambdaLR(
            pw_opt,
            lambda s: (float(s + 1) / pw_warm) if s < pw_warm else (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, float(s - pw_warm) / max(1, args.prewarm_steps - pw_warm))))),
        )
        pw_win = deque(maxlen=25)
        pw_step = 0
        for cid in range(10):
            if pw_step >= args.prewarm_steps:
                break
            blob = torch.load(int_cache / f"int_sq64_chunk_{cid:03d}.pt", map_location="cpu", weights_only=False)
            pds = PreWarmIntChunkDataset(full_manifest, blob, img_size=args.img_size)
            ploader = DataLoader(pds, batch_size=16, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
            for x_sq, t_int in ploader:
                if pw_step >= args.prewarm_steps:
                    break
                x_sq = x_sq.cuda(non_blocking=True)
                t_int = t_int.cuda(non_blocking=True).float()
                pw_opt.zero_grad(set_to_none=True)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    bb_dict = student.backbone(x_sq)
                    p2_in = student.shared_neck.forward_shared_in(bb_dict).detach()
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    raw_int = student.shared_neck.forward_interactive_from_in(bb_dict, p2_in)
                    s_ln = channel_layer_norm_2d(raw_int.float())
                    l_mse = F.mse_loss(s_ln, t_int)
                    loss = l_mse + 0.25 * spatial_grad_l1_loss(s_ln, t_int, apply_channel_ln=False)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(new_hr_params + old_int_params, 5.0)
                pw_opt.step()
                pw_sched.step()
                pw_step += 1
                pw_win.append(float(l_mse.item()))
                if pw_step in (100, 300, 600) or pw_step == args.prewarm_steps:
                    print(f"  [PreWarm {pw_step}/{args.prewarm_steps}] win_int_ln={sum(pw_win)/len(pw_win):.4f} ({time.perf_counter()-t_pw:.1f}s)")
            del blob, pds, ploader

        pw_after = eval_prewarm_chunk49()
        print(f"[PreWarm Done] chunk_049 val_int_ln={pw_after:.4f} (was {pw_before:.4f}, {time.perf_counter()-t_pw:.1f}s)")

    teacher = SAM3TeacherWrapper(str(data_dir / "checkpoints" / "sam3.pt"), repos_dir=args.repos_dir, device="cuda", use_bf16=True)
    reset_leaked_cuda_autocast()
    print(f"[Autocast Check] cuda_autocast_enabled={torch.is_autocast_enabled('cuda')}")

    # Phase 1: Two-stage Online Pure SAM 3 KD
    set_requires_grad(student, False)
    adapter_mods = int_mods + [student.int_norm]
    dec_mods = [student.prompt_encoder, student.mask_decoder]
    for m in dec_mods:
        set_requires_grad(m, True)

    adapter_params = [p for m in adapter_mods for p in m.parameters()]
    dec_params = [p for m in dec_mods for p in m.parameters()]
    print(f"Trainable Step-2A: adapter+norm={sum(p.numel() for p in adapter_params)/1e6:.2f}M, decoder={sum(p.numel() for p in dec_params)/1e6:.2f}M")

    optimizer = torch.optim.AdamW(
        [{"params": dec_params, "lr": args.lr_decoder}, {"params": adapter_params, "lr": args.lr_adapter}],
        weight_decay=1e-4,
    )
    warmup = 300

    def lr_lambda_dec(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, args.max_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    def lr_lambda_adapter(step: int) -> float:
        if step < args.encoder_freeze_steps:
            return 0.0
        ramp = 250
        if step < args.encoder_freeze_steps + ramp:
            return (float(step - args.encoder_freeze_steps + 1) / float(ramp)) * lr_lambda_dec(step)
        return lr_lambda_dec(step)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [lr_lambda_dec, lr_lambda_adapter])
    init_val = validate_unified_fp16(student, val_items, img_size=args.img_size)
    print(f"[Init Step-2A FP16 (200 stratified items)] {init_val}")
    assert init_val["fp16_nans"] == 0, f"FP16 NaN at init: {init_val}"

    ds = SquashMaskKDDataset(train_manifest, max_objects=3, img_size=args.img_size)
    global_step = 0
    best_val_score = -1.0
    history: list[dict[str, Any]] = [{"step": 0, "val": init_val}]
    t0 = time.time()
    epoch = 0

    while global_step < args.max_steps:
        epoch += 1
        g = torch.Generator().manual_seed(4040 + epoch)
        perm = torch.randperm(len(ds), generator=g).tolist()
        loader = DataLoader(torch.utils.data.Subset(ds, perm), batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=collate_keep_list)

        student.train()
        student.backbone.eval()
        win = deque(maxlen=50)

        for batch in loader:
            if global_step >= args.max_steps:
                break
            if not batch:
                continue

            enc_frozen = global_step < args.encoder_freeze_steps
            for m in adapter_mods:
                set_requires_grad(m, not enc_frozen)
                m.eval() if enc_frozen else m.train()

            pil_imgs = [Image.fromarray(item["rgb"]) for item in batch]
            z_t_batch = teacher.set_image_batch(pil_imgs)["image_embed"]  # (B, 256, 72, 72) float32 on GPU

            pre_queries: list[list[dict[str, Any]]] = []
            for bi, item in enumerate(batch):
                orig_h, orig_w = item["orig_hw"]
                item_qs = []
                for gt_mask in item["gt_masks"]:
                    bbox = mask_to_bbox_xyxy(gt_mask)
                    jbox = jitter_box(bbox, orig_h, orig_w) if bbox is not None else None
                    m_t_box, u_t_box = teacher.query_raw_lowres_for_img_idx(bi, box=jbox, multimask_output=False) if jbox is not None else (None, None)
                    pt_coords, pt_labels = sample_random_fg_point(gt_mask)
                    m_t_pt, u_t_pt = teacher.query_raw_lowres_for_img_idx(bi, point_coords=pt_coords, point_labels=pt_labels, multimask_output=True)
                    item_qs.append({
                        "gt_mask": gt_mask,
                        "jbox": jbox,
                        "m_t_box": m_t_box.cuda(non_blocking=True).float() if m_t_box is not None else None,
                        "u_t_box": u_t_box.cuda(non_blocking=True).float() if u_t_box is not None else None,
                        "pt_coords": pt_coords,
                        "pt_labels": pt_labels,
                        "m_t_pt": m_t_pt.cuda(non_blocking=True).float(),
                        "u_t_pt": u_t_pt.cuda(non_blocking=True).float(),
                    })
                pre_queries.append(item_qs)

            s_imgs = torch.stack([item["student_tensor"] for item in batch], dim=0).cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                bb_dict = student.backbone(s_imgs)
                p2_in = student.shared_neck.forward_shared_in(bb_dict).detach()

            if enc_frozen:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    raw_int = student.shared_neck.forward_interactive_from_in(bb_dict, p2_in)
                    int_embeds = student.int_norm(raw_int)
                int_embeds = int_embeds.detach()
                feat_reg_loss = torch.zeros((), device="cuda", dtype=torch.float32)
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    raw_int = student.shared_neck.forward_interactive_from_in(bb_dict, p2_in)
                    int_embeds = student.int_norm(raw_int)
                with torch.amp.autocast("cuda", enabled=False):
                    ln_s = channel_layer_norm_2d(raw_int.float())
                    ln_t = channel_layer_norm_2d(F.interpolate(z_t_batch.float(), size=(64, 64), mode="bilinear", align_corners=False))
                    feat_reg_loss = F.mse_loss(ln_s, ln_t) + 0.20 * spatial_grad_l1_loss(ln_s, ln_t, apply_channel_ln=False)

            prompt_losses = []
            for bi, item in enumerate(batch):
                z_s = int_embeds[bi : bi + 1]
                orig_h, orig_w = item["orig_hw"]
                for q in pre_queries[bi]:
                    if q["jbox"] is not None:
                        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                            m_s4, u_s4 = student.forward_prompts_squash(
                                z_s, (orig_h, orig_w), boxes=torch.from_numpy(q["jbox"][None, :]).cuda(), return_all_slots=True
                            )
                        l_b0, _ = compute_pure_single_prompt_loss(m_s4[:, 0:1], u_s4[:, 0:1], q["m_t_box"], q["u_t_box"], tau=args.tau, lambda_kd=args.lambda_kd, lambda_iou=args.lambda_iou)
                        l_bm, _ = compute_pure_single_prompt_loss(m_s4[:, 1:4], u_s4[:, 1:4], q["m_t_box"], q["u_t_box"], tau=args.tau, lambda_kd=args.lambda_kd, lambda_iou=args.lambda_iou)
                        if l_b0 is not None and l_bm is not None:
                            prompt_losses.append(0.5 * (l_b0 + l_bm))

                    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                        m_sp, u_sp = student.forward_prompts_squash(
                            z_s, (orig_h, orig_w),
                            point_coords=torch.from_numpy(q["pt_coords"][None, :, :]).cuda(),
                            point_labels=torch.from_numpy(q["pt_labels"][None, :]).cuda(),
                            multimask_output=True,
                        )
                    l_pt, _ = compute_pure_single_prompt_loss(m_sp, u_sp, q["m_t_pt"], q["u_t_pt"], tau=args.tau, lambda_kd=args.lambda_kd, lambda_iou=args.lambda_iou)
                    if l_pt is not None:
                        prompt_losses.append(l_pt)

                    if random.random() < 0.80:
                        with torch.no_grad():
                            best_s = int(torch.argmax(u_sp[0].float()).item())
                            s_pred = F.interpolate(m_sp[:, best_s : best_s + 1].detach().float(), (orig_h, orig_w), mode="bilinear", align_corners=False)[0, 0].cpu().numpy() > 0.0
                            clicker = InteractiveClicker(q["gt_mask"])
                            clicker.coords = [(float(q["pt_coords"][0, 0]), float(q["pt_coords"][0, 1]))]
                            clicker.labels = [int(q["pt_labels"][0])]
                            c2_c, c2_l = clicker.make_next_click(s_pred)
                        m_tc2, u_tc2 = teacher.query_raw_lowres_for_img_idx(bi, point_coords=c2_c, point_labels=c2_l, multimask_output=False)
                        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                            m_sc2, u_sc2 = student.forward_prompts_squash(
                                z_s, (orig_h, orig_w), point_coords=torch.from_numpy(c2_c[None]).cuda(), point_labels=torch.from_numpy(c2_l[None]).cuda(), multimask_output=False
                            )
                        l_c2, _ = compute_pure_single_prompt_loss(m_sc2, u_sc2, m_tc2.cuda().float(), u_tc2.cuda().float(), tau=args.tau, lambda_kd=args.lambda_kd, lambda_iou=args.lambda_iou)
                        if l_c2 is not None:
                            prompt_losses.append(l_c2)

                        if random.random() < 0.75:
                            with torch.no_grad():
                                s_p2 = F.interpolate(m_sc2.detach().float(), (orig_h, orig_w), mode="bilinear", align_corners=False)[0, 0].cpu().numpy() > 0.0
                                c3_c, c3_l = clicker.make_next_click(s_p2)
                            m_tc3, u_tc3 = teacher.query_raw_lowres_for_img_idx(bi, point_coords=c3_c, point_labels=c3_l, multimask_output=False)
                            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                                m_sc3, u_sc3 = student.forward_prompts_squash(
                                    z_s, (orig_h, orig_w), point_coords=torch.from_numpy(c3_c[None]).cuda(), point_labels=torch.from_numpy(c3_l[None]).cuda(), multimask_output=False
                                )
                            l_c3, _ = compute_pure_single_prompt_loss(m_sc3, u_sc3, m_tc3.cuda().float(), u_tc3.cuda().float(), tau=args.tau, lambda_kd=args.lambda_kd, lambda_iou=args.lambda_iou)
                            if l_c3 is not None:
                                prompt_losses.append(l_c3)

            if not prompt_losses:
                continue
            loss = torch.stack(prompt_losses).mean() + args.lambda_feat_reg * feat_reg_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dec_params + ([] if enc_frozen else adapter_params), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            win.append(float(loss.item()))

            if global_step % 100 == 0:
                print(f"[Step2A {global_step}/{args.max_steps}] loss={sum(win)/len(win):.3f} feat={float(feat_reg_loss.item()):.3f} frozen_enc={enc_frozen} ({time.perf_counter()-t0:.0f}s)")

            if global_step == args.encoder_freeze_steps or global_step % args.val_every_steps == 0 or global_step == args.max_steps:
                v = validate_unified_fp16(student, val_items, img_size=args.img_size)
                assert v["fp16_nans"] == 0, f"FP16 NaN detected: {v}"
                history.append({"step": global_step, "val": v})
                (out_dir / "history_step2a.json").write_text(json.dumps(history, indent=2))
                print(f"--> [Val step {global_step}] {v}")
                if global_step >= args.encoder_freeze_steps and v["val_combined"] >= best_val_score:
                    best_val_score = v["val_combined"]
                    torch.save({"evit_model": "efficientvit-sam-l1", "img_size": args.img_size, "step": global_step, "val": v, "unified_state_dict": student.state_dict()}, out_dir / "step2a_best.pt")
                student.train()
                student.backbone.eval()

    last_payload = {
        "evit_model": "efficientvit-sam-l1",
        "img_size": args.img_size,
        "step": global_step,
        "val": history[-1]["val"],
        "unified_state_dict": student.state_dict(),
    }
    torch.save(last_payload, out_dir / "step2a_last.pt")

    for tag_name, pth in (("step2a_best.pt", out_dir / "step2a_best.pt"), ("step2a_last.pt", out_dir / "step2a_last.pt")):
        ck = torch.load(pth, map_location="cpu", weights_only=False)
        cur_sd = ck["unified_state_dict"]
        mutated = [k for k, ref in frozen_ref.items() if not torch.equal(cur_sd[k], ref)]
        print(f"[Step-2A Invariance Audit | {tag_name}] Mutated frozen tensors: {len(mutated)}")
        assert len(mutated) == 0, f"{tag_name} mutated frozen tensors: {mutated[:5]}"
        ck["mutated_frozen_tensors"] = 0
        torch.save(ck, pth)

    print(f"=== Stage-2A Complete! Best val_combined={best_val_score:.2f} | Saved step2a_best.pt & step2a_last.pt ===")


if __name__ == "__main__":
    main()
