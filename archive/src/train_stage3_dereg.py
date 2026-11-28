r"""Stage 3 Regression-Elimination & Tiny-Student Mask Distillation:
Combines Selective Dual-Teacher Gating (SAM 3 + SAM 1 SA-1B Anchor + GT Guardrail)
with 128x128 RoI-Aligned Local Mask/Logit Supervision for Small Objects & Tight Boxes."""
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

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from datasets_zip import LazyZipReader, decode_coco_ann_mask
from metrics import InteractiveClicker, compute_iou, mask_to_bbox_xyxy
from models_wrapper import (
    SAM3TeacherWrapper,
    channel_layer_norm_2d,
    ensure_repo_paths,
    forward_student_prompts_unpadded,
    preprocess_for_efficientvit_sam,
    recalibrate_encoder_bn_stats,
)
from tinyml_models import register_tiny_sam_models


def set_bn_eval(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm)):
            m.eval()


def set_requires_grad(module: nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(flag)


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


class BalancedSmallAwareDataset(Dataset):
    """Samples up to `max_objects` instances per image, explicitly oversampling small/medium COCO instances."""

    def __init__(self, manifest: list[dict[str, Any]], max_objects: int = 3, img_size: int = 512):
        self.manifest = manifest
        self.max_objects = max_objects
        self.img_size = img_size
        zps = {m["zip_path"] for m in manifest}
        self._readers = {zp: LazyZipReader(zp) for zp in zps}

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
            anns = list(rec.get("anns", []))
            # 55% of the time prioritize smaller/medium instances to eliminate APS & 1-click-Small regression!
            if random.random() < 0.55:
                anns.sort(key=lambda a: float(a.get("area", 1e9)))
            else:
                random.shuffle(anns)
            for ann in anns:
                m = decode_coco_ann_mask(ann, h, w)
                if m is not None and int(np.count_nonzero(m)) >= 16:
                    gt_masks.append(m)
                    if len(gt_masks) >= self.max_objects:
                        break

        prep = preprocess_for_efficientvit_sam(rgb, target_img_size=self.img_size)
        return {
            "rgb": rgb,
            "student_tensor": prep["tensor"],
            "orig_hw": prep["orig_hw"],
            "input_hw_1024": prep["input_hw_1024"],
            "feat_hw_64": prep["feat_hw_64"],
            "gt_masks": gt_masks,
        }


def collate_keep_list(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [b for b in batch if len(b["gt_masks"]) > 0]


def tight_or_light_jitter_box(xyxy: np.ndarray, h: int, w: int) -> np.ndarray:
    """50% exact tight box (matching ViTDet high-IoU boxes), 50% light 2.5% corner jitter."""
    if random.random() < 0.50:
        return xyxy.astype(np.float32)
    x0, y0, x1, y1 = xyxy
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    std_x = min(6.0, bw * 0.025)
    std_y = min(6.0, bh * 0.025)
    nx0 = float(np.clip(x0 + np.random.normal(0, std_x), 0, w - 2))
    ny0 = float(np.clip(y0 + np.random.normal(0, std_y), 0, h - 2))
    nx1 = float(np.clip(x1 + np.random.normal(0, std_x), nx0 + 1, w - 1))
    ny1 = float(np.clip(y1 + np.random.normal(0, std_y), ny0 + 1, h - 1))
    return np.array([nx0, ny0, nx1, ny1], dtype=np.float32)


def sample_random_fg_point(gt_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if random.random() < 0.65:
        clicker = InteractiveClicker(gt_mask)
        return clicker.make_next_click(None)
    ys, xs = np.nonzero(gt_mask)
    k = random.randrange(len(xs))
    return np.array([[float(xs[k]), float(ys[k])]], dtype=np.float32), np.array([1], dtype=np.int32)


def _crop_roi_128(
    tensor_k_256: torch.Tensor,
    box_orig_xyxy: np.ndarray,
    orig_hw: tuple[int, int],
    expand_ratio: float = 1.4,
    out_sz: int = 128,
    mode: str = "bilinear",
) -> torch.Tensor:
    """Crop `(K, 256, 256)` tensor around `1.4x` expanded bbox in normalized `256x256` space and resize to `(K, 128, 128)`."""
    oh, ow = orig_hw
    x0, y0, x1, y1 = box_orig_xyxy
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    bw = max(8.0, (x1 - x0) * expand_ratio)
    bh = max(8.0, (y1 - y0) * expand_ratio)

    rx0 = max(0, min(254, int(math.floor((cx - 0.5 * bw) * 256.0 / max(1.0, float(ow))))))
    ry0 = max(0, min(254, int(math.floor((cy - 0.5 * bh) * 256.0 / max(1.0, float(oh))))))
    rx1 = max(rx0 + 2, min(256, int(math.ceil((cx + 0.5 * bw) * 256.0 / max(1.0, float(ow))))))
    ry1 = max(ry0 + 2, min(256, int(math.ceil((cy + 0.5 * bh) * 256.0 / max(1.0, float(oh))))))

    crop = tensor_k_256[:, ry0:ry1, rx0:rx1].unsqueeze(0)
    if mode == "nearest":
        return F.interpolate(crop, size=(out_sz, out_sz), mode="nearest").squeeze(0)
    return F.interpolate(crop, size=(out_sz, out_sz), mode="bilinear", align_corners=False).squeeze(0)


def select_best_dual_teacher_target(
    m_t3_all: torch.Tensor,   # (K3, 256, 256)
    u_t3_all: torch.Tensor,   # (K3,)
    m_t1_all: torch.Tensor,   # (K1, 256, 256)
    u_t1_all: torch.Tensor,   # (K1,)
    gt_256: torch.Tensor,     # (1, 256, 256)
    gt_guard_iou: float = 0.80,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
    """
    Pick whichever teacher (`SAM 3` vs `SAM 1 SA-1B Anchor`) achieves higher IoU with GT on this prompt;
    if both fall below `gt_guard_iou` (e.g. tiny occluded instance or hollow DIS wireframe), anchor binary target
    to exact GT so noisy teacher failures never cause student regressions.
    Returns `(m_t [1,256,256], y_hat_t [1,256,256], u_t_scalar [], winner_str)`.
    """
    with torch.no_grad():
        if m_t3_all.shape[-2:] != (256, 256):
            m_t3_all = F.interpolate(m_t3_all.unsqueeze(0).float(), size=(256, 256), mode="bilinear", align_corners=False).squeeze(0)
        if m_t1_all.shape[-2:] != (256, 256):
            m_t1_all = F.interpolate(m_t1_all.unsqueeze(0).float(), size=(256, 256), mode="bilinear", align_corners=False).squeeze(0)

        ious3 = batch_mask_iou(m_t3_all, gt_256.expand_as(m_t3_all))
        b3 = int(torch.argmax(ious3).item())
        iou3 = float(ious3[b3].item())

        ious1 = batch_mask_iou(m_t1_all, gt_256.expand_as(m_t1_all))
        b1 = int(torch.argmax(ious1).item())
        iou1 = float(ious1[b1].item())

        # Tie-break slightly in favor of SAM 3 (+0.015 margin) when both are equally accurate
        if iou3 + 0.015 >= iou1:
            m_best = m_t3_all[b3 : b3 + 1].float()
            u_best = u_t3_all[b3].float().clamp(0.0, 1.0)
            best_iou = iou3
            src = "sam3"
        else:
            m_best = m_t1_all[b1 : b1 + 1].float()
            u_best = u_t1_all[b1].float().clamp(0.0, 1.0)
            best_iou = iou1
            src = "sam1"

        if best_iou < gt_guard_iou or (m_best > 0.0).float().sum() < 4.0:
            y_hat = gt_256.float()
            # Blend teacher boundary softness with clean GT sign (+/- 5.0)
            gt_logits = (gt_256.float() * 10.0) - 5.0
            m_best = 0.35 * m_best.clamp(-8.0, 8.0) + 0.65 * gt_logits
            u_best = torch.tensor(0.95, device=gt_256.device, dtype=torch.float32)
            src = "gt_guard"
        else:
            # Blend teacher pseudo-mask with GT on fine interior/exterior when GT is available
            y_hat = (m_best > 0.0).float()

        return m_best, y_hat, u_best, src


def compute_dereg_prompt_loss(
    m_s: torch.Tensor,          # (1, K, 256, 256)
    u_s: torch.Tensor,          # (1, K)
    m_t: torch.Tensor,          # (1, 256, 256)
    y_hat_t: torch.Tensor,      # (1, 256, 256)
    u_t_val: torch.Tensor,      # scalar
    bbox_xyxy: np.ndarray | None,
    orig_hw: tuple[int, int],
    tau: float,
    lambda_kd: float,
    lambda_iou: float,
    roi_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute global 256x256 + RoI-cropped 128x128 distillation loss in FP32."""
    with torch.amp.autocast("cuda", enabled=False):
        k_s = m_s.shape[1]
        m_s_flat = m_s.squeeze(0).float()     # (K, 256, 256)
        u_s_flat = u_s.squeeze(0).float()     # (K,)
        tgt_rep = y_hat_t.float().expand(k_s, -1, -1)

        l_foc = sigmoid_focal_loss(m_s_flat, tgt_rep)
        l_dic = dice_loss(m_s_flat, tgt_rep)
        l_seg_all = 20.0 * l_foc + l_dic

        best_s = int(torch.argmin(l_seg_all).item()) if k_s > 1 else 0
        l_seg_glob = l_seg_all[best_s]

        if lambda_kd > 0.0:
            soft_tgt = torch.sigmoid(m_t.squeeze(0).float() / tau)
            l_bce_glob = F.binary_cross_entropy_with_logits(m_s_flat[best_s] / tau, soft_tgt) * (tau * tau)
        else:
            l_bce_glob = torch.zeros_like(l_seg_glob)

        # RoI-cropped 128x128 local supervision for small objects & tight box boundaries
        if roi_weight > 0.0 and bbox_xyxy is not None:
            ms_roi = _crop_roi_128(m_s_flat[best_s : best_s + 1], bbox_xyxy, orig_hw, mode="bilinear")
            yt_roi = _crop_roi_128(y_hat_t.float(), bbox_xyxy, orig_hw, mode="nearest")
            l_seg_roi = (20.0 * sigmoid_focal_loss(ms_roi, yt_roi) + dice_loss(ms_roi, yt_roi))[0]
            if lambda_kd > 0.0:
                mt_roi = _crop_roi_128(m_t.float(), bbox_xyxy, orig_hw, mode="bilinear")
                soft_roi = torch.sigmoid(mt_roi.squeeze(0) / tau)
                l_bce_roi = F.binary_cross_entropy_with_logits(ms_roi.squeeze(0) / tau, soft_roi) * (tau * tau)
            else:
                l_bce_roi = torch.zeros_like(l_seg_roi)
            l_seg = 0.55 * l_seg_glob + roi_weight * l_seg_roi
            l_bce = 0.55 * l_bce_glob + roi_weight * l_bce_roi
        else:
            l_seg = l_seg_glob
            l_bce = l_bce_glob

        with torch.no_grad():
            iou_tgt = batch_mask_iou(m_s_flat, tgt_rep).clone()
            iou_tgt[best_s] = 0.65 * iou_tgt[best_s] + 0.35 * u_t_val
        l_iou = F.mse_loss(u_s_flat, iou_tgt)

        total = l_seg + lambda_kd * l_bce + lambda_iou * l_iou
        return total, {
            "seg": float(l_seg.item()),
            "kd": float(l_bce.item()),
            "iou": float(l_iou.item()),
        }


def build_heldout_val_items(val_manifest: list[dict[str, Any]], max_hq: int = 30, max_coco: int = 45) -> list[dict[str, Any]]:
    """Build deterministic held-out validation items including small, medium, and large COCO instances."""
    readers: dict[str, LazyZipReader] = {}
    hq_items, coco_items = [], []
    for rec in val_manifest:
        src = rec["source"]
        if src == "hqseg" and len(hq_items) >= max_hq:
            continue
        if src != "hqseg" and len(coco_items) >= max_coco:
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
                    hq_items.append({"source": "hqseg", "rgb": rgb, "gt": m, "bbox": bbox, "small": False})
        else:
            for ann in rec.get("anns", [])[:2]:
                m = decode_coco_ann_mask(ann, h, w)
                if m is not None and int(np.count_nonzero(m)) >= 25:
                    bbox = mask_to_bbox_xyxy(m)
                    if bbox is not None:
                        coco_items.append({
                            "source": "coco",
                            "rgb": rgb,
                            "gt": m,
                            "bbox": bbox,
                            "small": float(ann.get("area", 9999)) < 1024.0,
                        })
                        if len(coco_items) >= max_coco:
                            break
        if len(hq_items) >= max_hq and len(coco_items) >= max_coco:
            break
    return hq_items + coco_items


@torch.no_grad()
def validate_heldout_fp16(student: nn.Module, val_items: list[dict[str, Any]]) -> dict[str, float]:
    from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor

    was_training = student.training
    student.eval()
    predictor = EfficientViTSamPredictor(student)

    hq_box, hq_1c, coco_box, coco_1c, coco_small_box = [], [], [], [], []
    fp16_nans = 0

    with torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
        for it in val_items:
            rgb, gt, bbox = it["rgb"], it["gt"], it["bbox"]
            predictor.set_image(rgb, image_format="RGB")
            if torch.isnan(predictor.features).any():
                fp16_nans += 1
                continue

            is_hq = it["source"] == "hqseg"
            masks_b, ious_b, _ = predictor.predict(
                point_coords=None, point_labels=None, box=bbox, multimask_output=(not is_hq)
            )
            if np.isnan(ious_b).any():
                fp16_nans += 1
                continue
            best_b = int(np.argmax(ious_b))
            biou = compute_iou(masks_b[best_b], gt)

            clicker = InteractiveClicker(gt)
            coords, labels = clicker.make_next_click(None)
            ms_p, us_p, _ = predictor.predict(point_coords=coords, point_labels=labels, box=None, multimask_output=True)
            c1_iou = compute_iou(ms_p[int(np.argmax(us_p))], gt)

            if is_hq:
                hq_box.append(biou)
                hq_1c.append(c1_iou)
            else:
                coco_box.append(biou)
                coco_1c.append(c1_iou)
                if it.get("small", False):
                    coco_small_box.append(biou)

    if was_training:
        student.train()
        set_bn_eval(student.image_encoder)

    def _m(xs: list[float]) -> float:
        return round(float(np.mean(xs)), 2) if xs else 0.0

    hq_b, hq_1, co_b, co_1, co_sb = _m(hq_box), _m(hq_1c), _m(coco_box), _m(coco_1c), _m(coco_small_box)
    comb = round(0.25 * (hq_b + hq_1 + co_b + co_1), 2)
    return {
        "val_combined": comb,
        "hq_box_mIoU": hq_b,
        "hq_1click_mIoU": hq_1,
        "coco_box_mIoU": co_b,
        "coco_small_box_mIoU": co_sb,
        "coco_1click_mIoU": co_1,
        "fp16_nans": fp16_nans,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 Dual-Teacher RoI De-Regression & Tiny-Student KD")
    parser.add_argument("--model_name", type=str, default="efficientvit-sam-l0")
    parser.add_argument("--init_ckpt", type=str, required=True)
    parser.add_argument("--sam3_ckpt", type=str, required=True)
    parser.add_argument("--sam1_anchor_ckpt", type=str, required=True, help="Pretrained SAM 1 EfficientViT-SAM anchor")
    parser.add_argument("--sam1_anchor_model", type=str, default="efficientvit-sam-l0")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--train_offset", type=int, default=16000)
    parser.add_argument("--max_train_images", type=int, default=24000)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr_decoder", type=float, default=6e-5)
    parser.add_argument("--lr_backbone_mult", type=float, default=0.15)
    parser.add_argument("--encoder_freeze_steps", type=int, default=0)
    parser.add_argument("--lambda_feat_reg", type=float, default=0.25)
    parser.add_argument("--tau", type=float, default=2.0)
    parser.add_argument("--lambda_kd", type=float, default=0.15)
    parser.add_argument("--lambda_iou", type=float, default=1.0)
    parser.add_argument("--roi_weight", type=float, default=0.65)
    parser.add_argument("--enable_3click", action="store_true")
    parser.add_argument("--freeze_backbone_only", action="store_true")
    parser.add_argument("--save_every_steps", type=int, default=500)
    parser.add_argument("--val_every_steps", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    register_tiny_sam_models(args.repos_dir)
    from efficientvit.sam_model_zoo import create_efficientvit_sam_model

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.manifest, "r") as f:
        full_manifest = json.load(f)
    avail_train = full_manifest[:-1000]
    train_manifest = avail_train[args.train_offset : args.train_offset + args.max_train_images]
    val_manifest = full_manifest[-1000:]
    print(f"Loaded {len(train_manifest)} training images for Stage 3 Dual-Teacher RoI Distillation")
    val_items = build_heldout_val_items(val_manifest)

    student = create_efficientvit_sam_model(args.model_name, pretrained=False)
    sd = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    student.load_state_dict(sd, strict=True)
    student = student.cuda()
    set_requires_grad(student, True)

    teacher_sam3 = SAM3TeacherWrapper(args.sam3_ckpt, repos_dir=args.repos_dir, device="cuda", use_bf16=True)

    sam1_anchor = create_efficientvit_sam_model(args.sam1_anchor_model, pretrained=False)
    sd1 = torch.load(args.sam1_anchor_ckpt, map_location="cpu", weights_only=False)
    if isinstance(sd1, dict) and "state_dict" in sd1:
        sd1 = sd1["state_dict"]
    sam1_anchor.load_state_dict({(k[7:] if k.startswith("module.") else k): v for k, v in sd1.items()}, strict=True)
    sam1_anchor = sam1_anchor.cuda().eval()
    set_requires_grad(sam1_anchor, False)

    if args.freeze_backbone_only:
        set_requires_grad(student.image_encoder.backbone, False)
        student.image_encoder.backbone.eval()
        enc_params = list(student.image_encoder.neck.parameters()) + list(student.image_encoder.norm.parameters())
    else:
        enc_params = list(student.image_encoder.parameters())
    dec_params = list(student.prompt_encoder.parameters()) + list(student.mask_decoder.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": dec_params, "lr": args.lr_decoder},
            {"params": enc_params, "lr": args.lr_decoder * args.lr_backbone_mult},
        ],
        weight_decay=1e-4,
    )

    steps_per_epoch = max(1, len(train_manifest) // args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = min(250, max(10, total_steps // 20))

    def lr_lambda_dec(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    def lr_lambda_enc(step: int) -> float:
        if step < args.encoder_freeze_steps:
            return 0.0
        ramp = 200
        if step < args.encoder_freeze_steps + ramp:
            return (float(step - args.encoder_freeze_steps + 1) / float(ramp)) * lr_lambda_dec(step)
        return lr_lambda_dec(step)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [lr_lambda_dec, lr_lambda_enc])

    start_epoch, start_step_in_epoch, global_step = 0, 0, 0
    best_val_score = -1.0
    history: list[dict[str, Any]] = []
    resume_pt = out_dir / "dereg_kd_resume.pt"

    if args.resume and resume_pt.exists():
        ck = torch.load(resume_pt, map_location="cpu", weights_only=False)
        student.load_state_dict(ck["state_dict"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = ck["epoch"]
        start_step_in_epoch = ck["step_in_epoch"] + 1
        global_step = ck["global_step"]
        best_val_score = float(ck.get("best_val_score", -1.0))
        history = ck.get("history", [])
        print(f"Resumed Stage 3 at epoch {start_epoch}, step {start_step_in_epoch}, best {best_val_score:.2f}")
        if start_epoch >= args.epochs and (out_dir / "dereg_kd_best.pt").exists():
            print("Stage 3 already finished; exiting.")
            return
    else:
        init_val = validate_heldout_fp16(student, val_items)
        print(f"[Init Validation FP16] {init_val}")
        if args.encoder_freeze_steps == 0:
            best_val_score = float(init_val["val_combined"])
            torch.save(student.state_dict(), out_dir / "dereg_kd_best.pt")

    img_sz = student.image_size[1]
    ds = BalancedSmallAwareDataset(train_manifest, max_objects=3, img_size=img_sz)
    bn_cal_indices = list(range(min(512, len(train_manifest))))

    def maybe_recal_and_validate(tag_label: str) -> dict[str, float]:
        nonlocal best_val_score
        if global_step > args.encoder_freeze_steps and not args.freeze_backbone_only:
            recalibrate_encoder_bn_stats(
                student.image_encoder,
                train_manifest,
                train_indices=bn_cal_indices,
                target_img_size=img_sz,
                num_images=min(512, len(bn_cal_indices)),
                batch_size=32,
                device="cuda",
            )
        val_res = validate_heldout_fp16(student, val_items)
        print(f"[{tag_label} | step {global_step}] {val_res}")
        assert val_res["fp16_nans"] == 0, f"FP16 NaNs detected: {val_res}"
        if val_res["val_combined"] >= best_val_score:
            best_val_score = val_res["val_combined"]
            tmp_b = str(out_dir / "dereg_kd_best.pt") + ".tmp"
            torch.save(student.state_dict(), tmp_b)
            os.replace(tmp_b, out_dir / "dereg_kd_best.pt")
        student.train()
        set_bn_eval(student.image_encoder)
        return val_res

    for epoch in range(start_epoch, args.epochs):
        g = torch.Generator().manual_seed(3030 + epoch)
        perm = torch.randperm(len(ds), generator=g).tolist()
        if epoch == start_epoch and start_step_in_epoch > 0:
            perm = perm[start_step_in_epoch * args.batch_size :]
        else:
            start_step_in_epoch = 0

        loader = DataLoader(
            torch.utils.data.Subset(ds, perm),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4,
            collate_fn=collate_keep_list,
        )

        student.train()
        set_bn_eval(student.image_encoder)
        ep_tot, ep_seg, ep_kd, ep_iou, ep_feat, ep_cnt = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        src_counts = {"sam3": 0, "sam1": 0, "gt_guard": 0}
        win_tot: deque[float] = deque(maxlen=50)
        t0 = time.time()

        pbar = tqdm(
            enumerate(loader, start=start_step_in_epoch),
            total=steps_per_epoch,
            initial=start_step_in_epoch,
            desc=f"Stage3-DeReg Epoch {epoch + 1}/{args.epochs}",
        )
        for step_idx, batch in pbar:
            if not batch:
                continue

            enc_frozen = global_step < args.encoder_freeze_steps
            if args.freeze_backbone_only:
                set_requires_grad(student.image_encoder.backbone, False)
                student.image_encoder.backbone.eval()
                set_requires_grad(student.image_encoder.neck, not enc_frozen)
                set_requires_grad(student.image_encoder.norm, not enc_frozen)
                set_bn_eval(student.image_encoder)
            else:
                set_requires_grad(student.image_encoder, not enc_frozen)
                if enc_frozen:
                    student.image_encoder.eval()
                else:
                    set_bn_eval(student.image_encoder)

            # 1. Batch-encode BOTH frozen teachers OUTSIDE student autocast!
            pil_imgs = [Image.fromarray(item["rgb"]) for item in batch]
            t3_feats = teacher_sam3.set_image_batch(pil_imgs)
            z_t3_batch = t3_feats["image_embed"]  # float32 (B, 256, 72, 72)

            s_imgs = torch.stack([item["student_tensor"] for item in batch], dim=0).cuda(non_blocking=True)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
                z_t1_batch = sam1_anchor.image_encoder(s_imgs).float()

            pre_queries: list[list[dict[str, Any]]] = []
            with torch.no_grad():
                for bi, item in enumerate(batch):
                    orig_h, orig_w = item["orig_hw"]
                    in_hw_1024 = item["input_hw_1024"]
                    z_t1_single = z_t1_batch[bi : bi + 1]
                    item_qs = []
                    for gt_mask in item["gt_masks"]:
                        gt_256_np = cv2.resize(gt_mask.astype(np.float32), (256, 256), interpolation=cv2.INTER_NEAREST)
                        gt_256 = torch.from_numpy(gt_256_np).unsqueeze(0).cuda(non_blocking=True)
                        bbox = mask_to_bbox_xyxy(gt_mask)
                        jbox = tight_or_light_jitter_box(bbox, orig_h, orig_w) if bbox is not None else None

                        box_target = None
                        if jbox is not None:
                            m_t3_b, u_t3_b = teacher_sam3.query_raw_lowres_for_img_idx(bi, box=jbox, multimask_output=True)
                            m_t1_b, u_t1_b = forward_student_prompts_unpadded(
                                sam1_anchor,
                                z_t1_single,
                                (orig_h, orig_w),
                                in_hw_1024,
                                boxes=torch.from_numpy(jbox[None, :]).cuda(),
                                multimask_output=True,
                            )
                            mb, yb, ub, sb = select_best_dual_teacher_target(
                                m_t3_b.cuda(non_blocking=True).float(),
                                u_t3_b.cuda(non_blocking=True).float(),
                                m_t1_b.squeeze(0).float(),
                                u_t1_b.squeeze(0).float(),
                                gt_256,
                            )
                            src_counts[sb] += 1
                            box_target = (mb, yb, ub)

                        pt_coords, pt_labels = sample_random_fg_point(gt_mask)
                        m_t3_p, u_t3_p = teacher_sam3.query_raw_lowres_for_img_idx(
                            bi, point_coords=pt_coords, point_labels=pt_labels, multimask_output=True
                        )
                        m_t1_p, u_t1_p = forward_student_prompts_unpadded(
                            sam1_anchor,
                            z_t1_single,
                            (orig_h, orig_w),
                            in_hw_1024,
                            point_coords=torch.from_numpy(pt_coords[None, :, :]).cuda(),
                            point_labels=torch.from_numpy(pt_labels[None, :]).cuda(),
                            multimask_output=True,
                        )
                        mp, yp, up, sp = select_best_dual_teacher_target(
                            m_t3_p.cuda(non_blocking=True).float(),
                            u_t3_p.cuda(non_blocking=True).float(),
                            m_t1_p.squeeze(0).float(),
                            u_t1_p.squeeze(0).float(),
                            gt_256,
                        )
                        src_counts[sp] += 1

                        item_qs.append(
                            {
                                "gt_mask": gt_mask,
                                "gt_256": gt_256,
                                "bbox": bbox,
                                "jbox": jbox,
                                "box_target": box_target,
                                "pt_coords": pt_coords,
                                "pt_labels": pt_labels,
                                "pt_target": (mp, yp, up),
                            }
                        )
                    pre_queries.append(item_qs)

            # 2. Student forward pass (cache_enabled=False)
            optimizer.zero_grad(set_to_none=True)
            enc_frozen = global_step < args.encoder_freeze_steps
            if enc_frozen and not args.freeze_backbone_only:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    z_s_batch = student.image_encoder(s_imgs)
                z_s_batch = z_s_batch.detach()
                feat_reg_loss = torch.zeros((), device="cuda", dtype=torch.float32)
            elif args.freeze_backbone_only:
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    z_s_batch = student.image_encoder(s_imgs)
                feat_reg_loss = torch.zeros((), device="cuda", dtype=torch.float32)
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    z_s_batch = student.image_encoder(s_imgs)
                if args.lambda_feat_reg > 0.0:
                    ln_s = channel_layer_norm_2d(z_s_batch.float())
                    f_losses = []
                    for bi, item in enumerate(batch):
                        fh, fw = item["feat_hw_64"]
                        zt_r = F.interpolate(z_t3_batch[bi : bi + 1], size=(fh, fw), mode="bilinear", align_corners=False)
                        ln_t = channel_layer_norm_2d(zt_r)[0]
                        f_losses.append(F.mse_loss(ln_s[bi, :, :fh, :fw], ln_t))
                    feat_reg_loss = torch.stack(f_losses).mean()
                else:
                    feat_reg_loss = torch.zeros((), device="cuda", dtype=torch.float32)

            prompt_losses = []
            step_stats = {"seg": 0.0, "kd": 0.0, "iou": 0.0, "n": 0}

            for bi, item in enumerate(batch):
                z_s_single = z_s_batch[bi : bi + 1]
                orig_h, orig_w = item["orig_hw"]
                in_hw_1024 = item["input_hw_1024"]

                for q in pre_queries[bi]:
                    gt_mask = q["gt_mask"]
                    gt_256 = q["gt_256"]
                    bbox = q["bbox"]

                    # Prompt A: Tight / Lightly-Jittered Box (supervise BOTH slot 0 and slots 1..3 + 128x128 RoI!)
                    if q["jbox"] is not None and q["box_target"] is not None:
                        mb, yb, ub = q["box_target"]
                        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                            m_s_all4, u_s_all4 = forward_student_prompts_unpadded(
                                student,
                                z_s_single,
                                (orig_h, orig_w),
                                in_hw_1024,
                                boxes=torch.from_numpy(q["jbox"][None, :]).cuda(),
                                return_all_slots=True,
                            )
                        l_b0, st_b0 = compute_dereg_prompt_loss(
                            m_s_all4[:, 0:1], u_s_all4[:, 0:1], mb, yb, ub,
                            bbox, (orig_h, orig_w), args.tau, args.lambda_kd, args.lambda_iou, args.roi_weight
                        )
                        l_bm, st_bm = compute_dereg_prompt_loss(
                            m_s_all4[:, 1:4], u_s_all4[:, 1:4], mb, yb, ub,
                            bbox, (orig_h, orig_w), args.tau, args.lambda_kd, args.lambda_iou, args.roi_weight
                        )
                        # Weight multimask slots 1..3 slightly higher (0.65) for COCO ViTDet Box AP recovery
                        l_box = 0.35 * l_b0 + 0.65 * l_bm
                        prompt_losses.append(l_box)
                        for k in ("seg", "kd", "iou"):
                            step_stats[k] += 0.35 * st_b0[k] + 0.65 * st_bm[k]
                        step_stats["n"] += 1

                    # Prompt B: Single Foreground Click (K=3 + 128x128 RoI!)
                    mp, yp, up = q["pt_target"]
                    pt_coords = q["pt_coords"]
                    pt_labels = q["pt_labels"]
                    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                        m_s_pt, u_s_pt = forward_student_prompts_unpadded(
                            student,
                            z_s_single,
                            (orig_h, orig_w),
                            in_hw_1024,
                            point_coords=torch.from_numpy(pt_coords[None, :, :]).cuda(),
                            point_labels=torch.from_numpy(pt_labels[None, :]).cuda(),
                            multimask_output=True,
                        )
                    l_pt, st_p = compute_dereg_prompt_loss(
                        m_s_pt, u_s_pt, mp, yp, up,
                        bbox, (orig_h, orig_w), args.tau, args.lambda_kd, args.lambda_iou, args.roi_weight
                    )
                    prompt_losses.append(l_pt)
                    for k in ("seg", "kd", "iou"):
                        step_stats[k] += st_p[k]
                    step_stats["n"] += 1

                    # Prompt C: Corrective 2-Click Refinement on Student Error Region
                    with torch.no_grad():
                        best_k = int(torch.argmax(u_s_pt[0]).item())
                        pred_orig = (
                            F.interpolate(m_s_pt[:, best_k : best_k + 1].float(), size=(orig_h, orig_w), mode="bilinear", align_corners=False)[0, 0] > 0.0
                        ).cpu().numpy()
                        clicker2 = InteractiveClicker(gt_mask)
                        clicker2.coords = list(pt_coords)
                        clicker2.labels = list(pt_labels)
                        c2_coords, c2_labels = clicker2.make_next_click(pred_orig)
                        m_t3_c2, u_t3_c2 = teacher_sam3.query_raw_lowres_for_img_idx(
                            bi, point_coords=c2_coords, point_labels=c2_labels, multimask_output=False
                        )
                        m_t1_c2, u_t1_c2 = forward_student_prompts_unpadded(
                            sam1_anchor,
                            z_t1_single,
                            (orig_h, orig_w),
                            in_hw_1024,
                            point_coords=torch.from_numpy(c2_coords[None, :, :]).cuda(),
                            point_labels=torch.from_numpy(c2_labels[None, :]).cuda(),
                            multimask_output=False,
                        )
                        mc2, yc2, uc2, sc2 = select_best_dual_teacher_target(
                            m_t3_c2.cuda(non_blocking=True).float(),
                            u_t3_c2.cuda(non_blocking=True).float(),
                            m_t1_c2.squeeze(0).float(),
                            u_t1_c2.squeeze(0).float(),
                            gt_256,
                        )
                        src_counts[sc2] += 1

                    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                        m_s_c2, u_s_c2 = forward_student_prompts_unpadded(
                            student,
                            z_s_single,
                            (orig_h, orig_w),
                            in_hw_1024,
                            point_coords=torch.from_numpy(c2_coords[None, :, :]).cuda(),
                            point_labels=torch.from_numpy(c2_labels[None, :]).cuda(),
                            multimask_output=False,
                        )
                    l_c2, st_c2 = compute_dereg_prompt_loss(
                        m_s_c2, u_s_c2, mc2, yc2, uc2,
                        bbox, (orig_h, orig_w), args.tau, args.lambda_kd, args.lambda_iou, args.roi_weight
                    )
                    prompt_losses.append(l_c2)
                    for k in ("seg", "kd", "iou"):
                        step_stats[k] += st_c2[k]
                    step_stats["n"] += 1

                    # Prompt D (Optional): Corrective 3-Click Refinement on 2-Click Error Region (Directly fixes 3-click regression!)
                    if args.enable_3click:
                        with torch.no_grad():
                            pred_c2_orig = (
                                F.interpolate(m_s_c2[:, 0:1].float(), size=(orig_h, orig_w), mode="bilinear", align_corners=False)[0, 0] > 0.0
                            ).cpu().numpy()
                            c3_coords, c3_labels = clicker2.make_next_click(pred_c2_orig)
                            m_t3_c3, u_t3_c3 = teacher_sam3.query_raw_lowres_for_img_idx(
                                bi, point_coords=c3_coords, point_labels=c3_labels, multimask_output=False
                            )
                            m_t1_c3, u_t1_c3 = forward_student_prompts_unpadded(
                                sam1_anchor,
                                z_t1_single,
                                (orig_h, orig_w),
                                in_hw_1024,
                                point_coords=torch.from_numpy(c3_coords[None, :, :]).cuda(),
                                point_labels=torch.from_numpy(c3_labels[None, :]).cuda(),
                                multimask_output=False,
                            )
                            mc3, yc3, uc3, sc3 = select_best_dual_teacher_target(
                                m_t3_c3.cuda(non_blocking=True).float(),
                                u_t3_c3.cuda(non_blocking=True).float(),
                                m_t1_c3.squeeze(0).float(),
                                u_t1_c3.squeeze(0).float(),
                                gt_256,
                            )
                            src_counts[sc3] += 1

                        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                            m_s_c3, u_s_c3 = forward_student_prompts_unpadded(
                                student,
                                z_s_single,
                                (orig_h, orig_w),
                                in_hw_1024,
                                point_coords=torch.from_numpy(c3_coords[None, :, :]).cuda(),
                                point_labels=torch.from_numpy(c3_labels[None, :]).cuda(),
                                multimask_output=False,
                            )
                        l_c3, st_c3 = compute_dereg_prompt_loss(
                            m_s_c3, u_s_c3, mc3, yc3, uc3,
                            bbox, (orig_h, orig_w), args.tau, args.lambda_kd, args.lambda_iou, args.roi_weight
                        )
                        prompt_losses.append(1.25 * l_c3)
                        for k in ("seg", "kd", "iou"):
                            step_stats[k] += st_c3[k]
                        step_stats["n"] += 1

            if not prompt_losses:
                continue

            loss_out = torch.stack(prompt_losses).mean()
            loss = loss_out + args.lambda_feat_reg * feat_reg_loss
            if not torch.isfinite(loss):
                print(f"[Warn] Non-finite loss at step {global_step}; skipping")
                optimizer.zero_grad(set_to_none=True)
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1

            n_p = max(1, step_stats["n"])
            lt = float(loss.item())
            ep_tot += lt
            ep_seg += step_stats["seg"] / n_p
            ep_kd += step_stats["kd"] / n_p
            ep_iou += step_stats["iou"] / n_p
            ep_feat += float(feat_reg_loss.item())
            ep_cnt += 1
            win_tot.append(lt)

            if global_step % 25 == 0:
                pbar.set_postfix(
                    loss=f"{sum(win_tot)/len(win_tot):.3f}",
                    s3=src_counts["sam3"],
                    s1=src_counts["sam1"],
                    gt=src_counts["gt_guard"],
                )

            if global_step % args.val_every_steps == 0:
                maybe_recal_and_validate(f"MidEpoch {epoch + 1}")

            if global_step % args.save_every_steps == 0:
                if global_step > args.encoder_freeze_steps:
                    recalibrate_encoder_bn_stats(
                        student.image_encoder,
                        train_manifest,
                        train_indices=bn_cal_indices,
                        target_img_size=img_sz,
                        num_images=min(256, len(bn_cal_indices)),
                        batch_size=32,
                        device="cuda",
                    )
                    student.train()
                    set_bn_eval(student.image_encoder)
                tmp_r = str(resume_pt) + ".tmp"
                torch.save(
                    {
                        "epoch": epoch,
                        "step_in_epoch": step_idx,
                        "global_step": global_step,
                        "best_val_score": best_val_score,
                        "state_dict": student.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "history": history,
                    },
                    tmp_r,
                )
                os.replace(tmp_r, resume_pt)

        val_ep = maybe_recal_and_validate(f"EndEpoch {epoch + 1}")
        ep_summary = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "loss_total": round(ep_tot / max(1, ep_cnt), 5),
            "loss_seg": round(ep_seg / max(1, ep_cnt), 5),
            "loss_kd": round(ep_kd / max(1, ep_cnt), 5),
            "loss_iou": round(ep_iou / max(1, ep_cnt), 5),
            "loss_feat_reg": round(ep_feat / max(1, ep_cnt), 5),
            "teacher_selection_counts": src_counts,
            "val": val_ep,
            "best_val_score": best_val_score,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        history.append(ep_summary)
        print(f"[Epoch {epoch + 1}/{args.epochs}] {ep_summary}")
        with open(out_dir / "dereg_kd_history.json", "w") as f:
            json.dump(history, f, indent=2)
        torch.save(student.state_dict(), out_dir / f"dereg_kd_epoch{epoch + 1}.pt")
        tmp_r = str(resume_pt) + ".tmp"
        torch.save(
            {
                "epoch": epoch + 1,
                "step_in_epoch": -1,
                "global_step": global_step,
                "best_val_score": best_val_score,
                "state_dict": student.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "history": history,
            },
            tmp_r,
        )
        os.replace(tmp_r, resume_pt)

    print(f"=== Stage 3 Dual-Teacher RoI Distillation Complete! Best Val Combined mIoU: {best_val_score:.2f}% ===")


if __name__ == "__main__":
    main()
