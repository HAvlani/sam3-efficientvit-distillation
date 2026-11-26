r"""End-to-End Mask Distillation (§2.3, Eq. 2): Fine-tune (f_\theta, p_\phi, d_\phi) on box & point prompts using SAM 3."""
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


def set_bn_eval(module: nn.Module) -> None:
    """Freeze BatchNorm running stats during small-batch multi-prompt fine-tuning while keeping affine weights trainable."""
    for m in module.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm)):
            m.eval()


def set_requires_grad(module: nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(flag)


def sigmoid_focal_loss(inputs: torch.Tensor, targets: torch.Tensor, alpha: float = 0.25, gamma: float = 2.0) -> torch.Tensor:
    """Per-mask mean Sigmoid Focal Loss for inputs/targets of shape (N, H, W)."""
    prob = torch.sigmoid(inputs)
    ce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    loss = ce * ((1.0 - p_t) ** gamma)
    if alpha >= 0:
        alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
        loss = alpha_t * loss
    return loss.flatten(1).mean(dim=1)


def dice_loss(inputs: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """Per-mask Dice Loss for inputs/targets of shape (N, H, W)."""
    prob = torch.sigmoid(inputs).flatten(1)
    tgt = targets.flatten(1)
    num = 2.0 * (prob * tgt).sum(dim=1) + smooth
    den = prob.sum(dim=1) + tgt.sum(dim=1) + smooth
    return 1.0 - (num / den)


def batch_mask_iou(pred_logits: torch.Tensor, target_bin: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute binary mask IoU in [0, 1] between (pred_logits > 0) and (target_bin > 0.5) for shape (..., H, W)."""
    p = (pred_logits > 0.0).flatten(-2).float()
    g = (target_bin > 0.5).flatten(-2).float()
    inter = (p * g).sum(dim=-1)
    union = (p + g - p * g).sum(dim=-1)
    return inter / (union + eps)


class MaskKDPromptDataset(Dataset):
    """Loads RGB image + up to `max_objects` ground-truth instance masks/boxes from the 50K manifest."""

    def __init__(self, manifest: list[dict[str, Any]], max_objects: int = 2, img_size: int = 512):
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
            random.shuffle(anns)
            for ann in anns:
                m = decode_coco_ann_mask(ann, h, w)
                if m is not None and int(np.count_nonzero(m)) >= 36:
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


def jitter_box(xyxy: np.ndarray, h: int, w: int, noise_scale: float = 0.06, max_px: float = 16.0) -> np.ndarray:
    if random.random() < 0.25:
        return xyxy.astype(np.float32)
    x0, y0, x1, y1 = xyxy
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    std_x = min(max_px, bw * noise_scale)
    std_y = min(max_px, bh * noise_scale)
    nx0 = float(np.clip(x0 + np.random.normal(0, std_x), 0, w - 2))
    ny0 = float(np.clip(y0 + np.random.normal(0, std_y), 0, h - 2))
    nx1 = float(np.clip(x1 + np.random.normal(0, std_x), nx0 + 1, w - 1))
    ny1 = float(np.clip(y1 + np.random.normal(0, std_y), ny0 + 1, h - 1))
    return np.array([nx0, ny0, nx1, ny1], dtype=np.float32)


def sample_random_fg_point(gt_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample either an interior distance-transform point (60%) or random foreground pixel (40%)."""
    if random.random() < 0.6:
        clicker = InteractiveClicker(gt_mask)
        return clicker.make_next_click(None)
    ys, xs = np.nonzero(gt_mask)
    k = random.randrange(len(xs))
    return np.array([[float(xs[k]), float(ys[k])]], dtype=np.float32), np.array([1], dtype=np.int32)


def compute_single_prompt_loss(
    m_s: torch.Tensor,       # (1, K, 256, 256)
    u_s: torch.Tensor,       # (1, K)
    m_t_all: torch.Tensor,   # (K_t, 256, 256) float32 on GPU
    u_t_all: torch.Tensor,   # (K_t,) float32 on GPU
    gt_256: torch.Tensor,    # (1, 256, 256) float32 binary GT mask
    tau: float,
    lambda_kd: float,
    lambda_iou: float,
    pure_sam3_argmax: bool = False,
) -> tuple[torch.Tensor | None, dict[str, float] | None]:
    """Compute Eq. (2) in FP32 for one prompt (either K=1 or K=3 min-loss)."""
    with torch.amp.autocast("cuda", enabled=False):
        m_t_all = m_t_all.float()
        u_t_all = u_t_all.float()
        if m_t_all.shape[-2:] != m_s.shape[-2:]:
            m_t_all = F.interpolate(
                m_t_all.unsqueeze(0), size=m_s.shape[-2:], mode="bilinear", align_corners=False
            ).squeeze(0)

        if m_t_all.shape[0] > 1:
            if pure_sam3_argmax:
                best_t = int(torch.argmax(u_t_all).item())
            else:
                ious_t_gt = batch_mask_iou(m_t_all, gt_256.expand_as(m_t_all))
                best_t = int(torch.argmax(ious_t_gt).item())
        else:
            best_t = 0

        m_t = m_t_all[best_t : best_t + 1]          # (1, 256, 256)
        y_hat_t = (m_t > 0.0).float()               # (1, 256, 256)
        if y_hat_t.sum() < 4.0:
            if pure_sam3_argmax:
                return None, None
            y_hat_t = gt_256.float()
            m_t = (gt_256.float() * 12.0) - 6.0

        k_s = m_s.shape[1]
        m_s_flat = m_s.squeeze(0).float()           # (K, 256, 256)
        u_s_flat = u_s.squeeze(0).float()           # (K,)
        tgt_rep = y_hat_t.expand(k_s, -1, -1)       # (K, 256, 256)

        l_foc = sigmoid_focal_loss(m_s_flat, tgt_rep)
        l_dic = dice_loss(m_s_flat, tgt_rep)
        l_seg_all = 20.0 * l_foc + l_dic            # (K,)

        if k_s > 1:
            best_s = int(torch.argmin(l_seg_all).item())
        else:
            best_s = 0

        l_seg = l_seg_all[best_s]

        if lambda_kd > 0.0:
            soft_tgt = torch.sigmoid(m_t.squeeze(0) / tau)
            l_bce = F.binary_cross_entropy_with_logits(m_s_flat[best_s] / tau, soft_tgt) * (tau * tau)
        else:
            l_bce = torch.zeros_like(l_seg)

        with torch.no_grad():
            iou_tgt = batch_mask_iou(m_s_flat, tgt_rep).clone()
            iou_tgt[best_s] = 0.5 * iou_tgt[best_s] + 0.5 * u_t_all[best_t].clamp(0.0, 1.0)
        l_iou = F.mse_loss(u_s_flat, iou_tgt)

        total = l_seg + lambda_kd * l_bce + lambda_iou * l_iou
        return total, {
            "seg": float(l_seg.item()),
            "kd": float(l_bce.item()),
            "iou": float(l_iou.item()),
        }


def build_heldout_val_items(val_manifest: list[dict[str, Any]], max_hq: int = 30, max_coco: int = 30) -> list[dict[str, Any]]:
    """Build deterministic held-out validation items from manifest[-1000:] for fast FP16 eval() verification."""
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
        gt = None
        if src == "hqseg":
            m = readers[zp].read_mask(rec["mask_member"])
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            if np.any(m):
                gt = m
        else:
            for ann in rec.get("anns", []):
                m = decode_coco_ann_mask(ann, h, w)
                if m is not None and int(np.count_nonzero(m)) >= 100:
                    gt = m
                    break
        if gt is None:
            continue
        bbox = mask_to_bbox_xyxy(gt)
        if bbox is None:
            continue
        entry = {"source": src, "rgb": rgb, "gt": gt, "bbox": bbox}
        if src == "hqseg":
            hq_items.append(entry)
        else:
            coco_items.append(entry)
        if len(hq_items) >= max_hq and len(coco_items) >= max_coco:
            break
    return hq_items + coco_items


@torch.no_grad()
def validate_heldout_fp16(student: nn.Module, val_items: list[dict[str, Any]]) -> dict[str, float]:
    """
    Evaluate `student` in exact eval_suite.py FP16 mode via EfficientViTSamPredictor,
    verifying zero FP16 NaNs and measuring real Box, 1-Click, and 3-Click mIoU.
    """
    from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor

    was_training = student.training
    student.eval()
    predictor = EfficientViTSamPredictor(student)

    hq_box, hq_1c, coco_box, coco_1c, coco_3c, u_vals = [], [], [], [], [], []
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
                point_coords=None,
                point_labels=None,
                box=bbox,
                multimask_output=(not is_hq),
            )
            if np.isnan(ious_b).any():
                fp16_nans += 1
                continue
            best_b = int(np.argmax(ious_b))
            u_vals.append(float(ious_b[best_b]))
            biou = compute_iou(masks_b[best_b], gt)

            clicker = InteractiveClicker(gt)
            pm = None
            c1_iou, c3_iou = 0.0, 0.0
            for k in range(1, 4):
                coords, labels = clicker.make_next_click(pm)
                ms_p, us_p, _ = predictor.predict(
                    point_coords=coords,
                    point_labels=labels,
                    box=None,
                    multimask_output=(k == 1),
                )
                pm = ms_p[int(np.argmax(us_p))]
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

    if was_training:
        student.train()
        set_bn_eval(student.image_encoder)

    def _m(xs: list[float]) -> float:
        return round(float(np.mean(xs)), 2) if xs else 0.0

    hq_b_m = _m(hq_box)
    hq_1_m = _m(hq_1c)
    co_b_m = _m(coco_box)
    co_1_m = _m(coco_1c)
    co_3_m = _m(coco_3c)
    comb = round(0.25 * (hq_b_m + hq_1_m + co_b_m + co_1_m), 2)
    return {
        "val_combined": comb,
        "hq_box_mIoU": hq_b_m,
        "hq_1click_mIoU": hq_1_m,
        "coco_box_mIoU": co_b_m,
        "coco_1click_mIoU": co_1_m,
        "coco_3click_mIoU": co_3_m,
        "mean_pred_u": round(float(np.mean(u_vals)), 4) if u_vals else 0.0,
        "fp16_nans": fp16_nans,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-End Mask Distillation (§2.3, Eq. 2)")
    parser.add_argument("--model_name", type=str, default="efficientvit-sam-l0")
    parser.add_argument("--init_ckpt", type=str, required=True, help="Feature-distilled student checkpoint")
    parser.add_argument("--sam3_ckpt", type=str, required=True, help="SAM 3 teacher checkpoint")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--train_offset", type=int, default=0)
    parser.add_argument("--max_train_images", type=int, default=36000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr_decoder", type=float, default=1.5e-4)
    parser.add_argument("--lr_backbone_mult", type=float, default=0.1, help="Smaller LR on f_theta per §2.3")
    parser.add_argument("--encoder_freeze_steps", type=int, default=1500, help="Warmup steps to align decoder before unfreezing f_theta")
    parser.add_argument("--lambda_feat_reg", type=float, default=1.0, help="Online L_feat anchor weight once f_theta is unfrozen")
    parser.add_argument("--tau", type=float, default=2.0)
    parser.add_argument("--lambda_kd", type=float, default=2.0)
    parser.add_argument("--lambda_iou", type=float, default=1.0)
    parser.add_argument("--save_every_steps", type=int, default=500)
    parser.add_argument("--val_every_steps", type=int, default=2500)
    parser.add_argument("--freeze_backbone_only", action="store_true")
    parser.add_argument("--pure_sam3_argmax", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    ensure_repo_paths(args.repos_dir)
    from efficientvit.sam_model_zoo import create_efficientvit_sam_model

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.manifest, "r") as f:
        full_manifest = json.load(f)
    avail_train = full_manifest[:-1000]
    train_manifest = avail_train[args.train_offset : args.train_offset + args.max_train_images]
    val_manifest = full_manifest[-1000:]
    print(f"Loaded {len(train_manifest)} training images for Mask Distillation")
    val_items = build_heldout_val_items(val_manifest, max_hq=30, max_coco=30)
    print(f"Prepared {len(val_items)} held-out FP16 validation instances (HQSeg + COCO)")

    student = create_efficientvit_sam_model(args.model_name, pretrained=False)
    sd = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    student.load_state_dict(sd, strict=True)
    student = student.cuda()
    set_requires_grad(student, True)

    teacher = SAM3TeacherWrapper(args.sam3_ckpt, repos_dir=args.repos_dir, device="cuda", use_bf16=True)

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
    warmup_steps = min(300, max(10, total_steps // 20))

    def lr_lambda_dec(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    def lr_lambda_enc(step: int) -> float:
        if step < args.encoder_freeze_steps:
            return 0.0
        ramp = 250
        if step < args.encoder_freeze_steps + ramp:
            w = float(step - args.encoder_freeze_steps + 1) / float(ramp)
            return w * lr_lambda_dec(step)
        return lr_lambda_dec(step)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [lr_lambda_dec, lr_lambda_enc])

    start_epoch = 0
    start_step_in_epoch = 0
    global_step = 0
    best_val_score = -1.0
    history: list[dict[str, Any]] = []
    resume_pt = out_dir / "mask_kd_resume.pt"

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
        print(
            f"Resumed Mask KD at epoch {start_epoch}, step_in_epoch {start_step_in_epoch}, "
            f"global_step {global_step}, best_val_score {best_val_score:.2f}"
        )
        if start_epoch >= args.epochs and (out_dir / "mask_kd_best.pt").exists():
            print("Mask KD already completed all epochs; skipping.")
            return
    else:
        init_val = validate_heldout_fp16(student, val_items)
        print(f"[Init Validation FP16] {init_val}")
        if args.encoder_freeze_steps == 0:
            best_val_score = float(init_val["val_combined"])
            torch.save(student.state_dict(), out_dir / "mask_kd_best.pt")

    img_sz = student.image_size[1]
    ds = MaskKDPromptDataset(train_manifest, max_objects=2, img_size=img_sz)
    bn_cal_indices = list(range(min(512, len(train_manifest))))

    def maybe_recal_and_validate(tag_label: str) -> dict[str, float]:
        nonlocal best_val_score
        if (not args.freeze_backbone_only) and global_step > args.encoder_freeze_steps:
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
        assert val_res["fp16_nans"] == 0, f"Detected FP16 NaNs during validation: {val_res}"
        if val_res["val_combined"] >= best_val_score:
            best_val_score = val_res["val_combined"]
            tmp_b = str(out_dir / "mask_kd_best.pt") + ".tmp"
            torch.save(student.state_dict(), tmp_b)
            os.replace(tmp_b, out_dir / "mask_kd_best.pt")
        # Restore training state
        student.train()
        set_bn_eval(student.image_encoder)
        return val_res

    for epoch in range(start_epoch, args.epochs):
        g = torch.Generator()
        g.manual_seed(2026 + epoch)
        perm = torch.randperm(len(ds), generator=g).tolist()
        if epoch == start_epoch and start_step_in_epoch > 0:
            skip_items = start_step_in_epoch * args.batch_size
            perm = perm[skip_items:]
        else:
            start_step_in_epoch = 0

        sub_ds = torch.utils.data.Subset(ds, perm)
        loader = DataLoader(
            sub_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4,
            collate_fn=collate_keep_list,
        )

        student.train()
        set_bn_eval(student.image_encoder)

        ep_tot, ep_seg, ep_kd, ep_iou, ep_feat, ep_cnt = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        win_tot: deque[float] = deque(maxlen=50)
        win_seg: deque[float] = deque(maxlen=50)
        win_kd: deque[float] = deque(maxlen=50)
        win_iou: deque[float] = deque(maxlen=50)
        t0 = time.time()

        pbar = tqdm(
            enumerate(loader, start=start_step_in_epoch),
            total=steps_per_epoch,
            initial=start_step_in_epoch,
            desc=f"MaskKD Epoch {epoch + 1}/{args.epochs}",
        )
        for step_idx, batch in pbar:
            if not batch:
                continue

            enc_frozen = global_step < args.encoder_freeze_steps
            if args.freeze_backbone_only:
                set_requires_grad(student.image_encoder.backbone, False)
                student.image_encoder.backbone.eval()
                for mod in (student.image_encoder.neck, student.image_encoder.norm):
                    set_requires_grad(mod, not enc_frozen)
                    if enc_frozen:
                        mod.eval()
                    else:
                        mod.train()
                set_bn_eval(student.image_encoder)
            else:
                set_requires_grad(student.image_encoder, not enc_frozen)
                if enc_frozen:
                    student.image_encoder.eval()
                else:
                    set_bn_eval(student.image_encoder)

            # 1. Batch-encode teacher images + pre-query Prompt A (box) & Prompt B (1-click) OUTSIDE student autocast!
            pil_imgs = [Image.fromarray(item["rgb"]) for item in batch]
            t_feats = teacher.set_image_batch(pil_imgs)
            z_t_batch = t_feats["image_embed"]  # float32 (B, 256, 72, 72) on GPU

            pre_queries: list[list[dict[str, Any]]] = []
            for bi, item in enumerate(batch):
                orig_h, orig_w = item["orig_hw"]
                item_qs = []
                for gt_mask in item["gt_masks"]:
                    gt_256_np = cv2.resize(gt_mask.astype(np.float32), (256, 256), interpolation=cv2.INTER_NEAREST)
                    bbox = mask_to_bbox_xyxy(gt_mask)
                    jbox = jitter_box(bbox, orig_h, orig_w) if bbox is not None else None
                    m_t_box, u_t_box = (
                        teacher.query_raw_lowres_for_img_idx(bi, box=jbox, multimask_output=False)
                        if jbox is not None
                        else (None, None)
                    )
                    pt_coords, pt_labels = sample_random_fg_point(gt_mask)
                    m_t_pt, u_t_pt = teacher.query_raw_lowres_for_img_idx(
                        bi, point_coords=pt_coords, point_labels=pt_labels, multimask_output=True
                    )
                    item_qs.append(
                        {
                            "gt_mask": gt_mask,
                            "gt_256": torch.from_numpy(gt_256_np).unsqueeze(0).cuda(non_blocking=True),
                            "jbox": jbox,
                            "m_t_box": m_t_box.cuda(non_blocking=True).float() if m_t_box is not None else None,
                            "u_t_box": u_t_box.cuda(non_blocking=True).float() if u_t_box is not None else None,
                            "pt_coords": pt_coords,
                            "pt_labels": pt_labels,
                            "m_t_pt": m_t_pt.cuda(non_blocking=True).float(),
                            "u_t_pt": u_t_pt.cuda(non_blocking=True).float(),
                        }
                    )
                pre_queries.append(item_qs)

            # 2. Student forward pass with cache_enabled=False (never caches stale BF16 parameter copies!)
            s_imgs = torch.stack([item["student_tensor"] for item in batch], dim=0).cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if enc_frozen:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    z_s_batch = student.image_encoder(s_imgs)
                z_s_batch = z_s_batch.detach()
                feat_reg_loss = torch.zeros((), device="cuda", dtype=torch.float32)
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    z_s_batch = student.image_encoder(s_imgs)
                # Compute exact online Stage-1 feature preservation anchor in FP32
                if args.lambda_feat_reg > 0.0:
                    ln_s = channel_layer_norm_2d(z_s_batch.float())
                    f_losses = []
                    for bi, item in enumerate(batch):
                        fh, fw = item["feat_hw_64"]
                        zt_r = F.interpolate(z_t_batch[bi : bi + 1], size=(fh, fw), mode="bilinear", align_corners=False)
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

                    # Prompt A: Jittered Bounding Box -> supervise BOTH slot 0 (HQSeg) and slots 1..3 (COCO) in 1 call!
                    if q["jbox"] is not None:
                        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                            m_s_all4, u_s_all4 = forward_student_prompts_unpadded(
                                student,
                                z_s_single,
                                (orig_h, orig_w),
                                in_hw_1024,
                                boxes=torch.from_numpy(q["jbox"][None, :]).cuda(),
                                return_all_slots=True,
                            )
                        l_b0, st_b0 = compute_single_prompt_loss(
                            m_s_all4[:, 0:1], u_s_all4[:, 0:1], q["m_t_box"], q["u_t_box"],
                            gt_256, args.tau, args.lambda_kd, args.lambda_iou, pure_sam3_argmax=args.pure_sam3_argmax
                        )
                        l_bm, st_bm = compute_single_prompt_loss(
                            m_s_all4[:, 1:4], u_s_all4[:, 1:4], q["m_t_box"], q["u_t_box"],
                            gt_256, args.tau, args.lambda_kd, args.lambda_iou, pure_sam3_argmax=args.pure_sam3_argmax
                        )
                        if l_b0 is not None and l_bm is not None:
                            l_box = 0.5 * (l_b0 + l_bm)
                            prompt_losses.append(l_box)
                            for k in ("seg", "kd", "iou"):
                                step_stats[k] += 0.5 * (st_b0[k] + st_bm[k])
                            step_stats["n"] += 1

                    # Prompt B: Single Foreground Click (K=3)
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
                    l_pt, st_p = compute_single_prompt_loss(
                        m_s_pt, u_s_pt, q["m_t_pt"], q["u_t_pt"],
                        gt_256, args.tau, args.lambda_kd, args.lambda_iou, pure_sam3_argmax=args.pure_sam3_argmax
                    )
                    if l_pt is not None:
                        prompt_losses.append(l_pt)
                        for k in ("seg", "kd", "iou"):
                            step_stats[k] += st_p[k]
                        step_stats["n"] += 1

                    # Prompt C (65% prob): Corrective 2nd Click (and 50% 3rd Click) — teacher queried OUTSIDE autocast!
                    if random.random() < 0.65:
                        with torch.no_grad():
                            best_s_idx = int(torch.argmax(u_s_pt[0].float()).item())
                            s_pred_orig = (
                                F.interpolate(
                                    m_s_pt[:, best_s_idx : best_s_idx + 1].detach().float(),
                                    size=(orig_h, orig_w),
                                    mode="bilinear",
                                    align_corners=False,
                                )[0, 0]
                                .cpu()
                                .numpy()
                                > 0.0
                            )
                            clicker = InteractiveClicker(gt_mask)
                            clicker.coords = [(float(pt_coords[0, 0]), float(pt_coords[0, 1]))]
                            clicker.labels = [int(pt_labels[0])]
                            c2_coords, c2_labels = clicker.make_next_click(s_pred_orig)
                        m_t_c2, u_t_c2 = teacher.query_raw_lowres_for_img_idx(
                            bi, point_coords=c2_coords, point_labels=c2_labels, multimask_output=False
                        )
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
                        l_c2, st_c2 = compute_single_prompt_loss(
                            m_s_c2, u_s_c2, m_t_c2.cuda(non_blocking=True).float(), u_t_c2.cuda(non_blocking=True).float(),
                            gt_256, args.tau, args.lambda_kd, args.lambda_iou, pure_sam3_argmax=args.pure_sam3_argmax
                        )
                        if l_c2 is not None:
                            prompt_losses.append(l_c2)
                            for k in ("seg", "kd", "iou"):
                                step_stats[k] += st_c2[k]
                            step_stats["n"] += 1

                        if random.random() < 0.5:
                            with torch.no_grad():
                                s_pred_c2 = (
                                    F.interpolate(
                                        m_s_c2.detach().float(),
                                        size=(orig_h, orig_w),
                                        mode="bilinear",
                                        align_corners=False,
                                    )[0, 0]
                                    .cpu()
                                    .numpy()
                                    > 0.0
                                )
                                c3_coords, c3_labels = clicker.make_next_click(s_pred_c2)
                            m_t_c3, u_t_c3 = teacher.query_raw_lowres_for_img_idx(
                                bi, point_coords=c3_coords, point_labels=c3_labels, multimask_output=False
                            )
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
                            l_c3, st_c3 = compute_single_prompt_loss(
                                m_s_c3, u_s_c3, m_t_c3.cuda(non_blocking=True).float(), u_t_c3.cuda(non_blocking=True).float(),
                                gt_256, args.tau, args.lambda_kd, args.lambda_iou, pure_sam3_argmax=args.pure_sam3_argmax
                            )
                            if l_c3 is not None:
                                prompt_losses.append(l_c3)
                                for k in ("seg", "kd", "iou"):
                                    step_stats[k] += st_c3[k]
                                step_stats["n"] += 1

            if not prompt_losses:
                continue
            out_loss = torch.stack(prompt_losses).mean()
            batch_loss = out_loss + args.lambda_feat_reg * feat_reg_loss

            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1

            n_p = max(1, step_stats["n"])
            s_tot = float(batch_loss.item())
            s_seg = step_stats["seg"] / n_p
            s_kd = step_stats["kd"] / n_p
            s_iou = step_stats["iou"] / n_p
            s_feat = float(feat_reg_loss.item())

            ep_tot += s_tot
            ep_seg += s_seg
            ep_kd += s_kd
            ep_iou += s_iou
            ep_feat += s_feat
            ep_cnt += 1

            win_tot.append(s_tot)
            win_seg.append(s_seg)
            win_kd.append(s_kd)
            win_iou.append(s_iou)

            if ep_cnt % 20 == 0:
                pbar.set_postfix(
                    loss=f"{sum(win_tot)/len(win_tot):.3f}",
                    seg=f"{sum(win_seg)/len(win_seg):.3f}",
                    kd=f"{sum(win_kd)/len(win_kd):.3f}",
                    iou=f"{sum(win_iou)/len(win_iou):.3f}",
                    lr=f"{optimizer.param_groups[0]["lr"]:.1e}",
                )

            if (step_idx + 1 < steps_per_epoch) and (global_step == args.encoder_freeze_steps or (args.val_every_steps > 0 and global_step % args.val_every_steps == 0)):
                maybe_recal_and_validate(f"MidEpoch {epoch + 1}")

            if global_step % args.save_every_steps == 0:
                if (not args.freeze_backbone_only) and global_step > args.encoder_freeze_steps:
                    recalibrate_encoder_bn_stats(
                        student.image_encoder,
                        train_manifest,
                        train_indices=bn_cal_indices,
                        target_img_size=img_sz,
                        num_images=256,
                        batch_size=32,
                        device="cuda",
                    )
                    student.train()
                    set_bn_eval(student.image_encoder)
                tmp_l = str(out_dir / "mask_kd_last.pt") + ".tmp"
                torch.save(student.state_dict(), tmp_l)
                os.replace(tmp_l, out_dir / "mask_kd_last.pt")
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
            "val": val_ep,
            "best_val_score": best_val_score,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        history.append(ep_summary)
        print(f"[Epoch {epoch + 1}/{args.epochs}] {ep_summary}")
        with open(out_dir / "mask_kd_history.json", "w") as f:
            json.dump(history, f, indent=2)

        torch.save(student.state_dict(), out_dir / f"mask_kd_epoch{epoch + 1}.pt")
        torch.save(student.state_dict(), out_dir / "mask_kd_last.pt")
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

    print(f"=== Mask Distillation Complete! Best Val Combined mIoU: {best_val_score:.2f}% ===")


if __name__ == "__main__":
    main()
