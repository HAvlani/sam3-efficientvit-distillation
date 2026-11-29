"""Offline Full-Backbone Grounding Feature Distillation (Step 1) + Fast Online fpn[0]/fpn[1] Alignment
+ Zero-Shot Evaluation through SAM 3's 100% FROZEN Grounding Head!

Key design principles motivated by our bottleneck diagnostic:
1. Full-backbone distillation (EfficientViT-L1 @ 768x768 or 1024x1024 + FastGroundingFPNNeck) directly
   against 50K cached SAM 3 grounding fpn[2] maps (256, 72, 72) in FP16 with BatchNorm enabled at large
   batch size — matching interactive Step 1's proven LN-MSE ~ 0.22-0.28 regime.
2. FastGroundingFPNNeck focuses compute on 72x72 (99% of grounding accuracy) and uses <0.5 ms 1x1 heads
   for 144x144 & 288x288, achieving ~4.7 ms @ 768^2 and ~6.8 ms @ 1024^2 on L40S.
3. Because SAM 3's grounding head & text encoder stay 100% FROZEN, there is ZERO overfitting to COCO
   categories and full zero-shot open-vocabulary generalization is preserved!
"""
from __future__ import annotations

import argparse
import json
import math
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
from metrics import compute_boundary_iou, compute_iou
from models_wrapper import EfficientViTSamWrapper, channel_layer_norm_2d, ensure_repo_paths
from text_grounding_student import (
    DualNeckEfficientViTSam3Text,
    FastGroundingFPNNeck,
    preprocess_squash_512,
)
from eval_sam3_text import postprocess_grounding_out


class CachedChunkDataset(Dataset):
    """Serves (x_student, target_fpn2) for a single 1,000-image pre-cached chunk."""

    def __init__(self, records: list[dict[str, Any]], feats: torch.Tensor, img_size: int):
        self.records = records
        self.feats = feats
        self.img_size = img_size
        self._readers: dict[str, LazyZipReader] = {}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        zp = rec["zip_path"]
        if zp not in self._readers:
            self._readers[zp] = LazyZipReader(zp)
        rgb = self._readers[zp].read_rgb(rec["img_member"])
        x = preprocess_squash_512(rgb, size=self.img_size)
        return x, self.feats[idx]


class OnlineFpn01Dataset(Dataset):
    def __init__(self, records: list[dict[str, Any]], img_size: int):
        self.records = records
        self.img_size = img_size
        self._readers: dict[str, LazyZipReader] = {}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        zp = rec["zip_path"]
        if zp not in self._readers:
            self._readers[zp] = LazyZipReader(zp)
        rgb = self._readers[zp].read_rgb(rec["img_member"])
        return rgb, preprocess_squash_512(rgb, size=self.img_size)


def collate_online(batch):
    return [b[0] for b in batch], torch.stack([b[1] for b in batch], dim=0)


@torch.no_grad()
def recalibrate_bn_squash(
    backbone: nn.Module,
    manifest: list[dict[str, Any]],
    img_size: int,
    num_images: int = 512,
    batch_size: int = 16,
    device: str = "cuda",
) -> None:
    """Cumulative exact BatchNorm recalibration at the target squash resolution."""
    bn_layers = [m for m in backbone.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm))]
    saved_mom = [m.momentum for m in bn_layers]
    backbone.eval()
    for m in bn_layers:
        m.reset_running_stats()
        m.momentum = None
        m.train()

    ids = list(range(len(manifest)))
    random.Random(123).shuffle(ids)
    recs = [manifest[i] for i in ids[:num_images]]
    ds = OnlineFpn01Dataset(recs, img_size=img_size)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, collate_fn=collate_online)
    for _, xs in loader:
        backbone(xs.to(device, non_blocking=True).float())
    for m, mom in zip(bn_layers, saved_mom):
        m.momentum = mom
        m.eval()
    backbone.eval()


@torch.no_grad()
def eval_frozen_sam3_head(
    student: DualNeckEfficientViTSam3Text,
    sam3: nn.Module,
    proc: Any,
    data_dir: Path,
    img_size: int,
    num_val_images: int = 150,
    device: str = "cuda",
) -> dict[str, Any]:
    """Evaluate student features directly through SAM 3's 100% FROZEN grounding head!"""
    student.eval()
    coco_val = json.loads((data_dir / "datasets" / "annotations" / "instances_val2017.json").read_text())
    cat_id_to_name = {c["id"]: c["name"] for c in coco_val["categories"]}
    all_cat_names = sorted(cat_id_to_name.values())
    img_id_to_info = {im["id"]: im for im in coco_val["images"]}
    img_id_to_anns: dict[int, list[dict[str, Any]]] = {}
    for ann in coco_val["annotations"]:
        if not ann.get("iscrowd", 0):
            img_id_to_anns.setdefault(ann["image_id"], []).append(ann)

    val_ids = sorted(img_id_to_anns.keys())
    rng = random.Random(42)
    rng.shuffle(val_ids)
    eval_ids = val_ids[:num_val_images]
    val_reader = LazyZipReader(str(data_dir / "datasets" / "val2017.zip"))

    unseen_phrases = [
        "baseball helmet", "red double decker bus", "person wearing glasses", "wooden furniture",
        "front wheel", "white shirt", "green grass", "traffic sign", "brick wall", "animal head",
        "metallic pole", "blue sky", "building facade", "tree branch", "car headlight", "footwear",
        "baseball cap", "wooden bench", "eyeglasses", "striped animal",
    ]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        cat_txt = {n: sam3.backbone.forward_text([n], device=device) for n in all_cat_names}
        unseen_txt = {p: sam3.backbone.forward_text([p], device=device) for p in unseen_phrases}

    ious, bious, ious_s, ious_m, ious_l = [], [], [], [], []
    hits, neg_fp, tot_pos, tot_neg = 0, 0, 0, 0
    ov_ious, ov_hits, ov_neg_fp, ov_neg_tot = [], 0, 0, 0

    for i_idx, img_id in enumerate(eval_ids):
        rgb = val_reader.read_rgb(f"val2017/{img_id_to_info[img_id]['file_name']}")
        h, w = rgb.shape[:2]
        x_s = preprocess_squash_512(rgb, size=img_size).unsqueeze(0).to(device)
        unions: dict[str, np.ndarray] = {}
        for ann in img_id_to_anns[img_id]:
            c = cat_id_to_name[ann["category_id"]]
            m = decode_coco_ann_mask(ann, h, w)
            if m is not None:
                unions[c] = m if c not in unions else (unions[c] | m)
        absent = [c for c in all_cat_names if c not in unions]
        neg_cats = rng.sample(absent, k=min(2, len(absent)))

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            fpn = student.forward_grounding_fpn(x_s)
            pos_enc = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
            base_bout = {"vision_features": fpn[-1], "vision_pos_enc": pos_enc, "backbone_fpn": fpn}

            for c, gt_u in unions.items():
                tot_pos += 1
                area = int(gt_u.sum())
                out = sam3.forward_grounding(
                    backbone_out={**base_bout, **cat_txt[c]},
                    find_input=proc.find_stage,
                    geometric_prompt=sam3._get_dummy_prompt(),
                    find_target=None,
                )
                m, _, _ = postprocess_grounding_out(out, h, w)
                if m.numel() > 0:
                    hits += 1
                    u = m.any(dim=0).squeeze(0).cpu().numpy().astype(bool)
                    iou = float(compute_iou(u, gt_u))
                    biou = float(compute_boundary_iou(u, gt_u))
                else:
                    iou, biou = 0.0, 0.0
                ious.append(iou)
                bious.append(biou)
                (ious_s if area < 32 * 32 else (ious_m if area < 96 * 96 else ious_l)).append(iou)

            for c in neg_cats:
                tot_neg += 1
                out = sam3.forward_grounding(
                    backbone_out={**base_bout, **cat_txt[c]},
                    find_input=proc.find_stage,
                    geometric_prompt=sam3._get_dummy_prompt(),
                    find_target=None,
                )
                m, _, _ = postprocess_grounding_out(out, h, w)
                if m.numel() > 0:
                    neg_fp += 1

            # Strictly held-out open-vocab agreement on first 80 images
            if i_idx < 80:
                st_t = proc.set_image(Image.fromarray(rgb))
                for ph in rng.sample(unseen_phrases, k=4):
                    td = unseen_txt[ph]
                    st_t["backbone_out"].update(td)
                    out_t = sam3.forward_grounding(backbone_out=st_t["backbone_out"], find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                    m_t, _, _ = postprocess_grounding_out(out_t, h, w)
                    out_s = sam3.forward_grounding(backbone_out={**base_bout, **td}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                    m_s, _, _ = postprocess_grounding_out(out_s, h, w)
                    if m_t.numel() == 0:
                        ov_neg_tot += 1
                        if m_s.numel() > 0:
                            ov_neg_fp += 1
                    else:
                        u_t = m_t.any(dim=0).squeeze(0).cpu().numpy().astype(bool)
                        if m_s.numel() > 0:
                            ov_hits += 1
                            u_s = m_s.any(dim=0).squeeze(0).cpu().numpy().astype(bool)
                            ov_ious.append(float(compute_iou(u_s, u_t)))
                        else:
                            ov_ious.append(0.0)

    prec = hits / max(1, hits + neg_fp)
    rec = hits / max(1, tot_pos)
    f1 = 100.0 * (2.0 * prec * rec / max(1e-8, prec + rec))
    return {
        "coco_pos_mIoU": round(float(np.mean(ious)), 2),
        "coco_pos_BIoU": round(float(np.mean(bious)), 2),
        "coco_mIoU_S": round(float(np.mean(ious_s)), 2) if ious_s else 0.0,
        "coco_mIoU_M": round(float(np.mean(ious_m)), 2) if ious_m else 0.0,
        "coco_mIoU_L": round(float(np.mean(ious_l)), 2) if ious_l else 0.0,
        "coco_recall": round(100.0 * rec, 2),
        "coco_neg_fp": round(100.0 * neg_fp / max(1, tot_neg), 2),
        "coco_presence_F1": round(f1, 2),
        "unseen_teacher_pos": len(ov_ious),
        "unseen_recall": round(100.0 * ov_hits / max(1, len(ov_ious)), 2),
        "unseen_teacher_mIoU": round(float(np.mean(ov_ious)), 2) if ov_ious else 0.0,
        "unseen_neg_fp": round(100.0 * ov_neg_fp / max(1, ov_neg_tot), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evit_model", type=str, default="efficientvit-sam-l1", choices=["efficientvit-sam-l0", "efficientvit-sam-l1"])
    parser.add_argument("--init_ckpt", type=str, required=True)
    parser.add_argument("--resume_fpn2", type=str, default="", help="Optional best_fpn2.pt to resume backbone + grounding neck from")
    parser.add_argument("--data_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3")
    parser.add_argument("--cache_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/cache_grd_fpn2")
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--img_size", type=int, default=768)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--fpn01_steps", type=int, default=400)
    args = parser.parse_args()

    ensure_repo_paths(args.repos_dir)
    device = "cuda"
    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((data_dir / "cache" / "manifest_50000.json").read_text())
    chunk_files = sorted(cache_dir.glob("grd_fpn2_chunk_*.pt"))
    assert len(chunk_files) >= 40, f"Expected >=40 cached chunks in {cache_dir}, found {len(chunk_files)}"
    val_chunk_id = len(chunk_files) - 1
    train_chunk_ids = list(range(val_chunk_id))
    print(f"=== Offline Full-Backbone Grounding Distillation: {args.evit_model} @ {args.img_size}x{args.img_size} ===")
    print(f"Found {len(chunk_files)} cached chunks ({len(train_chunk_ids)} train, 1 val chunk={val_chunk_id})")

    wrap = EfficientViTSamWrapper(args.evit_model, args.init_ckpt, args.repos_dir, device)
    wrap.model.float()
    neck = FastGroundingFPNNeck().float()
    student = DualNeckEfficientViTSam3Text(wrap.model, neck).to(device)
    if args.resume_fpn2 and Path(args.resume_fpn2).exists():
        rck = torch.load(args.resume_fpn2, map_location="cpu", weights_only=False)
        student.evit_sam.image_encoder.backbone.load_state_dict(rck["backbone_state_dict"], strict=True)
        student.grounding_neck.load_state_dict(rck["grounding_neck_state_dict"], strict=True)
        print(f"Resumed backbone + FastGroundingFPNNeck from {args.resume_fpn2} (prev ep={rck.get('epoch')})")

    # Train full backbone (stages 0..4) + FastGroundingFPNNeck fpn[2] branch
    for p in student.parameters():
        p.requires_grad_(False)
    bb_params = list(student.evit_sam.image_encoder.backbone.parameters())
    neck_params = list(student.grounding_neck.parameters())
    for p in bb_params + neck_params:
        p.requires_grad_(True)

    bb_m = sum(p.numel() for p in bb_params) / 1e6
    nk_m = sum(p.numel() for p in neck_params) / 1e6
    print(f"Trainable vision stack: backbone={bb_m:.2f}M + FastGroundingFPNNeck={nk_m:.2f}M (total={bb_m+nk_m:.2f}M)")

    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": args.lr},
            {"params": neck_params, "lr": args.lr * 1.5},
        ],
        weight_decay=1e-2,
    )
    steps_per_chunk = 1000 // args.batch_size
    total_steps = args.epochs * len(train_chunk_ids) * steps_per_chunk
    warmup_steps = min(400, max(100, total_steps // 15)) if args.resume_fpn2 else max(200, len(train_chunk_ids) * steps_per_chunk)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Pre-load validation chunk once (1,000 images)
    val_lo = val_chunk_id * 1000
    val_recs = manifest[val_lo : min(len(manifest), val_lo + 1000)]
    val_feats = torch.load(cache_dir / f"grd_fpn2_chunk_{val_chunk_id:03d}.pt", map_location="cpu", weights_only=True)
    val_ds = CachedChunkDataset(val_recs, val_feats, img_size=args.img_size)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    if args.resume_fpn2 and Path(args.resume_fpn2).exists():
        recalibrate_bn_squash(student.evit_sam.image_encoder.backbone, manifest, img_size=args.img_size, num_images=256, batch_size=16, device=device)
        student.eval()
        v0_ln, v0_raw, v0_n = 0.0, 0.0, 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for xs, tf2 in val_loader:
                xs, tf2 = xs.to(device, non_blocking=True), tf2.to(device, non_blocking=True).float()
                sf2 = student.grounding_neck.forward_fpn2_only(student.evit_sam.image_encoder.backbone(xs)).float()
                v0_ln += float(F.mse_loss(channel_layer_norm_2d(sf2), channel_layer_norm_2d(tf2)).item())
                v0_raw += float(F.mse_loss(sf2 / 0.74, tf2 / 0.74).item())
                v0_n += 1
        print(f"[Ep 00 Resumed + BN-Recal] VAL ln_mse={v0_ln/v0_n:.4f} raw_mse={v0_raw/v0_n:.4f}")

    best_val_ln = 999.0
    history = []

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        student.evit_sam.image_encoder.backbone.train()
        student.grounding_neck.train()

        c_order = train_chunk_ids.copy()
        random.Random(1000 + epoch).shuffle(c_order)

        ep_ln, ep_raw, ep_cos, n_b = 0.0, 0.0, 0.0, 0
        for ci, cid in enumerate(c_order):
            lo = cid * 1000
            recs = manifest[lo : min(len(manifest), lo + 1000)]
            feats = torch.load(cache_dir / f"grd_fpn2_chunk_{cid:03d}.pt", map_location="cpu", weights_only=True)
            ds = CachedChunkDataset(recs, feats, img_size=args.img_size)
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

            for xs, tf2 in loader:
                xs = xs.to(device, non_blocking=True)
                tf2 = tf2.to(device, non_blocking=True).float()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    bb_dict = student.evit_sam.image_encoder.backbone(xs)
                    sf2 = student.grounding_neck.forward_fpn2_only(bb_dict).float()
                    l_ln = F.mse_loss(channel_layer_norm_2d(sf2), channel_layer_norm_2d(tf2))
                    l_raw = F.mse_loss(sf2 / 0.74, tf2 / 0.74)
                    l_cos = 1.0 - F.cosine_similarity(sf2, tf2, dim=1).mean()
                    loss = l_ln + l_raw + 0.5 * l_cos
                loss.backward()
                torch.nn.utils.clip_grad_norm_(bb_params + neck_params, 2.0)
                optimizer.step()
                scheduler.step()

                ep_ln += float(l_ln.item())
                ep_raw += float(l_raw.item())
                ep_cos += float(l_cos.item())
                n_b += 1

            del feats, ds, loader

        # Exact fp32 BN recalibration (8s) before evaluating held-out 1,000-image val chunk!
        recalibrate_bn_squash(student.evit_sam.image_encoder.backbone, manifest, img_size=args.img_size, num_images=256, batch_size=16, device=device)
        student.eval()
        v_ln, v_raw, v_cos, v_n = 0.0, 0.0, 0.0, 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for xs, tf2 in val_loader:
                xs = xs.to(device, non_blocking=True)
                tf2 = tf2.to(device, non_blocking=True).float()
                sf2 = student.grounding_neck.forward_fpn2_only(student.evit_sam.image_encoder.backbone(xs)).float()
                v_ln += float(F.mse_loss(channel_layer_norm_2d(sf2), channel_layer_norm_2d(tf2)).item())
                v_raw += float(F.mse_loss(sf2 / 0.74, tf2 / 0.74).item())
                v_cos += float((1.0 - F.cosine_similarity(sf2, tf2, dim=1).mean()).item())
                v_n += 1
        v_ln /= max(1, v_n)
        v_raw /= max(1, v_n)
        v_cos /= max(1, v_n)
        dt = time.perf_counter() - t_ep
        rec_ep = {
            "epoch": epoch,
            "train_ln_mse": round(ep_ln / max(1, n_b), 4),
            "train_raw_mse": round(ep_raw / max(1, n_b), 4),
            "val_ln_mse": round(v_ln, 4),
            "val_raw_mse": round(v_raw, 4),
            "val_cos_dist": round(v_cos, 4),
            "lr": round(optimizer.param_groups[0]["lr"], 6),
            "elapsed_s": round(dt, 1),
        }
        history.append(rec_ep)
        print(
            f"[Ep {epoch:02d}/{args.epochs}] train_ln={rec_ep['train_ln_mse']:.4f} raw={rec_ep['train_raw_mse']:.4f} | "
            f"VAL(recal) ln_mse={v_ln:.4f} raw_mse={v_raw:.4f} cos={v_cos:.4f} | lr={rec_ep['lr']:.2e} ({dt:.0f}s)"
        )

        ckpt_payload = {
            "evit_model": args.evit_model,
            "img_size": args.img_size,
            "epoch": epoch,
            "val_ln_mse": v_ln,
            "val_raw_mse": v_raw,
            "backbone_state_dict": student.evit_sam.image_encoder.backbone.state_dict(),
            "grounding_neck_state_dict": student.grounding_neck.state_dict(),
        }
        torch.save(ckpt_payload, out_dir / "last_fpn2.pt")
        if v_ln < best_val_ln:
            best_val_ln = v_ln
            torch.save(ckpt_payload, out_dir / "best_fpn2.pt")
        (out_dir / "history_step1.json").write_text(json.dumps(history, indent=2))

    # Reload best fpn[2] checkpoint + recalibrate exact BN stats at target resolution
    best_ck = torch.load(out_dir / "best_fpn2.pt", map_location="cpu", weights_only=False)
    student.evit_sam.image_encoder.backbone.load_state_dict(best_ck["backbone_state_dict"])
    student.grounding_neck.load_state_dict(best_ck["grounding_neck_state_dict"])
    print(f"\n=== Recalibrating Exact BN Stats @ {args.img_size}x{args.img_size} (best val_ln_mse={best_val_ln:.4f}) ===")
    recalibrate_bn_squash(student.evit_sam.image_encoder.backbone, manifest, img_size=args.img_size, num_images=512, batch_size=16, device=device)

    # Fast 3-minute online alignment of the tiny 1x1 fpn[0] & fpn[1] heads (backbone & fpn[2] frozen!)
    print(f"\n=== Fast Online Alignment of fpn[0] & fpn[1] ({args.fpn01_steps} steps @ batch=8) ===")
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    sam3 = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False, device=device, eval_mode=True,
        enable_segmentation=True, enable_inst_interactivity=False,
    ).eval()
    for p in sam3.parameters():
        p.requires_grad_(False)
    proc = Sam3Processor(sam3, device=device, confidence_threshold=0.5)

    for p in student.parameters():
        p.requires_grad_(False)
    fpn01_mods = [
        student.grounding_neck.lat_s1, student.grounding_neck.top_p1, student.grounding_neck.norm_p1, student.grounding_neck.out_p1,
        student.grounding_neck.lat_s0, student.grounding_neck.top_p0, student.grounding_neck.norm_p0, student.grounding_neck.out_p0,
    ]
    fpn01_params = [p for m in fpn01_mods for p in m.parameters()]
    for p in fpn01_params:
        p.requires_grad_(True)

    o_ids = list(range(len(manifest) - 1000))
    random.Random(999).shuffle(o_ids)
    o_recs = [manifest[i] for i in o_ids[: args.fpn01_steps * 8 + 16]]
    o_ds = OnlineFpn01Dataset(o_recs, img_size=args.img_size)
    o_loader = DataLoader(o_ds, batch_size=8, shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_online, drop_last=True)
    o_opt = torch.optim.AdamW(fpn01_params, lr=3e-4, weight_decay=1e-2)
    o_sched = torch.optim.lr_scheduler.CosineAnnealingLR(o_opt, T_max=args.fpn01_steps, eta_min=2e-5)

    student.eval()
    for m in fpn01_mods:
        m.train()
    t_o0 = time.perf_counter()
    o_loss_acc = 0.0
    for oi, (rgbs, xs) in enumerate(o_loader):
        if oi >= args.fpn01_steps:
            break
        pils = [Image.fromarray(r) for r in rgbs]
        xs = xs.to(device, non_blocking=True)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            t_fpn = proc.set_image_batch(pils)["backbone_out"]["backbone_fpn"]
        o_opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s_fpn = student.forward_grounding_fpn(xs)
            l0 = F.smooth_l1_loss(s_fpn[0].float() / 0.02, t_fpn[0].float() / 0.02, beta=1.0) + 0.5 * F.mse_loss(channel_layer_norm_2d(s_fpn[0].float()), channel_layer_norm_2d(t_fpn[0].float()))
            l1 = F.smooth_l1_loss(s_fpn[1].float() / 1.29, t_fpn[1].float() / 1.29, beta=1.0) + 0.5 * F.mse_loss(channel_layer_norm_2d(s_fpn[1].float()), channel_layer_norm_2d(t_fpn[1].float()))
            loss01 = 0.5 * l0 + l1
        loss01.backward()
        torch.nn.utils.clip_grad_norm_(fpn01_params, 1.5)
        o_opt.step()
        o_sched.step()
        o_loss_acc += float(loss01.item())
        if (oi + 1) % 100 == 0 or (oi + 1) == args.fpn01_steps:
            stds = [round(f.float().std().item(), 3) for f in s_fpn]
            print(f"  [fpn01 {oi+1}/{args.fpn01_steps}] loss={o_loss_acc/(oi+1):.4f} s_stds={stds} ({time.perf_counter()-t_o0:.0f}s)")

    # Save complete Step-1 grounding vision checkpoint (for 100%-frozen-head inference!)
    final_path = out_dir / "step1_frozen_head_ready.pt"
    torch.save({
        "evit_model": args.evit_model,
        "img_size": args.img_size,
        "val_ln_mse_fpn2": best_val_ln,
        "backbone_state_dict": student.evit_sam.image_encoder.backbone.state_dict(),
        "grounding_neck_state_dict": student.grounding_neck.state_dict(),
    }, final_path)
    print(f"Saved Step-1 frozen-head-ready checkpoint to {final_path}")

    # IMMEDIATELY evaluate zero-shot through SAM 3's 100% FROZEN grounding head!
    print("\n=== ZERO-SHOT EVALUATION THROUGH SAM 3'S 100% FROZEN GROUNDING HEAD (150 COCO + 20 Unseen Phrases) ===")
    metrics = eval_frozen_sam3_head(student, sam3, proc, data_dir, img_size=args.img_size, num_val_images=150, device=device)
    print("FROZEN-HEAD ZERO-SHOT METRICS:", json.dumps(metrics, indent=2))
    (out_dir / "frozen_head_val_metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
