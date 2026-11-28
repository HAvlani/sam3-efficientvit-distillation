r"""Stage 1 Feature Distillation for Ultra-Compact EfficientViT-SAM-B0 / B1 Students:
Reuses the cached 50-shard FP16 SAM 3 LN(\tilde{Z}_T) dataset and pre-loads the SAM 3-aligned
prompt_encoder + mask_decoder from `mask_kd_l0/mask_kd_best.pt`."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from models_wrapper import recalibrate_encoder_bn_stats
from tinyml_models import register_tiny_sam_models
from train_feature_kd import ChunkImageDataset, compute_feat_kd_loss, evaluate_val_chunk


def main() -> None:
    parser = argparse.ArgumentParser(description="Tiny Student Stage 1 Feature KD")
    parser.add_argument("--model_name", type=str, default="efficientvit-sam-b0")
    parser.add_argument("--cls_backbone_ckpt", type=str, default="", help="Optional ImageNet EfficientViTCls checkpoint")
    parser.add_argument("--decoder_donor_ckpt", type=str, required=True, help="Aligned L0 Stage 2 checkpoint for prompt/mask decoder")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    register_tiny_sam_models(args.repos_dir)
    from efficientvit.sam_model_zoo import create_efficientvit_sam_model

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)

    with open(args.manifest, "r") as f:
        manifest = json.load(f)

    all_chunks = sorted(cache_dir.glob("sam3_ln_feats_chunk_*.pt"))
    train_chunks = all_chunks[:-1]
    val_chunk = all_chunks[-1]

    model = create_efficientvit_sam_model(args.model_name, pretrained=False)

    # 1. Optionally initialize tiny backbone from ImageNet EfficientViT-B0/B1 weights
    if args.cls_backbone_ckpt and Path(args.cls_backbone_ckpt).exists():
        cls_sd = torch.load(args.cls_backbone_ckpt, map_location="cpu", weights_only=False)
        if isinstance(cls_sd, dict) and "state_dict" in cls_sd:
            cls_sd = cls_sd["state_dict"]
        bb_sd = {k[len("backbone."):]: v for k, v in cls_sd.items() if k.startswith("backbone.")}
        miss, unexp = model.image_encoder.backbone.load_state_dict(bb_sd, strict=False)
        print(f"Loaded ImageNet backbone weights ({len(bb_sd)} keys, missing={len(miss)}, unexpected={len(unexp)})")

    # 2. Initialize prompt_encoder and mask_decoder from our SAM 3-aligned L0 student!
    donor_sd = torch.load(args.decoder_donor_ckpt, map_location="cpu", weights_only=False)
    if isinstance(donor_sd, dict) and "state_dict" in donor_sd:
        donor_sd = donor_sd["state_dict"]
    p_sd = {k[len("prompt_encoder."):]: v for k, v in donor_sd.items() if k.startswith("prompt_encoder.")}
    m_sd = {k[len("mask_decoder."):]: v for k, v in donor_sd.items() if k.startswith("mask_decoder.")}
    model.prompt_encoder.load_state_dict(p_sd, strict=True)
    model.mask_decoder.load_state_dict(m_sd, strict=True)
    print(f"Transferred SAM 3-aligned prompt_encoder ({len(p_sd)}) & mask_decoder ({len(m_sd)}) into {args.model_name}")

    model = model.cuda()
    for p in model.prompt_encoder.parameters():
        p.requires_grad_(False)
    for p in model.mask_decoder.parameters():
        p.requires_grad_(False)
    for p in model.image_encoder.parameters():
        p.requires_grad_(True)

    optimizer = torch.optim.AdamW(model.image_encoder.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_chunk = math.ceil(1000 / args.batch_size)
    total_steps = args.epochs * len(train_chunks) * steps_per_chunk
    warmup_steps = max(50, total_steps // 20)

    def lr_fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)

    start_epoch = 0
    global_step = 0
    best_val = 1e9
    history: list[dict[str, Any]] = []
    resume_pt = out_dir / "feat_kd_resume.pt"

    if args.resume and resume_pt.exists():
        ck = torch.load(resume_pt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = ck["epoch"]
        global_step = ck["global_step"]
        best_val = ck["best_val"]
        history = ck.get("history", [])
        print(f"Resumed Tiny Feat-KD at epoch {start_epoch}, best_val {best_val:.5f}")
        if start_epoch >= args.epochs and (out_dir / "feat_kd_best.pt").exists():
            print("Tiny Feat-KD already completed; exiting.")
            return
    else:
        v0 = evaluate_val_chunk(model.image_encoder, manifest, val_chunk, 512, args.batch_size)
        print(f"[Epoch 0/{args.epochs}] Init Val LN-MSE: {v0:.5f}")
        history.append({"epoch": 0, "train_loss": None, "val_loss": round(v0, 5)})

    for ep in range(start_epoch, args.epochs):
        t0 = time.time()
        g = torch.Generator().manual_seed(777 + ep)
        c_order = [train_chunks[i] for i in torch.randperm(len(train_chunks), generator=g).tolist()]
        model.image_encoder.train()
        ep_loss, ep_n = 0.0, 0

        for cp in tqdm(c_order, desc=f"TinyFeatKD ({args.model_name}) Ep {ep + 1}/{args.epochs}"):
            blob = torch.load(cp, map_location="cpu", weights_only=False)
            ds = ChunkImageDataset(manifest, blob["indices"], target_img_size=512)
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
            ln_z_t_all = blob["ln_z_t_64"]
            fhw_all = blob["feat_hw_64"]

            for loc_idx, img_t in loader:
                img_t = img_t.cuda(non_blocking=True)
                target_z = ln_z_t_all[loc_idx].cuda(non_blocking=True)
                fhw = fhw_all[loc_idx]

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    z_s = model.image_encoder(img_t)
                loss = compute_feat_kd_loss(z_s, target_z, fhw)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.image_encoder.parameters(), max_norm=2.0)
                optimizer.step()
                scheduler.step()
                global_step += 1
                bsz = img_t.shape[0]
                ep_loss += float(loss.item()) * bsz
                ep_n += bsz

        recalibrate_encoder_bn_stats(
            model.image_encoder,
            manifest,
            train_indices=list(range(512)),
            target_img_size=512,
            num_images=512,
            batch_size=32,
            device="cuda",
        )
        tr_avg = ep_loss / max(1, ep_n)
        val_l = evaluate_val_chunk(model.image_encoder, manifest, val_chunk, 512, args.batch_size)
        rec = {
            "epoch": ep + 1,
            "train_loss": round(tr_avg, 5),
            "val_loss": round(val_l, 5),
            "calibrated_val_loss": round(val_l, 5),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        history.append(rec)
        print(f"[Epoch {ep + 1}/{args.epochs}] {rec}")
        with open(out_dir / "feat_kd_history.json", "w") as f:
            json.dump(history, f, indent=2)

        if val_l <= best_val:
            best_val = val_l
            torch.save(model.state_dict(), out_dir / "feat_kd_best.pt")

        tmp_r = str(resume_pt) + ".tmp"
        torch.save(
            {
                "epoch": ep + 1,
                "global_step": global_step,
                "best_val": best_val,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "history": history,
            },
            tmp_r,
        )
        os.replace(tmp_r, resume_pt)

    print(f"=== Tiny Stage 1 Complete ({args.model_name})! Best BN-Calibrated Val LN-MSE: {best_val:.5f} ===")


if __name__ == "__main__":
    main()
