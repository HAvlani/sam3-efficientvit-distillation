"""Target #2: True Unified Single-Backbone Dual-Neck EfficientViT-L1 Step 1 Offline Distillation!
Trains ONE shared EfficientViT-L1 trunk (38.04M) simultaneously against BOTH pre-cached 50K teacher
feature spaces:
  1. Interactive SAM 3 Neck: cache/sam3_ln_feats_chunk_*.pt (256x64x64 LN-normalized, 512x512 letterbox)
     via EfficientViT-L1's built-in interactive SamNeck (~3.5M).
  2. Grounding SAM 3 Neck: cache_grd_fpn2/grd_fpn2_chunk_*.pt (256x72x72 raw FP16, 768x768 squash)
     via FastGroundingFPNNeck (11.32M).

After Step 1 finishes, ONE single ~53M vision checkpoint (8.7x smaller than SAM 3's 461.8M vision
backbone) powers BOTH fast 512x512 interactive segmentation AND 768x768 100%-frozen-head open-vocab
text concept segmentation!
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from datasets_zip import LazyZipReader
from models_wrapper import (
    EfficientViTSamWrapper,
    channel_layer_norm_2d,
    ensure_repo_paths,
    preprocess_for_efficientvit_sam,
)
from text_grounding_student import (
    DualNeckEfficientViTSam3Text,
    FastGroundingFPNNeck,
    preprocess_squash_512,
)
from train_text_step1_offline_fpn2 import (
    OnlineFpn01Dataset,
    collate_online,
    eval_frozen_sam3_head,
    recalibrate_bn_squash,
)


class DualCacheChunkDataset(Dataset):
    """Serves (x_int_512, fhw_64, t_int_ln_64, x_grd_768, t_grd_fpn2_72) for one 1,000-image chunk."""

    def __init__(
        self,
        manifest: list[dict[str, Any]],
        int_blob: dict[str, Any],
        grd_feats: torch.Tensor,
        chunk_lo: int,
        grd_img_size: int = 768,
    ):
        self.manifest = manifest
        self.indices = int_blob["indices"]
        self.t_int = int_blob["ln_z_t_64"]  # (N, 256, 64, 64) fp16
        self.fhw = int_blob["feat_hw_64"]   # (N, 2)
        self.t_grd = grd_feats              # (N, 256, 72, 72) fp16
        self.chunk_lo = chunk_lo
        self.grd_img_size = grd_img_size
        self._readers: dict[str, LazyZipReader] = {}

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, loc: int):
        g_idx = int(self.indices[loc])
        rec = self.manifest[g_idx]
        zp = rec["zip_path"]
        if zp not in self._readers:
            self._readers[zp] = LazyZipReader(zp)
        rgb = self._readers[zp].read_rgb(rec["img_member"])
        x_int = preprocess_for_efficientvit_sam(rgb, target_img_size=512)["tensor"]
        x_grd = preprocess_squash_512(rgb, size=self.grd_img_size)
        grd_loc = g_idx - self.chunk_lo
        return x_int, self.fhw[loc], self.t_int[loc], x_grd, self.t_grd[grd_loc]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3")
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--init_int_ckpt", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/dereg_kd_l1/dereg_kd_best.pt")
    parser.add_argument("--init_grd_ckpt", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/text_v2_l1_768/step1_frozen_head_ready.pt")
    parser.add_argument("--out_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_dualneck_l1")
    parser.add_argument("--grd_img_size", type=int, default=768)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--w_int", type=float, default=1.5)
    parser.add_argument("--w_grd", type=float, default=1.0)
    args = parser.parse_args()

    ensure_repo_paths(args.repos_dir)
    device = "cuda"
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    int_cache = data_dir / "cache"
    grd_cache = data_dir / "cache_grd_fpn2"

    manifest = json.loads((int_cache / "manifest_50000.json").read_text())
    val_chunk_id = 49
    train_chunk_ids = list(range(49))

    print(f"=== Unified Single-Backbone Dual-Neck EfficientViT-L1 (Interactive 512 + Grounding {args.grd_img_size}) ===")
    wrap = EfficientViTSamWrapper("efficientvit-sam-l1", args.init_int_ckpt, args.repos_dir, device)
    wrap.model.float()
    neck = FastGroundingFPNNeck().float()
    student = DualNeckEfficientViTSam3Text(wrap.model, neck).to(device)

    # Warm-start shared backbone + FastGroundingFPNNeck from our converged 768 grounding checkpoint,
    # keeping dereg_kd_l1's interactive SamNeck + mask_decoder weights intact!
    if args.init_grd_ckpt and Path(args.init_grd_ckpt).exists():
        gck = torch.load(args.init_grd_ckpt, map_location="cpu", weights_only=False)
        student.evit_sam.image_encoder.backbone.load_state_dict(gck["backbone_state_dict"], strict=True)
        student.grounding_neck.load_state_dict(gck["grounding_neck_state_dict"], strict=True)
        print(f"Warm-started shared trunk + FastGroundingFPNNeck from {args.init_grd_ckpt}")

    # Train shared backbone + BOTH necks (interactive neck & FastGroundingFPNNeck); mask_decoder stays for Step 2
    for p in student.parameters():
        p.requires_grad_(False)
    bb_params = list(student.evit_sam.image_encoder.backbone.parameters())
    int_neck_params = list(student.evit_sam.image_encoder.neck.parameters())
    grd_neck_params = list(student.grounding_neck.parameters())
    for p in bb_params + int_neck_params + grd_neck_params:
        p.requires_grad_(True)

    print(
        f"Unified params: shared_trunk={sum(p.numel() for p in bb_params)/1e6:.2f}M, "
        f"int_neck={sum(p.numel() for p in int_neck_params)/1e6:.2f}M, "
        f"grd_neck={sum(p.numel() for p in grd_neck_params)/1e6:.2f}M"
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": args.lr},
            {"params": int_neck_params, "lr": args.lr * 2.0},
            {"params": grd_neck_params, "lr": args.lr * 1.25},
        ],
        weight_decay=1e-2,
    )
    steps_per_chunk = 1000 // args.batch_size
    total_steps = args.epochs * len(train_chunk_ids) * steps_per_chunk
    warmup_steps = min(500, max(150, total_steps // 15))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Pre-load val chunk 49
    v_int_blob = torch.load(int_cache / f"sam3_ln_feats_chunk_{val_chunk_id:03d}.pt", map_location="cpu", weights_only=False)
    v_grd_feats = torch.load(grd_cache / f"grd_fpn2_chunk_{val_chunk_id:03d}.pt", map_location="cpu", weights_only=True)
    val_ds = DualCacheChunkDataset(manifest, v_int_blob, v_grd_feats, chunk_lo=val_chunk_id * 1000, grd_img_size=args.grd_img_size)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    best_comb = 999.0
    history = []

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        student.evit_sam.image_encoder.train()
        student.grounding_neck.train()

        c_order = train_chunk_ids.copy()
        random.Random(2000 + epoch).shuffle(c_order)
        ep_int, ep_grd, n_b = 0.0, 0.0, 0

        for cid in c_order:
            int_blob = torch.load(int_cache / f"sam3_ln_feats_chunk_{cid:03d}.pt", map_location="cpu", weights_only=False)
            grd_feats = torch.load(grd_cache / f"grd_fpn2_chunk_{cid:03d}.pt", map_location="cpu", weights_only=True)
            ds = DualCacheChunkDataset(manifest, int_blob, grd_feats, chunk_lo=cid * 1000, grd_img_size=args.grd_img_size)
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

            for x_int, fhw, t_int, x_grd, t_grd in loader:
                x_int = x_int.to(device, non_blocking=True)
                t_int = t_int.to(device, non_blocking=True).float()
                x_grd = x_grd.to(device, non_blocking=True)
                t_grd = t_grd.to(device, non_blocking=True).float()

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    # Branch 1: Interactive 512x512 -> 64x64 LN-MSE on valid unpadded tokens
                    z_int = channel_layer_norm_2d(student.evit_sam.image_encoder(x_int).float())
                    l_int = torch.tensor(0.0, device=device, dtype=torch.float32)
                    for bi in range(z_int.shape[0]):
                        fh, fw = int(fhw[bi, 0].item()), int(fhw[bi, 1].item())
                        l_int = l_int + F.mse_loss(z_int[bi, :, :fh, :fw], t_int[bi, :, :fh, :fw])
                    l_int = l_int / z_int.shape[0]

                    # Branch 2: Grounding 768x768 -> 72x72 LN-MSE + Raw MSE + Cosine
                    sf2 = student.grounding_neck.forward_fpn2_only(student.evit_sam.image_encoder.backbone(x_grd)).float()
                    l_grd_ln = F.mse_loss(channel_layer_norm_2d(sf2), channel_layer_norm_2d(t_grd))
                    l_grd_raw = F.mse_loss(sf2 / 0.74, t_grd / 0.74)
                    l_grd_cos = 1.0 - F.cosine_similarity(sf2, t_grd, dim=1).mean()
                    l_grd = l_grd_ln + l_grd_raw + 0.5 * l_grd_cos

                    loss = args.w_int * l_int + args.w_grd * l_grd

                loss.backward()
                torch.nn.utils.clip_grad_norm_(bb_params + int_neck_params + grd_neck_params, 2.0)
                optimizer.step()
                scheduler.step()

                ep_int += float(l_int.item())
                ep_grd += float(l_grd_ln.item())
                n_b += 1

            del int_blob, grd_feats, ds, loader

        # Recalibrate BN in fp32 (mix of 512 + 768 -> recalibrate on 768 first, measure BOTH val losses)
        recalibrate_bn_squash(student.evit_sam.image_encoder.backbone, manifest, img_size=args.grd_img_size, num_images=256, batch_size=16, device=device)
        student.eval()
        vi_sum, vg_sum, vn = 0.0, 0.0, 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for x_int, fhw, t_int, x_grd, t_grd in val_loader:
                x_int, t_int = x_int.to(device, non_blocking=True), t_int.to(device, non_blocking=True).float()
                x_grd, t_grd = x_grd.to(device, non_blocking=True), t_grd.to(device, non_blocking=True).float()
                z_int = channel_layer_norm_2d(student.evit_sam.image_encoder(x_int).float())
                li = sum(float(F.mse_loss(z_int[b, :, :int(fhw[b, 0]), :int(fhw[b, 1])], t_int[b, :, :int(fhw[b, 0]), :int(fhw[b, 1])]).item()) for b in range(z_int.shape[0])) / z_int.shape[0]
                sf2 = student.grounding_neck.forward_fpn2_only(student.evit_sam.image_encoder.backbone(x_grd)).float()
                lg = float(F.mse_loss(channel_layer_norm_2d(sf2), channel_layer_norm_2d(t_grd)).item())
                vi_sum += li
                vg_sum += lg
                vn += 1

        vi, vg = vi_sum / max(1, vn), vg_sum / max(1, vn)
        comb = vi + vg
        dt = time.perf_counter() - t_ep
        rec = {
            "epoch": epoch,
            "train_int_ln": round(ep_int / max(1, n_b), 4),
            "train_grd_ln": round(ep_grd / max(1, n_b), 4),
            "val_int_ln": round(vi, 4),
            "val_grd_ln": round(vg, 4),
            "elapsed_s": round(dt, 1),
        }
        history.append(rec)
        print(
            f"[Unified Ep {epoch}/{args.epochs}] train(int={rec['train_int_ln']:.4f}, grd={rec['train_grd_ln']:.4f}) | "
            f"VAL(int={vi:.4f}, grd={vg:.4f}, sum={comb:.4f}) ({dt:.0f}s)"
        )
        payload = {
            "grd_img_size": args.grd_img_size,
            "epoch": epoch,
            "val_int_ln": vi,
            "val_grd_ln": vg,
            "evit_sam_state_dict": student.evit_sam.state_dict(),
            "backbone_state_dict": student.evit_sam.image_encoder.backbone.state_dict(),
            "grounding_neck_state_dict": student.grounding_neck.state_dict(),
        }
        torch.save(payload, out_dir / "unified_step1_last.pt")
        if comb < best_comb:
            best_comb = comb
            torch.save(payload, out_dir / "unified_step1_best.pt")
        (out_dir / "history_unified_step1.json").write_text(json.dumps(history, indent=2))

    # Reload best + align tiny fpn[0]/fpn[1] in 300 steps + print Frozen-Head zero-shot score
    bck = torch.load(out_dir / "unified_step1_best.pt", map_location="cpu", weights_only=False)
    student.evit_sam.load_state_dict(bck["evit_sam_state_dict"])
    student.grounding_neck.load_state_dict(bck["grounding_neck_state_dict"])
    recalibrate_bn_squash(student.evit_sam.image_encoder.backbone, manifest, img_size=args.grd_img_size, num_images=512, batch_size=16, device=device)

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
    o_ids = list(range(49000))
    random.Random(999).shuffle(o_ids)
    o_loader = DataLoader(OnlineFpn01Dataset([manifest[i] for i in o_ids[: 300 * 8 + 16]], img_size=args.grd_img_size), batch_size=8, shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_online, drop_last=True)
    o_opt = torch.optim.AdamW(fpn01_params, lr=3e-4, weight_decay=1e-2)
    student.eval()
    for m in fpn01_mods:
        m.train()
    for oi, (rgbs, xs) in enumerate(o_loader):
        if oi >= 300:
            break
        from PIL import Image
        xs = xs.to(device, non_blocking=True)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            t_fpn = proc.set_image_batch([Image.fromarray(r) for r in rgbs])["backbone_out"]["backbone_fpn"]
        o_opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s_fpn = student.forward_grounding_fpn(xs)
            l0 = F.smooth_l1_loss(s_fpn[0].float() / 0.02, t_fpn[0].float() / 0.02, beta=1.0) + 0.5 * F.mse_loss(channel_layer_norm_2d(s_fpn[0].float()), channel_layer_norm_2d(t_fpn[0].float()))
            l1 = F.smooth_l1_loss(s_fpn[1].float() / 1.29, t_fpn[1].float() / 1.29, beta=1.0) + 0.5 * F.mse_loss(channel_layer_norm_2d(s_fpn[1].float()), channel_layer_norm_2d(t_fpn[1].float()))
            (0.5 * l0 + l1).backward()
        o_opt.step()

    torch.save({
        "evit_model": "efficientvit-sam-l1",
        "img_size": args.grd_img_size,
        "val_int_ln": bck["val_int_ln"],
        "val_grd_ln": bck["val_grd_ln"],
        "evit_sam_state_dict": student.evit_sam.state_dict(),
        "backbone_state_dict": student.evit_sam.image_encoder.backbone.state_dict(),
        "grounding_neck_state_dict": student.grounding_neck.state_dict(),
    }, out_dir / "unified_step1_ready.pt")
    metrics = eval_frozen_sam3_head(student, sam3, proc, data_dir, img_size=args.grd_img_size, num_val_images=100, device=device)
    print("UNIFIED STEP-1 FROZEN-HEAD ZERO-SHOT:", json.dumps(metrics, indent=2))
    (out_dir / "unified_step1_frozen_val.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
