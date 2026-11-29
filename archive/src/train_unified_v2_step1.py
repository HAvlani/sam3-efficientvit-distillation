"""Unified v2 Stage-1 Single-Pass Feature Distillation (6 epochs @ 768x768 squash):
Replaces separate SamNeck (5.55M BN) + FastGroundingFPNNeck (11.32M GN) and dual 512/768 inputs
with ONE single 768x768 forward pass through EfficientViT-L1 (38.04M) + UnifiedSharedFPNNeck (~15.03M).
Reads exact unpadded 64x64 squash interactive targets (`cache_int_sq64`) + 72x72 grounding targets
(`cache_grd_fpn2`), adding first-order spatial gradient L1 loss for sharper mask boundaries.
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

from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from datasets_zip import LazyZipReader
from models_wrapper import EfficientViTSamWrapper, SAM3TeacherWrapper, channel_layer_norm_2d, ensure_repo_paths
from text_grounding_student import preprocess_squash_512
from train_text_step1_offline_fpn2 import (
    OnlineFpn01Dataset,
    collate_online,
    eval_frozen_sam3_head,
    recalibrate_bn_squash,
)
from unified_student import (
    UnifiedSharedFPNNeck,
    UnifiedStudentModel,
    reset_leaked_cuda_autocast,
    spatial_grad_l1_loss,
)


class SquashDualTargetChunkDataset(Dataset):
    """Serves (x_squash_768, t_int_sq64, t_grd_fpn2_72) for one 1,000-image chunk."""

    def __init__(
        self,
        manifest: list[dict[str, Any]],
        int_blob: dict[str, Any],
        grd_feats: torch.Tensor,
        chunk_lo: int,
        img_size: int = 768,
    ):
        self.manifest = manifest
        self.indices = int_blob["indices"]
        self.t_int = int_blob["ln_z_t_64"]  # (N, 256, 64, 64) exact squash FP16
        self.t_grd = grd_feats              # (N, 256, 72, 72) exact squash FP16
        self.chunk_lo = chunk_lo
        self.img_size = img_size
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
        x_sq = preprocess_squash_512(rgb, size=self.img_size)
        grd_loc = g_idx - self.chunk_lo
        return x_sq, self.t_int[loc], self.t_grd[grd_loc]


@torch.no_grad()
def sanity_check_cached_squash_targets(
    manifest: list[dict[str, Any]],
    int_blob: dict[str, Any],
    sam3_ckpt: str,
    repos_dir: str,
    device: str = "cuda",
) -> float:
    """Verify cached 64x64 squash targets match live SAM 3 image_embed resized to 64x64 (<0.005 LN-MSE)."""
    teacher = SAM3TeacherWrapper(sam3_ckpt, repos_dir=repos_dir, device=device, use_bf16=True)
    readers: dict[str, LazyZipReader] = {}
    pils = []
    for loc in range(8):
        rec = manifest[int(int_blob["indices"][loc])]
        zp = rec["zip_path"]
        if zp not in readers:
            readers[zp] = LazyZipReader(zp)
        pils.append(readers[zp].read_pil_rgb(rec["img_member"]))
    live_72 = teacher.set_image_batch(pils)["image_embed"]  # (8, 256, 72, 72)
    live_64 = channel_layer_norm_2d(F.interpolate(live_72.float(), size=(64, 64), mode="bilinear", align_corners=False))
    cached_64 = int_blob["ln_z_t_64"][:8].to(device).float()
    err = float(F.mse_loss(cached_64, live_64).item())
    c_mean = float(cached_64.mean().item())
    c_std = float(cached_64.std().item())
    c_cross = float(F.mse_loss(cached_64[0], cached_64[1]).item())
    del teacher
    torch.cuda.empty_cache()
    reset_leaked_cuda_autocast()
    print(
        f"[Sanity Check] Cached int_sq64 vs Live SAM 3 image_embed LN-MSE (8 imgs): {err:.6f} "
        f"| target stats(mean={c_mean:.4f}, std={c_std:.4f}, cross_img_mse={c_cross:.4f}) "
        f"| autocast_cuda={torch.is_autocast_enabled('cuda')}"
    )
    assert err < 0.005, f"Cached int_sq64 target parity error too high: {err:.6f}"
    return err


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3")
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--warm_unified_ckpt", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_dualneck_l1/unified_step1_ready.pt")
    parser.add_argument("--init_int_ckpt", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/dereg_kd_l1/dereg_kd_best.pt")
    parser.add_argument("--out_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_v2")
    parser.add_argument("--img_size", type=int, default=768)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--prewarm_steps", type=int, default=600)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr_backbone", type=float, default=1.5e-4)
    parser.add_argument("--lr_grd_neck", type=float, default=2.0e-4)
    parser.add_argument("--lr_int_adapter", type=float, default=4.0e-4)
    parser.add_argument("--w_int", type=float, default=1.5)
    parser.add_argument("--w_grd", type=float, default=1.0)
    args = parser.parse_args()

    ensure_repo_paths(args.repos_dir)
    device = "cuda"
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    int_cache = data_dir / "cache_int_sq64"
    grd_cache = data_dir / "cache_grd_fpn2"

    manifest = json.loads((data_dir / "cache" / "manifest_50000.json").read_text())
    val_chunk_id = 49
    train_chunk_ids = list(range(49))

    v_int_blob = torch.load(int_cache / f"int_sq64_chunk_{val_chunk_id:03d}.pt", map_location="cpu", weights_only=False)
    sanity_err = sanity_check_cached_squash_targets(
        manifest, v_int_blob, str(data_dir / "checkpoints" / "sam3.pt"), args.repos_dir, device
    )

    print(f"=== Unified v2 Stage 1: Single-Pass {args.img_size}^2 Shared Neck Distillation ({args.epochs} epochs) ===")
    wrap = EfficientViTSamWrapper("efficientvit-sam-l1", args.init_int_ckpt, args.repos_dir, device)
    wrap.model.float()
    student = UnifiedStudentModel(wrap.model, UnifiedSharedFPNNeck().float()).to(device)

    if args.warm_unified_ckpt and Path(args.warm_unified_ckpt).exists():
        wck = torch.load(args.warm_unified_ckpt, map_location="cpu", weights_only=False)
        student.backbone.load_state_dict(wck["backbone_state_dict"], strict=True)
        missing, unexpected = student.shared_neck.load_state_dict(wck["grounding_neck_state_dict"], strict=False)
        print(f"Warm-started from {args.warm_unified_ckpt} (new interactive keys: {len(missing)}, unexpected: {len(unexpected)})")

    for p in student.parameters():
        p.requires_grad_(False)

    bb_params = list(student.backbone.parameters())
    int_mods = student.shared_neck.interactive_modules()
    int_params = [p for m in int_mods for p in m.parameters()]
    int_ids = {id(p) for p in int_params}
    grd_params = [p for p in student.shared_neck.parameters() if id(p) not in int_ids]

    for p in bb_params + grd_params + int_params:
        p.requires_grad_(True)

    print(
        f"Params: backbone={sum(p.numel() for p in bb_params)/1e6:.2f}M, "
        f"shared_grd_neck={sum(p.numel() for p in grd_params)/1e6:.2f}M, "
        f"int_adapter={sum(p.numel() for p in int_params)/1e6:.2f}M, "
        f"total_vision={sum(p.numel() for p in bb_params + grd_params + int_params)/1e6:.2f}M"
    )

    v_grd_feats = torch.load(grd_cache / f"grd_fpn2_chunk_{val_chunk_id:03d}.pt", map_location="cpu", weights_only=True)
    val_ds = SquashDualTargetChunkDataset(manifest, v_int_blob, v_grd_feats, chunk_lo=val_chunk_id * 1000, img_size=args.img_size)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # Phase 0: Pre-warm ONLY int_adapter (backbone & grounding neck frozen) so Ep 1 starts converged
    if args.prewarm_steps > 0:
        t_pw = time.perf_counter()
        for p in bb_params + grd_params:
            p.requires_grad_(False)
        for p in int_params:
            p.requires_grad_(True)
        student.backbone.eval()
        student.shared_neck.train()

        pw_opt = torch.optim.AdamW(int_params, lr=2.0e-3, weight_decay=1e-4)
        pw_warmup = 30

        def pw_lr_lambda(step: int) -> float:
            if step < pw_warmup:
                return float(step + 1) / float(pw_warmup)
            prog = float(step - pw_warmup) / float(max(1, args.prewarm_steps - pw_warmup))
            return 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        pw_sched = torch.optim.lr_scheduler.LambdaLR(pw_opt, pw_lr_lambda)
        pw_win: deque[float] = deque(maxlen=25)
        pw_step = 0

        for cid in range(10):
            if pw_step >= args.prewarm_steps:
                break
            int_blob = torch.load(int_cache / f"int_sq64_chunk_{cid:03d}.pt", map_location="cpu", weights_only=False)
            grd_feats = torch.load(grd_cache / f"grd_fpn2_chunk_{cid:03d}.pt", map_location="cpu", weights_only=True)
            ds = SquashDualTargetChunkDataset(manifest, int_blob, grd_feats, chunk_lo=cid * 1000, img_size=args.img_size)
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
            for x_sq, t_int_sq64, _ in loader:
                if pw_step >= args.prewarm_steps:
                    break
                x_sq = x_sq.to(device, non_blocking=True)
                t_int_sq64 = t_int_sq64.to(device, non_blocking=True).float()
                pw_opt.zero_grad(set_to_none=True)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    p2_in = student.shared_neck.forward_shared_in(student.backbone(x_sq)).detach()
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    s_int = student.shared_neck.forward_interactive_from_in(p2_in)
                    s_int_ln = channel_layer_norm_2d(s_int.float())
                    l_int_ln = F.mse_loss(s_int_ln, t_int_sq64)
                    loss = l_int_ln + 0.25 * spatial_grad_l1_loss(s_int_ln, t_int_sq64, apply_channel_ln=False)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(int_params, 5.0)
                pw_opt.step()
                pw_sched.step()
                pw_step += 1
                pw_win.append(float(l_int_ln.item()))
                if pw_step in (50, 150, 300, 600) or pw_step == args.prewarm_steps:
                    print(f"[PreWarm step {pw_step}/{args.prewarm_steps}] win_int_ln={sum(pw_win)/len(pw_win):.4f} ({time.perf_counter()-t_pw:.1f}s)")
            del int_blob, grd_feats, ds, loader

        student.eval()
        pw_vi, pw_vn = 0.0, 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for x_sq, t_int_sq64, _ in val_loader:
                if pw_vn >= 16:
                    break
                x_sq = x_sq.to(device, non_blocking=True)
                t_int_sq64 = t_int_sq64.to(device, non_blocking=True).float()
                s_int = student.forward_interactive_embed(x_sq)
                pw_vi += float(F.mse_loss(channel_layer_norm_2d(s_int.float()), t_int_sq64).item())
                pw_vn += 1
        print(f"[PreWarm Done] val_int_ln={pw_vi/max(1, pw_vn):.4f} ({time.perf_counter()-t_pw:.1f}s)")

        for p in bb_params + grd_params + int_params:
            p.requires_grad_(True)

    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": args.lr_backbone},
            {"params": grd_params, "lr": args.lr_grd_neck},
            {"params": int_params, "lr": args.lr_int_adapter},
        ],
        weight_decay=1e-2,
    )
    steps_per_chunk = 1000 // args.batch_size
    total_steps = args.epochs * len(train_chunk_ids) * steps_per_chunk
    warmup_steps = 150

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_comb = 999.0
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        student.backbone.train()
        student.shared_neck.train()

        c_order = train_chunk_ids.copy()
        random.Random(3000 + epoch).shuffle(c_order)
        ep_int, ep_grd, n_b = 0.0, 0.0, 0
        win_int: deque[float] = deque(maxlen=50)
        win_grd: deque[float] = deque(maxlen=50)
        step_ep = 0

        for cid in c_order:
            int_blob = torch.load(int_cache / f"int_sq64_chunk_{cid:03d}.pt", map_location="cpu", weights_only=False)
            grd_feats = torch.load(grd_cache / f"grd_fpn2_chunk_{cid:03d}.pt", map_location="cpu", weights_only=True)
            ds = SquashDualTargetChunkDataset(manifest, int_blob, grd_feats, chunk_lo=cid * 1000, img_size=args.img_size)
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

            for x_sq, t_int_sq64, t_grd in loader:
                x_sq = x_sq.to(device, non_blocking=True)
                t_int_sq64 = t_int_sq64.to(device, non_blocking=True).float()
                t_grd = t_grd.to(device, non_blocking=True).float()

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    sf2, s_int = student.forward_fpn2_and_int(x_sq)
                    sf2_f = sf2.float()
                    s_int_ln = channel_layer_norm_2d(s_int.float())

                    l_int_ln = F.mse_loss(s_int_ln, t_int_sq64)
                    l_int_grad = spatial_grad_l1_loss(s_int_ln, t_int_sq64, apply_channel_ln=False)
                    l_int = l_int_ln + 0.25 * l_int_grad

                    sf2_ln = channel_layer_norm_2d(sf2_f)
                    t_grd_ln = channel_layer_norm_2d(t_grd)
                    l_grd_ln = F.mse_loss(sf2_ln, t_grd_ln)
                    l_grd_raw = F.mse_loss(sf2_f / 0.74, t_grd / 0.74)
                    l_grd_cos = 1.0 - F.cosine_similarity(sf2_f, t_grd, dim=1).mean()
                    l_grd_grad = spatial_grad_l1_loss(sf2_ln, t_grd_ln, apply_channel_ln=False)
                    l_grd = l_grd_ln + l_grd_raw + 0.5 * l_grd_cos + 0.25 * l_grd_grad

                    loss = args.w_int * l_int + args.w_grd * l_grd

                loss.backward()
                torch.nn.utils.clip_grad_norm_(bb_params + grd_params + int_params, 5.0)
                optimizer.step()
                scheduler.step()

                li_val = float(l_int_ln.item())
                lg_val = float(l_grd_ln.item())
                ep_int += li_val
                ep_grd += lg_val
                win_int.append(li_val)
                win_grd.append(lg_val)
                n_b += 1
                step_ep += 1
                if epoch == 1 and step_ep in (100, 500, 1500):
                    print(
                        f"  [Ep 1 step {step_ep}] win_int_ln={sum(win_int)/len(win_int):.4f} "
                        f"win_grd_ln={sum(win_grd)/len(win_grd):.4f} ({time.perf_counter()-t_ep:.0f}s)"
                    )

            del int_blob, grd_feats, ds, loader

        recalibrate_bn_squash(student.backbone, manifest, img_size=args.img_size, num_images=256, batch_size=16, device=device)
        student.eval()
        vi_sum, vg_sum, vn = 0.0, 0.0, 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for x_sq, t_int_sq64, t_grd in val_loader:
                x_sq = x_sq.to(device, non_blocking=True)
                t_int_sq64 = t_int_sq64.to(device, non_blocking=True).float()
                t_grd = t_grd.to(device, non_blocking=True).float()
                sf2, s_int = student.forward_fpn2_and_int(x_sq)
                vi_sum += float(F.mse_loss(channel_layer_norm_2d(s_int.float()), t_int_sq64).item())
                vg_sum += float(F.mse_loss(channel_layer_norm_2d(sf2.float()), channel_layer_norm_2d(t_grd)).item())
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
            f"[UnifiedV2 S1 Ep {epoch}/{args.epochs}] train(int={rec['train_int_ln']:.4f}, grd={rec['train_grd_ln']:.4f}) "
            f"| VAL(int={vi:.4f}, grd={vg:.4f}, sum={comb:.4f}) ({dt:.0f}s)"
        )
        payload = {
            "img_size": args.img_size,
            "epoch": epoch,
            "sanity_err": sanity_err,
            "val_int_ln": vi,
            "val_grd_ln": vg,
            "unified_state_dict": student.state_dict(),
        }
        torch.save(payload, out_dir / "step1_last.pt")
        if comb < best_comb:
            best_comb = comb
            torch.save(payload, out_dir / "step1_best.pt")
        (out_dir / "history_step1.json").write_text(json.dumps(history, indent=2))

    # Reload best, recalibrate BN in FP32, align fpn[0]/fpn[1] in 400 steps (freeze backbone + fuse_p2)
    bck = torch.load(out_dir / "step1_best.pt", map_location="cpu", weights_only=False)
    student.load_state_dict(bck["unified_state_dict"], strict=True)
    recalibrate_bn_squash(student.backbone, manifest, img_size=args.img_size, num_images=512, batch_size=16, device=device)

    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    sam3 = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False,
        device=device,
        eval_mode=True,
        enable_segmentation=True,
        enable_inst_interactivity=False,
    ).eval()
    for p in sam3.parameters():
        p.requires_grad_(False)
    proc = Sam3Processor(sam3, device=device, confidence_threshold=0.5)
    reset_leaked_cuda_autocast()

    for p in student.parameters():
        p.requires_grad_(False)
    fpn01_mods = [
        student.shared_neck.lat_s1, student.shared_neck.top_p1, student.shared_neck.norm_p1, student.shared_neck.out_p1,
        student.shared_neck.lat_s0, student.shared_neck.top_p0, student.shared_neck.norm_p0, student.shared_neck.out_p0,
    ]
    fpn01_params = [p for m in fpn01_mods for p in m.parameters()]
    for p in fpn01_params:
        p.requires_grad_(True)

    o_ids = list(range(49000))
    random.Random(999).shuffle(o_ids)
    o_loader = DataLoader(
        OnlineFpn01Dataset([manifest[i] for i in o_ids[: 400 * 8 + 16]], img_size=args.img_size),
        batch_size=8, shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_online, drop_last=True,
    )
    o_opt = torch.optim.AdamW(fpn01_params, lr=3e-4, weight_decay=1e-2)
    student.eval()
    for m in fpn01_mods:
        m.train()

    for oi, (rgbs, xs) in enumerate(o_loader):
        if oi >= 400:
            break
        xs = xs.to(device, non_blocking=True)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            t_fpn = proc.set_image_batch([Image.fromarray(r) for r in rgbs])["backbone_out"]["backbone_fpn"]
        o_opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            s_fpn = student.forward_grounding_fpn(xs)
            l0 = F.smooth_l1_loss(s_fpn[0].float() / 0.02, t_fpn[0].float() / 0.02, beta=1.0) + 0.5 * F.mse_loss(
                channel_layer_norm_2d(s_fpn[0].float()), channel_layer_norm_2d(t_fpn[0].float())
            )
            l1 = F.smooth_l1_loss(s_fpn[1].float() / 1.29, t_fpn[1].float() / 1.29, beta=1.0) + 0.5 * F.mse_loss(
                channel_layer_norm_2d(s_fpn[1].float()), channel_layer_norm_2d(t_fpn[1].float())
            )
            (0.5 * l0 + l1).backward()
        o_opt.step()

    student.eval()
    ready_payload = {
        "evit_model": "efficientvit-sam-l1",
        "img_size": args.img_size,
        "sanity_err": sanity_err,
        "val_int_ln": bck["val_int_ln"],
        "val_grd_ln": bck["val_grd_ln"],
        "unified_state_dict": student.state_dict(),
    }
    torch.save(ready_payload, out_dir / "step1_ready.pt")
    metrics = eval_frozen_sam3_head(student, sam3, proc, data_dir, img_size=args.img_size, num_val_images=100, device=device)
    print("UNIFIED V2 STEP-1 FROZEN-HEAD ZERO-SHOT:", json.dumps(metrics, indent=2))
    (out_dir / "step1_frozen_val.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
