r"""Feature Distillation (§2.2, Eq. 1): Align EfficientViT-SAM image encoder f_\theta to cached SAM 3 features."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from datasets_zip import LazyZipReader
from models_wrapper import (
    channel_layer_norm_2d,
    ensure_repo_paths,
    preprocess_for_efficientvit_sam,
    recalibrate_encoder_bn_stats,
)


class ChunkImageDataset(Dataset):
    """Loads preprocessed student tensors for a single 1,000-image shard using LazyZipReader."""

    def __init__(self, manifest: list[dict[str, Any]], indices: list[int], target_img_size: int = 512):
        self.manifest = manifest
        self.indices = indices
        self.target_img_size = target_img_size
        zps = {manifest[i]["zip_path"] for i in indices}
        self._readers = {zp: LazyZipReader(zp) for zp in zps}

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, local_idx: int) -> tuple[int, torch.Tensor]:
        rec = self.manifest[self.indices[local_idx]]
        rgb = self._readers[rec["zip_path"]].read_rgb(rec["img_member"])
        prep = preprocess_for_efficientvit_sam(rgb, target_img_size=self.target_img_size)
        return local_idx, prep["tensor"]


def compute_feat_kd_loss(
    z_s: torch.Tensor,
    ln_z_t_64: torch.Tensor,
    feat_hw: torch.Tensor,
) -> torch.Tensor:
    """
    Exact Eq. (1): MSE between channel-wise LayerNorm(f_\theta(I)) and LayerNorm(\tilde{Z}_T)
    computed over the valid unpadded feature region [:fh, :fw] of each image.
    """
    with torch.amp.autocast("cuda", enabled=False):
        ln_z_s = channel_layer_norm_2d(z_s.float())
        bsz, c, h, w = ln_z_s.shape
        mask = torch.zeros((bsz, 1, h, w), dtype=torch.float32, device=ln_z_s.device)
        for b in range(bsz):
            fh = int(feat_hw[b, 0].item())
            fw = int(feat_hw[b, 1].item())
            mask[b, 0, :fh, :fw] = 1.0
        diff2 = (ln_z_s - ln_z_t_64.float()) ** 2 * mask
        denom = (mask.sum() * float(c)).clamp_min(1.0)
        return diff2.sum() / denom


@torch.no_grad()
def evaluate_val_chunk(
    image_encoder: nn.Module,
    manifest: list[dict[str, Any]],
    val_chunk_path: Path,
    img_size: int,
    batch_size: int,
) -> float:
    blob = torch.load(val_chunk_path, map_location="cpu", weights_only=False)
    ds = ChunkImageDataset(manifest, blob["indices"], target_img_size=img_size)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    ln_z_t_all = blob["ln_z_t_64"]
    fhw_all = blob["feat_hw_64"]

    image_encoder.eval()
    total_loss = 0.0
    total_n = 0
    for loc_idx, img_t in loader:
        img_t = img_t.cuda(non_blocking=True)
        target_z = ln_z_t_all[loc_idx].cuda(non_blocking=True)
        fhw = fhw_all[loc_idx]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z_s = image_encoder(img_t)
        loss = compute_feat_kd_loss(z_s, target_z, fhw)
        bsz = img_t.shape[0]
        total_loss += float(loss.item()) * bsz
        total_n += bsz
    return total_loss / max(total_n, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Feature Distillation (§2.2)")
    parser.add_argument("--model_name", type=str, default="efficientvit-sam-l0")
    parser.add_argument("--init_ckpt", type=str, required=True)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    ensure_repo_paths(args.repos_dir)
    from efficientvit.sam_model_zoo import create_efficientvit_sam_model

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)

    with open(args.manifest, "r") as f:
        manifest = json.load(f)

    all_chunks = sorted(cache_dir.glob("sam3_ln_feats_chunk_*.pt"))
    if len(all_chunks) < 2:
        raise RuntimeError(f"Expected >=2 cached feature chunks in {cache_dir}, found {len(all_chunks)}")

    # Reserve last chunk as held-out validation shard
    train_chunks = all_chunks[:-1]
    val_chunk = all_chunks[-1]
    print(f"Found {len(train_chunks)} train chunks and 1 val chunk ({val_chunk.name})")

    model = create_efficientvit_sam_model(args.model_name, pretrained=False)
    init_sd = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    if isinstance(init_sd, dict) and "state_dict" in init_sd:
        init_sd = init_sd["state_dict"]
    model.load_state_dict(init_sd, strict=True)
    model = model.cuda()

    # Freeze prompt_encoder & mask_decoder; train only image_encoder f_\theta
    for p in model.prompt_encoder.parameters():
        p.requires_grad_(False)
    for p in model.mask_decoder.parameters():
        p.requires_grad_(False)
    for p in model.image_encoder.parameters():
        p.requires_grad_(True)

    optimizer = torch.optim.AdamW(
        model.image_encoder.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    # Estimate total steps for cosine decay
    est_imgs_per_epoch = len(train_chunks) * 1000
    steps_per_epoch = max(1, est_imgs_per_epoch // args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = min(400, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    history: list[dict[str, Any]] = []

    latest_ckpt = out_dir / "feat_kd_resume.pt"
    if args.resume and latest_ckpt.exists():
        ck = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = ck["epoch"] + 1
        global_step = ck["global_step"]
        best_val_loss = ck["best_val_loss"]
        history = ck.get("history", [])
        print(f"Resumed Feature KD from epoch {start_epoch} (best_val_loss={best_val_loss:.5f})")
        if start_epoch >= args.epochs and (out_dir / "feat_kd_best.pt").exists():
            print("Feature KD already completed all epochs; skipping.")
            return

    img_sz = model.image_size[1]
    val_init = evaluate_val_chunk(model.image_encoder, manifest, val_chunk, img_sz, args.batch_size)
    print(f"[Init] Val Feature LN-MSE: {val_init:.5f}")
    if start_epoch == 0:
        history.append({"epoch": 0, "train_loss": None, "val_loss": round(val_init, 6)})

    for epoch in range(start_epoch, args.epochs):
        t_ep = time.time()
        rng = random.Random(1000 + epoch)
        epoch_chunks = list(train_chunks)
        rng.shuffle(epoch_chunks)

        model.image_encoder.train()
        running_loss = 0.0
        running_n = 0

        for ch_path in tqdm(epoch_chunks, desc=f"FeatKD Epoch {epoch + 1}/{args.epochs}"):
            blob = torch.load(ch_path, map_location="cpu", weights_only=False)
            ds = ChunkImageDataset(manifest, blob["indices"], target_img_size=img_sz)
            loader = DataLoader(
                ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True
            )
            ln_z_t_all = blob["ln_z_t_64"]
            fhw_all = blob["feat_hw_64"]

            for loc_idx, img_t in loader:
                img_t = img_t.cuda(non_blocking=True)
                target_z = ln_z_t_all[loc_idx].cuda(non_blocking=True)
                fhw = fhw_all[loc_idx]

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z_s = model.image_encoder(img_t)
                    loss = compute_feat_kd_loss(z_s, target_z, fhw)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.image_encoder.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                global_step += 1

                bsz = img_t.shape[0]
                running_loss += float(loss.item()) * bsz
                running_n += bsz

        train_loss = running_loss / max(running_n, 1)
        # Recompute exact stationary BatchNorm running stats before eval() validation & checkpoint save
        recalibrate_encoder_bn_stats(
            model.image_encoder,
            manifest,
            train_indices=list(range(min(512, len(manifest) - 1000))),
            target_img_size=img_sz,
            num_images=512,
            batch_size=args.batch_size,
            device="cuda",
        )
        val_loss = evaluate_val_chunk(model.image_encoder, manifest, val_chunk, img_sz, args.batch_size)
        ep_sec = time.time() - t_ep
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"[Epoch {epoch + 1}/{args.epochs}] train_loss={train_loss:.5f} val_loss={val_loss:.5f} "
            f"lr={lr_now:.2e} ({ep_sec:.1f}s)"
        )

        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "lr": lr_now,
                "elapsed_sec": round(ep_sec, 1),
            }
        )
        with open(out_dir / "feat_kd_history.json", "w") as f:
            json.dump(history, f, indent=2)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), out_dir / "feat_kd_best.pt")

        torch.save(model.state_dict(), out_dir / "feat_kd_last.pt")
        tmp_res = str(latest_ckpt) + ".tmp"
        torch.save(
            {
                "epoch": epoch,
                "global_step": global_step,
                "best_val_loss": best_val_loss,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "history": history,
            },
            tmp_res,
        )
        os.replace(tmp_res, latest_ckpt)

    print(f"=== Feature Distillation Finished! Best Val LN-MSE: {best_val_loss:.5f} ===")


if __name__ == "__main__":
    main()
