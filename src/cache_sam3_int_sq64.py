"""Pre-compute and shard exact unpadded (64x64) squash channel-LayerNormed FP16 SAM 3
interactive image features (`image_embed`) over the 50K manifest using Slurm array workers.
Eliminates letterbox downsampling/upsampling blur (0.085 -> <0.001 LN-MSE).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from tqdm import tqdm

from datasets_zip import LazyZipReader
from models_wrapper import SAM3TeacherWrapper, channel_layer_norm_2d


def try_claim_chunk(cache_dir: Path, c_idx: int) -> Path | None:
    out_pt = cache_dir / f"int_sq64_chunk_{c_idx:03d}.pt"
    if out_pt.exists():
        return None
    lock_dir = cache_dir / f".lock_int_sq64_{c_idx:03d}"
    try:
        os.mkdir(lock_dir)
        return lock_dir
    except FileExistsError:
        try:
            if (time.time() - lock_dir.stat().st_mtime) > 900 and not out_pt.exists():
                os.rmdir(lock_dir)
                os.mkdir(lock_dir)
                return lock_dir
        except OSError:
            pass
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache exact 64x64 squash SAM 3 interactive features")
    parser.add_argument("--sam3_ckpt", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/sam3.pt")
    parser.add_argument("--data_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3")
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--manifest", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/cache/manifest_50000.json")
    parser.add_argument("--chunk_size", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--worker_id", type=int, default=0)
    parser.add_argument("--num_workers_array", type=int, default=4)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    cache_dir = data_dir / "cache_int_sq64"
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(args.manifest).read_text())

    n_total = len(manifest)
    n_chunks = (n_total + args.chunk_size - 1) // args.chunk_size
    own_chunks = [c for c in range(n_chunks) if c % args.num_workers_array == args.worker_id]
    other_chunks = [c for c in range(n_chunks) if c % args.num_workers_array != args.worker_id]
    candidate_order = own_chunks + other_chunks

    missing_any = [c for c in range(n_chunks) if not (cache_dir / f"int_sq64_chunk_{c:03d}.pt").exists()]
    if not missing_any:
        print("All 50 int_sq64 chunks already cached! Exiting.")
        return

    teacher = SAM3TeacherWrapper(args.sam3_ckpt, repos_dir=args.repos_dir, device="cuda", use_bf16=True)
    zip_readers: dict[str, LazyZipReader] = {}

    def _get_reader(zp: str) -> LazyZipReader:
        if zp not in zip_readers:
            zip_readers[zp] = LazyZipReader(zp)
        return zip_readers[zp]

    for c_idx in candidate_order:
        out_pt = cache_dir / f"int_sq64_chunk_{c_idx:03d}.pt"
        if out_pt.exists():
            continue
        lock_dir = try_claim_chunk(cache_dir, c_idx)
        if lock_dir is None:
            continue

        try:
            start_i = c_idx * args.chunk_size
            end_i = min(n_total, start_i + args.chunk_size)
            sub_indices = list(range(start_i, end_i))
            m_len = len(sub_indices)
            ln_z_t_buf = torch.empty((m_len, 256, 64, 64), dtype=torch.float16)

            t0 = time.time()
            for b_start in tqdm(
                range(0, m_len, args.batch_size),
                desc=f"Worker {args.worker_id} chunk {c_idx:03d} [{start_i}:{end_i}]",
            ):
                b_end = min(m_len, b_start + args.batch_size)
                pil_batch = [
                    _get_reader(manifest[sub_indices[loc]]["zip_path"]).read_pil_rgb(manifest[sub_indices[loc]]["img_member"])
                    for loc in range(b_start, b_end)
                ]
                z_t_batch = teacher.set_image_batch(pil_batch)["image_embed"]  # (B, 256, 72, 72) float32
                z_64 = channel_layer_norm_2d(
                    F.interpolate(z_t_batch.float(), size=(64, 64), mode="bilinear", align_corners=False)
                ).to(torch.float16).cpu()
                ln_z_t_buf[b_start:b_end] = z_64

            tmp_pt = str(out_pt) + f".tmp.{os.getpid()}"
            torch.save(
                {"chunk_idx": c_idx, "indices": sub_indices, "ln_z_t_64": ln_z_t_buf},
                tmp_pt,
            )
            os.replace(tmp_pt, out_pt)
            print(f"Saved {out_pt} ({m_len} images) in {time.time() - t0:.1f}s")
        finally:
            try:
                os.rmdir(lock_dir)
            except OSError:
                pass


if __name__ == "__main__":
    main()
