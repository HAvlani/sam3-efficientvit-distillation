r"""Pre-compute and shard channel-LayerNormed FP16 SAM 3 image features (\tilde{Z}_T) over the 50K manifest."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from tqdm import tqdm

from datasets_zip import LazyZipReader, build_50k_distill_manifest
from models_wrapper import SAM3TeacherWrapper, channel_layer_norm_2d


def try_claim_chunk(cache_dir: Path, c_idx: int) -> Path | None:
    """Atomically claim chunk `c_idx` via mkdir lock if not already cached or claimed recently."""
    out_pt = cache_dir / f"sam3_ln_feats_chunk_{c_idx:03d}.pt"
    if out_pt.exists():
        return None
    lock_dir = cache_dir / f".lock_chunk_{c_idx:03d}"
    try:
        os.mkdir(lock_dir)
        return lock_dir
    except FileExistsError:
        # Reclaim stale lock older than 15 minutes (e.g. preempted worker)
        try:
            age = time.time() - lock_dir.stat().st_mtime
            if age > 900 and not out_pt.exists():
                os.rmdir(lock_dir)
                os.mkdir(lock_dir)
                return lock_dir
        except OSError:
            pass
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache sharded FP16 SAM 3 image features")
    parser.add_argument("--sam3_ckpt", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3")
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--target_total", type=int, default=50000)
    parser.add_argument("--chunk_size", type=int, default=1000, help="Images per .pt shard file (50 files for 50K)")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--worker_id", type=int, default=0, help="Slurm array worker index (0..num_workers-1)")
    parser.add_argument("--num_workers_array", type=int, default=1, help="Total Slurm array workers")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    cache_dir = data_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / f"manifest_{args.target_total}.json"

    if manifest_path.exists():
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
        print(f"Loaded existing manifest ({len(manifest)} images) from {manifest_path}")
    else:
        print(f"Building deterministic {args.target_total}-image manifest...")
        manifest = build_50k_distill_manifest(data_dir, target_total=args.target_total, seed=42)
        tmp_path = str(manifest_path) + f".tmp.{os.getpid()}"
        with open(tmp_path, "w") as f:
            json.dump(manifest, f)
        os.replace(tmp_path, manifest_path)
        print(f"Saved manifest ({len(manifest)} images) to {manifest_path}")

    n_total = len(manifest)
    n_chunks = (n_total + args.chunk_size - 1) // args.chunk_size

    # Prioritize own shard slice first, then work-steal any remaining uncached chunks!
    own_chunks = [c for c in range(n_chunks) if c % args.num_workers_array == args.worker_id]
    other_chunks = [c for c in range(n_chunks) if c % args.num_workers_array not in (args.worker_id, 0, 1)]
    tail_chunks = [c for c in range(n_chunks) if c not in own_chunks and c not in other_chunks]
    candidate_order = own_chunks + other_chunks + tail_chunks

    missing_any = [c for c in range(n_chunks) if not (cache_dir / f"sam3_ln_feats_chunk_{c:03d}.pt").exists()]
    if not missing_any:
        print("All 50 chunks already cached! Exiting immediately.")
        return

    teacher = SAM3TeacherWrapper(args.sam3_ckpt, repos_dir=args.repos_dir, device="cuda", use_bf16=True)
    zip_readers: dict[str, LazyZipReader] = {}

    def _get_reader(zp: str) -> LazyZipReader:
        if zp not in zip_readers:
            zip_readers[zp] = LazyZipReader(zp)
        return zip_readers[zp]

    for c_idx in candidate_order:
        out_pt = cache_dir / f"sam3_ln_feats_chunk_{c_idx:03d}.pt"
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

            ln_z_t_buf = torch.zeros((m_len, 256, 64, 64), dtype=torch.float16)
            feat_hw_buf = torch.zeros((m_len, 2), dtype=torch.int16)

            t0 = time.time()
            for b_start in tqdm(
                range(0, m_len, args.batch_size),
                desc=f"Worker {args.worker_id} chunk {c_idx:03d} [{start_i}:{end_i}]",
            ):
                batch_local = list(range(b_start, min(m_len, b_start + args.batch_size)))
                pil_batch = []
                fhw_batch = []
                for loc in batch_local:
                    rec = manifest[sub_indices[loc]]
                    pil_im = _get_reader(rec["zip_path"]).read_pil_rgb(rec["img_member"])
                    pil_batch.append(pil_im)
                    w, h = pil_im.size
                    scale_512 = 512.0 / float(max(h, w))
                    nh_512 = int(h * scale_512 + 0.5)
                    nw_512 = int(w * scale_512 + 0.5)
                    fh = max(1, min(64, int(round(nh_512 / 8.0))))
                    fw = max(1, min(64, int(round(nw_512 / 8.0))))
                    fhw_batch.append((fh, fw))

                feats_dict = teacher.set_image_batch(pil_batch)
                z_t_batch = feats_dict["image_embed"]  # float32 (B, 256, 72, 72)

                for bi, loc in enumerate(batch_local):
                    fh, fw = fhw_batch[bi]
                    z_single = z_t_batch[bi : bi + 1]  # (1, 256, 72, 72)
                    z_resized = F.interpolate(z_single, size=(fh, fw), mode="bilinear", align_corners=False)
                    z_ln = channel_layer_norm_2d(z_resized).squeeze(0).to(torch.float16).cpu()
                    ln_z_t_buf[loc, :, :fh, :fw] = z_ln
                    feat_hw_buf[loc, 0] = fh
                    feat_hw_buf[loc, 1] = fw

            tmp_pt = str(out_pt) + f".tmp.{os.getpid()}"
            torch.save(
                {
                    "chunk_idx": c_idx,
                    "indices": sub_indices,
                    "feat_hw_64": feat_hw_buf,
                    "ln_z_t_64": ln_z_t_buf,
                },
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
