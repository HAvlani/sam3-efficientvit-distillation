"""Clean 3-Phase Distillation Pipeline for `SAM3StudentModel` (`--phase pyramid | grounding | interactive`).

Re-evaluated distillation scheme:
  1. `pyramid` (Batched Dual-Pyramid KD, `bs=8..32`):
     - Aligns `[fpn0, fpn1, fpn2]` to SAM 3 `backbone_fpn` AND `[hr0, hr1, emb2]` to `sam2_backbone_out`
       with vectorized letterbox-weighted KD (`pad_weight=0.25` on global-attention `56^2` maps `fpn2`/`emb2`
       so frozen DETR without padding masks never gets poisoned by unconstrained border tokens; `pad_weight=0.10`
       on high-res conv pyramid maps `fpn1`/`fpn0`/`hr1`/`hr0` for clean GroupNorm stats) using LayerNorm MSE
       + Cosine + Raw MSE + `0.5x` Spatial Gradient loss.
     - Copies pretrained SAM 3 `6E/6D` DETR, `SequenceGeometryEncoder`, `dot_prod_scoring`,
       `UniversalSegmentationHead` (`2.30M`), `PromptEncoder`, and `MaskDecoder` directly from `sam3.pt`.
  2. `grounding` (Vectorized Batched Cliff-Free Grounding + `F_fused` + `UniversalSegmentationHead` KD):
     - Freezes `BatchNorm2d` running stats (`set_freeze_bn(True)`) to eliminate small-batch BN jitter,
       and applies differential LR (`0.4x` pretrained trunk vs `1.0x` neck).
     - Vectorizes `B` images x `M` prompts (`B*M` prompt-image pairs/step) in ONE batched teacher & student pass.
     - Cliff-free objective: `T=1,2` logit KD on `presence_logit_dec`, smooth probability-weighted top-`K`
       Hungarian matching down to `joint_t > 0.12`, multi-layer decoder query alignment (`hs_all[-2:]`),
       letterbox-weighted `F_fused` KD (`pad_weight=0.25`), and strictly valid-region `UniversalSegmentationHead`
       `instance_embeds` + `pred_masks` + `semantic_seg` distillation.
  3. `interactive` (Pure Interactive `MaskDecoder` KD, `0.00%` Grounding Drift):
     - Freezes `trunk`, `encode_p2`, concept-only neck heads, `grounding_head`, and `text_encoder`.
     - Trains only interactive neck heads, `PromptEncoder`, and `MaskDecoder` (`dynamic_multimask_via_stability=False`
       by default for letterbox stability) on `1/2/3-click` DT corrective rollouts + `box` (`multimask_output=False` & `True`)
       across `train2017` + `HQSeg-Train`.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import random
import re
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Dataset

from datasets_zip import HQSegZipDataset, LazyZipReader, index_hqseg_zip_splits
import model as model_mod
from model import AUTO_DATA_DIR, AUTO_REPOS_DIR, SAM3StudentModel, build_sam3_tokenizer, letterbox_rgb, preprocess_letterbox
from models_wrapper import ensure_repo_paths
from train_text_encoder import COLORS, OPEN_VOCAB_PHRASES, build_lr_lambda
from unified_student import reset_leaked_cuda_autocast
from v2_train_mask_decoder import _sample_dt_peak, compute_actual_iou, sample_error_click, valid_dice_only, valid_mask_loss
from v2_train_stage2b_functional import MATERIALS, PARTS_BY_SUPERCAT, extract_caption_phrases


def _amp_ctx(device: str, amp_dtype: torch.dtype):
    if str(device).startswith("cuda"):
        return torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False)
    return contextlib.nullcontext()


def _fp32_ctx(device: str):
    if str(device).startswith("cuda"):
        return torch.autocast("cuda", enabled=False)
    return contextlib.nullcontext()


def _student_ctx(device: str, amp_dtype: torch.dtype, student_amp: bool):
    if student_amp and str(device).startswith("cuda"):
        return torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False)
    return _fp32_ctx(device)


def _make_grad_scaler(device: str, amp_dtype: torch.dtype, student_amp: bool) -> torch.amp.GradScaler:
    enabled = bool(student_amp and str(device).startswith("cuda") and amp_dtype == torch.float16)
    return torch.amp.GradScaler("cuda", enabled=enabled)


def _use_student_amp(args: argparse.Namespace, device: str) -> bool:
    val = getattr(args, "student_amp", None)
    if val is None:
        return str(device).startswith("cuda")
    return bool(val) and str(device).startswith("cuda")


def init_distributed() -> tuple[int, int, int, str]:
    """Initialize `torch.distributed` when launched via `torchrun` (`WORLD_SIZE > 1`); single-GPU unchanged."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        use_cuda = torch.cuda.is_available()
        backend = "nccl" if use_cuda else "gloo"
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = f"cuda:{local_rank}"
        else:
            device = "cpu"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        return rank, local_rank, world_size, device
    return 0, 0, 1, ("cuda" if torch.cuda.is_available() else "cpu")


def broadcast_model_state(model: torch.nn.Module, world_size: int) -> None:
    """Broadcast parameters and buffers from rank 0 so all ranks start with identical weights."""
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return
    for t in (*model.parameters(), *model.buffers()):
        dist.broadcast(t.data, src=0)


def all_reduce_grads(params: list[torch.nn.Parameter], world_size: int) -> None:
    """Average gradients across ranks over `params` before gradient clipping (zero DDP wrapper overhead)."""
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return
    use_avg = dist.get_backend() == "nccl"
    inv_ws = 1.0 / float(world_size)
    for p in params:
        if not p.requires_grad:
            continue
        if p.grad is None:
            # Ensure every rank participates in the exact same collective sequence even if a submodule had no loss.
            p.grad = torch.zeros_like(p)
        if use_avg:
            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        else:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.mul_(inv_ws)


def _sync_gn_finite(gn: torch.Tensor, device: str, world_size: int) -> bool:
    """Ensure all distributed ranks agree on whether `gn` is finite before `opt.step()`."""
    ok = bool(torch.isfinite(gn).item())
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return ok
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item() == 1)


def _backward_and_step(
    loss: torch.Tensor,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    params: list[torch.nn.Parameter],
    device: str,
    world_size: int,
    max_norm: float = 1.0,
    skip_backward: bool = False,
) -> tuple[bool, torch.Tensor]:
    """Run (scaled) backward, cross-rank grad sync, unscale before `clip_grad_norm_`, and guarded optimizer step."""
    opt.zero_grad(set_to_none=True)
    if skip_backward:
        dummy = params[0].sum() * 0.0 if params else torch.tensor(0.0, device=device, requires_grad=True)
        scaler.scale(dummy).backward()
    else:
        scaler.scale(loss).backward()
    all_reduce_grads(params, world_size)
    scaler.unscale_(opt)
    gn = torch.nn.utils.clip_grad_norm_(params, max_norm)
    finite = _sync_gn_finite(gn, device, world_size)
    if scaler.is_enabled():
        scale_before = scaler.get_scale()
        if finite:
            scaler.step(opt)
            scaler.update()
            return bool(scaler.get_scale() >= scale_before), gn
        scaler.update(new_scale=max(1.0, scale_before * 0.5))
        return False, gn
    if finite:
        opt.step()
        return True, gn
    return False, gn


def _step_ckpt_path(out_ckpt: str | Path, step: int) -> Path:
    p = Path(out_ckpt)
    return p.with_name(f"{p.stem}_step{step}{p.suffix}")


def preprocess_teacher_letterbox(lb_rgb: np.ndarray, resolution: int = 1008) -> torch.Tensor:
    """Bit-exact tensor equivalent of `Sam3Processor.transform` on an `(img_size, img_size, 3)` uint8 letterbox."""
    t = torch.from_numpy(np.ascontiguousarray(lb_rgb)).permute(2, 0, 1)  # (3, H, W) uint8
    t = F.interpolate(
        t.unsqueeze(0), size=(resolution, resolution), mode="bilinear", align_corners=False, antialias=True
    ).squeeze(0)
    return t.to(torch.float32).mul_(2.0 / 255.0).sub_(1.0)


def extract_teacher_trunk_feat(sam3: torch.nn.Module, x_teach: torch.Tensor) -> torch.Tensor:
    """Run SAM 3 ViT-H trunk and return its terminal SimpleFPN feature map `xs[-1]` `(B, 1024, 72, 72)`."""
    xs = sam3.backbone.vision_backbone.trunk(x_teach)
    last = xs[-1]
    return getattr(last, "tensors", last)


def reconstruct_teacher_from_trunk_feat(sam3: torch.nn.Module, xs_last: torch.Tensor) -> dict[str, Any]:
    """Reconstruct all 6 SAM 3 + SAM 2 teacher FPN maps in ~2 ms from cached ViT-H `xs[-1]` `(B, 1024, 72, 72)`."""
    neck = sam3.backbone.vision_backbone
    scalp = int(getattr(sam3.backbone, "scalp", 0))
    n_levels = len(neck.convs) - scalp if scalp > 0 else len(neck.convs)

    x = xs_last.unsqueeze(0) if xs_last.ndim == 3 else xs_last
    w_param = next(neck.convs[0].parameters())
    if not (x.is_cuda and torch.is_autocast_enabled()):
        if x.dtype != w_param.dtype:
            x = x.to(dtype=w_param.dtype)
    if x.device != w_param.device:
        x = x.to(device=w_param.device)

    sam3_features: list[torch.Tensor] = []
    sam3_pos: list[torch.Tensor] = []
    sam2_features: list[torch.Tensor] | None = [] if neck.sam2_convs is not None else None
    sam2_pos: list[torch.Tensor] | None = [] if neck.sam2_convs is not None else None
    for i in range(n_levels):
        s3_out = neck.convs[i](x)
        sam3_features.append(s3_out)
        sam3_pos.append(neck.position_encoding(s3_out).to(device=s3_out.device, dtype=s3_out.dtype))
        if neck.sam2_convs is not None and sam2_features is not None and sam2_pos is not None:
            s2_out = neck.sam2_convs[i](x)
            sam2_features.append(s2_out)
            sam2_pos.append(neck.position_encoding(s2_out).to(device=s2_out.device, dtype=s2_out.dtype))

    sam2_output = None
    if sam2_features is not None and sam2_pos is not None:
        if getattr(sam3, "inst_interactive_predictor", None) is not None:
            dec = sam3.inst_interactive_predictor.model.sam_mask_decoder
            sam2_features[0] = dec.conv_s0(sam2_features[0])
            sam2_features[1] = dec.conv_s1(sam2_features[1])
        sam2_output = {
            "vision_features": sam2_features[-1],
            "vision_pos_enc": sam2_pos,
            "backbone_fpn": sam2_features,
        }
    return {
        "vision_features": sam3_features[-1],
        "vision_pos_enc": sam3_pos,
        "backbone_fpn": sam3_features,
        "sam2_backbone_out": sam2_output,
    }


def forward_teacher_image_batch(sam3: torch.nn.Module, x_teach: torch.Tensor) -> dict[str, Any]:
    """Direct GPU tensor teacher vision pass matching `Sam3Processor.set_image_batch` (including SAM2 `conv_s0`/`conv_s1`)."""
    backbone_out = sam3.backbone.forward_image(x_teach)
    if getattr(sam3, "inst_interactive_predictor", None) is not None and "sam2_backbone_out" in backbone_out:
        sam2_out = backbone_out["sam2_backbone_out"]
        dec = sam3.inst_interactive_predictor.model.sam_mask_decoder
        sam2_out["backbone_fpn"][0] = dec.conv_s0(sam2_out["backbone_fpn"][0])
        sam2_out["backbone_fpn"][1] = dec.conv_s1(sam2_out["backbone_fpn"][1])
    return backbone_out


def teacher_cache_key(item_id: str) -> str:
    """Canonical stem/id cache key (`'train2017/000000000009.jpg' -> '000000000009'`, `'DIS5K:...' -> 'DIS5K_...'`)."""
    s = str(item_id).strip()
    if ":" in s:
        prefix, member = s.split(":", 1)
        raw = f"{prefix}_{Path(member).stem}"
    else:
        raw = Path(s).stem
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)


class TeacherTrunkCache:
    """PID-safe reader for precomputed FP16 `xs[-1]` `(1024, 72, 72)` shards or per-image `.pt`/`.npy` files."""

    def __init__(self, cache_dir: str | Path = ""):
        self.cache_dir = Path(cache_dir) if str(cache_dir).strip() else None
        self.enabled = bool(self.cache_dir is not None and self.cache_dir.exists())
        self.shard_map: dict[str, tuple[str, str]] = {}
        self._readers: dict[tuple[int, str], LazyZipReader] = {}
        if self.enabled and self.cache_dir is not None:
            idx_p = self.cache_dir / "index.json"
            if idx_p.exists():
                self._merge_manifest(json.loads(idx_p.read_text()))
            for mp in sorted(self.cache_dir.glob("manifest_r*.json")):
                self._merge_manifest(json.loads(mp.read_text()))

    def _merge_manifest(self, data: dict[str, Any]) -> None:
        entries = data.get("entries", data)
        for k, val in entries.items():
            if isinstance(val, list | tuple) and len(val) == 2:
                self.shard_map[str(k)] = (str(val[0]), str(val[1]))
            elif isinstance(val, str):
                self.shard_map[str(k)] = (val, f"{k}.npy")

    def _get_shard_reader(self, shard_name: str) -> LazyZipReader:
        assert self.cache_dir is not None
        pid = os.getpid()
        rk = (pid, shard_name)
        reader = self._readers.get(rk)
        if reader is None:
            reader = LazyZipReader(self.cache_dir / shard_name)
            self._readers[rk] = reader
        return reader

    def get(self, item_id: str) -> torch.Tensor | None:
        if not self.enabled or self.cache_dir is None:
            return None
        key = teacher_cache_key(item_id)
        loc = self.shard_map.get(key)
        if loc is not None:
            shard_fn, member = loc
            shard_p = self.cache_dir / shard_fn
            if shard_p.exists():
                raw = self._get_shard_reader(shard_fn)._get_zf().read(member)
                if member.endswith(".npy"):
                    t = torch.from_numpy(np.load(io.BytesIO(raw), allow_pickle=False))
                else:
                    t = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
                return t.squeeze(0) if t.ndim == 4 and t.shape[0] == 1 else t

        for cand in (
            self.cache_dir / f"{key}.pt",
            self.cache_dir / key[:2] / f"{key}.pt",
            self.cache_dir / f"{key}.npy",
            self.cache_dir / key[:2] / f"{key}.npy",
        ):
            if cand.exists():
                if cand.suffix == ".npy":
                    t = torch.from_numpy(np.load(cand, allow_pickle=False))
                else:
                    t = torch.load(cand, map_location="cpu", weights_only=True)
                return t.squeeze(0) if t.ndim == 4 and t.shape[0] == 1 else t
        return None


def forward_or_cached_teacher_batch(
    sam3: torch.nn.Module,
    batch: dict[str, Any],
    device: str,
    non_block: bool = False,
) -> dict[str, Any]:
    """Compute teacher FPN/SAM2 maps from cached `xs[-1]` when available, seamlessly falling back to live ViT-H."""
    xs_opt: list[torch.Tensor | None] | None = batch.get("xs_cached")
    if not xs_opt or all(t is None for t in xs_opt):
        x_teach = batch["x_teach"].to(device, non_blocking=non_block)
        return forward_teacher_image_batch(sam3, x_teach)

    if all(t is not None for t in xs_opt):
        xs_batch = torch.stack([t for t in xs_opt if t is not None], dim=0).to(device, non_blocking=non_block)
        return reconstruct_teacher_from_trunk_feat(sam3, xs_batch)

    # Partial cache hit within a batch: run ViT-H trunk ONLY on cache-miss items, then reconstruct all B together
    xt_opt: list[torch.Tensor | None] = batch["x_teach_opt"]
    miss_idx = [i for i, t in enumerate(xs_opt) if t is None]
    x_miss = torch.stack([xt_opt[i] for i in miss_idx if xt_opt[i] is not None], dim=0).to(device, non_blocking=non_block)
    xs_miss = extract_teacher_trunk_feat(sam3, x_miss)
    merged: list[torch.Tensor] = []
    mi = 0
    for t in xs_opt:
        if t is None:
            merged.append(xs_miss[mi])
            mi += 1
        else:
            merged.append(t.to(device=device, dtype=xs_miss.dtype, non_blocking=non_block))
    return reconstruct_teacher_from_trunk_feat(sam3, torch.stack(merged, dim=0))


class _CacheBuildZipDataset(Dataset):
    """Rank-sharded image loader for `--build_teacher_cache`."""

    def __init__(self, items: list[tuple[str, str, str]], img_size: int = 896, teacher_resolution: int = 1008):
        self.items = items  # (zip_path, member, cache_key)
        self.img_size = int(img_size)
        self.teacher_resolution = int(teacher_resolution)
        self._zip_readers: dict[tuple[int, str], LazyZipReader] = {}

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[str, torch.Tensor]:
        zp, member, key = self.items[idx]
        rk = (os.getpid(), zp)
        reader = self._zip_readers.get(rk)
        if reader is None:
            reader = LazyZipReader(zp)
            self._zip_readers[rk] = reader
        rgb = reader.read_rgb(member)
        lb_rgb, _, _ = letterbox_rgb(rgb, img_size=self.img_size)
        x_teach = preprocess_teacher_letterbox(lb_rgb, resolution=self.teacher_resolution)
        return key, x_teach


def _collate_cache_build(batch: list[tuple[str, torch.Tensor]]) -> tuple[list[str], torch.Tensor]:
    keys, x_t = zip(*batch)
    return list(keys), torch.stack(x_t, dim=0)


def build_teacher_cache(
    args: argparse.Namespace,
    sam3: torch.nn.Module,
    proc,
    data_dir: Path,
    device: str,
    amp_dtype: torch.dtype,
    rank: int = 0,
    world_size: int = 1,
) -> None:
    """Precompute FP16 SAM 3 `xs[-1]` `(1024, 72, 72)` shards across `1..N` GPUs (resumable, Lustre-friendly)."""
    cache_dir = Path(args.teacher_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    existing = TeacherTrunkCache(cache_dir)

    coco_zip = data_dir / "datasets" / "train2017.zip"
    coco_json = data_dir / "datasets" / "annotations" / "instances_train2017.json"
    if coco_json.exists():
        coco_tr = json.loads(coco_json.read_text())
        rel_imgs = [f"train2017/{im['file_name']}" for im in coco_tr["images"]]
    else:
        with zipfile.ZipFile(coco_zip, "r") as zf:
            rel_imgs = sorted(n for n in zf.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png")))
    random.Random(42).shuffle(rel_imgs)
    if args.cache_max_images > 0:
        rel_imgs = rel_imgs[: args.cache_max_images]

    all_items: list[tuple[str, str, str]] = []
    seen_keys: set[str] = set()
    for rel_p in rel_imgs:
        k = teacher_cache_key(rel_p)
        if k not in seen_keys and k not in existing.shard_map and not (cache_dir / f"{k}.pt").exists():
            seen_keys.add(k)
            all_items.append((str(coco_zip), rel_p, k))

    my_items = all_items[rank::world_size]
    teacher_res = int(getattr(proc, "resolution", 1008))
    shard_sz = max(1, int(args.cache_shard_size))
    manifest_p = cache_dir / f"manifest_r{rank:02d}.json"
    rank_entries: dict[str, list[str]] = {}
    if manifest_p.exists():
        prev = json.loads(manifest_p.read_text()).get("entries", {})
        rank_entries.update(prev)

    if my_items:
        ds = _CacheBuildZipDataset(my_items, img_size=args.img_size, teacher_resolution=teacher_res)
        loader = _make_dataloader(ds, batch_size=args.batch_size, num_workers=args.num_workers, device=device, collate_fn=_collate_cache_build)
        non_block = str(device).startswith("cuda")

        existing_shards = sorted(cache_dir.glob(f"shard_r{rank:02d}_*.zip"))
        shard_idx = len(existing_shards)
        cur_shard_name = f"shard_r{rank:02d}_{shard_idx:04d}.zip"
        cur_zf: zipfile.ZipFile | None = None
        cur_count = 0
        done_imgs = 0
        t0 = time.perf_counter()

        if rank == 0:
            print(
                f"[build_teacher_cache] Caching {len(all_items)} images across {world_size} GPU(s) "
                f"(bs={args.batch_size}, shard_size={shard_sz}) -> {cache_dir}",
                flush=True,
            )

        def _flush_manifest() -> None:
            tmp_p = cache_dir / f".manifest_r{rank:02d}.json.tmp"
            tmp_p.write_text(json.dumps({"entries": rank_entries}))
            tmp_p.replace(manifest_p)

        try:
            for keys, x_teach in loader:
                x_teach = x_teach.to(device, non_blocking=non_block)
                with torch.no_grad(), _amp_ctx(device, amp_dtype):
                    xs_last = extract_teacher_trunk_feat(sam3, x_teach).to(torch.float16).cpu().numpy()

                for bi, k in enumerate(keys):
                    if cur_zf is None or cur_count >= shard_sz:
                        if cur_zf is not None:
                            cur_zf.close()
                            _flush_manifest()
                            shard_idx += 1
                        cur_shard_name = f"shard_r{rank:02d}_{shard_idx:04d}.zip"
                        cur_zf = zipfile.ZipFile(cache_dir / cur_shard_name, "w", compression=zipfile.ZIP_STORED)
                        cur_count = 0
                    member_name = f"{k}.npy"
                    buf = io.BytesIO()
                    np.save(buf, xs_last[bi], allow_pickle=False)
                    cur_zf.writestr(member_name, buf.getvalue())
                    rank_entries[k] = [cur_shard_name, member_name]
                    cur_count += 1
                    done_imgs += 1

                if rank == 0 and (done_imgs % max(1, 20 * args.batch_size) == 0 or done_imgs == len(my_items)):
                    dt = max(1e-6, time.perf_counter() - t0)
                    print(
                        f"[build_teacher_cache] rank0 {done_imgs}/{len(my_items)} imgs ({done_imgs / dt:.1f} img/s)",
                        flush=True,
                    )
        finally:
            if cur_zf is not None:
                cur_zf.close()
            _flush_manifest()

    if world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.barrier()

    if rank == 0:
        merged: dict[str, Any] = dict(existing.shard_map)
        for mp in sorted(cache_dir.glob("manifest_r*.json")):
            merged.update(json.loads(mp.read_text()).get("entries", {}))
        tmp_idx = cache_dir / ".index.json.tmp"
        tmp_idx.write_text(json.dumps({"entries": merged}))
        tmp_idx.replace(cache_dir / "index.json")
        print(f"[build_teacher_cache] Indexed {len(merged)} cached FP16 trunk features in {cache_dir / 'index.json'}", flush=True)


class _PIDSafeZipDataset(Dataset):
    """Base Dataset that lazily opens a distinct `LazyZipReader` per worker PID (never shared across `fork`)."""

    def __init__(self, zip_path: str | Path):
        self.zip_path = str(zip_path)
        self._readers: dict[int, LazyZipReader] = {}

    def _get_reader(self) -> LazyZipReader:
        pid = os.getpid()
        reader = self._readers.get(pid)
        if reader is None:
            reader = LazyZipReader(self.zip_path)
            self._readers[pid] = reader
        return reader


class PyramidZipDataset(_PIDSafeZipDataset):
    """Multi-worker CPU prefetch dataset for Phase 1 (`pyramid`) with rank-sharded deterministic indexing."""

    def __init__(
        self,
        zip_path: str | Path,
        imgs: list[str],
        steps: int,
        batch_size: int,
        img_size: int = 896,
        teacher_resolution: int = 1008,
        rank: int = 0,
        world_size: int = 1,
        teacher_cache_dir: str | Path = "",
    ):
        super().__init__(zip_path)
        self.imgs = imgs
        self.steps = int(steps)
        self.batch_size = int(batch_size)
        self.img_size = int(img_size)
        self.teacher_resolution = int(teacher_resolution)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.teacher_cache = TeacherTrunkCache(teacher_cache_dir)

    def __len__(self) -> int:
        return self.steps * self.batch_size

    def __getitem__(self, idx: int):
        step_idx, bi = divmod(idx, self.batch_size)
        global_idx = ((step_idx * self.world_size + self.rank) * self.batch_size + bi) % len(self.imgs)
        rel_p = self.imgs[global_idx]
        rgb = self._get_reader().read_rgb(rel_p)
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=self.img_size)
        xs_cached = self.teacher_cache.get(rel_p)
        if xs_cached is None:
            lb_rgb, _, _ = letterbox_rgb(rgb, img_size=self.img_size)
            x_teach: torch.Tensor | None = preprocess_teacher_letterbox(lb_rgb, resolution=self.teacher_resolution)
        else:
            x_teach = None
        hw56 = (max(2, round(nh / 16.0)), max(2, round(nw / 16.0)))
        hw112 = (max(2, round(nh / 8.0)), max(2, round(nw / 8.0)))
        hw224 = (max(2, round(nh / 4.0)), max(2, round(nw / 4.0)))
        return x_s, x_teach, xs_cached, hw56, hw112, hw224


def _collate_pyramid(batch: list[tuple[Any, ...]]) -> dict[str, Any]:
    x_s, x_teach, xs_cached, hw56, hw112, hw224 = zip(*batch)
    out: dict[str, Any] = {
        "x_s": torch.stack(x_s, dim=0),
        "xs_cached": list(xs_cached),
        "x_teach_opt": list(x_teach),
        "hw56": list(hw56),
        "hw112": list(hw112),
        "hw224": list(hw224),
    }
    if all(t is not None for t in x_teach):
        out["x_teach"] = torch.stack(x_teach, dim=0)
    return out


class GroundingZipDataset(_PIDSafeZipDataset):
    """Multi-worker CPU prefetch dataset for Phase 2 (`grounding`) over pre-sampled `(rel_path, phrases)` items."""

    def __init__(
        self,
        zip_path: str | Path,
        items: list[tuple[str, list[str]]],
        img_size: int = 896,
        teacher_resolution: int = 1008,
        teacher_cache_dir: str | Path = "",
    ):
        super().__init__(zip_path)
        self.items = items
        self.img_size = int(img_size)
        self.teacher_resolution = int(teacher_resolution)
        self.teacher_cache = TeacherTrunkCache(teacher_cache_dir)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        rel_p, cand_p = self.items[idx]
        rgb = self._get_reader().read_rgb(rel_p)
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=self.img_size)
        xs_cached = self.teacher_cache.get(rel_p)
        if xs_cached is None:
            lb_rgb, _, _ = letterbox_rgb(rgb, img_size=self.img_size)
            x_teach: torch.Tensor | None = preprocess_teacher_letterbox(lb_rgb, resolution=self.teacher_resolution)
        else:
            x_teach = None
        hw56 = (max(2, round(nh / 16.0)), max(2, round(nw / 16.0)))
        hw112 = (max(2, round(nh / 8.0)), max(2, round(nw / 8.0)))
        hw224 = (max(2, round(nh / 4.0)), max(2, round(nw / 4.0)))
        return x_s, x_teach, xs_cached, hw56, hw112, hw224, cand_p


def _collate_grounding(batch: list[tuple[Any, ...]]) -> dict[str, Any]:
    x_s, x_teach, xs_cached, hw56, hw112, hw224, cand_ps = zip(*batch)
    flat_phrases: list[str] = []
    flat_img_ids: list[int] = []
    for bi, cp_list in enumerate(cand_ps):
        for cp in cp_list:
            flat_phrases.append(cp)
            flat_img_ids.append(bi)
    out: dict[str, Any] = {
        "x_s": torch.stack(x_s, dim=0),
        "xs_cached": list(xs_cached),
        "x_teach_opt": list(x_teach),
        "hw56": list(hw56),
        "hw112": list(hw112),
        "hw224": list(hw224),
        "flat_phrases": flat_phrases,
        "flat_img_ids": flat_img_ids,
    }
    if all(t is not None for t in x_teach):
        out["x_teach"] = torch.stack(x_teach, dim=0)
    return out


def _make_dataloader(
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
    device: str,
    collate_fn,
) -> DataLoader:
    nw = max(0, int(num_workers))
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": False,
        "drop_last": False,
        "num_workers": nw,
        "pin_memory": str(device).startswith("cuda"),
        "collate_fn": collate_fn,
    }
    if nw > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def valid_feature_kd_loss(
    s_map: torch.Tensor,
    t_map: torch.Tensor,
    valid_hw: list[tuple[int, int]] | None = None,
    raw_weight: float = 0.5,
    pad_weight: float = 0.25,
) -> torch.Tensor:
    """Vectorized masked LN-MSE + Cosine + Raw MSE + `0.5x` Spatial Grad KD with configurable `pad_weight`.

    Use `pad_weight=0.25` on global-attention maps (`fpn2`, `s_fused`, `emb2`) so letterbox border tokens stay
    anchored to the teacher (preventing frozen DETR attention poisoning when `use_padding_mask=False`), and
    `pad_weight=0.10` on conv pyramid maps (`fpn1`, `fpn0`, `hr1`, `hr0`) for clean GroupNorm border statistics.
    """
    b, c_dim, h, w = s_map.shape
    s_f = s_map.float()
    t_res = F.interpolate(t_map.float(), size=(h, w), mode="bilinear", align_corners=False)

    if valid_hw is not None:
        w_mask = torch.full((b, h, w, 1), float(pad_weight), device=s_map.device, dtype=torch.float32)
        for bi, (vh, vw) in enumerate(valid_hw):
            vh_c = max(1, min(h, int(vh)))
            vw_c = max(1, min(w, int(vw)))
            w_mask[bi, :vh_c, :vw_c, :] = 1.0
    else:
        w_mask = torch.ones((b, h, w, 1), device=s_map.device, dtype=torch.float32)

    w_pix = w_mask.sum().clamp(min=1e-6)
    w_elem = w_pix * float(c_dim)

    s_bhwc = s_f.permute(0, 2, 3, 1)
    t_bhwc = t_res.permute(0, 2, 3, 1)

    cos_map = 1.0 - F.cosine_similarity(s_bhwc, t_bhwc, dim=-1, eps=1e-6)
    cos = (cos_map * w_mask.squeeze(-1)).sum() / w_pix
    raw_mse = (((s_bhwc - t_bhwc) ** 2) * w_mask).sum() / w_elem

    s_ln = F.layer_norm(s_bhwc, (c_dim,))
    t_ln = F.layer_norm(t_bhwc, (c_dim,))
    ln_mse = (((s_ln - t_ln) ** 2) * w_mask).sum() / w_elem

    if w > 1:
        gx_s = s_ln[:, :, 1:, :] - s_ln[:, :, :-1, :]
        gx_t = t_ln[:, :, 1:, :] - t_ln[:, :, :-1, :]
        wx = w_mask[:, :, 1:, :]
        grad_x = (((gx_s - gx_t) ** 2) * wx).sum() / (wx.sum().clamp(min=1e-6) * float(c_dim))
    else:
        grad_x = torch.tensor(0.0, device=s_map.device)

    if h > 1:
        gy_s = s_ln[:, 1:, :, :] - s_ln[:, :-1, :, :]
        gy_t = t_ln[:, 1:, :, :] - t_ln[:, :-1, :, :]
        wy = w_mask[:, 1:, :, :]
        grad_y = (((gy_s - gy_t) ** 2) * wy).sum() / (wy.sum().clamp(min=1e-6) * float(c_dim))
    else:
        grad_y = torch.tensor(0.0, device=s_map.device)

    return ln_mse + 0.35 * cos + raw_weight * raw_mse + 0.5 * (grad_x + grad_y)


def valid_raw_embed_loss(
    s_emb: torch.Tensor,
    t_emb: torch.Tensor,
    valid_hw: list[tuple[int, int]],
) -> torch.Tensor:
    """Raw scale+direction KD on `256`-ch `instance_embeds` (`q · instance_embeds` requires exact unnormalized scale & offset)."""
    b, _, h, w = s_emb.shape
    t_res = F.interpolate(t_emb.float(), size=(h, w), mode="bilinear", align_corners=False)
    total = torch.tensor(0.0, device=s_emb.device)
    for bi in range(b):
        vh = max(2, min(h, int(valid_hw[bi][0])))
        vw = max(2, min(w, int(valid_hw[bi][1])))
        sv = s_emb[bi, :, :vh, :vw].float()
        tv = t_res[bi, :, :vh, :vw]
        cos = 1.0 - F.cosine_similarity(sv, tv, dim=0, eps=1e-6).mean()
        total = total + (F.mse_loss(sv, tv) + 0.25 * cos)
    return total / float(max(1, b))


def forward_seg_with_embeds(
    seg_head: torch.nn.Module,
    backbone_feats: list[torch.Tensor],
    obj_queries: torch.Tensor,
    image_ids: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    prompt: torch.Tensor,
    prompt_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Run `UniversalSegmentationHead` and also return intermediate `256`-ch `instance_embeds`."""
    ehs = encoder_hidden_states
    if seg_head.cross_attend_prompt is not None:
        tgt2 = seg_head.cross_attn_norm(ehs)
        tgt2 = seg_head.cross_attend_prompt(query=tgt2, key=prompt, value=prompt, key_padding_mask=prompt_mask)[0]
        ehs = tgt2 + ehs
    pixel_embed = seg_head._embed_pixels(backbone_feats=backbone_feats, image_ids=image_ids, encoder_hidden_states=ehs)
    inst_emb = seg_head.instance_seg_head(pixel_embed)
    mask_pred = seg_head.mask_predictor(obj_queries, inst_emb) if seg_head.aux_masks else seg_head.mask_predictor(obj_queries[-1], inst_emb)
    return {
        "pred_masks": mask_pred,
        "semantic_seg": seg_head.semantic_seg_head(pixel_embed),
        "instance_embeds": inst_emb,
    }


def copy_sam3_pretrained_heads(
    model: SAM3StudentModel,
    sam3: torch.nn.Module,
    text_ckpt: str | Path,
    args: argparse.Namespace | None = None,
) -> None:
    """Populate `grounding_head` (including `UniversalSegmentationHead`), interactive heads, and `12L` text tower."""
    gh = model.grounding_head
    gh.transformer.load_state_dict(sam3.transformer.state_dict(), strict=True)
    gh.dot_prod_scoring.load_state_dict(sam3.dot_prod_scoring.state_dict(), strict=True)
    geo_sd = {k: v for k, v in sam3.geometry_encoder.state_dict().items() if not k.startswith("mask_encoder.")}
    gh.geometry_encoder.load_state_dict(geo_sd, strict=True)
    gh.segmentation_head.load_state_dict(sam3.segmentation_head.state_dict(), strict=True)

    model.prompt_encoder.load_state_dict(sam3.inst_interactive_predictor.model.sam_prompt_encoder.state_dict(), strict=True)
    model.mask_decoder.load_state_dict(sam3.inst_interactive_predictor.model.sam_mask_decoder.state_dict(), strict=True)
    model.prompt_encoder.image_embedding_size = (model.grid_size, model.grid_size)
    model.prompt_encoder.input_image_size = (model.img_size, model.img_size)
    model.prompt_encoder.mask_input_size = (4 * model.grid_size, 4 * model.grid_size)
    dms = bool(getattr(args, "dynamic_multimask_stability", False))
    model.dynamic_multimask_stability = dms
    model.mask_decoder.dynamic_multimask_via_stability = dms

    model.text_encoder.load_state_dict(torch.load(str(text_ckpt), map_location="cpu", weights_only=True), strict=True)


def enable_frozen_detr_act_ckpt(gh: torch.nn.Module) -> None:
    """Enable SAM 3's built-in encoder/decoder activation checkpointing (`7x` lower VRAM) while keeping
    weights frozen, all Dropout rates `0.0`, and `dac = False` (no 400-query O2M duplication).
    """
    for p in gh.transformer.parameters():
        p.requires_grad_(False)
    for m in gh.transformer.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
        if hasattr(m, "dropout") and isinstance(getattr(m, "dropout"), float):
            m.dropout = 0.0
    gh.transformer.decoder.dac = False
    gh.transformer.train()


def init_vision_trunk(model: SAM3StudentModel, data_dir: Path, warmstart_v2_ckpt: str = "") -> None:
    """Initialize `VisionTrunk` from `v2` warmstart (optional), `efficientvit_sam_l1.pt`, or `convnext_base_w_laion2b.pt`."""
    if warmstart_v2_ckpt and Path(warmstart_v2_ckpt).exists():
        ck_raw = torch.load(warmstart_v2_ckpt, map_location="cpu", weights_only=False)
        ck_v2 = ck_raw["state_dict"]
        body_sd = {k[len("image_encoder.backbone."):]: v for k, v in ck_v2.items() if k.startswith("image_encoder.backbone.")}
        model.trunk.body.load_state_dict(body_sd, strict=True)
        cur_neck_sd = model.neck.state_dict()
        neck_sd = {
            k[len("neck."):]: v
            for k, v in ck_v2.items()
            if k.startswith("neck.")
            and k[len("neck."):] in cur_neck_sd
            and tuple(v.shape) == tuple(cur_neck_sd[k[len("neck."):]].shape)
        }
        model.neck.load_state_dict(neck_sd, strict=False)
        pe_sd = {k[len("prompt_encoder."):]: v for k, v in ck_v2.items() if k.startswith("prompt_encoder.")}
        md_sd = {k[len("mask_decoder."):]: v for k, v in ck_v2.items() if k.startswith("mask_decoder.")}
        if pe_sd and md_sd:
            model.prompt_encoder.load_state_dict(pe_sd, strict=True)
            model.mask_decoder.load_state_dict(md_sd, strict=True)
            model.prompt_encoder.image_embedding_size = (model.grid_size, model.grid_size)
            model.prompt_encoder.input_image_size = (model.img_size, model.img_size)
            model.prompt_encoder.mask_input_size = (4 * model.grid_size, 4 * model.grid_size)
            dms = bool(ck_raw.get("dynamic_multimask_stability", False))
            model.dynamic_multimask_stability = dms
            model.mask_decoder.dynamic_multimask_via_stability = dms
        print(f"Warm-started VisionTrunk + neck ({len(neck_sd)} tensors) + interactive decoder from {warmstart_v2_ckpt}", flush=True)
        return

    if model.backbone_name == "efficientvit_l1":
        raw = torch.load(data_dir / "checkpoints" / "efficientvit_sam_l1.pt", map_location="cpu", weights_only=False)
        sd = raw.get("state_dict", raw)
        body_sd = {k[len("image_encoder.backbone."):]: v for k, v in sd.items() if k.startswith("image_encoder.backbone.")}
        model.trunk.body.load_state_dict(body_sd, strict=True)
        print("Initialized EfficientViT-L1 trunk from efficientvit_sam_l1.pt", flush=True)
    elif model.backbone_name == "convnext_base_w":
        cn_path = data_dir / "checkpoints" / "convnext_base_w_laion2b.pt"
        if not cn_path.exists():
            raise FileNotFoundError(f"Missing cached OpenCLIP ConvNeXt trunk: {cn_path}")
        sd = torch.load(cn_path, map_location="cpu", weights_only=False)
        model.trunk.body.load_state_dict(sd, strict=True)
        print(f"Initialized OpenCLIP ConvNeXt-Base trunk from {cn_path}", flush=True)


class _BNCalibZipDataset(_PIDSafeZipDataset):
    """Lightweight student-only `(x_s)` dataset for post-training exact cumulative `BatchNorm` recalibration."""

    def __init__(self, zip_path: str | Path, imgs: list[str], img_size: int = 896):
        super().__init__(zip_path)
        self.imgs = imgs
        self.img_size = int(img_size)

    def __len__(self) -> int:
        return len(self.imgs)

    def __getitem__(self, idx: int) -> torch.Tensor:
        rgb = self._get_reader().read_rgb(self.imgs[idx % len(self.imgs)])
        x_s, _, _ = preprocess_letterbox(rgb, img_size=self.img_size)
        return x_s


def _extract_student_batch_tensor(batch: Any) -> torch.Tensor:
    if isinstance(batch, torch.Tensor):
        return batch
    if isinstance(batch, dict):
        return batch["x_s"] if "x_s" in batch else next(v for v in batch.values() if isinstance(v, torch.Tensor))
    if isinstance(batch, tuple | list):
        return batch[0]
    raise TypeError(f"Unsupported batch type for BN recalibration: {type(batch)!r}")


def recalibrate_bn_stats(
    model: torch.nn.Module,
    loader: Any,
    device: str,
    max_batches: int = 32,
) -> int:
    """Recompute exact cumulative (`momentum=None`) `BatchNorm` running stats in FP32 and sync across DDP ranks."""
    target = getattr(model, "trunk", model)
    bn_mods = [
        m for m in target.modules()
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.track_running_stats
    ]
    if not bn_mods or max_batches <= 0:
        return 0

    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    rank = dist.get_rank() if is_dist else 0
    n_seen = 0

    if rank == 0:
        was_training = {m: m.training for m in target.modules()}
        had_freeze = hasattr(target, "_freeze_bn")
        prev_freeze = bool(getattr(target, "_freeze_bn", False))
        orig_momenta = {m: m.momentum for m in bn_mods}
        saved_stats = [
            (
                m.running_mean.detach().clone() if m.running_mean is not None else None,
                m.running_var.detach().clone() if m.running_var is not None else None,
                m.num_batches_tracked.detach().clone() if m.num_batches_tracked is not None else None,
            )
            for m in bn_mods
        ]
        try:
            if had_freeze:
                target._freeze_bn = False
            # Keep non-BN layers (e.g. DropPath / Dropout) in eval mode while enabling exact cumulative BN updates
            target.eval()
            for m in bn_mods:
                m.reset_running_stats()
                m.momentum = None
                m.train(True)

            with torch.no_grad(), _fp32_ctx(device):
                for bi, batch in enumerate(loader):
                    if bi >= max_batches:
                        break
                    x = _extract_student_batch_tensor(batch).to(device).float()
                    target(x)
                    n_seen += 1

            if n_seen == 0:
                for m, (rm, rv, nbt) in zip(bn_mods, saved_stats):
                    if rm is not None and m.running_mean is not None:
                        m.running_mean.copy_(rm)
                    if rv is not None and m.running_var is not None:
                        m.running_var.copy_(rv)
                    if nbt is not None and m.num_batches_tracked is not None:
                        m.num_batches_tracked.copy_(nbt)
        finally:
            for m, mom in orig_momenta.items():
                m.momentum = mom
            for m, mode in was_training.items():
                torch.nn.Module.train(m, mode)
            if had_freeze:
                target._freeze_bn = prev_freeze

    if is_dist:
        cnt_t = torch.tensor([n_seen], dtype=torch.int32, device=device)
        dist.broadcast(cnt_t, src=0)
        n_seen = int(cnt_t.item())
        for m in bn_mods:
            for buf in (m.running_mean, m.running_var, m.num_batches_tracked):
                if buf is not None:
                    if buf.device != torch.device(device):
                        tmp = buf.data.to(device)
                        dist.broadcast(tmp, src=0)
                        buf.data.copy_(tmp.to(buf.device))
                    else:
                        dist.broadcast(buf.data, src=0)
    return n_seen


def save_student_ckpt(model: SAM3StudentModel, out_path: str | Path, extra_meta: dict | None = None) -> None:
    bf16_sd = {
        k: (v.detach().to(torch.bfloat16).cpu() if (v.is_floating_point() and v.ndim >= 2) else v.detach().cpu())
        for k, v in model.state_dict().items()
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": "SAM3StudentModel",
        "backbone_name": model.backbone_name,
        "neck_variant": getattr(model, "neck_variant", "dual"),
        "img_size": model.img_size,
        "num_enc_layers": 6,
        "num_dec_layers": 6,
        "use_padding_mask": model.use_padding_mask,
        "dynamic_multimask_stability": bool(getattr(model, "dynamic_multimask_stability", False)),
        "state_dict": bf16_sd,
    }
    if extra_meta:
        payload.update(extra_meta)
    torch.save(payload, p)
    print(f"Saved BF16 student checkpoint to {p}", flush=True)


def _cuda_supports_hw_bf16() -> bool:
    """Use `model.cuda_supports_hw_bf16()` when available (sm_80+ native BF16; Volta sm_70 -> FP16)."""
    fn = getattr(model_mod, "cuda_supports_hw_bf16", None)
    if fn is not None:
        return bool(fn())
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def _get_concept_highres_modules(neck: torch.nn.Module) -> list[torch.nn.Module]:
    """Return high-resolution concept FPN modules for either `DualPyramidNeck` or `SharedLitePyramidNeck`."""
    if hasattr(neck, "concept_highres_modules"):
        return list(neck.concept_highres_modules())
    if hasattr(neck, "cfpn1_out"):
        return [
            neck.cfpn1_lat, neck.cfpn1_top, neck.cfpn1_norm, neck.cfpn1_out,
            neck.cfpn0_lat, neck.cfpn0_top, neck.cfpn0_norm, neck.cfpn0_out,
        ]
    mods: list[torch.nn.Module] = [
        neck.lat_s1, neck.top_p1, neck.norm_p1,
        neck.lat_s0, neck.top_p0, neck.norm_p0,
        neck.cfpn1_proj, neck.cfpn0_proj,
    ]
    if getattr(neck, "has_s0", False) and hasattr(neck, "s0_edge"):
        mods.append(neck.s0_edge)
    return mods


def _get_seg_cal_neck_modules(model: SAM3StudentModel, args: argparse.Namespace) -> list[torch.nn.Module]:
    """Select trainable high-res neck modules for `--only_seg_head` / `--only_concept_highres`.

    When `neck_variant == "shared_lite"` and `--warmstart_v2_ckpt` is set, use `concept_proj_modules()`
    (`[cfpn1_proj, cfpn0_proj]`, 98K params) so the `v2`-trained shared interactive stem stays 100% locked.
    """
    neck = model.neck
    if getattr(model, "neck_variant", "dual") == "shared_lite" and bool(getattr(args, "warmstart_v2_ckpt", "")):
        if hasattr(neck, "concept_proj_modules"):
            return list(getattr(neck, "concept_proj_modules", neck.concept_highres_modules)())
        if hasattr(neck, "cfpn1_proj") and hasattr(neck, "cfpn0_proj"):
            return [neck.cfpn1_proj, neck.cfpn0_proj]
        return list(getattr(neck, "concept_proj_modules", neck.concept_highres_modules)())
    return _get_concept_highres_modules(neck)


def _get_interactive_modules(model: SAM3StudentModel) -> list[torch.nn.Module]:
    """Return interactive-only trainable modules (0.00% grounding drift) for both `dual` and `shared_lite` necks."""
    neck = model.neck
    if hasattr(neck, "interactive_modules"):
        return [*neck.interactive_modules(), model.prompt_encoder, model.mask_decoder]
    if hasattr(neck, "cfpn1_out"):
        mods: list[torch.nn.Module] = [
            neck.int_proj,
            neck.lat_s1, neck.top_p1, neck.norm_p1, neck.hr1,
            neck.lat_s0, neck.top_p0, neck.norm_p0, neck.hr0,
            model.prompt_encoder, model.mask_decoder,
        ]
        if getattr(neck, "has_s0", False) and hasattr(neck, "s0_edge"):
            mods.append(neck.s0_edge)
        return mods
    return [neck.int_proj, neck.hr1, neck.hr0, model.prompt_encoder, model.mask_decoder]


def get_readout_modules(model: SAM3StudentModel) -> list[torch.nn.Module]:
    """Return DETR presence + dot-product readout modules (`~1.31M` params) for `--tune_readout`."""
    gh = model.grounding_head
    dec = gh.transformer.decoder
    return [
        m
        for m in (
            getattr(dec, "presence_token", None),
            getattr(dec, "presence_token_out_norm", None),
            getattr(dec, "presence_token_head", None),
            getattr(gh, "dot_prod_scoring", None),
        )
        if m is not None
    ]


def setup_readout_tuning(model: SAM3StudentModel) -> tuple[list[torch.nn.Parameter], list[torch.Tensor]]:
    """Unfreeze DETR readout modules (`0.0` dropout) and snapshot `theta_init` for L2 anchor regularization."""
    readout_params: list[torch.nn.Parameter] = []
    seen_ids: set[int] = set()
    for mod in get_readout_modules(model):
        for sub in mod.modules():
            if isinstance(sub, torch.nn.Dropout):
                sub.p = 0.0
        for p in mod.parameters():
            if id(p) not in seen_ids:
                seen_ids.add(id(p))
                p.requires_grad_(True)
                readout_params.append(p)
    theta_init = [p.detach().float().clone() for p in readout_params]
    return readout_params, theta_init


def compute_readout_anchor_loss(
    readout_params: list[torch.nn.Parameter],
    theta_init: list[torch.Tensor],
    anchor_w: float = 100.0,
) -> torch.Tensor:
    """Compute `anchor_w * mean((theta - theta_init)**2)` over all tuned readout parameters."""
    if not readout_params or anchor_w <= 0.0:
        dev = readout_params[0].device if readout_params else "cpu"
        return torch.tensor(0.0, device=dev)
    sq_sum = torch.tensor(0.0, device=readout_params[0].device, dtype=torch.float32)
    n_elem = 0
    for p, p0 in zip(readout_params, theta_init):
        ref = p0 if p0.device == p.device else p0.to(device=p.device, dtype=torch.float32)
        sq_sum = sq_sum + (p.float() - ref).pow(2).sum()
        n_elem += p.numel()
    return float(anchor_w) * (sq_sum / float(max(1, n_elem)))


def logit_kd_bce(z_s: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
    """50/50 combination of exact probability BCE (`T=1`) and dark-knowledge softened logit BCE (`T=2`)."""
    l1 = F.binary_cross_entropy_with_logits(z_s, torch.sigmoid(z_t))
    l2 = 4.0 * F.binary_cross_entropy_with_logits(0.5 * z_s, torch.sigmoid(0.5 * z_t))
    return 0.5 * (l1 + l2)


def _giou_matrix_np(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """Exact numpy equivalent of `generalized_box_iou(b1, b2)` for `(Q, 4)` vs `(K, 4)` xyxy boxes."""
    lt = np.maximum(b1[:, None, :2], b2[None, :, :2])
    rb = np.minimum(b1[:, None, 2:], b2[None, :, 2:])
    wh = np.maximum(rb - lt, 0.0)
    inter = wh[..., 0] * wh[..., 1]
    a1 = np.maximum(b1[:, 2] - b1[:, 0], 0.0) * np.maximum(b1[:, 3] - b1[:, 1], 0.0)
    a2 = np.maximum(b2[:, 2] - b2[:, 0], 0.0) * np.maximum(b2[:, 3] - b2[:, 1], 0.0)
    union = a1[:, None] + a2[None, :] - inter
    iou = inter / np.maximum(union, 1e-7)
    enc_lt = np.minimum(b1[:, None, :2], b2[None, :, :2])
    enc_rb = np.maximum(b1[:, None, 2:], b2[None, :, 2:])
    enc_wh = np.maximum(enc_rb - enc_lt, 0.0)
    enc_area = enc_wh[..., 0] * enc_wh[..., 1]
    return iou - (enc_area - union) / np.maximum(enc_area, 1e-7)


def smooth_grounding_loss(
    z_pres_s: torch.Tensor,
    z_cond_s: torch.Tensor,
    box_s: torch.Tensor,
    hs_s: torch.Tensor,
    z_pres_t: torch.Tensor,
    z_cond_t: torch.Tensor,
    box_t: torch.Tensor,
    hs_t: torch.Tensor,
    precomputed: dict[str, Any] | None = None,
    return_tensor_score: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None, float | torch.Tensor, str]:
    """Cliff-free factorized grounding KD returning `(loss, (s_idx, t_matched, w_norm, pair_iou) | None, max_joint_s, tag)`.

    When `precomputed` is provided (from `batch_smooth_grounding_loss`), runs with zero per-prompt
    CUDA-to-CPU sync stalls (`cand`, Hungarian matching, `w_gate`, `pair_iou`, and branchless `neg_mask` all sync-free).
    """
    from sam3.model.box_ops import generalized_box_iou

    l_pres = 2.0 * logit_kd_bce(z_pres_s, z_pres_t)
    pres_s = z_pres_s.sigmoid()
    cond_s = z_cond_s.sigmoid()
    joint_s = (pres_s * cond_s).clamp(1e-5, 1.0 - 1e-5)

    pres_t = z_pres_t.sigmoid()
    cond_t = z_cond_t.sigmoid()
    joint_t = pres_t * cond_t

    if precomputed is not None:
        tag = precomputed["tag"]
        if tag in ("pos", "soft_pos"):
            cand = torch.as_tensor(precomputed["cand"], device=box_s.device, dtype=torch.long)
            s_idx = torch.as_tensor(precomputed["row_ind"], device=box_s.device, dtype=torch.long)
            t_idx = torch.as_tensor(precomputed["col_ind"], device=box_s.device, dtype=torch.long)
            w_gate: float | torch.Tensor = precomputed["w_gate"]
            tb = box_t[cand]
            ztc = z_cond_t[cand]
        else:
            cand = None
            s_idx = None
            t_idx = None
            w_gate = 0.0
    else:
        cand = torch.nonzero(joint_t > 0.12, as_tuple=False).squeeze(-1)
        if cand.numel() > 32:
            cand = cand[torch.topk(joint_t[cand], k=32).indices]
        pres_t_val = float(pres_t.item())
        if cand.numel() > 0 and pres_t_val > 0.12:
            tb = box_t[cand]
            tc = cond_t[cand]
            ztc = z_cond_t[cand]
            with torch.no_grad():
                cost_l1 = torch.cdist(box_s, tb, p=1)
                cost_giou = -generalized_box_iou(box_s, tb)
                cost_cls = (cond_s.unsqueeze(1) - tc.unsqueeze(0)).abs()
                row_ind, col_ind = linear_sum_assignment((2.0 * cost_l1 + cost_giou + cost_cls).cpu().numpy())
            s_idx = torch.as_tensor(row_ind, device=box_s.device, dtype=torch.long)
            t_idx = torch.as_tensor(col_ind, device=box_s.device, dtype=torch.long)
            w_gate = float(joint_t[cand].max().clamp(0.10, 1.0).item())
            tag = "pos" if w_gate >= 0.30 else "soft_pos"
        elif pres_t_val < 0.12:
            tag = "neg"
            s_idx = None
            t_idx = None
            w_gate = 0.0
        else:
            tag = "ambig"
            s_idx = None
            t_idx = None
            w_gate = 0.0

    if tag in ("pos", "soft_pos") and cand is not None and s_idx is not None and t_idx is not None:
        w_pair = joint_t[cand][t_idx].clamp(0.05, 1.0)
        w_norm = w_pair / w_pair.sum().clamp(min=1e-5)

        l_l1 = ((box_s[s_idx] - tb[t_idx]).abs().sum(dim=-1) * w_norm).sum()
        giou_diag = torch.diag(generalized_box_iou(box_s[s_idx], tb[t_idx]))
        l_giou = ((1.0 - giou_diag) * w_norm).sum()

        # Branchless matched pair IoU + GPU negative suppression (zero `.any()` / `nonzero()` CUDA syncs):
        # Gate positive score KD on matched `pair_iou >= 0.25` (with graceful fallback when all pairs `< 0.25`),
        # and suppress unmatched student queries except those overlapping (`IoU > 0.5`) an unmatched soft teacher box.
        with torch.no_grad():
            bs_m, bt_m = box_s[s_idx], tb[t_idx]
            p_lt = torch.maximum(bs_m[:, :2], bt_m[:, :2])
            p_rb = torch.minimum(bs_m[:, 2:], bt_m[:, 2:])
            p_wh = (p_rb - p_lt).clamp(min=0.0)
            p_inter = p_wh[:, 0] * p_wh[:, 1]
            pa_s = (bs_m[:, 2] - bs_m[:, 0]).clamp(min=0.0) * (bs_m[:, 3] - bs_m[:, 1]).clamp(min=0.0)
            pa_t = (bt_m[:, 2] - bt_m[:, 0]).clamp(min=0.0) * (bt_m[:, 3] - bt_m[:, 1]).clamp(min=0.0)
            pair_iou = p_inter / (pa_s + pa_t - p_inter).clamp(min=1e-6)

            iou_keep = (pair_iou >= 0.25).float()
            w_pos_raw = w_pair * iou_keep
            has_valid_iou = (iou_keep.sum() > 0.5).float()
            w_pos_eff = has_valid_iou * (w_pos_raw / w_pos_raw.sum().clamp(min=1e-5)) + (1.0 - has_valid_iou) * (w_norm * 0.25)

            neg_mask = torch.ones(cond_s.shape[0], dtype=torch.bool, device=box_s.device)
            neg_mask[s_idx] = False
            in_cand = torch.zeros(joint_t.shape[0], dtype=torch.bool, device=box_s.device)
            in_cand[cand] = True
            soft_t = ((joint_t >= 0.05) | (cond_t >= 0.15)) & (~in_cand)
            inter_lt = torch.maximum(box_s[:, None, :2], box_t[None, :, :2])
            inter_rb = torch.minimum(box_s[:, None, 2:], box_t[None, :, 2:])
            inter_wh = (inter_rb - inter_lt).clamp(min=0.0)
            inter = inter_wh[..., 0] * inter_wh[..., 1]
            a1 = (box_s[:, 2] - box_s[:, 0]).clamp(min=0.0) * (box_s[:, 3] - box_s[:, 1]).clamp(min=0.0)
            a2 = (box_t[:, 2] - box_t[:, 0]).clamp(min=0.0) * (box_t[:, 3] - box_t[:, 1]).clamp(min=0.0)
            iou_mat = inter / (a1[:, None] + a2[None, :] - inter).clamp(min=1e-6)
            max_soft_iou = (iou_mat * soft_t.unsqueeze(0).float()).max(dim=1).values
            neg_mask = neg_mask & (max_soft_iou <= 0.5)

        # Per-matched-query conditional logit KD (T=1 + T=2), gated on `pair_iou >= 0.25`
        zs_m, zt_m = z_cond_s[s_idx], ztc[t_idx]
        lp_vec = 0.5 * (
            F.binary_cross_entropy_with_logits(zs_m, torch.sigmoid(zt_m), reduction="none")
            + 4.0 * F.binary_cross_entropy_with_logits(0.5 * zs_m, torch.sigmoid(0.5 * zt_m), reduction="none")
        )
        l_pos = (lp_vec * w_pos_eff).sum()

        l_neg = (((cond_s ** 2) * F.softplus(z_cond_s)) * neg_mask.float()).sum() / float(max(4, s_idx.numel()))

        t_matched = cand[t_idx]
        if hs_s.ndim == 3 and hs_t.ndim == 3:
            l_q = ((hs_s[:, s_idx] - hs_t[:, t_matched]).pow(2).mean(dim=(0, -1)) * w_norm).sum()
        else:
            l_q = ((hs_s[s_idx] - hs_t[t_matched]).pow(2).mean(dim=-1) * w_norm).sum()
        l_obj = 2.0 * l_l1 + 1.0 * l_giou + 1.5 * l_pos + 0.5 * l_neg + 0.5 * l_q
        score_out: float | torch.Tensor = joint_s[s_idx].max().detach() if return_tensor_score else float(joint_s[s_idx].max().item())
        return l_pres + w_gate * l_obj, (s_idx, t_matched, w_norm, pair_iou), score_out, tag

    if tag == "neg":
        top5_js = (cond_s.detach() * pres_s).clamp(1e-5, 1.0 - 1e-5).topk(5).values
        top5_jt = joint_t.topk(5).values.clamp(1e-5, 1.0 - 1e-5)
        l_fp = 0.6 * F.binary_cross_entropy(top5_js, top5_jt)
        score_out = joint_s.max().detach() if return_tensor_score else float(joint_s.max().item())
        return l_pres + l_fp, None, score_out, "neg"

    score_out = joint_s.max().detach() if return_tensor_score else float(joint_s.max().item())
    return l_pres, None, score_out, "ambig"


def batch_smooth_grounding_loss(
    z_pres_s: torch.Tensor,
    z_cond_s: torch.Tensor,
    bx_s: torch.Tensor,
    hs_s_top2: torch.Tensor,
    z_pres_t: torch.Tensor,
    z_cond_t: torch.Tensor,
    bx_t: torch.Tensor,
    hs_t_top2: torch.Tensor,
) -> tuple[
    torch.Tensor,
    dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    list[torch.Tensor],
    list[torch.Tensor],
]:
    """Batched grounding KD over all `n_tot` prompts with ONE packed D2H transfer and zero per-prompt CUDA syncs."""
    n_tot = int(z_pres_s.shape[0])
    q_dim = int(bx_s.shape[1])

    with torch.no_grad():
        pres_t_all = z_pres_t.sigmoid()
        cond_t_all = z_cond_t.sigmoid()
        joint_t_all = pres_t_all.unsqueeze(1) * cond_t_all
        cond_s_all = z_cond_s.sigmoid()
        # Single packed D2H transfer across all n_tot prompts (bx_s[0:4], bx_t[4:8], cond_s[8], cond_t[9], joint_t[10], pres_t[11])
        pack = torch.cat(
            [
                bx_s,
                bx_t,
                cond_s_all.unsqueeze(-1),
                cond_t_all.unsqueeze(-1),
                joint_t_all.unsqueeze(-1),
                pres_t_all.view(n_tot, 1, 1).expand(n_tot, q_dim, 1),
            ],
            dim=-1,
        ).detach().cpu().numpy()

    pre_list: list[dict[str, Any]] = []
    for qi in range(n_tot):
        p_q = pack[qi]
        pres_t_val = float(p_q[0, 11])
        jt = p_q[:, 10]
        cand = np.flatnonzero(jt > 0.12)
        if cand.size > 32:
            top_ord = np.argpartition(-jt[cand], 32)[:32]
            top_ord = top_ord[np.argsort(-jt[cand[top_ord]])]
            cand = cand[top_ord]
        if cand.size > 0 and pres_t_val > 0.12:
            bs_np = p_q[:, 0:4]
            tb_np = p_q[cand, 4:8]
            cs_np = p_q[:, 8]
            tc_np = p_q[cand, 9]
            cost_l1 = np.abs(bs_np[:, None, :] - tb_np[None, :, :]).sum(axis=-1)
            cost_giou = -_giou_matrix_np(bs_np, tb_np)
            cost_cls = np.abs(cs_np[:, None] - tc_np[None, :])
            row_ind, col_ind = linear_sum_assignment(2.0 * cost_l1 + cost_giou + cost_cls)
            w_gate = float(np.clip(jt[cand].max(), 0.10, 1.0))
            tag = "pos" if w_gate >= 0.30 else "soft_pos"
            pre_list.append(
                {
                    "tag": tag,
                    "cand": cand,
                    "row_ind": row_ind,
                    "col_ind": col_ind,
                    "w_gate": w_gate,
                }
            )
        elif pres_t_val < 0.12:
            pre_list.append({"tag": "neg"})
        else:
            pre_list.append({"tag": "ambig"})

    l_grd = torch.tensor(0.0, device=bx_s.device)
    match_by_q: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    pos_scores: list[torch.Tensor] = []
    neg_scores: list[torch.Tensor] = []
    for qi in range(n_tot):
        lq, m_tup, mp_t, tag = smooth_grounding_loss(
            z_pres_s[qi], z_cond_s[qi], bx_s[qi], hs_s_top2[:, qi],
            z_pres_t[qi], z_cond_t[qi], bx_t[qi], hs_t_top2[:, qi],
            precomputed=pre_list[qi],
            return_tensor_score=True,
        )
        l_grd = l_grd + lq
        if m_tup is not None:
            match_by_q[qi] = m_tup
        if tag == "pos" and isinstance(mp_t, torch.Tensor):
            pos_scores.append(mp_t)
        elif tag == "neg" and isinstance(mp_t, torch.Tensor):
            neg_scores.append(mp_t)
    return l_grd / float(max(1, n_tot)), match_by_q, pos_scores, neg_scores


def weighted_valid_mask_loss(
    logits: torch.Tensor,
    target_logits: torch.Tensor,
    target_bin: torch.Tensor,
    weights: torch.Tensor,
    nh: int,
    nw: int,
) -> torch.Tensor:
    """Per-instance `w_m`-weighted `BCE + 0.5*soft_BCE + Dice + 0.4*boundary_BCE` inside `[:nh, :nw]`."""
    k_n = int(logits.shape[0])
    lg = logits[:, :, :nh, :nw].float().reshape(k_n, nh * nw)
    tb = target_bin[:, :, :nh, :nw].float().reshape(k_n, nh * nw)
    ts = torch.sigmoid(target_logits[:, :, :nh, :nw].float()).reshape(k_n, nh * nw)
    w = (weights.float() / weights.float().sum().clamp(min=1e-6)).reshape(k_n)

    bce_k = (
        F.binary_cross_entropy_with_logits(lg, tb, reduction="none").mean(dim=1)
        + 0.5 * F.binary_cross_entropy_with_logits(lg, ts, reduction="none").mean(dim=1)
    )
    pr = lg.sigmoid()
    inter = (pr * tb).sum(dim=1)
    denom = pr.sum(dim=1) + tb.sum(dim=1)
    dice_k = 1.0 - (2.0 * inter + 1e-5) / (denom + 1e-5)

    lg_4d = lg.reshape(k_n, 1, nh, nw)
    tb_4d = tb.reshape(k_n, 1, nh, nw)
    dil = F.max_pool2d(tb_4d, kernel_size=3, stride=1, padding=1)
    ero = -F.max_pool2d(-tb_4d, kernel_size=3, stride=1, padding=1)
    bnd = ((dil - ero) > 0.5).float()
    bnd_cnt = bnd.flatten(1).sum(dim=1)
    px_bce = F.binary_cross_entropy_with_logits(lg_4d, tb_4d, reduction="none")
    bnd_bce_k = torch.where(
        bnd_cnt > 0.5,
        (px_bce * bnd).flatten(1).sum(dim=1) / bnd_cnt.clamp(min=1.0),
        torch.zeros_like(bnd_cnt),
    )
    return ((bce_k + dice_k + 0.4 * bnd_bce_k) * w).sum()


def iou_gated_inst_seg_loss(
    pm_s_q: torch.Tensor,
    tm_t_q: torch.Tensor,
    match_tuple: tuple[torch.Tensor, ...],
    vh_m: int,
    vw_m: int,
    iou_thr: float = 0.25,
    max_k: int = 8,
) -> torch.Tensor:
    """`w_m`-weighted instance mask KD gated on matched `pair_iou >= 0.25` (with finite fallback if all `< 0.25`)."""
    if len(match_tuple) >= 4:
        s_i, t_orig_i, w_m, pair_iou = match_tuple[:4]
    else:
        s_i, t_orig_i, w_m = match_tuple[:3]
        pair_iou = torch.ones_like(w_m)

    keep = pair_iou >= float(iou_thr)
    if bool(keep.any().item()):
        s_cand = s_i[keep]
        t_cand = t_orig_i[keep]
        w_cand = w_m[keep]
        scale = 1.0
    else:
        # Graceful fallback when all matched boxes have IoU < 0.25: supervise single best-IoU pair softly so grads stay finite
        best_k = (w_m * pair_iou.clamp(min=0.05)).argmax().unsqueeze(0)
        s_cand = s_i[best_k]
        t_cand = t_orig_i[best_k]
        w_cand = torch.ones(1, device=pm_s_q.device, dtype=torch.float32)
        scale = float(pair_iou[best_k].clamp(min=0.05, max=float(iou_thr)).item())

    k_cap = min(int(max_k), int(s_cand.numel()))
    if int(s_cand.numel()) > k_cap:
        top_ord = torch.argsort(w_cand, descending=True)[:k_cap]
        s_sel, t_sel, w_sel = s_cand[top_ord], t_cand[top_ord], w_cand[top_ord]
    else:
        s_sel, t_sel, w_sel = s_cand, t_cand, w_cand

    tm_sub = tm_t_q[t_sel].unsqueeze(1)
    sm_sub = pm_s_q[s_sel].unsqueeze(1)
    return scale * weighted_valid_mask_loss(sm_sub, tm_sub, (tm_sub > 0.0).float(), w_sel, vh_m, vw_m)


def run_phase_pyramid(
    args: argparse.Namespace,
    model: SAM3StudentModel,
    sam3: torch.nn.Module,
    proc,
    data_dir: Path,
    device: str,
    amp_dtype: torch.dtype,
    rank: int = 0,
    world_size: int = 1,
) -> None:
    """Phase 1: Batched valid-region Dual-Pyramid KD (`[fpn0, fpn1, fpn2]` + `[hr0, hr1, emb2]`)."""
    no_mem = sam3.inst_interactive_predictor.model.no_mem_embed.detach().view(1, 256, 1, 1)

    for p in model.parameters():
        p.requires_grad_(False)
    for mod in (model.text_encoder, model.grounding_head, model.prompt_encoder, model.mask_decoder):
        mod.eval()

    if args.only_concept_highres:
        model.trunk.eval()
        model.neck.eval()
        hr_mods = _get_seg_cal_neck_modules(model, args)
        for m in hr_mods:
            m.train()
            for p in m.parameters():
                p.requires_grad_(True)
    else:
        model.trunk.train()
        model.trunk.set_freeze_bn(bool(args.freeze_bn))
        model.neck.train()
        for p in (*model.trunk.parameters(), *model.neck.parameters()):
            p.requires_grad_(True)

    use_student_amp = _use_student_amp(args, device)
    scaler = _make_grad_scaler(device, amp_dtype, use_student_amp)
    trunk_bn_trained = (not args.only_concept_highres) and (not args.freeze_bn)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(warmup_steps=min(200, max(20, args.steps // 10)), total_steps=args.steps))

    coco_tr = json.loads((data_dir / "datasets" / "annotations" / "instances_train2017.json").read_text())
    imgs = [f"train2017/{im['file_name']}" for im in coco_tr["images"]]
    random.Random(42).shuffle(imgs)

    bs = args.batch_size
    teacher_res = int(getattr(proc, "resolution", 1008))
    zip_path = data_dir / "datasets" / "train2017.zip"
    ds = PyramidZipDataset(
        zip_path=zip_path,
        imgs=imgs,
        steps=args.steps,
        batch_size=bs,
        img_size=model.img_size,
        teacher_resolution=teacher_res,
        rank=rank,
        world_size=world_size,
        teacher_cache_dir=getattr(args, "teacher_cache_dir", ""),
    )
    loader = _make_dataloader(ds, batch_size=bs, num_workers=args.num_workers, device=device, collate_fn=_collate_pyramid)
    bn_cal_loader = (
        DataLoader(_BNCalibZipDataset(zip_path, imgs[:512], img_size=model.img_size), batch_size=max(4, min(8, bs * 2)), shuffle=False, num_workers=0)
        if trunk_bn_trained
        else None
    )
    non_block = str(device).startswith("cuda")

    if rank == 0:
        print(
            f"[Phase: pyramid] backbone={model.backbone_name} only_cfpn_hr={args.only_concept_highres} "
            f"student_amp={use_student_amp} cache={bool(ds.teacher_cache.enabled)} "
            f"bs={bs}x{world_size} workers={args.num_workers} steps={args.steps}...",
            flush=True,
        )
    run_loss_t = torch.tensor(0.0, device=device)
    n_acc = 0
    t_last = time.perf_counter()
    n_stepped = 0

    for step, batch in enumerate(loader, start=1):
        x_t = batch["x_s"].to(device, non_blocking=non_block)
        hw56, hw112, hw224 = batch["hw56"], batch["hw112"], batch["hw224"]

        with torch.no_grad(), _amp_ctx(device, amp_dtype):
            bb_out = forward_or_cached_teacher_batch(sam3, batch, device, non_block=non_block)
            t_cfpn = [f.float() for f in bb_out["backbone_fpn"]]
            t_sam2 = [f.float() for f in bb_out["sam2_backbone_out"]["backbone_fpn"]]
            t_emb2 = t_sam2[2] + no_mem.float()

        x_in = x_t if use_student_amp else x_t.float()
        with _student_ctx(device, amp_dtype, use_student_amp):
            if args.only_concept_highres:
                with torch.no_grad():
                    bb = model.trunk(x_in)
                    p2_mid, fpn2 = model.neck.encode_p2(bb)
                cfpn = model.neck.encode_concept(bb, p2_mid, fpn2)
                emb2, hr0, hr1 = None, None, None
            else:
                cfpn, emb2, (hr0, hr1) = model.encode_vision(x_in)

        with _fp32_ctx(device):
            if args.only_concept_highres:
                loss = (
                    valid_feature_kd_loss(cfpn[1], t_cfpn[1], hw112, pad_weight=0.10)
                    + valid_feature_kd_loss(cfpn[0], t_cfpn[0], hw224, pad_weight=0.10)
                )
            else:
                assert emb2 is not None and hr0 is not None and hr1 is not None
                loss = (
                    1.5 * valid_feature_kd_loss(cfpn[2], t_cfpn[2], hw56, pad_weight=0.25)
                    + 0.75 * valid_feature_kd_loss(cfpn[1], t_cfpn[1], hw112, pad_weight=0.10)
                    + 0.75 * valid_feature_kd_loss(cfpn[0], t_cfpn[0], hw224, pad_weight=0.10)
                    + 0.75 * valid_feature_kd_loss(emb2, t_emb2, hw56, pad_weight=0.25)
                    + 0.4 * valid_feature_kd_loss(hr1, t_sam2[1], hw112, pad_weight=0.10)
                    + 0.4 * valid_feature_kd_loss(hr0, t_sam2[0], hw224, pad_weight=0.10)
                )

        stepped, _ = _backward_and_step(loss, opt, scaler, trainable, device, world_size)
        if stepped:
            n_stepped += 1
        sched.step()
        run_loss_t = run_loss_t + loss.detach()
        n_acc += 1

        if rank == 0 and (step == 1 or step % 100 == 0 or step == args.steps):
            dt = (time.perf_counter() - t_last) / float(max(1, n_acc))
            print(
                f"[pyramid] Step {step}/{args.steps} | lr={sched.get_last_lr()[0]:.2e} | "
                f"loss={float(run_loss_t.item()) / n_acc:.4f} | stepped={n_stepped}/{step} | {dt:.2f}s/step",
                flush=True,
            )
            run_loss_t.zero_()
            n_acc = 0
            t_last = time.perf_counter()

        if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
            if trunk_bn_trained and bn_cal_loader is not None:
                recalibrate_bn_stats(model, bn_cal_loader, device, max_batches=32)
            if rank == 0:
                save_student_ckpt(model, _step_ckpt_path(args.out_ckpt, step), {"phase": "pyramid", "steps": step})

    if trunk_bn_trained and bn_cal_loader is not None:
        n_bn = recalibrate_bn_stats(model, bn_cal_loader, device, max_batches=32)
        if rank == 0 and n_bn > 0:
            print(f"[pyramid] Recalibrated BatchNorm running stats over {n_bn} exact cumulative batches", flush=True)
    if rank == 0:
        save_student_ckpt(model, args.out_ckpt, {"phase": "pyramid", "steps": args.steps})


def _configure_grounding_trainable(
    args: argparse.Namespace,
    model: SAM3StudentModel,
) -> tuple[torch.optim.AdamW, list[torch.nn.Parameter], list[torch.nn.Parameter], list[torch.Tensor]]:
    """Configure Phase 2 (`grounding`) trainable parameter groups, optional DETR readout tuning, and `theta_init`."""
    for p in model.parameters():
        p.requires_grad_(False)
    for mod in (model.text_encoder, model.grounding_head, model.prompt_encoder, model.mask_decoder):
        mod.eval()

    # Adapt ALL `2.30M` parameters of `UniversalSegmentationHead` (`PixelDecoder` + `MaskPredictor` + `cross_attend_prompt` + heads)
    seg_head = model.grounding_head.segmentation_head
    seg_head.act_ckpt = False
    seg_head.train()
    for m in seg_head.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    seg_pix_params, seg_mp_params = [], []
    for name, p in seg_head.named_parameters():
        p.requires_grad_(True)
        if name.startswith("mask_predictor."):
            seg_mp_params.append(p)
        else:
            seg_pix_params.append(p)
    seg_params = seg_pix_params + seg_mp_params

    tune_readout = bool(getattr(args, "tune_readout", False))
    readout_params: list[torch.nn.Parameter] = []
    readout_init: list[torch.Tensor] = []

    if args.only_seg_head:
        model.trunk.eval()
        model.neck.eval()
        cfpn_hr_mods = _get_seg_cal_neck_modules(model, args)
        trunk_neck_params = []
        for m in cfpn_hr_mods:
            m.train()
            for p in m.parameters():
                p.requires_grad_(True)
                trunk_neck_params.append(p)
        if tune_readout:
            enable_frozen_detr_act_ckpt(model.grounding_head)
            readout_params, readout_init = setup_readout_tuning(model)
        groups = [
            {"params": trunk_neck_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": seg_pix_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": seg_mp_params, "lr": args.lr * 0.25, "weight_decay": 0.01},
        ]
    else:
        enable_frozen_detr_act_ckpt(model.grounding_head)
        if tune_readout:
            readout_params, readout_init = setup_readout_tuning(model)
        model.trunk.train()
        model.trunk.set_freeze_bn(bool(args.freeze_bn))
        model.neck.train()
        trunk_params = []
        for p in model.trunk.parameters():
            p.requires_grad_(True)
            trunk_params.append(p)
        neck_params = []
        for p in model.neck.parameters():
            p.requires_grad_(True)
            neck_params.append(p)
        trunk_neck_params = trunk_params + neck_params
        groups = [
            {"params": trunk_params, "lr": args.lr * 0.4, "weight_decay": 0.01},
            {"params": neck_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": seg_pix_params, "lr": args.lr * 0.5, "weight_decay": 0.01},
            {"params": seg_mp_params, "lr": args.lr * 0.2, "weight_decay": 0.01},
        ]

    if readout_params:
        groups.append({"params": readout_params, "lr": args.lr * 0.15, "weight_decay": 0.0})

    opt = torch.optim.AdamW(groups)
    all_trainable = trunk_neck_params + seg_params + readout_params
    return opt, all_trainable, readout_params, readout_init


def run_phase_grounding(
    args: argparse.Namespace,
    model: SAM3StudentModel,
    sam3: torch.nn.Module,
    proc,
    data_dir: Path,
    device: str,
    amp_dtype: torch.dtype,
    rank: int = 0,
    world_size: int = 1,
) -> None:
    """Phase 2: Vectorized Batched (`B` imgs x `M` prompts) Cliff-Free Grounding + `F_fused` + `UniversalSegmentationHead` KD."""
    from sam3.model.box_ops import box_cxcywh_to_xyxy
    from sam3.model.data_misc import FindStage

    no_mem = sam3.inst_interactive_predictor.model.no_mem_embed.detach().view(1, 256, 1, 1)
    tokenizer = build_sam3_tokenizer(args.repos_dir)

    use_student_amp = _use_student_amp(args, device)
    scaler = _make_grad_scaler(device, amp_dtype, use_student_amp)
    trunk_bn_trained = (not args.only_seg_head) and (not args.freeze_bn)

    opt, all_trainable, readout_params, readout_init = _configure_grounding_trainable(args, model)
    anchor_w = float(getattr(args, "readout_anchor_w", 100.0))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(warmup_steps=150, total_steps=args.total_schedule_steps))

    rng = random.Random(2029)
    if args.resume_state and Path(args.resume_state).exists():
        st = torch.load(args.resume_state, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model_raw"], strict=True)
        model.trunk.set_freeze_bn(bool(args.freeze_bn))
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        if "scaler" in st and scaler.is_enabled():
            scaler.load_state_dict(st["scaler"])
        if "rng_state" in st:
            rng.setstate(st["rng_state"])
        if rank == 0:
            print(f"Resumed grounding phase from {args.resume_state} at step {args.start_step}", flush=True)

    coco_tr = json.loads((data_dir / "datasets" / "annotations" / "instances_train2017.json").read_text())
    cat_id_to_info = {c["id"]: c for c in coco_tr["categories"]}
    cat_names = [c["name"] for c in coco_tr["categories"]]
    coco_cat_set = {c.lower() for c in cat_names}
    supercat_to_cats: dict[str, list[str]] = defaultdict(list)
    cat_to_supercat: dict[str, str] = {}
    for c in coco_tr["categories"]:
        supercat_to_cats[c["supercategory"]].append(c["name"])
        cat_to_supercat[c["name"]] = c["supercategory"]

    img_cats: dict[int, list[str]] = {}
    for a in coco_tr["annotations"]:
        img_cats.setdefault(a["image_id"], []).append(cat_id_to_info[a["category_id"]]["name"])

    img_captions: dict[int, list[str]] = defaultdict(list)
    ann_zip_path = data_dir / "datasets" / "annotations_trainval2017.zip"
    if ann_zip_path.exists():
        with zipfile.ZipFile(ann_zip_path, "r") as zf:
            cap_tr = json.loads(zf.read("annotations/captions_train2017.json"))
        for ann in cap_tr["annotations"]:
            img_captions[ann["image_id"]].append(ann["caption"])
        del cap_tr

    lvis_by_head: dict[str, list[str]] = defaultdict(list)
    noun_vocab: set[str] = set(cat_names)
    rare_1w, rare_mw, com_1w, com_mw = {}, {}, {}, {}
    lvis_path = data_dir / "datasets" / "annotations" / "lvis_v1_val.json"
    if lvis_path.exists():
        for c in json.loads(lvis_path.read_text())["categories"]:
            nm = c["name"].replace("_", " ").strip().lower()
            noun_vocab.add(nm)
            lvis_by_head[nm.split()[-1]].append(nm)
            freq = c.get("frequency")
            if nm not in coco_cat_set and freq in ("r", "c"):
                for v in [nm] + [s.replace("_", " ").strip().lower() for s in c.get("synonyms", [])[:2]]:
                    if len(v) < 3:
                        continue
                    lvis_by_head[v.split()[-1]].append(v)
                    for form in (v, v + "s", v + "es"):
                        if " " not in form:
                            (rare_1w if freq == "r" else com_1w)[form] = nm
                        else:
                            (rare_mw if freq == "r" else com_mw)[form] = nm

    imgs = [(im["id"], f"train2017/{im['file_name']}", list(dict.fromkeys(img_cats[im["id"]]))) for im in coco_tr["images"] if img_cats.get(im["id"])]
    random.Random(303).shuffle(imgs)
    calib_imgs = [im_rel for _, im_rel, _ in imgs[:512]]
    rare_pool, common_pool = [], []
    r_keys, c_keys = rare_1w.keys(), com_1w.keys()
    for iid, rel_p, pcats in imgs:
        clist = img_captions.get(iid)
        if not clist:
            continue
        blob = " | ".join(c.lower() for c in clist)
        toks = set(re.findall(r"[a-z]+", blob))
        rh = {rare_1w[w] for w in (toks & r_keys)}
        for ph, can in rare_mw.items():
            if ph in blob:
                rh.add(can)
        if rh:
            rare_pool.append((iid, rel_p, pcats, sorted(rh)))
        ch = {com_1w[w] for w in (toks & c_keys)}
        if ch:
            common_pool.append((iid, rel_p, pcats, sorted(ch)))
    random.Random(404).shuffle(rare_pool)
    random.Random(505).shuffle(common_pool)

    # Pre-sample lightweight `(rel_p, cand_p)` schedule on main thread so DataLoader workers stay lean
    # (no caption/LVIS dicts forked to workers) and multi-GPU ranks get guaranteed disjoint batches!
    hard_attrs = list(COLORS[:8]) + MATERIALS[:6]
    bs = args.batch_size
    m_per_img = args.prompts_per_image
    rank_items: list[tuple[str, list[str]]] = []
    for step in range(args.start_step + 1, args.end_step + 1):
        step_items: list[tuple[str, list[str]]] = []
        for gbi in range(bs * world_size):
            u = rng.random()
            matched_pos: list[str] = []
            if rare_pool and u < 0.30:
                img_id, rel_p, pcats, matched_pos = rare_pool[rng.randrange(len(rare_pool))]
            elif common_pool and u < 0.55:
                img_id, rel_p, pcats, matched_pos = common_pool[rng.randrange(len(common_pool))]
            else:
                img_id, rel_p, pcats = imgs[((step - 1) * bs * world_size + gbi) % len(imgs)]

            pos_coco = rng.choice(pcats)
            sc = cat_to_supercat.get(pos_coco, "")
            p1 = rng.choice(matched_pos) if matched_pos else pos_coco
            caps = extract_caption_phrases(img_captions.get(img_id, []), noun_vocab, rng)
            p2 = caps[0] if (caps and rng.random() < 0.70) else f"{pos_coco} {rng.choice(PARTS_BY_SUPERCAT.get(sc, ['handle', 'wheel', 'head', 'edge', 'top']))}"
            p3 = f"{rng.choice(hard_attrs)} {p1}"
            pres_all = set(pcats) | set(matched_pos)
            sibs = [s for s in (supercat_to_cats.get(sc, []) + lvis_by_head.get(pos_coco.split()[-1], [])) if s not in pres_all]
            p4 = rng.choice(sibs) if (sibs and rng.random() < 0.65) else rng.choice([c for c in cat_names if c not in pres_all] or cat_names)
            cand_p = list(dict.fromkeys([p1, p2, p3, p4, rng.choice(OPEN_VOCAB_PHRASES)]))[:m_per_img]
            step_items.append((rel_p, cand_p))
        rank_items.extend(step_items[rank * bs : (rank + 1) * bs])

    # Free heavy metadata before spawning DataLoader workers
    del coco_tr, img_cats, img_captions, imgs, rare_pool, common_pool, lvis_by_head, noun_vocab

    teacher_res = int(getattr(proc, "resolution", 1008))
    zip_path = data_dir / "datasets" / "train2017.zip"
    ds = GroundingZipDataset(
        zip_path=zip_path,
        items=rank_items,
        img_size=model.img_size,
        teacher_resolution=teacher_res,
        teacher_cache_dir=getattr(args, "teacher_cache_dir", ""),
    )
    loader = _make_dataloader(ds, batch_size=bs, num_workers=args.num_workers, device=device, collate_fn=_collate_grounding)
    bn_cal_loader = (
        DataLoader(_BNCalibZipDataset(zip_path, calib_imgs, img_size=model.img_size), batch_size=8, shuffle=False, num_workers=0)
        if trunk_bn_trained
        else None
    )
    non_block = str(device).startswith("cuda")

    t_txt_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    s_txt_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad(), _amp_ctx(device, amp_dtype):
        tv_d = sam3.backbone.forward_text(["visual"], device=device)
        t_vis_lf, t_vis_lm = tv_d["language_features"], tv_d["language_mask"]
        sv_f, sv_m = model.text_encoder.forward_tokens(tokenizer(["visual"], context_length=32).to(device))

    def _encode_batch_phrases(phrases: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(t_txt_cache) > 4096:
            t_txt_cache.clear()
            s_txt_cache.clear()
        missing = [p for p in dict.fromkeys(phrases) if p not in t_txt_cache]
        if missing:
            with torch.no_grad(), _amp_ctx(device, amp_dtype):
                td = sam3.backbone.forward_text(missing, device=device)
                tlf, tlm = td["language_features"], td["language_mask"]
                tok = tokenizer(missing, context_length=32).to(device)
                slf, slm = model.text_encoder.forward_tokens(tok)
                for i, p in enumerate(missing):
                    t_txt_cache[p] = (tlf[:, i : i + 1], tlm[i : i + 1])
                    s_txt_cache[p] = (slf[:, i : i + 1], slm[i : i + 1])
        return (
            torch.cat([t_txt_cache[p][0] for p in phrases], dim=1),
            torch.cat([t_txt_cache[p][1] for p in phrases], dim=0),
            torch.cat([s_txt_cache[p][0] for p in phrases], dim=1),
            torch.cat([s_txt_cache[p][1] for p in phrases], dim=0),
        )

    if rank == 0:
        print(
            f"[Phase: grounding] backbone={model.backbone_name} neck={getattr(model, 'neck_variant', 'dual')} "
            f"tune_readout={bool(readout_params)} student_amp={use_student_amp} cache={bool(ds.teacher_cache.enabled)} "
            f"bs={bs}x{world_size}x{m_per_img} prompts workers={args.num_workers} | steps {args.start_step + 1}..{args.end_step}...",
            flush=True,
        )
    run_loss_t = torch.tensor(0.0, device=device)
    n_acc = 0
    t_last = time.perf_counter()
    pos_ps_t: list[torch.Tensor] = []
    neg_ps_t: list[torch.Tensor] = []

    for step, batch in enumerate(loader, start=args.start_step + 1):
        x_t = batch["x_s"].to(device, non_blocking=non_block)
        hw56, hw112, hw224 = batch["hw56"], batch["hw112"], batch["hw224"]
        flat_phrases: list[str] = batch["flat_phrases"]
        flat_img_ids: list[int] = batch["flat_img_ids"]

        n_tot = len(flat_phrases)
        img_ids_t = torch.tensor(flat_img_ids, dtype=torch.long, device=device)
        tlf_b, tlm_b, slf_b, slm_b = _encode_batch_phrases(flat_phrases)

        # Single vectorized teacher forward over all `B` images and all `N = B*M` prompts!
        with torch.no_grad(), _amp_ctx(device, amp_dtype):
            bb_out = forward_or_cached_teacher_batch(sam3, batch, device, non_block=non_block)
            t_cfpn = bb_out["backbone_fpn"]
            t_sam2 = bb_out["sam2_backbone_out"]["backbone_fpn"]
            t_emb2 = t_sam2[2] + no_mem.to(t_sam2[2].dtype)

            find_t = FindStage(
                img_ids=img_ids_t,
                text_ids=torch.arange(n_tot, dtype=torch.long, device=device),
                input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
                input_points=None, input_points_mask=None,
            )
            bb_t = {**bb_out, "language_features": tlf_b, "language_mask": tlm_b}
            pt_t, pm_t, bb_t = sam3._encode_prompt(bb_t, find_t, sam3._get_dummy_prompt(num_prompts=n_tot))
            bb_t, enc_t, _ = sam3._run_encoder(bb_t, find_t, pt_t, pm_t)
            out_t = {"encoder_hidden_states": enc_t["encoder_hidden_states"]}
            out_t, hs_t_all = sam3._run_decoder(
                memory=enc_t["encoder_hidden_states"], pos_embed=enc_t["pos_embed"], src_mask=enc_t["padding_mask"],
                out=out_t, prompt=pt_t, prompt_mask=pm_t, encoder_out=enc_t,
            )
            z_pres_t = out_t["presence_logit_dec"].float()[:, 0]
            z_cond_t = out_t["pred_logits"].float().squeeze(-1)
            bx_t = (out_t["pred_boxes_xyxy"].float() if "pred_boxes_xyxy" in out_t else box_cxcywh_to_xyxy(out_t["pred_boxes"].float())).clamp(0.0, 1.0)
            hs_t_top2 = hs_t_all[-2:].float()
            t_fused = enc_t["encoder_hidden_states"][: 72 * 72].permute(1, 2, 0).reshape(n_tot, 256, 72, 72)

            joint_t_max = (z_pres_t.sigmoid().unsqueeze(1) * z_cond_t.sigmoid()).max(dim=1).values
            pos_q_idx = torch.nonzero(joint_t_max > 0.12, as_tuple=False).squeeze(-1)
            if pos_q_idx.numel() > 8:
                pos_q_idx = pos_q_idx[torch.topk(joint_t_max[pos_q_idx], k=8).indices]
            g_sz = model.grid_size
            m_sz = 4 * g_sz
            t_seg_masks, t_sem_masks, t_inst_emb = None, None, None
            if pos_q_idx.numel() > 0:
                seg_t = forward_seg_with_embeds(
                    sam3.segmentation_head,
                    backbone_feats=t_cfpn,
                    obj_queries=hs_t_all[:, pos_q_idx],
                    image_ids=img_ids_t[pos_q_idx],
                    encoder_hidden_states=enc_t["encoder_hidden_states"][:, pos_q_idx],
                    prompt=enc_t["prompt_after_enc"][:, pos_q_idx],
                    prompt_mask=pm_t[pos_q_idx],
                )
                t_seg_masks = F.interpolate(seg_t["pred_masks"].float(), size=(m_sz, m_sz), mode="bilinear", align_corners=False)
                t_sem_masks = F.interpolate(seg_t["semantic_seg"].float(), size=(m_sz, m_sz), mode="bilinear", align_corners=False)
                t_inst_emb = F.interpolate(seg_t["instance_embeds"].float(), size=(m_sz, m_sz), mode="bilinear", align_corners=False)

            # Optional 1-box visual exemplar on image 0 from highest-confidence positive query
            ex_seed = None
            ex_target = None
            if (not args.only_seg_head) and args.exemplar_every > 0 and (step % args.exemplar_every == 0):
                im0_mask = (img_ids_t == 0) & (joint_t_max > 0.40)
                if im0_mask.any():
                    q0 = int(torch.nonzero(im0_mask, as_tuple=False)[0].item())
                    jt0 = z_pres_t[q0].sigmoid() * z_cond_t[q0].sigmoid()
                    top_k0 = int(jt0.argmax().item())
                    cxcy = out_t["pred_boxes"][q0, top_k0].float().clone()
                    cxcy[0] = (cxcy[0] + rng.uniform(-0.02, 0.02)).clamp(0.02, 0.98)
                    cxcy[1] = (cxcy[1] + rng.uniform(-0.02, 0.02)).clamp(0.02, 0.98)
                    cxcy[2] = (cxcy[2] * rng.uniform(0.95, 1.05)).clamp(0.02, 1.0)
                    cxcy[3] = (cxcy[3] * rng.uniform(0.95, 1.05)).clamp(0.02, 1.0)
                    ex_seed = cxcy.view(1, 1, 4)
                    find_e = FindStage(
                        img_ids=torch.zeros(1, dtype=torch.long, device=device),
                        text_ids=torch.zeros(1, dtype=torch.long, device=device),
                        input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
                        input_points=None, input_points_mask=None,
                    )
                    bb_e = {**bb_out, "language_features": t_vis_lf, "language_mask": t_vis_lm}
                    geo_e = sam3._get_dummy_prompt(num_prompts=1)
                    geo_e.append_boxes(ex_seed, torch.ones((1, 1), dtype=torch.long, device=device))
                    pe_t, pme_t, bb_e = sam3._encode_prompt(bb_e, find_e, geo_e)
                    bb_e, ence_t, _ = sam3._run_encoder(bb_e, find_e, pe_t, pme_t)
                    oe_t, hse_t = sam3._run_decoder(
                        memory=ence_t["encoder_hidden_states"], pos_embed=ence_t["pos_embed"], src_mask=ence_t["padding_mask"],
                        out={"encoder_hidden_states": ence_t["encoder_hidden_states"]}, prompt=pe_t, prompt_mask=pme_t, encoder_out=ence_t,
                    )
                    ex_target = (
                        oe_t["presence_logit_dec"].float()[0, 0],
                        oe_t["pred_logits"].float()[0, :, 0],
                        (oe_t["pred_boxes_xyxy"][0].float() if "pred_boxes_xyxy" in oe_t else box_cxcywh_to_xyxy(oe_t["pred_boxes"][0].float())).clamp(0.0, 1.0),
                        hse_t[-2:, 0].float(),
                    )

        skip_local_backward = False
        if args.only_seg_head and not readout_params:
            local_has_pos = 1 if pos_q_idx.numel() > 0 else 0
            if world_size > 1 and dist.is_available() and dist.is_initialized():
                any_pos = torch.tensor([local_has_pos], dtype=torch.int32, device=device)
                dist.all_reduce(any_pos, op=dist.ReduceOp.SUM)
                if int(any_pos.item()) == 0:
                    sched.step()
                    continue
                skip_local_backward = local_has_pos == 0
            elif local_has_pos == 0:
                sched.step()
                continue

        # Student forward under AMP (when enabled) + loss math strictly in FP32
        loss = torch.tensor(0.0, device=device)
        if not skip_local_backward:
            x_in = x_t if use_student_amp else x_t.float()
            slf_in = slf_b if use_student_amp else slf_b.float()
            sv_in = sv_f if use_student_amp else sv_f.float()

            if args.only_seg_head:
                with torch.no_grad(), _student_ctx(device, amp_dtype, use_student_amp):
                    bb_s = model.trunk(x_in)
                    p2_mid_s, fpn2_s = model.neck.encode_p2(bb_s)
                grd_ctx = contextlib.nullcontext() if readout_params else torch.no_grad()
                with grd_ctx, _student_ctx(device, amp_dtype, use_student_amp):
                    out_s, _ = model.forward_grounding([fpn2_s], slf_in, slm_b, valid_hw56=hw56, img_ids=img_ids_t)
                with grd_ctx, _fp32_ctx(device):
                    z_pres_s = out_s["presence_logit_dec"].float()[:, 0]
                    z_cond_s = out_s["pred_logits"].float().squeeze(-1)
                    bx_s = (out_s["pred_boxes_xyxy"].float() if "pred_boxes_xyxy" in out_s else box_cxcywh_to_xyxy(out_s["pred_boxes"].float())).clamp(0.0, 1.0)
                    hs_s_top2 = out_s["_hs_all"][-2:].float()
                    l_grd_raw, match_by_q, p_sc, n_sc = batch_smooth_grounding_loss(
                        z_pres_s, z_cond_s, bx_s, hs_s_top2,
                        z_pres_t, z_cond_t, bx_t, hs_t_top2,
                    )
                    pos_ps_t.extend(p_sc)
                    neg_ps_t.extend(n_sc)
                l_grd = l_grd_raw if readout_params else torch.tensor(0.0, device=device)

                with _student_ctx(device, amp_dtype, use_student_amp):
                    cfpn_s = model.neck.encode_concept(bb_s, p2_mid_s, fpn2_s)
                with _fp32_ctx(device):
                    l_feat = 0.5 * (
                        valid_feature_kd_loss(cfpn_s[1], t_cfpn[1], hw112, raw_weight=1.0, pad_weight=0.10)
                        + valid_feature_kd_loss(cfpn_s[0], t_cfpn[0], hw224, raw_weight=1.0, pad_weight=0.10)
                    )
                    l_fus = torch.tensor(0.0, device=device)
                    l_ex = torch.tensor(0.0, device=device)
            else:
                with _student_ctx(device, amp_dtype, use_student_amp):
                    cfpn_s, emb2_s, (hr0_s, hr1_s) = model.encode_vision(x_in)
                    out_s, _ = model.forward_grounding(cfpn_s, slf_in, slm_b, valid_hw56=hw56, img_ids=img_ids_t)
                    oe_s = None
                    if ex_seed is not None and ex_target is not None:
                        oe_s, _ = model.forward_grounding(
                            [f[:1] for f in cfpn_s], sv_in, sv_m,
                            valid_hw56=hw56[:1],
                            boxes_cxcywh=ex_seed.float(),
                            box_labels=torch.ones((1, 1), dtype=torch.long, device=device),
                        )

                with _fp32_ctx(device):
                    l_feat = (
                        valid_feature_kd_loss(cfpn_s[2], t_cfpn[2], hw56, pad_weight=0.25)
                        + 0.4 * valid_feature_kd_loss(cfpn_s[1], t_cfpn[1], hw112, raw_weight=1.0, pad_weight=0.10)
                        + 0.4 * valid_feature_kd_loss(cfpn_s[0], t_cfpn[0], hw224, raw_weight=1.0, pad_weight=0.10)
                        + 0.3 * valid_feature_kd_loss(emb2_s, t_emb2, hw56, pad_weight=0.25)
                        + 0.15 * valid_feature_kd_loss(hr1_s, t_sam2[1], hw112, pad_weight=0.10)
                        + 0.15 * valid_feature_kd_loss(hr0_s, t_sam2[0], hw224, pad_weight=0.10)
                    )

                    z_pres_s = out_s["presence_logit_dec"].float()[:, 0]
                    z_cond_s = out_s["pred_logits"].float().squeeze(-1)
                    bx_s = (out_s["pred_boxes_xyxy"].float() if "pred_boxes_xyxy" in out_s else box_cxcywh_to_xyxy(out_s["pred_boxes"].float())).clamp(0.0, 1.0)
                    hs_s_top2 = out_s["_hs_all"][-2:].float()

                    l_grd, match_by_q, p_sc, n_sc = batch_smooth_grounding_loss(
                        z_pres_s, z_cond_s, bx_s, hs_s_top2,
                        z_pres_t, z_cond_t, bx_t, hs_t_top2,
                    )
                    pos_ps_t.extend(p_sc)
                    neg_ps_t.extend(n_sc)

                    s_fused = out_s["encoder_hidden_states"][: g_sz * g_sz].permute(1, 2, 0).reshape(n_tot, 256, g_sz, g_sz)
                    l_fus = valid_feature_kd_loss(s_fused, t_fused, [hw56[i] for i in flat_img_ids], pad_weight=0.25)

                    l_ex = torch.tensor(0.0, device=device)
                    if oe_s is not None and ex_target is not None:
                        eb_s = (oe_s["pred_boxes_xyxy"][0].float() if "pred_boxes_xyxy" in oe_s else box_cxcywh_to_xyxy(oe_s["pred_boxes"][0].float())).clamp(0.0, 1.0)
                        l_ex, _, _, _ = smooth_grounding_loss(
                            oe_s["presence_logit_dec"].float()[0, 0], oe_s["pred_logits"].float()[0, :, 0], eb_s, oe_s["_hs_all"][-2:, 0].float(),
                            *ex_target,
                            return_tensor_score=True,
                        )

            l_seg = torch.tensor(0.0, device=device)
            l_pix = torch.tensor(0.0, device=device)
            if pos_q_idx.numel() > 0 and t_seg_masks is not None and t_sem_masks is not None and t_inst_emb is not None:
                enc_s = out_s["_enc_out"]
                # Detach 56x56 DETR memory & queries from 224x224 pixel loss so fpn2 stays purely aligned to semantic grounding!
                with _student_ctx(device, amp_dtype, use_student_amp):
                    seg_s = forward_seg_with_embeds(
                        model.grounding_head.segmentation_head,
                        backbone_feats=[cfpn_s[0], cfpn_s[1], cfpn_s[2].detach()],
                        obj_queries=out_s["_hs_all"][:, pos_q_idx].detach(),
                        image_ids=enc_s["img_ids"][pos_q_idx],
                        encoder_hidden_states=enc_s["encoder_hidden_states"][:, pos_q_idx].detach(),
                        prompt=enc_s["prompt_after_enc"][:, pos_q_idx].detach(),
                        prompt_mask=enc_s["prompt_mask"][pos_q_idx],
                    )
                with _fp32_ctx(device):
                    pos_q_list = pos_q_idx.tolist()
                    l_pix = valid_raw_embed_loss(
                        seg_s["instance_embeds"].float(),
                        t_inst_emb,
                        [hw224[flat_img_ids[qi]] for qi in pos_q_list],
                    )
                    pm_s_all = seg_s["pred_masks"].float()
                    sm_s_all = seg_s["semantic_seg"].float()
                    n_seg = 0
                    for li, qi in enumerate(pos_q_list):
                        vh_m, vw_m = hw224[flat_img_ids[qi]]
                        sm_l = valid_mask_loss(sm_s_all[li : li + 1], t_sem_masks[li : li + 1], (t_sem_masks[li : li + 1] > 0.0).float(), vh_m, vw_m)
                        if qi in match_by_q:
                            inst_l = iou_gated_inst_seg_loss(pm_s_all[li], t_seg_masks[li], match_by_q[qi], vh_m, vw_m)
                            l_seg = l_seg + inst_l + 0.35 * sm_l
                        else:
                            l_seg = l_seg + 0.35 * sm_l
                        n_seg += 1
                    if n_seg > 0:
                        l_seg = l_seg / float(n_seg)

            with _fp32_ctx(device):
                l_anc = compute_readout_anchor_loss(readout_params, readout_init, anchor_w) if readout_params else torch.tensor(0.0, device=device)
                if args.only_seg_head:
                    loss = l_feat + l_grd + 1.5 * l_pix + 1.5 * l_seg + l_anc
                else:
                    loss = 0.55 * l_feat + l_grd + args.fusion_kd_weight * l_fus + 1.0 * l_pix + 1.25 * l_seg + 0.5 * l_ex + l_anc

        _backward_and_step(loss, opt, scaler, all_trainable, device, world_size, skip_backward=skip_local_backward)
        sched.step()
        run_loss_t = run_loss_t + loss.detach()
        n_acc += 1

        if rank == 0 and (step == args.start_step + 1 or step % 150 == 0 or step == args.end_step):
            dt = (time.perf_counter() - t_last) / float(max(1, n_acc))
            pp = float(torch.stack(pos_ps_t).mean().item()) if pos_ps_t else 0.0
            np_ = float(torch.stack(neg_ps_t).mean().item()) if neg_ps_t else 0.0
            print(
                f"[grounding] Step {step}/{args.end_step} | lr={sched.get_last_lr()[0]:.2e} | "
                f"loss={float(run_loss_t.item()) / n_acc:.4f} | pos_p={pp:.3f} neg_p={np_:.3f} | {dt:.2f}s/step",
                flush=True,
            )
            run_loss_t.zero_()
            n_acc = 0
            t_last = time.perf_counter()
            pos_ps_t.clear()
            neg_ps_t.clear()
        elif rank != 0 and (step % 150 == 0):
            # Prevent unbounded tensor list growth on non-zero ranks
            pos_ps_t.clear()
            neg_ps_t.clear()

        if args.save_every > 0 and step % args.save_every == 0 and step < args.end_step:
            if trunk_bn_trained and bn_cal_loader is not None:
                recalibrate_bn_stats(model, bn_cal_loader, device, max_batches=32)
            if rank == 0:
                save_student_ckpt(model, _step_ckpt_path(args.out_ckpt, step), {"phase": "grounding", "step": step})

    if trunk_bn_trained and bn_cal_loader is not None:
        n_bn = recalibrate_bn_stats(model, bn_cal_loader, device, max_batches=32)
        if rank == 0 and n_bn > 0:
            print(f"[grounding] Recalibrated BatchNorm running stats over {n_bn} exact cumulative batches", flush=True)

    if rank == 0:
        if args.save_state:
            sp = Path(args.save_state)
            sp.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_raw": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict(),
                    "rng_state": rng.getstate(),
                    "step": args.end_step,
                },
                sp,
            )
        save_student_ckpt(model, args.out_ckpt, {"phase": "grounding", "step": args.end_step})


def run_phase_interactive(
    args: argparse.Namespace,
    model: SAM3StudentModel,
    sam3: torch.nn.Module,
    proc,
    data_dir: Path,
    device: str,
    amp_dtype: torch.dtype,
    rank: int = 0,
    world_size: int = 1,
) -> None:
    """Phase 3: Pure Interactive `MaskDecoder` KD (`0.00%` concept/box/mask drift, zero adapter glue)."""
    no_mem = sam3.inst_interactive_predictor.model.no_mem_embed.detach().view(1, 256, 1, 1)

    for m in (model.trunk, model.neck, model.grounding_head, model.text_encoder):
        m.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    int_mods = _get_interactive_modules(model)
    trainable = []
    for m in int_mods:
        m.train()
        for p in m.parameters():
            p.requires_grad_(True)
            trainable.append(p)

    use_student_amp = _use_student_amp(args, device)
    scaler = _make_grad_scaler(device, amp_dtype, use_student_amp)
    teacher_cache = TeacherTrunkCache(getattr(args, "teacher_cache_dir", ""))
    non_block = str(device).startswith("cuda")

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(warmup_steps=200, total_steps=args.steps))
    rng = random.Random(2030 + rank * 100003)

    coco_tr = json.loads((data_dir / "datasets" / "annotations" / "instances_train2017.json").read_text())
    img_boxes: dict[int, list[list[float]]] = defaultdict(list)
    for a in coco_tr["annotations"]:
        if a.get("iscrowd", 0) == 0 and a.get("area", 0) > 144:
            img_boxes[a["image_id"]].append(a["bbox"])
    imgs = [(im["id"], f"train2017/{im['file_name']}") for im in coco_tr["images"] if img_boxes.get(im["id"])]
    random.Random(42).shuffle(imgs)
    if world_size > 1:
        imgs = imgs[rank::world_size]
    reader = LazyZipReader(str(data_dir / "datasets" / "train2017.zip"))

    hq_splits = index_hqseg_zip_splits(data_dir / "datasets" / "DIS5K.zip", data_dir / "datasets" / "thin_object_detection.zip")
    hq_pairs = list(hq_splits.get("HQSeg-Train", []))
    random.Random(99).shuffle(hq_pairs)
    if world_size > 1 and hq_pairs:
        hq_pairs = hq_pairs[rank::world_size]
    hq_ds = HQSegZipDataset(hq_pairs) if hq_pairs else None

    if rank == 0:
        print(
            f"[Phase: interactive] Pure MaskDecoder KD ({args.steps} steps, world_size={world_size}, "
            f"student_amp={use_student_amp}, cache={bool(teacher_cache.enabled)}, "
            f"HQSeg-Train={len(hq_ds) if hq_ds else 0}, dynamic_multimask_stability={getattr(model, 'dynamic_multimask_stability', False)})...",
            flush=True,
        )
    run_loss = 0.0
    updates = 0
    im_cursor = 0

    while updates < args.steps:
        use_hq = (hq_ds is not None) and (updates % 3 == 2)
        hq_gt: np.ndarray | None = None
        gt_bxs: list[list[float]] = []
        if use_hq and hq_ds is not None:
            item = hq_ds[(updates // 3) % len(hq_ds)]
            rgb = item["image"]
            hq_gt = item["gt_mask"]
            cache_id = item["id"]
        else:
            iid, rel_p = imgs[im_cursor % len(imgs)]
            im_cursor += 1
            rgb = reader.read_rgb(rel_p)
            gt_bxs = img_boxes[iid]
            cache_id = rel_p

        orig_h, orig_w = rgb.shape[:2]
        m_sz = 4 * model.grid_size
        lb_rgb, (nh, nw), _ = letterbox_rgb(rgb, img_size=model.img_size)
        x_s, _, _ = preprocess_letterbox(rgb, img_size=model.img_size)
        x_s = x_s.unsqueeze(0).to(device, non_blocking=non_block)
        nh56, nw56 = max(2, round(nh / 16.0)), max(2, round(nw / 16.0))
        nh112, nw112 = max(2, round(nh / 8.0)), max(2, round(nw / 8.0))
        nh224, nw224 = max(2, round(nh / 4.0)), max(2, round(nw / 4.0))
        sx, sy = float(nw) / max(1, orig_w), float(nh) / max(1, orig_h)

        rollouts: list[tuple[torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            xs_cached = teacher_cache.get(cache_id)
            with _amp_ctx(device, amp_dtype):
                if xs_cached is not None:
                    bb_out_int = reconstruct_teacher_from_trunk_feat(sam3, xs_cached.to(device, non_blocking=non_block))
                    stt = {
                        "original_height": int(lb_rgb.shape[0]),
                        "original_width": int(lb_rgb.shape[1]),
                        "backbone_out": bb_out_int,
                    }
                else:
                    stt = proc.set_image(Image.fromarray(lb_rgb))
                t_sam2 = [f.float() for f in stt["backbone_out"]["sam2_backbone_out"]["backbone_fpn"]]
                t_emb2_ref = t_sam2[2] + no_mem.float()

            with _student_ctx(device, amp_dtype, use_student_amp):
                bb = model.trunk(x_s if use_student_amp else x_s.float())
                p2_mid, fpn2 = model.neck.encode_p2(bb)

            if use_hq and hq_gt is not None and hq_gt.any():
                gt_t = torch.from_numpy(hq_gt.astype(np.float32)).view(1, 1, orig_h, orig_w).to(device)
                gt_lb = F.interpolate(gt_t, size=(nh224, nw224), mode="nearest")
                gt_c = torch.zeros((m_sz, m_sz), device=device)
                gt_c[:nh224, :nw224] = (gt_lb[0, 0] > 0.5).float()
                if gt_c[:nh224, :nw224].sum().item() >= 16:
                    ys_t, xs_t = torch.where(gt_c[:nh224, :nw224] > 0.5)
                    b896 = torch.tensor([float(xs_t.min()) * 4.0, float(ys_t.min()) * 4.0, float(xs_t.max() + 1) * 4.0, float(ys_t.max() + 1) * 4.0], device=device)
                    rollouts.append((gt_c, b896))
            elif gt_bxs:
                for bx0, by0, bw0, bh0 in rng.sample(gt_bxs, k=min(2, len(gt_bxs))):
                    b896 = torch.tensor([bx0 * sx, by0 * sy, (bx0 + bw0) * sx, (by0 + bh0) * sy], device=device, dtype=torch.float32)
                    with _amp_ctx(device, amp_dtype):
                        tm_np, ti_np, _ = sam3.predict_inst(stt, box=b896.cpu().numpy()[None, :], multimask_output=True, return_logits=True)
                    bk = int(np.argmax(ti_np))
                    tm_224 = F.interpolate(torch.from_numpy(tm_np[bk : bk + 1]).float().to(device).unsqueeze(0), size=(m_sz, m_sz), mode="bilinear", align_corners=False)[0, 0]
                    tbin = (tm_224 > 0.0).float()
                    if tbin[:nh224, :nw224].sum().item() >= 16:
                        rollouts.append((tbin, b896))

        if not rollouts:
            continue

        with _student_ctx(device, amp_dtype, use_student_amp):
            emb2, hr_feats = model.neck.encode_interactive(bb, p2_mid, fpn2)
        hr0, hr1 = hr_feats
        with _fp32_ctx(device):
            loss = 0.25 * (
                valid_feature_kd_loss(emb2, t_emb2_ref, [(nh56, nw56)], pad_weight=0.25)
                + 0.5 * valid_feature_kd_loss(hr1, t_sam2[1], [(nh112, nw112)], pad_weight=0.10)
                + 0.5 * valid_feature_kd_loss(hr0, t_sam2[0], [(nh224, nw224)], pad_weight=0.10)
            )

        loss_int = torch.tensor(0.0, device=device)
        n_r = 0
        for tgt_bin, tgt_box_896 in rollouts:
            tgt_np = (tgt_bin[:nh224, :nw224] > 0.5).cpu().numpy()
            if int(tgt_np.sum()) < 4:
                continue
            _, ix1, iy1 = _sample_dt_peak(tgt_np, rng, top_frac=0.65)
            px1, py1 = float(ix1) * 4.0 + 2.0, float(iy1) * 4.0 + 2.0
            clicked_yx = {(iy1, ix1)}
            pts_list, lbl_list = [[px1, py1]], [1]

            with torch.no_grad(), _amp_ctx(device, amp_dtype):
                tm1_np, ti1_np, tl1_np = sam3.predict_inst(stt, point_coords=np.array(pts_list, dtype=np.float32), point_labels=np.array(lbl_list, dtype=np.int32), multimask_output=True, return_logits=True)
                tm1_224 = F.interpolate(torch.from_numpy(tm1_np).float().to(device).unsqueeze(0), size=(m_sz, m_sz), mode="bilinear", align_corners=False)
                ti1_t = torch.from_numpy(ti1_np).float().to(device).unsqueeze(0)
                slot_ious = compute_actual_iou(tm1_224, tgt_bin.view(1, 1, m_sz, m_sz).expand_as(tm1_224), nh224, nw224)[0]
                t_best1 = int(slot_ious.argmax().item())
                t_lowres = tl1_np[t_best1 : t_best1 + 1]
                tgt_err = tgt_bin if (use_hq or float(slot_ious[t_best1].item()) >= 0.45) else (tm1_224[0, t_best1] > 0.0).float()

            with _student_ctx(device, amp_dtype, use_student_amp):
                sm1, si1 = model.decode_interactive(emb2, hr_feats, points=(torch.tensor([pts_list], device=device), torch.tensor([lbl_list], device=device, dtype=torch.int64)), multimask_output=True)
            with _fp32_ctx(device):
                t1_bin = (tm1_224 > 0.0).float()
                s1_iou = compute_actual_iou(sm1, t1_bin, nh224, nw224)
                loss_int = loss_int + valid_mask_loss(sm1, tm1_224, t1_bin, nh224, nw224) + 0.5 * F.mse_loss(si1.float(), 0.5 * s1_iou + 0.5 * ti1_t)

            s_best1 = int(si1[0].argmax().item())
            cur_s_logits = sm1[:, s_best1 : s_best1 + 1].detach()

            for _ in (2, 3):
                px_c, py_c, lbl_c = sample_error_click(tgt_err, cur_s_logits[0, 0].float(), nh224, nw224, rng, (px1, py1), clicked_yx=clicked_yx)
                pts_list.append([px_c, py_c])
                lbl_list.append(lbl_c)
                with torch.no_grad(), _amp_ctx(device, amp_dtype):
                    tmc_np, tic_np, tlc_np = sam3.predict_inst(stt, point_coords=np.array(pts_list, dtype=np.float32), point_labels=np.array(lbl_list, dtype=np.int32), mask_input=t_lowres, multimask_output=False, return_logits=True)
                    tmc_224 = F.interpolate(torch.from_numpy(tmc_np).float().to(device).unsqueeze(0), size=(m_sz, m_sz), mode="bilinear", align_corners=False)
                    tic_t = torch.from_numpy(tic_np).float().to(device).unsqueeze(0)
                    t_lowres = tlc_np

                with _student_ctx(device, amp_dtype, use_student_amp):
                    smc, sic = model.decode_interactive(emb2, hr_feats, points=(torch.tensor([pts_list], device=device), torch.tensor([lbl_list], device=device, dtype=torch.int64)), mask_input=cur_s_logits, multimask_output=False)
                with _fp32_ctx(device):
                    tc_bin = (tmc_224 > 0.0).float()
                    sc_iou = compute_actual_iou(smc, tc_bin, nh224, nw224)
                    prev_v = (cur_s_logits[0, 0, :nh224, :nw224] > 0.0).float()
                    tc_v = tc_bin[0, 0, :nh224, :nw224]
                    err_m = prev_v != tc_v
                    err_bce = F.binary_cross_entropy_with_logits(smc[0, 0, :nh224, :nw224].float()[err_m], tc_v[err_m]) if err_m.any() else 0.0
                    loss_int = loss_int + 0.90 * (
                        valid_mask_loss(smc, tmc_224, tc_bin, nh224, nw224)
                        + 0.50 * err_bce
                        + 0.35 * valid_dice_only(smc, tgt_err.view(1, 1, m_sz, m_sz), nh224, nw224)
                        + 0.25 * F.mse_loss(sic.float(), 0.5 * sc_iou + 0.5 * tic_t)
                    )
                cur_s_logits = smc.detach()

            # Supervise ALL 4 box mask slots (`slot 0` AND `slots 1..3`) so both `multimask_output=False` and `True` excel!
            with torch.no_grad(), _amp_ctx(device, amp_dtype):
                tb0_np, ti0_np, _ = sam3.predict_inst(stt, box=tgt_box_896.cpu().numpy()[None, :], multimask_output=False, return_logits=True)
                tb3_np, ti3_np, _ = sam3.predict_inst(stt, box=tgt_box_896.cpu().numpy()[None, :], multimask_output=True, return_logits=True)
                tbm_all = F.interpolate(torch.from_numpy(np.concatenate([tb0_np, tb3_np], axis=0)).float().to(device).unsqueeze(0), size=(m_sz, m_sz), mode="bilinear", align_corners=False)
                tbi_all = torch.from_numpy(np.concatenate([ti0_np, ti3_np], axis=0)).float().to(device).unsqueeze(0)

            with _student_ctx(device, amp_dtype, use_student_amp):
                sb0, si0 = model.decode_interactive(emb2, hr_feats, boxes=tgt_box_896.unsqueeze(0), multimask_output=False)
                sb3, si3 = model.decode_interactive(emb2, hr_feats, boxes=tgt_box_896.unsqueeze(0), multimask_output=True)
            with _fp32_ctx(device):
                sbm_all = torch.cat([sb0, sb3], dim=1)
                sbi_all = torch.cat([si0, si3], dim=1)
                tb_bin = (tbm_all > 0.0).float()
                sb_iou = compute_actual_iou(sbm_all, tb_bin, nh224, nw224)
                loss_int = loss_int + 0.85 * (valid_mask_loss(sbm_all, tbm_all, tb_bin, nh224, nw224) + 0.25 * F.mse_loss(sbi_all.float(), 0.5 * sb_iou + 0.5 * tbi_all))
            n_r += 1

        if n_r > 0:
            with _fp32_ctx(device):
                loss = loss + loss_int / float(n_r)

        _backward_and_step(loss, opt, scaler, trainable, device, world_size)
        sched.step()
        run_loss += float(loss.item())
        updates += 1

        if rank == 0 and (updates % 200 == 0 or updates == args.steps):
            denom = 200.0 if updates % 200 == 0 else float(updates % 200)
            print(f"[interactive] Update {updates}/{args.steps} | lr={sched.get_last_lr()[0]:.2e} | loss={run_loss / denom:.4f}", flush=True)
            run_loss = 0.0

        if rank == 0 and args.save_every > 0 and updates % args.save_every == 0 and updates < args.steps:
            save_student_ckpt(model, _step_ckpt_path(args.out_ckpt, updates), {"phase": "interactive", "steps": updates})

    if rank == 0:
        save_student_ckpt(model, args.out_ckpt, {"phase": "interactive", "steps": args.steps})


def build_arg_parser() -> argparse.ArgumentParser:
    default_workers = 4 if (os.name == "posix" and os.uname().sysname == "Linux" and torch.cuda.is_available()) else 0
    default_student_amp = torch.cuda.is_available()
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=str, default="", choices=("", "pyramid", "grounding", "interactive"))
    parser.add_argument("--backbone", type=str, default="efficientvit_l1", choices=("efficientvit_l1", "convnext_base_w"))
    parser.add_argument("--neck_variant", type=str, default="dual", choices=("dual", "shared_lite"))
    parser.add_argument("--img_size", type=int, default=896)
    parser.add_argument("--data_dir", type=str, default=AUTO_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=AUTO_REPOS_DIR)
    parser.add_argument("--init_ckpt", type=str, default="", help="Student checkpoint from previous phase")
    parser.add_argument("--warmstart_v2_ckpt", type=str, default="", help="Optional v2 checkpoint to warm-start EfficientViT-L1 + shared neck")
    parser.add_argument("--text_ckpt", type=str, default=os.path.join(AUTO_DATA_DIR, "checkpoints/v2/text_12l_svd192_v2.pt"))
    parser.add_argument("--out_ckpt", type=str, default="")
    parser.add_argument("--resume_state", type=str, default="")
    parser.add_argument("--save_state", type=str, default="")
    parser.add_argument("--save_every", type=int, default=0, help="Save intermediate <out_stem>_step<k>.pt every N steps (0=disabled)")
    parser.add_argument("--num_workers", type=int, default=default_workers, help="DataLoader CPU prefetch workers (default 4 on Linux/CUDA, 0 fallback)")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--start_step", type=int, default=0)
    parser.add_argument("--end_step", type=int, default=3000)
    parser.add_argument("--total_schedule_steps", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--prompts_per_image", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--fusion_kd_weight", type=float, default=0.35)
    parser.add_argument("--exemplar_every", type=int, default=2)
    parser.add_argument("--only_concept_highres", action="store_true")
    parser.add_argument("--only_seg_head", action="store_true")
    parser.add_argument("--enable_padding_mask", action="store_true")
    parser.add_argument("--freeze_bn", action="store_true", help="Freeze BatchNorm2d running stats in vision trunk during training")
    parser.add_argument("--dynamic_multimask_stability", action="store_true", help="Enable MaskDecoder dynamic_multimask_via_stability (default False everywhere)")
    parser.add_argument("--teacher_cache_dir", type=str, default="", help="Directory of precomputed FP16 SAM 3 xs[-1] (1024, 72, 72) shards/files")
    parser.add_argument("--build_teacher_cache", action="store_true", help="Precompute FP16 SAM 3 xs[-1] shards into --teacher_cache_dir across 1..N GPUs and exit")
    parser.add_argument("--cache_max_images", type=int, default=0, help="Max train2017 images to precompute in --build_teacher_cache (0 = all)")
    parser.add_argument("--cache_shard_size", type=int, default=128, help="Images per uncompressed zip shard in --build_teacher_cache")
    parser.add_argument("--student_amp", dest="student_amp", action="store_true", default=default_student_amp, help="Enable AMP + GradScaler on student forward (default True on CUDA)")
    parser.add_argument("--no_student_amp", dest="student_amp", action="store_false", help="Disable AMP on student forward (run student in FP32)")
    parser.add_argument("--tune_readout", action="store_true", help="Unfreeze DETR presence_token* + dot_prod_scoring at 0.15x lr with L2 anchor")
    parser.add_argument("--readout_anchor_w", type=float, default=100.0, help="L2 anchor weight on tuned DETR readout params: w * mean((theta - theta_init)**2)")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.build_teacher_cache:
        if not args.teacher_cache_dir:
            parser.error("--build_teacher_cache requires --teacher_cache_dir")
    else:
        if not args.phase:
            parser.error("the following arguments are required: --phase")
        if not args.out_ckpt:
            parser.error("the following arguments are required: --out_ckpt")

    os.environ["HF_HUB_OFFLINE"] = "1"
    data_dir = Path(args.data_dir)
    os.environ["HF_HOME"] = str(data_dir / "checkpoints" / "openclip_cache")
    ensure_repo_paths(args.repos_dir)

    rank, _local_rank, world_size, device = init_distributed()
    amp_dtype = torch.bfloat16 if (str(device).startswith("cuda") and _cuda_supports_hw_bf16()) else torch.float16

    try:
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        sam3 = build_sam3_image_model(
            checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
            load_from_HF=False, device=device, eval_mode=True,
            enable_segmentation=True, enable_inst_interactivity=True,
        ).to(device).eval()
        reset_leaked_cuda_autocast()
        for p in sam3.parameters():
            p.requires_grad_(False)
        proc = Sam3Processor(sam3, device=device, confidence_threshold=0.35)

        if args.build_teacher_cache:
            build_teacher_cache(args, sam3, proc, data_dir, device, amp_dtype, rank=rank, world_size=world_size)
            return

        if args.init_ckpt and Path(args.init_ckpt).exists():
            from model import load_student_model

            model, ck_init = load_student_model(args.init_ckpt, repos_dir=args.repos_dir, device=device, eval_mode=False)
            model.use_padding_mask = bool(args.enable_padding_mask)
            dms = bool(ck_init.get("dynamic_multimask_stability", getattr(model, "dynamic_multimask_stability", False)))
            model.dynamic_multimask_stability = dms
            model.mask_decoder.dynamic_multimask_via_stability = dms
        else:
            model = SAM3StudentModel(
                backbone_name=args.backbone,
                img_size=args.img_size,
                neck_variant=args.neck_variant,
                use_padding_mask=bool(args.enable_padding_mask),
                repos_dir=args.repos_dir,
            )
            copy_sam3_pretrained_heads(model, sam3, args.text_ckpt, args=args)
            init_vision_trunk(model, data_dir, warmstart_v2_ckpt=args.warmstart_v2_ckpt)
            model = model.to(device)

        if args.dynamic_multimask_stability:
            model.dynamic_multimask_stability = True
            model.mask_decoder.dynamic_multimask_via_stability = True

        broadcast_model_state(model, world_size)

        if args.phase == "pyramid":
            run_phase_pyramid(args, model, sam3, proc, data_dir, device, amp_dtype, rank=rank, world_size=world_size)
        elif args.phase == "grounding":
            run_phase_grounding(args, model, sam3, proc, data_dir, device, amp_dtype, rank=rank, world_size=world_size)
        else:
            run_phase_interactive(args, model, sam3, proc, data_dir, device, amp_dtype, rank=rank, world_size=world_size)
    finally:
        if world_size > 1 and dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
