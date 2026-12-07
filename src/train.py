"""Three-stage label-free distillation pipeline for EfficientViT-SAM3.

Stages (all using only unlabeled RGB images + frozen SAM 3 teacher outputs):
  --build_teacher_cache : Precompute FP16 SAM 3 vision trunk features into zip shards.
  --phase text_align    : Stage 1a — align 12L rank-192 SVD text tower (incl. "visual").
  --phase pyramid       : Stage 1b — align EfficientViT-L1 + FPN to SAM 3's multi-scale pyramids.
  --phase grounding     : Stage 2  — functional grounding KD through frozen 6E/6D DETR + O(1) SegHead.
  --phase wiseft        : Stage 2b — WiSE-FT linear weight interpolation between two checkpoints.
  --phase interactive   : Stage 3  — decoupled 4-click + jittered-box MaskDecoder rollout KD.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import math
import os
import random
import time
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Dataset

from model import (
    AUTO_DATA_DIR,
    AUTO_REPOS_DIR,
    LazyZipReader,
    SAM3StudentModel,
    build_sam3_tokenizer,
    collate_text_cache,
    cuda_supports_hw_bf16,
    ensure_repo_paths,
    letterbox_rgb,
    load_student_model,
    preprocess_letterbox,
)

Image.MAX_IMAGE_PIXELS = None
DEFAULT_VOCAB_FILE = Path(__file__).resolve().parent.parent / "data" / "zero_label_vocab_broad.txt"
COMPOSITIONAL_TEMPLATES = (
    "{n} on the left", "{n} on the right", "{n} in the center",
    "{n} in the foreground", "{n} in the background",
    "white {n}", "black {n}", "red {n}", "blue {n}", "brown {n}",
    "yellow {n}", "green {n}", "large {n}", "small {n}",
)


# ---------------------------------------------------------------------------
# Utilities, Scheduling, and Losses
# ---------------------------------------------------------------------------

def _amp_ctx(device: str, dtype: torch.dtype):
    return torch.autocast("cuda", dtype=dtype, cache_enabled=False) if str(device).startswith("cuda") else contextlib.nullcontext()


def build_lr_lambda(warmup_steps: int, total_steps: int):
    def _fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
    return _fn


def valid_feature_kd_loss(
    s_feat: torch.Tensor, t_feat: torch.Tensor, nh_frac: float, nw_frac: float, pad_weight: float = 0.25
) -> torch.Tensor:
    """Eq. (2): LN-MSE + (1 - cos) + 0.5*MSE + 0.5*grad_L1 with valid-region + padded-border weighting."""
    s = s_feat.float()
    t = t_feat.float().detach()
    if t.shape[-2:] != s.shape[-2:]:
        t = F.interpolate(t, size=s.shape[-2:], mode="bilinear", align_corners=False)
    h, w = s.shape[-2:]
    nh = max(1, min(h, int(round(nh_frac * h))))
    nw = max(1, min(w, int(round(nw_frac * w))))

    mask = torch.full((1, 1, h, w), float(pad_weight), device=s.device, dtype=torch.float32)
    mask[:, :, :nh, :nw] = 1.0
    denom = mask.sum().clamp(min=1.0)

    s_ln = F.layer_norm(s.permute(0, 2, 3, 1), (s.shape[1],)).permute(0, 3, 1, 2)
    t_ln = F.layer_norm(t.permute(0, 2, 3, 1), (t.shape[1],)).permute(0, 3, 1, 2)
    ln_mse = (((s_ln - t_ln) ** 2).mean(dim=1, keepdim=True) * mask).sum() / denom
    cos_l = ((1.0 - F.cosine_similarity(s, t, dim=1, eps=1e-6)).unsqueeze(1) * mask).sum() / denom
    raw_mse = (((s - t) ** 2).mean(dim=1, keepdim=True) * mask).sum() / denom

    sv, tv = s[:, :, :nh, :nw], t[:, :, :nh, :nw]
    gx = (sv[:, :, :, 1:] - sv[:, :, :, :-1]) - (tv[:, :, :, 1:] - tv[:, :, :, :-1])
    gy = (sv[:, :, 1:, :] - sv[:, :, :-1, :]) - (tv[:, :, 1:, :] - tv[:, :, :-1, :])
    grad_l1 = 0.5 * (gx.abs().mean() + gy.abs().mean()) if (nh > 1 and nw > 1) else s.new_zeros(())
    return ln_mse + cos_l + 0.5 * raw_mse + 0.5 * grad_l1


def compute_text_align_loss(lf_s: torch.Tensor, lm_s: torch.Tensor, lf_t: torch.Tensor) -> torch.Tensor:
    """Eq. (1): Token-wise (1 - cos) + LN-MSE over non-padded tokens."""
    seq = min(int(lf_s.shape[0]), int(lf_t.shape[0]), int(lm_s.shape[1]))
    s = lf_s[:seq].float().transpose(0, 1)
    t = lf_t[:seq].float().detach().transpose(0, 1)
    w = (~lm_s[:, :seq]).float()
    n_tok = w.sum().clamp(min=1.0)
    s_ln = F.layer_norm(s, (s.shape[-1],))
    t_ln = F.layer_norm(t, (t.shape[-1],))
    mse = (((s_ln - t_ln) ** 2).mean(dim=-1) * w).sum() / n_tok
    cos = ((1.0 - F.cosine_similarity(s, t, dim=-1, eps=1e-8)) * w).sum() / n_tok
    return cos + mse


def logit_kd_bce(z_s: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
    """Temperature-smoothed presence/logit KD (T=1 and T=2)."""
    l1 = F.binary_cross_entropy_with_logits(z_s, torch.sigmoid(z_t))
    l2 = 4.0 * F.binary_cross_entropy_with_logits(0.5 * z_s, torch.sigmoid(0.5 * z_t))
    return 0.5 * (l1 + l2)


def valid_mask_loss(logits: torch.Tensor, tgt_logits: torch.Tensor, tgt_bin: torch.Tensor, nh: int, nw: int) -> torch.Tensor:
    """BCE + 0.5*soft_BCE + Dice + 0.4*boundary_BCE inside valid region [:nh, :nw]."""
    lg = logits[..., :nh, :nw].float()
    tb = tgt_bin[..., :nh, :nw].float()
    ts = torch.sigmoid(tgt_logits[..., :nh, :nw].float())

    bce = (
        F.binary_cross_entropy_with_logits(lg, tb, reduction="none").flatten(-2).mean(-1)
        + 0.5 * F.binary_cross_entropy_with_logits(lg, ts, reduction="none").flatten(-2).mean(-1)
    )
    pr, tg = lg.sigmoid().flatten(-2), tb.flatten(-2)
    dice = 1.0 - (2.0 * (pr * tg).sum(-1) + 1e-5) / (pr.sum(-1) + tg.sum(-1) + 1e-5)

    n_slots = max(1, int(dice.numel()))
    lg4, tb4 = lg.reshape(n_slots, 1, nh, nw), tb.reshape(n_slots, 1, nh, nw)
    bnd = ((F.max_pool2d(tb4, 3, 1, 1) + F.max_pool2d(-tb4, 3, 1, 1)) > 0.5).float()
    cnt = bnd.flatten(1).sum(1)
    px = F.binary_cross_entropy_with_logits(lg4, tb4, reduction="none")
    bnd_bce = torch.where(cnt > 0.5, (px * bnd).flatten(1).sum(1) / cnt.clamp(min=1.0), torch.zeros_like(cnt)).reshape(dice.shape)
    return (bce + dice + 0.4 * bnd_bce).mean()


def _giou_matrix_np(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    lt = np.maximum(b1[:, None, :2], b2[None, :, :2])
    rb = np.minimum(b1[:, None, 2:], b2[None, :, 2:])
    inter = np.clip(rb - lt, 0.0, None).prod(axis=-1)
    a1 = np.clip(b1[:, 2:] - b1[:, :2], 0.0, None).prod(axis=-1)
    a2 = np.clip(b2[:, 2:] - b2[:, :2], 0.0, None).prod(axis=-1)
    union = np.maximum(a1[:, None] + a2[None, :] - inter, 1e-6)
    clt = np.minimum(b1[:, None, :2], b2[None, :, :2])
    crb = np.maximum(b1[:, None, 2:], b2[None, :, 2:])
    c_area = np.maximum(np.clip(crb - clt, 0.0, None).prod(axis=-1), 1e-6)
    return inter / union - (c_area - union) / c_area


def _cxcywh_to_xyxy(b: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def grounding_kd_loss(
    s_out: dict[str, torch.Tensor],
    t_out: dict[str, torch.Tensor],
    aux_dec_w: float = 0.4,
) -> tuple[torch.Tensor, list[tuple[np.ndarray, np.ndarray]]]:
    """Eq. (3): Presence + Hungarian box/cls/query KD + zero-extra-FLOP intermediate decoder supervision."""
    s_pres = s_out["presence_logit_dec"][-1].float().squeeze(-1)
    t_pres = t_out["presence_logit_dec"][-1].float().detach().squeeze(-1)
    loss_pres = logit_kd_bce(s_pres, t_pres)

    # Within-image positive vs. negative presence margin
    pos_m, neg_m = t_pres > 0.0, t_pres < -0.5
    if pos_m.any() and neg_m.any():
        diff = s_pres[pos_m].unsqueeze(1) - s_pres[neg_m].unsqueeze(0)
        loss_pres = loss_pres + 0.25 * F.softplus(1.5 - diff).mean()

    s_boxes_all = s_out["pred_boxes"].float()
    t_boxes_all = t_out["pred_boxes"].float().detach()
    s_logits_all = s_out["pred_logits"].float().squeeze(-1)
    t_logits_all = t_out["pred_logits"].float().detach().squeeze(-1)
    bsz = s_boxes_all.shape[0]

    loss_box = s_pres.new_zeros(())
    loss_cls = s_pres.new_zeros(())
    matches: list[tuple[np.ndarray, np.ndarray]] = []
    n_matched_imgs = 0

    for b in range(bsz):
        t_prob = torch.sigmoid(t_logits_all[b]) * torch.sigmoid(t_pres[b])
        keep = torch.nonzero(t_prob > 0.25, as_tuple=False).squeeze(-1)
        if keep.numel() == 0:
            matches.append((np.empty(0, np.int64), np.empty(0, np.int64)))
            continue
        sb_xy = _cxcywh_to_xyxy(s_boxes_all[b]).detach().cpu().numpy()
        tb_xy = _cxcywh_to_xyxy(t_boxes_all[b, keep]).detach().cpu().numpy()
        l1_c = np.abs(s_boxes_all[b].detach().cpu().numpy()[:, None, :] - t_boxes_all[b, keep].cpu().numpy()[None, :, :]).sum(-1)
        cost = 5.0 * l1_c - 2.0 * _giou_matrix_np(sb_xy, tb_xy)
        ri, ci = linear_sum_assignment(cost)
        ti = keep.cpu().numpy()[ci]
        matches.append((ri, ti))
        n_matched_imgs += 1

        sb_m = s_boxes_all[b, ri]
        tb_m = t_boxes_all[b, ti]
        giou_diag = np.diag(_giou_matrix_np(_cxcywh_to_xyxy(sb_m).detach().cpu().numpy(), _cxcywh_to_xyxy(tb_m).cpu().numpy()))
        loss_box = loss_box + 5.0 * F.l1_loss(sb_m, tb_m) + 2.0 * (1.0 - torch.as_tensor(giou_diag, device=sb_m.device, dtype=torch.float32).mean())
        loss_cls = loss_cls + logit_kd_bce(s_logits_all[b, ri], t_logits_all[b, ti])

    denom = float(max(1, n_matched_imgs))
    total = loss_pres + (loss_box + loss_cls) / denom

    # Intermediate decoder layer supervision reusing final Hungarian matching (zero extra CPU matching)
    if aux_dec_w > 0.0 and "aux_outputs" in s_out and "aux_outputs" in t_out:
        n_aux = min(len(s_out["aux_outputs"]), len(t_out["aux_outputs"]))
        aux_l = s_pres.new_zeros(())
        for l_idx in range(n_aux):
            sa, ta = s_out["aux_outputs"][l_idx], t_out["aux_outputs"][l_idx]
            if "presence_logit_dec" in sa and "presence_logit_dec" in ta:
                aux_l = aux_l + logit_kd_bce(sa["presence_logit_dec"].float().squeeze(-1), ta["presence_logit_dec"].float().detach().squeeze(-1))
            for b, (ri, ti) in enumerate(matches):
                if len(ri) > 0:
                    aux_l = aux_l + (2.0 * F.l1_loss(sa["pred_boxes"][b, ri].float(), ta["pred_boxes"][b, ti].float().detach())
                                     + logit_kd_bce(sa["pred_logits"][b, ri].float().squeeze(-1), ta["pred_logits"][b, ti].float().detach().squeeze(-1))) / denom
        if n_aux > 0:
            total = total + float(aux_dec_w) * (aux_l / float(n_aux))
    return total, matches


# ---------------------------------------------------------------------------
# Unlabeled Multi-Zip Pool, Vocabulary, and Teacher Feature Cache
# ---------------------------------------------------------------------------

def load_vocab(vocab_file: str | Path = "") -> list[str]:
    p = Path(str(vocab_file).strip()) if str(vocab_file).strip() else DEFAULT_VOCAB_FILE
    if not p.exists():
        p = Path(__file__).resolve().parent.parent / p
    phrases = [" ".join(ln.strip().lower().split()) for ln in p.read_text().splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    return list(dict.fromkeys(ph for ph in phrases if len(ph) >= 2))


def sample_candidates(vocab: list[str], rng: random.Random, k_pool: int, pos_hint: list[str] | None = None) -> list[str]:
    out, seen = [], set()
    for p in (pos_hint or [])[:2]:
        s = p.strip().lower()
        if s and s not in seen:
            seen.add(s); out.append(s)
    if pos_hint and len(out) < k_pool and rng.random() < 0.5:
        bn = rng.choice(pos_hint)
        if len(bn.split()) <= 2:
            c = rng.choice(COMPOSITIONAL_TEMPLATES).format(n=bn)
            if c not in seen:
                seen.add(c); out.append(c)
    while len(out) < k_pool and len(seen) < len(vocab):
        c = rng.choice(vocab)
        if c not in seen:
            seen.add(c); out.append(c)
    return out


class UnlabeledImagePool(Dataset):
    """Unlabeled RGB image pool over one or more zip archives (strictly .jpg images only)."""

    def __init__(self, zip_specs: list[tuple[str, str]], img_size: int = 1024, crop_prob: float = 0.0):
        self.img_size = int(img_size)
        self.crop_prob = float(crop_prob)
        self.items: list[tuple[str, str]] = []
        self._readers: dict[tuple[int, str], LazyZipReader] = {}
        for zp, prefix in zip_specs:
            if not Path(zp).exists():
                continue
            with zipfile.ZipFile(zp, "r") as zf:
                for n in sorted(zf.namelist()):
                    nl = n.lower()
                    if nl.endswith((".jpg", ".jpeg")) and (not prefix or n.startswith(prefix)) and "val" not in nl and "mask" not in nl:
                        self.items.append((zp, n))

    def __len__(self) -> int:
        return len(self.items)

    def _read_rgb(self, zp: str, member: str) -> np.ndarray:
        key = (os.getpid(), zp)
        if key not in self._readers:
            self._readers[key] = LazyZipReader(zp)
        return self._readers[key].read_rgb(member)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        zp, member = self.items[idx]
        rgb = self._read_rgb(zp, member)
        if self.crop_prob > 0.0 and random.random() < self.crop_prob:
            h, w = rgb.shape[:2]
            sc = random.uniform(0.55, 0.85)
            ch, cw = max(32, int(h * sc)), max(32, int(w * sc))
            y0, x0 = random.randint(0, max(0, h - ch)), random.randint(0, max(0, w - cw))
            rgb = rgb[y0 : y0 + ch, x0 : x0 + cw]
        x, meta = preprocess_letterbox(rgb, self.img_size)
        return {"id": f"{Path(zp).stem}:{member}", "rgb": rgb, "x": x, "meta": meta}


class TeacherTrunkCache:
    """Read-only sharded zip cache of precomputed FP16 SAM 3 vision trunk features xs[-1]."""

    def __init__(self, cache_dir: str | Path | None):
        self.dir = Path(cache_dir) if cache_dir else None
        self.index: dict[str, Path] = {}
        self._zips: dict[tuple[int, Path], zipfile.ZipFile] = {}
        if self.dir and self.dir.exists():
            for sp in sorted(self.dir.glob("shard_*.zip")):
                with zipfile.ZipFile(sp, "r") as zf:
                    for n in zf.namelist():
                        self.index[n] = sp

    @property
    def enabled(self) -> bool:
        return len(self.index) > 0

    def load(self, key: str) -> torch.Tensor | None:
        sp = self.index.get(key)
        if sp is None:
            return None
        zk = (os.getpid(), sp)
        if zk not in self._zips:
            self._zips[zk] = zipfile.ZipFile(sp, "r")
        arr = np.load(io.BytesIO(self._zips[zk].read(key)))
        return torch.from_numpy(arr)


def resolve_zip_specs(args: argparse.Namespace) -> list[tuple[str, str]]:
    specs: list[tuple[str, str]] = []
    primary = Path(args.data_dir) / "train2017.zip"
    if primary.exists():
        specs.append((str(primary), ""))
    for entry in (args.extra_unlabeled_zips or "").split(","):
        entry = entry.strip()
        if not entry:
            continue
        zp, pref = entry.split(":", 1) if ":" in entry else (entry, "")
        specs.append((zp, pref))
    return specs


# ---------------------------------------------------------------------------
# SAM 3 Teacher Loading & Feature Reconstruction
# ---------------------------------------------------------------------------

def load_frozen_sam3_teacher(repos_dir: str, device: str):
    ensure_repo_paths(repos_dir)
    from sam3.model_builder import build_sam3_image_model
    sam3 = build_sam3_image_model(enable_inst_interactivity=True).to(device).eval()
    for p in sam3.parameters():
        p.requires_grad_(False)
    return sam3


@torch.no_grad()
def teacher_vision_forward(sam3, rgbs: list[np.ndarray], device: str, amp_dtype: torch.dtype) -> dict[str, Any]:
    xs = torch.stack([preprocess_letterbox(im, 1008)[0] for im in rgbs], dim=0).to(device)
    with _amp_ctx(device, amp_dtype):
        return sam3.backbone.forward_image(xs)


def save_student_ckpt(model: SAM3StudentModel, out_path: str | Path, extra: dict[str, Any] | None = None) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()},
        "backbone": model.backbone_name,
        "neck_variant": model.neck_variant,
        "img_size": model.img_size,
        "text_layers": model.text_layers,
        "text_svd_rank": model.text_svd_rank,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, p)
    print(f"Saved checkpoint -> {p} ({p.stat().st_size / (1024 * 1024):.1f} MB)")


# ---------------------------------------------------------------------------
# Distillation Stages
# ---------------------------------------------------------------------------

def build_teacher_cache(args: argparse.Namespace, sam3, device: str, amp_dtype: torch.dtype) -> None:
    pool = UnlabeledImagePool(resolve_zip_specs(args), img_size=1008)
    out_dir = Path(args.teacher_cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_sz = max(1, int(args.cache_shard_size))
    limit = int(args.cache_max_images) if args.cache_max_images > 0 else len(pool)
    n_total = min(limit, len(pool))
    print(f"Caching FP16 SAM 3 trunk features for {n_total} images -> {out_dir}")
    for s0 in range(0, n_total, shard_sz):
        sp = out_dir / f"shard_{s0 // shard_sz:05d}.zip"
        with zipfile.ZipFile(sp, "w", compression=zipfile.ZIP_STORED) as zf:
            for idx in range(s0, min(n_total, s0 + shard_sz)):
                item = pool[idx]
                x = preprocess_letterbox(item["rgb"], 1008)[0].unsqueeze(0).to(device)
                with torch.no_grad(), _amp_ctx(device, amp_dtype):
                    xs = sam3.backbone.vision_backbone.trunk(x)[-1].half().cpu().numpy()
                buf = io.BytesIO()
                np.save(buf, xs[0])
                zf.writestr(f"{item['id']}.npy", buf.getvalue())


def run_phase_text_align(args: argparse.Namespace, model: SAM3StudentModel, sam3, device: str, amp_dtype: torch.dtype) -> None:
    vocab = load_vocab(args.vocab_file)
    for p in model.parameters():
        p.requires_grad_(False)
    params = [p for n, p in model.text_encoder.named_parameters() if not n.startswith("emb_u.")]
    for p in params:
        p.requires_grad_(True)
    model.text_encoder.train()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(max(1, args.steps // 10), args.steps))
    rng = random.Random(42)

    for step in range(1, args.steps + 1):
        batch = ["visual"] + [rng.choice(vocab) for _ in range(max(1, args.batch_size - 1))]
        with torch.no_grad(), _amp_ctx(device, amp_dtype):
            t_out = sam3.backbone.forward_text(batch, device=device)
        with _amp_ctx(device, amp_dtype):
            s_out = model.encode_text(batch)
            loss = compute_text_align_loss(s_out["language_features"], s_out["language_mask"], t_out["language_features"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        if step % 100 == 0 or step == args.steps:
            print(f"[text_align] step {step}/{args.steps} loss={loss.item():.4f}")
    save_student_ckpt(model, args.out_ckpt)


def run_phase_pyramid(args: argparse.Namespace, model: SAM3StudentModel, sam3, device: str, amp_dtype: torch.dtype) -> None:
    pool = UnlabeledImagePool(resolve_zip_specs(args), img_size=args.img_size)
    loader = DataLoader(pool, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=lambda b: b, drop_last=True)
    for p in model.parameters():
        p.requires_grad_(False)
    params = list(model.trunk.parameters()) + list(model.neck.parameters())
    for p in params:
        p.requires_grad_(True)
    model.trunk.train(); model.neck.train()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(max(1, args.steps // 10), args.steps))

    it = iter(loader)
    for step in range(1, args.steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader); batch = next(it)
        rgbs = [b["rgb"] for b in batch]
        xs = torch.stack([b["x"] for b in batch], dim=0).to(device)
        nh_f = float(np.mean([b["meta"]["nh"] / float(args.img_size) for b in batch]))
        nw_f = float(np.mean([b["meta"]["nw"] / float(args.img_size) for b in batch]))

        t_vis = teacher_vision_forward(sam3, rgbs, device, amp_dtype)
        with _amp_ctx(device, amp_dtype):
            s_vis = model.forward_image(xs)
            loss = xs.new_zeros(())
            for lvl, pw in enumerate((0.10, 0.10, 0.25)):
                loss = loss + valid_feature_kd_loss(s_vis["backbone_fpn"][lvl], t_vis["backbone_fpn"][lvl], nh_f, nw_f, pw)
                loss = loss + valid_feature_kd_loss(s_vis["sam2_backbone_out"]["backbone_fpn"][lvl], t_vis["sam2_backbone_out"]["backbone_fpn"][lvl], nh_f, nw_f, pw)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        if step % 100 == 0 or step == args.steps:
            print(f"[pyramid] step {step}/{args.steps} loss={loss.item():.4f}")
    save_student_ckpt(model, args.out_ckpt)


def run_phase_grounding(args: argparse.Namespace, model: SAM3StudentModel, sam3, device: str, amp_dtype: torch.dtype) -> None:
    vocab = load_vocab(args.vocab_file)
    pool = UnlabeledImagePool(resolve_zip_specs(args), img_size=args.img_size, crop_prob=args.multiscale_crop_prob)
    loader = DataLoader(pool, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=lambda b: b, drop_last=True)

    # Freeze DETR, readout, text encoder, and interactive heads (preserving long-tail vocabulary calibration)
    for p in model.parameters():
        p.requires_grad_(False)
    for m in (model.text_encoder, model.grounding_head, model.prompt_encoder, model.mask_decoder):
        m.eval()
    model.neck.train()
    model.grounding_head.segmentation_head.train()
    params = list(model.neck.parameters()) + list(model.grounding_head.segmentation_head.parameters())
    if not args.freeze_trunk:
        model.trunk.train()
        params = list(model.trunk.parameters()) + params
    else:
        model.trunk.eval()
    for p in params:
        p.requires_grad_(True)

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(max(1, args.steps // 10), args.steps))
    rng = random.Random(42)

    it = iter(loader)
    for step in range(1, args.steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader); batch = next(it)
        rgbs = [b["rgb"] for b in batch]
        xs = torch.stack([b["x"] for b in batch], dim=0).to(device)
        cands = sample_candidates(vocab, rng, args.prompts_per_image)

        with torch.no_grad(), _amp_ctx(device, amp_dtype):
            t_vis = teacher_vision_forward(sam3, rgbs, device, amp_dtype)
            t_txt = sam3.backbone.forward_text(cands, device=device)
            t_out = sam3.forward_grounding(t_vis, t_txt)

        with _amp_ctx(device, amp_dtype):
            s_vis = model.forward_image(xs)
            s_txt = model.encode_text(cands)
            s_out = model.forward_grounding(s_vis, s_txt)
            loss, _ = grounding_kd_loss(s_out, t_out, aux_dec_w=args.aux_dec_weight)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        if step % 100 == 0 or step == args.steps:
            print(f"[grounding] step {step}/{args.steps} loss={loss.item():.4f}")
    save_student_ckpt(model, args.out_ckpt)


def run_phase_wiseft(args: argparse.Namespace) -> None:
    """Eq. (4): WiSE-FT linear weight interpolation theta_alpha = (1-a)*theta_a + a*theta_b."""
    a = torch.load(args.wiseft_a, map_location="cpu", weights_only=False)
    b = torch.load(args.wiseft_b, map_location="cpu", weights_only=False)
    sd_a, sd_b = a["model_state_dict"], b["model_state_dict"]
    alpha = float(args.alpha)
    merged = {}
    for k, vb in sd_b.items():
        if k in sd_a and sd_a[k].shape == vb.shape and vb.is_floating_point():
            merged[k] = ((1.0 - alpha) * sd_a[k].float() + alpha * vb.float()).to(vb.dtype)
        else:
            merged[k] = vb.clone()
    out = dict(b)
    out["model_state_dict"] = merged
    Path(args.out_ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out_ckpt)
    print(f"Saved WiSE-FT (alpha={alpha:.2f}) -> {args.out_ckpt}")


def _sample_error_click(tgt: np.ndarray, prd: np.ndarray, rng: random.Random) -> tuple[float, float, int]:
    """Peak Euclidean distance-transform corrective click on error region (tgt ^ prd)."""
    h, w = tgt.shape
    fn, fp = tgt & (~prd), (~tgt) & prd
    def _peak(reg):
        if not reg.any():
            return 0.0, w // 2, h // 2
        dt = cv2.distanceTransform(np.pad(reg.astype(np.uint8), 1), cv2.DIST_L2, 0)[1 : h + 1, 1 : w + 1]
        m = float(dt.max())
        ys, xs = np.nonzero(dt >= 0.65 * m)
        k = rng.randrange(len(ys))
        return m, int(xs[k]), int(ys[k])
    fn_d, fx, fy = _peak(fn)
    fp_d, bx, by = _peak(fp)
    return (float(fx) * 4.0 + 2.0, float(fy) * 4.0 + 2.0, 1) if fn_d >= fp_d else (float(bx) * 4.0 + 2.0, float(by) * 4.0 + 2.0, 0)


def run_phase_interactive(args: argparse.Namespace, model: SAM3StudentModel, sam3, device: str, amp_dtype: torch.dtype) -> None:
    pool = UnlabeledImagePool(resolve_zip_specs(args), img_size=args.img_size, crop_prob=args.multiscale_crop_prob)
    loader = DataLoader(pool, batch_size=1, shuffle=True, num_workers=args.num_workers, collate_fn=lambda b: b)

    # Freeze vision backbone, neck, text tower, DETR, and concept mask head (zero concept drift)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    params = list(model.prompt_encoder.parameters()) + list(model.mask_decoder.parameters())
    for p in params:
        p.requires_grad_(True)
    model.prompt_encoder.train(); model.mask_decoder.train()

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(max(1, args.steps // 10), args.steps))
    rng = random.Random(42)

    it = iter(loader)
    for step in range(1, args.steps + 1):
        try:
            item = next(it)[0]
        except StopIteration:
            it = iter(loader); item = next(it)[0]
        rgb, x, meta = item["rgb"], item["x"].unsqueeze(0).to(device), item["meta"]
        nh224, nw224 = max(1, meta["nh"] // 4), max(1, meta["nw"] // 4)

        # Sample teacher proposal from a random interior point (hole-filling disabled)
        py, px = rng.uniform(0.15, 0.85) * meta["nh"], rng.uniform(0.15, 0.85) * meta["nw"]
        with torch.no_grad(), _amp_ctx(device, amp_dtype):
            t_vis = teacher_vision_forward(sam3, [rgb], device, amp_dtype)
            s_vis = model.forward_image(x)
            pt_t = torch.tensor([[[px, py]]], device=device, dtype=torch.float32)
            lb_t = torch.tensor([[1]], device=device, dtype=torch.int64)
            t_low, t_iou = sam3.inst_interactive_predictor.predict_masks_from_features(t_vis, pt_t, lb_t, multimask_output=True)
            best_t = int(t_iou[0].argmax())
            tgt_lg = F.interpolate(t_low[:, best_t : best_t + 1], size=(args.img_size // 4, args.img_size // 4), mode="bilinear", align_corners=False)
            tgt_bin = (tgt_lg > 0.0).float()

        # Stateful multi-click rollout (Eq. 5 + DT corrective clicks 2..N)
        pts_list, lbls_list = [[px, py]], [1]
        low_in = None
        total_loss = x.new_zeros(())
        for clk in range(int(args.num_rollout_clicks)):
            p_ten = torch.tensor([pts_list], device=device, dtype=torch.float32)
            l_ten = torch.tensor([lbls_list], device=device, dtype=torch.int64)
            with _amp_ctx(device, amp_dtype):
                s_lg, s_iou = model.predict_interactive_masks(s_vis, points=(p_ten, l_ten), mask_input=low_in, multimask_output=(clk == 0))
                if clk == 0:
                    slot_losses = [valid_mask_loss(s_lg[:, k : k + 1], tgt_lg, tgt_bin, nh224, nw224) for k in range(s_lg.shape[1])]
                    best_k = int(torch.stack(slot_losses).argmin())
                    total_loss = total_loss + slot_losses[best_k]
                    cur_lg = s_lg[:, best_k : best_k + 1]
                else:
                    total_loss = total_loss + valid_mask_loss(s_lg, tgt_lg, tgt_bin, nh224, nw224)
                    cur_lg = s_lg
            low_in = cur_lg.detach().clamp(-32.0, 32.0)
            nx, ny, nl = _sample_error_click(
                (tgt_bin[0, 0, :nh224, :nw224] > 0.5).cpu().numpy(),
                (cur_lg[0, 0, :nh224, :nw224] > 0.0).detach().cpu().numpy(),
                rng,
            )
            pts_list.append([nx, ny]); lbls_list.append(nl)

        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        if step % 100 == 0 or step == args.steps:
            print(f"[interactive] step {step}/{args.steps} loss={total_loss.item():.4f}")
    save_student_ckpt(model, args.out_ckpt)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EfficientViT-SAM3 Three-Stage Label-Free Distillation")
    p.add_argument("--phase", type=str, default="", choices=("", "text_align", "pyramid", "grounding", "wiseft", "interactive"))
    p.add_argument("--backbone", type=str, default="efficientvit_l1", choices=("efficientvit_l1", "convnext_base_w"))
    p.add_argument("--neck_variant", type=str, default="dual_global", choices=("dual", "dual_global"))
    p.add_argument("--img_size", type=int, default=1024)
    p.add_argument("--data_dir", type=str, default=AUTO_DATA_DIR)
    p.add_argument("--repos_dir", type=str, default=AUTO_REPOS_DIR)
    p.add_argument("--extra_unlabeled_zips", type=str, default="")
    p.add_argument("--vocab_file", type=str, default=str(DEFAULT_VOCAB_FILE))
    p.add_argument("--init_ckpt", type=str, default="")
    p.add_argument("--warmstart_student_ckpt", type=str, default="")
    p.add_argument("--out_ckpt", type=str, default="checkpoints/efficientvit_sam3_136m.pt")
    p.add_argument("--wiseft_a", type=str, default="")
    p.add_argument("--wiseft_b", type=str, default="")
    p.add_argument("--alpha", type=float, default=0.50)
    p.add_argument("--build_teacher_cache", action="store_true")
    p.add_argument("--teacher_cache_dir", type=str, default="")
    p.add_argument("--cache_max_images", type=int, default=0)
    p.add_argument("--cache_shard_size", type=int, default=128)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--prompts_per_image", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--aux_dec_weight", type=float, default=0.4)
    p.add_argument("--multiscale_crop_prob", type=float, default=0.25)
    p.add_argument("--num_rollout_clicks", type=int, default=4)
    p.add_argument("--freeze_trunk", action="store_true")
    p.add_argument("--num_workers", type=int, default=4)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.phase == "wiseft":
        run_phase_wiseft(args)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = torch.bfloat16 if (device == "cuda" and cuda_supports_hw_bf16()) else torch.float16
    sam3 = load_frozen_sam3_teacher(args.repos_dir, device)

    if args.build_teacher_cache:
        build_teacher_cache(args, sam3, device, amp_dtype)
        return

    ckpt_in = args.init_ckpt or args.warmstart_student_ckpt
    if ckpt_in:
        model = load_student_model(ckpt_in, repos_dir=args.repos_dir, device=device, img_size=args.img_size)
    else:
        model = SAM3StudentModel(
            backbone=args.backbone, neck_variant=args.neck_variant, img_size=args.img_size, repos_dir=args.repos_dir
        ).to(device)

    dispatch = {
        "text_align": run_phase_text_align,
        "pyramid": run_phase_pyramid,
        "grounding": run_phase_grounding,
        "interactive": run_phase_interactive,
    }
    if args.phase not in dispatch:
        raise ValueError("Specify --build_teacher_cache or --phase {text_align,pyramid,grounding,wiseft,interactive}")
    dispatch[args.phase](args, model, sam3, device, amp_dtype)


if __name__ == "__main__":
    main()
