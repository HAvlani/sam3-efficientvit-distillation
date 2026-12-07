"""Three-stage label-free distillation pipeline for EfficientViT-SAM3."""
from __future__ import annotations

import argparse
import contextlib
import math
import os
import random
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from losses import compute_text_align_loss, grounding_kd_loss, valid_feature_kd_loss, valid_mask_loss
from model import AUTO_DATA_DIR, AUTO_REPOS_DIR, LazyZipReader, SAM3StudentModel, ensure_repo_paths, load_student_model, preprocess_letterbox
from portability import cuda_supports_hw_bf16

Image.MAX_IMAGE_PIXELS = None
DEFAULT_VOCAB_FILE = Path(__file__).resolve().parent.parent / "data" / "zero_label_vocab_broad.txt"
TEMPLATES = ("{n} on the left", "{n} on the right", "{n} in the center", "{n} in the foreground", "{n} in the background", "white {n}", "black {n}", "red {n}", "blue {n}", "brown {n}", "yellow {n}", "green {n}", "large {n}", "small {n}")


def _amp_ctx(device: str, dtype: torch.dtype):
    return torch.autocast("cuda", dtype=dtype, cache_enabled=False) if str(device).startswith("cuda") else contextlib.nullcontext()


def _make_opt_sched(params: list[torch.nn.Parameter], lr: float, steps: int):
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warm) / max(1, steps - warm))))
    )
    return opt, sched


def _step_opt(loss: torch.Tensor, params: list[torch.nn.Parameter], opt, sched) -> None:
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()


def _cycle(loader):
    while True:
        yield from loader


def load_vocab(vocab_file: str | Path = "") -> list[str]:
    p = Path(str(vocab_file).strip()) if str(vocab_file).strip() else DEFAULT_VOCAB_FILE
    p = p if p.exists() else (Path(__file__).resolve().parent.parent / p)
    return list(dict.fromkeys(" ".join(ln.strip().lower().split()) for ln in p.read_text().splitlines() if ln.strip() and not ln.lstrip().startswith("#") and len(ln.strip()) >= 2))


def sample_candidates(vocab: list[str], rng: random.Random, k_pool: int, pos_hint: list[str] | None = None) -> list[str]:
    out, seen = [], set()
    for p in (pos_hint or [])[:2]:
        s = p.strip().lower()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    if pos_hint and len(out) < k_pool and rng.random() < 0.5 and len((bn := rng.choice(pos_hint)).split()) <= 2:
        c = rng.choice(TEMPLATES).format(n=bn)
        if c not in seen:
            seen.add(c)
            out.append(c)
    while len(out) < k_pool and len(seen) < len(vocab):
        if (c := rng.choice(vocab)) not in seen:
            seen.add(c)
            out.append(c)
    return out


class UnlabeledImagePool(Dataset):
    """Unlabeled RGB image pool over one or more zip archives (.jpg only)."""

    def __init__(self, zip_specs: list[tuple[str, str]], img_size: int = 1024, crop_prob: float = 0.0):
        self.img_size, self.crop_prob, self.items, self._readers = int(img_size), float(crop_prob), [], {}
        for zp, prefix in zip_specs:
            if Path(zp).exists():
                with zipfile.ZipFile(zp, "r") as zf:
                    self.items.extend((zp, n) for n in sorted(zf.namelist()) if n.lower().endswith((".jpg", ".jpeg")) and (not prefix or n.startswith(prefix)) and "val" not in n.lower() and "mask" not in n.lower())

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        zp, member = self.items[idx]
        key = (os.getpid(), zp)
        rgb = self._readers.setdefault(key, LazyZipReader(zp)).read_rgb(member)
        if self.crop_prob > 0.0 and random.random() < self.crop_prob:
            h, w = rgb.shape[:2]
            sc = random.uniform(0.55, 0.85)
            ch, cw = max(32, int(h * sc)), max(32, int(w * sc))
            y0, x0 = random.randint(0, max(0, h - ch)), random.randint(0, max(0, w - cw))
            rgb = rgb[y0 : y0 + ch, x0 : x0 + cw]
        x, (nh, nw), orig_hw = preprocess_letterbox(rgb, self.img_size)
        return {"id": f"{Path(zp).stem}:{member}", "rgb": rgb, "x": x, "meta": {"nh": nh, "nw": nw, "orig_hw": orig_hw}}


def resolve_zip_specs(args: argparse.Namespace) -> list[tuple[str, str]]:
    specs = [(str(p), "") for p in [Path(args.data_dir) / "train2017.zip"] if p.exists()]
    for e in (args.extra_unlabeled_zips or "").split(","):
        if e.strip():
            specs.append(tuple(e.strip().split(":", 1)) if ":" in e else (e.strip(), ""))  # type: ignore[arg-type]
    return specs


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
    torch.save({"state_dict": {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}, "backbone_name": model.backbone_name, "neck_variant": model.neck_variant, "img_size": model.img_size, "text_layers": model.text_layers, "text_rank": model.text_rank, **(extra or {})}, p)
    print(f"Saved checkpoint -> {p} ({p.stat().st_size / (1024 * 1024):.1f} MB)")


def run_phase_text_align(args: argparse.Namespace, model: SAM3StudentModel, sam3, device: str, amp_dtype: torch.dtype) -> None:
    vocab, rng = load_vocab(args.vocab_file), random.Random(42)
    for p in model.parameters():
        p.requires_grad_(False)
    params = [p for n, p in model.text_encoder.named_parameters() if not n.startswith("emb_u.")]
    model.text_encoder.train()
    opt, sched = _make_opt_sched(params, args.lr, args.steps)
    for step in range(1, args.steps + 1):
        batch = ["visual"] + [rng.choice(vocab) for _ in range(max(1, args.batch_size - 1))]
        with torch.no_grad(), _amp_ctx(device, amp_dtype):
            t_out = sam3.backbone.forward_text(batch, device=device)
        with _amp_ctx(device, amp_dtype):
            s_out = model.encode_text(batch)
            loss = compute_text_align_loss(s_out["language_features"], s_out["language_mask"], t_out["language_features"])
        _step_opt(loss, params, opt, sched)
        if step % 100 == 0 or step == args.steps:
            print(f"[text_align] step {step}/{args.steps} loss={loss.item():.4f}")
    save_student_ckpt(model, args.out_ckpt)


def run_phase_pyramid(args: argparse.Namespace, model: SAM3StudentModel, sam3, device: str, amp_dtype: torch.dtype) -> None:
    it = _cycle(DataLoader(UnlabeledImagePool(resolve_zip_specs(args), args.img_size), batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=lambda b: b, drop_last=True))
    for p in model.parameters():
        p.requires_grad_(False)
    params = list(model.trunk.parameters()) + list(model.neck.parameters())
    model.trunk.train()
    model.neck.train()
    opt, sched = _make_opt_sched(params, args.lr, args.steps)
    for step in range(1, args.steps + 1):
        batch = next(it)
        xs = torch.stack([b["x"] for b in batch], 0).to(device)
        nh_f, nw_f = float(np.mean([b["meta"]["nh"] / args.img_size for b in batch])), float(np.mean([b["meta"]["nw"] / args.img_size for b in batch]))
        t_vis = teacher_vision_forward(sam3, [b["rgb"] for b in batch], device, amp_dtype)
        with _amp_ctx(device, amp_dtype):
            s_vis = model.forward_image(xs)
            loss = sum(valid_feature_kd_loss(s_vis["backbone_fpn"][lvl], t_vis["backbone_fpn"][lvl], nh_f, nw_f, pw) + valid_feature_kd_loss(s_vis["sam2_backbone_out"]["backbone_fpn"][lvl], t_vis["sam2_backbone_out"]["backbone_fpn"][lvl], nh_f, nw_f, pw) for lvl, pw in enumerate((0.10, 0.10, 0.25)))
        _step_opt(loss, params, opt, sched)
        if step % 100 == 0 or step == args.steps:
            print(f"[pyramid] step {step}/{args.steps} loss={loss.item():.4f}")
    save_student_ckpt(model, args.out_ckpt)


def run_phase_grounding(args: argparse.Namespace, model: SAM3StudentModel, sam3, device: str, amp_dtype: torch.dtype) -> None:
    vocab, rng = load_vocab(args.vocab_file), random.Random(42)
    it = _cycle(DataLoader(UnlabeledImagePool(resolve_zip_specs(args), args.img_size, args.multiscale_crop_prob), batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=lambda b: b, drop_last=True))
    for p in model.parameters():
        p.requires_grad_(False)
    for m in (model.text_encoder, model.grounding_head, model.prompt_encoder, model.mask_decoder):
        m.eval()
    model.neck.train()
    model.grounding_head.segmentation_head.train()
    params = list(model.neck.parameters()) + list(model.grounding_head.segmentation_head.parameters()) + ([] if args.freeze_trunk else list(model.trunk.parameters()))
    model.trunk.eval() if args.freeze_trunk else model.trunk.train()
    opt, sched = _make_opt_sched(params, args.lr, args.steps)
    for step in range(1, args.steps + 1):
        batch = next(it)
        cands = sample_candidates(vocab, rng, args.prompts_per_image)
        with torch.no_grad(), _amp_ctx(device, amp_dtype):
            t_out = sam3.forward_grounding(teacher_vision_forward(sam3, [b["rgb"] for b in batch], device, amp_dtype), sam3.backbone.forward_text(cands, device=device))
        with _amp_ctx(device, amp_dtype):
            loss, _ = grounding_kd_loss(model.forward_grounding(model.forward_image(torch.stack([b["x"] for b in batch], 0).to(device)), model.encode_text(cands)), t_out, aux_dec_w=args.aux_dec_weight)
        _step_opt(loss, params, opt, sched)
        if step % 100 == 0 or step == args.steps:
            print(f"[grounding] step {step}/{args.steps} loss={loss.item():.4f}")
    save_student_ckpt(model, args.out_ckpt)


def run_phase_wiseft(args: argparse.Namespace) -> None:
    a, b = torch.load(args.wiseft_a, map_location="cpu", weights_only=False), torch.load(args.wiseft_b, map_location="cpu", weights_only=False)
    key = "state_dict" if "state_dict" in b else "model_state_dict"
    sd_a, sd_b, alpha = a[key], b[key], float(args.alpha)
    out = {**b, key: {k: (((1.0 - alpha) * sd_a[k].float() + alpha * vb.float()).to(vb.dtype) if (k in sd_a and sd_a[k].shape == vb.shape and vb.is_floating_point()) else vb.clone()) for k, vb in sd_b.items()}}
    Path(args.out_ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out_ckpt)
    print(f"Saved WiSE-FT (alpha={alpha:.2f}) -> {args.out_ckpt}")


def _sample_error_click(tgt: np.ndarray, prd: np.ndarray, rng: random.Random) -> tuple[float, float, int]:
    h, w = tgt.shape
    def _peak(reg):
        if not reg.any():
            return 0.0, w // 2, h // 2
        dt = cv2.distanceTransform(np.pad(reg.astype(np.uint8), 1), cv2.DIST_L2, 0)[1 : h + 1, 1 : w + 1]
        ys, xs = np.nonzero(dt >= 0.65 * float(dt.max()))
        k = rng.randrange(len(ys))
        return float(dt.max()), int(xs[k]), int(ys[k])
    fn_d, fx, fy = _peak(tgt & (~prd))
    fp_d, bx, by = _peak((~tgt) & prd)
    return (fx * 4.0 + 2.0, fy * 4.0 + 2.0, 1) if fn_d >= fp_d else (bx * 4.0 + 2.0, by * 4.0 + 2.0, 0)


def run_phase_interactive(args: argparse.Namespace, model: SAM3StudentModel, sam3, device: str, amp_dtype: torch.dtype) -> None:
    it = _cycle(DataLoader(UnlabeledImagePool(resolve_zip_specs(args), args.img_size, args.multiscale_crop_prob), batch_size=1, shuffle=True, num_workers=args.num_workers, collate_fn=lambda b: b))
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    params = list(model.prompt_encoder.parameters()) + list(model.mask_decoder.parameters())
    model.prompt_encoder.train()
    model.mask_decoder.train()
    opt, sched = _make_opt_sched(params, args.lr, args.steps)
    rng = random.Random(42)
    for step in range(1, args.steps + 1):
        item = next(it)[0]
        rgb, x, meta = item["rgb"], item["x"].unsqueeze(0).to(device), item["meta"]
        nh224, nw224 = max(1, meta["nh"] // 4), max(1, meta["nw"] // 4)
        py, px = rng.uniform(0.15, 0.85) * meta["nh"], rng.uniform(0.15, 0.85) * meta["nw"]
        with torch.no_grad(), _amp_ctx(device, amp_dtype):
            t_low, t_iou = sam3.inst_interactive_predictor.predict_masks_from_features(teacher_vision_forward(sam3, [rgb], device, amp_dtype), torch.tensor([[[px, py]]], device=device), torch.tensor([[1]], device=device), multimask_output=True)
            s_vis = model.forward_image(x)
            tgt_lg = F.interpolate(t_low[:, int(t_iou[0].argmax()) : int(t_iou[0].argmax()) + 1], size=(args.img_size // 4, args.img_size // 4), mode="bilinear", align_corners=False)
            tgt_bin = (tgt_lg > 0.0).float()
        pts, lbls, low_in, total_loss = [[px, py]], [1], None, x.new_zeros(())
        for clk in range(int(args.num_rollout_clicks)):
            with _amp_ctx(device, amp_dtype):
                s_lg, _ = model.predict_interactive_masks(s_vis, points=(torch.tensor([pts], device=device), torch.tensor([lbls], device=device)), mask_input=low_in, multimask_output=(clk == 0))
                if clk == 0:
                    sl = [valid_mask_loss(s_lg[:, k : k + 1], tgt_lg, tgt_bin, nh224, nw224) for k in range(s_lg.shape[1])]
                    bk = int(torch.stack(sl).argmin())
                    total_loss, cur_lg = total_loss + sl[bk], s_lg[:, bk : bk + 1]
                else:
                    total_loss, cur_lg = total_loss + valid_mask_loss(s_lg, tgt_lg, tgt_bin, nh224, nw224), s_lg
            low_in = cur_lg.detach().clamp(-32.0, 32.0)
            nx, ny, nl = _sample_error_click((tgt_bin[0, 0, :nh224, :nw224] > 0.5).cpu().numpy(), (cur_lg[0, 0, :nh224, :nw224] > 0.0).detach().cpu().numpy(), rng)
            pts.append([nx, ny])
            lbls.append(nl)
        _step_opt(total_loss, params, opt, sched)
        if step % 100 == 0 or step == args.steps:
            print(f"[interactive] step {step}/{args.steps} loss={total_loss.item():.4f}")
    save_student_ckpt(model, args.out_ckpt)


def main() -> None:
    p = argparse.ArgumentParser(description="EfficientViT-SAM3 Three-Stage Label-Free Distillation")
    p.add_argument("--phase", default="", choices=("", "text_align", "pyramid", "grounding", "wiseft", "interactive"))
    p.add_argument("--backbone", default="efficientvit_l1", choices=("efficientvit_l1", "convnext_base_w"))
    p.add_argument("--neck_variant", default="dual_global", choices=("dual", "dual_global"))
    p.add_argument("--img_size", type=int, default=1024)
    p.add_argument("--data_dir", default=AUTO_DATA_DIR)
    p.add_argument("--repos_dir", default=AUTO_REPOS_DIR)
    p.add_argument("--extra_unlabeled_zips", default="")
    p.add_argument("--vocab_file", default=str(DEFAULT_VOCAB_FILE))
    p.add_argument("--init_ckpt", default="")
    p.add_argument("--warmstart_student_ckpt", default="")
    p.add_argument("--out_ckpt", default="checkpoints/efficientvit_sam3_136m.pt")
    p.add_argument("--wiseft_a", default="")
    p.add_argument("--wiseft_b", default="")
    p.add_argument("--alpha", type=float, default=0.50)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--prompts_per_image", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--aux_dec_weight", type=float, default=0.4)
    p.add_argument("--multiscale_crop_prob", type=float, default=0.25)
    p.add_argument("--num_rollout_clicks", type=int, default=4)
    p.add_argument("--freeze_trunk", action="store_true")
    p.add_argument("--num_workers", type=int, default=4)
    args = p.parse_args()
    if args.phase == "wiseft":
        return run_phase_wiseft(args)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = torch.bfloat16 if (device == "cuda" and cuda_supports_hw_bf16()) else torch.float16
    sam3 = load_frozen_sam3_teacher(args.repos_dir, device)
    ckpt_in = args.init_ckpt or args.warmstart_student_ckpt
    model = load_student_model(ckpt_in, repos_dir=args.repos_dir, device=device, eval_mode=False)[0] if ckpt_in else SAM3StudentModel(backbone_name=args.backbone, neck_variant=args.neck_variant, img_size=args.img_size, repos_dir=args.repos_dir).to(device)
    dispatch = {"text_align": run_phase_text_align, "pyramid": run_phase_pyramid, "grounding": run_phase_grounding, "interactive": run_phase_interactive}
    if args.phase not in dispatch:
        raise ValueError("Specify --phase {text_align,pyramid,grounding,wiseft,interactive}")
    dispatch[args.phase](args, model, sam3, device, amp_dtype)


if __name__ == "__main__":
    main()
