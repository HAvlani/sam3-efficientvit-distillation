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

from losses import compute_text_align_loss, concept_mask_kd_loss, grounding_kd_loss, valid_feature_kd_loss, valid_mask_loss
from model import (
    AUTO_DATA_DIR, AUTO_REPOS_DIR, LazyZipReader, SAM3StudentModel, build_sam3_tokenizer,
    ensure_repo_paths, load_student_model, preprocess_letterbox,
)
from portability import _patch_decoder_layers_on_module, cuda_supports_hw_bf16

Image.MAX_IMAGE_PIXELS = None
DEFAULT_VOCAB_FILE = Path(__file__).resolve().parent.parent / "data" / "zero_label_vocab_broad.txt"
TEMPLATES = ("{n} on the left", "{n} on the right", "{n} in the center", "{n} in the foreground", "{n} in the background", "white {n}", "black {n}", "red {n}", "blue {n}", "brown {n}", "yellow {n}", "green {n}", "large {n}", "small {n}")
_BLOCKED_SPLIT_TOKENS = ("val", "test", "dis-vd", "/vd/", "coift", "mask", "/gt/", "__macosx")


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
    """Unlabeled RGB image pool over zip archives (.jpg only; strictly excludes val/test/mask splits)."""

    def __init__(self, zip_specs: list[tuple[str, str]], img_size: int = 1024, crop_prob: float = 0.0):
        self.img_size, self.crop_prob, self.items, self._readers = int(img_size), float(crop_prob), [], {}
        for zp, prefix in zip_specs:
            if Path(zp).exists():
                with zipfile.ZipFile(zp, "r") as zf:
                    for n in sorted(zf.namelist()):
                        low = n.lower()
                        if low.endswith((".jpg", ".jpeg")) and (not prefix or n.startswith(prefix)) and not any(tok in low for tok in _BLOCKED_SPLIT_TOKENS):
                            self.items.append((zp, n))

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
    data_dir = Path(args.data_dir)
    specs: list[tuple[str, str]] = []
    for cand in (data_dir / "train2017.zip", data_dir / "datasets" / "train2017.zip"):
        if cand.exists():
            specs.append((str(cand), ""))
            break
    for e in (args.extra_unlabeled_zips or "").split(","):
        if e.strip():
            specs.append(tuple(e.strip().split(":", 1)) if ":" in e else (e.strip(), ""))  # type: ignore[arg-type]
    return specs


def preprocess_teacher_letterbox(rgb: np.ndarray, img_size: int = 1024, resolution: int = 1008) -> torch.Tensor:
    """Letterbox RGB onto a square canvas matching student geometry, then normalize to SAM 3's [-1, 1] range."""
    h, w = rgb.shape[:2]
    sc = float(img_size) / float(max(h, w))
    nh, nw = min(img_size, max(1, int(round(h * sc)))), min(img_size, max(1, int(round(w * sc))))
    canvas = np.zeros((img_size, img_size, 3), dtype=np.uint8)
    canvas[:nh, :nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR)
    t = torch.from_numpy(canvas).permute(2, 0, 1).unsqueeze(0).float()
    t = F.interpolate(t, size=(resolution, resolution), mode="bilinear", align_corners=False, antialias=True).squeeze(0)
    return t.mul_(2.0 / 255.0).sub_(1.0)


def load_frozen_sam3_teacher(repos_dir: str, device: str):
    ensure_repo_paths(repos_dir)
    from sam3.model_builder import build_sam3_image_model

    sam3 = build_sam3_image_model(enable_inst_interactivity=True).to(device).eval()
    for p in sam3.parameters():
        p.requires_grad_(False)
    inst_pred = getattr(sam3, "inst_interactive_predictor", None)
    transforms = getattr(inst_pred, "_transforms", None) if inst_pred is not None else None
    if transforms is not None:
        transforms.max_hole_area = 0.0
        transforms.max_sprinkle_area = 0.0
    _patch_decoder_layers_on_module(sam3)
    return sam3


def init_student_from_sam3(model: SAM3StudentModel, sam3) -> None:
    """Copy SAM 3 pretrained downstream heads and initialize frozen SVD token basis `emb_u`."""
    gh = model.grounding_head
    gh.transformer.load_state_dict(sam3.transformer.state_dict(), strict=True)
    gh.dot_prod_scoring.load_state_dict(sam3.dot_prod_scoring.state_dict(), strict=True)
    geo_dst = gh.geometry_encoder.state_dict()
    gh.geometry_encoder.load_state_dict({k: v for k, v in sam3.geometry_encoder.state_dict().items() if k in geo_dst and v.shape == geo_dst[k].shape}, strict=True)
    seg_dst = gh.segmentation_head.state_dict()
    gh.segmentation_head.load_state_dict({k: v for k, v in sam3.segmentation_head.state_dict().items() if k in seg_dst and v.shape == seg_dst[k].shape}, strict=True)
    model.prompt_encoder.load_state_dict(sam3.inst_interactive_predictor.model.sam_prompt_encoder.state_dict(), strict=True)
    model.mask_decoder.load_state_dict(sam3.inst_interactive_predictor.model.sam_mask_decoder.state_dict(), strict=True)
    tok_w = sam3.backbone.language_backbone.encoder.token_embedding.weight.detach().float().cpu()
    u, s, vh = torch.linalg.svd(tok_w, full_matrices=False)
    r = model.text_encoder.rank
    model.text_encoder.emb_u.weight.data.copy_(u[:, :r].to(model.text_encoder.emb_u.weight.device))
    if vh.shape[1] == model.text_encoder.emb_v.weight.shape[0]:
        model.text_encoder.emb_v.weight.data.copy_((vh[:r].T * s[:r]).to(model.text_encoder.emb_v.weight.device))


def warmstart_student(model: SAM3StudentModel, ckpt_path: str | Path) -> int:
    """Load shape-matching weights (`strict=False`) so `dual -> dual_global` preserves zero-init attention."""
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck) if isinstance(ck, dict) else {}
    cur = model.state_dict()
    matched = {k: v for k, v in sd.items() if k in cur and v.shape == cur[k].shape}
    model.load_state_dict(matched, strict=False)
    return len(matched)


@torch.no_grad()
def teacher_vision_forward(sam3, rgbs: list[np.ndarray], img_size: int, device: str, amp_dtype: torch.dtype) -> dict[str, Any]:
    xs = torch.stack([preprocess_teacher_letterbox(im, img_size=img_size, resolution=1008) for im in rgbs], dim=0).to(device)
    with _amp_ctx(device, amp_dtype):
        bb = sam3.backbone.forward_image(xs)
        if getattr(sam3, "inst_interactive_predictor", None) is not None and "sam2_backbone_out" in bb:
            dec = sam3.inst_interactive_predictor.model.sam_mask_decoder
            s2 = bb["sam2_backbone_out"]["backbone_fpn"]
            s2[0] = dec.conv_s0(s2[0])
            s2[1] = dec.conv_s1(s2[1])
    return bb


@torch.no_grad()
def teacher_grounding_forward(sam3, bb_out: dict[str, Any], phrases: list[str], img_ids: torch.Tensor, device: str, amp_dtype: torch.dtype) -> tuple[dict[str, Any], torch.Tensor]:
    from sam3.model.data_misc import FindStage

    n_p = len(phrases)
    with _amp_ctx(device, amp_dtype):
        t_txt = sam3.backbone.forward_text(phrases, device=device)
        find_in = FindStage(img_ids=img_ids, text_ids=torch.arange(n_p, dtype=torch.long, device=device), input_boxes=None, input_boxes_mask=None, input_boxes_label=None, input_points=None, input_points_mask=None)
        bb_c = {**bb_out, "language_features": t_txt["language_features"], "language_mask": t_txt["language_mask"]}
        pt_c, pm_c, bb_c = sam3._encode_prompt(bb_c, find_in, sam3._get_dummy_prompt(num_prompts=n_p))
        bb_c, enc_c, _ = sam3._run_encoder(bb_c, find_in, pt_c, pm_c)
        out_c: dict[str, Any] = {"encoder_hidden_states": enc_c["encoder_hidden_states"]}
        out_c, hs_all = sam3._run_decoder(memory=enc_c["encoder_hidden_states"], pos_embed=enc_c["pos_embed"], src_mask=enc_c["padding_mask"], out=out_c, prompt=pt_c, prompt_mask=pm_c, encoder_out=enc_c)
        seg_t = sam3.segmentation_head(backbone_feats=bb_out["backbone_fpn"], obj_queries=hs_all, image_ids=img_ids, encoder_hidden_states=enc_c["encoder_hidden_states"], prompt=enc_c.get("prompt_after_enc", pt_c), prompt_mask=pm_c)
    return out_c, seg_t["pred_masks"]


def save_student_ckpt(model: SAM3StudentModel, out_path: str | Path, extra: dict[str, Any] | None = None) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}, "backbone_name": model.backbone_name, "neck_variant": model.neck_variant, "img_size": model.img_size, "text_layers": model.text_layers, "text_rank": model.text_rank, **(extra or {})}, p)
    print(f"Saved checkpoint -> {p} ({p.stat().st_size / (1024 * 1024):.1f} MB)")


def run_phase_text_align(args: argparse.Namespace, model: SAM3StudentModel, sam3, device: str, amp_dtype: torch.dtype) -> None:
    vocab, rng, tok_fn = load_vocab(args.vocab_file), random.Random(42), build_sam3_tokenizer(args.repos_dir)
    for p in model.parameters():
        p.requires_grad_(False)
    params = [p for n, p in model.text_encoder.named_parameters() if not n.startswith("emb_u.")]
    model.text_encoder.train()
    opt, sched = _make_opt_sched(params, args.lr, args.steps)
    for step in range(1, args.steps + 1):
        batch = [rng.choice(vocab) for _ in range(max(1, args.batch_size - 1))] + ["visual"]
        with torch.no_grad(), _amp_ctx(device, amp_dtype):
            t_out = sam3.backbone.forward_text(batch, device=device)
        tok = tok_fn(batch, context_length=32).to(device)
        with _amp_ctx(device, amp_dtype):
            lf_s, lm_s = model.text_encoder.forward_tokens(tok)
            loss = compute_text_align_loss(lf_s, lm_s, t_out["language_features"]) + 0.5 * compute_text_align_loss(lf_s[:, -1:], lm_s[-1:], t_out["language_features"][:, -1:])
        _step_opt(loss, params, opt, sched)
        if step % 100 == 0 or step == args.steps:
            print(f"[text_align] step {step}/{args.steps} loss={loss.item():.4f}")
    save_student_ckpt(model, args.out_ckpt, {"phase": "text_align", "steps": args.steps})


def run_phase_pyramid(args: argparse.Namespace, model: SAM3StudentModel, sam3, device: str, amp_dtype: torch.dtype) -> None:
    pool = UnlabeledImagePool(resolve_zip_specs(args), args.img_size)
    if len(pool) == 0:
        raise FileNotFoundError(f"No unlabeled training zips found under {args.data_dir}")
    it = _cycle(DataLoader(pool, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=lambda b: b, drop_last=True))
    no_mem = sam3.inst_interactive_predictor.model.no_mem_embed.detach().view(1, 256, 1, 1).to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    params = list(model.trunk.parameters()) + list(model.neck.parameters())
    model.trunk.train()
    model.neck.train()
    opt, sched = _make_opt_sched(params, args.lr, args.steps)
    for step in range(1, args.steps + 1):
        batch = next(it)
        xs = torch.stack([b["x"] for b in batch], 0).to(device)
        nh_f = float(np.mean([b["meta"]["nh"] / args.img_size for b in batch]))
        nw_f = float(np.mean([b["meta"]["nw"] / args.img_size for b in batch]))
        t_vis = teacher_vision_forward(sam3, [b["rgb"] for b in batch], args.img_size, device, amp_dtype)
        t_c = t_vis["backbone_fpn"]
        t_s2 = t_vis["sam2_backbone_out"]["backbone_fpn"]
        t_int = [t_s2[0], t_s2[1], t_s2[2] + no_mem.to(t_s2[2].dtype)]
        with _amp_ctx(device, amp_dtype):
            s_c, s_emb2, (s_hr0, s_hr1) = model.encode_vision(xs)
            s_int = [s_hr0, s_hr1, s_emb2]
            loss = sum(valid_feature_kd_loss(s_c[i], t_c[i], nh_f, nw_f, pw) + valid_feature_kd_loss(s_int[i], t_int[i], nh_f, nw_f, pw) for i, pw in enumerate((0.10, 0.10, 0.25)))
        _step_opt(loss, params, opt, sched)
        if step % 100 == 0 or step == args.steps:
            print(f"[pyramid] step {step}/{args.steps} loss={loss.item():.4f}")
    save_student_ckpt(model, args.out_ckpt, {"phase": "pyramid", "steps": args.steps})


def run_phase_grounding(args: argparse.Namespace, model: SAM3StudentModel, sam3, device: str, amp_dtype: torch.dtype) -> None:
    vocab, rng, tok_fn = load_vocab(args.vocab_file), random.Random(42), build_sam3_tokenizer(args.repos_dir)
    pool = UnlabeledImagePool(resolve_zip_specs(args), args.img_size, args.multiscale_crop_prob)
    if len(pool) == 0:
        raise FileNotFoundError(f"No unlabeled training zips found under {args.data_dir}")
    it = _cycle(DataLoader(pool, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=lambda b: b, drop_last=True))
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
        bsz = len(batch)
        phrases, img_ids_list = [], []
        for bi in range(bsz):
            cp = sample_candidates(vocab, rng, args.prompts_per_image)
            phrases.extend(cp)
            img_ids_list.extend([bi] * len(cp))
        img_ids_t = torch.tensor(img_ids_list, dtype=torch.long, device=device)
        xs = torch.stack([b["x"] for b in batch], 0).to(device)
        t_bb = teacher_vision_forward(sam3, [b["rgb"] for b in batch], args.img_size, device, amp_dtype)
        t_out, t_masks = teacher_grounding_forward(sam3, t_bb, phrases, img_ids_t, device, amp_dtype)
        with torch.no_grad(), _amp_ctx(device, amp_dtype):
            lf_s, lm_s = model.text_encoder.forward_tokens(tok_fn(phrases, context_length=32).to(device))
        with _amp_ctx(device, amp_dtype):
            if args.freeze_trunk:
                with torch.no_grad():
                    bb_s = model.trunk(xs)
                s_cfpn, _, _ = model.neck(bb_s)
            else:
                s_cfpn, _, _ = model.encode_vision(xs)
            s_out, _ = model.forward_grounding(s_cfpn, lf_s, lm_s, img_ids=img_ids_t)
            s_masks = model.decode_concept_masks(s_cfpn, s_out)["pred_masks"]
            nh_m = max(1, int(round(np.mean([b["meta"]["nh"] for b in batch]) / 4.0)))
            nw_m = max(1, int(round(np.mean([b["meta"]["nw"] for b in batch]) / 4.0)))
            l_grd, matches = grounding_kd_loss(s_out, t_out, aux_dec_w=args.aux_dec_weight)
            loss = l_grd + concept_mask_kd_loss(s_masks, t_masks, matches, nh_m, nw_m)
        _step_opt(loss, params, opt, sched)
        if step % 100 == 0 or step == args.steps:
            print(f"[grounding] step {step}/{args.steps} loss={loss.item():.4f}")
    save_student_ckpt(model, args.out_ckpt, {"phase": "grounding", "steps": args.steps})


def run_phase_wiseft(args: argparse.Namespace) -> None:
    a, b = torch.load(args.wiseft_a, map_location="cpu", weights_only=False), torch.load(args.wiseft_b, map_location="cpu", weights_only=False)
    key = "state_dict" if "state_dict" in b else "model_state_dict"
    sd_a, sd_b, alpha = a[key], b[key], float(args.alpha)
    out = {**b, "phase": f"wiseft_a{int(round(alpha * 100)):03d}", key: {k: (((1.0 - alpha) * sd_a[k].float() + alpha * vb.float()).to(vb.dtype) if (k in sd_a and sd_a[k].shape == vb.shape and vb.is_floating_point()) else vb.clone()) for k, vb in sd_b.items()}}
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
    pool = UnlabeledImagePool(resolve_zip_specs(args), args.img_size, args.multiscale_crop_prob)
    if len(pool) == 0:
        raise FileNotFoundError(f"No unlabeled training zips found under {args.data_dir}")
    it = _cycle(DataLoader(pool, batch_size=1, shuffle=True, num_workers=args.num_workers, collate_fn=lambda b: b))
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    params = list(model.prompt_encoder.parameters()) + list(model.mask_decoder.parameters())
    model.prompt_encoder.train()
    model.mask_decoder.train()
    opt, sched = _make_opt_sched(params, args.lr, args.steps)
    rng = random.Random(42)
    m_sz = args.img_size // 4
    for step in range(1, args.steps + 1):
        item = next(it)[0]
        rgb, x, meta = item["rgb"], item["x"].unsqueeze(0).to(device), item["meta"]
        nh, nw = int(meta["nh"]), int(meta["nw"])
        nh_m, nw_m = max(1, nh // 4), max(1, nw // 4)
        px, py = rng.uniform(0.15, 0.85) * nw, rng.uniform(0.15, 0.85) * nh
        with torch.no_grad(), _amp_ctx(device, amp_dtype):
            t_bb = teacher_vision_forward(sam3, [rgb], args.img_size, device, amp_dtype)
            stt = {"original_height": args.img_size, "original_width": args.img_size, "backbone_out": t_bb}
            _, t_iou, t_low = sam3.predict_inst(stt, point_coords=np.array([[px, py]], np.float32), point_labels=np.array([1], np.int64), multimask_output=True)
            best_t = int(np.argmax(t_iou))
            tgt_lg = F.interpolate(torch.from_numpy(t_low[best_t : best_t + 1]).unsqueeze(0).float().to(device), size=(m_sz, m_sz), mode="bilinear", align_corners=False)
            tgt_bin = (tgt_lg > 0.0).float()
            _, emb2, hr_feats = model.encode_vision(x)
        pts, lbls, low_in, total_loss = [[px, py]], [1], None, x.new_zeros(())
        for clk in range(int(args.num_rollout_clicks)):
            with _amp_ctx(device, amp_dtype):
                s_lg, s_iou = model.decode_interactive(emb2, hr_feats, points=(torch.tensor([pts], dtype=torch.float32, device=device), torch.tensor([lbls], dtype=torch.int64, device=device)), mask_input=low_in, multimask_output=(clk == 0))
                if clk == 0:
                    sl = [valid_mask_loss(s_lg[:, k : k + 1], tgt_lg, tgt_bin, nh_m, nw_m) for k in range(s_lg.shape[1])]
                    bk = int(torch.stack(sl).argmin())
                    inter = ((s_lg[..., :nh_m, :nw_m] > 0.0).float() * tgt_bin[..., :nh_m, :nw_m]).flatten(-2).sum(-1)
                    union = (((s_lg[..., :nh_m, :nw_m] > 0.0).float() + tgt_bin[..., :nh_m, :nw_m]) > 0.5).float().flatten(-2).sum(-1).clamp(min=1.0)
                    total_loss = total_loss + sl[bk] + F.mse_loss(s_iou.float(), (inter / union).detach())
                    cur_lg = s_lg[:, bk : bk + 1]
                else:
                    total_loss, cur_lg = total_loss + valid_mask_loss(s_lg, tgt_lg, tgt_bin, nh_m, nw_m), s_lg
            low_in = cur_lg.detach().clamp(-32.0, 32.0)
            nx, ny, nl = _sample_error_click((tgt_bin[0, 0, :nh_m, :nw_m] > 0.5).cpu().numpy(), (cur_lg[0, 0, :nh_m, :nw_m] > 0.0).detach().cpu().numpy(), rng)
            pts.append([nx, ny])
            lbls.append(nl)
        ys, xs_i = torch.nonzero(tgt_bin[0, 0, :nh_m, :nw_m] > 0.5, as_tuple=True)
        if ys.numel() >= 4:
            x1, y1, x2, y2 = float(xs_i.min()) * 4.0, float(ys.min()) * 4.0, float(xs_i.max() + 1) * 4.0, float(ys.max() + 1) * 4.0
            bw, bh = max(4.0, x2 - x1), max(4.0, y2 - y1)
            jbox = [max(0.0, x1 + rng.uniform(-0.08, 0.08) * bw), max(0.0, y1 + rng.uniform(-0.08, 0.08) * bh), min(float(nw), x2 + rng.uniform(-0.08, 0.08) * bw), min(float(nh), y2 + rng.uniform(-0.08, 0.08) * bh)]
            with _amp_ctx(device, amp_dtype):
                b_lg, _ = model.decode_interactive(emb2, hr_feats, boxes=torch.tensor([[x1, y1, x2, y2], jbox], dtype=torch.float32, device=device), multimask_output=False)
                total_loss = total_loss + valid_mask_loss(b_lg, tgt_lg.expand(2, -1, -1, -1), tgt_bin.expand(2, -1, -1, -1), nh_m, nw_m)
        _step_opt(total_loss, params, opt, sched)
        if step % 100 == 0 or step == args.steps:
            print(f"[interactive] step {step}/{args.steps} loss={total_loss.item():.4f}")
    save_student_ckpt(model, args.out_ckpt, {"phase": "interactive", "steps": args.steps})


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
    dispatch = {"text_align": run_phase_text_align, "pyramid": run_phase_pyramid, "grounding": run_phase_grounding, "interactive": run_phase_interactive}
    if args.phase not in dispatch:
        raise ValueError("Specify --phase {text_align,pyramid,grounding,wiseft,interactive}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = torch.bfloat16 if (device == "cuda" and cuda_supports_hw_bf16()) else torch.float16
    sam3 = load_frozen_sam3_teacher(args.repos_dir, device)
    if args.init_ckpt:
        model, _ = load_student_model(args.init_ckpt, repos_dir=args.repos_dir, device=device, eval_mode=False)
    else:
        model = SAM3StudentModel(backbone_name=args.backbone, neck_variant=args.neck_variant, img_size=args.img_size, repos_dir=args.repos_dir).to(device)
        init_student_from_sam3(model, sam3)
        if args.warmstart_student_ckpt:
            n_loaded = warmstart_student(model, args.warmstart_student_ckpt)
            print(f"[warmstart] Loaded {n_loaded} matching tensors from {args.warmstart_student_ckpt} into neck={args.neck_variant}")
    dispatch[args.phase](args, model, sam3, device, amp_dtype)


if __name__ == "__main__":
    main()
