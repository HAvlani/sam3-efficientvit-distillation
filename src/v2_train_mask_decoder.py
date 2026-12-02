"""Stage 3: Locked-Pyramid Unified Single-Decoder Mask Distillation.

Trains the interactive/skip neck (`int_proj`, `hr1`, `hr0`, `s0_edge`), `PromptEncoder`, `MaskDecoder`,
nonlinear query adapter (`query_to_mask_proj + query_mask_mlp`), and prompt+instance spatial fusion gates
(`fusion_to_mask`, `fusion_gate`, `query_spatial_proj`, `query_spatial_gate`) while keeping `image_encoder`,
`neck.encode_fpn2`, `grounding_head`, and `text_encoder` strictly frozen (`0.00%` grounding/box drift).

Key design:
  - Strict train-only split filter (`DIS-TR/im/` for DIS5K, `images/` for ThinObject5K, zero val/test leakage),
  - Exact `FP32` master-weight resumption (`trainable_fp32` saved/restored across chained segments),
  - Boundary-aware valid-letterbox-region `BCE + soft_BCE + Dice + boundary_BCE` (`[:nh224, :nw224]`),
  - Text + 1-box visual exemplar query+spatial-fusion mask supervision (`raw_queries=matched_queries`),
  - Granularity-aligned 3-click error-guided rollouts (`label=1` FN & `label=0` FP) with corrective-error
    focal emphasis and `50/50` student-own IoU + teacher IoU calibration on `iou_prediction_head`,
  - Exact SAM 3 `concat_points` box prompt encoding (`sam3_box_prompt_encoding = True`) and train/eval-aligned
    `dynamic_multimask_via_stability = False`.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from datasets_zip import HQSegZipDataset, LazyZipReader, index_hqseg_zip_splits
from models_wrapper import ensure_repo_paths
from train_text_encoder import OPEN_VOCAB_PHRASES, build_lr_lambda
from unified_student import reset_leaked_cuda_autocast
from v2_model import (
    AUTO_DATA_DIR,
    AUTO_REPOS_DIR,
    build_sam3_tokenizer,
    letterbox_rgb,
    load_efficientvit_sam3,
    preprocess_letterbox,
)
from v2_train_stage2b_functional import extract_caption_phrases

TRAINABLE_PREFIXES = (
    "neck.int_proj.",
    "neck.lat_s1.", "neck.top_p1.", "neck.norm_p1.", "neck.hr1.",
    "neck.lat_s0.", "neck.top_p0.", "neck.norm_p0.", "neck.hr0.", "neck.s0_edge.",
    "prompt_encoder.",
    "mask_decoder.",
    "query_to_mask_proj.",
    "query_mask_mlp.",
    "fusion_to_mask.",
    "fusion_gate",
    "query_spatial_proj.",
    "query_spatial_gate",
)


def valid_mask_loss(logits: torch.Tensor, target_logits: torch.Tensor, target_bin: torch.Tensor, nh: int, nw: int) -> torch.Tensor:
    """Compute BCE + 0.5*soft_BCE + Dice + 0.4*boundary_BCE strictly inside valid letterbox region `[:nh, :nw]`."""
    lg = logits[..., :nh, :nw].float()
    tb = target_bin[..., :nh, :nw].float()
    ts = torch.sigmoid(target_logits[..., :nh, :nw].float())
    bce = F.binary_cross_entropy_with_logits(lg, tb) + 0.5 * F.binary_cross_entropy_with_logits(lg, ts)
    pr = lg.sigmoid().reshape(-1, nh * nw)
    tg = tb.reshape(-1, nh * nw)
    inter = (pr * tg).sum(dim=1)
    denom = pr.sum(dim=1) + tg.sum(dim=1)
    dice = (1.0 - (2.0 * inter + 1e-5) / (denom + 1e-5)).mean()

    lg_4d = lg.reshape(-1, 1, nh, nw)
    tb_4d = tb.reshape(-1, 1, nh, nw)
    dil = F.max_pool2d(tb_4d, kernel_size=3, stride=1, padding=1)
    ero = -F.max_pool2d(-tb_4d, kernel_size=3, stride=1, padding=1)
    bnd = (dil - ero) > 0.5
    bnd_bce = F.binary_cross_entropy_with_logits(lg_4d[bnd], tb_4d[bnd]) if bnd.any() else 0.0
    return bce + dice + 0.4 * bnd_bce


def valid_dice_only(logits: torch.Tensor, target_bin: torch.Tensor, nh: int, nw: int) -> torch.Tensor:
    pr = logits[..., :nh, :nw].float().sigmoid().reshape(-1, nh * nw)
    tg = target_bin[..., :nh, :nw].float().reshape(-1, nh * nw)
    inter = (pr * tg).sum(dim=1)
    denom = pr.sum(dim=1) + tg.sum(dim=1)
    return (1.0 - (2.0 * inter + 1e-5) / (denom + 1e-5)).mean()


@torch.no_grad()
def compute_actual_iou(logits: torch.Tensor, target_bin: torch.Tensor, nh: int, nw: int) -> torch.Tensor:
    """Compute actual binary IoU `(B, K)` between student mask logits and target inside `[:nh, :nw]`."""
    p = (logits[..., :nh, :nw] > 0.0).float()
    t = (target_bin[..., :nh, :nw] > 0.5).float()
    inter = (p * t).flatten(-2).sum(dim=-1)
    union = ((p + t) > 0.0).float().flatten(-2).sum(dim=-1).clamp(min=1.0)
    return inter / union


def ln_raw_mse_valid(s_map: torch.Tensor, t_map: torch.Tensor, h_v: int, w_v: int) -> torch.Tensor:
    c_dim = s_map.shape[1]
    s_v = s_map[:, :, :h_v, :w_v].float().permute(0, 2, 3, 1)
    t_v = F.interpolate(t_map.float(), size=(h_v, w_v), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
    return F.mse_loss(F.layer_norm(s_v, (c_dim,)), F.layer_norm(t_v, (c_dim,))) + 0.25 * F.mse_loss(s_v, t_v)


def _sample_dt_peak(region_bool: np.ndarray, rng: random.Random, top_frac: float = 0.65) -> tuple[float, int, int]:
    """Compute Euclidean distance transform on `region_bool` and sample near its interior center."""
    if not region_bool.any():
        return 0.0, 0, 0
    h, w = region_bool.shape
    padded = np.pad(region_bool.astype(np.uint8), ((1, 1), (1, 1)), mode="constant", constant_values=0)
    dt = cv2.distanceTransform(padded, cv2.DIST_L2, 0)[1 : h + 1, 1 : w + 1]
    max_dt = float(dt.max())
    if max_dt <= 0.0:
        ys, xs = np.nonzero(region_bool)
        k = rng.randrange(len(ys))
        return 0.5, int(xs[k]), int(ys[k])
    ys, xs = np.nonzero(dt >= top_frac * max_dt)
    k = rng.randrange(len(ys))
    return max_dt, int(xs[k]), int(ys[k])


def sample_error_click(
    target_bin: torch.Tensor,
    pred_logits: torch.Tensor,
    nh224: int,
    nw224: int,
    rng: random.Random,
    fallback_xy: tuple[float, float],
    clicked_yx: set[tuple[int, int]] | None = None,
) -> tuple[float, float, int]:
    """Distance-transform corrective click matching `InteractiveClicker` (`fn_dt >= fp_dt` + interior jitter)."""
    tgt = (target_bin[:nh224, :nw224] > 0.5).cpu().numpy()
    prd = (pred_logits[:nh224, :nw224] > 0.0).cpu().numpy()
    not_clicked = np.ones_like(tgt, dtype=bool)
    if clicked_yx:
        for cy, cx in clicked_yx:
            not_clicked[max(0, cy - 1) : min(nh224, cy + 2), max(0, cx - 1) : min(nw224, cx + 2)] = False
    fn = tgt & (~prd) & not_clicked
    fp = (~tgt) & prd & not_clicked
    fn_dt, fn_x, fn_y = _sample_dt_peak(fn, rng)
    fp_dt, fp_x, fp_y = _sample_dt_peak(fp, rng)
    if fn_dt == 0.0 and fp_dt == 0.0:
        return fallback_xy[0], fallback_xy[1], 1
    if fn_dt >= fp_dt and fn_dt > 0.0:
        x, y, lbl = fn_x, fn_y, 1
    else:
        x, y, lbl = fp_x, fp_y, 0
    if clicked_yx is not None:
        clicked_yx.add((y, x))
    return float(x) * 4.0 + 2.0, float(y) * 4.0 + 2.0, lbl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=AUTO_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=AUTO_REPOS_DIR)
    parser.add_argument("--stage2_ckpt", type=str, required=True)
    parser.add_argument("--resume_state", type=str, default="")
    parser.add_argument("--out_ckpt", type=str, default=os.path.join(AUTO_DATA_DIR, "checkpoints/efficientvit_sam3.pt"))
    parser.add_argument("--save_state", type=str, default="")
    parser.add_argument("--start_step", type=int, default=0)
    parser.add_argument("--end_step", type=int, default=8000)
    parser.add_argument("--total_schedule_steps", type=int, default=8000)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--freeze_fusion_gate", action="store_true")
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    data_dir = Path(args.data_dir)
    os.environ["HF_HOME"] = str(data_dir / "checkpoints" / "openclip_cache")
    ensure_repo_paths(args.repos_dir)

    from sam3.model.box_ops import box_cxcywh_to_xyxy
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    device = "cuda"
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    sam3_full = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False, device=device, eval_mode=True,
        enable_segmentation=True, enable_inst_interactivity=True,
    ).eval()
    for p in sam3_full.parameters():
        p.requires_grad_(False)
    proc = Sam3Processor(sam3_full, device=device, confidence_threshold=0.35)
    no_mem = sam3_full.inst_interactive_predictor.model.no_mem_embed.detach().view(1, 256, 1, 1)

    model, ck2 = load_efficientvit_sam3(args.stage2_ckpt, repos_dir=args.repos_dir, device="cpu", eval_mode=False)
    reset_leaked_cuda_autocast()
    num_enc = int(ck2.get("num_enc_layers", 6))
    num_dec = int(ck2.get("num_dec_layers", 6))
    model.sam3_box_prompt_encoding = True
    model.mask_decoder.dynamic_multimask_via_stability = False

    has_resume = bool(args.resume_state and Path(args.resume_state).exists())
    if not has_resume:
        model.mask_decoder.load_state_dict(sam3_full.inst_interactive_predictor.model.sam_mask_decoder.state_dict(), strict=True)
        model.prompt_encoder.load_state_dict(sam3_full.inst_interactive_predictor.model.sam_prompt_encoder.state_dict(), strict=True)
        model.prompt_encoder.image_embedding_size = (model.grid_size, model.grid_size)
        model.prompt_encoder.input_image_size = (model.img_size, model.img_size)
        model.prompt_encoder.mask_input_size = (4 * model.grid_size, 4 * model.grid_size)
        model.mask_decoder.dynamic_multimask_via_stability = False
    if args.freeze_fusion_gate:
        with torch.no_grad():
            model.fusion_gate.zero_()
            model.query_spatial_gate.zero_()
    model = model.to(device)

    # Lock shared vision trunk (`image_encoder` + `encode_fpn2`), DETR, and text tower in eval() -> 0.00% grounding drift!
    for mod in (
        model.image_encoder,
        model.neck.lat_s2, model.neck.lat_s3, model.neck.lat_s4,
        model.neck.fuse_p2, model.neck.norm_p2, model.neck.out_p2,
        model.grounding_head, model.text_encoder,
    ):
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)

    trainable_mods = [
        model.neck.int_proj,
        model.neck.lat_s1, model.neck.top_p1, model.neck.norm_p1, model.neck.hr1,
        model.neck.lat_s0, model.neck.top_p0, model.neck.norm_p0, model.neck.hr0, model.neck.s0_edge,
        model.prompt_encoder,
        model.mask_decoder,
        model.query_to_mask_proj,
        model.query_mask_mlp,
    ]
    for m in trainable_mods:
        m.train()
        for p in m.parameters():
            p.requires_grad_(True)
    base_params = [p for m in trainable_mods for p in m.parameters() if p.requires_grad]

    if args.freeze_fusion_gate:
        for m in (model.fusion_to_mask, model.query_spatial_proj):
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
        model.fusion_gate.requires_grad_(False)
        model.query_spatial_gate.requires_grad_(False)
        param_groups = [{"params": base_params, "lr": args.lr, "weight_decay": 0.01}]
        all_opt_params = base_params
    else:
        for m in (model.fusion_to_mask, model.query_spatial_proj):
            m.train()
            for p in m.parameters():
                p.requires_grad_(True)
        f_params = [p for m in (model.fusion_to_mask, model.query_spatial_proj) for p in m.parameters() if p.requires_grad]
        model.fusion_gate.requires_grad_(True)
        model.query_spatial_gate.requires_grad_(True)
        gates = [model.fusion_gate, model.query_spatial_gate]
        param_groups = [
            {"params": base_params + f_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": gates, "lr": args.lr * 6.0, "weight_decay": 0.0},
        ]
        all_opt_params = base_params + f_params + gates

    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(warmup_steps=300, total_steps=args.total_schedule_steps))

    rng = random.Random(2028)
    if has_resume:
        st = torch.load(args.resume_state, map_location="cpu", weights_only=False)
        if "trainable_fp32" in st:
            model.load_state_dict({k: v.to(device) for k, v in st["trainable_fp32"].items()}, strict=False)
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        if "rng_state" in st:
            rng.setstate(st["rng_state"])
        print(f"Resumed Stage 3 (exact FP32 master weights) from {args.resume_state} at step {args.start_step}", flush=True)

    coco_tr = json.loads((data_dir / "datasets" / "annotations" / "instances_train2017.json").read_text())
    cat_id_to_name = {c["id"]: c["name"] for c in coco_tr["categories"]}
    cat_names = [c["name"] for c in coco_tr["categories"]]
    noun_vocab = set(cat_names)
    img_id_to_cats: dict[int, list[str]] = {}
    img_id_to_boxes: dict[int, list[list[float]]] = defaultdict(list)
    for a in coco_tr["annotations"]:
        img_id_to_cats.setdefault(a["image_id"], []).append(cat_id_to_name[a["category_id"]])
        if a.get("iscrowd", 0) == 0 and a.get("area", 0) > 144:
            img_id_to_boxes[a["image_id"]].append(a["bbox"])
    imgs = [(im["id"], f"train2017/{im['file_name']}", list(dict.fromkeys(img_id_to_cats.get(im["id"], [])))) for im in coco_tr["images"] if img_id_to_cats.get(im["id"])]
    random.Random(42).shuffle(imgs)
    reader = LazyZipReader(str(data_dir / "datasets" / "train2017.zip"))

    img_captions: dict[int, list[str]] = defaultdict(list)
    ann_zip_path = data_dir / "datasets" / "annotations_trainval2017.zip"
    if ann_zip_path.exists():
        with zipfile.ZipFile(ann_zip_path, "r") as zf:
            cap_tr = json.loads(zf.read("annotations/captions_train2017.json"))
        for ann in cap_tr["annotations"]:
            img_captions[ann["image_id"]].append(ann["caption"])
        del cap_tr

    hq_splits = index_hqseg_zip_splits(
        data_dir / "datasets" / "DIS5K.zip",
        data_dir / "datasets" / "thin_object_detection.zip",
    )
    hq_train_pairs = list(hq_splits.get("HQSeg-Train", []))
    random.Random(99).shuffle(hq_train_pairs)
    hq_train_ds = HQSegZipDataset(hq_train_pairs) if hq_train_pairs else None
    if hq_train_ds is not None:
        print(f"Loaded {len(hq_train_ds)} leak-free HQSeg-Train image+GT-mask pairs (DIS-TR / HRSOD / ThinObject5K-train)", flush=True)

    tokenizer = build_sam3_tokenizer(args.repos_dir)
    t_prompts: dict[str, dict] = {}
    s_prompts: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    base_pool = list(dict.fromkeys(cat_names + list(OPEN_VOCAB_PHRASES) + ["visual"]))
    with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
        for p in base_pool:
            t_prompts[p] = sam3_full.backbone.forward_text([p], device=device)
        tok_pool = tokenizer(base_pool, context_length=32).to(device)
        sf_p, sm_p = model.text_encoder.forward_tokens(tok_pool)
        for i, p in enumerate(base_pool):
            s_prompts[p] = (sf_p[:, i : i + 1].float(), sm_p[i : i + 1])

    def _get_prompt_pair(ptxt: str) -> tuple[dict, tuple[torch.Tensor, torch.Tensor]]:
        if ptxt not in t_prompts:
            if len(t_prompts) > 3500:
                vis_t, vis_s = t_prompts["visual"], s_prompts["visual"]
                t_prompts.clear()
                s_prompts.clear()
                t_prompts["visual"], s_prompts["visual"] = vis_t, vis_s
            with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                t_prompts[ptxt] = sam3_full.backbone.forward_text([ptxt], device=device)
                tk = tokenizer([ptxt], context_length=32).to(device)
                sf, sm = model.text_encoder.forward_tokens(tk)
                s_prompts[ptxt] = (sf.float(), sm)
        return t_prompts[ptxt], s_prompts[ptxt]

    print(f"[Stage 3] Unified MaskDecoder distillation updates {args.start_step + 1}..{args.end_step}...", flush=True)
    run_loss = 0.0
    updates = args.start_step
    img_idx = args.start_step

    while updates < args.end_step:
        use_extra = (hq_train_ds is not None) and (updates % 4 == 3)
        img_id = -1
        present_cats: list[str] = []
        hq_gt_mask: np.ndarray | None = None
        if use_extra and hq_train_ds is not None:
            try:
                hq_item = hq_train_ds[(updates // 4) % len(hq_train_ds)]
                rgb = hq_item["image"]
                hq_gt_mask = hq_item["gt_mask"]
            except Exception:
                use_extra = False
        if not use_extra:
            img_id, rel_path, present_cats = imgs[img_idx % len(imgs)]
            img_idx += 1
            rgb = reader.read_rgb(rel_path)

        orig_h, orig_w = rgb.shape[:2]
        lb_rgb, (nh, nw), _ = letterbox_rgb(rgb, img_size=896)
        x_s, _, _ = preprocess_letterbox(rgb, img_size=896)
        x_s = x_s.unsqueeze(0).to(device)
        nh56, nw56 = max(1, round(nh / 16.0)), max(1, round(nw / 16.0))
        nh112, nw112 = max(1, round(nh / 8.0)), max(1, round(nw / 8.0))
        nh224, nw224 = max(1, round(nh / 4.0)), max(1, round(nw / 4.0))

        with torch.no_grad():
            with torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                stt = proc.set_image(Image.fromarray(lb_rgb))
                t_sam2_fpn = [f.float() for f in stt["backbone_out"]["sam2_backbone_out"]["backbone_fpn"]]
                t_emb2_ref = t_sam2_fpn[2] + no_mem.float()

            with torch.autocast("cuda", enabled=False):
                bb = model.image_encoder.backbone(x_s.float())
                p2_mid, fpn2 = model.neck.encode_fpn2(bb)

            has_concept = False
            t_masks_224, t_bin_224, matched_boxes_896, matched_queries, fused_map = None, None, None, None, None
            rollout_targets: list[tuple[torch.Tensor, torch.Tensor | None]] = []

            if use_extra and hq_gt_mask is not None and hq_gt_mask.any():
                gt_t = torch.from_numpy(hq_gt_mask.astype(np.float32)).view(1, 1, orig_h, orig_w).to(device)
                gt_lb = F.interpolate(gt_t, size=(nh224, nw224), mode="nearest")
                gt_canvas = torch.zeros((224, 224), device=device, dtype=torch.float32)
                gt_canvas[:nh224, :nw224] = (gt_lb[0, 0] > 0.5).float()
                if gt_canvas[:nh224, :nw224].sum().item() >= 16:
                    ys_t, xs_t = torch.where(gt_canvas[:nh224, :nw224] > 0.5)
                    b896 = torch.tensor(
                        [float(xs_t.min()) * 4.0, float(ys_t.min()) * 4.0, float(xs_t.max() + 1) * 4.0, float(ys_t.max() + 1) * 4.0],
                        device=device,
                    )
                    rollout_targets.append((gt_canvas, b896))

            if not use_extra:
                gt_bxs = img_id_to_boxes.get(img_id, [])
                use_exemplar = bool(gt_bxs) and (rng.random() < 0.25)
                ot, prob_t, keep = None, None, None

                if use_exemplar:
                    bx0, by0, bw0, bh0 = rng.choice(gt_bxs)
                    sx, sy = float(nw) / max(1, orig_w), float(nh) / max(1, orig_h)
                    ex_c = torch.tensor(
                        [[[(bx0 + 0.5 * bw0) * sx / 896.0, (by0 + 0.5 * bh0) * sy / 896.0, max(1e-3, bw0 * sx / 896.0), max(1e-3, bh0 * sy / 896.0)]]],
                        device=device, dtype=torch.float32,
                    )
                    t_vis, s_vis = _get_prompt_pair("visual")
                    with torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                        geo_t = sam3_full._get_dummy_prompt(num_prompts=1)
                        geo_t.append_boxes(ex_c, torch.ones((1, 1), dtype=torch.long, device=device))
                        ot_try = sam3_full.forward_grounding(
                            backbone_out={**stt["backbone_out"], **t_vis},
                            find_input=proc.find_stage, geometric_prompt=geo_t, find_target=None,
                        )
                    pr_try = (ot_try["pred_logits"].float().sigmoid() * ot_try["presence_logit_dec"].float().sigmoid().unsqueeze(1)).squeeze(-1)[0]
                    kp_try = pr_try > 0.35
                    if kp_try.any():
                        ot, prob_t, keep = ot_try, pr_try, kp_try
                        with torch.autocast("cuda", enabled=False):
                            out_s, hs_s = model.forward_grounding(
                                fpn2, *s_vis, boxes_cxcywh=ex_c, box_labels=torch.ones((1, 1), dtype=torch.long, device=device),
                            )

                if keep is None:
                    cap_ph = extract_caption_phrases(img_captions.get(img_id, []), noun_vocab, rng)
                    if cap_ph and rng.random() < 0.30:
                        cand_prompts = [cap_ph[0], rng.choice(present_cats)]
                    elif rng.random() < 0.25:
                        cand_prompts = [rng.choice(OPEN_VOCAB_PHRASES), rng.choice(present_cats)]
                    else:
                        cand_prompts = [rng.choice(present_cats)]

                    ptxt = cand_prompts[0]
                    for cp in cand_prompts:
                        t_cp, _ = _get_prompt_pair(cp)
                        with torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                            ot_try = sam3_full.forward_grounding(
                                backbone_out={**stt["backbone_out"], **t_cp},
                                find_input=proc.find_stage, geometric_prompt=sam3_full._get_dummy_prompt(), find_target=None,
                            )
                        pr_try = (ot_try["pred_logits"].float().sigmoid() * ot_try["presence_logit_dec"].float().sigmoid().unsqueeze(1)).squeeze(-1)[0]
                        kp_try = pr_try > 0.35
                        if kp_try.any():
                            ptxt, ot, prob_t, keep = cp, ot_try, pr_try, kp_try
                            break
                    if keep is not None:
                        _, s_cp = _get_prompt_pair(ptxt)
                        with torch.autocast("cuda", enabled=False):
                            out_s, hs_s = model.forward_grounding(fpn2, *s_cp)

                if keep is not None and ot is not None:
                    has_concept = True
                    top_idx = torch.topk(prob_t, k=min(4, int(keep.sum().item()))).indices
                    t_masks_raw = ot["pred_masks"][0, top_idx].float()
                    t_masks_224 = F.interpolate(t_masks_raw.unsqueeze(1), size=(224, 224), mode="bilinear", align_corners=False)
                    t_bin_224 = (t_masks_224 > 0.0).float()

                    bx_s = (out_s["pred_boxes_xyxy"][0].float() if "pred_boxes_xyxy" in out_s else box_cxcywh_to_xyxy(out_s["pred_boxes"][0].float())).clamp(0.0, 1.0)
                    bx_t = (ot["pred_boxes_xyxy"][0, top_idx].float() if "pred_boxes_xyxy" in ot else box_cxcywh_to_xyxy(ot["pred_boxes"][0, top_idx].float())).clamp(0.0, 1.0)
                    matched = torch.cdist(bx_s, bx_t, p=1).argmin(dim=0)
                    matched_boxes_896 = bx_s[matched] * 896.0
                    matched_queries = hs_s[0, matched].float()
                    fused_map = None if args.freeze_fusion_gate else model.extract_fused_map(out_s, prompt_idx=0).float().detach()
                    for inst_i in range(min(2, len(top_idx))):
                        if t_bin_224[inst_i, 0, :nh224, :nw224].sum().item() >= 16:
                            rollout_targets.append((t_bin_224[inst_i, 0], bx_t[inst_i] * 896.0))

            while len(rollout_targets) < 2:
                rx, ry = rng.uniform(0.15 * nw, 0.85 * nw), rng.uniform(0.15 * nh, 0.85 * nh)
                with torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                    tm_np, ti_np, _ = sam3_full.predict_inst(
                        stt, point_coords=np.array([[rx, ry]], dtype=np.float32),
                        point_labels=np.array([1], dtype=np.int32), multimask_output=True, return_logits=True,
                    )
                bk = int(np.argmax(ti_np))
                tm_224 = F.interpolate(
                    torch.from_numpy(tm_np[bk : bk + 1]).float().to(device).unsqueeze(0),
                    size=(224, 224), mode="bilinear", align_corners=False,
                )[0, 0]
                tbin = (tm_224 > 0.0).float()
                if tbin[:nh224, :nw224].sum().item() >= 16:
                    ys_t, xs_t = torch.where(tbin[:nh224, :nw224] > 0.5)
                    b896 = torch.tensor(
                        [float(xs_t.min()) * 4.0, float(ys_t.min()) * 4.0, float(xs_t.max() + 1) * 4.0, float(ys_t.max() + 1) * 4.0],
                        device=device,
                    )
                    rollout_targets.append((tbin, b896))
                else:
                    break

        if not rollout_targets:
            continue

        # Pure FP32 trainable skip + MaskDecoder forward/backward
        with torch.autocast("cuda", enabled=False):
            emb2, hr_feats = model.neck.encode_interactive(bb, p2_mid, fpn2)
            hr0, hr1 = hr_feats

            loss = 0.25 * (
                ln_raw_mse_valid(emb2, t_emb2_ref, nh56, nw56)
                + 0.5 * ln_raw_mse_valid(hr1, t_sam2_fpn[1], nh112, nw112)
                + 0.5 * ln_raw_mse_valid(hr0, t_sam2_fpn[0], nh224, nw224)
            )

            if has_concept:
                pred_m, iou_m = model.decode_masks(
                    emb2, hr_feats,
                    boxes=matched_boxes_896,
                    raw_queries=matched_queries,
                    fused_feats=fused_map,
                    multimask_output=False,
                )
                c_true_iou = compute_actual_iou(pred_m, t_bin_224, nh224, nw224)
                loss = loss + valid_mask_loss(pred_m, t_masks_224, t_bin_224, nh224, nw224) + 0.2 * F.mse_loss(iou_m.float(), c_true_iou)

            loss_int = torch.tensor(0.0, device=device)
            n_roll = 0
            for tgt_bin, tgt_box_896 in rollout_targets:
                tgt_np = (tgt_bin[:nh224, :nw224] > 0.5).cpu().numpy()
                if int(tgt_np.sum()) < 4:
                    continue
                _, ix1, iy1 = _sample_dt_peak(tgt_np, rng, top_frac=0.65)
                px1, py1 = float(ix1) * 4.0 + 2.0, float(iy1) * 4.0 + 2.0
                clicked_yx: set[tuple[int, int]] = {(iy1, ix1)}
                pts_list = [[px1, py1]]
                lbl_list = [1]

                with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                    tm1_np, ti1_np, tl1_np = sam3_full.predict_inst(
                        stt, point_coords=np.array(pts_list, dtype=np.float32),
                        point_labels=np.array(lbl_list, dtype=np.int32), multimask_output=True, return_logits=True,
                    )
                    tm1_224 = F.interpolate(torch.from_numpy(tm1_np).float().to(device).unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False)
                    ti1_t = torch.from_numpy(ti1_np).float().to(device).unsqueeze(0)
                    slot_ious = compute_actual_iou(tm1_224, tgt_bin.view(1, 1, 224, 224).expand_as(tm1_224), nh224, nw224)[0]
                    t_best1 = int(slot_ious.argmax().item())
                    t_lowres = tl1_np[t_best1 : t_best1 + 1]
                    tgt_m_for_err = tgt_bin if (use_extra or float(slot_ious[t_best1].item()) >= 0.45) else (tm1_224[0, t_best1] > 0.0).float()

                sm1, si1 = model.decode_masks(
                    emb2, hr_feats,
                    points=(torch.tensor([pts_list], device=device, dtype=torch.float32), torch.tensor([lbl_list], device=device, dtype=torch.int64)),
                    multimask_output=True,
                )
                t1_bin = (tm1_224 > 0.0).float()
                s1_true_iou = compute_actual_iou(sm1, t1_bin, nh224, nw224)
                loss_int = loss_int + (
                    valid_mask_loss(sm1, tm1_224, t1_bin, nh224, nw224)
                    + 0.5 * F.mse_loss(si1.float(), 0.5 * s1_true_iou + 0.5 * ti1_t)
                )

                s_best1 = int(si1[0].argmax().item())
                cur_s_logits = sm1[:, s_best1 : s_best1 + 1].detach()

                for _ in (2, 3):
                    px_c, py_c, lbl_c = sample_error_click(tgt_m_for_err, cur_s_logits[0, 0].float(), nh224, nw224, rng, (px1, py1), clicked_yx=clicked_yx)
                    pts_list.append([px_c, py_c])
                    lbl_list.append(lbl_c)
                    with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                        tmc_np, tic_np, tlc_np = sam3_full.predict_inst(
                            stt, point_coords=np.array(pts_list, dtype=np.float32),
                            point_labels=np.array(lbl_list, dtype=np.int32),
                            mask_input=t_lowres, multimask_output=False, return_logits=True,
                        )
                        tmc_224 = F.interpolate(torch.from_numpy(tmc_np).float().to(device).unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False)
                        tic_t = torch.from_numpy(tic_np).float().to(device).unsqueeze(0)
                        t_lowres = tlc_np

                    mask_in_s = cur_s_logits * rng.uniform(0.85, 1.15) if rng.random() < 0.25 else cur_s_logits
                    smc, sic = model.decode_masks(
                        emb2, hr_feats,
                        points=(torch.tensor([pts_list], device=device, dtype=torch.float32), torch.tensor([lbl_list], device=device, dtype=torch.int64)),
                        mask_input=mask_in_s,
                        multimask_output=False,
                    )
                    tc_bin = (tmc_224 > 0.0).float()
                    sc_true_iou = compute_actual_iou(smc, tc_bin, nh224, nw224)
                    # Direct corrective-error BCE on disagreed pixels so Click 2/3 overrides stale mask_input errors!
                    prev_pred_v = (cur_s_logits[0, 0, :nh224, :nw224] > 0.0).float()
                    tc_v = tc_bin[0, 0, :nh224, :nw224]
                    err_mask = (prev_pred_v != tc_v)
                    err_bce = F.binary_cross_entropy_with_logits(smc[0, 0, :nh224, :nw224].float()[err_mask], tc_v[err_mask]) if err_mask.any() else 0.0

                    loss_int = loss_int + 0.90 * (
                        valid_mask_loss(smc, tmc_224, tc_bin, nh224, nw224)
                        + 0.50 * err_bce
                        + 0.35 * valid_dice_only(smc, tgt_m_for_err.view(1, 1, 224, 224), nh224, nw224)
                        + 0.25 * F.mse_loss(sic.float(), 0.5 * sc_true_iou + 0.5 * tic_t)
                    )
                    cur_s_logits = smc.detach()

                if tgt_box_896 is not None:
                    with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                        tbm_np, tbi_np, _ = sam3_full.predict_inst(
                            stt, box=tgt_box_896.cpu().numpy()[None, :], multimask_output=False, return_logits=True,
                        )
                        tbm_224 = F.interpolate(torch.from_numpy(tbm_np).float().to(device).unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False)
                        tbi_t = torch.from_numpy(tbi_np).float().to(device).unsqueeze(0)
                    sbm, sbi = model.decode_masks(emb2, hr_feats, boxes=tgt_box_896.unsqueeze(0), multimask_output=False)
                    tb_bin = (tbm_224 > 0.0).float()
                    sb_true_iou = compute_actual_iou(sbm, tb_bin, nh224, nw224)
                    loss_int = loss_int + 0.75 * (
                        valid_mask_loss(sbm, tbm_224, tb_bin, nh224, nw224)
                        + 0.25 * F.mse_loss(sbi.float(), 0.5 * sb_true_iou + 0.5 * tbi_t)
                    )
                n_roll += 1

            if n_roll > 0:
                loss = loss + loss_int / float(n_roll)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(all_opt_params, 1.0)
        if torch.isfinite(gn):
            opt.step()
        sched.step()
        run_loss += float(loss.item())
        updates += 1

        if updates % 250 == 0:
            fg_abs = float(model.fusion_gate.detach().abs().mean().item())
            qg_abs = float(model.query_spatial_gate.detach().abs().mean().item())
            print(
                f"[Stage 3] Update {updates}/{args.end_step} | lr={sched.get_last_lr()[0]:.2e} "
                f"| loss={run_loss / 250.0:.4f} | |fg|={fg_abs:.4f} |qg|={qg_abs:.4f}",
                flush=True,
            )
            run_loss = 0.0

    if args.save_state:
        sp = Path(args.save_state)
        sp.parent.mkdir(parents=True, exist_ok=True)
        tr_fp32 = {k: v.detach().cpu() for k, v in model.state_dict().items() if k.startswith(TRAINABLE_PREFIXES)}
        torch.save({"trainable_fp32": tr_fp32, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "rng_state": rng.getstate(), "step": updates}, sp)
        print(f"Saved Stage 3 FP32 resume state to {sp}", flush=True)

    bf16_sd = {k: (v.detach().to(torch.bfloat16).cpu() if (v.is_floating_point() and v.ndim >= 2) else v.detach().cpu()) for k, v in model.state_dict().items()}
    out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": bf16_sd,
            "img_size": 896,
            "num_enc_layers": num_enc,
            "num_dec_layers": num_dec,
            "sam3_box_prompt_encoding": True,
            "freeze_fusion_gate": args.freeze_fusion_gate,
        },
        out_p,
    )
    print(f"Saved unified BF16 checkpoint to {out_p}", flush=True)


if __name__ == "__main__":
    main()
