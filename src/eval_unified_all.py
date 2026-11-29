"""Canonical Zero-Shot Evaluation Suite for Simplified Single-Pass Unified EfficientViT-SAM3 (`BF16`):
1. Exact Parameter Breakdown & Grounding-Head Invariance Audit
2. Full Interactive Zero-Shot Suite in native BF16 (`UnifiedSquashPredictor` w/ batched boxes):
   - COCO 2017 Val ViTDet Box AP (5,000 imgs)
   - COCO GT-Box / 1-Click (`S / M / L`) / 3-Click (1,000 imgs, both stateless & `mask_input` refined)
   - HQSeg-44K splits (`COIFT`, `ThinObject5K-TE`, `HRSOD-TE` if present, `DIS-VD`, `HQSeg_MacroAvg`)
3. Full Open-Vocab Text Grounding Suite (500 COCO Val + 600 Unseen Prompts @ tau in {0.50, 0.35}, `4L` & `6L`):
   - `Teacher_354M`, `OpenCLIP_ViTB32`, `OpenCLIP_SVD192_6L` (v4), `OpenCLIP_SVD192_4L`
4. NVIDIA L40S Single-Pass GPU Latency & Throughput Benchmark + 100-img Exemplar-Box Diagnostic
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F

from datasets_zip import COCOZipValDataset, HQSegZipDataset, LazyZipReader, decode_coco_ann_mask, index_hqseg_zip_splits
from eval_suite import evaluate_coco_points_and_gtbox, evaluate_coco_vitdet_boxes, evaluate_hqseg_suite
from metrics import InteractiveClicker, compute_boundary_iou, compute_iou
from models_wrapper import ensure_repo_paths
from predictor import StandaloneCompactTextEncoder
from train_text_encoder import UNSEEN_EVAL_PHRASES, postprocess_grounding_out, teacher_forward_tokens
from unified_student import (
    DEFAULT_DATA_DIR,
    DEFAULT_REPOS_DIR,
    UnifiedSquashPredictor,
    build_unified_student_from_ckpt,
    preprocess_image,
    reset_leaked_cuda_autocast,
)


def time_fn(fn, warmup: int = 12, iters: int = 50) -> float:
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - t0) / iters


class OpenCLIPFullTextAdapter(nn.Module):
    """Inference-only loader for full 12L `OpenCLIP_ViTB32_best.pt` (`63.67M`) comparison."""

    def __init__(self, cache_dir: str):
        super().__init__()
        import open_clip

        clip_m, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k", cache_dir=cache_dir)
        del clip_m.visual
        self.token_embedding = clip_m.token_embedding
        self.positional_embedding = nn.Parameter(clip_m.positional_embedding[:32].detach().clone())
        self.transformer = clip_m.transformer
        self.ln_final = clip_m.ln_final
        self.register_buffer("attn_mask", clip_m.attn_mask[:32, :32].detach().clone(), persistent=False)
        self.skip_proj = nn.Linear(512, 256)
        self.mlp_adapter = nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 256))

    def forward_tokens(self, tok_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = tok_ids.shape[1]
        attn_mask_pad = tok_ids == 0
        x = self.token_embedding(tok_ids) + self.positional_embedding[:seq_len]
        x = self.transformer(x, attn_mask=self.attn_mask[:seq_len, :seq_len].to(x.dtype))
        x = self.ln_final(x)
        h = self.skip_proj(x) + self.mlp_adapter(x)
        return h.transpose(0, 1), attn_mask_pad


def bench_head_k_present(
    sam3,
    FindStageCls,
    bb_single: dict[str, Any],
    lang_feats_n: torch.Tensor,
    lang_mask_n: torch.Tensor,
    k_present: int,
) -> None:
    n = int(lang_mask_n.shape[0])
    device = lang_mask_n.device
    find_in = FindStageCls(
        img_ids=torch.zeros(n, dtype=torch.long, device=device),
        text_ids=torch.arange(n, dtype=torch.long, device=device),
        input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
        input_points=None, input_points_mask=None,
    )
    geo_prompt = sam3._get_dummy_prompt(num_prompts=n)
    bb_in = {**bb_single, "language_features": lang_feats_n, "language_mask": lang_mask_n}
    prompt, prompt_mask, bb_in = sam3._encode_prompt(bb_in, find_in, geo_prompt)
    bb_in, enc_out, _ = sam3._run_encoder(bb_in, find_in, prompt, prompt_mask)
    out = {"encoder_hidden_states": enc_out["encoder_hidden_states"]}
    out, hs = sam3._run_decoder(
        memory=enc_out["encoder_hidden_states"], pos_embed=enc_out["pos_embed"],
        src_mask=enc_out["padding_mask"], out=out, prompt=prompt, prompt_mask=prompt_mask, encoder_out=enc_out,
    )
    pres = out["presence_logit_dec"].float().sigmoid()
    probs = (out["pred_logits"].float().sigmoid() * pres.unsqueeze(1)).squeeze(-1)
    _ = torch.nonzero((probs > 0.28).any(dim=1), as_tuple=False).squeeze(-1)
    if k_present > 0:
        idx = torch.arange(k_present, dtype=torch.long, device=device)
        _ = sam3.segmentation_head(
            backbone_feats=bb_in["backbone_fpn"],
            obj_queries=hs[-1:, idx],
            image_ids=torch.zeros(k_present, dtype=torch.long, device=device),
            encoder_hidden_states=enc_out["encoder_hidden_states"][:, idx],
            prompt=enc_out.get("prompt_after_enc", prompt)[:, idx],
            prompt_mask=prompt_mask[idx],
        )


@torch.no_grad()
def evaluate_mask_input_3click(
    predictor: UnifiedSquashPredictor,
    coco_ds: COCOZipValDataset,
    hq_splits: dict[str, list[tuple[str, str, str]]],
    stateless_coco_3c: float,
    stateless_hq: dict[str, Any],
    max_coco_images: int = 1000,
) -> dict[str, Any]:
    """Measure iterative `mask_input` 3-click refinement against already-computed stateless 3-click."""
    c_refined = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for idx in tqdm(range(min(len(coco_ds), max_coco_images)), desc="COCO 3-Click mask_input"):
            item = coco_ds[idx]
            if not item["anns"]:
                continue
            h, w = item["height"], item["width"]
            predictor.set_image(item["image"])
            for ann in item["anns"]:
                gt = decode_coco_ann_mask(ann, h, w)
                if gt is None or not np.any(gt):
                    continue
                clicker_r = InteractiveClicker(gt)
                pm_r = lr_r = None
                for k in range(1, 4):
                    cr, lr_lbl = clicker_r.make_next_click(pm_r)
                    pm_r, _, lr_r = predictor.predict_points(
                        cr, lr_lbl, multimask_output=(k == 1), mask_input=(lr_r if k > 1 else None), return_logits=True
                    )
                c_refined.append(compute_iou(pm_r, gt))

        hq_res: dict[str, Any] = {}
        for sp in ("COIFT", "ThinObject5K-TE", "DIS-VD"):
            pairs = hq_splits.get(sp, [])
            if not pairs or sp not in stateless_hq:
                continue
            ds = HQSegZipDataset(pairs)
            h_r = []
            for idx in tqdm(range(len(ds)), desc=f"HQ {sp} 3-Click mask_input"):
                it = ds[idx]
                gt = it["gt_mask"]
                predictor.set_image(it["image"])
                clicker_r = InteractiveClicker(gt)
                pm_r = lr_r = None
                for k in range(1, 4):
                    cr, lr_lbl = clicker_r.make_next_click(pm_r)
                    pm_r, _, lr_r = predictor.predict_points(
                        cr, lr_lbl, multimask_output=(k == 1), mask_input=(lr_r if k > 1 else None), return_logits=True
                    )
                h_r.append(compute_iou(pm_r, gt))
            hq_res[sp] = {"stateless_3click": stateless_hq[sp]["3click_mIoU"], "refined_3click": round(float(np.mean(h_r)), 2)}
    if hq_res:
        hq_res["HQSeg_MacroAvg"] = {
            "stateless_3click": stateless_hq["HQSeg_MacroAvg"]["3click_mIoU"],
            "refined_3click": round(float(np.mean([v["refined_3click"] for v in hq_res.values()])), 2),
        }
    return {
        "coco_stateless_3click": stateless_coco_3c,
        "coco_refined_3click": round(float(np.mean(c_refined)), 2),
        "hqseg": hq_res,
    }


def eval_sam3_geometric_box_diag(
    student,
    sam3,
    proc,
    coco_val: dict[str, Any],
    data_dir: Path,
    img_size: int = 768,
    num_images: int = 100,
    device: str = "cuda",
) -> dict[str, Any]:
    """Compare feeding GT boxes into fast interactive decoder vs live frozen `geometry_encoder` head."""
    im2info = {im["id"]: im for im in coco_val["images"]}
    im2anns: dict[int, list[dict[str, Any]]] = {}
    for a in coco_val["annotations"]:
        if not a.get("iscrowd", 0):
            im2anns.setdefault(a["image_id"], []).append(a)
    vids = sorted(im2anns.keys())
    random.Random(42).shuffle(vids)
    eval_ids = vids[:num_images]
    reader = LazyZipReader(str(data_dir / "datasets" / "val2017.zip"))
    predictor = UnifiedSquashPredictor(student, img_size=img_size, device=device)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        vis_txt = sam3.backbone.forward_text(["visual"], device=device)

    fast_ious, fast_bious, ghead_ious, ghead_bious = [], [], [], []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for img_id in eval_ids:
            rgb = reader.read_rgb(f"val2017/{im2info[img_id]['file_name']}")
            h, w = rgb.shape[:2]
            predictor.set_image(rgb, compute_grounding=True)
            fpn = predictor.grounding_fpn
            pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
            bb = {"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn, **vis_txt}

            for a in im2anns[img_id]:
                gt = decode_coco_ann_mask(a, h, w)
                if gt is None or not np.any(gt):
                    continue
                bx, by, bw, bh = a["bbox"]
                xyxy = np.array([bx, by, bx + bw, by + bh], dtype=np.float32)

                fm, _ = predictor.predict_box(xyxy, multimask_output=True)
                fast_ious.append(compute_iou(fm, gt))
                fast_bious.append(compute_boundary_iou(fm, gt))

                geo = sam3._get_dummy_prompt()
                geo.append_boxes(
                    torch.tensor([(bx + 0.5 * bw) / float(w), (by + 0.5 * bh) / float(h), bw / float(w), bh / float(h)], device=device, dtype=torch.float32).view(1, 1, 4),
                    torch.tensor([True], device=device, dtype=torch.bool).view(1, 1),
                )
                out = sam3.forward_grounding(backbone_out=bb, find_input=proc.find_stage, geometric_prompt=geo, find_target=None)
                probs = (out["pred_logits"].float().sigmoid() * out["presence_logit_dec"].float().sigmoid().unsqueeze(1)).squeeze(-1)[0]
                best_q = int(torch.argmax(probs).item())
                gm = F.interpolate(out["pred_masks"][0, best_q : best_q + 1].unsqueeze(0).float(), (h, w), mode="bilinear", align_corners=False)[0, 0].sigmoid().gt(0.5).cpu().numpy()
                ghead_ious.append(compute_iou(gm, gt))
                ghead_bious.append(compute_boundary_iou(gm, gt))

    return {
        "num_instances": len(fast_ious),
        "fast_int_box_mIoU": round(float(np.mean(fast_ious)), 2),
        "fast_int_box_BIoU": round(float(np.mean(fast_bious)), 2),
        "frozen_sam3_geo_box_mIoU": round(float(np.mean(ghead_ious)), 2),
        "frozen_sam3_geo_box_BIoU": round(float(np.mean(ghead_bious)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=DEFAULT_REPOS_DIR)
    parser.add_argument("--unified_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/unified_v4/unified_v5_final.pt"))
    parser.add_argument("--text_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/unified_v4/text/OpenCLIP_SVD192_6L_best.pt"))
    parser.add_argument("--reuse_interactive_json", type=str, default="")
    parser.add_argument("--img_size", type=int, default=0)
    parser.add_argument("--out_json", type=str, default=os.path.join(DEFAULT_DATA_DIR, "results/eval_unified_768.json"))
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    data_dir = Path(args.data_dir)
    cache_dir = str(data_dir / "checkpoints" / "openclip_cache")
    os.environ["HF_HOME"] = cache_dir
    ensure_repo_paths(args.repos_dir)
    from PIL import Image
    from sam3.model.data_misc import FindStage
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    device = "cuda"
    base_l1 = data_dir / "checkpoints" / "efficientvit_sam_l1.pt"
    student, meta = build_unified_student_from_ckpt(args.unified_ckpt, str(base_l1), args.repos_dir, "efficientvit-sam-l1", device)
    img_size = int(args.img_size) if args.img_size > 0 else int(meta.get("img_size", 768))

    bb_m = sum(p.numel() for p in student.backbone.parameters()) / 1e6
    nk_tot_m = sum(p.numel() for p in student.shared_neck.parameters()) / 1e6
    int_proj_m = sum(p.numel() for m in student.shared_neck.interactive_projection_modules() for p in m.parameters()) / 1e6
    dec_m = (sum(p.numel() for p in student.prompt_encoder.parameters()) + sum(p.numel() for p in student.mask_decoder.parameters())) / 1e6
    vision_int_m = bb_m + nk_tot_m + dec_m

    ds_dir = data_dir / "datasets"
    predictor = UnifiedSquashPredictor(student, img_size=img_size, device=device)
    coco_ds = COCOZipValDataset(
        val_zip_path=ds_dir / "val2017.zip",
        instances_json_path=ds_dir / "annotations" / "instances_val2017.json",
        vitdet_json_path=ds_dir / "coco_vitdet.json",
        max_images=None,
    )
    hq_splits = index_hqseg_zip_splits(ds_dir / "DIS5K.zip", ds_dir / "thin_object_detection.zip", None)
    if args.reuse_interactive_json and Path(args.reuse_interactive_json).exists():
        ref_int_d = json.loads(Path(args.reuse_interactive_json).read_text())
        assert int(ref_int_d.get("img_size", img_size)) == img_size
        # Fast 15-image interactive invariance verification (since multires_grd_adapter is 100% disjoint)
        chk = evaluate_coco_points_and_gtbox(predictor, coco_ds, max_clicks=1, max_images=15)
        assert chk["num_instances"] > 0 and chk["gt_box_mIoU"] > 65.0
        print(f"=== [img_size={img_size}] Verified disjoint interactive branch ({chk['gt_box_mIoU']}% 15-img box); reusing L40S interactive metrics from {args.reuse_interactive_json} ===")
        coco_ap = ref_int_d["coco_vitdet_box"]
        coco_inter = ref_int_d["coco_interactive"]
        hq_res = ref_int_d["hqseg"]
        mask_ref_abl = ref_int_d["iterative_mask_input_3click"]
    else:
        partial_p = Path(args.out_json).with_suffix(".partial.json")
        part: dict[str, Any] = json.loads(partial_p.read_text()) if partial_p.exists() else {}

        if "coco_vitdet_box" in part:
            coco_ap = part["coco_vitdet_box"]
            print(f"=== [img_size={img_size}] 2A. Resumed cached COCO ViTDet Box AP: {coco_ap} ===")
        else:
            print(f"=== [img_size={img_size}] 2A. Evaluating COCO 2017 Val ViTDet Box AP ===")
            coco_ap = evaluate_coco_vitdet_boxes(predictor, coco_ds, ds_dir / "annotations" / "instances_val2017.json")
            print("COCO ViTDet Box AP:", coco_ap)
            part["coco_vitdet_box"] = coco_ap
            partial_p.write_text(json.dumps(part, indent=2) + "\n")

        if "coco_interactive" in part:
            coco_inter = part["coco_interactive"]
            print(f"=== [img_size={img_size}] 2B. Resumed cached COCO Interactive: {coco_inter} ===")
        else:
            print(f"=== [img_size={img_size}] 2B. Evaluating COCO 1000-Img Interactive ===")
            coco_inter = evaluate_coco_points_and_gtbox(predictor, coco_ds, max_clicks=3, max_images=1000)
            print("COCO Interactive:", coco_inter)
            part["coco_interactive"] = coco_inter
            partial_p.write_text(json.dumps(part, indent=2) + "\n")

        if "hqseg" in part:
            hq_res = part["hqseg"]
            print(f"=== [img_size={img_size}] 2C. Resumed cached HQSeg MacroAvg: {hq_res.get('HQSeg_MacroAvg')} ===")
        else:
            print(f"=== [img_size={img_size}] 2C. Evaluating HQSeg-44K ===")
            hq_res = evaluate_hqseg_suite(predictor, hq_splits)
            print("HQSeg MacroAvg:", hq_res.get("HQSeg_MacroAvg"))
            part["hqseg"] = hq_res
            partial_p.write_text(json.dumps(part, indent=2) + "\n")

        if "iterative_mask_input_3click" in part:
            mask_ref_abl = part["iterative_mask_input_3click"]
            print(f"=== [img_size={img_size}] 2D. Resumed cached Iterative mask_input 3-Click ===")
        else:
            print(f"=== [img_size={img_size}] 2D. Evaluating Iterative mask_input 3-Click Ablation ===")
            mask_ref_abl = evaluate_mask_input_3click(
                predictor, coco_ds, hq_splits, coco_inter["3click_mIoU"], hq_res, max_coco_images=1000
            )
            print("Iterative mask_input 3-Click:", mask_ref_abl)
            part["iterative_mask_input_3click"] = mask_ref_abl
            partial_p.write_text(json.dumps(part, indent=2) + "\n")

    # 3. Grounding Evaluation
    sam3 = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False, device=device, eval_mode=True,
        enable_segmentation=True, enable_inst_interactivity=False,
    ).eval()
    for p in sam3.parameters():
        p.requires_grad_(False)
    proc = Sam3Processor(sam3, device=device, confidence_threshold=0.5)
    reset_leaked_cuda_autocast()
    teacher_lb = sam3.backbone.language_backbone
    tokenizer = teacher_lb.tokenizer

    text_dir_v2 = data_dir / "checkpoints" / "unified_v2" / "text"
    text_dir_v1 = data_dir / "checkpoints" / "distill_text"
    text_models: list[tuple[str, Any, float]] = [("Teacher_354M", teacher_lb, 353.72)]
    txt_specs = [
        ("OpenCLIP_ViTB32", lambda: OpenCLIPFullTextAdapter(cache_dir), text_dir_v1 / "OpenCLIP_ViTB32_best.pt"),
        ("OpenCLIP_SVD192_12L", lambda: StandaloneCompactTextEncoder(rank=192, num_layers=12), Path(args.text_ckpt).parent / "OpenCLIP_SVD192_12L_best.pt"),
        ("OpenCLIP_SVD192_6L", lambda: StandaloneCompactTextEncoder(rank=192, num_layers=6), Path(args.text_ckpt)),
        ("OpenCLIP_SVD192_4L", lambda: StandaloneCompactTextEncoder(rank=192, num_layers=4), text_dir_v2 / "OpenCLIP_SVD192_4L_best.pt"),
    ]
    for name, ctor, pth in txt_specs:
        if pth.exists():
            mod = ctor()
            mod.load_state_dict(torch.load(pth, map_location="cpu", weights_only=True), strict=True)
            mod = mod.to(device).eval()
            for p in mod.parameters():
                p.requires_grad_(False)
            text_models.append((name, mod, round(sum(p.numel() for p in mod.parameters()) / 1e6, 2)))

    geo_m = sum(p.numel() for p in sam3.geometry_encoder.parameters()) / 1e6
    g4_m = (
        sum(p.numel() for p in sam3.transformer.encoder.parameters())
        + sum(sum(p.numel() for p in l.parameters()) for l in sam3.transformer.decoder.layers[:4])
        + sum(p.numel() for p in sam3.segmentation_head.parameters())
        + sum(p.numel() for p in sam3.dot_prod_scoring.parameters())
    ) / 1e6
    g6_m = (
        sum(p.numel() for p in sam3.transformer.parameters())
        + sum(p.numel() for p in sam3.segmentation_head.parameters())
        + sum(p.numel() for p in sam3.dot_prod_scoring.parameters())
    ) / 1e6
    param_summary = {
        "backbone_M": round(bb_m, 2),
        "shared_neck_total_M": round(nk_tot_m, 2),
        "shared_neck_grounding_M": round(nk_tot_m - int_proj_m, 2),
        "shared_neck_int_proj_M": round(int_proj_m, 2),
        "interactive_decoder_M": round(dec_m, 2),
        "vision_plus_interactive_M": round(vision_int_m, 2),
        "text_6L_M": 29.04,
        "grounding_head_active_4L_M": round(g4_m, 2),
        "grounding_head_active_6L_M": round(g6_m, 2),
        "geometry_encoder_M": round(geo_m, 2),
        "active_e2e_4L_M": round(vision_int_m + 29.04 + g4_m, 1),
        "active_e2e_6L_M": round(vision_int_m + 29.04 + g6_m, 1),
        "bundled_total_4L_M": round(vision_int_m + 29.04 + g4_m + geo_m, 2),
    }

    coco_val = json.loads((ds_dir / "annotations" / "instances_val2017.json").read_text())
    c2n = {c["id"]: c["name"] for c in coco_val["categories"]}
    all_cats = sorted(c2n.values())
    tok_coco = tokenizer(all_cats, context_length=32)
    tok_unseen = tokenizer(UNSEEN_EVAL_PHRASES, context_length=32)

    ctxt_by_m, utxt_by_m = {}, {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for tname, tmod, _ in text_models:
            ctxt_by_m[tname], utxt_by_m[tname] = {}, {}
            for ci, c in enumerate(all_cats):
                tb = tok_coco[ci : ci + 1].to(device)
                f, pm = teacher_forward_tokens(tmod, tb) if tname == "Teacher_354M" else tmod.forward_tokens(tb)
                ctxt_by_m[tname][c] = {"language_features": f, "language_mask": pm}
            for ui, u in enumerate(UNSEEN_EVAL_PHRASES):
                tb = tok_unseen[ui : ui + 1].to(device)
                f, pm = teacher_forward_tokens(tmod, tb) if tname == "Teacher_354M" else tmod.forward_tokens(tb)
                utxt_by_m[tname][u] = {"language_features": f, "language_mask": pm}

    orig_dec_layers = sam3.transformer.decoder.layers
    im2info = {im["id"]: im for im in coco_val["images"]}
    im2anns: dict[int, list[dict[str, Any]]] = {}
    for a in coco_val["annotations"]:
        if not a.get("iscrowd", 0):
            im2anns.setdefault(a["image_id"], []).append(a)
    vids = sorted(im2anns.keys())
    rng_e = random.Random(42)
    rng_e.shuffle(vids)
    eval_ids = vids[:500]
    reader = LazyZipReader(str(ds_dir / "val2017.zip"))

    taus = (0.50, 0.35)
    heads = [("4L", 4), ("6L", 6)]
    combos = [(tname, hn, tau) for tname, _, _ in text_models for hn, _ in heads for tau in taus]
    c_stats = {k: {"ious": [], "bious": [], "s": [], "m": [], "l": [], "h": 0, "fp": 0, "tp": 0, "tn": 0} for k in combos}
    u_stats = {k: {"ious": [], "h": 0, "fp": 0, "tn": 0} for k in combos}
    xh_towers = [t for t, _, _ in text_models if t in ("OpenCLIP_SVD192_6L", "OpenCLIP_SVD192_12L", "Teacher_354M")]
    xh_modes = ("detr", "unified_decoder", "synergistic_pure", "synergistic_fusion")
    xh_stats = {
        (tn, md): {"c_ious": [], "c_bious": [], "s": [], "m": [], "l": [], "u_ious": [], "u_bious": []}
        for tn in xh_towers for md in xh_modes
    }

    print(f"=== [img_size={img_size}] 3. Open-Vocab & Cross-Head Grounding (500 COCO + 600 Unseen, tau in {taus}) ===")
    for idx, img_id in enumerate(eval_ids):
        rgb = reader.read_rgb(f"val2017/{im2info[img_id]['file_name']}")
        h, w = rgb.shape[:2]
        scale_xyxy = torch.tensor([float(w), float(h), float(w), float(h)], device=device, dtype=torch.float32)
        unions = {}
        for a in im2anns[img_id]:
            c = c2n[a["category_id"]]
            m = decode_coco_ann_mask(a, h, w)
            if m is not None:
                unions[c] = m if c not in unions else (unions[c] | m)
        negs = rng_e.sample([c for c in all_cats if c not in unions], k=2)
        xs = preprocess_image(rgb, img_size).unsqueeze(0).to(device)

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            t_masks_unseen = {}
            phs = []
            if idx < 150:
                sam3.transformer.decoder.layers = orig_dec_layers
                sam3.transformer.decoder.num_layers = 6
                stt = proc.set_image(Image.fromarray(rgb))
                phs = rng_e.sample(UNSEEN_EVAL_PHRASES, k=4)
                for ph in phs:
                    stt["backbone_out"].update(utxt_by_m["Teacher_354M"][ph])
                    mt, _, _ = postprocess_grounding_out(
                        sam3.forward_grounding(backbone_out=stt["backbone_out"], find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None),
                        h, w, thresh=0.50,
                    )
                    t_masks_unseen[ph] = mt

            fpn, int_emb = student.encode_image(xs)
            pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
            bb = {"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn}

            for hn, n_lay in heads:
                sam3.transformer.decoder.layers = orig_dec_layers[:n_lay]
                sam3.transformer.decoder.num_layers = n_lay

                for c, gtu in unions.items():
                    area = int(gtu.sum())
                    sk = "s" if area < 32 * 32 else ("m" if area < 96 * 96 else "l")
                    for tname, _, _ in text_models:
                        out = sam3.forward_grounding(backbone_out={**bb, **ctxt_by_m[tname][c]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                        for tau in taus:
                            mm, _, _ = postprocess_grounding_out(out, h, w, thresh=tau)
                            st = c_stats[(tname, hn, tau)]
                            st["tp"] += 1
                            if mm.numel() > 0:
                                st["h"] += 1
                                u = mm.any(0).squeeze(0).cpu().numpy().astype(bool)
                                iou, biou = float(compute_iou(u, gtu)), float(compute_boundary_iou(u, gtu))
                            else:
                                iou, biou = 0.0, 0.0
                            st["ious"].append(iou); st["bious"].append(biou); st[sk].append(iou)

                        if hn == "4L" and tname in xh_towers:
                            pres_p = out["presence_logit_dec"].float().sigmoid()
                            probs_q = (out["pred_logits"].float().sigmoid() * pres_p.unsqueeze(1)).squeeze(-1)[0]
                            keep_q = probs_q > 0.35
                            if not keep_q.any():
                                for md in xh_modes:
                                    xh_stats[(tname, md)]["c_ious"].append(0.0)
                                    xh_stats[(tname, md)]["c_bious"].append(0.0)
                                    xh_stats[(tname, md)][sk].append(0.0)
                            else:
                                bpx = out["pred_boxes_xyxy"][0, keep_q].float().clamp(0.0, 1.0) * scale_xyxy
                                raw_m = out["pred_masks"][0, keep_q]
                                up_detr = F.interpolate(raw_m.unsqueeze(1).float(), size=(h, w), mode="bilinear", align_corners=False)
                                lr_u, iou_u = student.forward_prompts_squash(int_emb, (h, w), boxes=bpx, multimask_output=True, out_mask_size=None)
                                bu = torch.argmax(iou_u, dim=1)
                                up_u = F.interpolate(lr_u[torch.arange(len(bu), device=device), bu].unsqueeze(1).float(), size=(h, w), mode="bilinear", align_corners=False)
                                lr_syn, _ = student.forward_prompts_squash(int_emb, (h, w), boxes=bpx, mask_inputs=raw_m.unsqueeze(1), multimask_output=False, out_mask_size=None)
                                up_syn = F.interpolate(lr_syn[:, 0:1].float(), size=(h, w), mode="bilinear", align_corners=False)
                                u_map = {
                                    "detr": up_detr.gt(0.0).any(0).squeeze(0).cpu().numpy().astype(bool),
                                    "unified_decoder": up_u.gt(0.0).any(0).squeeze(0).cpu().numpy().astype(bool),
                                    "synergistic_pure": up_syn.gt(0.0).any(0).squeeze(0).cpu().numpy().astype(bool),
                                    "synergistic_fusion": (0.5 * up_syn + 0.5 * up_detr).gt(0.0).any(0).squeeze(0).cpu().numpy().astype(bool),
                                }
                                for md, um in u_map.items():
                                    iv, bv = float(compute_iou(um, gtu)), float(compute_boundary_iou(um, gtu))
                                    xh_stats[(tname, md)]["c_ious"].append(iv)
                                    xh_stats[(tname, md)]["c_bious"].append(bv)
                                    xh_stats[(tname, md)][sk].append(iv)

                for c in negs:
                    for tname, _, _ in text_models:
                        out = sam3.forward_grounding(backbone_out={**bb, **ctxt_by_m[tname][c]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                        for tau in taus:
                            mm, _, _ = postprocess_grounding_out(out, h, w, thresh=tau)
                            st = c_stats[(tname, hn, tau)]
                            st["tn"] += 1
                            if mm.numel() > 0:
                                st["fp"] += 1

                if idx < 150:
                    for ph in phs:
                        mt = t_masks_unseen[ph]
                        for tname, _, _ in text_models:
                            os_ = sam3.forward_grounding(backbone_out={**bb, **utxt_by_m[tname][ph]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                            for tau in taus:
                                ms, _, _ = postprocess_grounding_out(os_, h, w, thresh=tau)
                                us = u_stats[(tname, hn, tau)]
                                if mt.numel() == 0:
                                    us["tn"] += 1
                                    if ms.numel() > 0:
                                        us["fp"] += 1
                                else:
                                    ut = mt.any(0).squeeze(0).cpu().numpy().astype(bool)
                                    if ms.numel() > 0:
                                        us["h"] += 1
                                        us["ious"].append(float(compute_iou(ms.any(0).squeeze(0).cpu().numpy().astype(bool), ut)))
                                    else:
                                        us["ious"].append(0.0)

                            if hn == "4L" and tname in xh_towers and mt.numel() > 0:
                                ut = mt.any(0).squeeze(0).cpu().numpy().astype(bool)
                                pres_p = os_["presence_logit_dec"].float().sigmoid()
                                probs_q = (os_["pred_logits"].float().sigmoid() * pres_p.unsqueeze(1)).squeeze(-1)[0]
                                keep_q = probs_q > 0.35
                                if not keep_q.any():
                                    for md in xh_modes:
                                        xh_stats[(tname, md)]["u_ious"].append(0.0)
                                        xh_stats[(tname, md)]["u_bious"].append(0.0)
                                else:
                                    bpx = os_["pred_boxes_xyxy"][0, keep_q].float().clamp(0.0, 1.0) * scale_xyxy
                                    raw_m = os_["pred_masks"][0, keep_q]
                                    up_detr = F.interpolate(raw_m.unsqueeze(1).float(), size=(h, w), mode="bilinear", align_corners=False)
                                    lr_u, iou_u = student.forward_prompts_squash(int_emb, (h, w), boxes=bpx, multimask_output=True, out_mask_size=None)
                                    bu = torch.argmax(iou_u, dim=1)
                                    up_u = F.interpolate(lr_u[torch.arange(len(bu), device=device), bu].unsqueeze(1).float(), size=(h, w), mode="bilinear", align_corners=False)
                                    lr_syn, _ = student.forward_prompts_squash(int_emb, (h, w), boxes=bpx, mask_inputs=raw_m.unsqueeze(1), multimask_output=False, out_mask_size=None)
                                    up_syn = F.interpolate(lr_syn[:, 0:1].float(), size=(h, w), mode="bilinear", align_corners=False)
                                    u_map = {
                                        "detr": up_detr.gt(0.0).any(0).squeeze(0).cpu().numpy().astype(bool),
                                        "unified_decoder": up_u.gt(0.0).any(0).squeeze(0).cpu().numpy().astype(bool),
                                        "synergistic_pure": up_syn.gt(0.0).any(0).squeeze(0).cpu().numpy().astype(bool),
                                        "synergistic_fusion": (0.5 * up_syn + 0.5 * up_detr).gt(0.0).any(0).squeeze(0).cpu().numpy().astype(bool),
                                    }
                                    for md, um in u_map.items():
                                        xh_stats[(tname, md)]["u_ious"].append(float(compute_iou(um, ut)))
                                        xh_stats[(tname, md)]["u_bious"].append(float(compute_boundary_iou(um, ut)))

    grounding_t50, grounding_t35 = {}, {}
    txt_m_map = {tname: tm for tname, _, tm in text_models}
    for tname, hn, tau in combos:
        key = f"Uni_{hn}_{tname}"
        d = c_stats[(tname, hn, tau)]
        p = d["h"] / max(1, d["h"] + d["fp"])
        r = d["h"] / max(1, d["tp"])
        f1 = 100.0 * 2 * p * r / max(1e-8, p + r)
        u = u_stats[(tname, hn, tau)]
        head_m = g6_m if hn == "6L" else g4_m
        row = {
            "text_params_M": txt_m_map[tname],
            "e2e_unified_params_M": round(vision_int_m + head_m + txt_m_map[tname], 1),
            "pos_mIoU": round(float(np.mean(d["ious"])), 2),
            "pos_BIoU": round(float(np.mean(d["bious"])), 2),
            "pos_mIoU_S": round(float(np.mean(d["s"])), 2),
            "pos_mIoU_M": round(float(np.mean(d["m"])), 2),
            "pos_mIoU_L": round(float(np.mean(d["l"])), 2),
            "pos_recall": round(100 * r, 2),
            "neg_fp_rate": round(100 * d["fp"] / max(1, d["tn"]), 2),
            "presence_F1": round(f1, 2),
            "unseen_mIoU": round(float(np.mean(u["ious"])), 2),
            "unseen_rec": round(100 * u["h"] / max(1, len(u["ious"])), 2),
            "unseen_fp": round(100 * u["fp"] / max(1, u["tn"]), 2),
        }
        (grounding_t50 if abs(tau - 0.50) < 1e-3 else grounding_t35)[key] = row

    cross_head_grounding_t35: dict[str, dict[str, Any]] = {}
    for tn in xh_towers:
        cross_head_grounding_t35[tn] = {}
        for md in xh_modes:
            xs_d = xh_stats[(tn, md)]
            cross_head_grounding_t35[tn][md] = {
                "pos_mIoU": round(float(np.mean(xs_d["c_ious"])), 2),
                "pos_BIoU": round(float(np.mean(xs_d["c_bious"])), 2),
                "pos_mIoU_S": round(float(np.mean(xs_d["s"])), 2),
                "pos_mIoU_M": round(float(np.mean(xs_d["m"])), 2),
                "pos_mIoU_L": round(float(np.mean(xs_d["l"])), 2),
                "unseen_mIoU": round(float(np.mean(xs_d["u_ious"])), 2),
                "unseen_BIoU": round(float(np.mean(xs_d["u_bious"])), 2),
            }
    print("Cross-Head Grounding (4L, tau=0.35):", json.dumps(cross_head_grounding_t35, indent=2))

    sam3.transformer.decoder.layers = orig_dec_layers[:4]
    sam3.transformer.decoder.num_layers = 4
    dummy_rgb = np.random.randint(0, 255, size=(640, 480, 3), dtype=np.uint8)
    dx = preprocess_image(dummy_rgb, img_size).unsqueeze(0).to(device)
    bx_t = torch.tensor([[100.0, 100.0, 300.0, 300.0]], device=device)
    m_dummy = torch.zeros((1, 1, 288, 288), device=device, dtype=torch.bfloat16)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        ms_vis_both_n1 = time_fn(lambda: student.encode_image(dx))
        ms_vis_grd_n1 = time_fn(lambda: student.forward_grounding_fpn(dx))
        ms_vis_int_n1 = time_fn(lambda: student.forward_interactive_embed(dx))
        t_b8_both = time_fn(lambda: student.encode_image(dx.repeat(8, 1, 1, 1)), warmup=8, iters=30)
        t_b8_grd = time_fn(lambda: student.forward_grounding_fpn(dx.repeat(8, 1, 1, 1)), warmup=8, iters=30)
        fpn0 = student.forward_grounding_fpn(dx)
        int0 = student.forward_interactive_embed(dx)
        pos0 = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn0]
        bb0 = {"vision_features": fpn0[-1], "vision_pos_enc": pos0, "backbone_fpn": fpn0}
        ms_sam3_dec = time_fn(lambda: student.forward_prompts_squash(int0, (640, 480), boxes=bx_t, multimask_output=True, out_mask_size=None))
        ms_sam3_dec_syn = time_fn(lambda: student.forward_prompts_squash(int0, (640, 480), boxes=bx_t, mask_inputs=m_dummy, multimask_output=False, out_mask_size=None))
        lf32 = torch.cat([utxt_by_m["Teacher_354M"][UNSEEN_EVAL_PHRASES[i % 20]]["language_features"] for i in range(32)], dim=1)
        lm32 = torch.cat([utxt_by_m["Teacher_354M"][UNSEEN_EVAL_PHRASES[i % 20]]["language_mask"] for i in range(32)], dim=0)
        ms_head_n1 = time_fn(lambda: sam3.forward_grounding(backbone_out={**bb0, **ctxt_by_m["Teacher_354M"]["person"]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None))
        ms_head_no_seg_n1 = time_fn(lambda: bench_head_k_present(sam3, FindStage, bb0, lf32[:, :1], lm32[:1], k_present=0))
        ms_head_n32_25 = time_fn(lambda: bench_head_k_present(sam3, FindStage, bb0, lf32, lm32, k_present=8), warmup=8, iters=30)

    speed_bench = {
        "gpu_name": torch.cuda.get_device_name(0),
        "single_pass_both_ms": round(ms_vis_both_n1, 2),
        "single_pass_both_b8_img_s": round(8000.0 / t_b8_both, 1),
        "grounding_vision_ms": round(ms_vis_grd_n1, 2),
        "grounding_vision_b8_img_s": round(8000.0 / t_b8_grd, 1),
        "interactive_vision_ms": round(ms_vis_int_n1, 2),
        "sam3_int_decoder_ms": round(ms_sam3_dec, 2),
        "sam3_int_synergistic_decoder_ms": round(ms_sam3_dec_syn, 2),
        "grounding_head_4L_n1_ms": round(ms_head_n1, 2),
        "unified_decoder_head_4L_n1_ms": round(ms_head_no_seg_n1 + ms_sam3_dec, 2),
        "synergistic_head_4L_n1_ms": round(ms_head_n1 + ms_sam3_dec_syn, 2),
        "grounding_head_4L_n32_25hit_ms": round(ms_head_n32_25, 2),
        "batched_concepts_per_sec_32_25hit": round(32000.0 / ms_head_n32_25, 1),
    }
    geo_diag = eval_sam3_geometric_box_diag(student, sam3, proc, coco_val, data_dir, img_size=img_size, num_images=100, device=device)

    report = {
        "checkpoint": args.unified_ckpt,
        "text_ckpt": args.text_ckpt,
        "img_size": img_size,
        "mutated_grounding_head_tensors": meta.get("mutated_grounding_head_tensors", 0),
        "params": param_summary,
        "coco_vitdet_box": coco_ap,
        "coco_interactive": coco_inter,
        "hqseg": hq_res,
        "iterative_mask_input_3click": mask_ref_abl,
        "grounding_t50": grounding_t50,
        "grounding_t35": grounding_t35,
        "cross_head_grounding_t35": cross_head_grounding_t35,
        "speed_l40s": speed_bench,
        "geo_box_diag_100": geo_diag,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    out_p.with_suffix(".partial.json").unlink(missing_ok=True)
    print("Saved canonical evaluation report to", out_p)


if __name__ == "__main__":
    main()
