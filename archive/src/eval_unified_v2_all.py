"""Comprehensive Evaluation Suite for Simplified Single-Pass Unified v2 (`UnifiedStudentModel`):
1. Exact Parameter Breakdown & Invariance Audit
2. Full Interactive Zero-Shot Suite via UnifiedSquashPredictor (768^2 squash, ZERO heuristics):
   - COCO 2017 Val ViTDet Box AP (5,000 imgs)
   - COCO GT-Box / 1-Click / 3-Click (1,000 imgs)
   - HQSeg-44K 4 splits (COIFT / ThinObject5K-TE / HRSOD-TE / DIS-VD)
3. Full Open-Vocab Text Grounding Suite (500 COCO Val + 600 Unseen Prompts @ tau=0.50, 6E/4D & 6E/6D):
   - Teacher_354M, OpenCLIP_ViTB32 (63.7M), OpenCLIP_SVD192_6L (~29M), OpenCLIP_SVD192_4L (~23M)
4. Single-Pass GPU Latency & Throughput Benchmark (vision N=1 & B=8, interactive, text N=1/32, batched head)
5. Single-Head vs Fast Interactive Decoder Diagnostic (100 COCO Val images: frozen SAM 3 geometric box vs 4.06M SAM 1 decoder)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from bench_batched_multiconcept import bench_head_k_present
from datasets_zip import COCOZipValDataset, LazyZipReader, decode_coco_ann_mask, index_hqseg_zip_splits
from eval_sam3_text import postprocess_grounding_out
from eval_sam3_text_v2 import time_fn
from eval_suite import evaluate_coco_points_and_gtbox, evaluate_coco_vitdet_boxes, evaluate_hqseg_suite
from metrics import compute_boundary_iou, compute_iou, mask_to_bbox_xyxy
from models_wrapper import ensure_repo_paths
from text_grounding_student import preprocess_squash_512
from train_compact_openclip_text import CompactOpenCLIPTextEncoder
from train_distill_text_encoder import (
    UNSEEN_EVAL_PHRASES,
    OpenCLIPStudentTextEncoder,
    teacher_forward_tokens,
)
from unified_student import UnifiedSquashPredictor, build_unified_student_from_ckpt, reset_leaked_cuda_autocast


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
    """Compare feeding GT boxes into frozen SAM 3 6E/4D grounding head vs fast 4.06M interactive decoder."""
    c2n = {c["id"]: c["name"] for c in coco_val["categories"]}
    im2info = {im["id"]: im for im in coco_val["images"]}
    im2anns: dict[int, list[dict[str, Any]]] = {}
    for a in coco_val["annotations"]:
        if not a.get("iscrowd", 0):
            im2anns.setdefault(a["image_id"], []).append(a)
    vids = sorted(im2anns.keys())
    rng = random.Random(42)
    rng.shuffle(vids)
    eval_ids = vids[:num_images]
    reader = LazyZipReader(str(data_dir / "datasets" / "val2017.zip"))
    predictor = UnifiedSquashPredictor(student, img_size=img_size, device=device)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        vis_txt = sam3.backbone.forward_text(["visual"], device=device)

    fast_ious, fast_bious, ghead_ious, ghead_bious = [], [], [], []
    with torch.inference_mode():
        for img_id in eval_ids:
            rgb = reader.read_rgb(f"val2017/{im2info[img_id]['file_name']}")
            h, w = rgb.shape[:2]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                predictor.set_image(rgb, compute_grounding=True)
            fpn = predictor.grounding_fpn
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
                bb = {"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn, **vis_txt}

            for a in im2anns[img_id]:
                gt = decode_coco_ann_mask(a, h, w)
                if gt is None or not np.any(gt):
                    continue
                bx, by, bw, bh = a["bbox"]
                xyxy = np.array([bx, by, bx + bw, by + bh], dtype=np.float32)

                with torch.autocast("cuda", dtype=torch.bfloat16):
                    fm, _ = predictor.predict_box(xyxy, multimask_output=True)
                fast_ious.append(compute_iou(fm, gt))
                fast_bious.append(compute_boundary_iou(fm, gt))

                cx = (bx + 0.5 * bw) / float(w)
                cy = (by + 0.5 * bh) / float(h)
                nw = bw / float(w)
                nh = bh / float(h)
                geo = sam3._get_dummy_prompt()
                geo.append_boxes(
                    torch.tensor([cx, cy, nw, nh], device=device, dtype=torch.float32).view(1, 1, 4),
                    torch.tensor([True], device=device, dtype=torch.bool).view(1, 1),
                )
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = sam3.forward_grounding(
                        backbone_out=bb, find_input=proc.find_stage, geometric_prompt=geo, find_target=None
                    )
                    probs = (out["pred_logits"].float().sigmoid() * out["presence_logit_dec"].float().sigmoid().unsqueeze(1)).squeeze(-1)[0]
                    best_q = int(torch.argmax(probs).item())
                    gm = (
                        F.interpolate(out["pred_masks"][0, best_q : best_q + 1].unsqueeze(0).float(), (h, w), mode="bilinear", align_corners=False)[0, 0]
                        .sigmoid()
                        .gt(0.5)
                        .cpu()
                        .numpy()
                    )
                ghead_ious.append(compute_iou(gm, gt))
                ghead_bious.append(compute_boundary_iou(gm, gt))

    return {
        "num_instances": len(fast_ious),
        "fast_sam1_box_mIoU": round(float(np.mean(fast_ious)), 2),
        "fast_sam1_box_BIoU": round(float(np.mean(fast_bious)), 2),
        "frozen_sam3_geo_box_mIoU": round(float(np.mean(ghead_ious)), 2),
        "frozen_sam3_geo_box_BIoU": round(float(np.mean(ghead_bious)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unified_ckpt", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_v3/unified_v3_final.pt")
    parser.add_argument("--text_ckpt_v2p", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_v2_plus/text/OpenCLIP_SVD192_6L_best.pt")
    parser.add_argument("--img_size", type=int, default=0)
    parser.add_argument("--out_json", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/results/eval_unified_v2_all.json")
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    cache_dir = "/home/harshila/orcd/pool/tinyml_sam3/checkpoints/openclip_cache"
    os.environ["HF_HOME"] = cache_dir

    data_dir = Path("/home/harshila/orcd/pool/tinyml_sam3")
    repos_dir = "/home/harshila/tinyml_sam3/repos"
    ensure_repo_paths(repos_dir)
    from sam3.model.data_misc import FindStage
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    device = "cuda"
    base_l1 = data_dir / "checkpoints" / "efficientvit_sam_l1.pt"
    ckpt_path = Path(args.unified_ckpt)
    student, meta = build_unified_student_from_ckpt(str(ckpt_path), str(base_l1), repos_dir, "efficientvit-sam-l1", device)
    img_size = int(args.img_size) if args.img_size > 0 else int(meta.get("img_size", 768))

    # 1. Exact Parameter Accounting
    bb_m = sum(p.numel() for p in student.backbone.parameters()) / 1e6
    nk_tot_m = sum(p.numel() for p in student.shared_neck.parameters()) / 1e6
    int_proj_m = sum(
        p.numel() for m in student.shared_neck.interactive_projection_modules() for p in m.parameters()
    ) / 1e6
    dec_m = (sum(p.numel() for p in student.prompt_encoder.parameters()) + sum(p.numel() for p in student.mask_decoder.parameters())) / 1e6
    vision_int_m = bb_m + nk_tot_m + dec_m

    param_summary = {
        "backbone_M": round(bb_m, 2),
        "shared_neck_total_M": round(nk_tot_m, 2),
        "shared_neck_grounding_M": round(nk_tot_m - int_proj_m, 2),
        "shared_neck_int_proj_M": round(int_proj_m, 2),
        "interactive_decoder_M": round(dec_m, 2),
        "vision_plus_interactive_M": round(vision_int_m, 2),
    }
    print("=== 1. Unified v2 Parameter Summary ===", json.dumps(param_summary, indent=2))

    # 2. Full Interactive Suite (COCO ViTDet AP + COCO Pts/GT-Box + HQSeg)
    ds_dir = data_dir / "datasets"
    predictor = UnifiedSquashPredictor(student, img_size=img_size, device=device)
    coco_ds = COCOZipValDataset(
        val_zip_path=ds_dir / "val2017.zip",
        instances_json_path=ds_dir / "annotations" / "instances_val2017.json",
        vitdet_json_path=ds_dir / "coco_vitdet.json",
        max_images=None,
    )
    print("=== 2A. Evaluating COCO 2017 Val ViTDet Box AP ===")
    coco_ap = evaluate_coco_vitdet_boxes(predictor, coco_ds, ds_dir / "annotations" / "instances_val2017.json")
    print("COCO ViTDet Box AP:", coco_ap)

    print("=== 2B. Evaluating COCO 1000-Img Interactive ===")
    coco_inter = evaluate_coco_points_and_gtbox(predictor, coco_ds, max_clicks=3, max_images=1000)
    print("COCO Interactive:", coco_inter)

    print("=== 2C. Evaluating HQSeg-44K 4 Splits ===")
    hq_splits = index_hqseg_zip_splits(ds_dir / "DIS5K.zip", ds_dir / "thin_object_detection.zip", None)
    hq_res = evaluate_hqseg_suite(predictor, hq_splits)
    print("HQSeg MacroAvg:", hq_res.get("HQSeg_MacroAvg"))

    # 3. Load SAM 3 Teacher + Text Towers for Open-Vocab Grounding & Speed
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
    teacher_lb = sam3.backbone.language_backbone
    tokenizer = teacher_lb.tokenizer

    text_dir_v2 = data_dir / "checkpoints" / "unified_v2" / "text"
    text_dir_v1 = data_dir / "checkpoints" / "distill_text"
    text_models: list[tuple[str, Any, float]] = [("Teacher_354M", teacher_lb, 353.72)]

    txt_specs = [
        ("OpenCLIP_ViTB32", lambda: OpenCLIPStudentTextEncoder(cache_dir), text_dir_v1 / "OpenCLIP_ViTB32_best.pt"),
        ("OpenCLIP_SVD192_6L", lambda: CompactOpenCLIPTextEncoder(cache_dir, rank=192, layer_indices=(0, 2, 4, 6, 9, 11)), Path(args.text_ckpt_v2p)),
        ("OpenCLIP_SVD192_4L", lambda: CompactOpenCLIPTextEncoder(cache_dir, rank=192, layer_indices=(0, 4, 8, 11)), text_dir_v2 / "OpenCLIP_SVD192_4L_best.pt"),
    ]
    for name, ctor, pth in txt_specs:
        if pth.exists():
            mod = ctor()
            mod.load_state_dict(torch.load(pth, map_location="cpu", weights_only=True))
            mod = mod.to(device).eval()
            for p in mod.parameters():
                p.requires_grad_(False)
            pm = round(sum(p.numel() for p in mod.parameters()) / 1e6, 2)
            text_models.append((name, mod, pm))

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

    # 3B. Exact 500-img COCO Val + 600-prompt Unseen Open-Vocab @ tau=0.50 (6L and 4L heads)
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

    heads = [("4L", 4), ("6L", 6)]
    combos = [(tname, hn) for tname, _, _ in text_models for hn, _ in heads]
    c_stats = {k: {"ious": [], "bious": [], "s": [], "m": [], "l": [], "h": 0, "fp": 0, "tp": 0, "tn": 0} for k in combos}
    u_stats = {k: {"ious": [], "h": 0, "fp": 0, "tn": 0} for k in combos}

    print("=== 3. Evaluating Open-Vocab Grounding (500 COCO + 600 Unseen, tau=0.50) ===")
    for idx, img_id in enumerate(eval_ids):
        rgb = reader.read_rgb(f"val2017/{im2info[img_id]['file_name']}")
        h, w = rgb.shape[:2]
        unions = {}
        for a in im2anns[img_id]:
            c = c2n[a["category_id"]]
            m = decode_coco_ann_mask(a, h, w)
            if m is not None:
                unions[c] = m if c not in unions else (unions[c] | m)
        negs = rng_e.sample([c for c in all_cats if c not in unions], k=2)
        xs = preprocess_squash_512(rgb, img_size).unsqueeze(0).to(device)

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

            fpn = student.forward_grounding_fpn(xs)
            pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
            bb = {"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn}

            for hn, n_lay in heads:
                sam3.transformer.decoder.layers = orig_dec_layers[:n_lay]
                sam3.transformer.decoder.num_layers = n_lay

                for c, gtu in unions.items():
                    area = int(gtu.sum())
                    sk = "s" if area < 32 * 32 else ("m" if area < 96 * 96 else "l")
                    for tname, _, _ in text_models:
                        out = sam3.forward_grounding(
                            backbone_out={**bb, **ctxt_by_m[tname][c]},
                            find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None,
                        )
                        mm, _, _ = postprocess_grounding_out(out, h, w, thresh=0.50)
                        st = c_stats[(tname, hn)]
                        st["tp"] += 1
                        if mm.numel() > 0:
                            st["h"] += 1
                            u = mm.any(0).squeeze(0).cpu().numpy().astype(bool)
                            iou, biou = float(compute_iou(u, gtu)), float(compute_boundary_iou(u, gtu))
                        else:
                            iou, biou = 0.0, 0.0
                        st["ious"].append(iou); st["bious"].append(biou); st[sk].append(iou)

                for c in negs:
                    for tname, _, _ in text_models:
                        out = sam3.forward_grounding(
                            backbone_out={**bb, **ctxt_by_m[tname][c]},
                            find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None,
                        )
                        mm, _, _ = postprocess_grounding_out(out, h, w, thresh=0.50)
                        st = c_stats[(tname, hn)]
                        st["tn"] += 1
                        if mm.numel() > 0:
                            st["fp"] += 1

                if idx < 150:
                    for ph in phs:
                        mt = t_masks_unseen[ph]
                        for tname, _, _ in text_models:
                            os_ = sam3.forward_grounding(
                                backbone_out={**bb, **utxt_by_m[tname][ph]},
                                find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None,
                            )
                            ms, _, _ = postprocess_grounding_out(os_, h, w, thresh=0.50)
                            us = u_stats[(tname, hn)]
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

    grounding_res: dict[str, Any] = {}
    txt_m_map = {tname: tm for tname, _, tm in text_models}
    for tname, hn in combos:
        key = f"UniV2_{hn}_{tname}"
        d = c_stats[(tname, hn)]
        p = d["h"] / max(1, d["h"] + d["fp"])
        r = d["h"] / max(1, d["tp"])
        f1 = 100.0 * 2 * p * r / max(1e-8, p + r)
        u = u_stats[(tname, hn)]
        head_m = 24.5 if hn == "6L" else 21.8
        e2e_m = round(vision_int_m + head_m + txt_m_map[tname], 1)
        row = {
            "text_params_M": txt_m_map[tname],
            "e2e_unified_params_M": e2e_m,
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
        grounding_res[key] = row
        print(f"  [{key:28s}] COCO={row['pos_mIoU']} (negFP={row['neg_fp_rate']}) | Unseen={row['unseen_mIoU']} (FP={row['unseen_fp']}) | E2E={e2e_m}M")

    # 4. Single-Pass GPU Latency & Throughput Benchmark + 100-img Geometric Box Diagnostic
    sam3.transformer.decoder.layers = orig_dec_layers[:4]
    sam3.transformer.decoder.num_layers = 4
    dummy_rgb = np.random.randint(0, 255, size=(640, 480, 3), dtype=np.uint8)
    dx_768 = preprocess_squash_512(dummy_rgb, img_size).unsqueeze(0).to(device)
    bx_t = torch.tensor([[100.0, 100.0, 300.0, 300.0]], device=device)
    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ms_vis_both_n1 = time_fn(lambda: student.encode_image(dx_768))
            ms_vis_grd_n1 = time_fn(lambda: student.forward_grounding_fpn(dx_768))
            ms_vis_int_n1 = time_fn(lambda: student.forward_interactive_embed(dx_768))
            t_b8_both = time_fn(lambda: student.encode_image(dx_768.repeat(8, 1, 1, 1)), warmup=8, iters=30)
            t_b8_grd = time_fn(lambda: student.forward_grounding_fpn(dx_768.repeat(8, 1, 1, 1)), warmup=8, iters=30)
            fpn0 = student.forward_grounding_fpn(dx_768)
            int0 = student.forward_interactive_embed(dx_768)
            pos0 = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn0]
            bb0 = {"vision_features": fpn0[-1], "vision_pos_enc": pos0, "backbone_fpn": fpn0}
            ms_sam3_dec = time_fn(lambda: student.forward_prompts_squash(int0, (640, 480), boxes=bx_t, multimask_output=True, out_mask_size=None))
            lf32 = torch.cat([utxt_by_m["Teacher_354M"][UNSEEN_EVAL_PHRASES[i % 20]]["language_features"] for i in range(32)], dim=1)
            lm32 = torch.cat([utxt_by_m["Teacher_354M"][UNSEEN_EVAL_PHRASES[i % 20]]["language_mask"] for i in range(32)], dim=0)
            ms_head_n1 = time_fn(lambda: sam3.forward_grounding(backbone_out={**bb0, **ctxt_by_m["Teacher_354M"]["person"]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None))
            ms_head_n32_25 = time_fn(lambda: bench_head_k_present(sam3, FindStage, bb0, lf32, lm32, k_present=8), warmup=8, iters=30)

    speed_bench = {
        "gpu_name": torch.cuda.get_device_name(0),
        "single_pass_both_ms": round(ms_vis_both_n1, 2),
        "single_pass_both_b8_img_s": round(8000.0 / t_b8_both, 1),
        "grounding_vision_ms": round(ms_vis_grd_n1, 2),
        "grounding_vision_b8_img_s": round(8000.0 / t_b8_grd, 1),
        "interactive_vision_ms": round(ms_vis_int_n1, 2),
        "sam3_int_decoder_ms": round(ms_sam3_dec, 2),
        "grounding_head_4L_n1_ms": round(ms_head_n1, 2),
        "grounding_head_4L_n32_25hit_ms": round(ms_head_n32_25, 2),
        "batched_concepts_per_sec_32_25hit": round(32000.0 / ms_head_n32_25, 1),
    }
    print("=== 4. Speed Benchmark ===", json.dumps(speed_bench, indent=2))

    print("=== 5. Single-Head vs Fast Interactive Box Diagnostic (100 COCO Val Imgs) ===")
    geo_diag = eval_sam3_geometric_box_diag(student, sam3, proc, coco_val, data_dir, img_size=img_size, num_images=100, device=device)
    print("Geo Box Diag:", geo_diag)

    full_report = {
        "checkpoint": str(ckpt_path),
        "img_size": img_size,
        "mutated_frozen_tensors": meta.get("mutated_frozen_tensors", -1),
        "params": param_summary,
        "coco_vitdet_box": coco_ap,
        "coco_interactive": coco_inter,
        "hqseg": hq_res,
        "grounding_t50": grounding_res,
        "speed_l40s": speed_bench,
        "geo_box_diag_100": geo_diag,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(full_report, indent=2))
    print("Saved complete Unified v2 evaluation report to", out_p)


if __name__ == "__main__":
    main()
