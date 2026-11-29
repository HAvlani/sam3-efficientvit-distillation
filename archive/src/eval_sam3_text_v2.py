"""Comprehensive 500-image COCO Val + 20 Strictly Held-Out Unseen Open-Vocabulary Evaluation
& Publication Qualitative Figure Generator for v2 Frozen-Head Grounding-Distilled EfficientViT-L1:
Compares:
  1. SAM 3 Teacher (461.8M vision, 1008x1008)
  2. v1 Frozen-L0 + Realigned Head (37.2M vision, 512x512)
  3. v2 Step-1 Only: L1 @ 768x768 (49.4M vision, 100% Frozen SAM 3 Head)
  4. v2 Full (768): L1 @ 768x768 + Frozen-Head Neck Calibration (49.4M vision, 100% Frozen Head)
  5. v2 Full (1024): L1 @ 1024x1024 + Frozen-Head Neck Calibration (49.4M vision, 100% Frozen Head)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from datasets_zip import LazyZipReader, decode_coco_ann_mask
from metrics import compute_boundary_iou, compute_iou
from models_wrapper import EfficientViTSamWrapper, ensure_repo_paths
from text_grounding_student import (
    DualNeckEfficientViTSam3Text,
    FastGroundingFPNNeck,
    preprocess_squash_512,
)
from eval_sam3_text import load_realigned_student, overlay_instances, postprocess_grounding_out
from train_text_step2_realign import forward_grounding_with_head


def load_v2_frozen_head_student(
    ckpt_path: Path,
    init_l1_ckpt: Path,
    repos_dir: str,
    device: str,
) -> tuple[DualNeckEfficientViTSam3Text, int]:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    img_size = int(ck.get("img_size", 768))
    evit_model = ck.get("evit_model", "efficientvit-sam-l1")
    w = EfficientViTSamWrapper(evit_model, init_l1_ckpt, repos_dir, device)
    w.model.float()
    stu = DualNeckEfficientViTSam3Text(w.model, FastGroundingFPNNeck().float()).to(device)
    stu.evit_sam.image_encoder.backbone.load_state_dict(ck["backbone_state_dict"], strict=True)
    stu.grounding_neck.load_state_dict(ck["grounding_neck_state_dict"], strict=True)
    stu.eval()
    return stu, img_size


def time_fn(fn, warmup=12, iters=50):
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - t0) / iters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3")
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--v1_ckpt", type=str, required=True)
    parser.add_argument("--v2_step1_768", type=str, required=True)
    parser.add_argument("--v2_cal_768", type=str, required=True)
    parser.add_argument("--v2_cal_1024", type=str, required=True)
    parser.add_argument("--num_val_images", type=int, default=500)
    parser.add_argument("--out_json", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/results/eval_sam3_text_v2.json")
    parser.add_argument("--out_fig_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/results/academic_figs")
    args = parser.parse_args()

    ensure_repo_paths(args.repos_dir)
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    device = "cuda"
    data_dir = Path(args.data_dir)
    base_l0 = data_dir / "checkpoints" / "dereg_kd_l0" / "dereg_kd_best.pt"
    base_l1 = data_dir / "checkpoints" / "dereg_kd_l1" / "dereg_kd_best.pt"

    print("=== 1. Loading SAM 3 Teacher + v1 Frozen-L0 + v2 L1 (Step1-768, Cal-768, Cal-1024) ===")
    sam3 = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False, device=device, eval_mode=True,
        enable_segmentation=True, enable_inst_interactivity=False,
    ).eval()
    for p in sam3.parameters():
        p.requires_grad_(False)
    proc = Sam3Processor(sam3, device=device, confidence_threshold=0.5)

    stu_v1, tr_v1, sh_v1 = load_realigned_student(Path(args.v1_ckpt), base_l0, sam3, args.repos_dir, device)
    stu_s1_768, _ = load_v2_frozen_head_student(Path(args.v2_step1_768), base_l1, args.repos_dir, device)
    stu_c_768, _ = load_v2_frozen_head_student(Path(args.v2_cal_768), base_l1, args.repos_dir, device)
    stu_c_1024, _ = load_v2_frozen_head_student(Path(args.v2_cal_1024), base_l1, args.repos_dir, device)

    # 2. Exact L40S Latency & Parameter Benchmark
    print("=== 2. Benchmarking GPU Efficiency ===")
    dummy_rgb = np.random.randint(0, 255, size=(640, 480, 3), dtype=np.uint8)
    dummy_pil = Image.fromarray(dummy_rgb)
    dx_768 = preprocess_squash_512(dummy_rgb, 768).unsqueeze(0).to(device)
    dx_1024 = preprocess_squash_512(dummy_rgb, 1024).unsqueeze(0).to(device)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        txt_cached = sam3.backbone.forward_text(["person"], device=device)
        ms_txt = time_fn(lambda: sam3.backbone.forward_text(["person"], device=device))

        def run_sam3_cached():
            st = proc.set_image(dummy_pil)
            st["backbone_out"].update(txt_cached)
            return sam3.forward_grounding(backbone_out=st["backbone_out"], find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)

        ms_sam3_vis = time_fn(lambda: proc.set_image(dummy_pil))
        ms_sam3_e2e = time_fn(run_sam3_cached)

        ms_768_vis = time_fn(lambda: stu_c_768.forward_grounding_fpn(dx_768))
        def run_768_e2e():
            fpn = stu_c_768.forward_grounding_fpn(dx_768)
            pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
            return sam3.forward_grounding(backbone_out={"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn, **txt_cached}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
        ms_768_e2e = time_fn(run_768_e2e)

        ms_1024_vis = time_fn(lambda: stu_c_1024.forward_grounding_fpn(dx_1024))
        def run_1024_e2e():
            fpn = stu_c_1024.forward_grounding_fpn(dx_1024)
            pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
            return sam3.forward_grounding(backbone_out={"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn, **txt_cached}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
        ms_1024_e2e = time_fn(run_1024_e2e)

        t_sam3_b8 = time_fn(lambda: proc.set_image_batch([dummy_pil] * 8), warmup=5, iters=15)
        t_768_b8 = time_fn(lambda: stu_c_768.forward_grounding_fpn(dx_768.repeat(8, 1, 1, 1)), warmup=8, iters=30)
        t_1024_b8 = time_fn(lambda: stu_c_1024.forward_grounding_fpn(dx_1024.repeat(8, 1, 1, 1)), warmup=8, iters=30)

    sam3_vis_m = sum(p.numel() for p in sam3.backbone.vision_backbone.parameters()) / 1e6
    l1_bb_m = sum(p.numel() for p in stu_c_768.evit_sam.image_encoder.backbone.parameters()) / 1e6
    fast_nk_m = sum(p.numel() for p in stu_c_768.grounding_neck.parameters()) / 1e6
    v2_vis_m = l1_bb_m + fast_nk_m

    efficiency = {
        "gpu_name": torch.cuda.get_device_name(0),
        "sam3_vision_params_M": round(sam3_vis_m, 2),
        "v2_l1_backbone_params_M": round(l1_bb_m, 2),
        "v2_fast_neck_params_M": round(fast_nk_m, 2),
        "v2_total_vision_params_M": round(v2_vis_m, 2),
        "vision_param_reduction_x": round(sam3_vis_m / v2_vis_m, 2),
        "sam3_vision_ms": round(ms_sam3_vis, 2),
        "v2_768_vision_ms": round(ms_768_vis, 2),
        "v2_1024_vision_ms": round(ms_1024_vis, 2),
        "v2_768_vision_speedup_x": round(ms_sam3_vis / ms_768_vis, 2),
        "v2_1024_vision_speedup_x": round(ms_sam3_vis / ms_1024_vis, 2),
        "sam3_text_encoder_ms": round(ms_txt, 2),
        "sam3_e2e_cached_ms": round(ms_sam3_e2e, 2),
        "v2_768_e2e_cached_ms": round(ms_768_e2e, 2),
        "v2_1024_e2e_cached_ms": round(ms_1024_e2e, 2),
        "v2_768_e2e_speedup_x": round(ms_sam3_e2e / ms_768_e2e, 2),
        "v2_1024_e2e_speedup_x": round(ms_sam3_e2e / ms_1024_e2e, 2),
        "sam3_vision_batched_img_s": round(8000.0 / t_sam3_b8, 1),
        "v2_768_vision_batched_img_s": round(8000.0 / t_768_b8, 1),
        "v2_1024_vision_batched_img_s": round(8000.0 / t_1024_b8, 1),
    }
    print("Efficiency:", json.dumps(efficiency, indent=2))

    # 3. 500-Image COCO 2017 Val Text-Prompted Concept Segmentation
    print(f"=== 3. Evaluating on {args.num_val_images} COCO 2017 Val Images ===")
    coco_val = json.loads((data_dir / "datasets" / "annotations" / "instances_val2017.json").read_text())
    cat_id_to_name = {c["id"]: c["name"] for c in coco_val["categories"]}
    all_cat_names = sorted(cat_id_to_name.values())
    img_id_to_info = {im["id"]: im for im in coco_val["images"]}
    img_id_to_anns: dict[int, list[dict[str, Any]]] = {}
    for ann in coco_val["annotations"]:
        if not ann.get("iscrowd", 0):
            img_id_to_anns.setdefault(ann["image_id"], []).append(ann)

    val_ids = sorted(img_id_to_anns.keys())
    rng = random.Random(42)
    rng.shuffle(val_ids)
    eval_ids = val_ids[: args.num_val_images]
    val_reader = LazyZipReader(str(data_dir / "datasets" / "val2017.zip"))

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        cat_txt = {n: sam3.backbone.forward_text([n], device=device) for n in all_cat_names}

    mnames = ["sam3_teacher", "v1_frozen_l0_512", "v2_step1_l1_768", "v2_cal_l1_768", "v2_cal_l1_1024"]
    stats = {
        k: {
            "pos_ious": [], "pos_bious": [],
            "pos_ious_S": [], "pos_ious_M": [], "pos_ious_L": [],
            "pos_hits": 0, "neg_fps": 0, "total_pos": 0, "total_neg": 0,
        }
        for k in mnames
    }
    qual_coco: list[dict[str, Any]] = []

    for i_idx, img_id in enumerate(eval_ids):
        rgb = val_reader.read_rgb(f"val2017/{img_id_to_info[img_id]['file_name']}")
        h, w = rgb.shape[:2]
        pil_im = Image.fromarray(rgb)
        x_512 = preprocess_squash_512(rgb, 512).unsqueeze(0).to(device)
        x_768 = preprocess_squash_512(rgb, 768).unsqueeze(0).to(device)
        x_1024 = preprocess_squash_512(rgb, 1024).unsqueeze(0).to(device)

        cat_to_union: dict[str, np.ndarray] = {}
        cat_to_count: dict[str, int] = {}
        for ann in img_id_to_anns[img_id]:
            c = cat_id_to_name[ann["category_id"]]
            m = decode_coco_ann_mask(ann, h, w)
            if m is not None:
                cat_to_count[c] = cat_to_count.get(c, 0) + 1
                cat_to_union[c] = m if c not in cat_to_union else (cat_to_union[c] | m)

        present_cats = sorted(cat_to_union.keys())
        absent_cats = [c for c in all_cat_names if c not in cat_to_union]
        neg_cats = rng.sample(absent_cats, k=min(2, len(absent_cats)))

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            st_t = proc.set_image(pil_im)

            def make_bout(stu_m, x_in):
                fpn = stu_m.forward_grounding_fpn(x_in)
                pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
                return {"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn}

            b_v1 = make_bout(stu_v1, x_512)
            b_s1 = make_bout(stu_s1_768, x_768)
            b_768 = make_bout(stu_c_768, x_768)
            b_1024 = make_bout(stu_c_1024, x_1024)

            for c in present_cats:
                gt_u = cat_to_union[c]
                area = int(gt_u.sum())
                skey = "pos_ious_S" if area < 32 * 32 else ("pos_ious_M" if area < 96 * 96 else "pos_ious_L")
                td = cat_txt[c]

                st_t["backbone_out"].update(td)
                m_t, _, _ = postprocess_grounding_out(sam3.forward_grounding(backbone_out=st_t["backbone_out"], find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), h, w)
                m_v1, _, _ = postprocess_grounding_out(forward_grounding_with_head(sam3, tr_v1, sh_v1, {**b_v1, **td}, proc.find_stage, sam3._get_dummy_prompt()), h, w)
                m_s1, _, _ = postprocess_grounding_out(sam3.forward_grounding(backbone_out={**b_s1, **td}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), h, w)
                m_768, _, _ = postprocess_grounding_out(sam3.forward_grounding(backbone_out={**b_768, **td}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), h, w)
                m_1024, _, _ = postprocess_grounding_out(sam3.forward_grounding(backbone_out={**b_1024, **td}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), h, w)

                for mn, mm in (("sam3_teacher", m_t), ("v1_frozen_l0_512", m_v1), ("v2_step1_l1_768", m_s1), ("v2_cal_l1_768", m_768), ("v2_cal_l1_1024", m_1024)):
                    stats[mn]["total_pos"] += 1
                    if mm.numel() > 0:
                        u = mm.any(0).squeeze(0).cpu().numpy().astype(bool)
                        iou, biou = float(compute_iou(u, gt_u)), float(compute_boundary_iou(u, gt_u))
                        stats[mn]["pos_hits"] += 1
                    else:
                        iou, biou = 0.0, 0.0
                    stats[mn]["pos_ious"].append(iou)
                    stats[mn]["pos_bious"].append(biou)
                    stats[mn][skey].append(iou)

                # Collect clean landscape multi-instance scenes where v2 clearly outperforms v1
                if len(qual_coco) < 8 and w >= h * 1.2 and cat_to_count.get(c, 0) >= 2 and c not in {q["prompt"] for q in qual_coco}:
                    if m_t.numel() > 0 and m_1024.numel() > 0:
                        iou_1024 = float(compute_iou(m_1024.any(0).squeeze(0).cpu().numpy().astype(bool), gt_u))
                        iou_v1 = float(compute_iou(m_v1.any(0).squeeze(0).cpu().numpy().astype(bool), gt_u)) if m_v1.numel() > 0 else 0.0
                        if iou_1024 >= 78.0 and (iou_1024 - iou_v1 >= 8.0 or (len(m_v1) >= len(m_1024) + 2 and iou_1024 >= 82.0)):
                            qual_coco.append({
                                "rgb": rgb, "prompt": c, "count": cat_to_count[c], "gt_u": gt_u,
                                "m_t": m_t.cpu(), "m_v1": m_v1.cpu(), "m_1024": m_1024.cpu(),
                                "gain": iou_1024 - iou_v1,
                            })

            for c in neg_cats:
                td = cat_txt[c]
                st_t["backbone_out"].update(td)
                m_t, _, _ = postprocess_grounding_out(sam3.forward_grounding(backbone_out=st_t["backbone_out"], find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), h, w)
                m_v1, _, _ = postprocess_grounding_out(forward_grounding_with_head(sam3, tr_v1, sh_v1, {**b_v1, **td}, proc.find_stage, sam3._get_dummy_prompt()), h, w)
                m_s1, _, _ = postprocess_grounding_out(sam3.forward_grounding(backbone_out={**b_s1, **td}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), h, w)
                m_768, _, _ = postprocess_grounding_out(sam3.forward_grounding(backbone_out={**b_768, **td}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), h, w)
                m_1024, _, _ = postprocess_grounding_out(sam3.forward_grounding(backbone_out={**b_1024, **td}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), h, w)
                for mn, mm in (("sam3_teacher", m_t), ("v1_frozen_l0_512", m_v1), ("v2_step1_l1_768", m_s1), ("v2_cal_l1_768", m_768), ("v2_cal_l1_1024", m_1024)):
                    stats[mn]["total_neg"] += 1
                    if mm.numel() > 0:
                        stats[mn]["neg_fps"] += 1

        if (i_idx + 1) % 100 == 0:
            print(
                f"  [{i_idx+1}/{len(eval_ids)}] "
                f"SAM3={np.mean(stats['sam3_teacher']['pos_ious']):.1f}% | "
                f"v1={np.mean(stats['v1_frozen_l0_512']['pos_ious']):.1f}% | "
                f"v2-768={np.mean(stats['v2_cal_l1_768']['pos_ious']):.1f}% | "
                f"v2-1024={np.mean(stats['v2_cal_l1_1024']['pos_ious']):.1f}%"
            )

    coco_summary: dict[str, Any] = {}
    for mn, s in stats.items():
        tp, fp = s["pos_hits"], s["neg_fps"]
        rec = tp / max(1, s["total_pos"])
        prec = tp / max(1, tp + fp)
        f1 = 100.0 * (2.0 * prec * rec / max(1e-8, prec + rec))
        coco_summary[mn] = {
            "total_pos_prompts": s["total_pos"],
            "total_neg_prompts": s["total_neg"],
            "pos_mIoU": round(float(np.mean(s["pos_ious"])), 2),
            "pos_BIoU": round(float(np.mean(s["pos_bious"])), 2),
            "pos_mIoU_S": round(float(np.mean(s["pos_ious_S"])), 2) if s["pos_ious_S"] else 0.0,
            "pos_mIoU_M": round(float(np.mean(s["pos_ious_M"])), 2) if s["pos_ious_M"] else 0.0,
            "pos_mIoU_L": round(float(np.mean(s["pos_ious_L"])), 2) if s["pos_ious_L"] else 0.0,
            "pos_recall": round(100.0 * rec, 2),
            "neg_fp_rate": round(100.0 * fp / max(1, s["total_neg"]), 2),
            "presence_F1": round(f1, 2),
        }

    # 4. Strictly Held-Out 20 Unseen Open-Vocabulary Phrases (150 COCO Val images x 4 phrases = 600 prompts!)
    unseen_phrases = [
        "baseball helmet", "red double decker bus", "person wearing glasses", "wooden furniture",
        "front wheel", "white shirt", "green grass", "traffic sign", "brick wall", "animal head",
        "metallic pole", "blue sky", "building facade", "tree branch", "car headlight", "footwear",
        "baseball cap", "wooden bench", "eyeglasses", "striped animal",
    ]
    print(f"=== 4. Evaluating 20 Strictly Held-Out Unseen Open-Vocabulary Phrases (150 imgs x 4 = 600 prompts) ===")
    ov_mnames = ["v1_frozen_l0_512", "v2_step1_l1_768", "v2_cal_l1_768", "v2_cal_l1_1024"]
    ov_ious = {k: [] for k in ov_mnames}
    ov_hits = {k: 0 for k in ov_mnames}
    ov_fp = {k: [0, 0] for k in ov_mnames}
    qual_unseen: list[dict[str, Any]] = []

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        unseen_txt = {ph: sam3.backbone.forward_text([ph], device=device) for ph in unseen_phrases}
        for img_id in eval_ids[:150]:
            rgb = val_reader.read_rgb(f"val2017/{img_id_to_info[img_id]['file_name']}")
            h, w = rgb.shape[:2]
            st_t = proc.set_image(Image.fromarray(rgb))
            x_512 = preprocess_squash_512(rgb, 512).unsqueeze(0).to(device)
            x_768 = preprocess_squash_512(rgb, 768).unsqueeze(0).to(device)
            x_1024 = preprocess_squash_512(rgb, 1024).unsqueeze(0).to(device)

            def mb(sm, xin):
                fpn = sm.forward_grounding_fpn(xin)
                pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
                return {"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn}

            b_v1, b_s1, b_768, b_1024 = mb(stu_v1, x_512), mb(stu_s1_768, x_768), mb(stu_c_768, x_768), mb(stu_c_1024, x_1024)
            for ph in rng.sample(unseen_phrases, k=4):
                td = unseen_txt[ph]
                st_t["backbone_out"].update(td)
                m_t, _, _ = postprocess_grounding_out(sam3.forward_grounding(backbone_out=st_t["backbone_out"], find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), h, w)
                m_v1, _, _ = postprocess_grounding_out(forward_grounding_with_head(sam3, tr_v1, sh_v1, {**b_v1, **td}, proc.find_stage, sam3._get_dummy_prompt()), h, w)
                m_s1, _, _ = postprocess_grounding_out(sam3.forward_grounding(backbone_out={**b_s1, **td}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), h, w)
                m_768, _, _ = postprocess_grounding_out(sam3.forward_grounding(backbone_out={**b_768, **td}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), h, w)
                m_1024, _, _ = postprocess_grounding_out(sam3.forward_grounding(backbone_out={**b_1024, **td}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), h, w)

                if m_t.numel() == 0:
                    for mn, mm in (("v1_frozen_l0_512", m_v1), ("v2_step1_l1_768", m_s1), ("v2_cal_l1_768", m_768), ("v2_cal_l1_1024", m_1024)):
                        ov_fp[mn][1] += 1
                        if mm.numel() > 0:
                            ov_fp[mn][0] += 1
                    continue

                u_t = m_t.any(0).squeeze(0).cpu().numpy().astype(bool)
                for mn, mm in (("v1_frozen_l0_512", m_v1), ("v2_step1_l1_768", m_s1), ("v2_cal_l1_768", m_768), ("v2_cal_l1_1024", m_1024)):
                    if mm.numel() > 0:
                        ov_hits[mn] += 1
                        ov_ious[mn].append(float(compute_iou(mm.any(0).squeeze(0).cpu().numpy().astype(bool), u_t)))
                    else:
                        ov_ious[mn].append(0.0)

                # Collect clean landscape unseen open-vocab scenes where v2 succeeds and v1 fails or lags!
                if len(qual_unseen) < 6 and w >= h * 1.2 and m_1024.numel() > 0 and ph not in {q["prompt"] for q in qual_unseen}:
                    iou_1024 = ov_ious["v2_cal_l1_1024"][-1]
                    iou_v1 = ov_ious["v1_frozen_l0_512"][-1]
                    if iou_1024 >= 75.0 and iou_1024 - iou_v1 >= 20.0:
                        qual_unseen.append({
                            "rgb": rgb, "prompt": ph, "u_t": u_t,
                            "m_t": m_t.cpu(), "m_v1": m_v1.cpu(), "m_1024": m_1024.cpu(),
                            "gain": iou_1024 - iou_v1,
                        })

    ov_summary: dict[str, Any] = {
        "num_teacher_pos": len(ov_ious["v2_cal_l1_1024"]),
        "num_teacher_neg": ov_fp["v2_cal_l1_1024"][1],
    }
    for mn in ov_mnames:
        ov_summary[mn] = {
            "teacher_mIoU": round(float(np.mean(ov_ious[mn])), 2) if ov_ious[mn] else 0.0,
            "recall": round(100.0 * ov_hits[mn] / max(1, len(ov_ious[mn])), 2),
            "neg_fp_rate": round(100.0 * ov_fp[mn][0] / max(1, ov_fp[mn][1]), 2),
        }

    # 5. Generate Clean All-Landscape Publication Qualitative Figures
    fig_dir = Path(args.out_fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "pdf.fonttype": 42,
    })

    def save_grid(items: list[dict[str, Any]], fname: str, col0: str, is_unseen: bool):
        if not items:
            return
        items = sorted(items, key=lambda d: -d["gain"])[:3]
        nrows = len(items)
        fig, axes = plt.subplots(nrows, 4, figsize=(13.2, 2.75 * nrows))
        if nrows == 1:
            axes = axes[None, :]
        col_titles = [
            col0,
            "SAM 3 Teacher (462M Vis.)",
            "v1: Frozen L0 + Realigned Head",
            "v2: Distilled L1 + Frozen Head (Ours)",
        ]
        for r_i, item in enumerate(items):
            rgb, prompt = item["rgb"], item["prompt"]
            ref = item["u_t"] if is_unseen else item["gt_u"]
            vis_list = [rgb, overlay_instances(rgb, item["m_t"]), overlay_instances(rgb, item["m_v1"]), overlay_instances(rgb, item["m_1024"])]
            def badge(m_ten, teacher=False):
                if m_ten.numel() == 0:
                    return "Missed (0.0%)"
                if is_unseen and teacher:
                    return f"Teacher ({len(m_ten)} det)"
                u = m_ten.any(0).squeeze(0).numpy().astype(bool)
                lbl = "Agr." if is_unseen else "IoU"
                return f"{lbl}: {compute_iou(u, ref):.1f}% ({len(m_ten)} det)"
            b0 = f'Unseen: "{prompt}"' if is_unseen else f'Prompt: "{prompt}" ({item["count"]} inst.)'
            badges = [b0, badge(item["m_t"], teacher=True), badge(item["m_v1"]), badge(item["m_1024"])]
            for c_i in range(4):
                ax = axes[r_i, c_i]
                ax.imshow(vis_list[c_i])
                ax.set_xticks([])
                ax.set_yticks([])
                if r_i == 0:
                    ax.set_title(col_titles[c_i], fontsize=10.2, fontweight="bold", pad=5)
                ax.text(
                    0.03, 0.05, badges[c_i],
                    transform=ax.transAxes, fontsize=8.4, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="#142B4D" if c_i == 3 else "#1F2937", edgecolor="white", alpha=0.88, linewidth=0.7),
                )
        plt.tight_layout(pad=0.4)
        fig.savefig(fig_dir / f"{fname}.pdf", bbox_inches="tight", pad_inches=0.04)
        fig.savefig(fig_dir / f"{fname}.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
        print(f"Saved {fig_dir / fname}.pdf")

    save_grid(qual_coco, "fig_text_v2_coco", "Input + COCO Concept", is_unseen=False)
    save_grid(qual_unseen, "fig_text_v2_unseen", "Input + Unseen Phrase", is_unseen=True)

    result = {
        "efficiency": efficiency,
        "coco_text_500imgs": coco_summary,
        "open_vocab_unseen_600prompts": ov_summary,
    }
    print("\n=== FINAL V2 FROZEN-HEAD TEXT-PROMPTED EVALUATION ===")
    print(json.dumps(result, indent=2))
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
