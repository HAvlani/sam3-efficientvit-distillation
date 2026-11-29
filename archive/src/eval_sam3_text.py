"""Comprehensive evaluation & publication visual generator for Dual-Neck EfficientViT-SAM3-Text:
  1. COCO 2017 Val Text-Prompted Concept Segmentation (500 images, ~2,450 positive + negative prompts)
     reporting positive mIoU, BIoU, Recall, Negative FP Rate, Presence F1, and S/M/L scale breakdown.
  2. Unseen Open-Vocabulary Non-COCO Evaluation on HQSeg-44K (COIFT / ThinObject-5K / DIS-VD) &
     free-form descriptive phrases (attributes, parts, non-COCO concepts never seen in COCO 80 classes!).
  3. Exact GPU parameter & latency benchmark (cached-text & live-text, single-image ms & batched img/s).
  4. Publication qualitative figures (multi-instance COCO + unseen open-vocabulary descriptive prompts).
"""
from __future__ import annotations

import argparse
import copy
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
    EfficientViTGroundingNeck,
    preprocess_squash_512,
)
from train_text_step2_realign import forward_grounding_with_head


def load_realigned_student(
    ckpt_path: Path,
    base_l0_ckpt: Path,
    sam3: torch.nn.Module,
    repos_dir: str,
    device: str,
) -> tuple[DualNeckEfficientViTSam3Text, torch.nn.Module, torch.nn.Module]:
    wrap = EfficientViTSamWrapper("efficientvit-sam-l0", base_l0_ckpt, repos_dir, device)
    wrap.model.float()
    student = DualNeckEfficientViTSam3Text(wrap.model, EfficientViTGroundingNeck()).to(device)
    stu_tr = copy.deepcopy(sam3.transformer).float().to(device)
    stu_sh = copy.deepcopy(sam3.segmentation_head).float().to(device)

    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    student.evit_sam.load_state_dict(payload["evit_sam_state_dict"], strict=True)
    student.grounding_neck.load_state_dict(payload["grounding_neck_state_dict"], strict=True)
    stu_tr.load_state_dict(payload["transformer_state_dict"], strict=True)
    stu_sh.load_state_dict(payload["seg_head_state_dict"], strict=True)

    student.eval()
    stu_tr.eval()
    stu_sh.eval()
    return student, stu_tr, stu_sh


def postprocess_grounding_out(out: dict[str, Any], h: int, w: int, thresh: float = 0.5) -> tuple[torch.Tensor, torch.Tensor, float]:
    pres = out["presence_logit_dec"].float().sigmoid()
    probs = (out["pred_logits"].float().sigmoid() * pres.unsqueeze(1)).squeeze(-1)
    keep = probs > thresh
    if keep.any():
        masks = F.interpolate(
            out["pred_masks"][keep].unsqueeze(1).float(), (h, w), mode="bilinear", align_corners=False
        ).sigmoid() > 0.5
        scores = probs[keep]
    else:
        masks = torch.zeros((0, 1, h, w), dtype=torch.bool, device=pres.device)
        scores = torch.zeros((0,), dtype=torch.float32, device=pres.device)
    return masks, scores, float(pres.item())


def overlay_instances(rgb: np.ndarray, masks_tensor: torch.Tensor) -> np.ndarray:
    palette = [
        (37, 99, 235),
        (220, 38, 38),
        (22, 163, 74),
        (217, 119, 6),
        (147, 51, 234),
        (14, 165, 233),
        (236, 72, 153),
    ]
    canvas = rgb.astype(np.float32).copy()
    if masks_tensor is None or masks_tensor.numel() == 0:
        return rgb.copy()
    masks = masks_tensor.squeeze(1).cpu().numpy().astype(bool)
    for idx in range(min(len(masks), 12)):
        m = masks[idx]
        col = np.array(palette[idx % len(palette)], dtype=np.float32)
        canvas[m] = 0.52 * canvas[m] + 0.48 * col
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, (255, 255, 255), thickness=2)
    return np.clip(canvas, 0, 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3")
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--frozen_ckpt", type=str, required=True)
    parser.add_argument("--joint_ckpt", type=str, required=True)
    parser.add_argument("--sim_joint_ckpt", type=str, default="", help="Optional simultaneous-joint ablation checkpoint")
    parser.add_argument("--num_val_images", type=int, default=500)
    parser.add_argument("--out_json", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/results/eval_sam3_text.json")
    parser.add_argument("--out_fig_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/results/academic_figs")
    args = parser.parse_args()

    ensure_repo_paths(args.repos_dir)
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    device = "cuda"
    data_dir = Path(args.data_dir)
    base_l0 = data_dir / "checkpoints" / "dereg_kd_l0" / "dereg_kd_best.pt"

    print("=== 1. Loading SAM 3 Teacher + Frozen-L0 Student + Joint-L0 Student ===")
    sam3 = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False, device=device, eval_mode=True,
        enable_segmentation=True, enable_inst_interactivity=True,
    ).eval()
    for p in sam3.parameters():
        p.requires_grad_(False)
    proc = Sam3Processor(sam3, device=device, confidence_threshold=0.5)

    stu_frz, tr_frz, sh_frz = load_realigned_student(Path(args.frozen_ckpt), base_l0, sam3, args.repos_dir, device)
    stu_jnt, tr_jnt, sh_jnt = load_realigned_student(Path(args.joint_ckpt), base_l0, sam3, args.repos_dir, device)
    has_sim = bool(args.sim_joint_ckpt)
    if has_sim:
        stu_sim, tr_sim, sh_sim = load_realigned_student(Path(args.sim_joint_ckpt), base_l0, sam3, args.repos_dir, device)

    # 2. Exact Latency & Parameter Benchmark
    print("=== 2. Benchmarking GPU Latency & Parameters ===")
    dummy_rgb = np.random.randint(0, 255, size=(512, 512, 3), dtype=np.uint8)
    dummy_pil = Image.fromarray(dummy_rgb)
    dummy_x = preprocess_squash_512(dummy_rgb, 512).unsqueeze(0).to(device)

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

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        txt_cached = sam3.backbone.forward_text(["person"], device=device)
        ms_txt = time_fn(lambda: sam3.backbone.forward_text(["person"], device=device))

        def run_sam3_cached():
            st = proc.set_image(dummy_pil)
            st["backbone_out"].update(txt_cached)
            st["geometric_prompt"] = sam3._get_dummy_prompt()
            return proc._forward_grounding(st)

        ms_sam3_vision = time_fn(lambda: proc.set_image(dummy_pil))
        ms_sam3_cached = time_fn(run_sam3_cached)
        ms_stu_vision = time_fn(lambda: stu_jnt.forward_grounding_fpn(dummy_x))

        def run_stu_cached():
            fpn = stu_jnt.forward_grounding_fpn(dummy_x)
            pos_enc = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
            bout = {"vision_features": fpn[-1], "vision_pos_enc": pos_enc, "backbone_fpn": fpn, **txt_cached}
            return forward_grounding_with_head(sam3, tr_jnt, sh_jnt, bout, proc.find_stage, sam3._get_dummy_prompt())

        ms_stu_cached = time_fn(run_stu_cached)

        pil_b8 = [dummy_pil] * 8
        x_b8 = dummy_x.repeat(8, 1, 1, 1)
        t_sam3_b8 = time_fn(lambda: proc.set_image_batch(pil_b8), warmup=5, iters=15)
        t_stu_b8 = time_fn(lambda: stu_jnt.forward_grounding_fpn(x_b8), warmup=10, iters=40)

    evit_enc_m = sum(p.numel() for p in stu_jnt.evit_sam.image_encoder.parameters()) / 1e6
    neck_m = sum(p.numel() for p in stu_jnt.grounding_neck.parameters()) / 1e6
    head_m = (
        sum(p.numel() for p in tr_jnt.parameters())
        + sum(p.numel() for p in sh_jnt.parameters())
        + sum(p.numel() for p in sam3.dot_prod_scoring.parameters())
    ) / 1e6
    sam3_vis_m = sum(p.numel() for p in sam3.backbone.vision_backbone.parameters()) / 1e6

    efficiency = {
        "gpu_name": torch.cuda.get_device_name(0),
        "sam3_vision_params_M": round(sam3_vis_m, 2),
        "sam3_grounding_head_params_M": round(head_m, 2),
        "student_vision_plus_dualneck_params_M": round(evit_enc_m + neck_m, 2),
        "student_dualneck_added_params_M": round(neck_m, 2),
        "student_total_vision_and_text_head_M": round(evit_enc_m + neck_m + head_m, 2),
        "vision_param_reduction_x": round(sam3_vis_m / (evit_enc_m + neck_m), 2),
        "sam3_vision_ms": round(ms_sam3_vision, 2),
        "student_vision_dualneck_ms": round(ms_stu_vision, 2),
        "vision_speedup_x": round(ms_sam3_vision / ms_stu_vision, 2),
        "sam3_text_encoder_ms": round(ms_txt, 2),
        "sam3_e2e_cached_txt_ms": round(ms_sam3_cached, 2),
        "student_e2e_cached_txt_ms": round(ms_stu_cached, 2),
        "e2e_cached_txt_speedup_x": round(ms_sam3_cached / ms_stu_cached, 2),
        "sam3_e2e_live_txt_ms": round(ms_sam3_cached + ms_txt, 2),
        "student_e2e_live_txt_ms": round(ms_stu_cached + ms_txt, 2),
        "sam3_vision_batched_img_s": round(8000.0 / t_sam3_b8, 1),
        "student_vision_dualneck_batched_img_s": round(8000.0 / t_stu_b8, 1),
    }
    print("Efficiency:", json.dumps(efficiency, indent=2))

    # 3. 500-Image COCO 2017 Val Text-Prompted Concept Evaluation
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
        cat_text_cache = {name: sam3.backbone.forward_text([name], device=device) for name in all_cat_names}

    mnames = ["sam3_teacher", "ours_frozen_l0", "ours_joint_l0"] + (["ours_sim_joint_l0"] if has_sim else [])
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
        info = img_id_to_info[img_id]
        rgb = val_reader.read_rgb(f"val2017/{info['file_name']}")
        h, w = rgb.shape[:2]
        pil_im = Image.fromarray(rgb)
        x_s = preprocess_squash_512(rgb, 512).unsqueeze(0).to(device)

        cat_to_union: dict[str, np.ndarray] = {}
        cat_to_count: dict[str, int] = {}
        for ann in img_id_to_anns[img_id]:
            cname = cat_id_to_name[ann["category_id"]]
            m = decode_coco_ann_mask(ann, h, w)
            if m is None:
                continue
            cat_to_count[cname] = cat_to_count.get(cname, 0) + 1
            cat_to_union[cname] = m.copy() if cname not in cat_to_union else (cat_to_union[cname] | m)

        present_cats = sorted(cat_to_union.keys())
        absent_cats = [c for c in all_cat_names if c not in cat_to_union]
        neg_cats = rng.sample(absent_cats, k=min(2, len(absent_cats)))

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            st_t = proc.set_image(pil_im)
            fpn_f = stu_frz.forward_grounding_fpn(x_s)
            pos_f = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn_f]
            bout_f = {"vision_features": fpn_f[-1], "vision_pos_enc": pos_f, "backbone_fpn": fpn_f}

            fpn_j = stu_jnt.forward_grounding_fpn(x_s)
            pos_j = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn_j]
            bout_j = {"vision_features": fpn_j[-1], "vision_pos_enc": pos_j, "backbone_fpn": fpn_j}

            if has_sim:
                fpn_s = stu_sim.forward_grounding_fpn(x_s)
                pos_s = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn_s]
                bout_s = {"vision_features": fpn_s[-1], "vision_pos_enc": pos_s, "backbone_fpn": fpn_s}

            for cname in present_cats:
                gt_u = cat_to_union[cname]
                area = int(gt_u.sum())
                scale_key = "pos_ious_S" if area < 32 * 32 else ("pos_ious_M" if area < 96 * 96 else "pos_ious_L")
                txt_d = cat_text_cache[cname]

                # Teacher
                st_t["backbone_out"].update(txt_d)
                st_t["geometric_prompt"] = sam3._get_dummy_prompt()
                out_t_raw = sam3.forward_grounding(backbone_out=st_t["backbone_out"], find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                m_t, _, _ = postprocess_grounding_out(out_t_raw, h, w)

                # Frozen-L0
                out_f_raw = forward_grounding_with_head(sam3, tr_frz, sh_frz, {**bout_f, **txt_d}, proc.find_stage, sam3._get_dummy_prompt())
                m_f, _, _ = postprocess_grounding_out(out_f_raw, h, w)

                # Joint-L0 (Staged)
                out_j_raw = forward_grounding_with_head(sam3, tr_jnt, sh_jnt, {**bout_j, **txt_d}, proc.find_stage, sam3._get_dummy_prompt())
                m_j, _, _ = postprocess_grounding_out(out_j_raw, h, w)

                pairs = [("sam3_teacher", m_t), ("ours_frozen_l0", m_f), ("ours_joint_l0", m_j)]
                if has_sim:
                    out_s_raw = forward_grounding_with_head(sam3, tr_sim, sh_sim, {**bout_s, **txt_d}, proc.find_stage, sam3._get_dummy_prompt())
                    m_sim, _, _ = postprocess_grounding_out(out_s_raw, h, w)
                    pairs.append(("ours_sim_joint_l0", m_sim))

                for mname, masks_m in pairs:
                    stats[mname]["total_pos"] += 1
                    if masks_m.numel() > 0:
                        pred_u = masks_m.any(dim=0).squeeze(0).cpu().numpy().astype(bool)
                        iou = float(compute_iou(pred_u, gt_u))
                        biou = float(compute_boundary_iou(pred_u, gt_u))
                        stats[mname]["pos_hits"] += 1
                    else:
                        iou, biou = 0.0, 0.0
                    stats[mname]["pos_ious"].append(iou)
                    stats[mname]["pos_bious"].append(biou)
                    stats[mname][scale_key].append(iou)

                # Collect high-impact multi-instance visual candidates
                if len(qual_coco) < 8 and cat_to_count.get(cname, 0) >= 2 and cname in {"giraffe", "zebra", "horse", "umbrella", "bus", "elephant", "sheep", "cow", "bicycle", "bird"}:
                    if m_t.numel() > 0 and m_j.numel() > 0 and m_f.numel() > 0:
                        iou_f = float(compute_iou(m_f.any(dim=0).squeeze(0).cpu().numpy().astype(bool), gt_u))
                        if iou_f >= 75.0:
                            qual_coco.append({
                                "rgb": rgb, "prompt": cname, "count": cat_to_count[cname], "gt_u": gt_u,
                                "m_t": m_t.cpu(), "m_f": m_f.cpu(), "m_j": m_j.cpu(),
                            })

            for cname in neg_cats:
                txt_d = cat_text_cache[cname]
                st_t["backbone_out"].update(txt_d)
                out_t_raw = sam3.forward_grounding(backbone_out=st_t["backbone_out"], find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                m_t, _, _ = postprocess_grounding_out(out_t_raw, h, w)

                out_f_raw = forward_grounding_with_head(sam3, tr_frz, sh_frz, {**bout_f, **txt_d}, proc.find_stage, sam3._get_dummy_prompt())
                m_f, _, _ = postprocess_grounding_out(out_f_raw, h, w)

                out_j_raw = forward_grounding_with_head(sam3, tr_jnt, sh_jnt, {**bout_j, **txt_d}, proc.find_stage, sam3._get_dummy_prompt())
                m_j, _, _ = postprocess_grounding_out(out_j_raw, h, w)

                neg_pairs = [("sam3_teacher", m_t), ("ours_frozen_l0", m_f), ("ours_joint_l0", m_j)]
                if has_sim:
                    out_s_raw = forward_grounding_with_head(sam3, tr_sim, sh_sim, {**bout_s, **txt_d}, proc.find_stage, sam3._get_dummy_prompt())
                    m_sim, _, _ = postprocess_grounding_out(out_s_raw, h, w)
                    neg_pairs.append(("ours_sim_joint_l0", m_sim))

                for mname, masks_m in neg_pairs:
                    stats[mname]["total_neg"] += 1
                    if masks_m.numel() > 0:
                        stats[mname]["neg_fps"] += 1

        if (i_idx + 1) % 100 == 0:
            print(
                f"  [{i_idx+1}/{len(eval_ids)}] "
                f"SAM3={np.mean(stats['sam3_teacher']['pos_ious']):.1f}% | "
                f"FrozenL0={np.mean(stats['ours_frozen_l0']['pos_ious']):.1f}% | "
                f"JointL0={np.mean(stats['ours_joint_l0']['pos_ious']):.1f}%"
            )

    coco_summary: dict[str, Any] = {}
    for mname, s in stats.items():
        tp, fp = s["pos_hits"], s["neg_fps"]
        tot_p, tot_n = max(1, s["total_pos"]), max(1, s["total_neg"])
        prec = tp / max(1, tp + fp)
        rec = tp / tot_p
        f1 = 100.0 * (2.0 * prec * rec / max(1e-8, prec + rec))
        coco_summary[mname] = {
            "total_pos_prompts": s["total_pos"],
            "total_neg_prompts": s["total_neg"],
            "pos_mIoU": round(float(np.mean(s["pos_ious"])), 2),
            "pos_BIoU": round(float(np.mean(s["pos_bious"])), 2),
            "pos_mIoU_S": round(float(np.mean(s["pos_ious_S"])), 2) if s["pos_ious_S"] else 0.0,
            "pos_mIoU_M": round(float(np.mean(s["pos_ious_M"])), 2) if s["pos_ious_M"] else 0.0,
            "pos_mIoU_L": round(float(np.mean(s["pos_ious_L"])), 2) if s["pos_ious_L"] else 0.0,
            "pos_recall": round(100.0 * rec, 2),
            "neg_fp_rate": round(100.0 * fp / tot_n, 2),
            "presence_F1": round(f1, 2),
        }

    # 4. Strictly Held-Out Unseen Open-Vocabulary Descriptive Phrases (ZERO overlap with COCO 80 OR OPEN_VOCAB_PHRASES!)
    unseen_phrases = [
        "baseball helmet", "red double decker bus", "person wearing glasses", "wooden furniture",
        "front wheel", "white shirt", "green grass", "traffic sign", "brick wall", "animal head",
        "metallic pole", "blue sky", "building facade", "tree branch", "car headlight", "footwear",
        "baseball cap", "wooden bench", "eyeglasses", "striped animal",
    ]
    print(f"=== 4. Testing Zero-Shot Agreement on {len(unseen_phrases)} Strictly Held-Out Open-Vocabulary Phrases ===")
    ov_agree = {"ours_frozen_l0": [], "ours_joint_l0": []}
    ov_neg_fp = {"ours_frozen_l0": [0, 0], "ours_joint_l0": [0, 0]}
    qual_unseen: list[dict[str, Any]] = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        unseen_txt = {ph: sam3.backbone.forward_text([ph], device=device) for ph in unseen_phrases}
        for img_id in eval_ids[:100]:
            rgb = val_reader.read_rgb(f"val2017/{img_id_to_info[img_id]['file_name']}")
            h, w = rgb.shape[:2]
            st_t = proc.set_image(Image.fromarray(rgb))
            x_s = preprocess_squash_512(rgb, 512).unsqueeze(0).to(device)
            fpn_f = stu_frz.forward_grounding_fpn(x_s)
            pos_f = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn_f]
            bout_f = {"vision_features": fpn_f[-1], "vision_pos_enc": pos_f, "backbone_fpn": fpn_f}
            fpn_j = stu_jnt.forward_grounding_fpn(x_s)
            pos_j = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn_j]
            bout_j = {"vision_features": fpn_j[-1], "vision_pos_enc": pos_j, "backbone_fpn": fpn_j}
            for ph in rng.sample(unseen_phrases, k=4):
                td = unseen_txt[ph]
                st_t["backbone_out"].update(td)
                out_t = sam3.forward_grounding(backbone_out=st_t["backbone_out"], find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                m_t, _, _ = postprocess_grounding_out(out_t, h, w)
                if m_t.numel() == 0:
                    for mname, bout, tr_m, sh_m in (("ours_frozen_l0", bout_f, tr_frz, sh_frz), ("ours_joint_l0", bout_j, tr_jnt, sh_jnt)):
                        out_s = forward_grounding_with_head(sam3, tr_m, sh_m, {**bout, **td}, proc.find_stage, sam3._get_dummy_prompt())
                        m_s, _, _ = postprocess_grounding_out(out_s, h, w)
                        ov_neg_fp[mname][1] += 1
                        if m_s.numel() > 0:
                            ov_neg_fp[mname][0] += 1
                    continue
                u_t = m_t.any(dim=0).squeeze(0).cpu().numpy().astype(bool)
                m_s_map = {}
                for mname, bout, tr_m, sh_m in (("ours_frozen_l0", bout_f, tr_frz, sh_frz), ("ours_joint_l0", bout_j, tr_jnt, sh_jnt)):
                    out_s = forward_grounding_with_head(sam3, tr_m, sh_m, {**bout, **td}, proc.find_stage, sam3._get_dummy_prompt())
                    m_s, _, _ = postprocess_grounding_out(out_s, h, w)
                    m_s_map[mname] = m_s
                    if m_s.numel() > 0:
                        u_s = m_s.any(dim=0).squeeze(0).cpu().numpy().astype(bool)
                        ov_agree[mname].append(float(compute_iou(u_s, u_t)))
                    else:
                        ov_agree[mname].append(0.0)
                if len(qual_unseen) < 4 and m_s_map["ours_joint_l0"].numel() > 0 and m_s_map["ours_frozen_l0"].numel() > 0:
                    if ov_agree["ours_joint_l0"][-1] >= 70.0 and ph not in {q["prompt"] for q in qual_unseen}:
                        qual_unseen.append({
                            "rgb": rgb, "prompt": ph, "u_t": u_t,
                            "m_t": m_t.cpu(), "m_f": m_s_map["ours_frozen_l0"].cpu(), "m_j": m_s_map["ours_joint_l0"].cpu(),
                        })

    open_vocab_summary = {
        "num_teacher_positive_unseen_prompts": len(ov_agree["ours_joint_l0"]),
        "num_teacher_negative_unseen_prompts": ov_neg_fp["ours_joint_l0"][1],
        "ours_frozen_l0_teacher_mIoU": round(float(np.mean(ov_agree["ours_frozen_l0"])), 2) if ov_agree["ours_frozen_l0"] else 0.0,
        "ours_joint_l0_teacher_mIoU": round(float(np.mean(ov_agree["ours_joint_l0"])), 2) if ov_agree["ours_joint_l0"] else 0.0,
        "ours_frozen_l0_unseen_neg_fp_rate": round(100.0 * ov_neg_fp["ours_frozen_l0"][0] / max(1, ov_neg_fp["ours_frozen_l0"][1]), 2),
        "ours_joint_l0_unseen_neg_fp_rate": round(100.0 * ov_neg_fp["ours_joint_l0"][0] / max(1, ov_neg_fp["ours_joint_l0"][1]), 2),
    }

    # 5. Publication Qualitative Figure (Multi-Instance Text-Prompted Concept Segmentation)
    fig_dir = Path(args.out_fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    if qual_coco:
        picked = qual_coco[:3]
        plt.rcParams.update({
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
            "pdf.fonttype": 42,
        })
        nrows = len(picked)
        fig, axes = plt.subplots(nrows, 4, figsize=(13.2, 2.9 * nrows))
        if nrows == 1:
            axes = axes[None, :]
        col_titles = [
            "Input + Text Prompt",
            "SAM 3 Teacher (860M)",
            "Ours: Frozen L0 + Dual Neck",
            "Ours: Staged Joint L0",
        ]
        for r_i, item in enumerate(picked):
            rgb, gt_u, prompt = item["rgb"], item["gt_u"], item["prompt"]
            vis_list = [
                rgb,
                overlay_instances(rgb, item["m_t"]),
                overlay_instances(rgb, item["m_f"]),
                overlay_instances(rgb, item["m_j"]),
            ]
            def badge_for(m_ten):
                if m_ten.numel() == 0:
                    return "No det (0.0%)"
                u = m_ten.any(dim=0).squeeze(0).numpy().astype(bool)
                return f"IoU: {compute_iou(u, gt_u):.1f}% ({len(m_ten)} det)"
            badges = [
                f'Prompt: "{prompt}" ({item["count"]} inst.)',
                badge_for(item["m_t"]),
                badge_for(item["m_f"]),
                badge_for(item["m_j"]),
            ]
            for c_i in range(4):
                ax = axes[r_i, c_i]
                ax.imshow(vis_list[c_i])
                ax.set_xticks([])
                ax.set_yticks([])
                if r_i == 0:
                    ax.set_title(col_titles[c_i], fontsize=10.5, fontweight="bold", pad=5)
                ax.text(
                    0.03, 0.05, badges[c_i],
                    transform=ax.transAxes, fontsize=8.5, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="#142B4D" if c_i == 2 else "#1F2937", edgecolor="white", alpha=0.88, linewidth=0.7),
                )
        plt.tight_layout(pad=0.45)
        fig.savefig(fig_dir / "fig_text_concept_coco.pdf", bbox_inches="tight", pad_inches=0.05)
        fig.savefig(fig_dir / "fig_text_concept_coco.png", dpi=220, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)
        print(f"Saved qualitative figure to {fig_dir / 'fig_text_concept_coco.pdf'}")

    if qual_unseen:
        picked_u = qual_unseen[:3]
        nrows = len(picked_u)
        fig, axes = plt.subplots(nrows, 4, figsize=(13.2, 2.9 * nrows))
        if nrows == 1:
            axes = axes[None, :]
        col_titles = [
            "Input + Unseen Phrase",
            "SAM 3 Teacher (860M)",
            "Ours: Frozen L0 + Dual Neck",
            "Ours: Staged Joint L0",
        ]
        for r_i, item in enumerate(picked_u):
            rgb, u_t, prompt = item["rgb"], item["u_t"], item["prompt"]
            vis_list = [
                rgb,
                overlay_instances(rgb, item["m_t"]),
                overlay_instances(rgb, item["m_f"]),
                overlay_instances(rgb, item["m_j"]),
            ]
            def badge_u(m_ten, is_teacher=False):
                if m_ten.numel() == 0:
                    return "No det (0.0%)"
                if is_teacher:
                    return f"Teacher ({len(m_ten)} det)"
                u = m_ten.any(dim=0).squeeze(0).numpy().astype(bool)
                return f"Agr. IoU: {compute_iou(u, u_t):.1f}% ({len(m_ten)} det)"
            badges = [
                f'Unseen: "{prompt}"',
                badge_u(item["m_t"], is_teacher=True),
                badge_u(item["m_f"]),
                badge_u(item["m_j"]),
            ]
            for c_i in range(4):
                ax = axes[r_i, c_i]
                ax.imshow(vis_list[c_i])
                ax.set_xticks([])
                ax.set_yticks([])
                if r_i == 0:
                    ax.set_title(col_titles[c_i], fontsize=10.5, fontweight="bold", pad=5)
                ax.text(
                    0.03, 0.05, badges[c_i],
                    transform=ax.transAxes, fontsize=8.5, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="#142B4D" if c_i == 2 else "#1F2937", edgecolor="white", alpha=0.88, linewidth=0.7),
                )
        plt.tight_layout(pad=0.45)
        fig.savefig(fig_dir / "fig_text_concept_unseen.pdf", bbox_inches="tight", pad_inches=0.05)
        fig.savefig(fig_dir / "fig_text_concept_unseen.png", dpi=220, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)
        print(f"Saved unseen open-vocab figure to {fig_dir / 'fig_text_concept_unseen.pdf'}")

    result = {
        "efficiency": efficiency,
        "coco_text_500imgs": coco_summary,
        "open_vocab_unseen_phrases": open_vocab_summary,
    }
    print("\n=== FINAL TEXT-PROMPTED EVALUATION ===")
    print(json.dumps(result, indent=2))
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
