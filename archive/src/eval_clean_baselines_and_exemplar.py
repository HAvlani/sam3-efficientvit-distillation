"""Clean Apples-to-Apples Baseline Stateful Click Evaluation + Zero-Shot Visual-Exemplar Discovery:
1. Fair Stateful `mask_input` 1->2->3 Click Protocol Across ALL Baselines & Teachers:
     - `SAM 3 Teacher` (`860.1M`, `1008^2`)
     - `SAM-ViT-H` (`641.1M`, `1024^2`)
     - `EfficientViT-SAM-L1` (`47.7M`, SAM 1 `512^2`)
     - `Unchanged EfficientViT-SAM-L1 + SAM 3 KD` (`full_kd_l1`, `47.7M`, `512^2` — original proposal test)
   Evaluated identically on COCO 2017 Val (1,000 images / 7,117 instances) and HQSeg-44K
   (`COIFT`, `ThinObject5K-TE`, `DIS-VD` -> `HQSeg_MacroAvg`).
2. Zero-Shot Multi-Instance Visual-Exemplar Concept Segmentation (`geometry_encoder` + Intact `6E/6D`):
   Prompts with 1 GT bounding box of a single seed instance (`["visual"]` + normalized `cxcywh`,
   matching `Sam3Processor.add_geometric_prompt`) on 500 COCO 2017 Val images, measuring:
     - Full-Category Union mIoU & Recall (across all categories and strictly `count >= 2` multi-instance categories)
     - Non-Seed Instance Discovery mIoU (`gt_union & ~gt_seed` on `count >= 2` scenes — pure concept discovery
       where any single-object box segmenter scores `0.0%`!)
     - Teacher Agreement mIoU (student exemplar masks vs. SAM 3 teacher exemplar masks)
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
from tqdm import tqdm
import torch
import torch.nn.functional as F

from datasets_zip import COCOZipValDataset, HQSegZipDataset, LazyZipReader, decode_coco_ann_mask, index_hqseg_zip_splits
from eval_sam1_vith import SAM1ViTHWrapper
from metrics import InteractiveClicker, compute_boundary_iou, compute_iou
from models_wrapper import EfficientViTSamWrapper, SAM3TeacherWrapper, ensure_repo_paths
from predictor import StandaloneCompactTextEncoder
from train_text_encoder import postprocess_grounding_out
from unified_student import (
    DEFAULT_DATA_DIR,
    DEFAULT_REPOS_DIR,
    build_unified_student_from_ckpt,
    preprocess_image,
    reset_leaked_cuda_autocast,
)


def _predict_step_evit(wrapper: EfficientViTSamWrapper, coords: np.ndarray, labels: np.ndarray, k: int, prev_lr: np.ndarray | None):
    masks, ious, lr = wrapper.predictor.predict(
        point_coords=np.asarray(coords, dtype=np.float32),
        point_labels=np.asarray(labels, dtype=np.int32),
        box=None,
        mask_input=(prev_lr if k > 1 else None),
        multimask_output=(k == 1),
    )
    best = int(np.argmax(ious))
    return masks[best].astype(bool), lr[best : best + 1]


def _predict_step_vith(wrapper: SAM1ViTHWrapper, coords: np.ndarray, labels: np.ndarray, k: int, prev_lr: np.ndarray | None):
    with torch.autocast("cuda", enabled=False):
        masks, ious, lr = wrapper.predictor.predict(
            point_coords=np.asarray(coords, dtype=np.float32),
            point_labels=np.asarray(labels, dtype=np.int32),
            box=None,
            mask_input=(prev_lr if k > 1 else None),
            multimask_output=(k == 1),
        )
    best = int(np.argmax(ious))
    return masks[best].astype(bool), lr[best : best + 1]


def _predict_step_sam3(wrapper: SAM3TeacherWrapper, coords: np.ndarray, labels: np.ndarray, k: int, prev_lr: np.ndarray | None):
    masks, ious, lr = wrapper.inst.predict(
        point_coords=np.asarray(coords, dtype=np.float32),
        point_labels=np.asarray(labels, dtype=np.int32),
        box=None,
        mask_input=(prev_lr if k > 1 else None),
        multimask_output=(k == 1),
        return_logits=False,
        normalize_coords=True,
    )
    best = int(np.argmax(ious))
    return (masks[best] > 0).astype(bool), np.clip(lr[best : best + 1].astype(np.float32), -32.0, 32.0)


@torch.no_grad()
def run_stateful_clicks_for_model(
    tag: str,
    set_image_fn,
    step_fn,
    coco_ds: COCOZipValDataset,
    hq_splits: dict[str, list[tuple[str, str, str]]],
    amp_dtype: torch.dtype | None = torch.float16,
    max_coco_images: int = 1000,
) -> dict[str, Any]:
    c1, c2, c3, c3b = [], [], [], []
    ctx = torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False) if amp_dtype is not None else torch.autocast("cuda", enabled=False)
    with torch.inference_mode(), ctx:
        for idx in tqdm(range(min(len(coco_ds), max_coco_images)), desc=f"[{tag}] COCO Stateful Clicks"):
            item = coco_ds[idx]
            if not item["anns"]:
                continue
            h, w = item["height"], item["width"]
            set_image_fn(item["image"])
            for ann in item["anns"]:
                gt = decode_coco_ann_mask(ann, h, w)
                if gt is None or not np.any(gt):
                    continue
                clicker = InteractiveClicker(gt)
                pm = lr = None
                for k in range(1, 4):
                    cr, lb = clicker.make_next_click(pm)
                    pm, lr = step_fn(cr, lb, k, lr)
                    if k == 1:
                        c1.append(compute_iou(pm, gt))
                    elif k == 2:
                        c2.append(compute_iou(pm, gt))
                    elif k == 3:
                        c3.append(compute_iou(pm, gt))
                        c3b.append(compute_boundary_iou(pm, gt))

        hq_out: dict[str, Any] = {}
        for sp in ("COIFT", "ThinObject5K-TE", "DIS-VD"):
            pairs = hq_splits.get(sp, [])
            if not pairs:
                continue
            ds = HQSegZipDataset(pairs)
            h1, h2, h3, h3b = [], [], [], []
            for idx in tqdm(range(len(ds)), desc=f"[{tag}] HQ {sp} Stateful Clicks"):
                it = ds[idx]
                gt = it["gt_mask"]
                set_image_fn(it["image"])
                clicker = InteractiveClicker(gt)
                pm = lr = None
                for k in range(1, 4):
                    cr, lb = clicker.make_next_click(pm)
                    pm, lr = step_fn(cr, lb, k, lr)
                    if k == 1:
                        h1.append(compute_iou(pm, gt))
                    elif k == 2:
                        h2.append(compute_iou(pm, gt))
                    elif k == 3:
                        h3.append(compute_iou(pm, gt))
                        h3b.append(compute_boundary_iou(pm, gt))
            hq_out[sp] = {
                "1click_mIoU": round(float(np.mean(h1)), 2),
                "2click_mIoU": round(float(np.mean(h2)), 2),
                "3click_mIoU": round(float(np.mean(h3)), 2),
                "3click_BIoU": round(float(np.mean(h3b)), 2),
            }

    hq_out["HQSeg_MacroAvg"] = {
        mk: round(float(np.mean([hq_out[sp][mk] for sp in ("COIFT", "ThinObject5K-TE", "DIS-VD")])), 2)
        for mk in ("1click_mIoU", "2click_mIoU", "3click_mIoU", "3click_BIoU")
    }
    return {
        "coco_1click_mIoU": round(float(np.mean(c1)), 2),
        "coco_2click_mIoU": round(float(np.mean(c2)), 2),
        "coco_3click_mIoU": round(float(np.mean(c3)), 2),
        "coco_3click_BIoU": round(float(np.mean(c3b)), 2),
        "hqseg": hq_out,
    }


@torch.no_grad()
def evaluate_zero_shot_visual_exemplars(
    data_dir: Path,
    repos_dir: str,
    student_ckpt: str,
    text_ckpt: str,
    device: str = "cuda",
) -> dict[str, Any]:
    """
    Evaluate 1-shot Visual-Exemplar Concept Segmentation on 500 COCO 2017 Val images:
    Given 1 GT instance box (`seed`) + `"visual"` token placeholder into `geometry_encoder` + `6E/6D`:
      - All-Category Union mIoU (`all_cats`)
      - Multi-Instance (`count >= 2`) Union mIoU & Non-Seed Discovery mIoU (`gt_union & ~gt_seed`)
      - Student-vs-Teacher Exemplar Agreement mIoU
    """
    ensure_repo_paths(repos_dir)
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    sam3 = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False, device=device, eval_mode=True,
        enable_segmentation=True, enable_inst_interactivity=False,
    ).eval()
    for p in sam3.parameters():
        p.requires_grad_(False)
    proc = Sam3Processor(sam3, device=device, confidence_threshold=0.5)
    reset_leaked_cuda_autocast()
    orig_layers = sam3.transformer.decoder.layers

    student, _ = build_unified_student_from_ckpt(
        student_ckpt,
        str(data_dir / "checkpoints" / "efficientvit_sam_l1.pt"),
        repos_dir,
        "efficientvit-sam-l1",
        device,
    )
    student.eval()

    stu_txt = StandaloneCompactTextEncoder(rank=192, num_layers=6, num_loops=1)
    stu_txt.load_state_dict(torch.load(text_ckpt, map_location="cpu", weights_only=True), strict=True)
    stu_txt = stu_txt.to(device).eval()

    tokenizer = sam3.backbone.language_backbone.tokenizer
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        t_vis_txt = sam3.backbone.forward_text(["visual"], device=device)
        tok_v = tokenizer(["visual"], context_length=32).to(device)
        lf_s, lm_s = stu_txt.forward_tokens(tok_v)
        s_vis_txt = {"language_features": lf_s, "language_mask": lm_s}

    ds_dir = data_dir / "datasets"
    coco_val = json.loads((ds_dir / "annotations" / "instances_val2017.json").read_text())
    c2n = {c["id"]: c["name"] for c in coco_val["categories"]}
    im2info = {im["id"]: im for im in coco_val["images"]}
    im2anns: dict[int, list[dict[str, Any]]] = {}
    for a in coco_val["annotations"]:
        if not a.get("iscrowd", 0):
            im2anns.setdefault(a["image_id"], []).append(a)

    vids = sorted(im2anns.keys())
    rng = random.Random(42)
    rng.shuffle(vids)
    eval_ids = vids[:500]
    reader = LazyZipReader(str(ds_dir / "val2017.zip"))

    taus = (0.50, 0.35)
    stats = {
        "teacher_6E_6D": {t: {"all_iou": [], "multi_union_iou": [], "non_seed_iou": [], "non_seed_rec": 0, "non_seed_tot": 0} for t in taus},
        "student_6E_6D": {t: {"all_iou": [], "multi_union_iou": [], "non_seed_iou": [], "non_seed_rec": 0, "non_seed_tot": 0, "teacher_agr": []} for t in taus},
        "student_6E_4D": {t: {"all_iou": [], "multi_union_iou": [], "non_seed_iou": [], "non_seed_rec": 0, "non_seed_tot": 0, "teacher_agr": []} for t in taus},
    }

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for img_id in tqdm(eval_ids, desc="Zero-Shot Visual Exemplar Eval (500 COCO)"):
            rgb = reader.read_rgb(f"val2017/{im2info[img_id]['file_name']}")
            h, w = rgb.shape[:2]

            # Group instances by category; sort instances deterministically by area descending so largest clean box is seed
            cat_insts: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = {}
            for a in im2anns[img_id]:
                m = decode_coco_ann_mask(a, h, w)
                if m is None or int(m.sum()) < 32:
                    continue
                x, y, bw, bh = a["bbox"]
                if bw < 4 or bh < 4:
                    continue
                cat_insts.setdefault(a["category_id"], []).append(
                    (int(m.sum()), m, np.array([x, y, x + bw, y + bh], dtype=np.float32))
                )
            if not cat_insts:
                continue

            sam3.transformer.decoder.layers = orig_layers
            sam3.transformer.decoder.num_layers = 6
            stt = proc.set_image(Image.fromarray(rgb))
            t_bb_base = {
                "vision_features": stt["backbone_out"]["vision_features"],
                "vision_pos_enc": stt["backbone_out"]["vision_pos_enc"],
                "backbone_fpn": stt["backbone_out"]["backbone_fpn"],
                **t_vis_txt,
            }

            xs = preprocess_image(rgb, 768).unsqueeze(0).to(device)
            s_fpn = student.forward_grounding_fpn(xs)
            s_pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in s_fpn]
            s_bb_base = {"vision_features": s_fpn[-1], "vision_pos_enc": s_pos, "backbone_fpn": s_fpn, **s_vis_txt}

            for cid, inst_list in cat_insts.items():
                inst_list.sort(key=lambda z: z[0], reverse=True)
                _, seed_mask, seed_xyxy = inst_list[0]
                gt_union = np.logical_or.reduce([z[1] for z in inst_list])
                is_multi = len(inst_list) >= 2
                gt_others = np.logical_or.reduce([z[1] for z in inst_list[1:]]) if is_multi else None

                cx = 0.5 * (seed_xyxy[0] + seed_xyxy[2]) / float(w)
                cy = 0.5 * (seed_xyxy[1] + seed_xyxy[3]) / float(h)
                bw_n = max(1e-4, (seed_xyxy[2] - seed_xyxy[0]) / float(w))
                bh_n = max(1e-4, (seed_xyxy[3] - seed_xyxy[1]) / float(h))
                box_t = torch.tensor([[[cx, cy, bw_n, bh_n]]], device=device, dtype=torch.float32)
                lbl_t = torch.ones((1, 1), dtype=torch.bool, device=device)

                # 1. Teacher 6E/6D
                sam3.transformer.decoder.layers = orig_layers
                sam3.transformer.decoder.num_layers = 6
                geo_t = sam3._get_dummy_prompt(num_prompts=1)
                geo_t.append_boxes(box_t, lbl_t)
                out_t = sam3.forward_grounding(backbone_out=t_bb_base, find_input=proc.find_stage, geometric_prompt=geo_t, find_target=None)

                t_ref_50 = None
                for tau in taus:
                    mt, _, _ = postprocess_grounding_out(out_t, h, w, thresh=tau)
                    pm_t = mt.any(0).squeeze(0).cpu().numpy().astype(bool) if mt.numel() > 0 else np.zeros((h, w), dtype=bool)
                    if tau == 0.50:
                        t_ref_50 = pm_t
                    st = stats["teacher_6E_6D"][tau]
                    st["all_iou"].append(float(compute_iou(pm_t, gt_union)))
                    if is_multi and gt_others is not None and gt_others.any():
                        st["multi_union_iou"].append(float(compute_iou(pm_t, gt_union)))
                        pred_others = pm_t & (~seed_mask)
                        oi = float(compute_iou(pred_others, gt_others))
                        st["non_seed_iou"].append(oi)
                        st["non_seed_tot"] += 1
                        if oi >= 50.0:
                            st["non_seed_rec"] += 1

                # 2. Student 6E/6D and 6E/4D
                for mkey, n_dec in (("student_6E_6D", 6), ("student_6E_4D", 4)):
                    sam3.transformer.decoder.layers = orig_layers[:n_dec]
                    sam3.transformer.decoder.num_layers = n_dec
                    geo_s = sam3._get_dummy_prompt(num_prompts=1)
                    geo_s.append_boxes(box_t, lbl_t)
                    out_s = sam3.forward_grounding(backbone_out=s_bb_base, find_input=proc.find_stage, geometric_prompt=geo_s, find_target=None)
                    for tau in taus:
                        ms, _, _ = postprocess_grounding_out(out_s, h, w, thresh=tau)
                        pm_s = ms.any(0).squeeze(0).cpu().numpy().astype(bool) if ms.numel() > 0 else np.zeros((h, w), dtype=bool)
                        st = stats[mkey][tau]
                        st["all_iou"].append(float(compute_iou(pm_s, gt_union)))
                        if t_ref_50 is not None and t_ref_50.any():
                            st["teacher_agr"].append(float(compute_iou(pm_s, t_ref_50)))
                        if is_multi and gt_others is not None and gt_others.any():
                            st["multi_union_iou"].append(float(compute_iou(pm_s, gt_union)))
                            pred_others_s = pm_s & (~seed_mask)
                            oi_s = float(compute_iou(pred_others_s, gt_others))
                            st["non_seed_iou"].append(oi_s)
                            st["non_seed_tot"] += 1
                            if oi_s >= 50.0:
                                st["non_seed_rec"] += 1

    sam3.transformer.decoder.layers = orig_layers
    sam3.transformer.decoder.num_layers = 6

    out_summary: dict[str, Any] = {}
    for mkey, d_tau in stats.items():
        out_summary[mkey] = {}
        for tau, st in d_tau.items():
            row = {
                "num_all_prompts": len(st["all_iou"]),
                "num_multi_instance_prompts": len(st["non_seed_iou"]),
                "all_union_mIoU": round(float(np.mean(st["all_iou"])), 2),
                "multi_union_mIoU": round(float(np.mean(st["multi_union_iou"])), 2),
                "non_seed_discovery_mIoU": round(float(np.mean(st["non_seed_iou"])), 2),
                "non_seed_discovery_recall50": round(100.0 * st["non_seed_rec"] / max(1, st["non_seed_tot"]), 2),
            }
            if "teacher_agr" in st and st["teacher_agr"]:
                row["teacher_agreement_mIoU"] = round(float(np.mean(st["teacher_agr"])), 2)
            out_summary[mkey][f"t{tau:.2f}"] = row
    return out_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=DEFAULT_REPOS_DIR)
    parser.add_argument("--student_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/unified_v4/unified_v4_final.pt"))
    parser.add_argument("--text_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/unified_v4/text/OpenCLIP_SVD192_6L_best.pt"))
    parser.add_argument("--out_json", type=str, default=os.path.join(DEFAULT_DATA_DIR, "results/eval_baselines_stateful_and_exemplar.json"))
    args = parser.parse_args()

    device = "cuda"
    data_dir = Path(args.data_dir)
    ds_dir = data_dir / "datasets"
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    partial_p = out_json.with_suffix(".partial.json")
    res: dict[str, Any] = json.loads(partial_p.read_text()) if partial_p.exists() else {"stateful_clicks": {}}

    coco_ds = COCOZipValDataset(ds_dir / "val2017.zip", ds_dir / "annotations" / "instances_val2017.json", max_images=1000)
    hq_splits = index_hqseg_zip_splits(ds_dir / "DIS5K.zip", ds_dir / "thin_object_detection.zip", None)

    # 1. Zero-Shot Visual Exemplars (fast ~3.5 min — run first!)
    if "visual_exemplar_500" not in res:
        res["visual_exemplar_500"] = evaluate_zero_shot_visual_exemplars(
            data_dir, args.repos_dir, args.student_ckpt, args.text_ckpt, device=device
        )
        partial_p.write_text(json.dumps(res, indent=2) + "\n")
        torch.cuda.empty_cache()

    # 2. EfficientViT-SAM-L1 (SAM 1 Baseline)
    if "baseline_l1" not in res["stateful_clicks"]:
        w_l1 = EfficientViTSamWrapper("efficientvit-sam-l1", data_dir / "checkpoints/efficientvit_sam_l1.pt", args.repos_dir, device)
        res["stateful_clicks"]["baseline_l1"] = run_stateful_clicks_for_model(
            "SAM1_L1", w_l1.set_image, lambda c, l, k, lr: _predict_step_evit(w_l1, c, l, k, lr), coco_ds, hq_splits, amp_dtype=torch.float16
        )
        del w_l1
        torch.cuda.empty_cache()
        partial_p.write_text(json.dumps(res, indent=2) + "\n")

    # 3. Unchanged EfficientViT-SAM-L1 + SAM 3 KD (`full_kd_l1`)
    fk_ckpt = data_dir / "checkpoints/mask_kd_bal_l1/mask_kd_best.pt"
    if "full_kd_l1" not in res["stateful_clicks"] and fk_ckpt.exists():
        w_fk = EfficientViTSamWrapper("efficientvit-sam-l1", fk_ckpt, args.repos_dir, device)
        res["stateful_clicks"]["full_kd_l1"] = run_stateful_clicks_for_model(
            "Unchanged_L1_SAM3_KD", w_fk.set_image, lambda c, l, k, lr: _predict_step_evit(w_fk, c, l, k, lr), coco_ds, hq_splits, amp_dtype=torch.float16
        )
        del w_fk
        torch.cuda.empty_cache()
        partial_p.write_text(json.dumps(res, indent=2) + "\n")

    # 4. SAM-ViT-H (641.1M)
    if "sam1_vith" not in res["stateful_clicks"]:
        w_vh = SAM1ViTHWrapper(data_dir / "checkpoints/sam_vit_h_4b8939.pth", device=device, use_bf16_encoder=True)
        res["stateful_clicks"]["sam1_vith"] = run_stateful_clicks_for_model(
            "SAM_ViT_H", w_vh.set_image, lambda c, l, k, lr: _predict_step_vith(w_vh, c, l, k, lr), coco_ds, hq_splits, amp_dtype=None
        )
        del w_vh
        torch.cuda.empty_cache()
        partial_p.write_text(json.dumps(res, indent=2) + "\n")

    # 5. SAM 3 Teacher (860.1M)
    if "sam3_teacher" not in res["stateful_clicks"]:
        w_s3 = SAM3TeacherWrapper(data_dir / "checkpoints/sam3.pt", args.repos_dir, device=device, use_bf16=True)
        reset_leaked_cuda_autocast()
        res["stateful_clicks"]["sam3_teacher"] = run_stateful_clicks_for_model(
            "SAM3_Teacher", w_s3.set_image, lambda c, l, k, lr: _predict_step_sam3(w_s3, c, l, k, lr), coco_ds, hq_splits, amp_dtype=torch.bfloat16
        )
        del w_s3
        torch.cuda.empty_cache()
        partial_p.write_text(json.dumps(res, indent=2) + "\n")

    out_json.write_text(json.dumps(res, indent=2) + "\n")
    if partial_p.exists():
        partial_p.unlink()
    print(f"=== Saved complete baseline stateful click & visual-exemplar results to {out_json} ===")


if __name__ == "__main__":
    main()
