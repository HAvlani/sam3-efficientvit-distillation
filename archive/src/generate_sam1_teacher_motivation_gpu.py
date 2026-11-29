"""Generate 2x2 controlled motivation figures comparing:
  Col 1: SAM 1 Teacher (ViT-H, 636M)
  Col 2: EfficientViT-SAM-L0 (SAM 1 Student, 762 img/s)
  Col 3: SAM 3 Teacher (860M, 48 img/s)
  Col 4: Ours (L0, SAM 3 Student, 762 img/s)
Separates teacher error from distillation error directly on Slide 2 & Slide 3."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from segment_anything import SamPredictor, sam_model_registry

from datasets_zip import COCOZipValDataset, HQSegZipDataset, decode_coco_ann_mask, index_hqseg_zip_splits
from generate_academic_visuals_gpu import render_mask_contour
from generate_single_purpose_visuals_gpu import badge, star
from metrics import InteractiveClicker, compute_boundary_iou, compute_iou
from models_wrapper import EfficientViTSamWrapper, SAM3TeacherWrapper
from tinyml_models import register_tiny_sam_models

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.9,
})


def predict_sam1_point(pred: SamPredictor, coords: np.ndarray, labels: np.ndarray) -> np.ndarray:
    with torch.inference_mode(), torch.autocast("cuda", enabled=False):
        masks, scores, _ = pred.predict(point_coords=coords, point_labels=labels, multimask_output=True)
    best_idx = int(np.argmax(scores))
    return masks[best_idx].astype(bool)


def main() -> None:
    data_dir = Path("/home/harshila/orcd/pool/tinyml_sam3")
    repos_dir = Path("/home/harshila/tinyml_sam3/repos")
    ckpt_dir = data_dir / "checkpoints"
    out_dir = data_dir / "results" / "academic_figs"
    out_dir.mkdir(parents=True, exist_ok=True)

    register_tiny_sam_models(repos_dir)
    print("Loading SAM 1 (ViT-H), EfficientViT-SAM-L0 (SAM 1), SAM 3, and Ours (L0)...")
    sam1_model = sam_model_registry["vit_h"](checkpoint=str(ckpt_dir / "sam_vit_h_4b8939.pth")).cuda().eval()
    sam1_pred = SamPredictor(sam1_model)

    m_base = EfficientViTSamWrapper("efficientvit-sam-l0", ckpt_dir / "efficientvit_sam_l0.pt", repos_dir=repos_dir)
    m_ours = EfficientViTSamWrapper("efficientvit-sam-l0", ckpt_dir / "dereg_kd_l0" / "dereg_kd_best.pt", repos_dir=repos_dir)
    m_sam3 = SAM3TeacherWrapper(ckpt_dir / "sam3.pt", repos_dir=repos_dir)

    # 1. Scan COCO for a crystal-clear Part-vs-Whole example where BOTH SAM 1 Teacher & SAM 1 Student
    # visibly grab a sub-part (8% <= IoU <= 48%), while SAM 3 Teacher & Ours grab the whole object (>= 86%)!
    coco_ds = COCOZipValDataset(
        val_zip_path=data_dir / "datasets" / "val2017.zip",
        instances_json_path=data_dir / "datasets" / "annotations" / "instances_val2017.json",
        vitdet_json_path=data_dir / "datasets" / "coco_vitdet.json",
        max_images=140,
    )

    part_cands = []
    for idx in range(len(coco_ds)):
        item = coco_ds[idx]
        rgb = item["image"]
        h, w = item["height"], item["width"]
        if not item["anns"]:
            continue

        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            sam1_pred.set_image(rgb)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
            m_base.set_image(rgb)
            m_ours.set_image(rgb)
        m_sam3.set_image(rgb)

        for ann in item["anns"][:6]:
            if ann.get("area", 0) < 6000 or ann.get("iscrowd", 0):
                continue
            gt = decode_coco_ann_mask(ann, h, w)
            if gt is None or not np.any(gt):
                continue
            clicker = InteractiveClicker(gt)
            coords, labels = clicker.make_next_click(None)

            with torch.inference_mode():
                p_s1 = predict_sam1_point(sam1_pred, coords, labels)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
                pb, _ = m_base.predict_points(coords, labels, multimask_output=True)
                po, _ = m_ours.predict_points(coords, labels, multimask_output=True)
            pt, _ = m_sam3.predict_points(coords, labels, multimask_output=True)

            i_s1, ib, it, io = compute_iou(p_s1, gt), compute_iou(pb, gt), compute_iou(pt, gt), compute_iou(po, gt)
            # Require visible sub-part mask on BOTH SAM 1 teacher and SAM 1 student (not invisible 0.1%!)
            if 10.0 <= i_s1 <= 46.0 and 10.0 <= ib <= 46.0 and it >= 86.0 and io >= 86.0:
                score = (io - ib) + (it - i_s1)
                part_cands.append((score, rgb, coords[0], p_s1, pb, pt, po, i_s1, ib, it, io))
                if len(part_cands) >= 6:
                    break
        if len(part_cands) >= 6:
            break

    part_cands.sort(key=lambda x: x[0], reverse=True)
    print(f"Found {len(part_cands)} COCO SAM 1 teacher+student part-error candidates")

    if part_cands:
        _, rgb0, pt0, p_s1, pb0, pt_t0, po0, i_s1, ib0, it0, io0 = part_cands[0]
        print(f"Selected Slide 2: SAM1={i_s1:.1f}%, L0(SAM1)={ib0:.1f}%, SAM3={it0:.1f}%, Ours={io0:.1f}%")
        fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.35))
        panels = [
            (render_mask_contour(rgb0, p_s1, (217, 95, 2), (255, 255, 255), 0.52), f"IoU: {i_s1:.1f}% (Part Only)", "#8E3500", "SAM 1 Teacher (636M)"),
            (render_mask_contour(rgb0, pb0, (217, 95, 2), (255, 255, 255), 0.52), f"IoU: {ib0:.1f}% (762 img/s)", "#B45309", "SAM 1 Student (L0)"),
            (render_mask_contour(rgb0, pt_t0, (142, 68, 173), (255, 255, 255), 0.48), f"IoU: {it0:.1f}% (48 img/s)", "#6C3483", "SAM 3 Teacher (860M)"),
            (render_mask_contour(rgb0, po0, (19, 100, 196), (255, 255, 255), 0.48), f"IoU: {io0:.1f}% (762 img/s)", "#0B2545", "Ours (SAM 3 Student, L0)"),
        ]
        for c, (im, btxt, bcol, ttl) in enumerate(panels):
            axes[c].imshow(im)
            star(axes[c], pt0)
            badge(axes[c], btxt, bg=bcol, fs=9.8)
            axes[c].set_title(ttl, fontsize=10.8, fontweight="bold", pad=6)
            axes[c].set_xticks([]); axes[c].set_yticks([])
        fig.tight_layout(pad=0.45)
        fig.savefig(out_dir / "fig_s_mot_partwhole.pdf")
        fig.savefig(out_dir / "fig_s_mot_partwhole.png", dpi=220)
        plt.close(fig)

    # 2. Scan COIFT + ThinObject-5K for a Thin-Boundaries example where BOTH SAM 1 Teacher & Student
    # miss thin structures (BIoU <= 45%), while SAM 3 Teacher & Ours trace them cleanly (BIoU >= 68%)!
    splits = index_hqseg_zip_splits(
        data_dir / "datasets" / "DIS5K.zip",
        data_dir / "datasets" / "thin_object_detection.zip",
        None,
    )
    thin_cands = []
    for split_name, pool in [("COIFT", splits.get("COIFT", [])[:30]), ("ThinObject-5K", splits.get("ThinObject5K-TE", [])[:35])]:
        for pair in pool:
            item = HQSegZipDataset([pair])[0]
            rgb, gt = item["image"], item["gt_mask"]
            if not np.any(gt):
                continue
            clicker = InteractiveClicker(gt)
            coords, labels = clicker.make_next_click(None)

            with torch.inference_mode(), torch.autocast("cuda", enabled=False):
                sam1_pred.set_image(rgb)
                p_s1 = predict_sam1_point(sam1_pred, coords, labels)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
                m_base.set_image(rgb)
                pb, _ = m_base.predict_points(coords, labels, multimask_output=True)
                m_ours.set_image(rgb)
                po, _ = m_ours.predict_points(coords, labels, multimask_output=True)
            m_sam3.set_image(rgb)
            pt, _ = m_sam3.predict_points(coords, labels, multimask_output=True)

            b_s1 = compute_boundary_iou(p_s1, gt)
            bb = compute_boundary_iou(pb, gt)
            bt = compute_boundary_iou(pt, gt)
            bo = compute_boundary_iou(po, gt)
            if b_s1 <= 46.0 and bb <= 46.0 and bt >= 68.0 and bo >= 68.0:
                score = (bo - bb) + (bt - b_s1)
                thin_cands.append((score, split_name, rgb, coords[0], p_s1, pb, pt, po, b_s1, bb, bt, bo))
                if len(thin_cands) >= 6:
                    break
        if len(thin_cands) >= 6:
            break

    thin_cands.sort(key=lambda x: x[0], reverse=True)
    print(f"Found {len(thin_cands)} HQSeg SAM 1 teacher+student thin-boundary candidates")

    if thin_cands:
        _, sp1, rgb1, pt1, p_s1, pb1, pt_t1, po1, b_s1, bb1, bt1, bo1 = thin_cands[0]
        print(f"Selected Slide 3 ({sp1}): SAM1={b_s1:.1f}%, L0(SAM1)={bb1:.1f}%, SAM3={bt1:.1f}%, Ours={bo1:.1f}%")
        fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.25))
        panels = [
            (render_mask_contour(rgb1, p_s1, (217, 95, 2), (255, 255, 255), 0.52), f"BIoU: {b_s1:.1f}% (Coarse)", "#8E3500", "SAM 1 Teacher (636M)"),
            (render_mask_contour(rgb1, pb1, (217, 95, 2), (255, 255, 255), 0.52), f"BIoU: {bb1:.1f}% (762 img/s)", "#B45309", "SAM 1 Student (L0)"),
            (render_mask_contour(rgb1, pt_t1, (142, 68, 173), (255, 255, 255), 0.48), f"BIoU: {bt1:.1f}% (48 img/s)", "#6C3483", "SAM 3 Teacher (860M)"),
            (render_mask_contour(rgb1, po1, (19, 100, 196), (255, 255, 255), 0.48), f"BIoU: {bo1:.1f}% (762 img/s)", "#0B2545", "Ours (SAM 3 Student, L0)"),
        ]
        for c, (im, btxt, bcol, ttl) in enumerate(panels):
            axes[c].imshow(im)
            star(axes[c], pt1)
            badge(axes[c], btxt, bg=bcol, fs=9.8)
            axes[c].set_title(ttl, fontsize=10.8, fontweight="bold", pad=6)
            axes[c].set_xticks([]); axes[c].set_yticks([])
        fig.tight_layout(pad=0.45)
        fig.savefig(out_dir / "fig_s_mot_thin.pdf")
        fig.savefig(out_dir / "fig_s_mot_thin.png", dpi=220)
        plt.close(fig)

    print("Successfully generated SAM 1 Teacher vs SAM 3 Teacher motivation figures!")


if __name__ == "__main__":
    main()
