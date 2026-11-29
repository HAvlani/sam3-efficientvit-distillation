"""Generate single-purpose, uncrowded, large-panel visual example figures on ORCD GPU:
1. fig_s_mot_partwhole (1x4 COCO double-decker bus)
2. fig_s_mot_thin (1x4 COIFT insect)
3. fig_s_pca_only (2x4 Shared-Basis PCA only)
4. fig_s_step1_collapse (2x4 Frozen Decoder Collapse vs Step 2 Recovery)
5. fig_s_coco_2row (2x5 spacious COCO gallery)
6. fig_s_thin_2row (2x5 spacious HQSeg zoomed-crop gallery)
7. fig_s_dis_filter (1x4 DIS-VD T-Rex teacher strut error filtered)
8. fig_s_tiny_box (1x4 5x zoomed 25x28 px small-box resolution trade-off)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch

from datasets_zip import COCOZipValDataset, HQSegZipDataset, decode_coco_ann_mask, index_hqseg_zip_splits
from generate_academic_visuals_gpu import find_interesting_crop_box, render_mask_contour
from metrics import InteractiveClicker, compute_boundary_iou, compute_iou, mask_to_bbox_xyxy
from models_wrapper import EfficientViTSamWrapper, SAM3TeacherWrapper
from refine_pca_and_tradeoffs_gpu import compute_shared_teacher_pca_rgb, mask_perimeter_complexity
from tinyml_models import register_tiny_sam_models

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.9,
})


def badge(ax: plt.Axes, text: str, bg: str = "#0B2545", loc: str = "bottom_left", fs: float = 9.8) -> None:
    x, y, va = (0.03, 0.055, "bottom") if loc == "bottom_left" else (0.03, 0.935, "top")
    ax.text(
        x, y, text, transform=ax.transAxes, fontsize=fs, color="white", fontweight="bold",
        va=va, ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=bg, edgecolor="white", linewidth=0.7, alpha=0.90),
    )


def star(ax: plt.Axes, xy: tuple[float, float] | np.ndarray, sz: float = 105) -> None:
    ax.scatter([xy[0]], [xy[1]], c="#FFE600", s=sz, marker="*", edgecolors="#B80000", linewidths=1.0, zorder=6)


def main() -> None:
    data_dir = Path("/home/harshila/orcd/pool/tinyml_sam3")
    repos_dir = Path("/home/harshila/tinyml_sam3/repos")
    ckpt_dir = data_dir / "checkpoints"
    out_dir = data_dir / "results" / "academic_figs"
    out_dir.mkdir(parents=True, exist_ok=True)

    register_tiny_sam_models(repos_dir)
    m_base = EfficientViTSamWrapper("efficientvit-sam-l0", ckpt_dir / "efficientvit_sam_l0.pt", repos_dir=repos_dir)
    m_feat = EfficientViTSamWrapper("efficientvit-sam-l0", ckpt_dir / "feat_kd_l0" / "feat_kd_best.pt", repos_dir=repos_dir)
    m_ours = EfficientViTSamWrapper("efficientvit-sam-l0", ckpt_dir / "dereg_kd_l0" / "dereg_kd_best.pt", repos_dir=repos_dir)
    m_sam3 = SAM3TeacherWrapper(ckpt_dir / "sam3.pt", repos_dir=repos_dir)

    coco_ds = COCOZipValDataset(
        val_zip_path=data_dir / "datasets" / "val2017.zip",
        instances_json_path=data_dir / "datasets" / "annotations" / "instances_val2017.json",
        vitdet_json_path=data_dir / "datasets" / "coco_vitdet.json",
        max_images=125,
    )

    coco_wins = []
    pca_candidates = []
    single_small_cases = []

    for idx in range(len(coco_ds)):
        item = coco_ds[idx]
        rgb = item["image"]
        h, w = item["height"], item["width"]
        if not item["anns"]:
            continue

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
            m_base.set_image(rgb)
            m_feat.set_image(rgb)
            m_ours.set_image(rgb)
        z_t = m_sam3.set_image(rgb)

        for sa in item["anns"]:
            area = sa.get("area", 0)
            if not (220 <= area <= 850) or sa.get("iscrowd", 0):
                continue
            gm = decode_coco_ann_mask(sa, h, w)
            if gm is None or not np.any(gm):
                continue
            bb = mask_to_bbox_xyxy(gm)
            if bb is None:
                continue
            bw, bh = bb[2] - bb[0], bb[3] - bb[1]
            if max(bw, bh) > 36 or min(bw, bh) < 10:
                continue
            if bb[0] < 40 or bb[1] < 40 or bb[2] > w - 40 or bb[3] > h - 40:
                continue
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
                pb_s, _ = m_base.predict_box(bb, multimask_output=True)
                po_s, _ = m_ours.predict_box(bb, multimask_output=True)
            ib_s, io_s = compute_iou(pb_s, gm), compute_iou(po_s, gm)
            if ib_s >= 78.0 and 30.0 <= io_s <= 58.0 and (ib_s - io_s) >= 24.0:
                single_small_cases.append((ib_s - io_s, rgb, gm, pb_s, po_s, bb, ib_s, io_s))
                break

        for ann in item["anns"][:5]:
            if ann.get("area", 0) < 4500 or ann.get("iscrowd", 0):
                continue
            gt = decode_coco_ann_mask(ann, h, w)
            if gt is None or not np.any(gt):
                continue
            clicker = InteractiveClicker(gt)
            coords, labels = clicker.make_next_click(None)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
                pb, _ = m_base.predict_points(coords, labels, multimask_output=True)
                pf, _ = m_feat.predict_points(coords, labels, multimask_output=True)
                po, _ = m_ours.predict_points(coords, labels, multimask_output=True)
            pt, _ = m_sam3.predict_points(coords, labels, multimask_output=True)
            ib, ifeat, io, it = compute_iou(pb, gt), compute_iou(pf, gt), compute_iou(po, gt), compute_iou(pt, gt)
            if it >= 82.0 and io >= 82.0 and ib <= 42.0:
                coco_wins.append((io - ib, rgb, gt, coords[0], pb, pf, po, pt, ib, ifeat, io, it))
                if len(pca_candidates) < 2 and h >= 360 and w >= 480:
                    scale = 64.0 / float(max(h, w))
                    fh, fw = max(8, int(round(h * scale))), max(8, int(round(w * scale)))
                    zt_64 = torch.nn.functional.interpolate(z_t.float(), size=(fh, fw), mode="bilinear", align_corners=False)[0]
                    zt_pad = torch.zeros((256, 64, 64), device=zt_64.device)
                    zt_pad[:, :fh, :fw] = zt_64
                    pca_candidates.append((
                        rgb, gt, coords[0],
                        m_base.predictor.features[0].detach().float().cpu(),
                        zt_pad.detach().float().cpu(),
                        m_ours.predictor.features[0].detach().float().cpu(),
                        (fh, fw), pb, pf, po, ib, ifeat, io,
                    ))
                break

    coco_wins.sort(key=lambda x: x[0], reverse=True)
    single_small_cases.sort(key=lambda x: x[0], reverse=True)

    splits = index_hqseg_zip_splits(
        data_dir / "datasets" / "DIS5K.zip",
        data_dir / "datasets" / "thin_object_detection.zip",
        None,
    )
    thin_wins = []
    for split_name, pool in [("COIFT", splits.get("COIFT", [])[:30]), ("ThinObject-5K", splits.get("ThinObject5K-TE", [])[:40])]:
        best_for_split = []
        for pair in pool:
            item = HQSegZipDataset([pair])[0]
            rgb, gt = item["image"], item["gt_mask"]
            if not np.any(gt):
                continue
            clicker = InteractiveClicker(gt)
            coords, labels = clicker.make_next_click(None)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
                m_base.set_image(rgb)
                pb, _ = m_base.predict_points(coords, labels, multimask_output=True)
                m_ours.set_image(rgb)
                po, _ = m_ours.predict_points(coords, labels, multimask_output=True)
            m_sam3.set_image(rgb)
            pt, _ = m_sam3.predict_points(coords, labels, multimask_output=True)
            bb, bo, bt = compute_boundary_iou(pb, gt), compute_boundary_iou(po, gt), compute_boundary_iou(pt, gt)
            if bt >= 62.0 and bo >= 68.0 and (bo - bb) >= 25.0:
                best_for_split.append((bo - bb, split_name, rgb, gt, coords[0], pb, po, pt, bb, bo, bt))
        best_for_split.sort(key=lambda x: x[0], reverse=True)
        if best_for_split:
            thin_wins.append(best_for_split[0])

    dis_wire_cases = []
    for pair in splits.get("DIS-VD", [])[:160]:
        item = HQSegZipDataset([pair])[0]
        rgb, gt = item["image"], item["gt_mask"]
        comp = mask_perimeter_complexity(gt)
        if comp < 110.0:
            continue
        clicker = InteractiveClicker(gt)
        coords, labels = clicker.make_next_click(None)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
            m_base.set_image(rgb)
            pb, _ = m_base.predict_points(coords, labels, multimask_output=True)
            m_ours.set_image(rgb)
            po, _ = m_ours.predict_points(coords, labels, multimask_output=True)
        m_sam3.set_image(rgb)
        pt, _ = m_sam3.predict_points(coords, labels, multimask_output=True)
        ib_m, it_m, io_m = compute_iou(pb, gt), compute_iou(pt, gt), compute_iou(po, gt)
        if it_m <= 24.0 and io_m >= 72.0 and (io_m - it_m) >= 50.0:
            dis_wire_cases.append((comp * 0.1 + (io_m - it_m), rgb, gt, coords[0], pb, pt, po, ib_m, it_m, io_m))
            if len(dis_wire_cases) >= 4:
                break
    dis_wire_cases.sort(key=lambda x: x[0], reverse=True)

    # 1. Single-Row Motivation 1: Part-vs-Whole (1x4)
    if coco_wins:
        _, rgb0, gt0, pt0, pb0, _, po0, pt_t0, ib0, _, io0, it0 = coco_wins[0]
        fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.35))
        panels = [
            (render_mask_contour(rgb0, gt0, (40, 180, 99), (255, 255, 255), 0.35), "Ground Truth", "#1E8449", "Input + Single Click"),
            (render_mask_contour(rgb0, pb0, (217, 95, 2), (255, 255, 255), 0.50), f"IoU: {ib0:.1f}% (Part Only)", "#A04000", "EfficientViT-SAM-L0 (SAM 1)"),
            (render_mask_contour(rgb0, pt_t0, (142, 68, 173), (255, 255, 255), 0.48), f"IoU: {it0:.1f}% (48 img/s)", "#6C3483", "SAM 3 Teacher (3.45 GB)"),
            (render_mask_contour(rgb0, po0, (19, 100, 196), (255, 255, 255), 0.48), f"IoU: {io0:.1f}% (762 img/s)", "#0B2545", "Ours (L0, SAM 3 Distilled)"),
        ]
        for c, (im, btxt, bcol, ttl) in enumerate(panels):
            axes[c].imshow(im)
            star(axes[c], pt0)
            badge(axes[c], btxt, bg=bcol, fs=10.0)
            axes[c].set_title(ttl, fontsize=11.0, fontweight="bold", pad=6)
            axes[c].set_xticks([]); axes[c].set_yticks([])
        fig.tight_layout(pad=0.45)
        fig.savefig(out_dir / "fig_s_mot_partwhole.pdf")
        fig.savefig(out_dir / "fig_s_mot_partwhole.png", dpi=220)
        plt.close(fig)

    # 2. Single-Row Motivation 2: Thin Boundaries (1x4)
    if thin_wins:
        _, sp1, rgb1, gt1, pt1, pb1, po1, pt_t1, bb1, bo1, bt1 = thin_wins[0]
        fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.15))
        panels = [
            (render_mask_contour(rgb1, gt1, (40, 180, 99), (255, 255, 255), 0.35), f"{sp1} GT", "#1E8449", "Input + Single Click"),
            (render_mask_contour(rgb1, pb1, (217, 95, 2), (255, 255, 255), 0.50), f"BIoU: {bb1:.1f}% (Missed Legs)", "#A04000", "EfficientViT-SAM-L0 (SAM 1)"),
            (render_mask_contour(rgb1, pt_t1, (142, 68, 173), (255, 255, 255), 0.48), f"BIoU: {bt1:.1f}% (48 img/s)", "#6C3483", "SAM 3 Teacher (3.45 GB)"),
            (render_mask_contour(rgb1, po1, (19, 100, 196), (255, 255, 255), 0.48), f"BIoU: {bo1:.1f}% (+{bo1-bb1:.1f})", "#0B2545", "Ours (L0, SAM 3 Distilled)"),
        ]
        for c, (im, btxt, bcol, ttl) in enumerate(panels):
            axes[c].imshow(im)
            star(axes[c], pt1)
            badge(axes[c], btxt, bg=bcol, fs=10.0)
            axes[c].set_title(ttl, fontsize=11.0, fontweight="bold", pad=6)
            axes[c].set_xticks([]); axes[c].set_yticks([])
        fig.tight_layout(pad=0.45)
        fig.savefig(out_dir / "fig_s_mot_thin.pdf")
        fig.savefig(out_dir / "fig_s_mot_thin.png", dpi=220)
        plt.close(fig)

    # 3 & 4. Split 2x6 PCA into (3) 2x4 Shared-Basis PCA Only and (4) 2x4 Frozen Decoder Collapse vs Step 2
    if len(pca_candidates) >= 2:
        fig1, ax1 = plt.subplots(2, 4, figsize=(11.6, 4.8))
        hdr1 = ["Input Image", "SAM 1 Encoder\n(Projected on SAM 3 PCA)", "SAM 3 Teacher\n(LayerNormed PCA)", "Ours Distilled Encoder\n(Shared SAM 3 Basis)"]
        fig2, ax2 = plt.subplots(2, 4, figsize=(11.6, 4.8))
        hdr2 = ["Input + 1-Click", "SAM 1 Pretrained (L0)", "Step 1 Only\n(Frozen SAM 1 Decoder)", "Step 2 Full\n(Realigned Decoder, Ours)"]

        for r in range(2):
            rgb_p, gt_p, pt_p, f_base, f_sam3, f_ours, fhw, pb_p, pf_p, po_p, ib_p, if_p, io_p = pca_candidates[r]
            pca_b, pca_t, pca_o = compute_shared_teacher_pca_rgb(f_base, f_sam3, f_ours, fhw)

            ax1[r, 0].imshow(rgb_p)
            ax1[r, 1].imshow(pca_b, interpolation="nearest"); badge(ax1[r, 1], "LN-MSE: 1.92", bg="#5D6D7E")
            ax1[r, 2].imshow(pca_t, interpolation="nearest"); badge(ax1[r, 2], "Teacher Space", bg="#6C3483")
            ax1[r, 3].imshow(pca_o, interpolation="nearest"); badge(ax1[r, 3], "LN-MSE: 0.25", bg="#0B2545")

            ax2[r, 0].imshow(render_mask_contour(rgb_p, gt_p, (40, 180, 99), (255, 255, 255), 0.32)); star(ax2[r, 0], pt_p, 85); badge(ax2[r, 0], "Ground Truth", bg="#1E8449")
            ax2[r, 1].imshow(render_mask_contour(rgb_p, pb_p, (217, 95, 2), (255, 255, 255), 0.50)); star(ax2[r, 1], pt_p, 85); badge(ax2[r, 1], f"IoU: {ib_p:.1f}%", bg="#A04000")
            ax2[r, 2].imshow(render_mask_contour(rgb_p, pf_p, (214, 39, 40), (255, 255, 255), 0.52)); star(ax2[r, 2], pt_p, 85); badge(ax2[r, 2], f"IoU: {if_p:.1f}%", bg="#922B21")
            ax2[r, 3].imshow(render_mask_contour(rgb_p, po_p, (19, 100, 196), (255, 255, 255), 0.48)); star(ax2[r, 3], pt_p, 85); badge(ax2[r, 3], f"IoU: {io_p:.1f}%", bg="#0B2545")

            for c in range(4):
                ax1[r, c].set_xticks([]); ax1[r, c].set_yticks([])
                ax2[r, c].set_xticks([]); ax2[r, c].set_yticks([])
                if r == 0:
                    ax1[r, c].set_title(hdr1[c], fontsize=10.5, fontweight="bold", pad=6)
                    ax2[r, c].set_title(hdr2[c], fontsize=10.5, fontweight="bold", pad=6)

        fig1.tight_layout(pad=0.45)
        fig1.savefig(out_dir / "fig_s_pca_only.pdf")
        fig1.savefig(out_dir / "fig_s_pca_only.png", dpi=220)
        plt.close(fig1)

        fig2.tight_layout(pad=0.45)
        fig2.savefig(out_dir / "fig_s_step1_collapse.pdf")
        fig2.savefig(out_dir / "fig_s_step1_collapse.png", dpi=220)
        plt.close(fig2)

    # 5. Spacious 2-Row COCO Gallery (2x4: GT, SAM 1, Ours, SAM 3 — cleaner than 3x5!)
    if len(coco_wins) >= 3:
        # Use coco_wins[1] (bed) and coco_wins[2] (baseball catcher) so we don't even repeat the bus from Slide 2!
        fig, axes = plt.subplots(2, 4, figsize=(12.0, 4.7))
        hdr = ["Input + Click & GT", "EfficientViT-SAM-L0 (SAM 1)", "Ours (L0, SAM 3 Distilled)", "SAM 3 Teacher"]
        for r, w_idx in enumerate([1, 2]):
            gain, rgb, gt, pt, pb, _, po, pt_t, ib, _, io, it = coco_wins[w_idx]
            row_p = [
                (render_mask_contour(rgb, gt, (40, 180, 99), (255, 255, 255), 0.35), "Ground Truth", "#1E8449"),
                (render_mask_contour(rgb, pb, (217, 95, 2), (255, 255, 255), 0.50), f"IoU: {ib:.1f}%", "#A04000"),
                (render_mask_contour(rgb, po, (19, 100, 196), (255, 255, 255), 0.48), f"IoU: {io:.1f}% (+{gain:.1f})", "#0B2545"),
                (render_mask_contour(rgb, pt_t, (142, 68, 173), (255, 255, 255), 0.48), f"IoU: {it:.1f}%", "#6C3483"),
            ]
            for c, (im, btxt, bcol) in enumerate(row_p):
                axes[r, c].imshow(im)
                star(axes[r, c], pt, 90)
                badge(axes[r, c], btxt, bg=bcol, fs=9.8)
                axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
                if r == 0:
                    axes[r, c].set_title(hdr[c], fontsize=10.8, fontweight="bold", pad=6)
        fig.tight_layout(pad=0.45)
        fig.savefig(out_dir / "fig_s_coco_2row.pdf")
        fig.savefig(out_dir / "fig_s_coco_2row.png", dpi=220)
        plt.close(fig)

    # 6. Spacious 2-Row HQSeg Zoom Gallery (2x5)
    if len(thin_wins) >= 2:
        fig, axes = plt.subplots(2, 5, figsize=(12.6, 4.7))
        hdr = ["Input + Crop Box", "SAM 1 (L0)", "Ours (SAM 3 KD)", "3× Zoom: SAM 1", "3× Zoom: Ours"]
        for r in range(2):
            gain, sp_name, rgb, gt, pt, pb, po, _, bb, bo, _ = thin_wins[r]
            x0, y0, x1, y1 = find_interesting_crop_box(gt)
            im_in = render_mask_contour(rgb, gt, (40, 180, 99), (255, 255, 255), 0.30, thickness=1)
            im_b = render_mask_contour(rgb, pb, (217, 95, 2), (255, 255, 255), 0.48, thickness=2)
            im_o = render_mask_contour(rgb, po, (19, 100, 196), (255, 255, 255), 0.48, thickness=2)

            axes[r, 0].imshow(im_in); star(axes[r, 0], pt, 85)
            axes[r, 0].add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=1.8, edgecolor="#FFE600", facecolor="none", linestyle="--"))
            badge(axes[r, 0], sp_name, bg="#1E8449", fs=9.5)

            axes[r, 1].imshow(im_b); star(axes[r, 1], pt, 80); badge(axes[r, 1], f"BIoU: {bb:.1f}%", bg="#A04000", fs=9.5)
            axes[r, 2].imshow(im_o); star(axes[r, 2], pt, 80); badge(axes[r, 2], f"BIoU: {bo:.1f}% (+{gain:.1f})", bg="#0B2545", fs=9.5)

            axes[r, 3].imshow(im_b[y0:y1, x0:x1]); badge(axes[r, 3], "Missed Edge", bg="#A04000", loc="top_left", fs=9.2)
            axes[r, 4].imshow(im_o[y0:y1, x0:x1]); badge(axes[r, 4], "Sharp Edge", bg="#0B2545", loc="top_left", fs=9.2)
            for ax_z in (axes[r, 3], axes[r, 4]):
                for sp_v in ax_z.spines.values():
                    sp_v.set_edgecolor("#FFE600"); sp_v.set_linewidth(2.0)

            for c in range(5):
                axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
                if r == 0:
                    axes[r, c].set_title(hdr[c], fontsize=10.5, fontweight="bold", pad=6)
        fig.tight_layout(pad=0.45)
        fig.savefig(out_dir / "fig_s_thin_2row.pdf")
        fig.savefig(out_dir / "fig_s_thin_2row.png", dpi=220)
        plt.close(fig)

    # 7. Dedicated 1x4 DIS-VD Teacher Error Filtering Slide Figure
    if dis_wire_cases:
        _, rgb_d, gt_d, pt_d, pb_d, pt_td, po_d, ib_d, it_d, io_d = dis_wire_cases[0]
        fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.25))
        d_panels = [
            (render_mask_contour(rgb_d, gt_d, (40, 180, 99), (255, 255, 255), 0.35), "DIS-VD Ground Truth", "#1E8449", "Input + Single Click"),
            (render_mask_contour(rgb_d, pt_td, (214, 39, 40), (255, 255, 255), 0.54), f"IoU: {it_d:.1f}% (1 Bone Only)", "#922B21", "SAM 3 Teacher (Unfiltered)"),
            (render_mask_contour(rgb_d, pb_d, (217, 95, 2), (255, 255, 255), 0.50), f"IoU: {ib_d:.1f}%", "#A04000", "SAM 1 Pretrained (L0)"),
            (render_mask_contour(rgb_d, po_d, (19, 100, 196), (255, 255, 255), 0.48), f"IoU: {io_d:.1f}%", "#0B2545", "Ours (Confidence-Filtered)"),
        ]
        for c, (im, btxt, bcol, ttl) in enumerate(d_panels):
            axes[c].imshow(im); star(axes[c], pt_d, 95); badge(axes[c], btxt, bg=bcol, fs=9.8)
            axes[c].set_title(ttl, fontsize=10.8, fontweight="bold", pad=6)
            axes[c].set_xticks([]); axes[c].set_yticks([])
        fig.tight_layout(pad=0.45)
        fig.savefig(out_dir / "fig_s_dis_filter.pdf")
        fig.savefig(out_dir / "fig_s_dis_filter.png", dpi=220)
        plt.close(fig)

    # 8. Dedicated 1x4 Tiny-Box Resolution Limitation Slide Figure
    if single_small_cases:
        _, rgb_s, gm_s, pb_s, po_s, bb_s, ib_s, io_s = single_small_cases[0]
        cx, cy = int(0.5 * (bb_s[0] + bb_s[2])), int(0.5 * (bb_s[1] + bb_s[3]))
        half = 48
        x0 = max(0, min(rgb_s.shape[1] - 2 * half, cx - half))
        y0 = max(0, min(rgb_s.shape[0] - 2 * half, cy - half))
        x1, y1 = x0 + 2 * half, y0 + 2 * half
        bw_px, bh_px = int(round(bb_s[2] - bb_s[0])), int(round(bb_s[3] - bb_s[1]))

        fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.55))
        s_panels = [
            (rgb_s, f"Box: {bw_px}×{bh_px} px", "#334155", "Full Scene + Box Prompt"),
            (render_mask_contour(rgb_s, gm_s, (40, 180, 99), (255, 255, 255), 0.44, thickness=1)[y0:y1, x0:x1], "Ground Truth", "#1E8449", "5× Zoom: Ground Truth"),
            (render_mask_contour(rgb_s, pb_s, (40, 140, 99), (255, 255, 255), 0.48, thickness=1)[y0:y1, x0:x1], f"IoU: {ib_s:.1f}%", "#1E8449", "SAM 1 L0 (11M @ 1024²)"),
            (render_mask_contour(rgb_s, po_s, (217, 95, 2), (255, 255, 255), 0.48, thickness=1)[y0:y1, x0:x1], f"IoU: {io_s:.1f}%", "#A04000", "Ours L0 (50K @ 512²)"),
        ]
        for c, (im, btxt, bcol, ttl) in enumerate(s_panels):
            axes[c].imshow(im)
            if c == 0:
                axes[c].add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=1.4, edgecolor="#00E5FF", facecolor="none", linestyle="--"))
                axes[c].add_patch(patches.Rectangle((bb_s[0], bb_s[1]), bb_s[2] - bb_s[0], bb_s[3] - bb_s[1], linewidth=1.8, edgecolor="#FFE600", facecolor="none"))
            else:
                axes[c].add_patch(patches.Rectangle((bb_s[0] - x0, bb_s[1] - y0), bb_s[2] - bb_s[0], bb_s[3] - bb_s[1], linewidth=1.8, edgecolor="#FFE600", facecolor="none", linestyle="--"))
            badge(axes[c], btxt, bg=bcol, fs=9.8)
            axes[c].set_title(ttl, fontsize=10.8, fontweight="bold", pad=6)
            axes[c].set_xticks([]); axes[c].set_yticks([])
        fig.tight_layout(pad=0.45)
        fig.savefig(out_dir / "fig_s_tiny_box.pdf")
        fig.savefig(out_dir / "fig_s_tiny_box.png", dpi=220)
        plt.close(fig)

    print("Generated all 8 single-purpose GPU visual figures in", out_dir)


if __name__ == "__main__":
    main()
