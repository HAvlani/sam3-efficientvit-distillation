"""Generate CVPR/NeurIPS-style qualitative example figures, zoomed boundary insets, PCA feature maps,
PTQ-vs-QAT visual mask comparisons, and failure-mode analyses directly from real checkpoints on ORCD."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from datasets_zip import COCOZipValDataset, HQSegZipDataset, decode_coco_ann_mask, index_hqseg_zip_splits
from metrics import InteractiveClicker, compute_boundary_iou, compute_iou, mask_to_bbox_xyxy
from models_wrapper import EfficientViTSamWrapper, SAM3TeacherWrapper
from tinyml_models import fuse_conv_bn_in_efficientvit, quantize_sam_model, register_tiny_sam_models

# Academic publication typography (Times/STIX serif, TrueType embedded fonts)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
})


def load_unpacked_qat_wrapper(
    model_type: str, float_ckpt: Path, packed_ckpt: Path, repos_dir: Path, group_size: int = 32
) -> EfficientViTSamWrapper:
    """Reconstruct exact quantized model weights from bit-packed `qat_*.pt` checkpoint."""
    from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor

    w = EfficientViTSamWrapper(model_type, float_ckpt, repos_dir=repos_dir, device="cpu")
    fused, _ = fuse_conv_bn_in_efficientvit(w.model)
    payload = torch.load(packed_ckpt, map_location="cpu", weights_only=False)
    tensors = payload["tensors"]

    for name, mod in fused.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            k8 = f"{name}.weight.int8"
            k4 = f"{name}.weight.int4_packed"
            if k8 in tensors:
                qw = tensors[k8].float()
                sc = tensors[f"{name}.weight.scale"].float()
                dq = (qw.view(qw.shape[0], -1) * sc[:, None]).view_as(mod.weight.data)
                mod.weight.data.copy_(dq.to(mod.weight.dtype))
            elif k4 in tensors:
                pk = tensors[k4]
                sc = tensors[f"{name}.weight.scale"].float()
                hi = ((pk >> 4) & 0x0F).to(torch.int8) - 8
                lo = (pk & 0x0F).to(torch.int8) - 8
                q = torch.stack([hi, lo], dim=1).reshape(-1).float()
                n_groups = sc.numel()
                q = q[: n_groups * group_size].view(n_groups, group_size)
                dq_flat = (q * sc[:, None]).reshape(-1)[: mod.weight.numel()]
                mod.weight.data.copy_(dq_flat.view_as(mod.weight.data).to(mod.weight.dtype))
            kb = f"{name}.bias.fp16"
            if mod.bias is not None and kb in tensors:
                mod.bias.data.copy_(tensors[kb].to(mod.bias.dtype))

    fused = fused.cuda().eval()
    w.device = "cuda"
    w.model = fused
    w.predictor = EfficientViTSamPredictor(fused)
    return w


def load_ptq_w4a8_wrapper(model_type: str, float_ckpt: Path, repos_dir: Path) -> EfficientViTSamWrapper:
    from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor

    w = EfficientViTSamWrapper(model_type, float_ckpt, repos_dir=repos_dir, device="cpu")
    qm, _ = quantize_sam_model(w.model, mode="w4a8", group_size=64, quant_activations=True)
    qm = qm.cuda().eval()
    w.device = "cuda"
    w.model = qm
    w.predictor = EfficientViTSamPredictor(qm)
    return w


def render_mask_contour(
    rgb: np.ndarray,
    mask: np.ndarray,
    fill_rgb: tuple[int, int, int] = (30, 120, 225),
    contour_rgb: tuple[int, int, int] = (255, 255, 255),
    alpha: float = 0.46,
    thickness: int = 2,
) -> np.ndarray:
    """CVPR-style mask overlay with clean interior tint and crisp anti-aliased boundary contour."""
    canvas = rgb.astype(np.float32).copy()
    m = mask.astype(bool)
    if np.any(m):
        canvas[m] = (1.0 - alpha) * canvas[m] + alpha * np.array(fill_rgb, dtype=np.float32)
    out = np.clip(canvas, 0, 255).astype(np.uint8)
    if np.any(m):
        m_u8 = (m.astype(np.uint8)) * 255
        contours, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, contour_rgb, thickness=thickness, lineType=cv2.LINE_AA)
    return out


def draw_badge(ax: plt.Axes, text: str, bg: str = "#0B2545", loc: str = "bottom_left") -> None:
    x, y, va = (0.03, 0.05, "bottom") if loc == "bottom_left" else (0.03, 0.94, "top")
    ax.text(
        x, y, text, transform=ax.transAxes, fontsize=8.2, color="white", fontweight="bold",
        va=va, ha="left",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=bg, edgecolor="white", linewidth=0.6, alpha=0.88),
    )


def draw_click_star(ax: plt.Axes, xy: tuple[float, float] | np.ndarray, sz: float = 85) -> None:
    ax.scatter([xy[0]], [xy[1]], c="#FFE600", s=sz, marker="*", edgecolors="#B80000", linewidths=0.9, zorder=6)


def compute_joint_pca_rgb(feat_list: list[torch.Tensor], valid_hw: tuple[int, int]) -> list[np.ndarray]:
    """Compute per-feature-map 3-component PCA normalized to RGB [0, 1] over the valid unpadded region."""
    fh, fw = valid_hw
    outs = []
    for f in feat_list:
        # f: (256, H, W)
        crop = f[:, :fh, :fw].float()
        c, h, w = crop.shape
        x = crop.reshape(c, -1).T  # (N, 256)
        x = x - x.mean(dim=0, keepdim=True)
        # SVD PCA
        u, s, vt = torch.linalg.svd(x, full_matrices=False)
        proj = u[:, :3] * s[:3]
        # Deterministic sign convention (positive skewness / top-left anchor)
        for k in range(3):
            if proj[:, k].sum() < 0:
                proj[:, k] = -proj[:, k]
        p_min = proj.quantile(0.02, dim=0, keepdim=True)
        p_max = proj.quantile(0.98, dim=0, keepdim=True)
        rgb = ((proj - p_min) / (p_max - p_min + 1e-6)).clamp(0.0, 1.0).reshape(h, w, 3).cpu().numpy()
        outs.append(rgb)
    return outs


def find_interesting_crop_box(gt: np.ndarray, pad_frac: float = 0.22) -> tuple[int, int, int, int]:
    """Find a tight high-detail sub-crop (e.g. antennae, head, thin tip) using morphological skeleton/boundary."""
    h, w = gt.shape
    m_u8 = gt.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    opened = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, kernel)
    thin_part = (m_u8 > 0) & (opened == 0)
    ys, xs = np.nonzero(thin_part if np.count_nonzero(thin_part) >= 40 else m_u8)
    # Center around the highest-density thin structure region
    cy = int(np.percentile(ys, 30))
    cx = int(np.median(xs))
    side = int(max(96, min(h, w) * 0.36))
    x0 = max(0, min(w - side, cx - side // 2))
    y0 = max(0, min(h - side, cy - side // 2))
    return x0, y0, min(w, x0 + side), min(h, y0 + side)


def main() -> None:
    data_dir = Path("/home/harshila/orcd/pool/tinyml_sam3")
    repos_dir = Path("/home/harshila/tinyml_sam3/repos")
    ckpt_dir = data_dir / "checkpoints"
    out_dir = data_dir / "results" / "academic_figs"
    out_dir.mkdir(parents=True, exist_ok=True)

    register_tiny_sam_models(repos_dir)

    print("Loading models on GPU...")
    m_base = EfficientViTSamWrapper("efficientvit-sam-l0", ckpt_dir / "efficientvit_sam_l0.pt", repos_dir=repos_dir)
    m_feat = EfficientViTSamWrapper("efficientvit-sam-l0", ckpt_dir / "feat_kd_l0" / "feat_kd_best.pt", repos_dir=repos_dir)
    m_ours = EfficientViTSamWrapper("efficientvit-sam-l0", ckpt_dir / "dereg_kd_l0" / "dereg_kd_best.pt", repos_dir=repos_dir)
    m_ptq4 = load_ptq_w4a8_wrapper("efficientvit-sam-l0", ckpt_dir / "dereg_kd_l0" / "dereg_kd_best.pt", repos_dir)
    m_qat4 = load_unpacked_qat_wrapper(
        "efficientvit-sam-l0",
        ckpt_dir / "dereg_kd_l0" / "dereg_kd_best.pt",
        ckpt_dir / "compressed" / "qat_w4_l0.pt",
        repos_dir,
    )
    m_b0_4 = load_unpacked_qat_wrapper(
        "efficientvit-sam-b0",
        ckpt_dir / "dereg_kd_b0" / "dereg_kd_best.pt",
        ckpt_dir / "compressed" / "qat_w4_b0.pt",
        repos_dir,
    )
    m_sam3 = SAM3TeacherWrapper(ckpt_dir / "sam3.pt", repos_dir=repos_dir)

    # Index datasets
    coco_ds = COCOZipValDataset(
        val_zip_path=data_dir / "datasets" / "val2017.zip",
        instances_json_path=data_dir / "datasets" / "annotations" / "instances_val2017.json",
        vitdet_json_path=data_dir / "datasets" / "coco_vitdet.json",
        max_images=140,
    )
    splits = index_hqseg_zip_splits(
        data_dir / "datasets" / "DIS5K.zip",
        data_dir / "datasets" / "thin_object_detection.zip",
        None,
    )

    # -------------------------------------------------------------------------
    # Scan COCO candidates (1-click ambiguity + Step 1 collapse + crowded small boxes)
    # -------------------------------------------------------------------------
    print("Scanning COCO 2017 val examples...")
    coco_wins = []
    small_box_cases = []
    pca_candidates = []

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
        z_t = m_sam3.set_image(rgb)  # (1, 256, 72, 72)

        # Check multi-small-object box case
        small_anns = [a for a in item["anns"] if 120 <= a.get("area", 0) <= 1100 and not a.get("iscrowd", 0)]
        if len(small_anns) >= 3 and len(small_box_cases) < 6:
            gt_union = np.zeros((h, w), dtype=bool)
            pb_union = np.zeros((h, w), dtype=bool)
            po_union = np.zeros((h, w), dtype=bool)
            boxes_drawn = []
            for sa in small_anns[:5]:
                gm = decode_coco_ann_mask(sa, h, w)
                if gm is None or not np.any(gm):
                    continue
                bb = mask_to_bbox_xyxy(gm)
                if bb is None:
                    continue
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
                    pb_s, _ = m_base.predict_box(bb, multimask_output=True)
                    po_s, _ = m_ours.predict_box(bb, multimask_output=True)
                gt_union |= gm
                pb_union |= pb_s
                po_union |= po_s
                boxes_drawn.append(bb)
            if len(boxes_drawn) >= 3:
                ib_s = compute_iou(pb_union, gt_union)
                io_s = compute_iou(po_union, gt_union)
                if ib_s - io_s >= 8.0 and ib_s >= 60.0:
                    small_box_cases.append((ib_s - io_s, rgb, gt_union, pb_union, po_union, boxes_drawn, ib_s, io_s))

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
                if len(pca_candidates) < 4 and h >= 360 and w >= 480:
                    scale = 64.0 / float(max(h, w))
                    fh, fw = max(8, int(round(h * scale))), max(8, int(round(w * scale)))
                    zt_64 = torch.nn.functional.interpolate(z_t.float(), size=(fh, fw), mode="bilinear", align_corners=False)[0]
                    # Pad zt_64 to 64x64 to match fhw slicing
                    zt_pad = torch.zeros((256, 64, 64), device=zt_64.device)
                    zt_pad[:, :fh, :fw] = zt_64
                    pca_candidates.append((
                        rgb, gt, coords[0],
                        m_base.predictor.features[0].detach().float().cpu(),
                        zt_pad.detach().float().cpu(),
                        m_ours.predictor.features[0].detach().float().cpu(),
                        (fh, fw), pf, po, ifeat, io,
                    ))
                break

    coco_wins.sort(key=lambda x: x[0], reverse=True)
    small_box_cases.sort(key=lambda x: x[0], reverse=True)

    # -------------------------------------------------------------------------
    # Scan HQSeg-44K (Thin structures + Quantization + DIS-VD Teacher Failure)
    # -------------------------------------------------------------------------
    print("Scanning HQSeg-44K splits...")
    hq_pool = (
        [("COIFT", p) for p in splits.get("COIFT", [])[:35]]
        + [("ThinObject-5K", p) for p in splits.get("ThinObject5K-TE", [])[:45]]
        + [("DIS-VD", p) for p in splits.get("DIS-VD", [])[:55]]
    )
    thin_wins_by_split: dict[str, list[Any]] = {"COIFT": [], "ThinObject-5K": [], "DIS-VD": []}
    quant_examples = []
    dis_teacher_fails = []

    for split_name, pair in hq_pool:
        sub_ds = HQSegZipDataset([pair])
        item = sub_ds[0]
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

        bb_iou = compute_boundary_iou(pb, gt)
        bo_iou = compute_boundary_iou(po, gt)
        bt_iou = compute_boundary_iou(pt, gt)
        ib_m, io_m, it_m = compute_iou(pb, gt), compute_iou(po, gt), compute_iou(pt, gt)

        if bt_iou >= 62.0 and bo_iou >= 68.0 and (bo_iou - bb_iou) >= 22.0:
            thin_wins_by_split[split_name].append((bo_iou - bb_iou, split_name, rgb, gt, coords[0], pb, po, pt, bb_iou, bo_iou, bt_iou))

        # Check DIS-VD teacher failure where filtered student succeeds!
        if split_name == "DIS-VD" and it_m <= 28.0 and io_m >= 68.0 and (io_m - it_m) >= 42.0:
            dis_teacher_fails.append((io_m - it_m, rgb, gt, coords[0], pb, pt, po, ib_m, it_m, io_m))

        # Check Quantization comparison candidate (high float score, collapsed PTQ, recovered QAT + B0)
        if len(quant_examples) < 6 and io_m >= 84.0:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
                m_ptq4.set_image(rgb)
                p_ptq, _ = m_ptq4.predict_points(coords, labels, multimask_output=True)
                m_qat4.set_image(rgb)
                p_qat, _ = m_qat4.predict_points(coords, labels, multimask_output=True)
                m_b0_4.set_image(rgb)
                p_b0, _ = m_b0_4.predict_points(coords, labels, multimask_output=True)
            i_ptq, i_qat, i_b0 = compute_iou(p_ptq, gt), compute_iou(p_qat, gt), compute_iou(p_b0, gt)
            if i_ptq <= 25.0 and i_qat >= 82.0 and i_b0 >= 72.0:
                quant_examples.append((i_qat - i_ptq, split_name, rgb, gt, coords[0], po, p_ptq, p_qat, p_b0, io_m, i_ptq, i_qat, i_b0))

    for k in thin_wins_by_split:
        thin_wins_by_split[k].sort(key=lambda x: x[0], reverse=True)
    dis_teacher_fails.sort(key=lambda x: x[0], reverse=True)
    quant_examples.sort(key=lambda x: x[0], reverse=True)

    # Pick diverse thin examples across splits
    thin_picked = []
    for sp_k in ["COIFT", "ThinObject-5K", "DIS-VD"]:
        if thin_wins_by_split[sp_k]:
            thin_picked.append(thin_wins_by_split[sp_k][0])
    for sp_k in ["ThinObject-5K", "COIFT", "DIS-VD"]:
        for item_cand in thin_wins_by_split[sp_k][1:]:
            if len(thin_picked) < 3:
                thin_picked.append(item_cand)

    # =========================================================================
    # FIGURE 1: Concrete Motivation Teaser (2 rows x 4 cols: COCO ambiguity + Thin structure)
    # =========================================================================
    if coco_wins and thin_picked:
        fig, axes = plt.subplots(2, 4, figsize=(11.2, 5.1))
        # Row 0: COCO Whole-Object Disambiguation
        _, rgb0, gt0, pt0, pb0, _, po0, pt_t0, ib0, _, io0, it0 = coco_wins[0]
        r0_imgs = [
            (render_mask_contour(rgb0, gt0, (40, 180, 99), (255, 255, 255), 0.35), "1-Click + GT Mask", "#1E8449"),
            (render_mask_contour(rgb0, pb0, (217, 95, 2), (255, 255, 255), 0.50), f"IoU: {ib0:.1f}% (Part Error)", "#A04000"),
            (render_mask_contour(rgb0, pt_t0, (142, 68, 173), (255, 255, 255), 0.48), f"IoU: {it0:.1f}% (48 img/s)", "#6C3483"),
            (render_mask_contour(rgb0, po0, (19, 100, 196), (255, 255, 255), 0.48), f"IoU: {io0:.1f}% (762 img/s)", "#0B2545"),
        ]
        titles_top = [
            "Input + Single Click",
            "EfficientViT-SAM-L0 (SAM 1)",
            "SAM 3 Teacher (3.45 GB)",
            "Ours (SAM 3 Distilled L0)",
        ]
        for c, (im, btxt, bcol) in enumerate(r0_imgs):
            axes[0, c].imshow(im)
            draw_click_star(axes[0, c], pt0)
            draw_badge(axes[0, c], btxt, bg=bcol)
            axes[0, c].set_title(titles_top[c], fontsize=9.8, fontweight="bold", pad=5)
            axes[0, c].set_xticks([]); axes[0, c].set_yticks([])
        axes[0, 0].set_ylabel("Part vs. Whole\n(COCO 2017)", fontsize=9.5, fontweight="bold")

        # Row 1: Thin Structure Boundary Precision
        _, sp1, rgb1, gt1, pt1, pb1, po1, pt_t1, bb1, bo1, bt1 = thin_picked[0]
        r1_imgs = [
            (render_mask_contour(rgb1, gt1, (40, 180, 99), (255, 255, 255), 0.35), f"{sp1} GT", "#1E8449"),
            (render_mask_contour(rgb1, pb1, (217, 95, 2), (255, 255, 255), 0.50), f"BIoU: {bb1:.1f}% (Missed Thin)", "#A04000"),
            (render_mask_contour(rgb1, pt_t1, (142, 68, 173), (255, 255, 255), 0.48), f"BIoU: {bt1:.1f}%", "#6C3483"),
            (render_mask_contour(rgb1, po1, (19, 100, 196), (255, 255, 255), 0.48), f"BIoU: {bo1:.1f}% (+{bo1-bb1:.1f})", "#0B2545"),
        ]
        for c, (im, btxt, bcol) in enumerate(r1_imgs):
            axes[1, c].imshow(im)
            draw_click_star(axes[1, c], pt1)
            draw_badge(axes[1, c], btxt, bg=bcol)
            axes[1, c].set_xticks([]); axes[1, c].set_yticks([])
        axes[1, 0].set_ylabel("Thin Boundaries\n(HQSeg-44K)", fontsize=9.5, fontweight="bold")

        fig.tight_layout(pad=0.55)
        fig.savefig(out_dir / "fig_motivation_teaser.pdf")
        fig.savefig(out_dir / "fig_motivation_teaser.png", dpi=220)
        plt.close(fig)

    # =========================================================================
    # FIGURE 2: PCA Feature Map Visualization + Step 1 Frozen-Decoder Collapse
    # =========================================================================
    if len(pca_candidates) >= 2:
        fig, axes = plt.subplots(2, 6, figsize=(13.2, 4.5))
        col_hdrs = [
            "Input Image\n+ 1-Click Prompt",
            "SAM 1 Student\nFeatures (PCA)",
            "SAM 3 Teacher\nFeatures (PCA)",
            "Ours Distilled\nFeatures (PCA)",
            "Step 1 Only Mask\n(Frozen SAM 1 Dec.)",
            "Step 2 Full Mask\n(Aligned Dec., Ours)",
        ]
        for r in range(2):
            rgb_p, gt_p, pt_p, f_base, f_sam3, f_ours, fhw, pf_p, po_p, if_p, io_p = pca_candidates[r]
            pca_b, pca_t, pca_o = compute_joint_pca_rgb([f_base, f_sam3, f_ours], fhw)
            axes[r, 0].imshow(rgb_p)
            draw_click_star(axes[r, 0], pt_p, sz=75)
            axes[r, 1].imshow(pca_b, interpolation="nearest")
            axes[r, 2].imshow(pca_t, interpolation="nearest")
            axes[r, 3].imshow(pca_o, interpolation="nearest")
            axes[r, 4].imshow(render_mask_contour(rgb_p, pf_p, (214, 39, 40), (255, 255, 255), 0.52))
            draw_click_star(axes[r, 4], pt_p, sz=65)
            draw_badge(axes[r, 4], f"IoU: {if_p:.1f}%", bg="#922B21")
            axes[r, 5].imshow(render_mask_contour(rgb_p, po_p, (19, 100, 196), (255, 255, 255), 0.48))
            draw_click_star(axes[r, 5], pt_p, sz=65)
            draw_badge(axes[r, 5], f"IoU: {io_p:.1f}%", bg="#0B2545")
            for c in range(6):
                axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
                if r == 0:
                    axes[r, c].set_title(col_hdrs[c], fontsize=9.0, fontweight="bold", pad=5)
        fig.tight_layout(pad=0.5)
        fig.savefig(out_dir / "fig_pca_features.pdf")
        fig.savefig(out_dir / "fig_pca_features.png", dpi=220)
        plt.close(fig)

    # =========================================================================
    # FIGURE 3: Full-Slide COCO 1-Click Ambiguity Gallery (3 rows x 5 cols)
    # =========================================================================
    if len(coco_wins) >= 3:
        fig, axes = plt.subplots(3, 5, figsize=(12.6, 6.2))
        hdrs = [
            "Input + Click & GT",
            "SAM 1 Pretrained (L0)",
            "Step 1 Only (Feat KD)",
            "Ours (SAM 3 KD, L0)",
            "SAM 3 Teacher",
        ]
        for r in range(3):
            gain, rgb, gt, pt, pb, pf, po, pt_t, ib, ifeat, io, it = coco_wins[r]
            panels = [
                (render_mask_contour(rgb, gt, (40, 180, 99), (255, 255, 255), 0.35), "Ground Truth", "#1E8449"),
                (render_mask_contour(rgb, pb, (217, 95, 2), (255, 255, 255), 0.50), f"IoU: {ib:.1f}%", "#A04000"),
                (render_mask_contour(rgb, pf, (192, 57, 43), (255, 255, 255), 0.50), f"IoU: {ifeat:.1f}%", "#7B241C"),
                (render_mask_contour(rgb, po, (19, 100, 196), (255, 255, 255), 0.48), f"IoU: {io:.1f}% (+{gain:.1f})", "#0B2545"),
                (render_mask_contour(rgb, pt_t, (142, 68, 173), (255, 255, 255), 0.48), f"IoU: {it:.1f}%", "#6C3483"),
            ]
            for c, (im, btxt, bcol) in enumerate(panels):
                axes[r, c].imshow(im)
                draw_click_star(axes[r, c], pt, sz=70)
                draw_badge(axes[r, c], btxt, bg=bcol)
                axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
                if r == 0:
                    axes[r, c].set_title(hdrs[c], fontsize=9.6, fontweight="bold", pad=5)
        fig.tight_layout(pad=0.45)
        fig.savefig(out_dir / "fig_coco_examples.pdf")
        fig.savefig(out_dir / "fig_coco_examples.png", dpi=220)
        plt.close(fig)

    # =========================================================================
    # FIGURE 4: HQSeg-44K Thin Structures with 3x Magnified Boundary Crop Insets!
    # =========================================================================
    if len(thin_picked) >= 3:
        fig, axes = plt.subplots(3, 5, figsize=(12.8, 6.2))
        hdrs = [
            "Input + Crop Region",
            "SAM 1 Pretrained (L0)",
            "Ours (SAM 3 KD, L0)",
            "Zoomed Crop: SAM 1",
            "Zoomed Crop: Ours",
        ]
        for r in range(3):
            gain, sp_name, rgb, gt, pt, pb, po, pt_t, bb, bo, bt = thin_picked[r]
            x0, y0, x1, y1 = find_interesting_crop_box(gt)
            im_in = render_mask_contour(rgb, gt, (40, 180, 99), (255, 255, 255), 0.30, thickness=1)
            im_b = render_mask_contour(rgb, pb, (217, 95, 2), (255, 255, 255), 0.48, thickness=2)
            im_o = render_mask_contour(rgb, po, (19, 100, 196), (255, 255, 255), 0.48, thickness=2)

            axes[r, 0].imshow(im_in)
            draw_click_star(axes[r, 0], pt, sz=70)
            rect = patches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=1.6, edgecolor="#FFE600", facecolor="none", linestyle="--")
            axes[r, 0].add_patch(rect)
            draw_badge(axes[r, 0], f"{sp_name}", bg="#1E8449")

            axes[r, 1].imshow(im_b)
            draw_click_star(axes[r, 1], pt, sz=65)
            draw_badge(axes[r, 1], f"BIoU: {bb:.1f}%", bg="#A04000")

            axes[r, 2].imshow(im_o)
            draw_click_star(axes[r, 2], pt, sz=65)
            draw_badge(axes[r, 2], f"BIoU: {bo:.1f}% (+{gain:.1f})", bg="#0B2545")

            # Zoomed crops with GT contour overlaid in dashed green/yellow vs predicted mask
            crop_b = im_b[y0:y1, x0:x1]
            crop_o = im_o[y0:y1, x0:x1]
            axes[r, 3].imshow(crop_b)
            draw_badge(axes[r, 3], "Coarse / Missing", bg="#A04000", loc="top_left")
            for sp_ax in axes[r, 3].spines.values():
                sp_ax.set_edgecolor("#FFE600"); sp_ax.set_linewidth(1.8)

            axes[r, 4].imshow(crop_o)
            draw_badge(axes[r, 4], "Sharp Boundary", bg="#0B2545", loc="top_left")
            for sp_ax in axes[r, 4].spines.values():
                sp_ax.set_edgecolor("#FFE600"); sp_ax.set_linewidth(1.8)

            for c in range(5):
                axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
                if r == 0:
                    axes[r, c].set_title(hdrs[c], fontsize=9.6, fontweight="bold", pad=5)
        fig.tight_layout(pad=0.45)
        fig.savefig(out_dir / "fig_thin_zoom_examples.pdf")
        fig.savefig(out_dir / "fig_thin_zoom_examples.png", dpi=220)
        plt.close(fig)

    # =========================================================================
    # FIGURE 5: Visual Quantization Comparison (Float vs 4-bit PTQ Collapse vs 4-bit QAT vs 4.7MB B0)
    # =========================================================================
    if len(quant_examples) >= 2:
        fig, axes = plt.subplots(2, 5, figsize=(12.6, 4.4))
        hdrs = [
            "Input + 1-Click",
            "Ours Float L0\n(133 MB, 762 img/s)",
            "Post-Training 4-bit\n(18 MB, Collapsed)",
            "Ours 4-bit QAT L0\n(21 MB, Recovered)",
            "Ours-Tiny B0 4-bit\n(4.7 MB, 2,114 img/s)",
        ]
        for r in range(2):
            _, sp_n, rgb, gt, pt, p_fl, p_ptq, p_qat, p_b0, i_fl, i_ptq, i_qat, i_b0 = quant_examples[r]
            row_p = [
                (render_mask_contour(rgb, gt, (40, 180, 99), (255, 255, 255), 0.32), f"{sp_n} GT", "#1E8449"),
                (render_mask_contour(rgb, p_fl, (19, 100, 196), (255, 255, 255), 0.48), f"IoU: {i_fl:.1f}%", "#0B2545"),
                (render_mask_contour(rgb, p_ptq, (214, 39, 40), (255, 255, 255), 0.52), f"IoU: {i_ptq:.1f}%", "#922B21"),
                (render_mask_contour(rgb, p_qat, (19, 100, 196), (255, 255, 255), 0.48), f"IoU: {i_qat:.1f}%", "#0B2545"),
                (render_mask_contour(rgb, p_b0, (106, 81, 163), (255, 255, 255), 0.48), f"IoU: {i_b0:.1f}%", "#4A235A"),
            ]
            for c, (im, btxt, bcol) in enumerate(row_p):
                axes[r, c].imshow(im)
                draw_click_star(axes[r, c], pt, sz=65)
                draw_badge(axes[r, c], btxt, bg=bcol)
                axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
                if r == 0:
                    axes[r, c].set_title(hdrs[c], fontsize=9.1, fontweight="bold", pad=5)
        fig.tight_layout(pad=0.45)
        fig.savefig(out_dir / "fig_quantization_visual.pdf")
        fig.savefig(out_dir / "fig_quantization_visual.png", dpi=220)
        plt.close(fig)

    # =========================================================================
    # FIGURE 6: Failure Modes & Teacher Noise Analysis (DIS-VD Wireframe + Small COCO Boxes)
    # =========================================================================
    if dis_teacher_fails and small_box_cases:
        fig, axes = plt.subplots(2, 4, figsize=(11.6, 5.0))
        # Row 0: DIS-VD Teacher Failure where Confidence Filtering Recovers Whole Object
        _, rgb_d, gt_d, pt_d, pb_d, pt_td, po_d, ib_d, it_d, io_d = dis_teacher_fails[0]
        d_panels = [
            (render_mask_contour(rgb_d, gt_d, (40, 180, 99), (255, 255, 255), 0.35), "DIS-VD GT Mesh", "#1E8449", "Input + 1-Click (DIS-VD)"),
            (render_mask_contour(rgb_d, pt_td, (214, 39, 40), (255, 255, 255), 0.54), f"SAM 3 IoU: {it_d:.1f}%", "#922B21", "SAM 3 Teacher (1 Wire Only)"),
            (render_mask_contour(rgb_d, pb_d, (217, 95, 2), (255, 255, 255), 0.50), f"SAM 1 IoU: {ib_d:.1f}%", "#A04000", "SAM 1 Pretrained (L0)"),
            (render_mask_contour(rgb_d, po_d, (19, 100, 196), (255, 255, 255), 0.48), f"Ours IoU: {io_d:.1f}%", "#0B2545", "Ours (Filtered Teacher)"),
        ]
        for c, (im, btxt, bcol, thdr) in enumerate(d_panels):
            axes[0, c].imshow(im)
            draw_click_star(axes[0, c], pt_d, sz=70)
            draw_badge(axes[0, c], btxt, bg=bcol)
            axes[0, c].set_title(thdr, fontsize=9.2, fontweight="bold", pad=4)
            axes[0, c].set_xticks([]); axes[0, c].set_yticks([])
        axes[0, 0].set_ylabel("(a) Teacher Wire\nBias Fixed", fontsize=9.2, fontweight="bold")

        # Row 1: Small Crowded COCO Boxes (50K 512^2 vs 11M SA-1B 1024^2 Trade-Off)
        _, rgb_s, gt_s, pb_s, po_s, bboxes_s, ib_s, io_s = small_box_cases[0]
        # Zoom crop around the small boxes so the audience sees them clearly!
        bx0 = int(max(0, min(b[0] for b in bboxes_s) - 45))
        by0 = int(max(0, min(b[1] for b in bboxes_s) - 45))
        bx1 = int(min(rgb_s.shape[1], max(b[2] for b in bboxes_s) + 45))
        by1 = int(min(rgb_s.shape[0], max(b[3] for b in bboxes_s) + 45))

        s_panels = [
            (rgb_s, f"{len(bboxes_s)} Small Boxes", "#334155", "Full Scene + Box Prompts"),
            (render_mask_contour(rgb_s, gt_s, (40, 180, 99), (255, 255, 255), 0.42)[by0:by1, bx0:bx1], "Zoomed GT", "#1E8449", "Zoomed Small-Object GT"),
            (render_mask_contour(rgb_s, pb_s, (40, 140, 99), (255, 255, 255), 0.48)[by0:by1, bx0:bx1], f"11M SA-1B IoU: {ib_s:.1f}%", "#1E8449", "SAM 1 L0 (11M SA-1B)"),
            (render_mask_contour(rgb_s, po_s, (217, 95, 2), (255, 255, 255), 0.48)[by0:by1, bx0:bx1], f"50K 512² IoU: {io_s:.1f}%", "#A04000", "Ours L0 (50K Subset)"),
        ]
        for c, (im, btxt, bcol, thdr) in enumerate(s_panels):
            axes[1, c].imshow(im)
            if c == 0:
                for bb in bboxes_s:
                    r_patch = patches.Rectangle((bb[0], bb[1]), bb[2] - bb[0], bb[3] - bb[1], linewidth=1.3, edgecolor="#FFE600", facecolor="none")
                    axes[1, c].add_patch(r_patch)
            draw_badge(axes[1, c], btxt, bg=bcol)
            axes[1, c].set_title(thdr, fontsize=9.2, fontweight="bold", pad=4)
            axes[1, c].set_xticks([]); axes[1, c].set_yticks([])
        axes[1, 0].set_ylabel("(b) Small-Object\nScale Limitation", fontsize=9.2, fontweight="bold")

        fig.tight_layout(pad=0.55)
        fig.savefig(out_dir / "fig_failure_and_tradeoffs.pdf")
        fig.savefig(out_dir / "fig_failure_and_tradeoffs.png", dpi=220)
        plt.close(fig)

    print("Successfully generated all academic qualitative & feature-map figures in", out_dir)


if __name__ == "__main__":
    main()
