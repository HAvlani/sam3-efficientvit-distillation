#!/usr/bin/env python3
"""Minimal Single-Screen Demo for EfficientViT-SAM3 (136M, 260 MB BF16, 1024x1024).

One clean canvas: click, box, or type on any photo (or tap one of 5 visual examples) to see
EfficientViT-SAM3 live side-by-side against EfficientViT-SAM-L1 (SAM-1, 48M) or ConvNeXt-SAM3 (186M).

Usage:
  python demo.py                                                   # Launch live demo on :7860
  python demo.py --self-test                                       # Verify all modes on current device
  python demo.py --showcase --out docs/figs/fig_demo_showcase.png  # Export 2x3 comparative card
"""
import argparse
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
EXAMPLES_DIR = ROOT_DIR / "examples"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from model import (  # noqa: E402
    DEFAULT_RELEASE_CKPT_NAME,
    SAM3StudentPredictor,
    _patch_sam3_device_portability,
    ensure_repo_paths,
)

EVIT_SAM_L1_URL = "https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/efficientvit_sam_l1.pt"
DEFAULT_THRESHOLD = 0.50

PALETTE_RGB = [
    (34, 118, 224),   # blue
    (234, 114, 34),   # orange
    (36, 174, 104),   # green
    (216, 56, 62),    # red
    (138, 74, 210),   # purple
    (16, 166, 176),   # teal
    (224, 172, 24),   # gold
    (204, 62, 148),   # magenta
]

SCENES = [
    {
        "file": "bed_part_trap.jpg",
        "caption": "Bed · 1-Click Ambiguity",
        "kind": "point",
        "pts": [[485.0, 298.0]],
        "lbls": [1],
    },
    {
        "file": "crowded_siblings.jpg",
        "caption": "Zebras · 1-Click Find All",
        "kind": "find_all",
        "pts": [[121.0, 203.0]],
        "lbls": [1],
    },
    {
        "file": "tabletop_exemplar.jpg",
        "caption": "Wine Glasses · 1-Box Exemplar",
        "kind": "box",
        "box": [0.0, 141.0, 130.0, 473.0],
    },
    {
        "file": "street_multiconcept.jpg",
        "caption": "City Street · Text Prompt",
        "kind": "text",
        "text": "bicycle, car, traffic light, umbrella",
    },
    {
        "file": "thin_structure.jpg",
        "caption": "Bike Frame · Thin Edges",
        "kind": "point",
        "pts": [[776.0, 563.0], [287.0, 670.0], [263.0, 181.0]],
        "lbls": [1, 0, 1],
    },
]


def sync_device(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def _img_sig(rgb: np.ndarray) -> tuple:
    return (rgb.shape, int(rgb[::16, ::16].sum()), int(rgb[0, 0, 0]))


def overlay_mask(
    rgb: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int] = (34, 118, 224),
    alpha: float = 0.48,
) -> np.ndarray:
    out = rgb.copy()
    m = mask.astype(bool)
    if not m.any():
        return out
    col = np.array(color, dtype=np.float32)
    out[m] = np.clip((1.0 - alpha) * out[m].astype(np.float32) + alpha * col, 0, 255).astype(np.uint8)
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (255, 255, 255), 2, lineType=cv2.LINE_AA)
    return out


def overlay_instances(
    rgb: np.ndarray,
    masks: np.ndarray,
    boxes: np.ndarray | None = None,
    scores: np.ndarray | None = None,
    labels: list[str] | None = None,
    draw_boxes: bool = True,
) -> np.ndarray:
    out = rgb.copy()
    for i in range(len(masks)):
        col = PALETTE_RGB[i % len(PALETTE_RGB)]
        out = overlay_mask(out, masks[i], color=col, alpha=0.45)
    if draw_boxes and boxes is not None:
        h, w = out.shape[:2]
        for i in range(len(boxes)):
            col = PALETTE_RGB[i % len(PALETTE_RGB)]
            x1, y1, x2, y2 = [int(round(v)) for v in boxes[i]]
            x1, y1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
            x2, y2 = max(0, min(w - 1, x2)), max(0, min(h - 1, y2))
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 2, lineType=cv2.LINE_AA)
            tag = ""
            if labels is not None and i < len(labels):
                tag = labels[i]
            if scores is not None and i < len(scores):
                tag = f"{tag} {scores[i]:.2f}".strip() if tag else f"#{i + 1} {scores[i]:.2f}"
            if tag:
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
                ty = max(th + 5, y1)
                cv2.rectangle(out, (x1, ty - th - 5), (min(w - 1, x1 + tw + 6), ty), col, -1)
                cv2.putText(out, tag, (x1 + 3, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def draw_click_markers(vis: np.ndarray, pts: list[list[float]], lbls: list[int]) -> np.ndarray:
    out = vis.copy()
    for (px, py), lb in zip(pts, lbls):
        col = (255, 225, 40) if lb == 1 else (235, 55, 55)
        cv2.circle(out, (int(round(px)), int(round(py))), 7, col, -1, lineType=cv2.LINE_AA)
        cv2.circle(out, (int(round(px)), int(round(py))), 7, (20, 20, 20), 2, lineType=cv2.LINE_AA)
    return out


def draw_box_outline(vis: np.ndarray, box_xyxy: list[float]) -> np.ndarray:
    out = vis.copy()
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    cv2.rectangle(out, (x1, y1), (x2, y2), (255, 225, 40), 3, lineType=cv2.LINE_AA)
    return out


def load_example_rgb(name: str) -> np.ndarray:
    p = EXAMPLES_DIR / name
    if p.exists():
        return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
    img = np.full((480, 640, 3), 240, dtype=np.uint8)
    cv2.circle(img, (200, 240), 70, (215, 65, 55), -1)
    cv2.circle(img, (440, 240), 70, (215, 65, 55), -1)
    return img


class EfficientViTSamL1Baseline:
    """Safe MPS/CUDA/CPU wrapper for MIT Han Lab's official EfficientViT-SAM-L1 (SAM-1, 48M)."""

    def __init__(self, ckpt_path: Path, repos_dir: Path, device: str):
        ensure_repo_paths(repos_dir)
        _patch_sam3_device_portability()
        if not ckpt_path.exists():
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = ckpt_path.with_suffix(".pt.download")
            print(f"[Baseline] Downloading EfficientViT-SAM-L1 (182 MB) -> {ckpt_path} ...", flush=True)
            try:
                urllib.request.urlretrieve(EVIT_SAM_L1_URL, str(tmp_p))
                os.replace(tmp_p, ckpt_path)
            except Exception as exc:
                if tmp_p.exists():
                    tmp_p.unlink()
                raise RuntimeError(f"Failed to download EfficientViT-SAM-L1: {exc}") from exc

        from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor
        from efficientvit.sam_model_zoo import create_efficientvit_sam_model

        self.device = device
        self.model = create_efficientvit_sam_model(
            "efficientvit-sam-l1", pretrained=True, weight_url=str(ckpt_path)
        ).to(device).eval()
        self.pred = EfficientViTSamPredictor(self.model)
        self._img_id = None

    def ensure_image(self, rgb: np.ndarray) -> float:
        sig = _img_sig(rgb)
        if self._img_id != sig:
            sync_device(self.device)
            t0 = time.perf_counter()
            self.pred.set_image(rgb)
            sync_device(self.device)
            self._img_id = sig
            return 1000.0 * (time.perf_counter() - t0)
        return 0.0

    @torch.inference_mode()
    def predict_points(self, pts: np.ndarray, lbls: np.ndarray) -> tuple[np.ndarray, float]:
        sync_device(self.device)
        t0 = time.perf_counter()
        low_res = None
        for step in range(len(pts)):
            mm = step == 0
            ms, sc, lr = self.pred.predict(
                point_coords=pts[: step + 1],
                point_labels=lbls[: step + 1],
                mask_input=low_res,
                multimask_output=mm,
            )
            best = int(np.argmax(sc)) if mm else 0
            mask = ms[best].astype(bool)
            low_res = lr[best : best + 1]
        sync_device(self.device)
        return mask, 1000.0 * (time.perf_counter() - t0)

    @torch.inference_mode()
    def predict_box(self, box_xyxy: np.ndarray) -> tuple[np.ndarray, float]:
        sync_device(self.device)
        t0 = time.perf_counter()
        ms, _, _ = self.pred.predict(box=box_xyxy, multimask_output=False)
        sync_device(self.device)
        return ms[0].astype(bool), 1000.0 * (time.perf_counter() - t0)


def run_self_test(
    ours: SAM3StudentPredictor,
    l1: EfficientViTSamL1Baseline | None,
    cnx: SAM3StudentPredictor | None,
) -> None:
    rgb_bed = load_example_rgb("bed_part_trap.jpg")
    pt_bed = np.array([[485.0, 298.0]], dtype=np.float32)
    lb_bed = np.array([1], dtype=np.int64)
    ours.set_image(rgb_bed)
    m_o, iou_o, _ = ours.predict_points(pt_bed, lb_bed, multimask_output=True)
    l1_px = -1
    if l1 is not None:
        l1.ensure_image(rgb_bed)
        m_l1, _ = l1.predict_points(pt_bed, lb_bed)
        l1_px = int(m_l1.sum())

    rgb_st = load_example_rgb("street_multiconcept.jpg")
    prompts = ["bicycle", "car", "traffic light", "umbrella"]
    ours.set_image(rgb_st)
    o_txt = ours.predict_text(prompts, threshold=DEFAULT_THRESHOLD)
    o_n = sum(len(o_txt[k]["masks"]) for k in prompts[:3])
    c_n = -1
    if cnx is not None:
        cnx.set_image(rgb_st)
        c_txt = cnx.predict_text(prompts, threshold=DEFAULT_THRESHOLD)
        c_n = sum(len(c_txt[k]["masks"]) for k in prompts[:3])

    rgb_tab = load_example_rgb("tabletop_exemplar.jpg")
    box_wg = np.array([0.0, 141.0, 130.0, 473.0], dtype=np.float32)
    ours.set_image(rgb_tab)
    o_ex = ours.predict_exemplar(box_wg, threshold=DEFAULT_THRESHOLD)

    assert m_o.sum() > 20000, f"Ours failed on bed_part_trap: {m_o.sum()} px"
    assert o_n >= 8 and not o_txt["umbrella"]["present"], "Ours failed street text grounding"
    assert len(o_ex["masks"]) >= 4, "Ours failed wine glass exemplar discovery"
    print(
        f"=== EfficientViT-SAM3 Minimal Demo Self-Test PASSED on `{ours.device}` ===\n"
        f"  1. Bed Click    : SAM-1 L1 = {l1_px} px vs. Ours = {int(m_o.sum())} px (IoU={iou_o:.2f})\n"
        f"  2. Street Text  : ConvNeXt-186M = {c_n} inst vs. Ours-136M = {o_n} inst ('umbrella' p={o_txt['umbrella']['presence_score']:.2f})\n"
        f"  3. Box Exemplar : SAM-1 L1 = 1 glass only vs. Ours-136M = {len(o_ex['masks'])} glasses"
    )


def generate_showcase_figure(
    ours: SAM3StudentPredictor,
    l1: EfficientViTSamL1Baseline | None,
    cnx: SAM3StudentPredictor | None,
    out_path: Path,
) -> None:
    """Export a clean 2x3 comparative showcase figure (Baseline top vs. Ours bottom)."""
    rgb_bed = load_example_rgb("bed_part_trap.jpg")
    pt_bed = np.array([[485.0, 298.0]], dtype=np.float32)
    lb_bed = np.array([1], dtype=np.int64)
    ours.set_image(rgb_bed)
    m_o_bed, _, _ = ours.predict_points(pt_bed, lb_bed, multimask_output=True)
    vis_o1 = draw_click_markers(overlay_mask(rgb_bed, m_o_bed, PALETTE_RGB[0]), pt_bed.tolist(), [1])
    if l1 is not None:
        l1.ensure_image(rgb_bed)
        m_l1_bed, _ = l1.predict_points(pt_bed, lb_bed)
        vis_b1 = draw_click_markers(overlay_mask(rgb_bed, m_l1_bed, PALETTE_RGB[1]), pt_bed.tolist(), [1])
        b1_sub = f"EfficientViT-SAM-L1 (SAM-1): {int(m_l1_bed.sum()):,} px (Part Trap)"
    else:
        vis_b1, b1_sub = draw_click_markers(rgb_bed, pt_bed.tolist(), [1]), "Input Click"

    rgb_st = load_example_rgb("street_multiconcept.jpg")
    prompts = ["bicycle", "car", "traffic light", "umbrella"]
    ours.set_image(rgb_st)
    o_txt = ours.predict_text(prompts, threshold=DEFAULT_THRESHOLD)

    def _render_txt(rgb_im, outs_dict):
        ms, bs, ss, ls = [], [], [], []
        for k in ["bicycle", "car", "traffic light"]:
            r = outs_dict[k]
            for j in range(len(r["masks"])):
                ms.append(r["masks"][j]); bs.append(r["boxes"][j]); ss.append(r["scores"][j]); ls.append(k)
        return (overlay_instances(rgb_im, np.stack(ms), np.stack(bs), np.array(ss), labels=ls) if ms else rgb_im.copy()), len(ms)

    vis_o2, n_o2 = _render_txt(rgb_st, o_txt)
    if cnx is not None:
        cnx.set_image(rgb_st)
        c_txt = cnx.predict_text(prompts, threshold=DEFAULT_THRESHOLD)
        vis_b2, n_b2 = _render_txt(rgb_st, c_txt)
        b2_sub = f"ConvNeXt-SAM3 (186M): {n_b2} inst ('umbrella' {c_txt['umbrella']['presence_score']:.2f})"
    else:
        vis_b2, b2_sub = rgb_st, "Input Street"

    rgb_tab = load_example_rgb("tabletop_exemplar.jpg")
    box_wg = np.array([0.0, 141.0, 130.0, 473.0], dtype=np.float32)
    ours.set_image(rgb_tab)
    o_ex = ours.predict_exemplar(box_wg, threshold=DEFAULT_THRESHOLD)
    vis_o3 = draw_box_outline(overlay_instances(rgb_tab, o_ex["masks"], o_ex["boxes"], o_ex["scores"], draw_boxes=True), box_wg.tolist())
    if l1 is not None:
        l1.ensure_image(rgb_tab)
        m_l1_bx, _ = l1.predict_box(box_wg)
        vis_b3 = draw_box_outline(overlay_mask(rgb_tab, m_l1_bx, PALETTE_RGB[1]), box_wg.tolist())
        b3_sub = "EfficientViT-SAM-L1 (SAM-1): 1 boxed glass only"
    else:
        vis_b3, b3_sub = rgb_tab, "Input Box"

    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.6), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    grid = [
        (0, 0, vis_b1, f"1. 1-Click Ambiguity\n{b1_sub}"),
        (0, 1, vis_b2, f"2. Open-Vocab Text\n{b2_sub}"),
        (0, 2, vis_b3, f"3. 1-Box Visual Exemplar\n{b3_sub}"),
        (1, 0, vis_o1, f"EfficientViT-SAM3 (Ours, 136M): {int(m_o_bed.sum()):,} px (Whole Bed)"),
        (1, 1, vis_o2, f"EfficientViT-SAM3 (Ours, 136M): {n_o2} inst ('umbrella' {o_txt['umbrella']['presence_score']:.2f})"),
        (1, 2, vis_o3, f"EfficientViT-SAM3 (Ours, 136M): {len(o_ex['masks'])} glasses discovered"),
    ]
    for r, c, im, ttl in grid:
        axes[r, c].imshow(im)
        axes[r, c].set_title(ttl, fontsize=10.2, fontweight="bold", color="#111827", pad=5)
        axes[r, c].axis("off")
    fig.suptitle(
        f"EfficientViT-SAM3 (136M, 260 MB) vs. Baselines — Live Outputs on {ours.device.upper()}",
        fontsize=12.5, fontweight="bold", color="#111827", y=0.99,
    )
    plt.tight_layout(pad=0.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    print(f"Saved 2x3 comparative showcase card -> {out_path}")


def launch_gradio(
    ours: SAM3StudentPredictor,
    l1: EfficientViTSamL1Baseline | None,
    cnx: SAM3StudentPredictor | None,
    server_port: int = 7860,
    share: bool = False,
) -> None:
    import gradio as gr

    cache_ours: dict[str, Any] = {"sig": None}
    cache_cnx: dict[str, Any] = {"sig": None}

    def _ensure_ours(rgb: np.ndarray) -> None:
        sig = _img_sig(rgb)
        if cache_ours["sig"] != sig:
            ours.set_image(rgb)
            cache_ours["sig"] = sig

    def _ensure_cnx(rgb: np.ndarray) -> None:
        if cnx is None:
            return
        sig = _img_sig(rgb)
        if cache_cnx["sig"] != sig:
            cnx.set_image(rgb)
            cache_cnx["sig"] = sig

    # ---- Core Execution Helpers (Return: prompt_vis, ours_vis, base_vis, ours_cap, base_cap) ----
    def _run_points(rgb: np.ndarray, pts: list[list[float]], lbls: list[int], find_all: bool = False):
        pts_np = np.array(pts, dtype=np.float32)
        lbl_np = np.array(lbls, dtype=np.int64)
        prompt_vis = draw_click_markers(rgb, pts, lbls)

        _ensure_ours(rgb)
        sync_device(ours.device)
        t0 = time.perf_counter()
        if find_all:
            cfa = ours.predict_click_find_all(pts_np[-1:], threshold=DEFAULT_THRESHOLD)
            sync_device(ours.device)
            ms_o = 1000.0 * (time.perf_counter() - t0)
            n_o = len(cfa["masks"])
            vis_o = overlay_instances(rgb, cfa["masks"], cfa["boxes"], cfa["scores"], draw_boxes=False) if n_o else rgb.copy()
            cap_o = f"**Ours (136M):** Found **{n_o} matching objects** from 1 click · `{ms_o:.0f} ms`"
        else:
            lr = None
            for step in range(len(pts_np)):
                mm = step == 0
                m_o, iou_o, lr = ours.predict_points(
                    pts_np[: step + 1], lbl_np[: step + 1], mask_input=lr, multimask_output=mm
                )
            sync_device(ours.device)
            ms_o = 1000.0 * (time.perf_counter() - t0)
            vis_o = overlay_mask(rgb, m_o, PALETTE_RGB[0])
            cap_o = f"**Ours (136M):** `{int(m_o.sum()):,}` px segmented · `{ms_o:.0f} ms`"

        if l1 is not None:
            l1.ensure_image(rgb)
            m_l1, ms_l1 = l1.predict_points(pts_np, lbl_np)
            vis_b = overlay_mask(rgb, m_l1, PALETTE_RGB[1])
            if find_all:
                cap_b = f"**EfficientViT-SAM (SAM-1, 48M):** 1 object only *(no Find-All mode)* · `{ms_l1:.0f} ms`"
            else:
                cap_b = f"**EfficientViT-SAM (SAM-1, 48M):** `{int(m_l1.sum()):,}` px segmented · `{ms_l1:.0f} ms`"
        else:
            vis_b, cap_b = rgb.copy(), "**EfficientViT-SAM (SAM-1):** not loaded"
        return prompt_vis, vis_o, vis_b, cap_o, cap_b

    def _run_box(rgb: np.ndarray, box_xyxy: list[float]):
        box_np = np.array(box_xyxy, dtype=np.float32)
        prompt_vis = draw_box_outline(rgb, box_xyxy)

        _ensure_ours(rgb)
        sync_device(ours.device)
        t0 = time.perf_counter()
        o_ex = ours.predict_exemplar(box_np, threshold=DEFAULT_THRESHOLD)
        sync_device(ours.device)
        ms_o = 1000.0 * (time.perf_counter() - t0)
        n_o = len(o_ex["masks"])
        vis_o = overlay_instances(rgb, o_ex["masks"], o_ex["boxes"], o_ex["scores"], draw_boxes=True) if n_o else rgb.copy()
        cap_o = f"**Ours (136M):** Found **{n_o} matching objects** from 1 example box · `{ms_o:.0f} ms`"

        if l1 is not None:
            l1.ensure_image(rgb)
            m_l1, ms_l1 = l1.predict_box(box_np)
            vis_b = overlay_mask(rgb, m_l1, PALETTE_RGB[1])
            cap_b = f"**EfficientViT-SAM (SAM-1, 48M):** 1 boxed object only *(no exemplar mode)* · `{ms_l1:.0f} ms`"
        else:
            vis_b, cap_b = rgb.copy(), "**EfficientViT-SAM (SAM-1):** not loaded"
        return prompt_vis, vis_o, vis_b, cap_o, cap_b

    def _run_text(rgb: np.ndarray, query: str):
        prompts = [p.strip() for p in query.split(",") if p.strip()]
        if not prompts:
            return rgb, rgb, rgb, "**Ours (136M):** Type one or more concepts to search.", ""

        def _render(outs_d):
            ms, bs, ss, ls = [], [], [], []
            for p_name in prompts:
                r = outs_d[p_name]
                for j in range(len(r["masks"])):
                    ms.append(r["masks"][j]); bs.append(r["boxes"][j]); ss.append(r["scores"][j]); ls.append(p_name)
            return (overlay_instances(rgb, np.stack(ms), np.stack(bs), np.array(ss), labels=ls, draw_boxes=True) if ms else rgb.copy()), len(ms)

        _ensure_ours(rgb)
        sync_device(ours.device)
        t0 = time.perf_counter()
        o_outs = ours.predict_text(prompts, threshold=DEFAULT_THRESHOLD)
        sync_device(ours.device)
        ms_o = 1000.0 * (time.perf_counter() - t0)
        vis_o, n_o = _render(o_outs)
        rej = [f"'{p}' ({o_outs[p]['presence_score']:.2f})" for p in prompts if not o_outs[p]["present"]]
        rej_str = f" · rejected {', '.join(rej)}" if rej else ""
        cap_o = f"**Ours (136M, 260 MB):** Found **{n_o}**{rej_str} · `{ms_o:.0f} ms`"

        if cnx is not None:
            _ensure_cnx(rgb)
            sync_device(cnx.device)
            t0 = time.perf_counter()
            c_outs = cnx.predict_text(prompts, threshold=DEFAULT_THRESHOLD)
            sync_device(cnx.device)
            ms_c = 1000.0 * (time.perf_counter() - t0)
            vis_b, n_c = _render(c_outs)
            cap_b = f"**ConvNeXt-SAM3 (186M, 356 MB):** Found **{n_c}** · `{ms_c:.0f} ms` *(SAM-1 cannot do text)*"
        else:
            vis_b, cap_b = rgb.copy(), "**SAM-1 EfficientViT-SAM:** Cannot accept text prompts"
        return rgb, vis_o, vis_b, cap_o, cap_b

    # ---- Precompute Scene 1 so the page opens already alive (zero blank boxes) ----
    init_raw = load_example_rgb(SCENES[0]["file"])
    init_pts = [list(p) for p in SCENES[0]["pts"]]
    init_lbls = list(SCENES[0]["lbls"])
    init_in_vis, init_ours_vis, init_base_vis, init_cap_o, init_cap_b = _run_points(
        init_raw, init_pts, init_lbls, find_all=False
    )

    # ---- Event Handlers ----
    def on_upload(rgb):
        if rgb is None:
            return None, None, None, None, "", "", [], [], [], ""
        clean = rgb.copy()
        return (
            clean, clean, None, None,
            "**Ours (136M):** Click an object or type what to find below.",
            "**Comparison:** Waiting for prompt.",
            [], [], [], "",
        )

    def on_clear(raw_rgb):
        if raw_rgb is None:
            return None, None, None, "", "", [], [], [], ""
        return (
            raw_rgb.copy(), None, None,
            "**Ours (136M):** Click an object or type what to find below.",
            "**Comparison:** Waiting for prompt.",
            [], [], [], "",
        )

    def on_canvas_click(raw_rgb, shown_rgb, tool, pts_st, lbl_st, box_st, evt: gr.SelectData):
        rgb = raw_rgb if raw_rgb is not None else shown_rgb
        if rgb is None:
            return None, None, None, "", "", [], [], []
        x, y = float(evt.index[0]), float(evt.index[1])

        if tool == "Box":
            corners = list(box_st) + [[x, y]]
            if len(corners) < 2:
                preview = draw_click_markers(rgb, corners, [1])
                return (
                    preview, None, None,
                    "**Ours (136M):** Click the opposite corner to finish the box.",
                    "**Comparison:** Waiting for 2nd corner.",
                    [], [], corners,
                )
            x1, y1 = min(corners[0][0], corners[1][0]), min(corners[0][1], corners[1][1])
            x2, y2 = max(corners[0][0], corners[1][0]), max(corners[0][1], corners[1][1])
            p_vis, v_o, v_b, c_o, c_b = _run_box(rgb, [x1, y1, x2, y2])
            return p_vis, v_o, v_b, c_o, c_b, [], [], []

        if tool == "Find All":
            pts, lbls = [[x, y]], [1]
            p_vis, v_o, v_b, c_o, c_b = _run_points(rgb, pts, lbls, find_all=True)
            return p_vis, v_o, v_b, c_o, c_b, pts, lbls, []

        # Point (+) or Subtract (-)
        lb = 0 if tool == "Subtract (-)" else 1
        pts = list(pts_st) + [[x, y]]
        lbls = list(lbl_st) + [lb]
        p_vis, v_o, v_b, c_o, c_b = _run_points(rgb, pts, lbls, find_all=False)
        return p_vis, v_o, v_b, c_o, c_b, pts, lbls, []

    def on_tool_change(raw_rgb, tool, pts_st, lbl_st):
        if raw_rgb is None or not pts_st or tool not in ("Point (+)", "Find All"):
            return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        p_vis, v_o, v_b, c_o, c_b = _run_points(raw_rgb, pts_st, lbl_st, find_all=(tool == "Find All"))
        return p_vis, v_o, v_b, c_o, c_b

    def on_text_submit(raw_rgb, shown_rgb, query):
        rgb = raw_rgb if raw_rgb is not None else shown_rgb
        if rgb is None:
            return None, None, None, "", "", [], [], []
        p_vis, v_o, v_b, c_o, c_b = _run_text(rgb, query)
        return p_vis, v_o, v_b, c_o, c_b, [], [], []

    def on_pick_scene(evt: gr.SelectData):
        idx = int(evt.index)
        sc = SCENES[idx % len(SCENES)]
        rgb = load_example_rgb(sc["file"])
        kind = sc["kind"]
        if kind == "point":
            pts, lbls = [list(p) for p in sc["pts"]], list(sc["lbls"])
            p_vis, v_o, v_b, c_o, c_b = _run_points(rgb, pts, lbls, find_all=False)
            return rgb, p_vis, v_o, v_b, c_o, c_b, "Point (+)", "", pts, lbls, []
        if kind == "find_all":
            pts, lbls = [list(p) for p in sc["pts"]], list(sc["lbls"])
            p_vis, v_o, v_b, c_o, c_b = _run_points(rgb, pts, lbls, find_all=True)
            return rgb, p_vis, v_o, v_b, c_o, c_b, "Find All", "", pts, lbls, []
        if kind == "box":
            p_vis, v_o, v_b, c_o, c_b = _run_box(rgb, list(sc["box"]))
            return rgb, p_vis, v_o, v_b, c_o, c_b, "Box", "", [], [], []
        # text
        p_vis, v_o, v_b, c_o, c_b = _run_text(rgb, sc["text"])
        return rgb, p_vis, v_o, v_b, c_o, c_b, "Point (+)", sc["text"], [], [], []

    gallery_items = [(str(EXAMPLES_DIR / sc["file"]), sc["caption"]) for sc in SCENES if (EXAMPLES_DIR / sc["file"]).exists()]

    with gr.Blocks(title="EfficientViT-SAM3") as app:
        raw_st = gr.State(init_raw)
        pts_st = gr.State(init_pts)
        lbl_st = gr.State(init_lbls)
        box_st = gr.State([])

        gr.Markdown(
            "## EfficientViT-SAM3\n"
            "136M unified SAM 3 student (260 MB, 0 training labels) &middot; "
            "9.9x faster clicks &amp; 4.6x faster text than SAM 3"
        )

        with gr.Row():
            with gr.Column(scale=1):
                in_img = gr.Image(
                    value=init_in_vis,
                    type="numpy",
                    sources=["upload", "clipboard"],
                    height=350,
                    label="Click, Box, or Upload",
                )
            with gr.Column(scale=1):
                out_ours = gr.Image(
                    value=init_ours_vis,
                    type="numpy",
                    interactive=False,
                    buttons=[],
                    height=350,
                    label="EfficientViT-SAM3 (Ours, 136M)",
                )
                cap_ours = gr.Markdown(init_cap_o)
            with gr.Column(scale=1):
                out_base = gr.Image(
                    value=init_base_vis,
                    type="numpy",
                    interactive=False,
                    buttons=[],
                    height=350,
                    label="Baseline Comparison",
                )
                cap_base = gr.Markdown(init_cap_b)

        with gr.Row():
            tool_radio = gr.Radio(
                ["Point (+)", "Subtract (-)", "Find All", "Box"],
                value="Point (+)",
                show_label=False,
                container=False,
                scale=2,
            )
            clear_btn = gr.Button("Reset", size="sm", scale=0)
            txt_in = gr.Textbox(
                placeholder="Or type objects to find (e.g. bicycle, car, umbrella) and press Enter...",
                show_label=False,
                container=False,
                scale=3,
            )
            find_btn = gr.Button("Find", variant="primary", size="sm", scale=0)

        if gallery_items:
            scene_gal = gr.Gallery(
                value=gallery_items,
                columns=len(gallery_items),
                rows=1,
                height=130,
                object_fit="cover",
                allow_preview=False,
                show_label=False,
                buttons=[],
            )
            scene_gal.select(
                on_pick_scene,
                [],
                [raw_st, in_img, out_ours, out_base, cap_ours, cap_base, tool_radio, txt_in, pts_st, lbl_st, box_st],
            )

        in_img.upload(
            on_upload,
            [in_img],
            [raw_st, in_img, out_ours, out_base, cap_ours, cap_base, pts_st, lbl_st, box_st, txt_in],
        )
        in_img.select(
            on_canvas_click,
            [raw_st, in_img, tool_radio, pts_st, lbl_st, box_st],
            [in_img, out_ours, out_base, cap_ours, cap_base, pts_st, lbl_st, box_st],
        )
        tool_radio.input(
            on_tool_change,
            [raw_st, tool_radio, pts_st, lbl_st],
            [in_img, out_ours, out_base, cap_ours, cap_base],
        )
        clear_btn.click(
            on_clear,
            [raw_st],
            [in_img, out_ours, out_base, cap_ours, cap_base, pts_st, lbl_st, box_st, txt_in],
        )
        txt_in.submit(
            on_text_submit,
            [raw_st, in_img, txt_in],
            [in_img, out_ours, out_base, cap_ours, cap_base, pts_st, lbl_st, box_st],
        )
        find_btn.click(
            on_text_submit,
            [raw_st, in_img, txt_in],
            [in_img, out_ours, out_base, cap_ours, cap_base, pts_st, lbl_st, box_st],
        )

    app.launch(server_port=server_port, share=share)


def main() -> None:
    parser = argparse.ArgumentParser(description="EfficientViT-SAM3 — Minimal Single-Screen Demo")
    parser.add_argument("--ckpt", type=str, default=str(ROOT_DIR / "checkpoints" / DEFAULT_RELEASE_CKPT_NAME))
    parser.add_argument("--l1_ckpt", type=str, default=str(ROOT_DIR / "checkpoints" / "efficientvit_sam_l1.pt"))
    parser.add_argument("--cnx_ckpt", type=str, default=str(ROOT_DIR / "checkpoints" / "convnext_sam3_186m.pt"))
    parser.add_argument("--repos_dir", type=str, default=str(ROOT_DIR / "repos"))
    parser.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu (auto-detected if omitted)")
    parser.add_argument("--no-baselines", action="store_true", help="Load only EfficientViT-SAM3")
    parser.add_argument("--self-test", action="store_true", help="Run automated verification & exit")
    parser.add_argument("--showcase", action="store_true", help="Export 2x3 comparative showcase card & exit")
    parser.add_argument("--out", type=str, default="docs/figs/fig_demo_showcase.png")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    ours = SAM3StudentPredictor.from_pretrained(args.ckpt, repos_dir=args.repos_dir, device=args.device)
    l1: EfficientViTSamL1Baseline | None = None
    cnx: SAM3StudentPredictor | None = None
    if not args.no_baselines:
        try:
            l1 = EfficientViTSamL1Baseline(Path(args.l1_ckpt), Path(args.repos_dir), ours.device)
        except Exception as exc:
            print(f"[Warning] Skipping EfficientViT-SAM-L1 baseline: {exc}", flush=True)
        if Path(args.cnx_ckpt).exists():
            try:
                cnx = SAM3StudentPredictor.from_pretrained(
                    args.cnx_ckpt, repos_dir=args.repos_dir, device=ours.device, auto_download=False
                )
            except Exception as exc:
                print(f"[Warning] Skipping ConvNeXt-SAM3 baseline: {exc}", flush=True)

    if args.self_test:
        run_self_test(ours, l1, cnx)
        return
    if args.showcase:
        generate_showcase_figure(ours, l1, cnx, Path(args.out))
        return
    launch_gradio(ours, l1, cnx, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
