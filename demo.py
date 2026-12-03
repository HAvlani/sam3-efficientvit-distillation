#!/usr/bin/env python3
"""Simple 3-Tab Comparative Demo for EfficientViT-SAM3 (136M, 260 MB BF16, 1024x1024).

Runs natively on NVIDIA CUDA, Apple Silicon (MPS), and CPU, comparing EfficientViT-SAM3 live
against:
  - EfficientViT-SAM-L1 (48M, MIT Han Lab SAM-1 distillation — clicks/box only)
  - ConvNeXt-SAM3 (186M, 356 MB — 50M-larger pure-CNN SAM 3 distillation)

Three clean, one-action tabs:
  1. Clicks & 1-Click Find-All (vs. SAM-1 EfficientViT-SAM-L1)
  2. Open-Vocab Text Grounding (vs. 186M ConvNeXt-SAM3)
  3. 1-Box Visual Exemplar (vs. SAM-1 EfficientViT-SAM-L1 & 186M ConvNeXt-SAM3)

Usage:
  python demo.py                                                   # Launch live 3-tab Studio
  python demo.py --self-test                                       # Verify all 3 comparative modes
  python demo.py --showcase --out docs/figs/fig_demo_showcase.png  # Export comparative card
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
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                ty = max(th + 5, y1)
                cv2.rectangle(out, (x1, ty - th - 5), (min(w - 1, x1 + tw + 6), ty), col, -1)
                cv2.putText(out, tag, (x1 + 3, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def draw_click_markers(vis: np.ndarray, pts: list[list[float]], lbls: list[int]) -> np.ndarray:
    out = vis.copy()
    for (px, py), lb in zip(pts, lbls):
        col = (255, 225, 40) if lb == 1 else (235, 55, 55)
        cv2.circle(out, (int(round(px)), int(round(py))), 7, col, -1, lineType=cv2.LINE_AA)
        cv2.circle(out, (int(round(px)), int(round(py))), 7, (20, 20, 20), 2, lineType=cv2.LINE_AA)
    return out


def draw_badge(vis: np.ndarray, text: str, bg: tuple[int, int, int] = (15, 23, 42)) -> np.ndarray:
    """Stamp a crisp high-contrast corner badge onto an output image."""
    out = vis.copy()
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
    cv2.rectangle(out, (8, 8), (min(out.shape[1] - 8, tw + 22), th + 20), bg, -1)
    cv2.putText(out, text, (15, th + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)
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
        ms, sc, _ = self.pred.predict(box=box_xyxy, multimask_output=False)
        sync_device(self.device)
        return ms[0].astype(bool), 1000.0 * (time.perf_counter() - t0)


def format_status_bar(device: str, summary: str, pills: list[tuple[str, str]] | None = None) -> str:
    pill_html = ""
    if pills:
        chips = [
            f"<span style='display:inline-block;padding:3px 9px;margin:3px 5px 0 0;border-radius:999px;"
            f"background:{bg};color:#ffffff;font-size:12px;font-weight:600;font-family:monospace;'>{txt}</span>"
            for txt, bg in pills
        ]
        pill_html = f"<div style='margin-top:4px;'>{''.join(chips)}</div>"
    return (
        "<div style='padding:10px 14px;border:1px solid #334155;border-radius:10px;background:#0f172a;color:#f8fafc;'>"
        f"<div style='font-size:13px;color:#e2e8f0;'>"
        f"<span style='font-weight:700;color:#ffffff;'>Live Comparison</span> "
        f"(<span style='font-family:monospace;color:#38bdf8;'>{device}</span>) &mdash; {summary}</div>"
        f"{pill_html}</div>"
    )


def format_concept_pills(outs: dict[str, dict[str, Any]], title: str = "Ours (136M)") -> str:
    chips = []
    for phrase, res in outs.items():
        p = float(res["presence_score"])
        n = len(res["masks"])
        if res["present"]:
            chips.append(
                f"<span style='display:inline-block;padding:3px 10px;margin:2px 5px 2px 0;border-radius:999px;"
                f"background:#065f46;color:#d1fae5;font-size:12px;font-weight:600;'>"
                f"&#10003; {phrase}: {n} inst (p={p:.2f})</span>"
            )
        else:
            chips.append(
                f"<span style='display:inline-block;padding:3px 10px;margin:2px 5px 2px 0;border-radius:999px;"
                f"background:#1e293b;color:#94a3b8;font-size:12px;font-weight:600;'>"
                f"&#10005; {phrase}: rejected (p={p:.2f})</span>"
            )
    return (
        "<div style='padding:8px 12px;border:1px solid #334155;border-radius:8px;background:#0f172a;color:#f8fafc;'>"
        f"<span style='font-size:12px;font-weight:700;color:#cbd5e1;margin-right:8px;'>{title}:</span>"
        f"{''.join(chips)}</div>"
    )


def run_self_test(
    ours: SAM3StudentPredictor,
    l1: EfficientViTSamL1Baseline | None,
    cnx: SAM3StudentPredictor | None,
) -> None:
    # 1. Part-trap click comparison on bed_part_trap.jpg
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

    # 2. Open-vocab text comparison on street_multiconcept.jpg
    rgb_st = load_example_rgb("street_multiconcept.jpg")
    prompts = ["bicycle", "car", "traffic light", "umbrella"]
    ours.set_image(rgb_st)
    o_txt = ours.predict_text(prompts, threshold=0.50)
    o_n = sum(len(o_txt[k]["masks"]) for k in prompts[:3])
    c_n = -1
    if cnx is not None:
        cnx.set_image(rgb_st)
        c_txt = cnx.predict_text(prompts, threshold=0.50)
        c_n = sum(len(c_txt[k]["masks"]) for k in prompts[:3])

    # 3. 1-Box Exemplar comparison on tabletop_exemplar.jpg
    rgb_tab = load_example_rgb("tabletop_exemplar.jpg")
    box_wg = np.array([0.0, 141.0, 130.0, 473.0], dtype=np.float32)
    ours.set_image(rgb_tab)
    o_ex = ours.predict_exemplar(box_wg, threshold=0.50)
    c_ex_n = -1
    if cnx is not None:
        cnx.set_image(rgb_tab)
        c_ex_n = len(cnx.predict_exemplar(box_wg, threshold=0.50)["masks"])

    assert m_o.sum() > 20000, f"Ours failed on bed_part_trap: {m_o.sum()} px"
    assert o_n >= 8 and not o_txt["umbrella"]["present"], "Ours failed street text grounding"
    assert len(o_ex["masks"]) >= 4, "Ours failed wine glass exemplar discovery"
    print(
        f"=== Comparative 3-Tab Self-Test PASSED on `{ours.device}` ===\n"
        f"  1. Bed Part-Trap Click : SAM-1 L1 = {l1_px} px vs. Ours = {int(m_o.sum())} px (pred IoU={iou_o:.2f})\n"
        f"  2. Street Open-Vocab   : ConvNeXt-186M = {c_n} inst vs. Ours-136M = {o_n} inst ('umbrella' p={o_txt['umbrella']['presence_score']:.2f})\n"
        f"  3. Wine Glass Exemplar : SAM-1 L1 = 1 box only | ConvNeXt-186M = {c_ex_n} inst | Ours-136M = {len(o_ex['masks'])} inst"
    )


def generate_showcase_figure(
    ours: SAM3StudentPredictor,
    l1: EfficientViTSamL1Baseline | None,
    cnx: SAM3StudentPredictor | None,
    out_path: Path,
) -> None:
    """Export a clean 2x3 comparative showcase figure (Baseline top vs. Ours bottom)."""
    # Col 1: Patterned Bed Part-Trap (SAM-1 L1 vs Ours)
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
        vis_b1 = draw_click_markers(rgb_bed, pt_bed.tolist(), [1])
        b1_sub = "Input Click"

    # Col 2: Urban Street Open-Vocab (ConvNeXt-186M vs Ours-136M)
    rgb_st = load_example_rgb("street_multiconcept.jpg")
    prompts = ["bicycle", "car", "traffic light", "umbrella"]
    ours.set_image(rgb_st)
    o_txt = ours.predict_text(prompts, threshold=0.50)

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
        c_txt = cnx.predict_text(prompts, threshold=0.50)
        vis_b2, n_b2 = _render_txt(rgb_st, c_txt)
        b2_sub = f"ConvNeXt-SAM3 (186M): {n_b2} inst ('umbrella' {c_txt['umbrella']['presence_score']:.2f})"
    else:
        vis_b2, b2_sub = rgb_st, "Input Street"

    # Col 3: 1-Box Visual Exemplar (SAM-1 Single-Box vs Ours All Siblings)
    rgb_tab = load_example_rgb("tabletop_exemplar.jpg")
    box_wg = np.array([0.0, 141.0, 130.0, 473.0], dtype=np.float32)
    ours.set_image(rgb_tab)
    o_ex = ours.predict_exemplar(box_wg, threshold=0.50)
    vis_o3 = overlay_instances(rgb_tab, o_ex["masks"], o_ex["boxes"], o_ex["scores"], draw_boxes=True)
    b_i = box_wg.astype(int)
    cv2.rectangle(vis_o3, (b_i[0], b_i[1]), (b_i[2], b_i[3]), (255, 225, 40), 3)
    if l1 is not None:
        l1.ensure_image(rgb_tab)
        m_l1_bx, _ = l1.predict_box(box_wg)
        vis_b3 = overlay_mask(rgb_tab, m_l1_bx, PALETTE_RGB[1])
        cv2.rectangle(vis_b3, (b_i[0], b_i[1]), (b_i[2], b_i[3]), (255, 225, 40), 3)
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

    cache_ours: dict[str, Any] = {"sig": None, "last_logits": None}
    cache_cnx: dict[str, Any] = {"sig": None}

    def _ensure_ours(rgb: np.ndarray) -> float:
        sig = _img_sig(rgb)
        if cache_ours["sig"] != sig:
            sync_device(ours.device)
            t0 = time.perf_counter()
            ours.set_image(rgb)
            sync_device(ours.device)
            cache_ours["sig"] = sig
            cache_ours["last_logits"] = None
            return 1000.0 * (time.perf_counter() - t0)
        return 0.0

    def _ensure_cnx(rgb: np.ndarray) -> float:
        if cnx is None:
            return 0.0
        sig = _img_sig(rgb)
        if cache_cnx["sig"] != sig:
            sync_device(cnx.device)
            t0 = time.perf_counter()
            cnx.set_image(rgb)
            sync_device(cnx.device)
            cache_cnx["sig"] = sig
            return 1000.0 * (time.perf_counter() - t0)
        return 0.0

    def _ex_path(fname: str) -> str | None:
        p = EXAMPLES_DIR / fname
        return str(p) if p.exists() else None

    # ---- Tab 1: Clicks & 1-Click Find-All (vs. SAM-1 EfficientViT-SAM-L1) ----
    def _run_tab1(rgb: np.ndarray, pts: list[list[float]], lbls: list[int], mode: str):
        pts_np = np.array(pts, dtype=np.float32)
        lbl_np = np.array(lbls, dtype=np.int64)

        # Ours
        vis_o_ms = _ensure_ours(rgb)
        sync_device(ours.device)
        t0 = time.perf_counter()
        if mode.startswith("1-Click Find-All"):
            cfa = ours.predict_click_find_all(pts_np[-1:], threshold=0.50)
            sync_device(ours.device)
            dec_o_ms = 1000.0 * (time.perf_counter() - t0)
            n_o = len(cfa["masks"])
            vis_o = overlay_instances(rgb, cfa["masks"], cfa["boxes"], cfa["scores"], draw_boxes=False) if n_o else rgb.copy()
            vis_o = draw_click_markers(vis_o, [pts[-1]], [1])
            vis_o = draw_badge(vis_o, f"Ours (136M): {n_o} objects found ({dec_o_ms:.0f} ms)", bg=(6, 95, 70))
            o_pill = (f"Ours (136M): {n_o} siblings ({dec_o_ms:.0f} ms)", "#065f46")
        else:
            lr = None
            for step in range(len(pts_np)):
                mm = step == 0
                m_o, iou_o, lr = ours.predict_points(
                    pts_np[: step + 1], lbl_np[: step + 1], mask_input=lr, multimask_output=mm
                )
            sync_device(ours.device)
            dec_o_ms = 1000.0 * (time.perf_counter() - t0)
            vis_o = draw_click_markers(overlay_mask(rgb, m_o, PALETTE_RGB[0]), pts, lbls)
            vis_o = draw_badge(vis_o, f"Ours (136M): {int(m_o.sum()):,} px | IoU {iou_o:.2f} ({dec_o_ms:.0f} ms)", bg=(26, 71, 184))
            o_pill = (f"Ours (136M): {int(m_o.sum()):,} px ({dec_o_ms:.0f} ms)", "#1a47b8")

        # SAM-1 EfficientViT-SAM-L1
        if l1 is not None:
            l1.ensure_image(rgb)
            m_l1, dec_l1_ms = l1.predict_points(pts_np, lbl_np)
            vis_l1 = draw_click_markers(overlay_mask(rgb, m_l1, PALETTE_RGB[1]), pts, lbls)
            note_l1 = " (1 object only)" if mode.startswith("1-Click Find-All") else ""
            vis_l1 = draw_badge(vis_l1, f"SAM-1 L1 (48M): {int(m_l1.sum()):,} px{note_l1} ({dec_l1_ms:.0f} ms)", bg=(154, 52, 18))
            l1_pill = (f"SAM-1 L1 (48M): {int(m_l1.sum()):,} px ({dec_l1_ms:.0f} ms)", "#9a3412")
        else:
            vis_l1 = draw_badge(rgb, "SAM-1 L1 weights not loaded", bg=(71, 85, 105))
            l1_pill = ("SAM-1 L1: unavailable", "#475569")

        summary = f"{len(pts)} click(s) | Mode: {mode}" + (f" | Vision encode: {vis_o_ms:.0f} ms" if vis_o_ms > 0 else " | Vision cached")
        return vis_l1, vis_o, pts, lbls, format_status_bar(ours.device, summary, [l1_pill, o_pill])

    def on_tab1_click(rgb, pts_st, lbl_st, click_type, mode, evt: gr.SelectData):
        if rgb is None:
            return None, None, [], [], format_status_bar(ours.device, "Select a preset or upload an image first.")
        x, y = float(evt.index[0]), float(evt.index[1])
        pts = list(pts_st) + [[x, y]]
        lbls = list(lbl_st) + [1 if click_type.startswith("Foreground") else 0]
        return _run_tab1(rgb, pts, lbls, mode)

    def on_tab1_preset(fname: str, pts: list[list[float]], lbls: list[int], mode: str):
        rgb = load_example_rgb(fname)
        vis_l1, vis_o, p_out, l_out, status = _run_tab1(rgb, pts, lbls, mode)
        return rgb, mode, vis_l1, vis_o, p_out, l_out, status

    def on_tab1_clear(rgb):
        return None, None, [], [], format_status_bar(ours.device, "Clicks cleared. Click any object or choose a preset below.")

    # ---- Tab 2: Open-Vocab Text (vs. 186M ConvNeXt-SAM3) ----
    def _run_tab2(rgb: np.ndarray, query: str, tau: float):
        prompts = [p.strip() for p in query.split(",") if p.strip()]
        if not prompts:
            return None, None, "", format_status_bar(ours.device, "Enter one or more comma-separated concepts.")

        def _render_text_outs(im_rgb, outs_d):
            ms, bs, ss, ls = [], [], [], []
            for p_name in prompts:
                r = outs_d[p_name]
                for j in range(len(r["masks"])):
                    ms.append(r["masks"][j]); bs.append(r["boxes"][j]); ss.append(r["scores"][j]); ls.append(p_name)
            vis = overlay_instances(im_rgb, np.stack(ms), np.stack(bs), np.array(ss), labels=ls, draw_boxes=True) if ms else im_rgb.copy()
            return vis, len(ms)

        # Ours (136M)
        _ensure_ours(rgb)
        sync_device(ours.device)
        t0 = time.perf_counter()
        o_outs = ours.predict_text(prompts, threshold=float(tau))
        sync_device(ours.device)
        o_ms = 1000.0 * (time.perf_counter() - t0)
        vis_o, n_o = _render_text_outs(rgb, o_outs)
        vis_o = draw_badge(vis_o, f"Ours (136M, 260 MB): {n_o} inst ({o_ms:.0f} ms)", bg=(6, 95, 70))

        # ConvNeXt-SAM3 (186M)
        if cnx is not None:
            _ensure_cnx(rgb)
            sync_device(cnx.device)
            t0 = time.perf_counter()
            c_outs = cnx.predict_text(prompts, threshold=float(tau))
            sync_device(cnx.device)
            c_ms = 1000.0 * (time.perf_counter() - t0)
            vis_c, n_c = _render_text_outs(rgb, c_outs)
            vis_c = draw_badge(vis_c, f"ConvNeXt-SAM3 (186M, 356 MB): {n_c} inst ({c_ms:.0f} ms)", bg=(154, 52, 18))
            c_pill = (f"ConvNeXt-186M: {n_c} inst ({c_ms:.0f} ms)", "#9a3412")
        else:
            vis_c = draw_badge(rgb, "ConvNeXt-SAM3 optional baseline not loaded", bg=(71, 85, 105))
            c_pill = ("ConvNeXt-186M: unavailable", "#475569")

        o_pill = (f"Ours-136M: {n_o} inst ({o_ms:.0f} ms)", "#065f46")
        pills_html = format_concept_pills(o_outs, title="Ours (136M) Presence")
        summary = f"Prompted {len(prompts)} concept(s) at threshold {tau:.2f} (SAM-1 EfficientViT-SAM cannot take text prompts)"
        return vis_c, vis_o, pills_html, format_status_bar(ours.device, summary, [c_pill, o_pill])

    def on_tab2_run(rgb, query, tau):
        if rgb is None:
            return None, None, "", format_status_bar(ours.device, "Select a preset or upload an image first.")
        return _run_tab2(rgb, query, tau)

    def on_tab2_preset(fname: str, query: str, tau: float):
        rgb = load_example_rgb(fname)
        vis_c, vis_o, pills_html, status = _run_tab2(rgb, query, tau)
        return rgb, query, vis_c, vis_o, pills_html, status

    # ---- Tab 3: 1-Box Visual Exemplar (vs. SAM-1 L1 & 186M ConvNeXt-SAM3) ----
    def _run_tab3(rgb: np.ndarray, box_xyxy: list[float], tau: float):
        box_np = np.array(box_xyxy, dtype=np.float32)
        bi = box_np.astype(int)

        # SAM-1 EfficientViT-SAM-L1 (single boxed object only)
        if l1 is not None:
            l1.ensure_image(rgb)
            m_l1, l1_ms = l1.predict_box(box_np)
            vis_l1 = overlay_mask(rgb, m_l1, PALETTE_RGB[1])
            cv2.rectangle(vis_l1, (bi[0], bi[1]), (bi[2], bi[3]), (255, 225, 40), 3)
            vis_l1 = draw_badge(vis_l1, f"SAM-1 L1 (48M): 1 boxed obj only ({l1_ms:.0f} ms)", bg=(154, 52, 18))
            l1_pill = ("SAM-1 L1: 1 object only", "#9a3412")
        else:
            vis_l1 = rgb.copy()
            cv2.rectangle(vis_l1, (bi[0], bi[1]), (bi[2], bi[3]), (255, 225, 40), 3)
            l1_pill = ("SAM-1 L1: unavailable", "#475569")

        # ConvNeXt-SAM3 (186M)
        if cnx is not None:
            _ensure_cnx(rgb)
            sync_device(cnx.device)
            t0 = time.perf_counter()
            c_ex = cnx.predict_exemplar(box_np, threshold=float(tau))
            sync_device(cnx.device)
            c_ms = 1000.0 * (time.perf_counter() - t0)
            n_c = len(c_ex["masks"])
            vis_c = overlay_instances(rgb, c_ex["masks"], c_ex["boxes"], c_ex["scores"], draw_boxes=True) if n_c else rgb.copy()
            cv2.rectangle(vis_c, (bi[0], bi[1]), (bi[2], bi[3]), (255, 225, 40), 3)
            vis_c = draw_badge(vis_c, f"ConvNeXt-186M: {n_c} inst ({c_ms:.0f} ms)", bg=(180, 83, 9))
            c_pill = (f"ConvNeXt-186M: {n_c} inst ({c_ms:.0f} ms)", "#b45309")
        else:
            vis_c = draw_badge(rgb, "ConvNeXt-SAM3 optional baseline not loaded", bg=(71, 85, 105))
            c_pill = ("ConvNeXt-186M: unavailable", "#475569")

        # Ours (136M)
        _ensure_ours(rgb)
        sync_device(ours.device)
        t0 = time.perf_counter()
        o_ex = ours.predict_exemplar(box_np, threshold=float(tau))
        sync_device(ours.device)
        o_ms = 1000.0 * (time.perf_counter() - t0)
        n_o = len(o_ex["masks"])
        vis_o = overlay_instances(rgb, o_ex["masks"], o_ex["boxes"], o_ex["scores"], draw_boxes=True) if n_o else rgb.copy()
        cv2.rectangle(vis_o, (bi[0], bi[1]), (bi[2], bi[3]), (255, 225, 40), 3)
        vis_o = draw_badge(vis_o, f"Ours (136M): {n_o} siblings found ({o_ms:.0f} ms)", bg=(6, 95, 70))
        o_pill = (f"Ours-136M: {n_o} siblings ({o_ms:.0f} ms)", "#065f46")

        summary = f"1-Box Exemplar [{bi[0]}, {bi[1]}, {bi[2]}, {bi[3]}] — SAM-1 segments 1 object; Ours discovers all matching siblings"
        return vis_l1, vis_c, vis_o, [], format_status_bar(ours.device, summary, [l1_pill, c_pill, o_pill])

    def on_tab3_click(rgb, corners, tau, evt: gr.SelectData):
        if rgb is None:
            return None, None, None, [], format_status_bar(ours.device, "Select a preset or upload an image first.")
        x, y = float(evt.index[0]), float(evt.index[1])
        pts = list(corners) + [[x, y]]
        if len(pts) < 2:
            preview = draw_click_markers(rgb, pts, [1])
            return preview, None, None, pts, format_status_bar(ours.device, f"Corner 1 placed at ({int(x)}, {int(y)}). Click the opposite corner.")
        x1, y1 = min(pts[0][0], pts[1][0]), min(pts[0][1], pts[1][1])
        x2, y2 = max(pts[0][0], pts[1][0]), max(pts[0][1], pts[1][1])
        return _run_tab3(rgb, [x1, y1, x2, y2], tau)

    def on_tab3_preset(fname: str, box_xyxy: list[float], tau: float):
        rgb = load_example_rgb(fname)
        vis_l1, vis_c, vis_o, c_out, status = _run_tab3(rgb, box_xyxy, tau)
        return rgb, vis_l1, vis_c, vis_o, c_out, status

    # ---- Build Ultra-Clean 3-Tab Gradio UI ----
    benchmark_banner = (
        "<div style='padding:10px 14px;border:1px solid #334155;border-radius:10px;background:#0f172a;color:#f8fafc;font-size:12.5px;line-height:1.55;'>"
        "<span style='font-weight:700;color:#ffffff;'>EfficientViT-SAM3 (Ours: 136M &bull; 260 MB BF16 &bull; 0 human labels &bull; CUDA / MPS / CPU)</span><br/>"
        "<span style='color:#93c5fd;'>vs. SAM 3 Teacher (860M, 3.29 GB, CUDA-only):</span> "
        "<b style='color:#ffffff;'>9.9x faster</b> clicks (29.3 vs 290.1 ms V100) &bull; "
        "<b style='color:#ffffff;'>4.6x faster</b> text (75.7 vs 348.8 ms) &bull; "
        "<b style='color:#ffffff;'>4.8x less VRAM</b> (1.1 vs 5.4 GB)<br/>"
        "<span style='color:#6ee7b7;'>vs. EfficientViT-SAM-L1 (SAM-1, 48M):</span> Adds Text, Exemplars &amp; Find-All; avoids 1-click part traps (+3.5 COCO 1c) &amp; sharper thin masks (+1.9 HQSeg 3c)<br/>"
        "<span style='color:#fcd34d;'>vs. Other SAM 3 Distillations:</span> "
        "<b style='color:#ffffff;'>+12.4 det AP</b> over 186M ConvNeXt-SAM3 (32.4 vs 20.0) &bull; "
        "<b style='color:#ffffff;'>10x faster</b> multi-object masks than Single-Dec SAM3 (6.6 vs 65.7 ms) &bull; "
        "<b style='color:#ffffff;'>0 labels</b> vs supervised EfficientSAM3"
        "</div>"
    )

    with gr.Blocks(title="EfficientViT-SAM3 — Live Comparative Demo") as app:
        gr.Markdown("# EfficientViT-SAM3 — Live Comparative Demo")
        gr.HTML(value=benchmark_banner)
        status_box = gr.HTML(
            value=format_status_bar(
                ours.device,
                "Click any one-click showcase preset below to run a live head-to-head comparison, or click/upload your own image.",
            )
        )

        with gr.Tabs():
            # TAB 1
            with gr.Tab("1. Clicks & Find-All (vs. SAM-1 EfficientViT-SAM)"):
                pts_st = gr.State([])
                lbl_st = gr.State([])
                with gr.Row():
                    in_img1 = gr.Image(value=_ex_path("bed_part_trap.jpg"), type="numpy", label="Input Image (Click any object)")
                    out_l1_1 = gr.Image(type="numpy", label="EfficientViT-SAM-L1 (SAM-1, 48M)")
                    out_ours_1 = gr.Image(type="numpy", label="EfficientViT-SAM3 (Ours, 136M)")
                with gr.Row():
                    click_radio = gr.Radio(["Foreground (+)", "Background (-)"], value="Foreground (+)", label="Click Type")
                    mode_radio = gr.Radio(["Single Object", "1-Click Find-All (All Matching)"], value="Single Object", label="Ours Mode")
                    clr_btn1 = gr.Button("Clear Clicks")
                with gr.Row():
                    p1_bed = gr.Button("Preset 1: Patterned Bed (SAM-1 Part Trap vs. Whole Bed)", variant="primary")
                    p1_thin = gr.Button("Preset 2: Hollow Bike Frame (Thin Structure)")
                    p1_herd = gr.Button("Preset 3: 1-Click Find-All Herd (SAM-1 Gets Only 1)")

                in_img1.select(
                    on_tab1_click,
                    [in_img1, pts_st, lbl_st, click_radio, mode_radio],
                    [out_l1_1, out_ours_1, pts_st, lbl_st, status_box],
                )
                clr_btn1.click(on_tab1_clear, [in_img1], [out_l1_1, out_ours_1, pts_st, lbl_st, status_box])
                p1_bed.click(
                    lambda: on_tab1_preset("bed_part_trap.jpg", [[485.0, 298.0]], [1], "Single Object"),
                    [],
                    [in_img1, mode_radio, out_l1_1, out_ours_1, pts_st, lbl_st, status_box],
                )
                p1_thin.click(
                    lambda: on_tab1_preset(
                        "thin_structure.jpg",
                        [[776.0, 563.0], [287.0, 670.0], [263.0, 181.0]],
                        [1, 0, 1],
                        "Single Object",
                    ),
                    [],
                    [in_img1, mode_radio, out_l1_1, out_ours_1, pts_st, lbl_st, status_box],
                )
                p1_herd.click(
                    lambda: on_tab1_preset("crowded_siblings.jpg", [[121.0, 203.0]], [1], "1-Click Find-All (All Matching)"),
                    [],
                    [in_img1, mode_radio, out_l1_1, out_ours_1, pts_st, lbl_st, status_box],
                )

            # TAB 2
            with gr.Tab("2. Open-Vocab Text (vs. 186M ConvNeXt-SAM3)"):
                gr.Markdown("*SAM-1 `EfficientViT-SAM` cannot accept text prompts. Here we compare live against a 50M-larger pure-CNN SAM 3 distillation (`ConvNeXt-SAM3`, 186M, 356 MB).*")
                with gr.Row():
                    in_img2 = gr.Image(value=_ex_path("street_multiconcept.jpg"), type="numpy", label="Input Image")
                    out_cnx_2 = gr.Image(type="numpy", label="ConvNeXt-SAM3 Distillation (186M, 356 MB)")
                    out_ours_2 = gr.Image(type="numpy", label="EfficientViT-SAM3 (Ours, 136M, 260 MB)")
                with gr.Row():
                    txt_in = gr.Textbox(value="bicycle, car, traffic light, umbrella", label="Concepts (include absent distractors to test rejection)")
                    tau_2 = gr.Slider(0.25, 0.80, value=0.50, step=0.05, label="Threshold")
                    run_txt_btn = gr.Button("Segment", variant="primary")
                pills_2 = gr.HTML()
                with gr.Row():
                    p2_st = gr.Button("Preset 1: Urban Street (+ Absent 'umbrella')", variant="primary")
                    p2_tab = gr.Button("Preset 2: Tabletop (+ Absent 'laptop')")
                    p2_per = gr.Button("Preset 3: Seated Person (+ Absent 'dog')")

                run_txt_btn.click(on_tab2_run, [in_img2, txt_in, tau_2], [out_cnx_2, out_ours_2, pills_2, status_box])
                p2_st.click(
                    lambda t: on_tab2_preset("street_multiconcept.jpg", "bicycle, car, traffic light, umbrella", t),
                    [tau_2],
                    [in_img2, txt_in, out_cnx_2, out_ours_2, pills_2, status_box],
                )
                p2_tab.click(
                    lambda t: on_tab2_preset("tabletop_exemplar.jpg", "wine glass, pizza, white plate, laptop", t),
                    [tau_2],
                    [in_img2, txt_in, out_cnx_2, out_ours_2, pills_2, status_box],
                )
                p2_per.click(
                    lambda t: on_tab2_preset("part_vs_whole.jpg", "person, backpack, bench, dog", t),
                    [tau_2],
                    [in_img2, txt_in, out_cnx_2, out_ours_2, pills_2, status_box],
                )

            # TAB 3
            with gr.Tab("3. 1-Box Exemplar (vs. SAM-1 & ConvNeXt-SAM3)"):
                box_st = gr.State([])
                gr.Markdown("*Click **two opposite corners** around 1 example object (or pick a preset). SAM-1 segments only the 1 boxed object; Ours finds every matching sibling in parallel.*")
                with gr.Row():
                    in_img3 = gr.Image(value=_ex_path("tabletop_exemplar.jpg"), type="numpy", label="Click 2 Corners Around 1 Example Object")
                    out_l1_3 = gr.Image(type="numpy", label="EfficientViT-SAM-L1 (SAM-1: 1 Box Only)")
                    out_cnx_3 = gr.Image(type="numpy", label="ConvNeXt-SAM3 (186M Exemplar)")
                    out_ours_3 = gr.Image(type="numpy", label="EfficientViT-SAM3 (Ours, 136M: All Siblings)")
                with gr.Row():
                    tau_3 = gr.Slider(0.25, 0.80, value=0.50, step=0.05, label="Exemplar Threshold")
                    p3_wg = gr.Button("Preset 1: Box 1 Wine Glass -> Find All 4", variant="primary")
                    p3_zb = gr.Button("Preset 2: Box 1 Zebra -> Find Entire Herd")

                in_img3.select(
                    on_tab3_click,
                    [in_img3, box_st, tau_3],
                    [out_l1_3, out_cnx_3, out_ours_3, box_st, status_box],
                )
                p3_wg.click(
                    lambda t: on_tab3_preset("tabletop_exemplar.jpg", [0.0, 141.0, 130.0, 473.0], t),
                    [tau_3],
                    [in_img3, out_l1_3, out_cnx_3, out_ours_3, box_st, status_box],
                )
                p3_zb.click(
                    lambda t: on_tab3_preset("crowded_siblings.jpg", [36.0, 159.0, 260.0, 316.0], t),
                    [tau_3],
                    [in_img3, out_l1_3, out_cnx_3, out_ours_3, box_st, status_box],
                )

    app.launch(server_port=server_port, share=share)


def main() -> None:
    parser = argparse.ArgumentParser(description="EfficientViT-SAM3 — Simple 3-Tab Live Comparative Demo")
    parser.add_argument("--ckpt", type=str, default=str(ROOT_DIR / "checkpoints" / DEFAULT_RELEASE_CKPT_NAME))
    parser.add_argument("--l1_ckpt", type=str, default=str(ROOT_DIR / "checkpoints" / "efficientvit_sam_l1.pt"))
    parser.add_argument("--cnx_ckpt", type=str, default=str(ROOT_DIR / "checkpoints" / "convnext_sam3_186m.pt"))
    parser.add_argument("--repos_dir", type=str, default=str(ROOT_DIR / "repos"))
    parser.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu (auto-detected if omitted)")
    parser.add_argument("--no-baselines", action="store_true", help="Load only EfficientViT-SAM3 without comparison baselines")
    parser.add_argument("--self-test", action="store_true", help="Run automated 3-tab comparative verification & exit")
    parser.add_argument("--showcase", action="store_true", help="Export 2x3 comparative showcase figure & exit")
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
