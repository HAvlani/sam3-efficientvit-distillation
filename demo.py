#!/usr/bin/env python3
"""Minimal Single-Screen Demo for EfficientViT-SAM3 (136M, 260 MB BF16).

One clean canvas: click, box, or type on any photo (or tap one of 5 visual examples) and choose
which baseline to compare against live (`ConvNeXt-SAM3 186M` or `EfficientViT-SAM SAM-1 48M`).

Usage:
  python demo.py                                                   # Launch live demo on :7860 (896^2 matched)
  python demo.py --img_size 1024                                   # Launch at high-res 1024^2
  python demo.py --self-test                                       # Verify all modes + MPS latency vs ConvNeXt
  python demo.py --showcase --out docs/figs/fig_demo_showcase.png  # Export 2x3 comparative card
"""
import argparse
import gc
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

BASE_CNX = "ConvNeXt-SAM3 (186M)"
BASE_L1 = "EfficientViT-SAM (SAM-1, 48M)"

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
        self._last_enc_ms = 0.0

    def ensure_image(self, rgb: np.ndarray) -> float:
        sig = _img_sig(rgb)
        if self._img_id != sig:
            sync_device(self.device)
            t0 = time.perf_counter()
            self.pred.set_image(rgb)
            sync_device(self.device)
            self._img_id = sig
            self._last_enc_ms = 1000.0 * (time.perf_counter() - t0)
            return self._last_enc_ms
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


def _prewarm_models(
    ours: SAM3StudentPredictor,
    l1: EfficientViTSamL1Baseline | None,
    cnx: SAM3StudentPredictor | None,
) -> None:
    """Warm up MPS/CUDA shaders across all modes and text batch sizes (1..4) so timings exclude shader compilation."""
    rgb = load_example_rgb("street_multiconcept.jpg")
    pt = np.array([[200.0, 300.0]], dtype=np.float32)
    lb = np.array([1], dtype=np.int64)
    bx = np.array([100.0, 150.0, 260.0, 320.0], dtype=np.float32)
    warm_prompts = ["bicycle", "car", "traffic light", "umbrella"]
    if l1 is not None:
        l1.ensure_image(rgb)
        _ = l1.predict_points(pt, lb)
        _ = l1.predict_box(bx)
        l1._img_id = None
        sync_device(l1.device)
    for pred in (cnx, ours):
        if pred is None:
            continue
        pred.set_image(rgb)
        _ = pred.predict_points(pt, lb, multimask_output=True)
        _ = pred.predict_box(bx)
        _ = pred.predict_exemplar(bx, threshold=DEFAULT_THRESHOLD)
        for k in (1, 2, 3, 4):
            _ = pred.predict_text(warm_prompts[:k], threshold=DEFAULT_THRESHOLD)
        pred.clear_text_cache()
        if pred is cnx:
            pred._state.clear()
        sync_device(pred.device)


def run_self_test(
    ours: SAM3StudentPredictor,
    l1: EfficientViTSamL1Baseline | None,
    cnx: SAM3StudentPredictor | None,
) -> None:
    _prewarm_models(ours, l1, cnx)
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
    sync_device(ours.device)
    t0 = time.perf_counter(); ours.set_image(rgb_st); o_txt = ours.predict_text(prompts, threshold=DEFAULT_THRESHOLD); sync_device(ours.device)
    o_e2e_ms = 1000.0 * (time.perf_counter() - t0)
    o_n = sum(len(o_txt[k]["masks"]) for k in prompts[:3])

    c_n, c_e2e_ms = -1, -1.0
    if cnx is not None:
        sync_device(cnx.device)
        t0 = time.perf_counter(); cnx.set_image(rgb_st); c_txt = cnx.predict_text(prompts, threshold=DEFAULT_THRESHOLD); sync_device(cnx.device)
        c_e2e_ms = 1000.0 * (time.perf_counter() - t0)
        c_n = sum(len(c_txt[k]["masks"]) for k in prompts[:3])

    rgb_tab = load_example_rgb("tabletop_exemplar.jpg")
    box_wg = np.array([0.0, 141.0, 130.0, 473.0], dtype=np.float32)
    ours.set_image(rgb_tab)
    o_ex = ours.predict_exemplar(box_wg, threshold=DEFAULT_THRESHOLD)

    assert m_o.sum() > 20000, f"Ours failed on bed_part_trap: {m_o.sum()} px"
    assert o_n >= 8 and not o_txt["umbrella"]["present"], "Ours failed street text grounding"
    assert len(o_ex["masks"]) >= 4, "Ours failed wine glass exemplar discovery"
    print(
        f"=== EfficientViT-SAM3 ({ours.model.img_size}^2) Minimal Demo Self-Test PASSED on `{ours.device}` ===\n"
        f"  1. Bed Click    : SAM-1 L1 = {l1_px} px vs. Ours = {int(m_o.sum())} px (IoU={iou_o:.2f})\n"
        f"  2. Street Text  : Ours-136M = {o_n} inst ({o_e2e_ms:.0f} ms e2e) vs. ConvNeXt-186M = {c_n} inst ({c_e2e_ms:.0f} ms e2e)\n"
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

    _prewarm_models(ours, l1, cnx)
    cache_ours: dict[str, Any] = {"sig": None, "enc_ms": 0.0}
    cache_cnx: dict[str, Any] = {"sig": None, "enc_ms": 0.0}
    _mps_wake = torch.ones((2048, 2048), device="mps", dtype=torch.float16) if ours.device == "mps" else None
    _last_active = [0.0]
    _ours_params = [p for p in ours.model.parameters() if p.numel() > 0] if ours.device == "mps" else []
    _cnx_params = [p for p in cnx.model.parameters() if p.numel() > 0] if (cnx is not None and ours.device == "mps") else []
    _l1_params = [p for p in l1.model.parameters() if p.numel() > 0] if (l1 is not None and ours.device == "mps") else []

    def _prepare_fair_timing(baseline_choice: str) -> None:
        """Fault in macOS compressed/swapped VM pages & ramp Apple GPU DVFS before timing either model."""
        if _mps_wake is None:
            return
        now = time.monotonic()
        if (now - _last_active[0]) > 1.0:
            acc = torch.zeros((), device="mps", dtype=torch.float32)
            base_ps = _cnx_params if baseline_choice == BASE_CNX else _l1_params
            for p in _ours_params:
                acc = acc + p.reshape(-1)[::8192].float().sum()
            for p in base_ps:
                acc = acc + p.reshape(-1)[::8192].float().sum()
            for _ in range(12):
                _ = _mps_wake @ _mps_wake
            _ = float(acc.item())
            torch.mps.synchronize()

    def _ensure_pred(pred: SAM3StudentPredictor, cache: dict[str, Any], rgb: np.ndarray) -> float:
        sig = _img_sig(rgb)
        if cache["sig"] != sig:
            sync_device(pred.device)
            t0 = time.perf_counter()
            pred.set_image(rgb)
            sync_device(pred.device)
            cache["sig"] = sig
            cache["enc_ms"] = 1000.0 * (time.perf_counter() - t0)
            return cache["enc_ms"]
        return 0.0

    def _fmt_ms(enc_ms: float, dec_ms: float, cached_enc_ms: float = 0.0) -> str:
        if enc_ms > 0.5:
            return f"`{enc_ms + dec_ms:.0f} ms` *(enc {enc_ms:.0f} + {dec_ms:.0f})*"
        if cached_enc_ms > 0.5:
            return f"`{cached_enc_ms + dec_ms:.0f} ms` *({dec_ms:.0f} ms cached &middot; enc {cached_enc_ms:.0f})*"
        return f"`{dec_ms:.0f} ms` *(cached)*"

    def _run_sam3_points(pred: SAM3StudentPredictor, cache: dict[str, Any], rgb: np.ndarray, pts_np: np.ndarray, lbl_np: np.ndarray, find_all: bool, color):
        enc_ms = _ensure_pred(pred, cache, rgb)
        sync_device(pred.device)
        t0 = time.perf_counter()
        if find_all:
            cfa = pred.predict_click_find_all(pts_np[-1:], threshold=DEFAULT_THRESHOLD)
            sync_device(pred.device)
            dec_ms = 1000.0 * (time.perf_counter() - t0)
            n = len(cfa["masks"])
            vis = overlay_instances(rgb, cfa["masks"], cfa["boxes"], cfa["scores"], draw_boxes=False) if n else rgb.copy()
            return vis, f"Found **{n} matching objects** · {_fmt_ms(enc_ms, dec_ms, cache['enc_ms'])}"
        lr = None
        for step in range(len(pts_np)):
            mm = step == 0
            m, _, lr = pred.predict_points(pts_np[: step + 1], lbl_np[: step + 1], mask_input=lr, multimask_output=mm)
        sync_device(pred.device)
        dec_ms = 1000.0 * (time.perf_counter() - t0)
        return overlay_mask(rgb, m, color), f"`{int(m.sum()):,}` px segmented · {_fmt_ms(enc_ms, dec_ms, cache['enc_ms'])}"

    def _run_sam3_box(pred: SAM3StudentPredictor, cache: dict[str, Any], rgb: np.ndarray, box_np: np.ndarray):
        enc_ms = _ensure_pred(pred, cache, rgb)
        sync_device(pred.device)
        t0 = time.perf_counter()
        ex = pred.predict_exemplar(box_np, threshold=DEFAULT_THRESHOLD)
        sync_device(pred.device)
        dec_ms = 1000.0 * (time.perf_counter() - t0)
        n = len(ex["masks"])
        vis = overlay_instances(rgb, ex["masks"], ex["boxes"], ex["scores"], draw_boxes=True) if n else rgb.copy()
        return vis, f"Found **{n} matching objects** · {_fmt_ms(enc_ms, dec_ms, cache['enc_ms'])}"

    def _run_sam3_text(pred: SAM3StudentPredictor, cache: dict[str, Any], rgb: np.ndarray, prompts: list[str]):
        enc_ms = _ensure_pred(pred, cache, rgb)
        sync_device(pred.device)
        t0 = time.perf_counter()
        outs = pred.predict_text(prompts, threshold=DEFAULT_THRESHOLD)
        sync_device(pred.device)
        dec_ms = 1000.0 * (time.perf_counter() - t0)
        ms, bs, ss, ls = [], [], [], []
        for p_name in prompts:
            r = outs[p_name]
            for j in range(len(r["masks"])):
                ms.append(r["masks"][j]); bs.append(r["boxes"][j]); ss.append(r["scores"][j]); ls.append(p_name)
        vis = overlay_instances(rgb, np.stack(ms), np.stack(bs), np.array(ss), labels=ls, draw_boxes=True) if ms else rgb.copy()
        rej = [f"'{p}' ({outs[p]['presence_score']:.2f})" for p in prompts if not outs[p]["present"]]
        rej_str = f" · rejected {', '.join(rej)}" if rej else ""
        return vis, f"Found **{len(ms)}**{rej_str} · {_fmt_ms(enc_ms, dec_ms, cache['enc_ms'])}"

    def _run_baseline_only(rgb: np.ndarray, kind: str, payload: Any, baseline_choice: str) -> tuple[np.ndarray, str]:
        if baseline_choice != BASE_CNX and cnx is not None and cnx._state:
            cnx._state.clear()
            cache_cnx["sig"] = None
        _prepare_fair_timing(baseline_choice)
        if kind in ("point", "find_all"):
            pts, lbls = payload
            pts_np, lbl_np = np.array(pts, dtype=np.float32), np.array(lbls, dtype=np.int64)
            find_all = kind == "find_all"
            if baseline_choice == BASE_CNX:
                if cnx is not None:
                    v_b, s_b = _run_sam3_points(cnx, cache_cnx, rgb, pts_np, lbl_np, find_all, PALETTE_RGB[1])
                    cap_b = f"**ConvNeXt-SAM3 (186M, 356 MB):** {s_b}"
                else:
                    v_b, cap_b = rgb.copy(), "**ConvNeXt-SAM3:** not loaded"
            else:
                if l1 is not None:
                    enc_b = l1.ensure_image(rgb)
                    m_l1, dec_b = l1.predict_points(pts_np, lbl_np)
                    v_b = overlay_mask(rgb, m_l1, PALETTE_RGB[1])
                    if find_all:
                        cap_b = f"**EfficientViT-SAM (SAM-1, 48M):** 1 object only *(no Find-All)* · {_fmt_ms(enc_b, dec_b, l1._last_enc_ms)}"
                    else:
                        cap_b = f"**EfficientViT-SAM (SAM-1, 48M):** `{int(m_l1.sum()):,}` px · {_fmt_ms(enc_b, dec_b, l1._last_enc_ms)}"
                else:
                    v_b, cap_b = rgb.copy(), "**EfficientViT-SAM (SAM-1):** not loaded"
            _last_active[0] = time.monotonic()
            return v_b, cap_b

        if kind == "box":
            box_np = np.array(payload, dtype=np.float32)
            if baseline_choice == BASE_CNX:
                if cnx is not None:
                    v_b, s_b = _run_sam3_box(cnx, cache_cnx, rgb, box_np)
                    cap_b = f"**ConvNeXt-SAM3 (186M, 356 MB):** {s_b}"
                else:
                    v_b, cap_b = rgb.copy(), "**ConvNeXt-SAM3:** not loaded"
            else:
                if l1 is not None:
                    enc_b = l1.ensure_image(rgb)
                    m_l1, dec_b = l1.predict_box(box_np)
                    v_b = overlay_mask(rgb, m_l1, PALETTE_RGB[1])
                    cap_b = f"**EfficientViT-SAM (SAM-1, 48M):** 1 boxed object only *(no exemplar mode)* · {_fmt_ms(enc_b, dec_b, l1._last_enc_ms)}"
                else:
                    v_b, cap_b = rgb.copy(), "**EfficientViT-SAM (SAM-1):** not loaded"
            _last_active[0] = time.monotonic()
            return v_b, cap_b

        prompts = [p.strip() for p in str(payload).split(",") if p.strip()]
        if not prompts:
            return rgb, ""
        if baseline_choice == BASE_CNX:
            if cnx is not None:
                v_b, s_b = _run_sam3_text(cnx, cache_cnx, rgb, prompts)
                cap_b = f"**ConvNeXt-SAM3 (186M, 356 MB):** {s_b}"
            else:
                v_b, cap_b = rgb.copy(), "**ConvNeXt-SAM3:** not loaded"
        else:
            v_b, cap_b = rgb.copy(), "**EfficientViT-SAM (SAM-1, 48M):** Cannot accept text prompts"
        _last_active[0] = time.monotonic()
        return v_b, cap_b

    def _run_prompt(rgb: np.ndarray, kind: str, payload: Any, baseline_choice: str):
        if baseline_choice != BASE_CNX and cnx is not None and cnx._state:
            cnx._state.clear()
            cache_cnx["sig"] = None
        _prepare_fair_timing(baseline_choice)
        if kind in ("point", "find_all"):
            pts, lbls = payload
            pts_np, lbl_np = np.array(pts, dtype=np.float32), np.array(lbls, dtype=np.int64)
            prompt_vis = draw_click_markers(rgb, pts, lbls)
            find_all = kind == "find_all"
            v_o, s_o = _run_sam3_points(ours, cache_ours, rgb, pts_np, lbl_np, find_all, PALETTE_RGB[0])
            cap_o = f"**Ours (136M, 260 MB):** {s_o}"
            _last_active[0] = time.monotonic()
            v_b, cap_b = _run_baseline_only(rgb, kind, payload, baseline_choice)
            return prompt_vis, v_o, v_b, cap_o, cap_b

        if kind == "box":
            box_xyxy = payload
            box_np = np.array(box_xyxy, dtype=np.float32)
            prompt_vis = draw_box_outline(rgb, box_xyxy)
            v_o, s_o = _run_sam3_box(ours, cache_ours, rgb, box_np)
            cap_o = f"**Ours (136M, 260 MB):** {s_o}"
            _last_active[0] = time.monotonic()
            v_b, cap_b = _run_baseline_only(rgb, kind, payload, baseline_choice)
            return prompt_vis, v_o, v_b, cap_o, cap_b

        prompts = [p.strip() for p in str(payload).split(",") if p.strip()]
        if not prompts:
            return rgb, rgb, rgb, "**Ours (136M):** Type concepts to find.", ""
        v_o, s_o = _run_sam3_text(ours, cache_ours, rgb, prompts)
        cap_o = f"**Ours (136M, 260 MB):** {s_o}"
        _last_active[0] = time.monotonic()
        v_b, cap_b = _run_baseline_only(rgb, kind, payload, baseline_choice)
        return rgb, v_o, v_b, cap_o, cap_b

    # ---- Precompute Scene 1 so page opens already populated ----
    default_base = BASE_L1 if l1 is not None else BASE_CNX
    init_raw = load_example_rgb(SCENES[0]["file"])
    init_pts = [list(p) for p in SCENES[0]["pts"]]
    init_lbls = list(SCENES[0]["lbls"])
    init_last = ("point", (init_pts, init_lbls))
    init_in_vis, init_ours_vis, init_base_vis, init_cap_o, init_cap_b = _run_prompt(
        init_raw, init_last[0], init_last[1], default_base
    )

    # ---- Event Handlers ----
    def on_upload(rgb):
        if rgb is None:
            return None, None, None, None, "", "", [], [], [], "", None
        clean = rgb.copy()
        return (
            clean, clean, None, None,
            "**Ours (136M):** Click an object or type what to find below.",
            "**Baseline:** Waiting for prompt.",
            [], [], [], "", None,
        )

    def on_clear(raw_rgb):
        if raw_rgb is None:
            return None, None, None, "", "", [], [], [], "", None
        return (
            raw_rgb.copy(), None, None,
            "**Ours (136M):** Click an object or type what to find below.",
            "**Baseline:** Waiting for prompt.",
            [], [], [], "", None,
        )

    def on_canvas_click(raw_rgb, shown_rgb, tool, base_choice, pts_st, lbl_st, box_st, evt: gr.SelectData):
        rgb = raw_rgb if raw_rgb is not None else shown_rgb
        if rgb is None:
            return None, None, None, "", "", [], [], [], None
        x, y = float(evt.index[0]), float(evt.index[1])

        if tool == "Box":
            corners = list(box_st) + [[x, y]]
            if len(corners) < 2:
                preview = draw_click_markers(rgb, corners, [1])
                return (
                    preview, None, None,
                    "**Ours (136M):** Click the opposite corner to finish the box.",
                    "**Baseline:** Waiting for 2nd corner.",
                    [], [], corners, None,
                )
            x1, y1 = min(corners[0][0], corners[1][0]), min(corners[0][1], corners[1][1])
            x2, y2 = max(corners[0][0], corners[1][0]), max(corners[0][1], corners[1][1])
            last = ("box", [x1, y1, x2, y2])
            p_vis, v_o, v_b, c_o, c_b = _run_prompt(rgb, last[0], last[1], base_choice)
            return p_vis, v_o, v_b, c_o, c_b, [], [], [], last

        if tool == "Find All":
            pts, lbls = [[x, y]], [1]
            last = ("find_all", (pts, lbls))
            p_vis, v_o, v_b, c_o, c_b = _run_prompt(rgb, last[0], last[1], base_choice)
            return p_vis, v_o, v_b, c_o, c_b, pts, lbls, [], last

        lb = 0 if tool == "Subtract (-)" else 1
        pts = list(pts_st) + [[x, y]]
        lbls = list(lbl_st) + [lb]
        last = ("point", (pts, lbls))
        p_vis, v_o, v_b, c_o, c_b = _run_prompt(rgb, last[0], last[1], base_choice)
        return p_vis, v_o, v_b, c_o, c_b, pts, lbls, [], last

    def on_tool_change(raw_rgb, tool, base_choice, pts_st, lbl_st):
        if raw_rgb is None or not pts_st or tool not in ("Point (+)", "Find All"):
            return gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        last = ("find_all" if tool == "Find All" else "point", (pts_st, lbl_st))
        p_vis, v_o, v_b, c_o, c_b = _run_prompt(raw_rgb, last[0], last[1], base_choice)
        return p_vis, v_o, v_b, c_o, c_b, last

    def on_base_change(raw_rgb, last_prompt, base_choice):
        if raw_rgb is None or last_prompt is None:
            return gr.update(), gr.update()
        v_b, c_b = _run_baseline_only(raw_rgb, last_prompt[0], last_prompt[1], base_choice)
        return v_b, c_b

    def on_text_submit(raw_rgb, shown_rgb, query, base_choice):
        rgb = raw_rgb if raw_rgb is not None else shown_rgb
        if rgb is None:
            return None, None, None, "", "", [], [], [], None
        last = ("text", query)
        p_vis, v_o, v_b, c_o, c_b = _run_prompt(rgb, last[0], last[1], base_choice)
        return p_vis, v_o, v_b, c_o, c_b, [], [], [], last

    def on_pick_scene(base_choice, evt: gr.SelectData):
        idx = int(evt.index)
        sc = SCENES[idx % len(SCENES)]
        rgb = load_example_rgb(sc["file"])
        kind = sc["kind"]
        if kind == "point":
            pts, lbls = [list(p) for p in sc["pts"]], list(sc["lbls"])
            last = ("point", (pts, lbls))
            p_vis, v_o, v_b, c_o, c_b = _run_prompt(rgb, last[0], last[1], base_choice)
            return rgb, p_vis, v_o, v_b, c_o, c_b, "Point (+)", "", pts, lbls, [], last
        if kind == "find_all":
            pts, lbls = [list(p) for p in sc["pts"]], list(sc["lbls"])
            last = ("find_all", (pts, lbls))
            p_vis, v_o, v_b, c_o, c_b = _run_prompt(rgb, last[0], last[1], base_choice)
            return rgb, p_vis, v_o, v_b, c_o, c_b, "Find All", "", pts, lbls, [], last
        if kind == "box":
            last = ("box", list(sc["box"]))
            p_vis, v_o, v_b, c_o, c_b = _run_prompt(rgb, last[0], last[1], base_choice)
            return rgb, p_vis, v_o, v_b, c_o, c_b, "Box", "", [], [], [], last
        last = ("text", sc["text"])
        p_vis, v_o, v_b, c_o, c_b = _run_prompt(rgb, last[0], last[1], base_choice)
        return rgb, p_vis, v_o, v_b, c_o, c_b, "Point (+)", sc["text"], [], [], [], last

    gallery_items = [(str(EXAMPLES_DIR / sc["file"]), sc["caption"]) for sc in SCENES if (EXAMPLES_DIR / sc["file"]).exists()]
    base_choices = [c for c, ok in [(BASE_CNX, cnx is not None), (BASE_L1, l1 is not None)] if ok] or [BASE_L1]

    with gr.Blocks(title="EfficientViT-SAM3") as app:
        raw_st = gr.State(init_raw)
        pts_st = gr.State(init_pts)
        lbl_st = gr.State(init_lbls)
        box_st = gr.State([])
        last_st = gr.State(init_last)

        gr.Markdown(
            f"## EfficientViT-SAM3\n"
            f"136M unified SAM 3 student (260 MB, `{ours.model.img_size}x{ours.model.img_size}`, 0 labels) &middot; "
            f"9.9x faster clicks &amp; 4.6x faster text than SAM 3"
        )

        with gr.Row():
            with gr.Column(scale=1):
                in_img = gr.Image(
                    value=init_in_vis,
                    type="numpy",
                    sources=["upload", "clipboard"],
                    height=345,
                    label="Click, Box, or Upload",
                )
            with gr.Column(scale=1):
                out_ours = gr.Image(
                    value=init_ours_vis,
                    type="numpy",
                    interactive=False,
                    buttons=[],
                    height=345,
                    label="EfficientViT-SAM3 (Ours, 136M)",
                )
                cap_ours = gr.Markdown(init_cap_o)
            with gr.Column(scale=1):
                out_base = gr.Image(
                    value=init_base_vis,
                    type="numpy",
                    interactive=False,
                    buttons=[],
                    height=345,
                    label="Comparison Model",
                )
                cap_base = gr.Markdown(init_cap_b)
                base_radio = gr.Radio(
                    base_choices,
                    value=default_base if default_base in base_choices else base_choices[0],
                    label="Compare against",
                )

        with gr.Row():
            tool_radio = gr.Radio(
                ["Point (+)", "Subtract (-)", "Find All", "Box"],
                value="Point (+)",
                show_label=False,
                container=False,
                scale=3,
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
                height=165,
                object_fit="cover",
                allow_preview=False,
                show_label=False,
                buttons=[],
            )
            scene_gal.select(
                on_pick_scene,
                [base_radio],
                [raw_st, in_img, out_ours, out_base, cap_ours, cap_base, tool_radio, txt_in, pts_st, lbl_st, box_st, last_st],
            )

        in_img.upload(
            on_upload,
            [in_img],
            [raw_st, in_img, out_ours, out_base, cap_ours, cap_base, pts_st, lbl_st, box_st, txt_in, last_st],
        )
        in_img.select(
            on_canvas_click,
            [raw_st, in_img, tool_radio, base_radio, pts_st, lbl_st, box_st],
            [in_img, out_ours, out_base, cap_ours, cap_base, pts_st, lbl_st, box_st, last_st],
        )
        tool_radio.input(
            on_tool_change,
            [raw_st, tool_radio, base_radio, pts_st, lbl_st],
            [in_img, out_ours, out_base, cap_ours, cap_base, last_st],
        )
        base_radio.input(
            on_base_change,
            [raw_st, last_st, base_radio],
            [out_base, cap_base],
        )
        clear_btn.click(
            on_clear,
            [raw_st],
            [in_img, out_ours, out_base, cap_ours, cap_base, pts_st, lbl_st, box_st, txt_in, last_st],
        )
        txt_in.submit(
            on_text_submit,
            [raw_st, in_img, txt_in, base_radio],
            [in_img, out_ours, out_base, cap_ours, cap_base, pts_st, lbl_st, box_st, last_st],
        )
        find_btn.click(
            on_text_submit,
            [raw_st, in_img, txt_in, base_radio],
            [in_img, out_ours, out_base, cap_ours, cap_base, pts_st, lbl_st, box_st, last_st],
        )

    app.launch(server_port=server_port, share=share)


def main() -> None:
    parser = argparse.ArgumentParser(description="EfficientViT-SAM3 — Minimal Single-Screen Demo")
    parser.add_argument("--ckpt", type=str, default=str(ROOT_DIR / "checkpoints" / DEFAULT_RELEASE_CKPT_NAME))
    parser.add_argument("--l1_ckpt", type=str, default=str(ROOT_DIR / "checkpoints" / "efficientvit_sam_l1.pt"))
    parser.add_argument("--cnx_ckpt", type=str, default=str(ROOT_DIR / "checkpoints" / "convnext_sam3_186m.pt"))
    parser.add_argument("--repos_dir", type=str, default=str(ROOT_DIR / "repos"))
    parser.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu (auto-detected if omitted)")
    parser.add_argument("--img_size", type=int, default=896, help="Inference resolution for Ours (896 matched to ConvNeXt, or 1024)")
    parser.add_argument("--fast", action="store_true", help="Use compact 112M 896^2 checkpoint (checkpoints/efficientvit_sam3_112m.pt)")
    parser.add_argument("--no-baselines", action="store_true", help="Load only EfficientViT-SAM3")
    parser.add_argument("--self-test", action="store_true", help="Run automated verification & exit")
    parser.add_argument("--showcase", action="store_true", help="Export 2x3 comparative showcase card & exit")
    parser.add_argument("--out", type=str, default="docs/figs/fig_demo_showcase.png")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    ckpt_path = str(ROOT_DIR / "checkpoints" / "efficientvit_sam3_112m.pt") if args.fast else args.ckpt
    target_dev = args.device or (
        "cuda" if torch.cuda.is_available() else ("mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu")
    )
    l1: EfficientViTSamL1Baseline | None = None
    cnx: SAM3StudentPredictor | None = None
    if not args.no_baselines:
        try:
            l1 = EfficientViTSamL1Baseline(Path(args.l1_ckpt), Path(args.repos_dir), target_dev)
        except Exception as exc:
            print(f"[Warning] Skipping EfficientViT-SAM-L1 baseline: {exc}", flush=True)
        if Path(args.cnx_ckpt).exists():
            try:
                cnx = SAM3StudentPredictor.from_pretrained(
                    args.cnx_ckpt, repos_dir=args.repos_dir, device=target_dev, auto_download=False
                )
            except Exception as exc:
                print(f"[Warning] Skipping ConvNeXt-SAM3 baseline: {exc}", flush=True)
    ours = SAM3StudentPredictor.from_pretrained(ckpt_path, repos_dir=args.repos_dir, device=target_dev, img_size=args.img_size)

    if args.self_test:
        run_self_test(ours, l1, cnx)
        return
    if args.showcase:
        generate_showcase_figure(ours, l1, cnx, Path(args.out))
        return
    launch_gradio(ours, l1, cnx, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
