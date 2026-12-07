#!/usr/bin/env python3
"""Minimal Single-Screen Demo for EfficientViT-SAM3.

One clean canvas: click, box, exemplar, find-all, or type on any photo (or tap one of 5 visual
examples) and compare our single loaded EfficientViT-SAM3 student live against
`ConvNeXt-SAM3 (186M)` or `EfficientViT-SAM (SAM-1, 48M)`.

Usage:
  python demo.py                                                   # Launch 136M live demo on :7860 (896^2 matched)
  python demo.py --img_size 1024                                   # Launch 136M at high-res 1024^2
  python demo.py --fast                                            # Launch 112M Fast checkpoint
  python demo.py --turbo                                           # Launch 104M Turbo checkpoint
  python demo.py --ckpt checkpoints/efficientvit_sam3_136m.pt      # Explicit checkpoint path
  python demo.py --self-test                                       # Verify all 5 modes + MPS latency vs ConvNeXt
  python demo.py --showcase --out docs/figs/fig_demo_showcase.png  # Export 2x3 comparative card
"""
import argparse
import os
import sys
import threading
import time
import types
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
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
EXAMPLES_DIR = ROOT_DIR / "examples"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from model import (  # noqa: E402
    DEFAULT_RELEASE_CKPT_NAME,
    SAM3StudentPredictor,
    _mps_roi_align_2d,
    _patch_sam3_device_portability,
    ensure_repo_paths,
    fuse_eval_conv_bn,
    preprocess_letterbox,
)

EVIT_SAM_L1_URL = "https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/efficientvit_sam_l1.pt"
DEFAULT_THRESHOLD = 0.50
MAX_UPLOAD_SIDE = 1600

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
        "kind": "box_exemplar",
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


def _pts_key(pts: np.ndarray, lbls: np.ndarray) -> tuple:
    return tuple((round(float(x), 1), round(float(y), 1), int(lb)) for (x, y), lb in zip(pts, lbls))


def _cap_max_side(rgb: np.ndarray, max_side: int = MAX_UPLOAD_SIDE) -> np.ndarray:
    """Cap high-MP uploaded photos to `max_side` with `cv2.INTER_AREA` so OpenCV/PNG I/O stays <10ms."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w = arr.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return arr.copy()
    scale = float(max_side) / float(m)
    nh = max(1, int(round(h * scale)))
    nw = max(1, int(round(w * scale)))
    return cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)


def _describe_ours(ours: SAM3StudentPredictor, ckpt_path: Path | None = None) -> dict[str, Any]:
    """Build dynamic parameter / checkpoint MB / resolution labels for whichever single `--ckpt` is loaded."""
    params_m = sum(p.numel() for p in ours.model.parameters()) / 1e6
    p_int = int(round(params_m))
    res = int(ours.model.img_size)
    if ckpt_path is not None and ckpt_path.exists():
        mb = int(round(ckpt_path.stat().st_size / (1024.0 * 1024.0)))
    else:
        mb = int(round(params_m * 1.915))
    name_lc = ckpt_path.name.lower() if ckpt_path is not None else ""
    if params_m < 108.0 or "turbo" in name_lc:
        tier = f"{p_int}M Turbo"
    elif params_m < 124.0 or "112m" in name_lc or "fast" in name_lc:
        tier = f"{p_int}M Fast"
    else:
        tier = f"{p_int}M"
    return {
        "tier": tier,
        "params_m": params_m,
        "mb": mb,
        "res": res,
        "short": f"Ours ({tier}, {mb} MB, {res}\u00d7{res})",
        "col_label": f"EfficientViT-SAM3 (Ours \u00b7 {tier}, {mb} MB)",
    }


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
    """Vectorized single-buffer multi-instance mask + contour + label renderer."""
    n = len(masks)
    if n == 0:
        return rgb.copy()
    alpha = 0.45
    canvas = rgb.astype(np.float32)
    contours_all: list[np.ndarray] = []
    for i in range(n):
        m = masks[i].astype(bool)
        if not m.any():
            continue
        col = np.array(PALETTE_RGB[i % len(PALETTE_RGB)], dtype=np.float32)
        canvas[m] = (1.0 - alpha) * canvas[m] + alpha * col
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours_all.extend(cnts)
    out = np.clip(canvas, 0, 255).astype(np.uint8)
    if contours_all:
        cv2.drawContours(out, contours_all, -1, (255, 255, 255), 2, lineType=cv2.LINE_AA)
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
    """Safe MPS/CUDA/CPU wrapper for MIT Han Lab's official EfficientViT-SAM-L1 (SAM-1, 48M) with O(1) click cache."""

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
        m = create_efficientvit_sam_model("efficientvit-sam-l1", pretrained=True, weight_url=str(ckpt_path)).eval()
        fuse_eval_conv_bn(m)
        if str(device) == "mps":
            def _cpu_postprocess_masks(
                mod_self: Any,
                masks: torch.Tensor,
                input_size: tuple[int, ...],
                original_size: tuple[int, ...],
            ) -> torch.Tensor:
                c = masks.float().cpu()
                c = F.interpolate(c, (mod_self.image_size[0], mod_self.image_size[0]), mode="bilinear", align_corners=False)
                c = c[..., : input_size[0], : input_size[1]]
                return F.interpolate(c, original_size, mode="bilinear", align_corners=False)

            m.postprocess_masks = types.MethodType(_cpu_postprocess_masks, m)
        self.model = m.to(device).eval()
        self.pred = EfficientViTSamPredictor(self.model)
        self._img_id = None
        self._last_enc_ms = 0.0
        self._pts_key: tuple = ()
        self._low_res: np.ndarray | None = None

    def ensure_image(self, rgb: np.ndarray) -> float:
        sig = _img_sig(rgb)
        if self._img_id != sig:
            sync_device(self.device)
            t0 = time.perf_counter()
            self.pred.set_image(rgb)
            sync_device(self.device)
            self._img_id = sig
            self._pts_key = ()
            self._low_res = None
            self._last_enc_ms = 1000.0 * (time.perf_counter() - t0)
            return self._last_enc_ms
        return 0.0

    @torch.inference_mode()
    def predict_points(self, pts: np.ndarray, lbls: np.ndarray) -> tuple[np.ndarray, float]:
        sync_device(self.device)
        t0 = time.perf_counter()
        pk = _pts_key(pts, lbls)
        if len(pts) > 1 and self._low_res is not None and pk[:-1] == self._pts_key:
            start_step = len(pts) - 1
            low_res = self._low_res
        else:
            start_step = 0
            low_res = None
        for step in range(start_step, len(pts)):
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
        self._pts_key = pk
        self._low_res = low_res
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
    """Warm up MPS/CUDA shaders across 1/2/3-click, box, exemplar, find-all, and text (bs=1..4 & common token lengths)."""
    rgb = load_example_rgb("street_multiconcept.jpg")
    rgb_bed = load_example_rgb("bed_part_trap.jpg")
    pts3 = np.array([[200.0, 300.0], [220.0, 310.0], [180.0, 290.0]], dtype=np.float32)
    lbls3 = np.array([1, 0, 1], dtype=np.int64)
    bx = np.array([100.0, 150.0, 260.0, 320.0], dtype=np.float32)
    warm_prompts = ["bicycle", "car", "traffic light", "umbrella"]
    warm_lengths = [
        ["bed"],
        ["red sports car"],
        ["white delivery truck parked"],
        ["person riding a green bicycle"],
    ]
    if l1 is not None:
        l1.ensure_image(rgb)
        _ = l1.predict_points(pts3[:1], lbls3[:1])
        _ = l1.predict_points(pts3[:2], lbls3[:2])
        _ = l1.predict_points(pts3[:3], lbls3[:3])
        _ = l1.predict_box(bx)
        l1.pred.reset_image()
        l1._img_id = None
        l1._pts_key = ()
        l1._low_res = None
        sync_device(l1.device)
    for sc in SCENES:
        _ = preprocess_letterbox(load_example_rgb(sc["file"]), img_size=ours.model.img_size)
    rgb_zeb = load_example_rgb("crowded_siblings.jpg")
    for pred in (cnx, ours):
        if pred is None:
            continue
        pred.set_image(rgb_bed)
        for wl in warm_lengths:
            _ = pred.predict_text(wl, threshold=DEFAULT_THRESHOLD)
        pred.set_image(rgb)
        _, _, lr1 = pred.predict_points(pts3[:1], lbls3[:1], multimask_output=True, return_logits_only=True)
        _, _, lr2 = pred.predict_points(pts3[:2], lbls3[:2], mask_input=lr1, multimask_output=False, return_logits_only=True)
        _ = pred.predict_points(pts3[:3], lbls3[:3], mask_input=lr2, multimask_output=False)
        _ = pred.predict_box(bx)
        _ = pred.predict_exemplar(bx, threshold=DEFAULT_THRESHOLD)
        _ = pred.predict_click_find_all(pts3[:1], threshold=DEFAULT_THRESHOLD)
        for k in (1, 2, 3, 4):
            _ = pred.predict_text(warm_prompts[:k], threshold=DEFAULT_THRESHOLD)
        # Warm all query-bucket shapes (1, 8, 32, 64, 200) and RoIAlign (gh, gw) sub-grids on MPS
        pred.set_image(rgb_zeb)
        with torch.inference_mode(), pred._autocast():
            cfpn_w = pred._get_concept_fpn()
            lf_w, lm_w = pred._encode_tokens(["zebra"])
            out_w, _ = pred.model.forward_grounding(
                cfpn_w, lf_w, lm_w, valid_hw56=pred._state["hw56"], cached_dummy_geo=pred._state["dummy_geo"],
            )
            for bk in (1, 8, 32, 64, 200):
                _ = pred.model.decode_concept_masks(
                    cfpn_w, out_w, prompt_indices=[0], query_indices=[torch.arange(bk, device=pred.device)],
                )
            if pred.device == "mps":
                fpn2_w = pred._state["fpn2"]
                for gh in range(1, 6):
                    for gw in range(1, 6):
                        _ = _mps_roi_align_2d(
                            fpn2_w,
                            [torch.tensor([[1.0, 1.0, 7.0 * gw + 0.5, 7.0 * gh + 0.5]], device="mps", dtype=torch.float32)],
                            7,
                        )
        pred.clear_text_cache()
        if pred is not ours:
            pred._state.clear()
        sync_device(pred.device)


def run_self_test(
    ours: SAM3StudentPredictor,
    l1: EfficientViTSamL1Baseline | None,
    cnx: SAM3StudentPredictor | None,
    ckpt_path: Path | None = None,
) -> None:
    meta = _describe_ours(ours, ckpt_path)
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
    sync_device(ours.device)
    t0 = time.perf_counter(); m_bx, _ = ours.predict_box(box_wg); sync_device(ours.device)
    bx_ms = 1000.0 * (time.perf_counter() - t0)
    sync_device(ours.device)
    t0 = time.perf_counter(); o_ex = ours.predict_exemplar(box_wg, threshold=DEFAULT_THRESHOLD); sync_device(ours.device)
    ex_ms = 1000.0 * (time.perf_counter() - t0)

    rgb_bk = load_example_rgb("thin_structure.jpg")
    pts_bk = np.array(SCENES[4]["pts"], dtype=np.float32)
    lbls_bk = np.array(SCENES[4]["lbls"], dtype=np.int64)
    ours.set_image(rgb_bk)
    sync_device(ours.device)
    t0 = time.perf_counter()
    lr = None
    for s in range(len(pts_bk)):
        m_bk, _, lr = ours.predict_points(
            pts_bk[: s + 1], lbls_bk[: s + 1], mask_input=lr, multimask_output=(s == 0), return_logits_only=(s < len(pts_bk) - 1)
        )
    sync_device(ours.device)
    bk_dec_ms = 1000.0 * (time.perf_counter() - t0)

    min_ex = 2 if ours.model.num_dec_layers < 4 else 4
    assert m_o.sum() > 20000, f"Ours failed on bed_part_trap: {m_o.sum()} px"
    assert o_n >= 8 and not o_txt["umbrella"]["present"], "Ours failed street text grounding"
    assert len(o_ex["masks"]) >= min_ex and int(m_bx.sum()) > 10000, "Ours failed wine glass box/exemplar"
    assert int(m_bk.sum()) > 20000 and bk_dec_ms < 150.0, f"Ours slow/bad on Bike Frame 3-click: {int(m_bk.sum())}px, {bk_dec_ms:.0f}ms"
    assert bx_ms < 100.0, f"Single box decode too slow: {bx_ms:.0f}ms"
    print(
        f"=== EfficientViT-SAM3 ({meta['tier']}, {meta['mb']} MB, {meta['res']}^2) Single-Model Demo Self-Test PASSED on `{ours.device}` ===\n"
        f"  1. Bed Click    : SAM-1 L1 = {l1_px} px vs. Ours = {int(m_o.sum())} px (IoU={iou_o:.2f})\n"
        f"  2. Street Text  : Ours = {o_n} inst ({o_e2e_ms:.0f} ms e2e) vs. ConvNeXt-186M = {c_n} inst ({c_e2e_ms:.0f} ms e2e)\n"
        f"  3. Box / Exemp  : 1-Box = {int(m_bx.sum())} px ({bx_ms:.0f} ms) | Exemplar = {len(o_ex['masks'])} glasses ({ex_ms:.0f} ms)\n"
        f"  4. Bike 3-Click : {int(m_bk.sum())} px ({bk_dec_ms:.0f} ms dec — prewarmed)"
    )


def generate_showcase_figure(
    ours: SAM3StudentPredictor,
    l1: EfficientViTSamL1Baseline | None,
    cnx: SAM3StudentPredictor | None,
    out_path: Path,
    ckpt_path: Path | None = None,
) -> None:
    """Export a clean 2x3 comparative showcase figure (Baseline top vs. Ours bottom)."""
    meta = _describe_ours(ours, ckpt_path)
    tier_tag = meta["tier"]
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
        (1, 0, vis_o1, f"EfficientViT-SAM3 (Ours, {tier_tag}): {int(m_o_bed.sum()):,} px (Whole Bed)"),
        (1, 1, vis_o2, f"EfficientViT-SAM3 (Ours, {tier_tag}): {n_o2} inst ('umbrella' {o_txt['umbrella']['presence_score']:.2f})"),
        (1, 2, vis_o3, f"EfficientViT-SAM3 (Ours, {tier_tag}): {len(o_ex['masks'])} glasses discovered"),
    ]
    for r, c, im, ttl in grid:
        axes[r, c].imshow(im)
        axes[r, c].set_title(ttl, fontsize=10.2, fontweight="bold", color="#111827", pad=5)
        axes[r, c].axis("off")
    fig.suptitle(
        f"EfficientViT-SAM3 ({tier_tag}, {meta['mb']} MB, {meta['res']}\u00d7{meta['res']}) vs. Baselines — Live Outputs on {ours.device.upper()}",
        fontsize=12.5, fontweight="bold", color="#111827", y=0.99,
    )
    plt.tight_layout(pad=0.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    print(f"Saved 2x3 comparative showcase card -> {out_path}")


