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

ROOT_DIR = Path(__file__).resolve().parent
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
DEFAULT_THRESHOLD = 0.40  # Matches SA-Co/Gold dev-calibrated tau=0.40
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


def launch_gradio(
    ours: SAM3StudentPredictor,
    l1: EfficientViTSamL1Baseline | None,
    cnx: SAM3StudentPredictor | None,
    ckpt_path: Path | None = None,
    server_port: int = 7860,
    share: bool = False,
) -> None:
    import gradio as gr

    meta = _describe_ours(ours, ckpt_path)
    label_o = meta["short"]
    _prewarm_models(ours, l1, cnx)

    cache_ours: dict[str, Any] = {"sig": None, "enc_ms": 0.0, "pts_key": (), "lr": None}
    cache_cnx: dict[str, Any] = {"sig": None, "enc_ms": 0.0, "pts_key": (), "lr": None}

    _gpu_lock = threading.RLock()
    warmed_threads: set[int] = set()
    warmed_base_threads: set[tuple[int, str]] = set()
    _warm_rgb = load_example_rgb("bed_part_trap.jpg")
    _warm_pts = np.array([[200.0, 200.0], [220.0, 210.0]], dtype=np.float32)
    _warm_lbls = np.array([1, 0], dtype=np.int64)
    _warm_box = np.array([100.0, 120.0, 260.0, 280.0], dtype=np.float32)

    is_mps = ours.device == "mps"
    _mps_wake_mm = torch.ones((2048, 2048), device="mps", dtype=torch.float16) if is_mps else None
    _mps_wake_conv_x = torch.ones((1, 64, 64, 64), device="mps", dtype=torch.float16) if is_mps else None
    _mps_wake_conv_w = (torch.ones((64, 64, 3, 3), device="mps", dtype=torch.float16) * 0.01) if is_mps else None
    _mps_wake_qkv = (torch.ones((1, 8, 64, 32), device="mps", dtype=torch.float16) * 0.1) if is_mps else None
    _p_ours = [p for p in ours.model.parameters() if p.numel() > 0] if is_mps else []
    _p_cnx = [p for p in cnx.model.parameters() if p.numel() > 0] if (cnx is not None and is_mps) else []
    _p_l1 = [p for p in l1.model.parameters() if p.numel() > 0] if (l1 is not None and is_mps) else []
    _mps_wake_cpu_by_sz: dict[int, torch.Tensor] = {}
    _scene_rgbs = [load_example_rgb(sc["file"]) for sc in SCENES]
    _last_active = [0.0]
    _last_base = [""]
    _last_enc_model = [0]
    _last_h2d_wake = [0.0]

    def _warm_sam3_on_thread(pred: SAM3StudentPredictor) -> None:
        """Warm `SAM3StudentPredictor` on the current AnyIO worker thread without clobbering user caches/state."""
        saved_state = dict(pred._state)
        saved_txt = dict(pred._text_cache)
        saved_vis = pred.model._visual_text_cache
        try:
            pred._text_cache = {}
            for sc_rgb in _scene_rgbs:
                _ = preprocess_letterbox(sc_rgb, img_size=pred.model.img_size)
            pred.set_image(_warm_rgb)
            _, _, lr_w = pred.predict_points(_warm_pts[:1], _warm_lbls[:1], multimask_output=True, return_logits_only=True)
            _ = pred.predict_points(_warm_pts, _warm_lbls, mask_input=lr_w, multimask_output=False)
            _ = pred.predict_box(_warm_box)
            _ = pred.predict_exemplar(_warm_box, threshold=DEFAULT_THRESHOLD)
            _ = pred.predict_text(["bed"], threshold=DEFAULT_THRESHOLD)
            _ = pred.predict_text(["bicycle", "car", "traffic light", "umbrella"], threshold=DEFAULT_THRESHOLD)
            sync_device(pred.device)
        finally:
            pred._state = saved_state
            pred._text_cache = saved_txt
            pred.model._visual_text_cache = saved_vis

    def _warm_l1_on_thread(l1_b: EfficientViTSamL1Baseline) -> None:
        """Warm `EfficientViTSamL1Baseline` on the current AnyIO worker thread without clobbering user caches/state."""
        saved = (
            l1_b._img_id,
            l1_b._last_enc_ms,
            l1_b._pts_key,
            l1_b._low_res,
            l1_b.pred.is_image_set,
            l1_b.pred.features,
            l1_b.pred.original_size,
            l1_b.pred.input_size,
        )
        try:
            l1_b.pred.set_image(_warm_rgb)
            _, _, lr_l1 = l1_b.pred.predict(point_coords=_warm_pts[:1], point_labels=_warm_lbls[:1], multimask_output=True)
            _ = l1_b.pred.predict(point_coords=_warm_pts, point_labels=_warm_lbls, mask_input=lr_l1[:1], multimask_output=False)
            _ = l1_b.pred.predict(box=_warm_box, multimask_output=False)
            sync_device(l1_b.device)
        finally:
            (
                l1_b._img_id,
                l1_b._last_enc_ms,
                l1_b._pts_key,
                l1_b._low_res,
                l1_b.pred.is_image_set,
                l1_b.pred.features,
                l1_b.pred.original_size,
                l1_b.pred.input_size,
            ) = saved

    def _prepare_fair_timing(baseline_choice: str) -> None:
        """Warm new Gradio worker threads, fault active VM pages, and wake MPSGraph (Conv2d + SDPA) + matmul before `t0`."""
        tid = threading.get_ident()
        did_thread_warm = False
        if tid not in warmed_threads:
            _warm_sam3_on_thread(ours)
            warmed_threads.add(tid)
            did_thread_warm = True
        if (tid, baseline_choice) not in warmed_base_threads:
            if baseline_choice == BASE_CNX and cnx is not None:
                _warm_sam3_on_thread(cnx)
            elif baseline_choice == BASE_L1 and l1 is not None:
                _warm_l1_on_thread(l1)
            warmed_base_threads.add((tid, baseline_choice))
            did_thread_warm = True

        if _mps_wake_mm is None:
            return
        now = time.monotonic()
        if did_thread_warm or (now - _last_active[0]) > 1.0 or _last_base[0] != baseline_choice:
            acc = torch.zeros((), device="mps", dtype=torch.float32)
            base_ps = _p_cnx if baseline_choice == BASE_CNX else _p_l1
            for p in _p_ours:
                acc = acc + p.reshape(-1)[::4096].float().sum()
            for p in base_ps:
                acc = acc + p.reshape(-1)[::4096].float().sum()
            assert _mps_wake_conv_x is not None and _mps_wake_conv_w is not None and _mps_wake_qkv is not None
            with torch.autocast(device_type="mps", dtype=torch.float16, enabled=True):
                c_out = F.conv2d(_mps_wake_conv_x, _mps_wake_conv_w, padding=1)
                s_out = F.scaled_dot_product_attention(_mps_wake_qkv, _mps_wake_qkv, _mps_wake_qkv)
            acc = acc + c_out.reshape(-1)[0].float() + s_out.reshape(-1)[0].float()
            for _ in range(8):
                _ = _mps_wake_mm @ _mps_wake_mm
            _ = float(acc.item())
            torch.mps.synchronize()
            _last_active[0] = time.monotonic()
            _last_base[0] = baseline_choice

    def _wake_sam3_encoder_mps(pred: SAM3StudentPredictor) -> None:
        """Symmetrically wake Metal H2D staging + encoder pipeline for `pred` before uncached `set_image` timing."""
        if pred.device != "mps":
            return
        s = pred.model.img_size
        wake_cpu = _mps_wake_cpu_by_sz.get(s)
        if wake_cpu is None:
            wake_cpu = torch.zeros((1, 3, s, s), dtype=torch.float32)
            _mps_wake_cpu_by_sz[s] = wake_cpu
        if pred._x_buf is None or pred._x_buf.shape[-2:] != (s, s) or pred._x_buf.device != pred._device:
            pred._x_buf = torch.empty((1, 3, s, s), dtype=torch.float32, device=pred._device)
        pred._x_buf.copy_(wake_cpu)
        ps = _p_ours if pred is ours else _p_cnx
        if ps:
            acc = torch.zeros((), device="mps", dtype=torch.float32)
            for p in ps:
                acc = acc + p.reshape(-1)[::4096].float().sum()
            _ = float(acc.item())
        with torch.inference_mode(), pred._autocast():
            bb_w = pred.model.trunk(pred._x_buf)
            _ = pred.model.neck.encode_p2(bb_w)
        torch.mps.synchronize()
        _last_h2d_wake[0] = time.monotonic()

    def _ensure_pred(pred: SAM3StudentPredictor, cache: dict[str, Any], rgb: np.ndarray) -> float:
        sig = _img_sig(rgb)
        if cache["sig"] != sig:
            now = time.monotonic()
            if is_mps and ((now - _last_h2d_wake[0]) > 1.0 or _last_enc_model[0] != id(pred)):
                _wake_sam3_encoder_mps(pred)
            sync_device(pred.device)
            t0 = time.perf_counter()
            pred.set_image(rgb)
            sync_device(pred.device)
            _last_enc_model[0] = id(pred)
            _last_h2d_wake[0] = time.monotonic()
            cache["sig"] = sig
            cache["pts_key"] = ()
            cache["lr"] = None
            cache["enc_ms"] = 1000.0 * (time.perf_counter() - t0)
            return cache["enc_ms"]
        return 0.0

    def _fmt_ms(enc_ms: float, dec_ms: float, cached_enc_ms: float = 0.0) -> str:
        if enc_ms > 0.5:
            return f"`{enc_ms + dec_ms:.0f} ms` *(enc {enc_ms:.0f} + prompt {dec_ms:.0f})*"
        if cached_enc_ms > 0.5:
            return f"`{dec_ms:.0f} ms` *(cached prompt &middot; {cached_enc_ms + dec_ms:.0f} ms w/ enc)*"
        return f"`{dec_ms:.0f} ms` *(cached prompt)*"

    def _run_sam3_points(
        pred: SAM3StudentPredictor, cache: dict[str, Any], rgb: np.ndarray,
        pts_np: np.ndarray, lbl_np: np.ndarray, find_all: bool, color: tuple[int, int, int],
    ):
        enc_ms = _ensure_pred(pred, cache, rgb)
        sync_device(pred.device)
        t0 = time.perf_counter()
        if find_all:
            cfa = pred.predict_click_find_all(pts_np[-1:], threshold=DEFAULT_THRESHOLD)
            sync_device(pred.device)
            dec_ms = 1000.0 * (time.perf_counter() - t0)
            masks = cfa["masks"]
            boxes = cfa["boxes"]
            scores = cfa["scores"]
            seed_m = cfa.get("seed_mask")
            if seed_m is not None and bool(seed_m.any()):
                has_seed = False
                for m_i in masks:
                    inter = np.logical_and(m_i, seed_m).sum()
                    union = np.logical_or(m_i, seed_m).sum()
                    if union > 0 and (inter / union) >= 0.30:
                        has_seed = True
                        break
                if not has_seed:
                    masks = np.concatenate([seed_m[None], masks], axis=0) if len(masks) else seed_m[None]
                    sb = cfa["seed_box"][None]
                    boxes = np.concatenate([sb, boxes], axis=0) if len(boxes) else sb
                    si = np.array([cfa.get("seed_iou", 0.5)], dtype=np.float32)
                    scores = np.concatenate([si, scores], axis=0) if len(scores) else si
            n = len(masks)
            vis = overlay_instances(rgb, masks, boxes, scores, draw_boxes=False) if n else rgb.copy()
            return vis, f"Found **{n} matching objects** · {_fmt_ms(enc_ms, dec_ms, cache['enc_ms'])}"

        pk = _pts_key(pts_np, lbl_np)
        if len(pts_np) > 1 and cache["lr"] is not None and pk[:-1] == cache["pts_key"]:
            start_step = len(pts_np) - 1
            lr = cache["lr"]
        else:
            start_step = 0
            lr = None
        last_step = len(pts_np) - 1
        for step in range(start_step, len(pts_np)):
            mm = step == 0
            m, _, lr = pred.predict_points(
                pts_np[: step + 1],
                lbl_np[: step + 1],
                mask_input=lr,
                multimask_output=mm,
                return_logits_only=(step < last_step),
            )
        cache["pts_key"] = pk
        cache["lr"] = lr
        sync_device(pred.device)
        dec_ms = 1000.0 * (time.perf_counter() - t0)
        return overlay_mask(rgb, m, color), f"`{int(m.sum()):,}` px segmented · {_fmt_ms(enc_ms, dec_ms, cache['enc_ms'])}"

    def _run_sam3_box(
        pred: SAM3StudentPredictor, cache: dict[str, Any], rgb: np.ndarray,
        box_np: np.ndarray, exemplar: bool, color: tuple[int, int, int],
    ):
        enc_ms = _ensure_pred(pred, cache, rgb)
        sync_device(pred.device)
        t0 = time.perf_counter()
        if exemplar:
            ex = pred.predict_exemplar(box_np, threshold=DEFAULT_THRESHOLD)
            sync_device(pred.device)
            dec_ms = 1000.0 * (time.perf_counter() - t0)
            n = len(ex["masks"])
            vis = overlay_instances(rgb, ex["masks"], ex["boxes"], ex["scores"], draw_boxes=True) if n else rgb.copy()
            return vis, f"Found **{n} matching objects** · {_fmt_ms(enc_ms, dec_ms, cache['enc_ms'])}"
        m, _ = pred.predict_box(box_np)
        sync_device(pred.device)
        dec_ms = 1000.0 * (time.perf_counter() - t0)
        return overlay_mask(rgb, m, color), f"`{int(m.sum()):,}` px segmented · {_fmt_ms(enc_ms, dec_ms, cache['enc_ms'])}"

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

    def _run_ours_only(rgb: np.ndarray, kind: str, payload: Any, baseline_choice: str) -> tuple[np.ndarray, str]:
        with _gpu_lock:
            _prepare_fair_timing(baseline_choice)
            if kind in ("point", "find_all"):
                pts, lbls = payload
                pts_np, lbl_np = np.array(pts, dtype=np.float32), np.array(lbls, dtype=np.int64)
                v_o, s_o = _run_sam3_points(ours, cache_ours, rgb, pts_np, lbl_np, kind == "find_all", PALETTE_RGB[0])
            elif kind in ("box", "box_exemplar"):
                box_np = np.array(payload, dtype=np.float32)
                v_o, s_o = _run_sam3_box(ours, cache_ours, rgb, box_np, exemplar=(kind == "box_exemplar"), color=PALETTE_RGB[0])
            else:
                prompts = [p.strip() for p in str(payload).split(",") if p.strip()]
                if not prompts:
                    return rgb.copy(), f"**{label_o}:** Type concepts to find."
                v_o, s_o = _run_sam3_text(ours, cache_ours, rgb, prompts)
            _last_active[0] = time.monotonic()
            _last_base[0] = baseline_choice
            return v_o, f"**{label_o}:** {s_o}"

    def _run_baseline_only(rgb: np.ndarray, kind: str, payload: Any, baseline_choice: str) -> tuple[np.ndarray, str]:
        with _gpu_lock:
            if baseline_choice != BASE_CNX and cnx is not None and cnx._state:
                cnx._state.clear()
                cache_cnx["sig"] = None
                cache_cnx["pts_key"] = ()
                cache_cnx["lr"] = None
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
                        if enc_b > 0.0:
                            _last_enc_model[0] = id(l1)
                        m_l1, dec_b = l1.predict_points(pts_np, lbl_np)
                        v_b = overlay_mask(rgb, m_l1, PALETTE_RGB[1])
                        if find_all:
                            cap_b = f"**EfficientViT-SAM (SAM-1, 48M):** 1 object only *(no Find-All)* · {_fmt_ms(enc_b, dec_b, l1._last_enc_ms)}"
                        else:
                            cap_b = f"**EfficientViT-SAM (SAM-1, 48M):** `{int(m_l1.sum()):,}` px · {_fmt_ms(enc_b, dec_b, l1._last_enc_ms)}"
                    else:
                        v_b, cap_b = rgb.copy(), "**EfficientViT-SAM (SAM-1):** not loaded"
                _last_active[0] = time.monotonic()
                _last_base[0] = baseline_choice
                return v_b, cap_b

            if kind in ("box", "box_exemplar"):
                box_np = np.array(payload, dtype=np.float32)
                exemplar = kind == "box_exemplar"
                if baseline_choice == BASE_CNX:
                    if cnx is not None:
                        v_b, s_b = _run_sam3_box(cnx, cache_cnx, rgb, box_np, exemplar=exemplar, color=PALETTE_RGB[1])
                        cap_b = f"**ConvNeXt-SAM3 (186M, 356 MB):** {s_b}"
                    else:
                        v_b, cap_b = rgb.copy(), "**ConvNeXt-SAM3:** not loaded"
                else:
                    if l1 is not None:
                        enc_b = l1.ensure_image(rgb)
                        if enc_b > 0.0:
                            _last_enc_model[0] = id(l1)
                        m_l1, dec_b = l1.predict_box(box_np)
                        v_b = overlay_mask(rgb, m_l1, PALETTE_RGB[1])
                        if exemplar:
                            cap_b = f"**EfficientViT-SAM (SAM-1, 48M):** 1 boxed object only *(no exemplar mode)* · {_fmt_ms(enc_b, dec_b, l1._last_enc_ms)}"
                        else:
                            cap_b = f"**EfficientViT-SAM (SAM-1, 48M):** `{int(m_l1.sum()):,}` px · {_fmt_ms(enc_b, dec_b, l1._last_enc_ms)}"
                    else:
                        v_b, cap_b = rgb.copy(), "**EfficientViT-SAM (SAM-1):** not loaded"
                _last_active[0] = time.monotonic()
                _last_base[0] = baseline_choice
                return v_b, cap_b

            prompts = [p.strip() for p in str(payload).split(",") if p.strip()]
            if not prompts:
                return rgb.copy(), ""
            if baseline_choice == BASE_CNX:
                if cnx is not None:
                    v_b, s_b = _run_sam3_text(cnx, cache_cnx, rgb, prompts)
                    cap_b = f"**ConvNeXt-SAM3 (186M, 356 MB):** {s_b}"
                else:
                    v_b, cap_b = rgb.copy(), "**ConvNeXt-SAM3:** not loaded"
            else:
                v_b, cap_b = rgb.copy(), "**EfficientViT-SAM (SAM-1, 48M):** Cannot accept text prompts"
            _last_active[0] = time.monotonic()
            _last_base[0] = baseline_choice
            return v_b, cap_b

    def _run_prompt(rgb: np.ndarray, kind: str, payload: Any, baseline_choice: str):
        if kind in ("point", "find_all"):
            prompt_vis = draw_click_markers(rgb, payload[0], payload[1])
        elif kind in ("box", "box_exemplar"):
            prompt_vis = draw_box_outline(rgb, payload)
        else:
            prompt_vis = rgb
        v_o, cap_o = _run_ours_only(rgb, kind, payload, baseline_choice)
        v_b, cap_b = _run_baseline_only(rgb, kind, payload, baseline_choice)
        return prompt_vis, v_o, v_b, cap_o, cap_b

    # ---- Precompute Scene 1 so page opens already populated ----
    default_base = BASE_L1 if l1 is not None else BASE_CNX
    main_tid = threading.get_ident()
    warmed_threads.add(main_tid)
    warmed_base_threads.add((main_tid, default_base))
    init_raw = load_example_rgb(SCENES[0]["file"])
    init_pts = [list(p) for p in SCENES[0]["pts"]]
    init_lbls = list(SCENES[0]["lbls"])
    init_last = ("point", (init_pts, init_lbls))
    init_in_vis, init_ours_vis, init_base_vis, init_cap_o, init_cap_b = _run_prompt(
        init_raw, init_last[0], init_last[1], default_base
    )

    # ---- Event Handlers ----
    def _on_page_load(base_choice: str) -> None:
        with _gpu_lock:
            _prepare_fair_timing(base_choice)

    def on_upload(rgb):
        if rgb is None:
            return None, None, None, None, "", "", [], [], [], "", None
        clean = _cap_max_side(rgb, max_side=MAX_UPLOAD_SIDE)
        return (
            clean, clean, None, None,
            f"**{label_o}:** Click an object, draw a box, or type what to find below.",
            "**Comparison Model:** Waiting for prompt.",
            [], [], [], "", None,
        )

    def on_image_clear():
        return None, None, None, "", "", [], [], [], "", None

    def on_clear(raw_rgb):
        if raw_rgb is None:
            return None, None, None, "", "", [], [], [], "", None
        return (
            raw_rgb.copy(), None, None,
            f"**{label_o}:** Click an object, draw a box, or type what to find below.",
            "**Comparison Model:** Waiting for prompt.",
            [], [], [], "", None,
        )

    def on_canvas_click(raw_rgb, shown_rgb, tool, base_choice, pts_st, lbl_st, box_st, evt: gr.SelectData):
        x, y = float(evt.index[0]), float(evt.index[1])
        if raw_rgb is not None:
            rgb = raw_rgb
        elif shown_rgb is not None:
            sh_h, sh_w = shown_rgb.shape[:2]
            rgb = _cap_max_side(shown_rgb, max_side=MAX_UPLOAD_SIDE)
            if rgb.shape[:2] != (sh_h, sh_w):
                x *= float(rgb.shape[1]) / max(1, sh_w)
                y *= float(rgb.shape[0]) / max(1, sh_h)
        else:
            return None, None, None, None, "", "", [], [], [], None

        if tool in ("Box", "Box Exemplar"):
            corners = list(box_st) + [[x, y]]
            if len(corners) < 2:
                preview = draw_click_markers(rgb, corners, [1])
                return (
                    rgb, preview, None, None,
                    f"**{label_o}:** Click the opposite corner to finish the box.",
                    "**Comparison Model:** Waiting for 2nd corner.",
                    [], [], corners, None,
                )
            if max(abs(corners[1][0] - corners[0][0]), abs(corners[1][1] - corners[0][1])) < 4.0:
                keep_first = [corners[0]]
                preview = draw_click_markers(rgb, keep_first, [1])
                return (
                    rgb, preview, gr.update(), gr.update(),
                    f"**{label_o}:** Second corner too close (< 4 px) — click the opposite corner to finish the box.",
                    "**Comparison Model:** Waiting for 2nd corner.",
                    [], [], keep_first, None,
                )
            x1, y1 = min(corners[0][0], corners[1][0]), min(corners[0][1], corners[1][1])
            x2, y2 = max(corners[0][0], corners[1][0]), max(corners[0][1], corners[1][1])
            kind = "box_exemplar" if tool == "Box Exemplar" else "box"
            last = (kind, [x1, y1, x2, y2])
            p_vis, v_o, v_b, c_o, c_b = _run_prompt(rgb, last[0], last[1], base_choice)
            return rgb, p_vis, v_o, v_b, c_o, c_b, [], [], [], last

        if tool == "Find All":
            pts, lbls = [[x, y]], [1]
            last = ("find_all", (pts, lbls))
            p_vis, v_o, v_b, c_o, c_b = _run_prompt(rgb, last[0], last[1], base_choice)
            return rgb, p_vis, v_o, v_b, c_o, c_b, pts, lbls, [], last

        lb = 1 if (not pts_st or tool != "Subtract (-)") else 0
        pts = list(pts_st) + [[x, y]]
        lbls = list(lbl_st) + [lb]
        last = ("point", (pts, lbls))
        p_vis, v_o, v_b, c_o, c_b = _run_prompt(rgb, last[0], last[1], base_choice)
        return rgb, p_vis, v_o, v_b, c_o, c_b, pts, lbls, [], last

    def on_tool_change(raw_rgb, tool, base_choice, pts_st, lbl_st, box_st, last_prompt):
        if raw_rgb is None:
            return gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), [], gr.update()
        if pts_st and tool in ("Point (+)", "Find All"):
            if tool == "Find All":
                pos = [p for p, lb in zip(pts_st, lbl_st) if int(lb) == 1]
                seed_pt = [pos[-1]] if pos else [pts_st[-1]]
                last = ("find_all", (seed_pt, [1]))
            else:
                last = ("point", (pts_st, lbl_st))
            p_vis, v_o, v_b, c_o, c_b = _run_prompt(raw_rgb, last[0], last[1], base_choice)
            return p_vis, v_o, v_b, c_o, c_b, [], last
        if last_prompt is not None and last_prompt[0] in ("box", "box_exemplar") and tool in ("Box", "Box Exemplar"):
            last = ("box_exemplar" if tool == "Box Exemplar" else "box", last_prompt[1])
            p_vis, v_o, v_b, c_o, c_b = _run_prompt(raw_rgb, last[0], last[1], base_choice)
            return p_vis, v_o, v_b, c_o, c_b, [], last
        if box_st:
            return (
                raw_rgb.copy(), None, None,
                f"**{label_o}:** Click an object, draw a box, or type what to find below.",
                "**Comparison Model:** Waiting for prompt.",
                [], None,
            )
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), [], gr.update()

    def on_base_change(raw_rgb, last_prompt, base_choice):
        if raw_rgb is None or last_prompt is None:
            return gr.update(), gr.update()
        v_b, c_b = _run_baseline_only(raw_rgb, last_prompt[0], last_prompt[1], base_choice)
        return v_b, c_b

    def on_text_submit(raw_rgb, shown_rgb, query, base_choice):
        if raw_rgb is not None:
            rgb = raw_rgb
        elif shown_rgb is not None:
            rgb = _cap_max_side(shown_rgb, max_side=MAX_UPLOAD_SIDE)
        else:
            return None, None, None, None, "", "", [], [], [], None
        last = ("text", query)
        p_vis, v_o, v_b, c_o, c_b = _run_prompt(rgb, last[0], last[1], base_choice)
        return rgb, p_vis, v_o, v_b, c_o, c_b, [], [], [], last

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
        if kind in ("box", "box_exemplar"):
            last = (kind, list(sc["box"]))
            p_vis, v_o, v_b, c_o, c_b = _run_prompt(rgb, last[0], last[1], base_choice)
            tool_val = "Box Exemplar" if kind == "box_exemplar" else "Box"
            return rgb, p_vis, v_o, v_b, c_o, c_b, tool_val, "", [], [], [], last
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
            f"Zero-label unified SAM 3 student (`{meta['tier']}` &middot; `{meta['mb']} MB` &middot; `{meta['res']}\u00d7{meta['res']}`) &middot; "
            f"Click, box, exemplar, find-all, or type concepts"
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
                    label=meta["col_label"],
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
                ["Point (+)", "Subtract (-)", "Box", "Box Exemplar", "Find All"],
                value="Point (+)",
                show_label=False,
                container=False,
                scale=4,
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

        app.load(_on_page_load, inputs=[base_radio], outputs=[])

        in_img.upload(
            on_upload,
            [in_img],
            [raw_st, in_img, out_ours, out_base, cap_ours, cap_base, pts_st, lbl_st, box_st, txt_in, last_st],
        )
        in_img.clear(
            on_image_clear,
            [],
            [raw_st, out_ours, out_base, cap_ours, cap_base, pts_st, lbl_st, box_st, txt_in, last_st],
        )
        in_img.select(
            on_canvas_click,
            [raw_st, in_img, tool_radio, base_radio, pts_st, lbl_st, box_st],
            [raw_st, in_img, out_ours, out_base, cap_ours, cap_base, pts_st, lbl_st, box_st, last_st],
        )
        tool_radio.input(
            on_tool_change,
            [raw_st, tool_radio, base_radio, pts_st, lbl_st, box_st, last_st],
            [in_img, out_ours, out_base, cap_ours, cap_base, box_st, last_st],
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
            [raw_st, in_img, out_ours, out_base, cap_ours, cap_base, pts_st, lbl_st, box_st, last_st],
        )
        find_btn.click(
            on_text_submit,
            [raw_st, in_img, txt_in, base_radio],
            [raw_st, in_img, out_ours, out_base, cap_ours, cap_base, pts_st, lbl_st, box_st, last_st],
        )

    app.launch(server_port=server_port, share=share)


def main() -> None:
    parser = argparse.ArgumentParser(description="EfficientViT-SAM3 — Minimal Single-Screen Demo")
    parser.add_argument("--ckpt", type=str, default=None, help="Explicit checkpoint path for Ours (overrides --fast/--turbo)")
    parser.add_argument("--fast", action="store_true", help="Select 112M Fast checkpoint (checkpoints/efficientvit_sam3_112m.pt)")
    parser.add_argument("--turbo", action="store_true", help="Select 104M Turbo checkpoint (checkpoints/efficientvit_sam3_turbo.pt)")
    parser.add_argument("--fast_ckpt", type=str, default=str(ROOT_DIR / "checkpoints" / "efficientvit_sam3_112m.pt"))
    parser.add_argument("--turbo_ckpt", type=str, default=str(ROOT_DIR / "checkpoints" / "efficientvit_sam3_turbo.pt"))
    parser.add_argument("--l1_ckpt", type=str, default=str(ROOT_DIR / "checkpoints" / "efficientvit_sam_l1.pt"))
    parser.add_argument("--cnx_ckpt", type=str, default=str(ROOT_DIR / "checkpoints" / "convnext_sam3_186m.pt"))
    parser.add_argument("--repos_dir", type=str, default=str(ROOT_DIR / "repos"))
    parser.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu (auto-detected if omitted)")
    parser.add_argument("--img_size", type=int, default=896, help="Inference resolution for Ours (896 matched to ConvNeXt, or 1024)")
    parser.add_argument("--no-baselines", action="store_true", help="Load only EfficientViT-SAM3")
    parser.add_argument("--self-test", action="store_true", help="Run automated verification & exit")
    parser.add_argument("--showcase", action="store_true", help="Export 2x3 comparative showcase card & exit")
    parser.add_argument("--out", type=str, default="docs/figs/fig_demo_showcase.png")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    if args.ckpt is not None:
        selected_ckpt = Path(args.ckpt)
    elif args.turbo:
        selected_ckpt = Path(args.turbo_ckpt)
    elif args.fast:
        selected_ckpt = Path(args.fast_ckpt)
    else:
        selected_ckpt = ROOT_DIR / "checkpoints" / DEFAULT_RELEASE_CKPT_NAME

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

    ours = SAM3StudentPredictor.from_pretrained(
        selected_ckpt, repos_dir=args.repos_dir, device=target_dev, img_size=args.img_size
    )

    if args.self_test:
        run_self_test(ours, l1, cnx, ckpt_path=selected_ckpt)
        return
    if args.showcase:
        generate_showcase_figure(ours, l1, cnx, Path(args.out), ckpt_path=selected_ckpt)
        return
    launch_gradio(ours, l1, cnx, ckpt_path=selected_ckpt, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
