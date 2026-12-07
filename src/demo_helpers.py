"""Rendering, baseline wrapper, prewarming, self-test, and showcase helpers for demo.py."""
from __future__ import annotations

import os
import sys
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
import torch
import torch.nn.functional as F
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR, EXAMPLES_DIR = ROOT_DIR / "src", ROOT_DIR / "examples"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from model import SAM3StudentPredictor, _patch_sam3_device_portability, ensure_repo_paths, fuse_eval_conv_bn  # noqa: E402

EVIT_SAM_L1_URL = "https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/efficientvit_sam_l1.pt"
DEFAULT_THRESHOLD, MAX_UPLOAD_SIDE = 0.50, 1600
BASE_CNX, BASE_L1 = "ConvNeXt-SAM3 (186M)", "EfficientViT-SAM (SAM-1, 48M)"
PALETTE_RGB = [(34, 118, 224), (234, 114, 34), (36, 174, 104), (216, 56, 62), (138, 74, 210), (16, 166, 176), (224, 172, 24), (204, 62, 148)]
SCENES = [
    {"file": "bed_part_trap.jpg", "caption": "Bed · 1-Click Ambiguity", "kind": "point", "pts": [[485.0, 298.0]], "lbls": [1]},
    {"file": "crowded_siblings.jpg", "caption": "Zebras · 1-Click Find All", "kind": "find_all", "pts": [[121.0, 203.0]], "lbls": [1]},
    {"file": "tabletop_exemplar.jpg", "caption": "Wine Glasses · 1-Box Exemplar", "kind": "box_exemplar", "box": [0.0, 141.0, 130.0, 473.0]},
    {"file": "street_multiconcept.jpg", "caption": "City Street · Text Prompt", "kind": "text", "text": "bicycle, car, traffic light, umbrella"},
    {"file": "thin_structure.jpg", "caption": "Bike Frame · Thin Edges", "kind": "point", "pts": [[776.0, 563.0], [287.0, 670.0], [263.0, 181.0]], "lbls": [1, 0, 1]},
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
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w = arr.shape[:2]
    if max(h, w) <= max_side:
        return arr.copy()
    sc = float(max_side) / float(max(h, w))
    return cv2.resize(arr, (max(1, int(round(w * sc))), max(1, int(round(h * sc)))), interpolation=cv2.INTER_AREA)


def _describe_ours(ours: SAM3StudentPredictor, ckpt_path: Path | None = None) -> dict[str, Any]:
    pm = sum(p.numel() for p in ours.model.parameters()) / 1e6
    tier, res = f"{int(round(pm))}M", int(ours.model.img_size)
    mb = int(round(ckpt_path.stat().st_size / (1024.0 * 1024.0))) if (ckpt_path and ckpt_path.exists()) else int(round(pm * 1.915))
    return {"tier": tier, "params_m": pm, "mb": mb, "res": res, "short": f"Ours ({tier}, {mb} MB, {res}\u00d7{res})", "col_label": f"EfficientViT-SAM3 (Ours \u00b7 {tier}, {mb} MB)"}


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int] = (34, 118, 224), alpha: float = 0.48) -> np.ndarray:
    out, m = rgb.copy(), mask.astype(bool)
    if not m.any():
        return out
    out[m] = np.clip((1.0 - alpha) * out[m].astype(np.float32) + alpha * np.array(color, np.float32), 0, 255).astype(np.uint8)
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (255, 255, 255), 2, lineType=cv2.LINE_AA)
    return out


def overlay_instances(rgb: np.ndarray, masks: np.ndarray, boxes: np.ndarray | None = None, scores: np.ndarray | None = None, labels: list[str] | None = None, draw_boxes: bool = True) -> np.ndarray:
    if len(masks) == 0:
        return rgb.copy()
    canvas, cnts_all = rgb.astype(np.float32), []
    for i, m_raw in enumerate(masks):
        m = m_raw.astype(bool)
        if not m.any():
            continue
        canvas[m] = 0.55 * canvas[m] + 0.45 * np.array(PALETTE_RGB[i % len(PALETTE_RGB)], np.float32)
        cnts_all.extend(cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
    out = np.clip(canvas, 0, 255).astype(np.uint8)
    if cnts_all:
        cv2.drawContours(out, cnts_all, -1, (255, 255, 255), 2, lineType=cv2.LINE_AA)
    if draw_boxes and boxes is not None:
        h, w = out.shape[:2]
        for i, bx in enumerate(boxes):
            col = PALETTE_RGB[i % len(PALETTE_RGB)]
            x1, y1, x2, y2 = [max(0, min((w if k % 2 == 0 else h) - 1, int(round(v)))) for k, v in enumerate(bx)]
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 2, lineType=cv2.LINE_AA)
            tag = labels[i] if (labels and i < len(labels)) else ""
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
        c = (int(round(px)), int(round(py)))
        cv2.circle(out, c, 7, (255, 225, 40) if lb == 1 else (235, 55, 55), -1, lineType=cv2.LINE_AA)
        cv2.circle(out, c, 7, (20, 20, 20), 2, lineType=cv2.LINE_AA)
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
    cv2.circle(img, (200, 240), 70, (215, 65, 55), -1); cv2.circle(img, (440, 240), 70, (215, 65, 55), -1)
    return img


class EfficientViTSamL1Baseline:
    """MPS/CUDA/CPU wrapper for MIT Han Lab's EfficientViT-SAM-L1 (SAM-1, 48M)."""

    def __init__(self, ckpt_path: Path, repos_dir: Path, device: str):
        ensure_repo_paths(repos_dir)
        _patch_sam3_device_portability()
        if not ckpt_path.exists():
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = ckpt_path.with_suffix(".pt.download")
            print(f"[Baseline] Downloading EfficientViT-SAM-L1 -> {ckpt_path} ...", flush=True)
            urllib.request.urlretrieve(EVIT_SAM_L1_URL, str(tmp))
            os.replace(tmp, ckpt_path)
        from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor
        from efficientvit.sam_model_zoo import create_efficientvit_sam_model

        self.device = device
        m = create_efficientvit_sam_model("efficientvit-sam-l1", pretrained=True, weight_url=str(ckpt_path)).eval()
        fuse_eval_conv_bn(m)
        if str(device) == "mps":
            def _cpu_post(mod_self, masks, input_size, original_size):
                c = F.interpolate(masks.float().cpu(), (mod_self.image_size[0], mod_self.image_size[0]), mode="bilinear", align_corners=False)[..., : input_size[0], : input_size[1]]
                return F.interpolate(c, original_size, mode="bilinear", align_corners=False)
            m.postprocess_masks = types.MethodType(_cpu_post, m)
        self.model = m.to(device).eval()
        self.pred = EfficientViTSamPredictor(self.model)
        self._img_id, self._last_enc_ms, self._pts_key, self._low_res = None, 0.0, (), None

    def ensure_image(self, rgb: np.ndarray) -> float:
        sig = _img_sig(rgb)
        if self._img_id != sig:
            sync_device(self.device); t0 = time.perf_counter()
            self.pred.set_image(rgb); sync_device(self.device)
            self._img_id, self._pts_key, self._low_res, self._last_enc_ms = sig, (), None, 1000.0 * (time.perf_counter() - t0)
            return self._last_enc_ms
        return 0.0

    @torch.inference_mode()
    def predict_points(self, pts: np.ndarray, lbls: np.ndarray) -> tuple[np.ndarray, float]:
        sync_device(self.device); t0 = time.perf_counter()
        pk = _pts_key(pts, lbls)
        start, lr = (len(pts) - 1, self._low_res) if (len(pts) > 1 and self._low_res is not None and pk[:-1] == self._pts_key) else (0, None)
        for step in range(start, len(pts)):
            ms, sc, lr_all = self.pred.predict(point_coords=pts[: step + 1], point_labels=lbls[: step + 1], mask_input=lr, multimask_output=(step == 0))
            best = int(np.argmax(sc)) if step == 0 else 0
            mask, lr = ms[best].astype(bool), lr_all[best : best + 1]
        self._pts_key, self._low_res = pk, lr
        sync_device(self.device)
        return mask, 1000.0 * (time.perf_counter() - t0)

    @torch.inference_mode()
    def predict_box(self, box_xyxy: np.ndarray) -> tuple[np.ndarray, float]:
        sync_device(self.device); t0 = time.perf_counter()
        ms, _, _ = self.pred.predict(box=box_xyxy, multimask_output=False)
        sync_device(self.device)
        return ms[0].astype(bool), 1000.0 * (time.perf_counter() - t0)


def _prewarm_models(ours: SAM3StudentPredictor, l1: EfficientViTSamL1Baseline | None, cnx: SAM3StudentPredictor | None) -> None:
    rgb = load_example_rgb("street_multiconcept.jpg")
    pts3, lbls3, bx = np.array([[200.0, 300.0], [220.0, 310.0], [180.0, 290.0]], np.float32), np.array([1, 0, 1], np.int64), np.array([100.0, 150.0, 260.0, 320.0], np.float32)
    if l1 is not None:
        l1.ensure_image(rgb); l1.predict_points(pts3[:1], lbls3[:1]); l1.predict_box(bx); l1.pred.reset_image()
        l1._img_id, l1._pts_key, l1._low_res = None, (), None
        sync_device(l1.device)
    for pred in (cnx, ours):
        if pred is None:
            continue
        pred.set_image(rgb)
        _, _, lr1 = pred.predict_points(pts3[:1], lbls3[:1], multimask_output=True, return_logits_only=True)
        _, _, lr2 = pred.predict_points(pts3[:2], lbls3[:2], mask_input=lr1, multimask_output=False, return_logits_only=True)
        pred.predict_points(pts3[:3], lbls3[:3], mask_input=lr2, multimask_output=False)
        pred.predict_box(bx); pred.predict_exemplar(bx, threshold=DEFAULT_THRESHOLD); pred.predict_text(["bicycle", "car", "traffic light", "umbrella"], threshold=DEFAULT_THRESHOLD)
        pred.clear_text_cache()
        if pred is not ours:
            pred._state.clear()
        sync_device(pred.device)


def run_self_test(ours: SAM3StudentPredictor, l1: EfficientViTSamL1Baseline | None, cnx: SAM3StudentPredictor | None, ckpt_path: Path | None = None) -> None:
    meta = _describe_ours(ours, ckpt_path)
    _prewarm_models(ours, l1, cnx)
    rgb_bed, pt_bed, lb_bed = load_example_rgb("bed_part_trap.jpg"), np.array([[485.0, 298.0]], np.float32), np.array([1], np.int64)
    ours.set_image(rgb_bed); m_o, iou_o, _ = ours.predict_points(pt_bed, lb_bed, multimask_output=True)
    l1_px = (l1.ensure_image(rgb_bed), int(l1.predict_points(pt_bed, lb_bed)[0].sum()))[1] if l1 is not None else -1

    rgb_st, prompts = load_example_rgb("street_multiconcept.jpg"), ["bicycle", "car", "traffic light", "umbrella"]
    sync_device(ours.device); t0 = time.perf_counter(); ours.set_image(rgb_st); o_txt = ours.predict_text(prompts, threshold=DEFAULT_THRESHOLD); sync_device(ours.device)
    o_ms, o_n = 1000.0 * (time.perf_counter() - t0), sum(len(o_txt[k]["masks"]) for k in prompts[:3])
    c_n, c_ms = -1, -1.0
    if cnx is not None:
        sync_device(cnx.device); t0 = time.perf_counter(); cnx.set_image(rgb_st); c_txt = cnx.predict_text(prompts, threshold=DEFAULT_THRESHOLD); sync_device(cnx.device)
        c_ms, c_n = 1000.0 * (time.perf_counter() - t0), sum(len(c_txt[k]["masks"]) for k in prompts[:3])

    rgb_tab, box_wg = load_example_rgb("tabletop_exemplar.jpg"), np.array([0.0, 141.0, 130.0, 473.0], np.float32)
    ours.set_image(rgb_tab); sync_device(ours.device)
    t0 = time.perf_counter(); m_bx, _ = ours.predict_box(box_wg); sync_device(ours.device); bx_ms = 1000.0 * (time.perf_counter() - t0)
    t0 = time.perf_counter(); o_ex = ours.predict_exemplar(box_wg, threshold=DEFAULT_THRESHOLD); sync_device(ours.device); ex_ms = 1000.0 * (time.perf_counter() - t0)

    rgb_bk, pts_bk, lbls_bk = load_example_rgb("thin_structure.jpg"), np.array(SCENES[4]["pts"], np.float32), np.array(SCENES[4]["lbls"], np.int64)
    ours.set_image(rgb_bk); sync_device(ours.device); t0, lr = time.perf_counter(), None
    for s in range(len(pts_bk)):
        m_bk, _, lr = ours.predict_points(pts_bk[: s + 1], lbls_bk[: s + 1], mask_input=lr, multimask_output=(s == 0), return_logits_only=(s < len(pts_bk) - 1))
    sync_device(ours.device); bk_ms = 1000.0 * (time.perf_counter() - t0)

    assert m_o.sum() > 20000 and o_n >= 8 and not o_txt["umbrella"]["present"] and len(o_ex["masks"]) >= 4 and m_bx.sum() > 10000 and m_bk.sum() > 20000 and bk_ms < 150.0 and bx_ms < 100.0
    print(
        f"=== EfficientViT-SAM3 ({meta['tier']}, {meta['mb']} MB, {meta['res']}^2) Demo Self-Test PASSED on `{ours.device}` ===\n"
        f"  1. Bed Click    : SAM-1 L1 = {l1_px} px vs. Ours = {int(m_o.sum())} px (IoU={iou_o:.2f})\n"
        f"  2. Street Text  : Ours = {o_n} inst ({o_ms:.0f} ms e2e) vs. ConvNeXt-186M = {c_n} inst ({c_ms:.0f} ms e2e)\n"
        f"  3. Box / Exemp  : 1-Box = {int(m_bx.sum())} px ({bx_ms:.0f} ms) | Exemplar = {len(o_ex['masks'])} glasses ({ex_ms:.0f} ms)\n"
        f"  4. Bike 3-Click : {int(m_bk.sum())} px ({bk_ms:.0f} ms dec — prewarmed)"
    )


def generate_showcase_figure(ours: SAM3StudentPredictor, l1: EfficientViTSamL1Baseline | None, cnx: SAM3StudentPredictor | None, out_path: Path, ckpt_path: Path | None = None) -> None:
    meta, tier = _describe_ours(ours, ckpt_path), _describe_ours(ours, ckpt_path)["tier"]
    rgb_bed, pt_bed, lb_bed = load_example_rgb("bed_part_trap.jpg"), np.array([[485.0, 298.0]], np.float32), np.array([1], np.int64)
    ours.set_image(rgb_bed); m_o_bed, _, _ = ours.predict_points(pt_bed, lb_bed, multimask_output=True)
    vis_o1 = draw_click_markers(overlay_mask(rgb_bed, m_o_bed, PALETTE_RGB[0]), pt_bed.tolist(), [1])
    vis_b1, b1_sub = (draw_click_markers(overlay_mask(rgb_bed, (l1.ensure_image(rgb_bed), l1.predict_points(pt_bed, lb_bed)[0])[1], PALETTE_RGB[1]), pt_bed.tolist(), [1]), "EfficientViT-SAM-L1 (SAM-1): Part Trap") if l1 else (draw_click_markers(rgb_bed, pt_bed.tolist(), [1]), "Input Click")

    rgb_st, prompts = load_example_rgb("street_multiconcept.jpg"), ["bicycle", "car", "traffic light", "umbrella"]
    def _render_txt(im, d):
        ms, bs, ss, ls = [], [], [], []
        for k in prompts[:3]:
            for m, b, s in zip(d[k]["masks"], d[k]["boxes"], d[k]["scores"]):
                ms.append(m); bs.append(b); ss.append(s); ls.append(k)
        return (overlay_instances(im, np.stack(ms), np.stack(bs), np.array(ss), labels=ls) if ms else im.copy()), len(ms)
    ours.set_image(rgb_st); o_txt = ours.predict_text(prompts, threshold=DEFAULT_THRESHOLD); vis_o2, n_o2 = _render_txt(rgb_st, o_txt)
    if cnx:
        cnx.set_image(rgb_st); c_txt = cnx.predict_text(prompts, threshold=DEFAULT_THRESHOLD); vis_b2, n_b2 = _render_txt(rgb_st, c_txt)
        b2_sub = f"ConvNeXt-SAM3 (186M): {n_b2} inst ('umbrella' {c_txt['umbrella']['presence_score']:.2f})"
    else:
        vis_b2, b2_sub = rgb_st, "Input Street"

    rgb_tab, box_wg = load_example_rgb("tabletop_exemplar.jpg"), np.array([0.0, 141.0, 130.0, 473.0], np.float32)
    ours.set_image(rgb_tab); o_ex = ours.predict_exemplar(box_wg, threshold=DEFAULT_THRESHOLD)
    vis_o3 = draw_box_outline(overlay_instances(rgb_tab, o_ex["masks"], o_ex["boxes"], o_ex["scores"], draw_boxes=True), box_wg.tolist())
    vis_b3, b3_sub = (draw_box_outline(overlay_mask(rgb_tab, (l1.ensure_image(rgb_tab), l1.predict_box(box_wg)[0])[1], PALETTE_RGB[1]), box_wg.tolist()), "EfficientViT-SAM-L1 (SAM-1): 1 glass only") if l1 else (rgb_tab, "Input Box")

    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.6), dpi=200); fig.patch.set_facecolor("#ffffff")
    for r, c, im, ttl in [
        (0, 0, vis_b1, f"1. 1-Click Ambiguity\n{b1_sub}"), (0, 1, vis_b2, f"2. Open-Vocab Text\n{b2_sub}"), (0, 2, vis_b3, f"3. 1-Box Visual Exemplar\n{b3_sub}"),
        (1, 0, vis_o1, f"EfficientViT-SAM3 (Ours, {tier}): {int(m_o_bed.sum()):,} px"), (1, 1, vis_o2, f"EfficientViT-SAM3 (Ours, {tier}): {n_o2} inst ('umbrella' {o_txt['umbrella']['presence_score']:.2f})"), (1, 2, vis_o3, f"EfficientViT-SAM3 (Ours, {tier}): {len(o_ex['masks'])} glasses"),
    ]:
        axes[r, c].imshow(im); axes[r, c].set_title(ttl, fontsize=10.2, fontweight="bold", color="#111827", pad=5); axes[r, c].axis("off")
    fig.suptitle(f"EfficientViT-SAM3 ({tier}, {meta['mb']} MB, {meta['res']}\u00d7{meta['res']}) vs. Baselines — Live Outputs on {ours.device.upper()}", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(pad=0.6); out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="#ffffff"); plt.close(fig)
    print(f"Saved 2x3 comparative showcase card -> {out_path}")
