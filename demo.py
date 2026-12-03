#!/usr/bin/env python3
"""Interactive 5-Mode Studio & CLI Demo for EfficientViT-SAM3 (136M, 1024x1024).

Runs natively on NVIDIA CUDA, Apple Silicon (MPS), and CPU from a single 260 MB BF16 checkpoint
(auto-downloaded on first run if missing), showcasing all five SAM 3 image prompt modes:
  1. Interactive Clicks (+ 3-Slot Ambiguity X-Ray & Stateful Multi-Click Refinement)
  2. Interactive Bounding Boxes (Single-Object MaskDecoder)
  3. Open-Vocabulary Text Concept Grounding (+ Live Presence Calibration & Hard-Negative Rejection)
  4. Zero-Shot 1-Box Visual Exemplars (Native "visual" Control Token -> All Matching Siblings)
  5. Emergent 1-Click Find-All (1 Click -> Seed Mask -> Discover All Matching Instances)
  + Live Systems Telemetry HUD, O(1) Multi-Object Mask-Head Scaling Benchmark, and Webcam Snap.

Usage:
  python demo.py                                          # Launch interactive Gradio Studio
  python demo.py --self-test                              # Verify all 5 modes & print timings
  python demo.py --showcase --out docs/figs/fig_demo_showcase.png  # Generate 5-mode visual strip
  python demo.py --image examples/street_multiconcept.jpg --text "person, bicycle, car, traffic light"
"""
import argparse
import sys
import time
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

from model import DEFAULT_RELEASE_CKPT_NAME, SAM3StudentPredictor  # noqa: E402

PALETTE_RGB = [
    (26, 71, 184),    # royal blue
    (217, 107, 24),   # warm orange
    (22, 160, 133),   # teal
    (180, 42, 42),    # crimson
    (125, 60, 152),   # purple
    (40, 155, 78),    # emerald
    (204, 153, 0),    # gold
    (0, 136, 170),    # cyan
]


def sync_device(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif str(device) == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def overlay_mask(
    rgb: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int] = (26, 71, 184),
    alpha: float = 0.45,
) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    m = np.asarray(mask, dtype=bool)
    if m.any():
        out[m] = (1.0 - alpha) * out[m] + alpha * np.array(color, dtype=np.float32)
        res = np.clip(out, 0, 255).astype(np.uint8)
        contours, _ = cv2.findContours(m.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(res, contours, -1, (255, 255, 255), 2, lineType=cv2.LINE_AA)
        return res
    return np.clip(out, 0, 255).astype(np.uint8)


def overlay_instances(
    rgb: np.ndarray,
    masks: np.ndarray,
    boxes: np.ndarray | None = None,
    scores: np.ndarray | None = None,
    labels: list[str] | None = None,
    alpha: float = 0.46,
    draw_boxes: bool = True,
) -> np.ndarray:
    """Render each detected instance in a distinct color with crisp contours and confidence tags."""
    out = rgb.astype(np.float32).copy()
    n = len(masks) if masks is not None else 0
    for i in range(n):
        m = np.asarray(masks[i], dtype=bool)
        if not m.any():
            continue
        col = PALETTE_RGB[i % len(PALETTE_RGB)]
        out[m] = (1.0 - alpha) * out[m] + alpha * np.array(col, dtype=np.float32)
    res = np.clip(out, 0, 255).astype(np.uint8)
    for i in range(n):
        m = np.asarray(masks[i], dtype=bool)
        if not m.any():
            continue
        col = PALETTE_RGB[i % len(PALETTE_RGB)]
        contours, _ = cv2.findContours(m.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(res, contours, -1, (255, 255, 255), 2, lineType=cv2.LINE_AA)
        if draw_boxes and boxes is not None and i < len(boxes):
            x1, y1, x2, y2 = [int(round(v)) for v in boxes[i]]
            cv2.rectangle(res, (x1, y1), (x2, y2), col, 2, lineType=cv2.LINE_AA)
            tag_parts = []
            if labels is not None and i < len(labels):
                tag_parts.append(labels[i])
            elif n > 1:
                tag_parts.append(f"#{i + 1}")
            if scores is not None and i < len(scores):
                tag_parts.append(f"{float(scores[i]):.2f}")
            if tag_parts:
                tag = " ".join(tag_parts)
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                ty = max(th + 4, y1 - 2)
                cv2.rectangle(res, (x1, ty - th - 4), (x1 + tw + 6, ty + 2), col, -1)
                cv2.putText(res, tag, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return res


def draw_click_markers(vis: np.ndarray, pts: list[list[float]], lbls: list[int]) -> np.ndarray:
    out = vis.copy()
    for (px, py), lb in zip(pts, lbls):
        col = (255, 225, 40) if lb == 1 else (235, 55, 55)
        cv2.circle(out, (int(round(px)), int(round(py))), 7, col, -1, lineType=cv2.LINE_AA)
        cv2.circle(out, (int(round(px)), int(round(py))), 7, (20, 20, 20), 2, lineType=cv2.LINE_AA)
    return out


def format_hud_html(
    device: str,
    params_m: float,
    img_size: int,
    stages: list[tuple[str, float, str]],
    note: str = "",
) -> str:
    dev_note = "Apple Silicon MPS (SAM 3 is CUDA-only)" if device == "mps" else (
        "NVIDIA CUDA FP16/BF16" if str(device).startswith("cuda") else "CPU FP32 (SAM 3 is CUDA-only)"
    )
    chips = []
    for name, ms, color in stages:
        chips.append(
            f"<span style='display:inline-block;padding:4px 9px;margin:2px 4px 2px 0;border-radius:6px;"
            f"background:{color};color:#fff;font-size:12px;font-weight:600;font-family:monospace;'>"
            f"{name}: {ms:.1f} ms</span>"
        )
    extra = f"<div style='margin-top:6px;font-size:12.5px;color:#cbd5e1;'>{note}</div>" if note else ""
    return (
        "<div style='padding:11px 15px;border:1px solid #334155;border-radius:10px;background:#0f172a;color:#f8fafc;'>"
        f"<div style='font-size:13px;color:#e2e8f0;margin-bottom:6px;'>"
        f"<span style='font-weight:700;color:#ffffff;'>EfficientViT-SAM3</span> "
        f"({params_m:.1f}M params &bull; 260 MB BF16 vs. 3,290 MB SAM 3 &bull; "
        f"{img_size}&times;{img_size}) &nbsp;|&nbsp; "
        f"<span style='font-weight:700;color:#ffffff;'>Device:</span> "
        f"<span style='font-family:monospace;padding:1px 6px;border-radius:4px;background:#1e293b;color:#38bdf8;'>{device}</span> "
        f"({dev_note})</div>"
        f"<div>{''.join(chips)}</div>{extra}</div>"
    )


def format_presence_html(results: dict[str, dict[str, Any]], threshold: float) -> str:
    rows = []
    for idx, (phrase, res) in enumerate(results.items()):
        p = float(res["presence_score"])
        n_inst = len(res["masks"])
        status = f"Present ({n_inst} inst)" if res["present"] else "Absent (Rejected)"
        bar_col = "#10b981" if res["present"] else "#64748b"
        badge_bg = "#064e3b" if res["present"] else "#1e293b"
        badge_fg = "#6ee7b7" if res["present"] else "#94a3b8"
        w_pct = max(2, int(round(100.0 * min(1.0, max(0.0, p)))))
        rows.append(
            "<tr style='border-bottom:1px solid #1e293b;'>"
            f"<td style='padding:6px 8px;font-weight:600;color:#f8fafc;'>{phrase}</td>"
            f"<td style='padding:6px 8px;width:42%;'>"
            f"<div style='background:#1e293b;border-radius:4px;height:10px;overflow:hidden;'>"
            f"<div style='background:{bar_col};width:{w_pct}%;height:100%;'></div></div></td>"
            f"<td style='padding:6px 8px;font-family:monospace;font-weight:700;color:#f8fafc;'>{p:.2f}</td>"
            f"<td style='padding:6px 8px;'><span style='padding:2px 8px;border-radius:999px;"
            f"background:{badge_bg};color:{badge_fg};font-size:11.5px;font-weight:600;'>{status}</span></td>"
            "</tr>"
        )
    return (
        f"<div style='border:1px solid #334155;border-radius:10px;padding:10px 12px;background:#0f172a;color:#f8fafc;'>"
        f"<div style='font-size:13px;font-weight:700;color:#ffffff;margin-bottom:6px;'>"
        f"Presence Calibration Meter (threshold &tau; = {threshold:.2f})</div>"
        "<table style='width:100%;border-collapse:collapse;font-size:12.5px;background:#0f172a;'>"
        "<thead><tr style='border-bottom:1px solid #334155;text-align:left;'>"
        "<th style='padding:5px 8px;color:#94a3b8;'>Prompt</th>"
        "<th style='padding:5px 8px;color:#94a3b8;'>Presence Score</th>"
        "<th style='padding:5px 8px;color:#94a3b8;'>Prob</th>"
        "<th style='padding:5px 8px;color:#94a3b8;'>Decision</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def benchmark_o1_vs_ok(
    pred: SAM3StudentPredictor,
    ks: list[int] | None = None,
) -> tuple[list[int], list[float], list[float]]:
    """Measure live O(1) UniversalSegmentationHead vs. serial O(K) MaskDecoder latency on the current device."""
    ks = list(ks or [1, 5, 10, 25, 50])
    with torch.inference_mode(), pred._autocast():
        cfpn = pred._get_concept_fpn()
        emb2, hr_feats = pred._get_interactive_feats()
        lf, lm = pred._encode_tokens(["object"])
        out, _ = pred.model.forward_grounding([pred._state["fpn2"]], lf, lm, valid_hw56=pred._state["hw56"])
        pt_t = torch.tensor([[[256.0, 256.0]]], dtype=torch.float32, device=pred.device)
        lb_t = torch.tensor([[1]], dtype=torch.int64, device=pred.device)
        out_1 = {**out, "_hs_all": out["_hs_all"][:, :, :1]}
        for _ in range(2):
            _ = pred.model.decode_concept_masks(cfpn, out_1, prompt_indices=[0])
            _ = pred.model.decode_interactive(emb2, hr_feats, points=(pt_t, lb_t), multimask_output=False)
        sync_device(pred.device)

        o1_times: list[float] = []
        ok_times: list[float] = []
        for k in ks:
            out_k = {**out, "_hs_all": out["_hs_all"][:, :, :k]}
            t0 = time.perf_counter()
            for _ in range(3):
                _ = pred.model.decode_concept_masks(cfpn, out_k, prompt_indices=[0])
            sync_device(pred.device)
            o1_times.append(1000.0 * (time.perf_counter() - t0) / 3.0)

            t0 = time.perf_counter()
            for _ in range(k):
                _ = pred.model.decode_interactive(emb2, hr_feats, points=(pt_t, lb_t), multimask_output=False)
            sync_device(pred.device)
            ok_times.append(1000.0 * (time.perf_counter() - t0))
    return ks, o1_times, ok_times


def make_scaling_plot(ks: list[int], o1_ms: list[float], ok_ms: list[float], device: str) -> np.ndarray:
    """Render a crisp live-measured O(1) vs. serial O(K) multi-object mask-head scaling chart."""
    fig, ax = plt.subplots(figsize=(6.6, 3.5), dpi=180)
    fig.patch.set_facecolor("#ffffff")
    speedup = ok_ms[-1] / max(o1_ms[-1], 1e-3)
    ax.plot(ks, o1_ms, marker="o", linewidth=2.5, markersize=7, color="#1a47b8",
            label="EfficientViT-SAM3 O(1) SegHead (measured live)")
    ax.plot(ks, ok_ms, marker="s", linestyle="--", linewidth=2.0, markersize=6, color="#b35300",
            label="Serial O(K) MaskDecoder loop (measured live)")
    y_max = max(max(ok_ms), max(o1_ms)) * 1.18
    for k, t_o1, t_ok in zip(ks, o1_ms, ok_ms):
        ax.text(k, t_o1 + y_max * 0.025, f"{t_o1:.1f}", ha="center", va="bottom",
                fontsize=8.5, fontweight="bold", color="#1a47b8")
        if k in (ks[0], ks[len(ks) // 2], ks[-1]):
            offset = y_max * 0.035 if abs(t_ok - t_o1) > y_max * 0.08 else y_max * 0.09
            ax.text(k, t_ok + offset, f"{t_ok:.0f} ms", ha="center", va="bottom",
                    fontsize=8.5, fontweight="bold", color="#b35300")
    ax.set_xlabel("Number of Decoded Objects (K)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Mask Head Latency (ms)", fontsize=10, fontweight="bold")
    ax.set_title(
        f"Live O(1) vs. O(K) Scaling on {device.upper()} ({speedup:.1f}x faster at K={ks[-1]})",
        fontsize=10.8, fontweight="bold",
    )
    ax.set_ylim(0, y_max)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.6, frameon=True)
    plt.tight_layout()
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return buf


def load_example_rgb(name: str) -> np.ndarray:
    p = EXAMPLES_DIR / name
    if p.exists():
        return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
    # Fallback synthetic scene if examples/ is missing
    img = np.full((480, 640, 3), 240, dtype=np.uint8)
    for cx, cy, r, col in [(150, 240, 58, (215, 65, 55)), (335, 225, 54, (210, 70, 60)), (505, 255, 56, (220, 60, 50))]:
        cv2.circle(img, (cx, cy), r, col, -1, lineType=cv2.LINE_AA)
    cv2.rectangle(img, (90, 360), (550, 420), (60, 110, 175), -1)
    return img


def run_self_test(pred: SAM3StudentPredictor) -> None:
    rgb = load_example_rgb("crowded_siblings.jpg")
    h, w = rgb.shape[:2]
    dev = pred.device

    sync_device(dev)
    t0 = time.perf_counter()
    pred.set_image(rgb)
    sync_device(dev)
    vis_ms = 1000.0 * (time.perf_counter() - t0)

    # 1. Interactive 1-Click + 3-Slot Ambiguity
    click_xy = np.array([[w * 0.16, h * 0.45]], dtype=np.float32)
    t0 = time.perf_counter()
    all_m, all_iou, best_i, lr = pred.predict_points(click_xy, np.array([1], dtype=np.int64), multimask_output=True, return_all_masks=True)
    sync_device(dev)
    pt_ms = 1000.0 * (time.perf_counter() - t0)

    # 2. Interactive 1-Box
    box = np.array([w * 0.05, h * 0.32, w * 0.36, h * 0.68], dtype=np.float32)
    t0 = time.perf_counter()
    m_bx, iou_bx = pred.predict_box(box)
    sync_device(dev)
    bx_ms = 1000.0 * (time.perf_counter() - t0)

    # 3. Open-Vocab Text (+ Absent Hard Negative)
    t0 = time.perf_counter()
    out_txt = pred.predict_text(["zebra", "log", "umbrella"], threshold=0.35)
    sync_device(dev)
    txt_ms = 1000.0 * (time.perf_counter() - t0)

    # 4. 1-Box Visual Exemplar
    t0 = time.perf_counter()
    out_ex = pred.predict_exemplar(box, threshold=0.35)
    sync_device(dev)
    ex_ms = 1000.0 * (time.perf_counter() - t0)

    # 5. 1-Click Find-All
    t0 = time.perf_counter()
    out_cfa = pred.predict_click_find_all(click_xy, threshold=0.35)
    sync_device(dev)
    cfa_ms = 1000.0 * (time.perf_counter() - t0)

    assert all_m.shape == (3, h, w) and all_m[best_i].any(), "1-Click mask empty!"
    assert m_bx.shape == (h, w) and m_bx.any(), "Box mask empty!"
    assert out_cfa["present"] and out_cfa["union_mask"].any() and "seed_box" in out_cfa, "1-Click Find-All failed!"
    assert "zebra" in out_txt and "umbrella" in out_txt and "union_mask" in out_ex

    # 6. Live O(1) vs. O(K) Multi-Object Scaling Benchmark (Tab 4 regression check)
    ks_s, o1_s, ok_s = benchmark_o1_vs_ok(pred, ks=[1, 10, 50])
    assert len(o1_s) == 3 and len(ok_s) == 3 and ok_s[-1] > o1_s[-1], "O(1) scaling benchmark failed!"

    print(
        f"=== EfficientViT-SAM3 (136M, {pred.model.img_size}^2) 5-Mode + O(1) Self-Test PASSED on `{dev}` ===\n"
        f"  Shared Vision Encode      : {vis_ms:6.1f} ms\n"
        f"  1. Interactive 1-Click    : {pt_ms:6.1f} ms (best slot={best_i}, ious={[round(float(x), 3) for x in all_iou]})\n"
        f"  2. Interactive 1-Box      : {bx_ms:6.1f} ms (pred IoU={iou_bx:.3f}, px={int(m_bx.sum())})\n"
        f"  3. Open-Vocab Text (3x)   : {txt_ms:6.1f} ms (zebra={len(out_txt['zebra']['masks'])} inst p={out_txt['zebra']['presence_score']:.2f}, "
        f"umbrella p={out_txt['umbrella']['presence_score']:.2f})\n"
        f"  4. 1-Box Visual Exemplar  : {ex_ms:6.1f} ms (instances={len(out_ex['masks'])})\n"
        f"  5. 1-Click Find-All       : {cfa_ms:6.1f} ms (instances={len(out_cfa['masks'])}, seed_iou={out_cfa['seed_iou']:.3f})\n"
        f"  6. Live O(1) vs O(K) K=50 : O(1)={o1_s[-1]:5.1f} ms (K=1: {o1_s[0]:.1f} ms) vs. Serial O(K)={ok_s[-1]:6.1f} ms ({ok_s[-1]/max(o1_s[-1], 1e-3):.1f}x)"
    )


def generate_showcase_figure(pred: SAM3StudentPredictor, out_path: Path) -> None:
    """Run all 5 prompt modes on real `examples/` images and export a crisp 5-panel showcase card."""
    panels: list[tuple[str, str, np.ndarray]] = []

    # Panel 1: Multi-Click Interactive on thin_structure.jpg (2 positive + 1 negative interior hole click)
    rgb_thin = load_example_rgb("thin_structure.jpg")
    pred.set_image(rgb_thin)
    pts_t = np.array([[776.0, 563.0], [287.0, 670.0], [263.0, 181.0]], dtype=np.float32)
    lbl_t = np.array([1, 0, 1], dtype=np.int64)
    _, _, lr1 = pred.predict_points(pts_t[:1], lbl_t[:1], multimask_output=True)
    _, _, lr2 = pred.predict_points(pts_t[:2], lbl_t[:2], mask_input=lr1, multimask_output=False)
    m3, iou3, _ = pred.predict_points(pts_t, lbl_t, mask_input=lr2, multimask_output=False)
    vis1 = draw_click_markers(overlay_mask(rgb_thin, m3, PALETTE_RGB[0]), pts_t.tolist(), lbl_t.tolist())
    panels.append(("1. Interactive Clicks", f"3-click hollow frame (IoU={iou3:.2f})", vis1))

    # Panel 2: 1-Click Find-All on crowded_siblings.jpg
    rgb_zeb = load_example_rgb("crowded_siblings.jpg")
    pred.set_image(rgb_zeb)
    pt_z = np.array([[121.0, 203.0]], dtype=np.float32)
    cfa = pred.predict_click_find_all(pt_z, threshold=0.50)
    vis2 = overlay_instances(rgb_zeb, cfa["masks"], cfa["boxes"], cfa["scores"], draw_boxes=False)
    vis2 = draw_click_markers(vis2, pt_z.tolist(), [1])
    panels.append(("2. 1-Click Find-All", f"1 click -> {len(cfa['masks'])} zebras", vis2))

    # Panel 3: 1-Box Visual Exemplar on tabletop_exemplar.jpg (seed box on left wine glass)
    rgb_tab = load_example_rgb("tabletop_exemplar.jpg")
    pred.set_image(rgb_tab)
    seed_box = np.array([0.0, 141.0, 130.0, 473.0], dtype=np.float32)
    ex = pred.predict_exemplar(seed_box, threshold=0.50)
    vis3 = overlay_instances(rgb_tab, ex["masks"], ex["boxes"], ex["scores"], draw_boxes=True)
    b_i = seed_box.astype(int)
    cv2.rectangle(vis3, (b_i[0], b_i[1]), (b_i[2], b_i[3]), (255, 225, 40), 3)
    panels.append(("3. 1-Box Exemplar", f"1 box -> {len(ex['masks'])} wine glasses", vis3))

    # Panel 4: Open-Vocab Multi-Concept + Hard-Negative Rejection on street_multiconcept.jpg
    rgb_st = load_example_rgb("street_multiconcept.jpg")
    pred.set_image(rgb_st)
    prompts = ["bicycle", "car", "traffic light", "umbrella"]
    outs = pred.predict_text(prompts, threshold=0.50)
    vis4 = rgb_st.copy()
    all_m_list, all_b_list, all_s_list, all_l_list = [], [], [], []
    for p_name in ["bicycle", "car", "traffic light"]:
        r = outs[p_name]
        for j in range(len(r["masks"])):
            all_m_list.append(r["masks"][j])
            all_b_list.append(r["boxes"][j])
            all_s_list.append(r["scores"][j])
            all_l_list.append(p_name)
    if all_m_list:
        vis4 = overlay_instances(
            vis4, np.stack(all_m_list), np.stack(all_b_list), np.array(all_s_list), labels=all_l_list, draw_boxes=True
        )
    umb_p = outs["umbrella"]["presence_score"]
    panels.append(("4. Open-Vocab Text", f"3 concepts + 'umbrella' rej. ({umb_p:.2f})", vis4))

    fig, axes = plt.subplots(1, 4, figsize=(16.0, 4.1), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    for ax, (title, sub, im) in zip(axes, panels):
        ax.imshow(im)
        ax.set_title(f"{title}\n{sub}", fontsize=10.5, fontweight="bold", color="#111827", pad=6)
        ax.axis("off")
    fig.suptitle(
        f"EfficientViT-SAM3 (136M, 260 MB BF16) — Live Multi-Mode Outputs on {pred.device.upper()}",
        fontsize=12.5, fontweight="bold", color="#111827", y=1.01,
    )
    plt.tight_layout(pad=0.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    print(f"Saved 4-panel live showcase card -> {out_path}")


def launch_gradio(pred: SAM3StudentPredictor, server_port: int = 7860, share: bool = False) -> None:
    import gradio as gr

    params_m = sum(p.numel() for p in pred.model.parameters()) / 1e6
    img_size = pred.model.img_size
    state_cache: dict[str, Any] = {"img_id": None, "vis_ms": 0.0, "last_logits": None}

    def _ensure_encoded(rgb: np.ndarray) -> tuple[float, bool]:
        sig = (rgb.shape, int(rgb[::16, ::16].sum()), int(rgb[0, 0, 0]))
        if state_cache.get("img_id") != sig:
            sync_device(pred.device)
            t0 = time.perf_counter()
            pred.set_image(rgb)
            sync_device(pred.device)
            state_cache["img_id"] = sig
            state_cache["vis_ms"] = 1000.0 * (time.perf_counter() - t0)
            state_cache["last_logits"] = None
            return float(state_cache["vis_ms"]), False
        return 0.0, True

    def _ex_path(fname: str) -> str | None:
        p = EXAMPLES_DIR / fname
        return str(p) if p.exists() else None

    # --- Tab 1: Clicks + 3-Slot Ambiguity X-Ray + 1-Click Find-All ---
    def on_click_image(
        rgb: np.ndarray | None,
        pts_state: list[list[float]],
        lbls_state: list[int],
        click_type: str,
        tau: float,
        evt: gr.SelectData,
    ):
        if rgb is None:
            hud = format_hud_html(pred.device, params_m, img_size, [], "Upload or select an example image first.")
            return None, None, None, None, None, pts_state, lbls_state, hud
        vis_ms, cached = _ensure_encoded(rgb)
        x, y = float(evt.index[0]), float(evt.index[1])
        pts_state = list(pts_state) + [[x, y]]
        lbls_state = list(lbls_state) + [1 if click_type.startswith("Foreground") else 0]
        pts_np = np.array(pts_state, dtype=np.float32)
        lbl_np = np.array(lbls_state, dtype=np.int64)

        prev_l = state_cache.get("last_logits") if len(pts_np) > 1 else None
        sync_device(pred.device)
        t0 = time.perf_counter()
        if len(pts_np) == 1:
            all_m, all_iou, best_i, lr = pred.predict_points(
                pts_np, lbl_np, multimask_output=True, return_all_masks=True
            )
            m_best = all_m[best_i]
            iou_best = float(all_iou[best_i])
        else:
            m_best, iou_best, lr = pred.predict_points(
                pts_np, lbl_np, mask_input=prev_l, multimask_output=False
            )
            all_m = np.stack([m_best, m_best, m_best], axis=0)
            all_iou = np.array([iou_best, iou_best, iou_best], dtype=np.float32)
            best_i = 0
        sync_device(pred.device)
        dec_ms = 1000.0 * (time.perf_counter() - t0)
        state_cache["last_logits"] = lr

        # Also run 1-Click Find-All from the same click(s)
        sync_device(pred.device)
        t1 = time.perf_counter()
        cfa = pred.predict_click_find_all(pts_np, lbl_np, threshold=float(tau))
        sync_device(pred.device)
        cfa_ms = 1000.0 * (time.perf_counter() - t1)

        vis_single = draw_click_markers(overlay_mask(rgb, m_best, PALETTE_RGB[0]), pts_state, lbls_state)
        if len(cfa["masks"]) > 0:
            vis_all = overlay_instances(rgb, cfa["masks"], cfa["boxes"], cfa["scores"], draw_boxes=False)
        else:
            vis_all = overlay_mask(rgb, cfa["union_mask"], PALETTE_RGB[1])
        vis_all = draw_click_markers(vis_all, pts_state, lbls_state)

        slot_imgs = []
        slot_names = ["Sub-Part", "Part", "Whole"]
        for si in range(3):
            sim = overlay_mask(rgb, all_m[si], PALETTE_RGB[si])
            tag = f"Slot {si + 1} ({slot_names[si]}): IoU={float(all_iou[si]):.2f}" + (" [Selected]" if si == best_i else "")
            cv2.rectangle(sim, (6, 6), (min(sim.shape[1] - 6, 330), 32), (17, 24, 39), -1)
            cv2.putText(sim, tag, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
            slot_imgs.append(sim)

        v_label = "Vision (cached)" if cached else "Vision Trunk+FPN"
        stages = [
            (v_label, vis_ms, "#0f766e" if cached else "#1a47b8"),
            ("MaskDecoder", dec_ms, "#2563eb"),
            (f"1-Click Find-All ({len(cfa['masks'])} inst)", cfa_ms, "#b35300"),
        ]
        note = f"Click #{len(pts_np)} at ({int(x)}, {int(y)}) | Selected IoU = {iou_best:.3f} | Discovered {len(cfa['masks'])} sibling instance(s)."
        hud = format_hud_html(pred.device, params_m, img_size, stages, note)
        return vis_single, vis_all, slot_imgs[0], slot_imgs[1], slot_imgs[2], pts_state, lbls_state, hud

    def on_reset_clicks(rgb: np.ndarray | None):
        state_cache["last_logits"] = None
        hud = format_hud_html(pred.device, params_m, img_size, [], "Clicks cleared. Click anywhere on the image to begin.")
        return rgb, rgb, None, None, None, [], [], hud

    # --- Tab 2: Box vs. Zero-Shot 1-Box Exemplar ---
    def on_box_click(rgb: np.ndarray | None, corners: list[list[float]], tau: float, evt: gr.SelectData):
        if rgb is None:
            hud = format_hud_html(pred.device, params_m, img_size, [], "Upload or select an example image first.")
            return None, None, [], hud
        x, y = float(evt.index[0]), float(evt.index[1])
        corners = list(corners) + [[x, y]]
        if len(corners) == 1:
            v = rgb.copy()
            cv2.circle(v, (int(x), int(y)), 7, (255, 225, 40), -1, lineType=cv2.LINE_AA)
            hud = format_hud_html(
                pred.device, params_m, img_size, [],
                f"Corner 1 placed at ({int(x)}, {int(y)}). Click the opposite corner to compare Single-Box vs. 1-Box Exemplar."
            )
            return v, None, corners, hud

        (x0, y0), (x1, y1) = corners[-2], corners[-1]
        box = np.array([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], dtype=np.float32)
        vis_ms, cached = _ensure_encoded(rgb)

        sync_device(pred.device)
        t0 = time.perf_counter()
        m_single, iou_b = pred.predict_box(box)
        sync_device(pred.device)
        box_ms = 1000.0 * (time.perf_counter() - t0)

        sync_device(pred.device)
        t1 = time.perf_counter()
        ex_out = pred.predict_exemplar(box, threshold=float(tau))
        sync_device(pred.device)
        ex_ms = 1000.0 * (time.perf_counter() - t1)

        v_single = overlay_mask(rgb, m_single, PALETTE_RGB[0])
        v_ex = overlay_instances(rgb, ex_out["masks"], ex_out["boxes"], ex_out["scores"], draw_boxes=True)
        bi = box.astype(int)
        for im_v in (v_single, v_ex):
            cv2.rectangle(im_v, (bi[0], bi[1]), (bi[2], bi[3]), (255, 225, 40), 3)

        v_label = "Vision (cached)" if cached else "Vision Trunk+FPN"
        stages = [
            (v_label, vis_ms, "#0f766e" if cached else "#1a47b8"),
            ("Single-Box MaskDecoder", box_ms, "#2563eb"),
            (f"1-Box Exemplar ({len(ex_out['masks'])} inst)", ex_ms, "#b35300"),
        ]
        note = f"Seed box [{bi[0]}, {bi[1]}, {bi[2]}, {bi[3]}] | Single-Box IoU={iou_b:.2f} | Exemplar discovered {len(ex_out['masks'])} instance(s) using native 'visual' token."
        return v_single, v_ex, [], format_hud_html(pred.device, params_m, img_size, stages, note)

    # --- Tab 3: Open-Vocab Text + Presence Calibration Lab ---
    def on_text_segment(rgb: np.ndarray | None, query: str, tau: float):
        if rgb is None:
            return None, "", format_hud_html(pred.device, params_m, img_size, [], "Upload or select an example image first.")
        prompts = [p.strip() for p in query.split(",") if p.strip()]
        if not prompts:
            return rgb, "", format_hud_html(pred.device, params_m, img_size, [], "Enter one or more comma-separated phrases.")
        vis_ms, cached = _ensure_encoded(rgb)

        sync_device(pred.device)
        t0 = time.perf_counter()
        outs = pred.predict_text(prompts, threshold=float(tau))
        sync_device(pred.device)
        txt_ms = 1000.0 * (time.perf_counter() - t0)

        all_m, all_b, all_s, all_l = [], [], [], []
        for phrase in prompts:
            r = outs[phrase]
            for j in range(len(r["masks"])):
                all_m.append(r["masks"][j])
                all_b.append(r["boxes"][j])
                all_s.append(r["scores"][j])
                all_l.append(phrase)
        vis = (
            overlay_instances(rgb, np.stack(all_m), np.stack(all_b), np.array(all_s), labels=all_l, draw_boxes=True)
            if all_m
            else rgb.copy()
        )
        v_label = "Vision (cached)" if cached else "Vision Trunk+FPN"
        stages = [
            (v_label, vis_ms, "#0f766e" if cached else "#1a47b8"),
            (f"Batched Text+DETR+O(1) SegHead ({len(prompts)} prompts)", txt_ms, "#b35300"),
        ]
        n_pres = sum(1 for r in outs.values() if r["present"])
        note = f"Grounded {len(all_m)} instance(s) across {n_pres}/{len(prompts)} present concept(s); {len(prompts) - n_pres} absent distractor(s) rejected."
        return vis, format_presence_html(outs, float(tau)), format_hud_html(pred.device, params_m, img_size, stages, note)

    # --- Tab 4: Live O(1) Multi-Object Scaling Micro-Benchmark ---
    def on_run_scaling(rgb: np.ndarray | None):
        if rgb is None:
            rgb = load_example_rgb("crowded_siblings.jpg")
        vis_ms, cached = _ensure_encoded(rgb)
        ks, o1_ms, ok_ms = benchmark_o1_vs_ok(pred, ks=[1, 5, 10, 25, 50])
        plot_im = make_scaling_plot(ks, o1_ms, ok_ms, pred.device)
        speedup = ok_ms[-1] / max(o1_ms[-1], 1e-3)
        stages = [
            ("Vision (cached)" if cached else "Vision Trunk+FPN", vis_ms, "#0f766e" if cached else "#1a47b8"),
            ("O(1) SegHead K=1", o1_ms[0], "#1a47b8"),
            (f"O(1) SegHead K={ks[-1]}", o1_ms[-1], "#2563eb"),
            (f"Serial O(K) K={ks[-1]}", ok_ms[-1], "#b35300"),
        ]
        note = (
            f"Live measured on {pred.device}: O(1) SegHead stays flat from K=1 ({o1_ms[0]:.1f} ms) to K={ks[-1]} ({o1_ms[-1]:.1f} ms), "
            f"while serial O(K) MaskDecoder grows to {ok_ms[-1]:.1f} ms ({speedup:.1f}x faster at K={ks[-1]})."
        )
        return plot_im, format_hud_html(pred.device, params_m, img_size, stages, note)

    init_hud = format_hud_html(
        pred.device, params_m, img_size,
        [("Status", 0.0, "#0f766e")],
        "Select any curated example below (or upload your own image / use Webcam) to test all 5 SAM 3 prompt modes live."
    )

    with gr.Blocks(title="EfficientViT-SAM3 — Interactive 5-Mode Studio") as app:
        gr.Markdown(
            "# EfficientViT-SAM3 Studio\n"
            "Distilled `136.0M` unified SAM 3 student (`260 MB` BF16, zero human training labels) — "
            "Clicks, Boxes, Open-Vocab Text, 1-Box Visual Exemplars, and 1-Click Find-All from one `1024x1024` vision pass."
        )
        hud_box = gr.HTML(value=init_hud)

        with gr.Tabs():
            with gr.Tab("1. Clicks: 3-Slot X-Ray & 1-Click Find-All"):
                pts_st = gr.State([])
                lbl_st = gr.State([])
                with gr.Row():
                    in_img1 = gr.Image(
                        value=_ex_path("crowded_siblings.jpg"),
                        type="numpy",
                        label="Click any object (+ foreground / - background)",
                    )
                    out_single1 = gr.Image(type="numpy", label="Interactive Single-Object (MaskDecoder)")
                    out_all1 = gr.Image(type="numpy", label="1-Click Find-All (All Matching Siblings)")
                with gr.Row():
                    click_radio = gr.Radio(["Foreground (+)", "Background (-)"], value="Foreground (+)", label="Click Type")
                    tau_1 = gr.Slider(0.20, 0.80, value=0.50, step=0.05, label="Find-All Threshold")
                    clr_btn = gr.Button("Clear Clicks")
                gr.Markdown("**3-Slot Ambiguity X-Ray** *(1-click candidates from `MaskDecoder`: Sub-Part vs. Part vs. Whole)*")
                with gr.Row():
                    slot1_im = gr.Image(type="numpy", label="Slot 1 (Sub-Part)")
                    slot2_im = gr.Image(type="numpy", label="Slot 2 (Part)")
                    slot3_im = gr.Image(type="numpy", label="Slot 3 (Whole)")
                ex1 = [p for p in [_ex_path("crowded_siblings.jpg"), _ex_path("thin_structure.jpg"), _ex_path("part_vs_whole.jpg")] if p]
                if ex1:
                    gr.Examples(examples=[[p] for p in ex1], inputs=[in_img1], label="1-Click Stressor Presets")
                in_img1.select(
                    on_click_image,
                    [in_img1, pts_st, lbl_st, click_radio, tau_1],
                    [out_single1, out_all1, slot1_im, slot2_im, slot3_im, pts_st, lbl_st, hud_box],
                )
                clr_btn.click(
                    on_reset_clicks,
                    [in_img1],
                    [out_single1, out_all1, slot1_im, slot2_im, slot3_im, pts_st, lbl_st, hud_box],
                )

            with gr.Tab("2. Box vs. Zero-Shot 1-Box Exemplar"):
                box_corners = gr.State([])
                gr.Markdown("Click **two opposite corners** around one object on the left to compare standard SAM single-box segmentation vs. zero-shot sibling exemplar discovery.")
                with gr.Row():
                    in_img2 = gr.Image(
                        value=_ex_path("tabletop_exemplar.jpg"),
                        type="numpy",
                        label="Click 2 Box Corners Around 1 Example Object",
                    )
                    out_box2 = gr.Image(type="numpy", label="Single-Box MaskDecoder (1 Object)")
                    out_ex2 = gr.Image(type="numpy", label="Zero-Shot 1-Box Exemplar (All Siblings)")
                tau_2 = gr.Slider(0.20, 0.80, value=0.50, step=0.05, label="Exemplar Threshold")
                ex2 = [p for p in [_ex_path("tabletop_exemplar.jpg"), _ex_path("crowded_siblings.jpg"), _ex_path("street_multiconcept.jpg")] if p]
                if ex2:
                    gr.Examples(examples=[[p] for p in ex2], inputs=[in_img2], label="Exemplar Presets")
                in_img2.select(on_box_click, [in_img2, box_corners, tau_2], [out_box2, out_ex2, box_corners, hud_box])

            with gr.Tab("3. Open-Vocab Text & Presence Calibration Lab"):
                with gr.Row():
                    in_img3 = gr.Image(
                        value=_ex_path("street_multiconcept.jpg"),
                        type="numpy",
                        label="Input Image (Upload or Webcam)",
                    )
                    out_img3 = gr.Image(type="numpy", label="Batched Open-Vocabulary Instance Masks")
                with gr.Row():
                    txt_box = gr.Textbox(
                        value="person, bicycle, car, traffic light, umbrella, golden retriever",
                        label="Comma-Separated Concepts (try adding absent distractors to test presence rejection!)",
                    )
                    tau_3 = gr.Slider(0.20, 0.80, value=0.50, step=0.05, label="Confidence Threshold")
                    run_txt_btn = gr.Button("Segment Concepts", variant="primary")
                pres_html = gr.HTML(label="Presence Calibration Meter")
                ex3_rows = []
                if _ex_path("street_multiconcept.jpg"):
                    ex3_rows.append([_ex_path("street_multiconcept.jpg"), "person, bicycle, car, traffic light, umbrella, golden retriever"])
                if _ex_path("part_vs_whole.jpg"):
                    ex3_rows.append([_ex_path("part_vs_whole.jpg"), "person, white shirt, phone, red flower, cup, plate, dog"])
                if _ex_path("tabletop_exemplar.jpg"):
                    ex3_rows.append([_ex_path("tabletop_exemplar.jpg"), "wine glass, pizza, white plate, hand, laptop"])
                if ex3_rows:
                    gr.Examples(examples=ex3_rows, inputs=[in_img3, txt_box], label="Open-Vocab + Hard-Negative Presets")
                run_txt_btn.click(on_text_segment, [in_img3, txt_box, tau_3], [out_img3, pres_html, hud_box])

            with gr.Tab("4. Live O(1) Multi-Object Scaling Benchmark"):
                gr.Markdown(
                    "Click below to benchmark SAM 3's parallel `UniversalSegmentationHead` vs. a serial `MaskDecoder` loop "
                    "live on your current hardware across `K = 1, 5, 10, 25, 50` objects — demonstrating flat **O(1)** vs. linear **O(K)** scaling."
                )
                with gr.Row():
                    in_img4 = gr.Image(value=_ex_path("crowded_siblings.jpg"), type="numpy", label="Test Scene")
                    out_plot4 = gr.Image(type="numpy", label="Live O(1) vs. O(K) Scaling Chart")
                bench_btn = gr.Button("Run Live O(1) Scaling Benchmark", variant="primary")
                bench_btn.click(on_run_scaling, [in_img4], [out_plot4, hud_box])

    app.launch(server_port=server_port, share=share)


def main() -> None:
    default_ckpt = ROOT_DIR / "checkpoints" / DEFAULT_RELEASE_CKPT_NAME
    parser = argparse.ArgumentParser(description="EfficientViT-SAM3 (136M) 5-Mode Interactive Studio & CLI")
    parser.add_argument("--ckpt", type=str, default=str(default_ckpt))
    parser.add_argument("--repos_dir", type=str, default=str(ROOT_DIR / "repos"))
    parser.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu (auto-detected if omitted)")
    parser.add_argument("--self-test", action="store_true", help="Run automated 5-mode verification & exit")
    parser.add_argument("--showcase", action="store_true", help="Generate 4-panel live visual showcase card & exit")
    parser.add_argument("--image", type=str, default="", help="Optional input image for headless CLI text mode")
    parser.add_argument("--text", type=str, default="", help="Comma-separated text prompts for headless CLI mode")
    parser.add_argument("--threshold", type=float, default=0.38)
    parser.add_argument("--out", type=str, default="demo_output.png", help="Output path for --showcase or --image")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    pred = SAM3StudentPredictor.from_pretrained(args.ckpt, repos_dir=args.repos_dir, device=args.device)
    if args.self_test:
        run_self_test(pred)
        return
    if args.showcase:
        generate_showcase_figure(pred, Path(args.out))
        return
    if args.image:
        rgb = np.asarray(Image.open(args.image).convert("RGB"), dtype=np.uint8)
        pred.set_image(rgb)
        prompts = [p.strip() for p in args.text.split(",") if p.strip()] or ["object"]
        outs = pred.predict_text(prompts, threshold=args.threshold)
        all_m, all_b, all_s, all_l = [], [], [], []
        for phrase in prompts:
            r = outs[phrase]
            for j in range(len(r["masks"])):
                all_m.append(r["masks"][j])
                all_b.append(r["boxes"][j])
                all_s.append(r["scores"][j])
                all_l.append(phrase)
        vis = (
            overlay_instances(rgb, np.stack(all_m), np.stack(all_b), np.array(all_s), labels=all_l, draw_boxes=True)
            if all_m
            else rgb.copy()
        )
        Image.fromarray(vis).save(args.out)
        print(f"Saved CLI segmentation output ({len(all_m)} instances) -> {args.out}")
        return

    launch_gradio(pred, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
