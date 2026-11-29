#!/usr/bin/env python3
"""Interactive 5-Mode Gradio Web App & CLI Demo for Single-Decoder Unified EfficientViT-SAM3.

Capabilities from ONE shared `768^2` vision pass and ONE universal high-resolution `MaskDecoder`:
  1. Interactive Point Clicks (`predict_points`, stateful multi-click refinement)
  2. Interactive Bounding Boxes (`predict_box`)
  3. Open-Vocabulary Text Concept Segmentation (`predict_text`)
  4. Zero-Shot 1-Box Visual Exemplars (`predict_exemplar`, `1.5 KB` control-token register)
  5. Emergent `1-Click Find-All` (`predict_click_find_all`, 1 click -> all sibling instances!)

Usage:
  python demo.py                                    # Launch Gradio web UI (auto-selects cuda / mps / cpu)
  python demo.py --self-test                        # Run automated 5-mode verification & print latencies
  python demo.py --image path.jpg --text "person"   # Run headless CLI text segmentation -> demo_output.png
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from predictor import UnifiedSAM3Predictor  # noqa: E402

PALETTE_RGB = [
    (19, 100, 196),
    (230, 126, 34),
    (40, 180, 99),
    (155, 89, 182),
    (231, 76, 60),
    (22, 160, 133),
]


def default_paths() -> tuple[Path, Path]:
    local_ckpt = ROOT_DIR / "checkpoints" / "unified_efficientvit_sam3_bf16.pt"
    cluster_ckpt = Path("/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_efficientvit_sam3_bf16.pt")
    ckpt = local_ckpt if local_ckpt.exists() else cluster_ckpt

    local_repos = ROOT_DIR / "repos"
    cluster_repos = Path("/home/harshila/tinyml_sam3/repos")
    repos = local_repos if (local_repos / "sam3").exists() else cluster_repos
    return ckpt, repos


def sync_device(device: str) -> None:
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def overlay_mask(
    rgb: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int] = (19, 100, 196),
    alpha: float = 0.46,
) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    m = mask.astype(bool)
    if m.any():
        out[m] = (1.0 - alpha) * out[m] + alpha * np.array(color, dtype=np.float32)
        u8 = m.astype(np.uint8) * 255
        contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        res = np.clip(out, 0, 255).astype(np.uint8)
        cv2.drawContours(res, contours, -1, (255, 255, 255), 2, lineType=cv2.LINE_AA)
        return res
    return np.clip(out, 0, 255).astype(np.uint8)


def make_synthetic_demo_scene(h: int = 480, w: int = 640) -> np.ndarray:
    """Create a clean multi-object geometric scene when running `--self-test` without external image files."""
    img = np.full((h, w, 3), 240, dtype=np.uint8)
    for cx, cy, r, col in [(150, 240, 58, (215, 65, 55)), (335, 225, 54, (210, 70, 60)), (505, 255, 56, (220, 60, 50))]:
        cv2.circle(img, (cx, cy), r, col, -1, lineType=cv2.LINE_AA)
        cv2.circle(img, (cx - 16, cy - 16), r // 4, (250, 160, 150), -1, lineType=cv2.LINE_AA)
    cv2.rectangle(img, (90, 360), (550, 420), (60, 110, 175), -1)
    return img


def run_self_test(pred: UnifiedSAM3Predictor) -> None:
    rgb = make_synthetic_demo_scene()
    dev = pred.device

    sync_device(dev)
    t0 = time.perf_counter()
    pred.set_image(rgb, compute_grounding=True)
    sync_device(dev)
    vis_ms = 1000.0 * (time.perf_counter() - t0)

    t0 = time.perf_counter()
    m_pt, iou_pt = pred.predict_points(np.array([[150.0, 240.0]], dtype=np.float32), np.array([1], dtype=np.int32))
    sync_device(dev)
    pt_ms = 1000.0 * (time.perf_counter() - t0)

    t0 = time.perf_counter()
    m_bx, iou_bx = pred.predict_box(np.array([90.0, 180.0, 210.0, 300.0], dtype=np.float32))
    sync_device(dev)
    bx_ms = 1000.0 * (time.perf_counter() - t0)

    t0 = time.perf_counter()
    out_txt = pred.predict_text(["red circle", "blue bar"], threshold=0.35)
    sync_device(dev)
    txt_ms = 1000.0 * (time.perf_counter() - t0)

    t0 = time.perf_counter()
    out_ex = pred.predict_exemplar(np.array([92.0, 182.0, 208.0, 298.0], dtype=np.float32), threshold=0.35)
    sync_device(dev)
    ex_ms = 1000.0 * (time.perf_counter() - t0)

    t0 = time.perf_counter()
    out_cfa = pred.predict_click_find_all(np.array([[150.0, 240.0]], dtype=np.float32), threshold=0.35)
    sync_device(dev)
    cfa_ms = 1000.0 * (time.perf_counter() - t0)

    assert m_pt.shape == rgb.shape[:2] and m_pt.any(), "1-Click mask empty!"
    assert m_bx.shape == rgb.shape[:2] and m_bx.any(), "Box mask empty!"
    assert out_cfa["union_mask"].shape == rgb.shape[:2] and out_cfa["union_mask"].any(), "1-Click Find-All empty!"
    assert len(out_txt) == 2 and "union_mask" in out_ex

    print(
        f"=== UnifiedSAM3Predictor 5-Mode Self-Test PASSED on `{dev}` ===\n"
        f"  Shared 768^2 Vision Encode : {vis_ms:6.1f} ms\n"
        f"  1. Interactive 1-Click     : {pt_ms:6.1f} ms (pred IoU={iou_pt:.3f}, px={int(m_pt.sum())})\n"
        f"  2. Interactive 1-Box       : {bx_ms:6.1f} ms (pred IoU={iou_bx:.3f}, px={int(m_bx.sum())})\n"
        f"  3. Open-Vocab Text (2x)    : {txt_ms:6.1f} ms\n"
        f"  4. 1-Box Visual Exemplar   : {ex_ms:6.1f} ms (instances={len(out_ex['masks'])})\n"
        f"  5. 1-Click Find-All        : {cfa_ms:6.1f} ms (instances={len(out_cfa['masks'])}, union_px={int(out_cfa['union_mask'].sum())})"
    )


def launch_gradio(pred: UnifiedSAM3Predictor, server_port: int = 7860, share: bool = False) -> None:
    import gradio as gr

    state_cache: dict[str, Any] = {"img_id": None}

    def _ensure_encoded(rgb: np.ndarray) -> float:
        sig = (rgb.shape, int(rgb.sum()), int(rgb[0, 0, 0]))
        if state_cache.get("img_id") != sig:
            sync_device(pred.device)
            t0 = time.perf_counter()
            pred.set_image(rgb, compute_grounding=True)
            sync_device(pred.device)
            state_cache["img_id"] = sig
            state_cache["vis_ms"] = 1000.0 * (time.perf_counter() - t0)
            state_cache["last_logits"] = None
        return float(state_cache.get("vis_ms", 0.0))

    def on_click_image(
        rgb: np.ndarray | None,
        pts_state: list[list[float]],
        lbls_state: list[int],
        click_type: str,
        mode: str,
        tau: float,
        evt: gr.SelectData,
    ):
        if rgb is None:
            return None, pts_state, lbls_state, "Upload an image first."
        vis_ms = _ensure_encoded(rgb)
        x, y = float(evt.index[0]), float(evt.index[1])
        pts_state = list(pts_state) + [[x, y]]
        lbls_state = list(lbls_state) + [1 if click_type.startswith("Foreground") else 0]
        pts_np = np.array(pts_state, dtype=np.float32)
        lbl_np = np.array(lbls_state, dtype=np.int32)

        sync_device(pred.device)
        t0 = time.perf_counter()
        if mode.startswith("Emergent 1-Click Find-All"):
            res = pred.predict_click_find_all(pts_np, lbl_np, threshold=float(tau))
            sync_device(pred.device)
            p_ms = 1000.0 * (time.perf_counter() - t0)
            vis = overlay_mask(rgb, res["union_mask"], PALETTE_RGB[0])
            bx = res["seed_box"].astype(int)
            cv2.rectangle(vis, (bx[0], bx[1]), (bx[2], bx[3]), (255, 230, 0), 2)
            msg = (
                f"[{pred.device}] 1-Click Find-All | Vision: {vis_ms:.1f} ms | Prompt+Discovery: {p_ms:.1f} ms | "
                f"Discovered {max(1, len(res['masks']))} instance(s)"
            )
        else:
            prev_l = state_cache.get("last_logits") if len(pts_np) > 1 else None
            m, iou_p, lr = pred.predict_points(
                pts_np, lbl_np, multimask_output=(len(pts_np) == 1), mask_input=prev_l, return_logits=True
            )
            sync_device(pred.device)
            p_ms = 1000.0 * (time.perf_counter() - t0)
            state_cache["last_logits"] = lr
            vis = overlay_mask(rgb, m, PALETTE_RGB[0])
            msg = (
                f"[{pred.device}] Interactive {len(pts_np)}-Click | Vision: {vis_ms:.1f} ms | "
                f"Decoder: {p_ms:.1f} ms | Pred IoU: {iou_p:.3f}"
            )

        for (px, py), lb in zip(pts_state, lbls_state):
            col = (255, 230, 0) if lb == 1 else (235, 55, 55)
            cv2.circle(vis, (int(px), int(py)), 6, col, -1, lineType=cv2.LINE_AA)
            cv2.circle(vis, (int(px), int(py)), 6, (20, 20, 20), 1, lineType=cv2.LINE_AA)
        return vis, pts_state, lbls_state, msg

    def on_reset_clicks(rgb: np.ndarray | None):
        state_cache["last_logits"] = None
        return rgb, [], [], "Cleared clicks."

    def on_text_segment(rgb: np.ndarray | None, query: str, tau: float):
        if rgb is None:
            return None, "Upload an image first."
        prompts = [p.strip() for p in query.split(",") if p.strip()]
        if not prompts:
            return rgb, "Enter at least one text concept."
        vis_ms = _ensure_encoded(rgb)
        sync_device(pred.device)
        t0 = time.perf_counter()
        outs = pred.predict_text(prompts, threshold=float(tau))
        sync_device(pred.device)
        t_ms = 1000.0 * (time.perf_counter() - t0)

        vis = rgb.copy()
        summary = []
        for idx, r in enumerate(outs):
            col = PALETTE_RGB[idx % len(PALETTE_RGB)]
            if r["present"]:
                vis = overlay_mask(vis, r["union_mask"], col)
            summary.append(f"'{r['prompt']}': {len(r['masks'])} inst (presence={r['presence_score']:.2f})")
        info = f"[{pred.device}] Single-Decoder Text | Vision: {vis_ms:.1f} ms | Text+DETR+MaskDecoder: {t_ms:.1f} ms | " + " ; ".join(summary)
        return vis, info

    def on_box_click(rgb: np.ndarray | None, corners: list[list[float]], tau: float, evt: gr.SelectData):
        if rgb is None:
            return None, None, [], "Upload an image first."
        x, y = float(evt.index[0]), float(evt.index[1])
        corners = list(corners) + [[x, y]]
        if len(corners) == 1:
            v = rgb.copy()
            cv2.circle(v, (int(x), int(y)), 6, (255, 230, 0), -1)
            return v, None, corners, f"Corner 1 set at ({int(x)}, {int(y)}). Click opposite corner to run Box & Exemplar!"

        (x0, y0), (x1, y1) = corners[-2], corners[-1]
        box = np.array([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], dtype=np.float32)
        vis_ms = _ensure_encoded(rgb)

        sync_device(pred.device)
        t0 = time.perf_counter()
        m_single, _ = pred.predict_box(box)
        sync_device(pred.device)
        b_ms = 1000.0 * (time.perf_counter() - t0)

        t0 = time.perf_counter()
        ex_out = pred.predict_exemplar(box, threshold=float(tau))
        sync_device(pred.device)
        ex_ms = 1000.0 * (time.perf_counter() - t0)

        v_single = overlay_mask(rgb, m_single, PALETTE_RGB[1])
        v_ex = overlay_mask(rgb, ex_out["union_mask"], PALETTE_RGB[0])
        b_i = box.astype(int)
        for im_v in (v_single, v_ex):
            cv2.rectangle(im_v, (b_i[0], b_i[1]), (b_i[2], b_i[3]), (255, 230, 0), 2)
        msg = (
            f"[{pred.device}] Vision: {vis_ms:.1f} ms | Single-Box: {b_ms:.1f} ms (1 obj) | "
            f"1-Box Exemplar (1.5 KB Ctrl Register, 0 Text Params): {ex_ms:.1f} ms ({len(ex_out['masks'])} instances)"
        )
        return v_single, v_ex, [], msg

    with gr.Blocks(title="Unified EfficientViT-SAM3 (Single-Decoder 5-Mode Demo)") as app:
        gr.Markdown(
            "## Unified EfficientViT-SAM3 — Single-Pass (`768²`), Single-Decoder 5-Mode Segmentation\n"
            f"**Active Device:** `{pred.device}` | **Interactive:** `55.2M` | **Exemplar & 1-Click Find-All:** `84.0M` | "
            "**Open-Vocab Text:** `106.5M` (vs. `860.1M` SAM 3 Teacher)"
        )

        with gr.Tabs():
            with gr.Tab("1. Clicks & Emergent 1-Click Find-All"):
                pts_st = gr.State([])
                lbl_st = gr.State([])
                with gr.Row():
                    in_img1 = gr.Image(type="numpy", label="Click directly on any object in this image")
                    out_img1 = gr.Image(type="numpy", label="Segmentation Output")
                with gr.Row():
                    mode_radio = gr.Radio(
                        ["Interactive Single-Object (Stateful Multi-Click)", "Emergent 1-Click Find-All (Discover All Siblings!)"],
                        value="Emergent 1-Click Find-All (Discover All Siblings!)",
                        label="Click Behavior",
                    )
                    click_radio = gr.Radio(["Foreground (+)", "Background (-)"], value="Foreground (+)", label="Point Type")
                    tau_1 = gr.Slider(0.20, 0.75, value=0.40, step=0.05, label="Find-All Threshold τ")
                    clr_btn = gr.Button("Clear Clicks")
                status1 = gr.Textbox(label="Live Telemetry", interactive=False)
                in_img1.select(on_click_image, [in_img1, pts_st, lbl_st, click_radio, mode_radio, tau_1], [out_img1, pts_st, lbl_st, status1])
                clr_btn.click(on_reset_clicks, [in_img1], [out_img1, pts_st, lbl_st, status1])

            with gr.Tab("2. Open-Vocabulary Text"):
                with gr.Row():
                    in_img2 = gr.Image(type="numpy", label="Input Image")
                    out_img2 = gr.Image(type="numpy", label="Multi-Concept Text Grounding Output")
                with gr.Row():
                    txt_box = gr.Textbox(value="person, backpack, bus", label="Comma-Separated Open-Vocabulary Prompts")
                    tau_2 = gr.Slider(0.20, 0.75, value=0.45, step=0.05, label="Confidence Threshold τ")
                    run_txt_btn = gr.Button("Segment Concepts", variant="primary")
                status2 = gr.Textbox(label="Live Telemetry", interactive=False)
                run_txt_btn.click(on_text_segment, [in_img2, txt_box, tau_2], [out_img2, status2])

            with gr.Tab("3. 1-Box Exemplar vs. Single-Box"):
                box_corners = gr.State([])
                gr.Markdown("Click **two opposite corners** around one example object in the left image to compare standard single-box segmentation vs. zero-shot sibling exemplar discovery.")
                with gr.Row():
                    in_img3 = gr.Image(type="numpy", label="Click 2 Box Corners Here")
                    out_single3 = gr.Image(type="numpy", label="Interactive Single-Box (1 Object)")
                    out_ex3 = gr.Image(type="numpy", label="Zero-Shot 1-Box Exemplar (All Siblings!)")
                tau_3 = gr.Slider(0.20, 0.75, value=0.40, step=0.05, label="Exemplar Threshold τ")
                status3 = gr.Textbox(label="Live Telemetry", interactive=False)
                in_img3.select(on_box_click, [in_img3, box_corners, tau_3], [out_single3, out_ex3, box_corners, status3])

    app.launch(server_port=server_port, share=share)


def main() -> None:
    ckpt_def, repos_def = default_paths()
    parser = argparse.ArgumentParser(description="Single-Decoder Unified EfficientViT-SAM3 5-Mode Demo")
    parser.add_argument("--ckpt", type=str, default=str(ckpt_def))
    parser.add_argument("--repos_dir", type=str, default=str(repos_def))
    parser.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu (auto-detected if omitted)")
    parser.add_argument("--self-test", action="store_true", help="Run automated 5-mode verification & exit")
    parser.add_argument("--image", type=str, default="", help="Optional input image for headless CLI mode")
    parser.add_argument("--text", type=str, default="", help="Comma-separated text prompts for headless CLI mode")
    parser.add_argument("--out", type=str, default="demo_output.png", help="Output path for headless CLI mode")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    pred = UnifiedSAM3Predictor.from_pretrained(args.ckpt, repos_dir=args.repos_dir, device=args.device)
    if args.self_test:
        run_self_test(pred)
        return
    if args.image:
        from PIL import Image

        rgb = np.array(Image.open(args.image).convert("RGB"))
        pred.set_image(rgb, compute_grounding=True)
        prompts = [p.strip() for p in args.text.split(",") if p.strip()] or ["object"]
        outs = pred.predict_text(prompts, threshold=0.45)
        vis = rgb.copy()
        for idx, r in enumerate(outs):
            if r["present"]:
                vis = overlay_mask(vis, r["union_mask"], PALETTE_RGB[idx % len(PALETTE_RGB)])
        Image.fromarray(vis).save(args.out)
        print(f"Saved CLI segmentation output to {args.out}")
        return

    launch_gradio(pred, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
