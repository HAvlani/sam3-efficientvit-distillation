"""Interactive 5-mode Gradio studio for EfficientViT-SAM3."""
from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from demo_helpers import (  # noqa: E402
    BASE_CNX,
    BASE_L1,
    DEFAULT_THRESHOLD,
    EXAMPLES_DIR,
    MAX_UPLOAD_SIDE,
    PALETTE_RGB,
    SCENES,
    EfficientViTSamL1Baseline,
    _cap_max_side,
    _describe_ours,
    _img_sig,
    _prewarm_models,
    _pts_key,
    draw_box_outline,
    draw_click_markers,
    generate_showcase_figure,
    load_example_rgb,
    overlay_instances,
    overlay_mask,
    run_self_test,
    sync_device,
)
from model import DEFAULT_RELEASE_CKPT_NAME, SAM3StudentPredictor  # noqa: E402


def _fmt_ms(enc_ms: float, dec_ms: float, cached_enc_ms: float = 0.0) -> str:
    if enc_ms > 0.5:
        return f"`{enc_ms + dec_ms:.0f} ms` *(enc {enc_ms:.0f} + prompt {dec_ms:.0f})*"
    if cached_enc_ms > 0.5:
        return f"`{dec_ms:.0f} ms` *(cached prompt &middot; {cached_enc_ms + dec_ms:.0f} ms w/ enc)*"
    return f"`{dec_ms:.0f} ms` *(cached prompt)*"


def _ensure_pred(pred: SAM3StudentPredictor, cache: dict[str, Any], rgb: np.ndarray) -> float:
    sig = _img_sig(rgb)
    if cache["sig"] != sig:
        sync_device(pred.device)
        t0 = time.perf_counter()
        pred.set_image(rgb)
        sync_device(pred.device)
        cache.update(sig=sig, pts_key=(), lr=None, enc_ms=1000.0 * (time.perf_counter() - t0))
        return cache["enc_ms"]
    return 0.0


def _run_sam3(
    pred: SAM3StudentPredictor,
    cache: dict[str, Any],
    rgb: np.ndarray,
    kind: str,
    payload: Any,
    color: tuple[int, int, int],
) -> tuple[np.ndarray, str]:
    enc_ms = _ensure_pred(pred, cache, rgb)
    sync_device(pred.device)
    t0 = time.perf_counter()

    if kind == "find_all":
        pts_np = np.array(payload[0], dtype=np.float32)
        cfa = pred.predict_click_find_all(pts_np[-1:], threshold=DEFAULT_THRESHOLD)
        sync_device(pred.device)
        dec_ms = 1000.0 * (time.perf_counter() - t0)
        masks, boxes, scores, seed_m = cfa["masks"], cfa["boxes"], cfa["scores"], cfa.get("seed_mask")
        if seed_m is not None and bool(seed_m.any()):
            has_seed = any(
                (np.logical_and(m_i, seed_m).sum() / max(1, np.logical_or(m_i, seed_m).sum())) >= 0.30
                for m_i in masks
            )
            if not has_seed:
                masks = np.concatenate([seed_m[None], masks], axis=0) if len(masks) else seed_m[None]
                sb = cfa["seed_box"][None]
                boxes = np.concatenate([sb, boxes], axis=0) if len(boxes) else sb
                si = np.array([cfa.get("seed_iou", 0.5)], dtype=np.float32)
                scores = np.concatenate([si, scores], axis=0) if len(scores) else si
        vis = overlay_instances(rgb, masks, boxes, scores, draw_boxes=False) if len(masks) else rgb.copy()
        return vis, f"Found **{len(masks)} matching objects** · {_fmt_ms(enc_ms, dec_ms, cache['enc_ms'])}"

    if kind == "point":
        pts_np, lbl_np = np.array(payload[0], dtype=np.float32), np.array(payload[1], dtype=np.int64)
        pk = _pts_key(pts_np, lbl_np)
        incremental = len(pts_np) > 1 and cache["lr"] is not None and pk[:-1] == cache["pts_key"]
        start_step, lr = (len(pts_np) - 1, cache["lr"]) if incremental else (0, None)
        for step in range(start_step, len(pts_np)):
            m, _, lr = pred.predict_points(
                pts_np[: step + 1], lbl_np[: step + 1],
                mask_input=lr, multimask_output=(step == 0), return_logits_only=(step < len(pts_np) - 1),
            )
        cache.update(pts_key=pk, lr=lr)
        sync_device(pred.device)
        dec_ms = 1000.0 * (time.perf_counter() - t0)
        return overlay_mask(rgb, m, color), f"`{int(m.sum()):,}` px segmented · {_fmt_ms(enc_ms, dec_ms, cache['enc_ms'])}"

    if kind in ("box", "box_exemplar"):
        box_np = np.array(payload, dtype=np.float32)
        if kind == "box_exemplar":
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

    prompts = [p.strip() for p in str(payload).split(",") if p.strip()]
    if not prompts:
        return rgb.copy(), "Type concepts to find."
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


def launch_gradio(
    ours: SAM3StudentPredictor,
    l1: EfficientViTSamL1Baseline | None,
    cnx: SAM3StudentPredictor | None,
    ckpt_path: Path | None = None,
    server_port: int = 7860,
    share: bool = False,
) -> None:
    meta = _describe_ours(ours, ckpt_path)
    label_o = meta["short"]
    _prewarm_models(ours, l1, cnx)

    cache_ours: dict[str, Any] = {"sig": None, "enc_ms": 0.0, "pts_key": (), "lr": None}
    cache_cnx: dict[str, Any] = {"sig": None, "enc_ms": 0.0, "pts_key": (), "lr": None}
    gpu_lock = threading.RLock()

    def _run_baseline(rgb: np.ndarray, kind: str, payload: Any, base_choice: str) -> tuple[np.ndarray, str]:
        with gpu_lock:
            if base_choice != BASE_CNX and cnx is not None and cnx._state:
                cnx._state.clear()
                cache_cnx.update(sig=None, pts_key=(), lr=None)
            if base_choice == BASE_CNX:
                if cnx is None:
                    return rgb.copy(), "**ConvNeXt-SAM3:** not loaded"
                v_b, s_b = _run_sam3(cnx, cache_cnx, rgb, kind, payload, PALETTE_RGB[1])
                return v_b, f"**ConvNeXt-SAM3 (186M, 356 MB):** {s_b}"
            if kind == "text":
                return rgb.copy(), "**EfficientViT-SAM (SAM-1, 48M):** Cannot accept text prompts"
            if l1 is None:
                return rgb.copy(), "**EfficientViT-SAM (SAM-1):** not loaded"
            enc_b = l1.ensure_image(rgb)
            if kind in ("point", "find_all"):
                m_l1, dec_b = l1.predict_points(np.array(payload[0], dtype=np.float32), np.array(payload[1], dtype=np.int64))
                note = "1 object only *(no Find-All)*" if kind == "find_all" else f"`{int(m_l1.sum()):,}` px"
            else:
                m_l1, dec_b = l1.predict_box(np.array(payload, dtype=np.float32))
                note = "1 boxed object only *(no exemplar mode)*" if kind == "box_exemplar" else f"`{int(m_l1.sum()):,}` px"
            return overlay_mask(rgb, m_l1, PALETTE_RGB[1]), f"**EfficientViT-SAM (SAM-1, 48M):** {note} · {_fmt_ms(enc_b, dec_b, l1._last_enc_ms)}"

    def _run_prompt(rgb: np.ndarray, kind: str, payload: Any, base_choice: str):
        if kind in ("point", "find_all"):
            prompt_vis = draw_click_markers(rgb, payload[0], payload[1])
        elif kind in ("box", "box_exemplar"):
            prompt_vis = draw_box_outline(rgb, payload)
        else:
            prompt_vis = rgb
        with gpu_lock:
            v_o, s_o = _run_sam3(ours, cache_ours, rgb, kind, payload, PALETTE_RGB[0])
        v_b, cap_b = _run_baseline(rgb, kind, payload, base_choice)
        return prompt_vis, v_o, v_b, f"**{label_o}:** {s_o}", cap_b

    default_base = BASE_L1 if l1 is not None else BASE_CNX
    init_raw = load_example_rgb(SCENES[0]["file"])
    init_pts, init_lbls = [list(p) for p in SCENES[0]["pts"]], list(SCENES[0]["lbls"])
    init_last = ("point", (init_pts, init_lbls))
    init_in_vis, init_ours_vis, init_base_vis, init_cap_o, init_cap_b = _run_prompt(init_raw, init_last[0], init_last[1], default_base)
    wait_msg = (f"**{label_o}:** Click an object, draw a box, or type what to find below.", "**Comparison Model:** Waiting for prompt.")

    def on_upload(rgb):
        if rgb is None:
            return None, None, None, None, "", "", [], [], [], "", None
        clean = _cap_max_side(rgb, max_side=MAX_UPLOAD_SIDE)
        return clean, clean, None, None, wait_msg[0], wait_msg[1], [], [], [], "", None

    def on_clear(raw_rgb):
        if raw_rgb is None:
            return None, None, None, "", "", [], [], [], "", None
        return raw_rgb.copy(), None, None, wait_msg[0], wait_msg[1], [], [], [], "", None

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
                return rgb, draw_click_markers(rgb, corners, [1]), None, None, f"**{label_o}:** Click the opposite corner to finish the box.", "**Comparison Model:** Waiting for 2nd corner.", [], [], corners, None
            if max(abs(corners[1][0] - corners[0][0]), abs(corners[1][1] - corners[0][1])) < 4.0:
                keep = [corners[0]]
                return rgb, draw_click_markers(rgb, keep, [1]), gr.update(), gr.update(), f"**{label_o}:** Second corner too close (< 4 px).", "**Comparison Model:** Waiting for 2nd corner.", [], [], keep, None
            x1, y1 = min(corners[0][0], corners[1][0]), min(corners[0][1], corners[1][1])
            x2, y2 = max(corners[0][0], corners[1][0]), max(corners[0][1], corners[1][1])
            last = ("box_exemplar" if tool == "Box Exemplar" else "box", [x1, y1, x2, y2])
            return rgb, *_run_prompt(rgb, last[0], last[1], base_choice), [], [], [], last

        if tool == "Find All":
            pts, lbls = [[x, y]], [1]
            last = ("find_all", (pts, lbls))
            return rgb, *_run_prompt(rgb, last[0], last[1], base_choice), pts, lbls, [], last

        lb = 1 if (not pts_st or tool != "Subtract (-)") else 0
        pts, lbls = list(pts_st) + [[x, y]], list(lbl_st) + [lb]
        last = ("point", (pts, lbls))
        return rgb, *_run_prompt(rgb, last[0], last[1], base_choice), pts, lbls, [], last

    def on_tool_change(raw_rgb, tool, base_choice, pts_st, lbl_st, box_st, last_prompt):
        if raw_rgb is None:
            return gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), [], gr.update()
        if pts_st and tool in ("Point (+)", "Find All"):
            if tool == "Find All":
                pos = [p for p, lb in zip(pts_st, lbl_st) if int(lb) == 1]
                last = ("find_all", ([pos[-1] if pos else pts_st[-1]], [1]))
            else:
                last = ("point", (pts_st, lbl_st))
            return *_run_prompt(raw_rgb, last[0], last[1], base_choice), [], last
        if last_prompt is not None and last_prompt[0] in ("box", "box_exemplar") and tool in ("Box", "Box Exemplar"):
            last = ("box_exemplar" if tool == "Box Exemplar" else "box", last_prompt[1])
            return *_run_prompt(raw_rgb, last[0], last[1], base_choice), [], last
        if box_st:
            return raw_rgb.copy(), None, None, wait_msg[0], wait_msg[1], [], None
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), [], gr.update()

    def on_text_submit(raw_rgb, shown_rgb, query, base_choice):
        rgb = raw_rgb if raw_rgb is not None else (_cap_max_side(shown_rgb, max_side=MAX_UPLOAD_SIDE) if shown_rgb is not None else None)
        if rgb is None:
            return None, None, None, None, "", "", [], [], [], None
        last = ("text", query)
        return rgb, *_run_prompt(rgb, last[0], last[1], base_choice), [], [], [], last

    def on_pick_scene(base_choice, evt: gr.SelectData):
        sc = SCENES[int(evt.index) % len(SCENES)]
        rgb, kind = load_example_rgb(sc["file"]), sc["kind"]
        if kind in ("point", "find_all"):
            pts, lbls = [list(p) for p in sc["pts"]], list(sc["lbls"])
            last = (kind, (pts, lbls))
            tool_val = "Find All" if kind == "find_all" else "Point (+)"
            return rgb, *_run_prompt(rgb, last[0], last[1], base_choice), tool_val, "", pts, lbls, [], last
        if kind in ("box", "box_exemplar"):
            last = (kind, list(sc["box"]))
            tool_val = "Box Exemplar" if kind == "box_exemplar" else "Box"
            return rgb, *_run_prompt(rgb, last[0], last[1], base_choice), tool_val, "", [], [], [], last
        last = ("text", sc["text"])
        return rgb, *_run_prompt(rgb, last[0], last[1], base_choice), "Point (+)", sc["text"], [], [], [], last

    gallery_items = [(str(EXAMPLES_DIR / sc["file"]), sc["caption"]) for sc in SCENES if (EXAMPLES_DIR / sc["file"]).exists()]
    base_choices = [c for c, ok in [(BASE_CNX, cnx is not None), (BASE_L1, l1 is not None)] if ok] or [BASE_L1]

    with gr.Blocks(title="EfficientViT-SAM3") as app:
        raw_st, pts_st, lbl_st, box_st, last_st = gr.State(init_raw), gr.State(init_pts), gr.State(init_lbls), gr.State([]), gr.State(init_last)
        gr.Markdown(
            f"## EfficientViT-SAM3\n"
            f"Zero-label unified SAM 3 student (`{meta['tier']}` &middot; `{meta['mb']} MB` &middot; `{meta['res']}\u00d7{meta['res']}`) &middot; "
            f"Click, box, exemplar, find-all, or type concepts"
        )
        with gr.Row():
            with gr.Column(scale=1):
                in_img = gr.Image(value=init_in_vis, type="numpy", sources=["upload", "clipboard"], height=345, label="Click, Box, or Upload")
            with gr.Column(scale=1):
                out_ours = gr.Image(value=init_ours_vis, type="numpy", interactive=False, buttons=[], height=345, label=meta["col_label"])
                cap_ours = gr.Markdown(init_cap_o)
            with gr.Column(scale=1):
                out_base = gr.Image(value=init_base_vis, type="numpy", interactive=False, buttons=[], height=345, label="Comparison Model")
                cap_base = gr.Markdown(init_cap_b)
                base_radio = gr.Radio(base_choices, value=default_base if default_base in base_choices else base_choices[0], label="Compare against")

        with gr.Row():
            tool_radio = gr.Radio(["Point (+)", "Subtract (-)", "Box", "Box Exemplar", "Find All"], value="Point (+)", show_label=False, container=False, scale=4)
            clear_btn = gr.Button("Reset", size="sm", scale=0)
            txt_in = gr.Textbox(placeholder="Or type objects to find (e.g. bicycle, car, umbrella) and press Enter...", show_label=False, container=False, scale=3)
            find_btn = gr.Button("Find", variant="primary", size="sm", scale=0)

        out_full = [raw_st, in_img, out_ours, out_base, cap_ours, cap_base, pts_st, lbl_st, box_st, last_st]
        if gallery_items:
            scene_gal = gr.Gallery(value=gallery_items, columns=len(gallery_items), rows=1, height=165, object_fit="cover", allow_preview=False, show_label=False, buttons=[])
            scene_gal.select(on_pick_scene, [base_radio], [raw_st, in_img, out_ours, out_base, cap_ours, cap_base, tool_radio, txt_in, pts_st, lbl_st, box_st, last_st])

        in_img.upload(on_upload, [in_img], [raw_st, in_img, out_ours, out_base, cap_ours, cap_base, pts_st, lbl_st, box_st, txt_in, last_st])
        in_img.clear(lambda: (None, None, None, "", "", [], [], [], "", None), [], [raw_st, out_ours, out_base, cap_ours, cap_base, pts_st, lbl_st, box_st, txt_in, last_st])
        in_img.select(on_canvas_click, [raw_st, in_img, tool_radio, base_radio, pts_st, lbl_st, box_st], out_full)
        tool_radio.input(on_tool_change, [raw_st, tool_radio, base_radio, pts_st, lbl_st, box_st, last_st], [in_img, out_ours, out_base, cap_ours, cap_base, box_st, last_st])
        base_radio.input(
            lambda r, lp, bc: _run_baseline(r, lp[0], lp[1], bc) if (r is not None and lp is not None) else (gr.update(), gr.update()),
            [raw_st, last_st, base_radio], [out_base, cap_base],
        )
        clear_btn.click(on_clear, [raw_st], [in_img, out_ours, out_base, cap_ours, cap_base, pts_st, lbl_st, box_st, txt_in, last_st])
        txt_in.submit(on_text_submit, [raw_st, in_img, txt_in, base_radio], out_full)
        find_btn.click(on_text_submit, [raw_st, in_img, txt_in, base_radio], out_full)

    app.launch(server_port=server_port, share=share)


def main() -> None:
    parser = argparse.ArgumentParser(description="EfficientViT-SAM3 — Interactive 5-Mode Demo")
    parser.add_argument("--ckpt", type=str, default=None, help="Checkpoint path for EfficientViT-SAM3 (default: 136M)")
    parser.add_argument("--l1_ckpt", type=str, default=str(ROOT_DIR / "checkpoints" / "efficientvit_sam_l1.pt"))
    parser.add_argument("--cnx_ckpt", type=str, default=str(ROOT_DIR / "checkpoints" / "convnext_sam3_186m.pt"))
    parser.add_argument("--repos_dir", type=str, default=str(ROOT_DIR / "repos"))
    parser.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu (auto-detected if omitted)")
    parser.add_argument("--img_size", type=int, default=1024, help="Inference resolution (default: 1024)")
    parser.add_argument("--no-baselines", action="store_true", help="Load only EfficientViT-SAM3")
    parser.add_argument("--self-test", action="store_true", help="Run automated verification & exit")
    parser.add_argument("--showcase", action="store_true", help="Export 2x3 comparative showcase card & exit")
    parser.add_argument("--out", type=str, default="docs/figs/fig_demo_showcase.png")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    selected_ckpt = Path(args.ckpt) if args.ckpt is not None else (ROOT_DIR / "checkpoints" / DEFAULT_RELEASE_CKPT_NAME)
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
                cnx = SAM3StudentPredictor.from_pretrained(args.cnx_ckpt, repos_dir=args.repos_dir, device=target_dev, auto_download=False)
            except Exception as exc:
                print(f"[Warning] Skipping ConvNeXt-SAM3 baseline: {exc}", flush=True)

    ours = SAM3StudentPredictor.from_pretrained(selected_ckpt, repos_dir=args.repos_dir, device=target_dev, img_size=args.img_size)
    if args.self_test:
        run_self_test(ours, l1, cnx, ckpt_path=selected_ckpt)
    elif args.showcase:
        generate_showcase_figure(ours, l1, cnx, Path(args.out), ckpt_path=selected_ckpt)
    else:
        launch_gradio(ours, l1, cnx, ckpt_path=selected_ckpt, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
