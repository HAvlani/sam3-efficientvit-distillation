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
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from demo_helpers import (  # noqa: E402
    BASE_CNX, BASE_L1, DEFAULT_THRESHOLD, EXAMPLES_DIR, MAX_UPLOAD_SIDE, PALETTE_RGB, SCENES,
    EfficientViTSamL1Baseline, _cap_max_side, _describe_ours, _img_sig, _prewarm_models, _pts_key,
    draw_box_outline, draw_click_markers, generate_showcase_figure, load_example_rgb, overlay_instances,
    overlay_mask, run_self_test, sync_device,
)
from model import DEFAULT_RELEASE_CKPT_NAME, SAM3StudentPredictor  # noqa: E402


def _fmt_ms(enc_ms: float, dec_ms: float, cached_enc_ms: float = 0.0) -> str:
    if enc_ms > 0.5:
        return f"`{enc_ms + dec_ms:.0f} ms` *(enc {enc_ms:.0f} + prompt {dec_ms:.0f})*"
    return f"`{dec_ms:.0f} ms` *(cached prompt" + (f" &middot; {cached_enc_ms + dec_ms:.0f} ms w/ enc)*" if cached_enc_ms > 0.5 else ")*")


def _ensure_pred(pred: SAM3StudentPredictor, cache: dict[str, Any], rgb: np.ndarray) -> float:
    sig = _img_sig(rgb)
    if cache["sig"] != sig:
        sync_device(pred.device); t0 = time.perf_counter()
        pred.set_image(rgb); sync_device(pred.device)
        cache.update(sig=sig, pts_key=(), lr=None, enc_ms=1000.0 * (time.perf_counter() - t0))
        return cache["enc_ms"]
    return 0.0


def _run_sam3(pred: SAM3StudentPredictor, cache: dict[str, Any], rgb: np.ndarray, kind: str, payload: Any, color: tuple[int, int, int]) -> tuple[np.ndarray, str]:
    enc_ms = _ensure_pred(pred, cache, rgb)
    sync_device(pred.device); t0 = time.perf_counter()

    if kind == "find_all":
        cfa = pred.predict_click_find_all(np.array(payload[0], np.float32)[-1:], threshold=DEFAULT_THRESHOLD)
        sync_device(pred.device); dec_ms = 1000.0 * (time.perf_counter() - t0)
        masks, boxes, scores, seed_m = cfa["masks"], cfa["boxes"], cfa["scores"], cfa.get("seed_mask")
        if seed_m is not None and bool(seed_m.any()) and not any((np.logical_and(m_i, seed_m).sum() / max(1, np.logical_or(m_i, seed_m).sum())) >= 0.30 for m_i in masks):
            masks = np.concatenate([seed_m[None], masks], 0) if len(masks) else seed_m[None]
            boxes = np.concatenate([cfa["seed_box"][None], boxes], 0) if len(boxes) else cfa["seed_box"][None]
            scores = np.concatenate([np.array([cfa.get("seed_iou", 0.5)], np.float32), scores], 0) if len(scores) else np.array([cfa.get("seed_iou", 0.5)], np.float32)
        return (overlay_instances(rgb, masks, boxes, scores, draw_boxes=False) if len(masks) else rgb.copy()), f"Found **{len(masks)} matching objects** · {_fmt_ms(enc_ms, dec_ms, cache['enc_ms'])}"

    if kind == "point":
        pts_np, lbl_np = np.array(payload[0], np.float32), np.array(payload[1], np.int64)
        pk = _pts_key(pts_np, lbl_np)
        start, lr = (len(pts_np) - 1, cache["lr"]) if (len(pts_np) > 1 and cache["lr"] is not None and pk[:-1] == cache["pts_key"]) else (0, None)
        for step in range(start, len(pts_np)):
            m, _, lr = pred.predict_points(pts_np[: step + 1], lbl_np[: step + 1], mask_input=lr, multimask_output=(step == 0), return_logits_only=(step < len(pts_np) - 1))
        cache.update(pts_key=pk, lr=lr); sync_device(pred.device)
        return overlay_mask(rgb, m, color), f"`{int(m.sum()):,}` px segmented · {_fmt_ms(enc_ms, 1000.0 * (time.perf_counter() - t0), cache['enc_ms'])}"

    if kind in ("box", "box_exemplar"):
        box_np = np.array(payload, np.float32)
        if kind == "box_exemplar":
            ex = pred.predict_exemplar(box_np, threshold=DEFAULT_THRESHOLD); sync_device(pred.device)
            n = len(ex["masks"])
            return (overlay_instances(rgb, ex["masks"], ex["boxes"], ex["scores"], draw_boxes=True) if n else rgb.copy()), f"Found **{n} matching objects** · {_fmt_ms(enc_ms, 1000.0 * (time.perf_counter() - t0), cache['enc_ms'])}"
        m, _ = pred.predict_box(box_np); sync_device(pred.device)
        return overlay_mask(rgb, m, color), f"`{int(m.sum()):,}` px segmented · {_fmt_ms(enc_ms, 1000.0 * (time.perf_counter() - t0), cache['enc_ms'])}"

    prompts = [p.strip() for p in str(payload).split(",") if p.strip()]
    if not prompts:
        return rgb.copy(), "Type concepts to find."
    outs = pred.predict_text(prompts, threshold=DEFAULT_THRESHOLD); sync_device(pred.device)
    ms, bs, ss, ls = [], [], [], []
    for p_name in prompts:
        for m, b, s in zip(outs[p_name]["masks"], outs[p_name]["boxes"], outs[p_name]["scores"]):
            ms.append(m); bs.append(b); ss.append(s); ls.append(p_name)
    rej = [f"'{p}' ({outs[p]['presence_score']:.2f})" for p in prompts if not outs[p]["present"]]
    return (overlay_instances(rgb, np.stack(ms), np.stack(bs), np.array(ss), labels=ls, draw_boxes=True) if ms else rgb.copy()), f"Found **{len(ms)}**{(' · rejected ' + ', '.join(rej)) if rej else ''} · {_fmt_ms(enc_ms, 1000.0 * (time.perf_counter() - t0), cache['enc_ms'])}"


def launch_gradio(ours: SAM3StudentPredictor, l1: EfficientViTSamL1Baseline | None, cnx: SAM3StudentPredictor | None, ckpt_path: Path | None = None, server_port: int = 7860, share: bool = False) -> None:
    meta = _describe_ours(ours, ckpt_path)
    label_o = meta["short"]
    _prewarm_models(ours, l1, cnx)
    cache_o, cache_c, gpu_lock = {"sig": None, "enc_ms": 0.0, "pts_key": (), "lr": None}, {"sig": None, "enc_ms": 0.0, "pts_key": (), "lr": None}, threading.RLock()

    def _run_base(rgb: np.ndarray, kind: str, payload: Any, bc: str) -> tuple[np.ndarray, str]:
        with gpu_lock:
            if bc != BASE_CNX and cnx is not None and cnx._state:
                cnx._state.clear(); cache_c.update(sig=None, pts_key=(), lr=None)
            if bc == BASE_CNX:
                return (rgb.copy(), "**ConvNeXt-SAM3:** not loaded") if cnx is None else (lambda v, s: (v, f"**ConvNeXt-SAM3 (186M, 356 MB):** {s}"))(*_run_sam3(cnx, cache_c, rgb, kind, payload, PALETTE_RGB[1]))
            if kind == "text":
                return rgb.copy(), "**EfficientViT-SAM (SAM-1, 48M):** Cannot accept text prompts"
            if l1 is None:
                return rgb.copy(), "**EfficientViT-SAM (SAM-1):** not loaded"
            enc_b = l1.ensure_image(rgb)
            if kind in ("point", "find_all"):
                m, dec_b = l1.predict_points(np.array(payload[0], np.float32), np.array(payload[1], np.int64))
                note = "1 object only *(no Find-All)*" if kind == "find_all" else f"`{int(m.sum()):,}` px"
            else:
                m, dec_b = l1.predict_box(np.array(payload, np.float32))
                note = "1 boxed object only *(no exemplar mode)*" if kind == "box_exemplar" else f"`{int(m.sum()):,}` px"
            return overlay_mask(rgb, m, PALETTE_RGB[1]), f"**EfficientViT-SAM (SAM-1, 48M):** {note} · {_fmt_ms(enc_b, dec_b, l1._last_enc_ms)}"

    def _run_prompt(rgb: np.ndarray, kind: str, payload: Any, bc: str):
        pvis = draw_click_markers(rgb, payload[0], payload[1]) if kind in ("point", "find_all") else (draw_box_outline(rgb, payload) if kind in ("box", "box_exemplar") else rgb)
        with gpu_lock:
            vo, so = _run_sam3(ours, cache_o, rgb, kind, payload, PALETTE_RGB[0])
        vb, cb = _run_base(rgb, kind, payload, bc)
        return pvis, vo, vb, f"**{label_o}:** {so}", cb

    default_base = BASE_L1 if l1 is not None else BASE_CNX
    init_raw, init_pts, init_lbls = load_example_rgb(SCENES[0]["file"]), [list(p) for p in SCENES[0]["pts"]], list(SCENES[0]["lbls"])
    init_last = ("point", (init_pts, init_lbls))
    init_in, init_o, init_b, init_co, init_cb = _run_prompt(init_raw, init_last[0], init_last[1], default_base)
    wait = (f"**{label_o}:** Click an object, draw a box, or type what to find below.", "**Comparison Model:** Waiting for prompt.")

    def on_upload(rgb):
        if rgb is None:
            return None, None, None, None, "", "", [], [], [], "", None
        c = _cap_max_side(rgb, MAX_UPLOAD_SIDE)
        return c, c, None, None, wait[0], wait[1], [], [], [], "", None

    def on_click(raw_rgb, shown_rgb, tool, bc, pts_st, lbl_st, box_st, evt: gr.SelectData):
        x, y = float(evt.index[0]), float(evt.index[1])
        if raw_rgb is not None:
            rgb = raw_rgb
        elif shown_rgb is not None:
            rgb = _cap_max_side(shown_rgb, MAX_UPLOAD_SIDE)
            x *= rgb.shape[1] / max(1, shown_rgb.shape[1]); y *= rgb.shape[0] / max(1, shown_rgb.shape[0])
        else:
            return None, None, None, None, "", "", [], [], [], None
        if tool in ("Box", "Box Exemplar"):
            cs = list(box_st) + [[x, y]]
            if len(cs) < 2 or max(abs(cs[1][0] - cs[0][0]), abs(cs[1][1] - cs[0][1])) < 4.0:
                keep = cs[:1]
                return rgb, draw_click_markers(rgb, keep, [1]), (None if len(cs) < 2 else gr.update()), (None if len(cs) < 2 else gr.update()), f"**{label_o}:** Click the opposite corner to finish the box.", "**Comparison Model:** Waiting for 2nd corner.", [], [], keep, None
            last = ("box_exemplar" if tool == "Box Exemplar" else "box", [min(cs[0][0], cs[1][0]), min(cs[0][1], cs[1][1]), max(cs[0][0], cs[1][0]), max(cs[0][1], cs[1][1])])
            return rgb, *_run_prompt(rgb, last[0], last[1], bc), [], [], [], last
        if tool == "Find All":
            pts, lbls = [[x, y]], [1]
            return rgb, *_run_prompt(rgb, "find_all", (pts, lbls), bc), pts, lbls, [], ("find_all", (pts, lbls))
        pts, lbls = list(pts_st) + [[x, y]], list(lbl_st) + [1 if (not pts_st or tool != "Subtract (-)") else 0]
        return rgb, *_run_prompt(rgb, "point", (pts, lbls), bc), pts, lbls, [], ("point", (pts, lbls))

    def on_tool(raw_rgb, tool, bc, pts_st, lbl_st, box_st, lp):
        if raw_rgb is None:
            return gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), [], gr.update()
        if pts_st and tool in ("Point (+)", "Find All"):
            pos = [p for p, lb in zip(pts_st, lbl_st) if int(lb) == 1]
            last = ("find_all", ([pos[-1] if pos else pts_st[-1]], [1])) if tool == "Find All" else ("point", (pts_st, lbl_st))
            return *_run_prompt(raw_rgb, last[0], last[1], bc), [], last
        if lp is not None and lp[0] in ("box", "box_exemplar") and tool in ("Box", "Box Exemplar"):
            last = ("box_exemplar" if tool == "Box Exemplar" else "box", lp[1])
            return *_run_prompt(raw_rgb, last[0], last[1], bc), [], last
        return (raw_rgb.copy(), None, None, wait[0], wait[1], [], None) if box_st else (gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), [], gr.update())

    def on_pick(bc, evt: gr.SelectData):
        sc = SCENES[int(evt.index) % len(SCENES)]
        rgb, k = load_example_rgb(sc["file"]), sc["kind"]
        if k in ("point", "find_all"):
            pts, lbls = [list(p) for p in sc["pts"]], list(sc["lbls"])
            return rgb, *_run_prompt(rgb, k, (pts, lbls), bc), ("Find All" if k == "find_all" else "Point (+)"), "", pts, lbls, [], (k, (pts, lbls))
        if k in ("box", "box_exemplar"):
            return rgb, *_run_prompt(rgb, k, list(sc["box"]), bc), ("Box Exemplar" if k == "box_exemplar" else "Box"), "", [], [], [], (k, list(sc["box"]))
        return rgb, *_run_prompt(rgb, "text", sc["text"], bc), "Point (+)", sc["text"], [], [], [], ("text", sc["text"])

    gal = [(str(EXAMPLES_DIR / sc["file"]), sc["caption"]) for sc in SCENES if (EXAMPLES_DIR / sc["file"]).exists()]
    b_choices = [c for c, ok in [(BASE_CNX, cnx is not None), (BASE_L1, l1 is not None)] if ok] or [BASE_L1]

    with gr.Blocks(title="EfficientViT-SAM3") as app:
        raw_st, pts_st, lbl_st, box_st, last_st = gr.State(init_raw), gr.State(init_pts), gr.State(init_lbls), gr.State([]), gr.State(init_last)
        gr.Markdown(f"## EfficientViT-SAM3\nZero-label unified SAM 3 student (`{meta['tier']}` &middot; `{meta['mb']} MB` &middot; `{meta['res']}\u00d7{meta['res']}`) &middot; Click, box, exemplar, find-all, or type concepts")
        with gr.Row():
            with gr.Column(scale=1):
                in_img = gr.Image(value=init_in, type="numpy", sources=["upload", "clipboard"], height=345, label="Click, Box, or Upload")
            with gr.Column(scale=1):
                out_ours = gr.Image(value=init_o, type="numpy", interactive=False, buttons=[], height=345, label=meta["col_label"])
                cap_ours = gr.Markdown(init_co)
            with gr.Column(scale=1):
                out_base = gr.Image(value=init_b, type="numpy", interactive=False, buttons=[], height=345, label="Comparison Model")
                cap_base = gr.Markdown(init_cb)
                base_radio = gr.Radio(b_choices, value=default_base if default_base in b_choices else b_choices[0], label="Compare against")
        with gr.Row():
            tool_radio = gr.Radio(["Point (+)", "Subtract (-)", "Box", "Box Exemplar", "Find All"], value="Point (+)", show_label=False, container=False, scale=4)
            clear_btn = gr.Button("Reset", size="sm", scale=0)
            txt_in = gr.Textbox(placeholder="Or type objects to find (e.g. bicycle, car, umbrella) and press Enter...", show_label=False, container=False, scale=3)
            find_btn = gr.Button("Find", variant="primary", size="sm", scale=0)
        out_full = [raw_st, in_img, out_ours, out_base, cap_ours, cap_base, pts_st, lbl_st, box_st, last_st]
        if gal:
            gr.Gallery(value=gal, columns=len(gal), rows=1, height=165, object_fit="cover", allow_preview=False, show_label=False, buttons=[]).select(on_pick, [base_radio], [raw_st, in_img, out_ours, out_base, cap_ours, cap_base, tool_radio, txt_in, pts_st, lbl_st, box_st, last_st])
        in_img.upload(on_upload, [in_img], [raw_st, in_img, out_ours, out_base, cap_ours, cap_base, pts_st, lbl_st, box_st, txt_in, last_st])
        in_img.clear(lambda: (None, None, None, "", "", [], [], [], "", None), [], [raw_st, out_ours, out_base, cap_ours, cap_base, pts_st, lbl_st, box_st, txt_in, last_st])
        in_img.select(on_click, [raw_st, in_img, tool_radio, base_radio, pts_st, lbl_st, box_st], out_full)
        tool_radio.input(on_tool, [raw_st, tool_radio, base_radio, pts_st, lbl_st, box_st, last_st], [in_img, out_ours, out_base, cap_ours, cap_base, box_st, last_st])
        base_radio.input(lambda r, lp, bc: _run_base(r, lp[0], lp[1], bc) if (r is not None and lp is not None) else (gr.update(), gr.update()), [raw_st, last_st, base_radio], [out_base, cap_base])
        clear_btn.click(lambda r: (None, None, None, "", "", [], [], [], "", None) if r is None else (r.copy(), None, None, wait[0], wait[1], [], [], [], "", None), [raw_st], [in_img, out_ours, out_base, cap_ours, cap_base, pts_st, lbl_st, box_st, txt_in, last_st])
        on_txt = lambda r, s, q, bc: (None, None, None, None, "", "", [], [], [], None) if (rgb := (r if r is not None else (_cap_max_side(s, MAX_UPLOAD_SIDE) if s is not None else None))) is None else (rgb, *_run_prompt(rgb, "text", q, bc), [], [], [], ("text", q))
        txt_in.submit(on_txt, [raw_st, in_img, txt_in, base_radio], out_full)
        find_btn.click(on_txt, [raw_st, in_img, txt_in, base_radio], out_full)
    app.launch(server_port=server_port, share=share)


def main() -> None:
    p = argparse.ArgumentParser(description="EfficientViT-SAM3 — Interactive 5-Mode Demo")
    p.add_argument("--ckpt", default=None); p.add_argument("--l1_ckpt", default=str(ROOT_DIR / "checkpoints" / "efficientvit_sam_l1.pt"))
    p.add_argument("--cnx_ckpt", default=str(ROOT_DIR / "checkpoints" / "convnext_sam3_186m.pt")); p.add_argument("--repos_dir", default=str(ROOT_DIR / "repos"))
    p.add_argument("--device", default=None); p.add_argument("--img_size", type=int, default=1024); p.add_argument("--no-baselines", action="store_true")
    p.add_argument("--self-test", action="store_true"); p.add_argument("--showcase", action="store_true")
    p.add_argument("--out", default="docs/figs/fig_demo_showcase.png"); p.add_argument("--port", type=int, default=7860); p.add_argument("--share", action="store_true")
    args = p.parse_args()

    ckpt = Path(args.ckpt) if args.ckpt else (ROOT_DIR / "checkpoints" / DEFAULT_RELEASE_CKPT_NAME)
    dev = args.device or ("cuda" if torch.cuda.is_available() else ("mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"))
    l1, cnx = None, None
    if not args.no_baselines:
        try:
            l1 = EfficientViTSamL1Baseline(Path(args.l1_ckpt), Path(args.repos_dir), dev)
        except Exception as exc:
            print(f"[Warning] Skipping EfficientViT-SAM-L1: {exc}", flush=True)
        if Path(args.cnx_ckpt).exists():
            try:
                cnx = SAM3StudentPredictor.from_pretrained(args.cnx_ckpt, repos_dir=args.repos_dir, device=dev, auto_download=False)
            except Exception as exc:
                print(f"[Warning] Skipping ConvNeXt-SAM3: {exc}", flush=True)
    ours = SAM3StudentPredictor.from_pretrained(ckpt, repos_dir=args.repos_dir, device=dev, img_size=args.img_size)
    if args.self_test:
        run_self_test(ours, l1, cnx, ckpt_path=ckpt)
    elif args.showcase:
        generate_showcase_figure(ours, l1, cnx, Path(args.out), ckpt_path=ckpt)
    else:
        launch_gradio(ours, l1, cnx, ckpt_path=ckpt, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
