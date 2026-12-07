"""Interactive 5-mode Gradio studio for EfficientViT-SAM3."""
from __future__ import annotations

import argparse
import sys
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
