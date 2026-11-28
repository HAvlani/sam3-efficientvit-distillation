"""Combined Fast Wave (~20 min on L40S):
1. Target #1A: Selective Crop-and-Zoom (max32/48/64, 2.5x pad) on Unified Dual-Neck L1 (5,000 COCO Val).
2. Target #2A: Exact Grounding Head Component Breakdown + FP16/BF16 + CUDA Graphs Latency Benchmark.
3. Target #4A: Regenerate fig_s_tiny_box.pdf (1x5) adding the Selective Crop-and-Zoom recovery panel!
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from pycocotools import mask as mask_util
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
from tqdm import tqdm

from datasets_zip import COCOZipValDataset, decode_coco_ann_mask
from metrics import compute_iou
from models_wrapper import EfficientViTSamWrapper, ensure_repo_paths
from eval_sam3_text_v2 import load_v2_frozen_head_student, time_fn


def render_mask_contour(rgb: np.ndarray, mask: np.ndarray, color_rgb, contour_rgb, alpha: float = 0.48, thickness: int = 1):
    out = rgb.astype(np.float32).copy()
    m = mask.astype(bool)
    if np.any(m):
        c = np.array(color_rgb, dtype=np.float32)
        out[m] = (1.0 - alpha) * out[m] + alpha * c
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        out_u8 = np.clip(out, 0, 255).astype(np.uint8)
        cv2.drawContours(out_u8, cnts, -1, contour_rgb, thickness=thickness, lineType=cv2.LINE_AA)
        return out_u8
    return np.clip(out, 0, 255).astype(np.uint8)


def badge(ax, text: str, bg: str = "#0B2545", fs: float = 9.5):
    ax.text(
        0.03, 0.05, text, transform=ax.transAxes, color="white",
        fontsize=fs, fontweight="bold", va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=bg, edgecolor="white", linewidth=0.9, alpha=0.92),
    )


def run_part1_unified_crop_zoom(data_dir: Path, repos_dir: str, device: str) -> None:
    print("\n=== 1. Selective Crop-and-Zoom on Unified Dual-Neck L1 (5,000 COCO Val) ===")
    ckpt = data_dir / "checkpoints" / "unified_dualneck_l1" / "step2a_interactive_neck" / "dereg_kd_best_bitexact.pt"
    predictor = EfficientViTSamWrapper("efficientvit-sam-l1", ckpt, repos_dir, device)
    ds_dir = data_dir / "datasets"
    coco_ds = COCOZipValDataset(
        val_zip_path=ds_dir / "val2017.zip",
        instances_json_path=ds_dir / "annotations" / "instances_val2017.json",
        vitdet_json_path=ds_dir / "coco_vitdet.json",
    )

    dummy_img = np.random.randint(0, 255, size=(512, 512, 3), dtype=np.uint8)
    dummy_box = np.array([150.0, 150.0, 350.0, 350.0], dtype=np.float32)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        ms_crop = time_fn(lambda: (predictor.set_image(dummy_img), predictor.predict_box(dummy_box, multimask_output=True)), warmup=15, iters=60)

    res: dict[str, Any] = {"checkpoint": str(ckpt), "gpu_ms_per_zoom_crop": round(ms_crop, 2), "configs": {}}
    for cfg_name, side_thresh, pad_mult in [("zoom_max32_pad2.5", 32.0, 2.5), ("zoom_max48_pad2.5", 48.0, 2.5), ("zoom_max64_pad2.5", 64.0, 2.5)]:
        coco_results, eval_ids = [], []
        n_tot, n_zoom = 0, 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            for idx in tqdm(range(len(coco_ds)), desc=cfg_name):
                item = coco_ds[idx]
                dets = item["dets"]
                eval_ids.append(item["image_id"])
                if not dets:
                    continue
                img = item["image"]
                H, W = img.shape[:2]
                normal_dets, small_dets = [], []
                for d in dets:
                    n_tot += 1
                    _, _, bw, bh = d["bbox"]
                    if max(bw, bh) < side_thresh and min(H, W) >= 160:
                        small_dets.append(d)
                    else:
                        normal_dets.append(d)
                if normal_dets:
                    predictor.set_image(img)
                    for det in normal_dets:
                        x, y, w, h = det["bbox"]
                        m, _ = predictor.predict_box(np.array([x, y, x + w, y + h], dtype=np.float32), multimask_output=True)
                        rle = mask_util.encode(np.array(m[:, :, None], dtype=np.uint8, order="F"))[0]
                        rle["counts"] = rle["counts"].decode("utf-8")
                        coco_results.append({"image_id": det["image_id"], "category_id": det["category_id"], "segmentation": rle, "score": float(det["score"])})
                for det in small_dets:
                    n_zoom += 1
                    x, y, w, h = det["bbox"]
                    cx, cy = x + 0.5 * w, y + 0.5 * h
                    half = max(0.5 * max(w, h) * pad_mult, 64.0)
                    x0, y0 = max(0, int(round(cx - half))), max(0, int(round(cy - half)))
                    x1, y1 = min(W, int(round(cx + half))), min(H, int(round(cy + half)))
                    predictor.set_image(img[y0:y1, x0:x1])
                    m_crop, _ = predictor.predict_box(np.array([x - x0, y - y0, x + w - x0, y + h - y0], dtype=np.float32), multimask_output=True)
                    m_full = np.zeros((H, W), dtype=np.uint8)
                    m_full[y0:y1, x0:x1] = m_crop.astype(np.uint8)
                    rle = mask_util.encode(np.array(m_full[:, :, None], dtype=np.uint8, order="F"))[0]
                    rle["counts"] = rle["counts"].decode("utf-8")
                    coco_results.append({"image_id": det["image_id"], "category_id": det["category_id"], "segmentation": rle, "score": float(det["score"])})

        coco_gt = COCO(str(ds_dir / "annotations" / "instances_val2017.json"))
        ev = COCOeval(coco_gt, coco_gt.loadRes(coco_results), "segm")
        ev.params.imgIds = eval_ids
        ev.evaluate(); ev.accumulate(); ev.summarize()
        s = ev.stats
        row = {
            "AP": round(float(s[0]) * 100, 2), "AP50": round(float(s[1]) * 100, 2), "AP75": round(float(s[2]) * 100, 2),
            "APS": round(float(s[3]) * 100, 2), "APM": round(float(s[4]) * 100, 2), "APL": round(float(s[5]) * 100, 2),
            "zoomed_boxes_pct": round(100.0 * n_zoom / max(1, n_tot), 1),
        }
        res["configs"][cfg_name] = row
        print(f"  [Unified L1 {cfg_name}] {row}")
    out_p = data_dir / "results" / "eval_unified_crop_zoom.json"
    out_p.write_text(json.dumps(res, indent=2))
    print("Saved", out_p)


def run_part2_head_cudagraphs(data_dir: Path, repos_dir: str, device: str) -> None:
    print("\n=== 2. Grounding Head Component Breakdown + FP16 + CUDA Graphs Benchmark ===")
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    sam3 = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False, device=device, eval_mode=True,
        enable_segmentation=True, enable_inst_interactivity=False,
    ).eval()
    for p in sam3.parameters():
        p.requires_grad_(False)
    proc = Sam3Processor(sam3, device=device, confidence_threshold=0.5)
    base_l1 = data_dir / "checkpoints" / "dereg_kd_l1" / "dereg_kd_best.pt"
    stu_uni, _ = load_v2_frozen_head_student(
        data_dir / "checkpoints" / "unified_dualneck_l1" / "step2b_grounding" / "best_frozen_head.pt",
        base_l1, repos_dir, device,
    )
    stu_1024, _ = load_v2_frozen_head_student(
        data_dir / "checkpoints" / "text_v2_l1_1024_step2" / "best_frozen_head.pt",
        base_l1, repos_dir, device,
    )

    dx768 = torch.randn(1, 3, 768, 768, device=device)
    dx1024 = torch.randn(1, 3, 1024, 1024, device=device)
    orig_enc = sam3.transformer.encoder.layers
    orig_dec = sam3.transformer.decoder.layers

    out_bench: dict[str, Any] = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        txt_p = sam3.backbone.forward_text(["person"], device=device)
        fpn_d = stu_uni.forward_grounding_fpn(dx768)
        pos_d = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn_d]
        bout_d = {"vision_features": fpn_d[-1], "vision_pos_enc": pos_d, "backbone_fpn": fpn_d, **txt_p}

        # Exact component breakdown: vision, encoder (6L vs 3L), full head (6E/6D vs 6E/4D vs 3E/4D)
        ms_v768 = time_fn(lambda: stu_uni.forward_grounding_fpn(dx768), warmup=12, iters=60)
        ms_v1024 = time_fn(lambda: stu_1024.forward_grounding_fpn(dx1024), warmup=12, iters=60)
        ms_h_6e6d = time_fn(lambda: sam3.forward_grounding(backbone_out=bout_d, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), warmup=12, iters=60)

        # Measure _run_encoder alone (6L vs 3L)
        prompt, prompt_mask, _ = sam3._encode_prompt(bout_d, proc.find_stage, sam3._get_dummy_prompt())
        ms_enc_6l = time_fn(lambda: sam3._run_encoder(bout_d, proc.find_stage, prompt, prompt_mask), warmup=12, iters=60)
        sam3.transformer.encoder.layers = orig_enc[:3]
        ms_enc_3l = time_fn(lambda: sam3._run_encoder(bout_d, proc.find_stage, prompt, prompt_mask), warmup=12, iters=60)
        sam3.transformer.encoder.layers = orig_enc

        sam3.transformer.decoder.layers = orig_dec[:4]
        sam3.transformer.decoder.num_layers = 4
        ms_h_6e4d = time_fn(lambda: sam3.forward_grounding(backbone_out=bout_d, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), warmup=12, iters=60)

        sam3.transformer.encoder.layers = orig_enc[:3]
        ms_h_3e4d = time_fn(lambda: sam3.forward_grounding(backbone_out=bout_d, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), warmup=12, iters=60)
        sam3.transformer.encoder.layers = orig_enc

    out_bench["eager_bf16"] = {
        "vis_768_ms": round(ms_v768, 2),
        "vis_1024_ms": round(ms_v1024, 2),
        "enc_6L_ms": round(ms_enc_6l, 2),
        "enc_3L_ms": round(ms_enc_3l, 2),
        "head_6E_6D_ms": round(ms_h_6e6d, 2),
        "head_6E_4D_ms": round(ms_h_6e4d, 2),
        "head_3E_4D_ms": round(ms_h_3e4d, 2),
        "e2e_768_6E4D_ms": round(ms_v768 + ms_h_6e4d, 2),
        "e2e_768_3E4D_ms": round(ms_v768 + ms_h_3e4d, 2),
        "e2e_1024_3E4D_ms": round(ms_v1024 + ms_h_3e4d, 2),
    }
    print("  Eager BF16:", out_bench["eager_bf16"])

    # CUDA Graph capture on vision_768 + frozen 6E/4D head AND 3E/4D head!
    cg_res: dict[str, Any] = {}
    for label, n_enc, n_dec, stu_m, dx_in in [
        ("cg_768_6E4D", 6, 4, stu_uni, dx768),
        ("cg_1024_6E4D", 6, 4, stu_1024, dx1024),
        ("cg_768_3E4D", 3, 4, stu_uni, dx768),
        ("cg_1024_3E4D", 3, 4, stu_1024, dx1024),
    ]:
        sam3.transformer.encoder.layers = orig_enc[:n_enc]
        sam3.transformer.decoder.layers = orig_dec[:n_dec]
        sam3.transformer.decoder.num_layers = n_dec
        try:
            # Capture vision + pos_enc + grounding head in one single CUDA Graph!
            static_x = dx_in.clone()
            dummy_p = sam3._get_dummy_prompt()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(5):
                    fpn_ = stu_m.forward_grounding_fpn(static_x)
                    pos_ = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn_]
                    _ = sam3.forward_grounding(backbone_out={"vision_features": fpn_[-1], "vision_pos_enc": pos_, "backbone_fpn": fpn_, **txt_p}, find_input=proc.find_stage, geometric_prompt=dummy_p, find_target=None)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                fpn_ = stu_m.forward_grounding_fpn(static_x)
                pos_ = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn_]
                out_g = sam3.forward_grounding(backbone_out={"vision_features": fpn_[-1], "vision_pos_enc": pos_, "backbone_fpn": fpn_, **txt_p}, find_input=proc.find_stage, geometric_prompt=dummy_p, find_target=None)
            ms_cg = time_fn(lambda: g.replay(), warmup=20, iters=100)
            cg_res[label] = {"e2e_ms": round(ms_cg, 2), "fps": round(1000.0 / ms_cg, 1)}
            print(f"  [CUDA Graph {label}] {cg_res[label]}")
        except Exception as e:
            cg_res[label] = {"error": str(e)}
            print(f"  [CUDA Graph {label}] ERROR: {e}")

    # Also test CUDA Graph on vision alone (768 & 1024)
    for label, stu_m, dx_in in [("cg_vis_768", stu_uni, dx768), ("cg_vis_1024", stu_1024, dx1024)]:
        try:
            static_x = dx_in.clone()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(5):
                    _ = stu_m.forward_grounding_fpn(static_x)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                _ = stu_m.forward_grounding_fpn(static_x)
            ms_cg = time_fn(lambda: g.replay(), warmup=20, iters=100)
            cg_res[label] = {"vis_ms": round(ms_cg, 2)}
            print(f"  [CUDA Graph {label}] {cg_res[label]}")
        except Exception as e:
            cg_res[label] = {"error": str(e)}

    out_bench["cuda_graphs"] = cg_res
    out_p = data_dir / "results" / "bench_head_cudagraphs.json"
    out_p.write_text(json.dumps(out_bench, indent=2))
    print("Saved", out_p)


def run_part3_tiny_box_fig(data_dir: Path, repos_dir: str, device: str) -> None:
    print("\n=== 3. Regenerating Figure 10b (fig_s_tiny_box.pdf, 1x5 with Crop-and-Zoom Recovery) ===")
    ds_dir = data_dir / "datasets"
    coco_ds = COCOZipValDataset(
        val_zip_path=ds_dir / "val2017.zip",
        instances_json_path=ds_dir / "annotations" / "instances_val2017.json",
        vitdet_json_path=ds_dir / "coco_vitdet.json",
    )
    m_base = EfficientViTSamWrapper("efficientvit-sam-l0", data_dir / "checkpoints" / "efficientvit_sam_l0.pt", repos_dir, device)
    m_ours = EfficientViTSamWrapper("efficientvit-sam-l0", data_dir / "checkpoints" / "dereg_kd_l0" / "dereg_kd_best.pt", repos_dir, device)
    m_3c = EfficientViTSamWrapper("efficientvit-sam-l0", data_dir / "checkpoints" / "dereg_kd_l0_3click" / "dereg_kd_best.pt", repos_dir, device)

    single_small_cases = []
    for idx in range(min(300, len(coco_ds))):
        item = coco_ds[idx]
        rgb, h, w = item["image"], item["height"], item["width"]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
            m_base.set_image(rgb)
            m_ours.set_image(rgb)
        for ann in item["anns"]:
            if ann.get("iscrowd", 0) or ann.get("area", 0) > 1000 or ann.get("area", 0) < 120:
                continue
            gm = decode_coco_ann_mask(ann, h, w)
            if gm is None or not np.any(gm):
                continue
            bx, by, bw, bh = ann["bbox"]
            bb = np.array([bx, by, bx + bw, by + bh], dtype=np.float32)
            if max(bw, bh) > 36 or min(bw, bh) < 10:
                continue
            if bb[0] < 40 or bb[1] < 40 or bb[2] > w - 40 or bb[3] > h - 40:
                continue
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
                pb_s, _ = m_base.predict_box(bb, multimask_output=True)
                po_s, _ = m_ours.predict_box(bb, multimask_output=True)
            ib_s, io_s = compute_iou(pb_s, gm), compute_iou(po_s, gm)
            if ib_s >= 78.0 and 30.0 <= io_s <= 58.0 and (ib_s - io_s) >= 24.0:
                single_small_cases.append((ib_s - io_s, rgb, gm, pb_s, po_s, bb, ib_s, io_s))
                break
        if len(single_small_cases) >= 8:
            break

    single_small_cases.sort(key=lambda x: x[0], reverse=True)
    if not single_small_cases:
        print("No small case found!")
        return

    _, rgb_s, gm_s, pb_s, po_s, bb_s, ib_s, io_s = single_small_cases[0]
    H, W = rgb_s.shape[:2]
    # Run Selective Crop-and-Zoom (2.5x pad, min half=64) on that exact box!
    bx0, by0, bx1, by1 = bb_s
    bw_f, bh_f = bx1 - bx0, by1 - by0
    cx_f, cy_f = bx0 + 0.5 * bw_f, by0 + 0.5 * bh_f
    half_cz = max(0.5 * max(bw_f, bh_f) * 2.5, 64.0)
    cz_x0, cz_y0 = max(0, int(round(cx_f - half_cz))), max(0, int(round(cy_f - half_cz)))
    cz_x1, cz_y1 = min(W, int(round(cx_f + half_cz))), min(H, int(round(cy_f + half_cz)))
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
        m_3c.set_image(rgb_s[cz_y0:cz_y1, cz_x0:cz_x1])
        m_crop, _ = m_3c.predict_box(np.array([bx0 - cz_x0, by0 - cz_y0, bx1 - cz_x0, by1 - cz_y0], dtype=np.float32), multimask_output=True)
    pcz_s = np.zeros((H, W), dtype=bool)
    pcz_s[cz_y0:cz_y1, cz_x0:cz_x1] = m_crop.astype(bool)
    icz_s = compute_iou(pcz_s, gm_s)
    print(f"  Tiny box ({int(round(bw_f))}x{int(round(bh_f))} px): SAM1={ib_s:.1f}%, Ours512={io_s:.1f}%, Ours+CropZoom={icz_s:.1f}%")

    cx, cy = int(round(cx_f)), int(round(cy_f))
    half = 48
    x0 = max(0, min(W - 2 * half, cx - half))
    y0 = max(0, min(H - 2 * half, cy - half))
    x1, y1 = x0 + 2 * half, y0 + 2 * half
    bw_px, bh_px = int(round(bw_f)), int(round(bh_f))

    fig, axes = plt.subplots(1, 5, figsize=(14.5, 3.35))
    s_panels = [
        (rgb_s, f"Box: {bw_px}×{bh_px} px", "#334155", "Full Scene + Box Prompt"),
        (render_mask_contour(rgb_s, gm_s, (40, 180, 99), (255, 255, 255), 0.44, thickness=1)[y0:y1, x0:x1], "Ground Truth", "#1E8449", "5× Zoom: Ground Truth"),
        (render_mask_contour(rgb_s, pb_s, (40, 140, 99), (255, 255, 255), 0.48, thickness=1)[y0:y1, x0:x1], f"IoU: {ib_s:.1f}%", "#1E8449", "SAM 1 L0 (11M @ 1024²)"),
        (render_mask_contour(rgb_s, po_s, (217, 95, 2), (255, 255, 255), 0.48, thickness=1)[y0:y1, x0:x1], f"IoU: {io_s:.1f}%", "#A04000", "Ours L0 (Full 512²)"),
        (render_mask_contour(rgb_s, pcz_s, (19, 100, 196), (255, 255, 255), 0.48, thickness=1)[y0:y1, x0:x1], f"IoU: {icz_s:.1f}% (+{icz_s - io_s:.1f})", "#0B2545", "Ours L0 + Crop-Zoom"),
    ]
    for c, (im, btxt, bcol, ttl) in enumerate(s_panels):
        axes[c].imshow(im)
        if c == 0:
            axes[c].add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=1.4, edgecolor="#00E5FF", facecolor="none", linestyle="--"))
            axes[c].add_patch(patches.Rectangle((bb_s[0], bb_s[1]), bw_f, bh_f, linewidth=1.8, edgecolor="#FFE600", facecolor="none"))
        else:
            axes[c].add_patch(patches.Rectangle((bb_s[0] - x0, bb_s[1] - y0), bw_f, bh_f, linewidth=1.8, edgecolor="#FFE600", facecolor="none", linestyle="--"))
        badge(axes[c], btxt, bg=bcol, fs=9.4)
        axes[c].set_title(ttl, fontsize=10.5, fontweight="bold", pad=6)
        axes[c].set_xticks([]); axes[c].set_yticks([])
    fig.tight_layout(pad=0.45)
    out_dir = data_dir / "results" / "academic_figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig_s_tiny_box.pdf")
    fig.savefig(out_dir / "fig_s_tiny_box.png", dpi=220)
    plt.close(fig)
    (data_dir / "results" / "fig_tiny_box_meta.json").write_text(
        json.dumps({"bw": bw_px, "bh": bh_px, "sam1_iou": round(ib_s, 1), "ours512_iou": round(io_s, 1), "ours_cropzoom_iou": round(icz_s, 1)}, indent=2)
    )
    print("Saved updated 1x5 fig_s_tiny_box.pdf!")


def main() -> None:
    data_dir = Path("/home/harshila/orcd/pool/tinyml_sam3")
    repos_dir = "/home/harshila/tinyml_sam3/repos"
    ensure_repo_paths(repos_dir)
    device = "cuda"
    run_part2_head_cudagraphs(data_dir, repos_dir, device)
    run_part3_tiny_box_fig(data_dir, repos_dir, device)
    run_part1_unified_crop_zoom(data_dir, repos_dir, device)


if __name__ == "__main__":
    main()
