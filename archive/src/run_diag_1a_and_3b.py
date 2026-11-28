"""Wave 1A Combined Fast Diagnostic (~10 min on L40S):
Part A (Target #1A): Zero-Retraining Selective Crop-and-Zoom on Ours (L0) across COCO 2017 Val ViTDet boxes
  - Tests whether cropping a padded 2.5x context window ONLY around small boxes (<48px / <64px)
    recovers the AP_S regression (16.7 -> ~26+) with minimal average latency overhead!
Part B (Target #3A + #3B):
  - Threshold calibration sweep on v2 @ 1024x1024 (recall vs neg FP vs unseen open-vocab)
  - Early-exit decoder depth sweep (layers=6, 5, 4, 3, 2) on SAM 3's 100% frozen grounding head
  - torch.compile (Inductor) end-to-end latency benchmark on L40S!
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
from PIL import Image
from pycocotools import mask as mask_util
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
from tqdm import tqdm

from datasets_zip import COCOZipValDataset, LazyZipReader, decode_coco_ann_mask
from metrics import compute_boundary_iou, compute_iou
from models_wrapper import EfficientViTSamWrapper, ensure_repo_paths
from text_grounding_student import preprocess_squash_512
from eval_sam3_text import postprocess_grounding_out
from eval_sam3_text_v2 import load_v2_frozen_head_student, time_fn


def run_part_a_crop_zoom(data_dir: Path, repos_dir: str, device: str) -> dict[str, Any]:
    print("\n================ PART A: Selective Crop-and-Zoom on Ours (L0) (5,000 COCO Val) ================")
    ckpt = data_dir / "checkpoints" / "dereg_kd_l0" / "dereg_kd_best.pt"
    predictor = EfficientViTSamWrapper("efficientvit-sam-l0", ckpt, repos_dir, device)
    ds_dir = data_dir / "datasets"
    coco_ds = COCOZipValDataset(
        val_zip_path=ds_dir / "val2017.zip",
        instances_json_path=ds_dir / "annotations" / "instances_val2017.json",
        vitdet_json_path=ds_dir / "coco_vitdet.json",
    )

    # Test threshold side_thresh = 64 px (zoom only when max(bw, bh) < 64 px, pad 2.5x, min crop 160 px)
    results_by_cfg: dict[str, Any] = {}
    for cfg_name, side_thresh, pad_mult in [("zoom_max48_pad2.5", 48.0, 2.5), ("zoom_max64_pad2.5", 64.0, 2.5)]:
        coco_results = []
        eval_ids = []
        n_total_boxes, n_zoomed = 0, 0
        t0 = time.perf_counter()

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            for idx in tqdm(range(len(coco_ds)), desc=cfg_name):
                item = coco_ds[idx]
                dets = item["dets"]
                eval_ids.append(item["image_id"])
                if not dets:
                    continue
                img = item["image"]
                H, W = img.shape[:2]

                # Separate normal boxes (encoded once on full image) vs tiny boxes (selective crop-and-zoom)
                normal_dets, small_dets = [], []
                for d in dets:
                    n_total_boxes += 1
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
                        coco_results.append({
                            "image_id": det["image_id"], "category_id": det["category_id"],
                            "segmentation": rle, "score": float(det["score"]),
                        })

                for det in small_dets:
                    n_zoomed += 1
                    x, y, w, h = det["bbox"]
                    cx, cy = x + 0.5 * w, y + 0.5 * h
                    half = max(0.5 * max(w, h) * pad_mult, 64.0)
                    x0 = max(0, int(round(cx - half)))
                    y0 = max(0, int(round(cy - half)))
                    x1 = min(W, int(round(cx + half)))
                    y1 = min(H, int(round(cy + half)))
                    crop = img[y0:y1, x0:x1]
                    predictor.set_image(crop)
                    cbox = np.array([x - x0, y - y0, x + w - x0, y + h - y0], dtype=np.float32)
                    cm, _ = predictor.predict_box(cbox, multimask_output=True)
                    full_m = np.zeros((H, W), dtype=np.uint8)
                    full_m[y0:y1, x0:x1] = cm.astype(np.uint8)
                    rle = mask_util.encode(np.array(full_m[:, :, None], dtype=np.uint8, order="F"))[0]
                    rle["counts"] = rle["counts"].decode("utf-8")
                    coco_results.append({
                        "image_id": det["image_id"], "category_id": det["category_id"],
                        "segmentation": rle, "score": float(det["score"]),
                    })

        dt = time.perf_counter() - t0
        coco_gt = COCO(str(ds_dir / "annotations" / "instances_val2017.json"))
        coco_dt = coco_gt.loadRes(coco_results)
        ce = COCOeval(coco_gt, coco_dt, "segm")
        ce.params.imgIds = eval_ids
        ce.evaluate()
        ce.accumulate()
        ce.summarize()
        s = ce.stats
        res = {
            "AP": round(float(s[0]) * 100.0, 2),
            "AP50": round(float(s[1]) * 100.0, 2),
            "AP75": round(float(s[2]) * 100.0, 2),
            "APS": round(float(s[3]) * 100.0, 2),
            "APM": round(float(s[4]) * 100.0, 2),
            "APL": round(float(s[5]) * 100.0, 2),
            "zoomed_boxes_pct": round(100.0 * n_zoomed / max(1, n_total_boxes), 1),
            "avg_ms_per_img_wall": round(1000.0 * dt / len(coco_ds), 2),
        }
        print(f"==> [{cfg_name}] {res}")
        results_by_cfg[cfg_name] = res
    return results_by_cfg


def run_part_b_text_v2_accel(data_dir: Path, repos_dir: str, device: str) -> dict[str, Any]:
    print("\n================ PART B: v2 @ 1024 Calibration & Frozen Grounding Head Acceleration ================")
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
    stu_1024, _ = load_v2_frozen_head_student(
        data_dir / "checkpoints" / "text_v2_l1_1024_step2" / "best_frozen_head.pt",
        base_l1, repos_dir, device,
    )

    # Load 150 COCO Val images + 20 unseen phrases
    coco_val = json.loads((data_dir / "datasets" / "annotations" / "instances_val2017.json").read_text())
    c2n = {c["id"]: c["name"] for c in coco_val["categories"]}
    all_cats = sorted(c2n.values())
    im2info = {im["id"]: im for im in coco_val["images"]}
    im2anns: dict[int, list[dict[str, Any]]] = {}
    for a in coco_val["annotations"]:
        if not a.get("iscrowd", 0):
            im2anns.setdefault(a["image_id"], []).append(a)
    vids = sorted(im2anns.keys())
    rng = random.Random(42)
    rng.shuffle(vids)
    eval_ids = vids[:150]
    reader = LazyZipReader(str(data_dir / "datasets" / "val2017.zip"))
    unseen = [
        "baseball helmet", "red double decker bus", "person wearing glasses", "wooden furniture",
        "front wheel", "white shirt", "green grass", "traffic sign", "brick wall", "animal head",
        "metallic pole", "blue sky", "building facade", "tree branch", "car headlight", "footwear",
        "baseball cap", "wooden bench", "eyeglasses", "striped animal",
    ]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        ctxt = {n: sam3.backbone.forward_text([n], device=device) for n in all_cats}
        utxt = {p: sam3.backbone.forward_text([p], device=device) for p in unseen}

    # 1. Threshold sweep on v2 @ 1024 (150 COCO + 100 unseen imgs)
    ths = [0.50, 0.42, 0.35, 0.28, 0.22]
    st_c = {t: {"ious": [], "s": [], "m": [], "l": [], "h": 0, "fp": 0, "tp": 0, "tn": 0} for t in ths}
    st_u = {t: {"ious": [], "h": 0, "fp": 0, "tn": 0} for t in ths}
    for idx, img_id in enumerate(eval_ids):
        rgb = reader.read_rgb(f"val2017/{im2info[img_id]['file_name']}")
        h, w = rgb.shape[:2]
        x1024 = preprocess_squash_512(rgb, 1024).unsqueeze(0).to(device)
        unions = {}
        for a in im2anns[img_id]:
            c = c2n[a["category_id"]]
            m = decode_coco_ann_mask(a, h, w)
            if m is not None:
                unions[c] = m if c not in unions else (unions[c] | m)
        negs = rng.sample([c for c in all_cats if c not in unions], k=2)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            fpn = stu_1024.forward_grounding_fpn(x1024)
            pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
            bb = {"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn}
            for c, gtu in unions.items():
                area = int(gtu.sum())
                sk = "s" if area < 32 * 32 else ("m" if area < 96 * 96 else "l")
                out = sam3.forward_grounding(backbone_out={**bb, **ctxt[c]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                for t in ths:
                    m, _, _ = postprocess_grounding_out(out, h, w, thresh=t)
                    st_c[t]["tp"] += 1
                    if m.numel() > 0:
                        st_c[t]["h"] += 1
                        iou = float(compute_iou(m.any(0).squeeze(0).cpu().numpy().astype(bool), gtu))
                    else:
                        iou = 0.0
                    st_c[t]["ious"].append(iou)
                    st_c[t][sk].append(iou)
            for c in negs:
                out = sam3.forward_grounding(backbone_out={**bb, **ctxt[c]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                for t in ths:
                    m, _, _ = postprocess_grounding_out(out, h, w, thresh=t)
                    st_c[t]["tn"] += 1
                    if m.numel() > 0:
                        st_c[t]["fp"] += 1
            if idx < 100:
                stt = proc.set_image(Image.fromarray(rgb))
                for ph in rng.sample(unseen, k=4):
                    stt["backbone_out"].update(utxt[ph])
                    mt, _, _ = postprocess_grounding_out(sam3.forward_grounding(backbone_out=stt["backbone_out"], find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), h, w, thresh=0.5)
                    os_ = sam3.forward_grounding(backbone_out={**bb, **utxt[ph]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                    for t in ths:
                        ms, _, _ = postprocess_grounding_out(os_, h, w, thresh=t)
                        if mt.numel() == 0:
                            st_u[t]["tn"] += 1
                            if ms.numel() > 0:
                                st_u[t]["fp"] += 1
                        else:
                            ut = mt.any(0).squeeze(0).cpu().numpy().astype(bool)
                            if ms.numel() > 0:
                                st_u[t]["h"] += 1
                                st_u[t]["ious"].append(float(compute_iou(ms.any(0).squeeze(0).cpu().numpy().astype(bool), ut)))
                            else:
                                st_u[t]["ious"].append(0.0)

    thresh_res = {}
    for t in ths:
        d = st_c[t]
        p = d["h"] / max(1, d["h"] + d["fp"])
        r = d["h"] / max(1, d["tp"])
        f1 = 100.0 * 2 * p * r / max(1e-8, p + r)
        u = st_u[t]
        rec_t = {
            "coco_mIoU": round(float(np.mean(d["ious"])), 2),
            "S": round(float(np.mean(d["s"])), 2), "M": round(float(np.mean(d["m"])), 2), "L": round(float(np.mean(d["l"])), 2),
            "rec": round(100 * r, 2), "neg_fp": round(100 * d["fp"] / max(1, d["tn"]), 2), "F1": round(f1, 2),
            "unseen_mIoU": round(float(np.mean(u["ious"])), 2),
            "unseen_rec": round(100 * u["h"] / max(1, len(u["ious"])), 2),
            "unseen_fp": round(100 * u["fp"] / max(1, u["tn"]), 2),
        }
        thresh_res[str(t)] = rec_t
        print(f"  [v2@1024 thresh={t:.2f}] {rec_t}")

    # 2. Early-exit encoder/decoder layer truncation + Latency benchmark (zero retraining!)
    print("\n--- Grounding Head Structural Pruning Benchmark (Encoder/Decoder Layers & Queries) ---")
    orig_enc_layers = sam3.transformer.encoder.layers
    orig_dec_layers = sam3.transformer.decoder.layers
    n_enc_full, n_dec_full = len(orig_enc_layers), len(orig_dec_layers)
    print(f"Full SAM 3 grounding head: {n_enc_full} encoder layers, {n_dec_full} decoder layers")

    dummy_x = torch.randn(1, 3, 1024, 1024, device=device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        txt_p = sam3.backbone.forward_text(["person"], device=device)
        fpn_d = stu_1024.forward_grounding_fpn(dummy_x)
        pos_d = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn_d]
        bout_d = {"vision_features": fpn_d[-1], "vision_pos_enc": pos_d, "backbone_fpn": fpn_d, **txt_p}

    layer_res = {}
    for n_dec in (6, 5, 4, 3):
        sam3.transformer.decoder.layers = orig_dec_layers[:n_dec]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            ms_head = time_fn(lambda: sam3.forward_grounding(backbone_out=bout_d, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), warmup=8, iters=30)
            ious_l = []
            for img_id in eval_ids[:50]:
                rgb = reader.read_rgb(f"val2017/{im2info[img_id]['file_name']}")
                h, w = rgb.shape[:2]
                x1024 = preprocess_squash_512(rgb, 1024).unsqueeze(0).to(device)
                fpn = stu_1024.forward_grounding_fpn(x1024)
                pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
                bb = {"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn}
                unions = {}
                for a in im2anns[img_id]:
                    c = c2n[a["category_id"]]
                    m = decode_coco_ann_mask(a, h, w)
                    if m is not None:
                        unions[c] = m if c not in unions else (unions[c] | m)
                for c, gtu in unions.items():
                    out = sam3.forward_grounding(backbone_out={**bb, **ctxt[c]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                    m, _, _ = postprocess_grounding_out(out, h, w, thresh=0.35)
                    ious_l.append(float(compute_iou(m.any(0).squeeze(0).cpu().numpy().astype(bool), gtu)) if m.numel() > 0 else 0.0)
        layer_res[f"dec_{n_dec}L"] = {"head_ms": round(ms_head, 2), "coco50_mIoU_t35": round(float(np.mean(ious_l)), 2)}
        print(f"  [Decoder {n_dec}/{n_dec_full} layers] head_ms={ms_head:.2f}ms | COCO-50 mIoU@0.35={np.mean(ious_l):.2f}%")
    sam3.transformer.decoder.layers = orig_dec_layers

    # 3. torch.compile speedup check on vision + grounding head
    print("\n--- torch.compile Latency Check (L40S, bf16) ---")
    compile_res = {}
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            ms_eager_vis = time_fn(lambda: stu_1024.forward_grounding_fpn(dummy_x), warmup=10, iters=40)
            ms_eager_head = time_fn(lambda: sam3.forward_grounding(backbone_out=bout_d, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), warmup=10, iters=40)
            c_vis = torch.compile(stu_1024.forward_grounding_fpn, mode="reduce-overhead")
            ms_comp_vis = time_fn(lambda: c_vis(dummy_x), warmup=15, iters=40)
            c_enc = torch.compile(sam3.transformer.encoder, mode="default")
            sam3.transformer.encoder = c_enc
            ms_comp_head = time_fn(lambda: sam3.forward_grounding(backbone_out=bout_d, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), warmup=15, iters=40)
        compile_res = {
            "eager_vis_1024_ms": round(ms_eager_vis, 2),
            "compiled_vis_1024_ms": round(ms_comp_vis, 2),
            "eager_head_ms": round(ms_eager_head, 2),
            "compiled_head_ms": round(ms_comp_head, 2),
        }
        print("  torch.compile:", compile_res)
    except Exception as e:
        compile_res = {"error": str(e)}
        print("  torch.compile error:", e)

    return {"thresh_sweep_1024": thresh_res, "decoder_early_exit": layer_res, "torch_compile": compile_res}


def main() -> None:
    data_dir = Path("/home/harshila/orcd/pool/tinyml_sam3")
    repos_dir = "/home/harshila/tinyml_sam3/repos"
    ensure_repo_paths(repos_dir)
    device = "cuda"

    out = {
        "part_a_crop_zoom": run_part_a_crop_zoom(data_dir, repos_dir, device),
        "part_b_text_v2_accel": run_part_b_text_v2_accel(data_dir, repos_dir, device),
    }
    out_p = data_dir / "results" / "diag_1a_and_3b.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print("\n=== SAVED ALL WAVE-1A RESULTS TO", out_p, "===")


if __name__ == "__main__":
    main()
