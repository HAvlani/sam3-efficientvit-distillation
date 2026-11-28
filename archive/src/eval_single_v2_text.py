"""Evaluate a single 100%-frozen-head v2 / unified dual-neck checkpoint on the exact
500-image COCO Val + 600-prompt Strictly Held-Out Unseen Open-Vocabulary protocol
at thresh = {0.50, 0.35, 0.28}, plus L40S vision/head/E2E latency.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
from PIL import Image
import torch

from datasets_zip import LazyZipReader, decode_coco_ann_mask
from metrics import compute_boundary_iou, compute_iou
from models_wrapper import ensure_repo_paths
from text_grounding_student import preprocess_squash_512
from eval_sam3_text import postprocess_grounding_out
from eval_sam3_text_v2 import load_v2_frozen_head_student, time_fn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--tag", type=str, default="unified_l1_768")
    parser.add_argument("--dec_layers", type=int, default=6)
    parser.add_argument("--data_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3")
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    ensure_repo_paths(args.repos_dir)
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    device = "cuda"
    sam3 = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False, device=device, eval_mode=True,
        enable_segmentation=True, enable_inst_interactivity=False,
    ).eval()
    for p in sam3.parameters():
        p.requires_grad_(False)
    proc = Sam3Processor(sam3, device=device, confidence_threshold=0.5)
    orig_dec_layers = sam3.transformer.decoder.layers
    if args.dec_layers < 6:
        sam3.transformer.decoder.layers = orig_dec_layers[: args.dec_layers]
        sam3.transformer.decoder.num_layers = args.dec_layers

    base_l1 = data_dir / "checkpoints" / "dereg_kd_l1" / "dereg_kd_best.pt"
    stu, img_size = load_v2_frozen_head_student(Path(args.ckpt), base_l1, args.repos_dir, device)

    # Latency benchmark
    dummy_x = torch.randn(1, 3, img_size, img_size, device=device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        txt_p = sam3.backbone.forward_text(["person"], device=device)
        fpn_d = stu.forward_grounding_fpn(dummy_x)
        pos_d = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn_d]
        bout_d = {"vision_features": fpn_d[-1], "vision_pos_enc": pos_d, "backbone_fpn": fpn_d, **txt_p}
        ms_vis = time_fn(lambda: stu.forward_grounding_fpn(dummy_x), warmup=10, iters=40)
        ms_head = time_fn(
            lambda: sam3.forward_grounding(
                backbone_out=bout_d, find_input=proc.find_stage,
                geometric_prompt=sam3._get_dummy_prompt(), find_target=None,
            ),
            warmup=10, iters=40,
        )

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
    eval_ids = vids[:500]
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

    ths = [0.50, 0.35, 0.28]
    c_stats = {t: {"ious": [], "bious": [], "s": [], "m": [], "l": [], "h": 0, "fp": 0, "tp": 0, "tn": 0} for t in ths}
    u_stats = {t: {"ious": [], "h": 0, "fp": 0, "tn": 0} for t in ths}

    for idx, img_id in enumerate(eval_ids):
        rgb = reader.read_rgb(f"val2017/{im2info[img_id]['file_name']}")
        h, w = rgb.shape[:2]
        unions = {}
        for a in im2anns[img_id]:
            c = c2n[a["category_id"]]
            m = decode_coco_ann_mask(a, h, w)
            if m is not None:
                unions[c] = m if c not in unions else (unions[c] | m)
        negs = rng.sample([c for c in all_cats if c not in unions], k=2)

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            fpn = stu.forward_grounding_fpn(preprocess_squash_512(rgb, img_size).unsqueeze(0).to(device))
            pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
            bb = {"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn}

            for c, gtu in unions.items():
                area = int(gtu.sum())
                sk = "s" if area < 32 * 32 else ("m" if area < 96 * 96 else "l")
                out = sam3.forward_grounding(backbone_out={**bb, **ctxt[c]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                for t in ths:
                    mm, _, _ = postprocess_grounding_out(out, h, w, thresh=t)
                    st = c_stats[t]
                    st["tp"] += 1
                    if mm.numel() > 0:
                        st["h"] += 1
                        u = mm.any(0).squeeze(0).cpu().numpy().astype(bool)
                        iou, biou = float(compute_iou(u, gtu)), float(compute_boundary_iou(u, gtu))
                    else:
                        iou, biou = 0.0, 0.0
                    st["ious"].append(iou)
                    st["bious"].append(biou)
                    st[sk].append(iou)

            for c in negs:
                out = sam3.forward_grounding(backbone_out={**bb, **ctxt[c]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                for t in ths:
                    mm, _, _ = postprocess_grounding_out(out, h, w, thresh=t)
                    st = c_stats[t]
                    st["tn"] += 1
                    if mm.numel() > 0:
                        st["fp"] += 1

            if idx < 150:
                if args.dec_layers < 6:
                    sam3.transformer.decoder.layers = orig_dec_layers
                    sam3.transformer.decoder.num_layers = 6
                stt = proc.set_image(Image.fromarray(rgb))
                phs = rng.sample(unseen, k=4)
                t_masks = {}
                for ph in phs:
                    stt["backbone_out"].update(utxt[ph])
                    mt, _, _ = postprocess_grounding_out(
                        sam3.forward_grounding(backbone_out=stt["backbone_out"], find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None),
                        h, w, thresh=0.5,
                    )
                    t_masks[ph] = mt
                if args.dec_layers < 6:
                    sam3.transformer.decoder.layers = orig_dec_layers[: args.dec_layers]
                    sam3.transformer.decoder.num_layers = args.dec_layers
                for ph in phs:
                    mt = t_masks[ph]
                    os_ = sam3.forward_grounding(backbone_out={**bb, **utxt[ph]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                    for t in ths:
                        ms, _, _ = postprocess_grounding_out(os_, h, w, thresh=t)
                        us = u_stats[t]
                        if mt.numel() == 0:
                            us["tn"] += 1
                            if ms.numel() > 0:
                                us["fp"] += 1
                        else:
                            ut = mt.any(0).squeeze(0).cpu().numpy().astype(bool)
                            if ms.numel() > 0:
                                us["h"] += 1
                                us["ious"].append(float(compute_iou(ms.any(0).squeeze(0).cpu().numpy().astype(bool), ut)))
                            else:
                                us["ious"].append(0.0)

    res: dict[str, Any] = {
        "tag": args.tag,
        "ckpt": args.ckpt,
        "img_size": img_size,
        "vision_ms": round(ms_vis, 2),
        "head_ms": round(ms_head, 2),
        "e2e_ms": round(ms_vis + ms_head, 2),
        "thresholds": {},
    }
    for t in ths:
        d = c_stats[t]
        p = d["h"] / max(1, d["h"] + d["fp"])
        r = d["h"] / max(1, d["tp"])
        f1 = 100.0 * 2 * p * r / max(1e-8, p + r)
        u = u_stats[t]
        row = {
            "pos_mIoU": round(float(np.mean(d["ious"])), 2),
            "pos_BIoU": round(float(np.mean(d["bious"])), 2),
            "pos_mIoU_S": round(float(np.mean(d["s"])), 2),
            "pos_mIoU_M": round(float(np.mean(d["m"])), 2),
            "pos_mIoU_L": round(float(np.mean(d["l"])), 2),
            "pos_recall": round(100 * r, 2),
            "neg_fp_rate": round(100 * d["fp"] / max(1, d["tn"]), 2),
            "presence_F1": round(f1, 2),
            "unseen_mIoU": round(float(np.mean(u["ious"])), 2),
            "unseen_rec": round(100 * u["h"] / max(1, len(u["ious"])), 2),
            "unseen_fp": round(100 * u["fp"] / max(1, u["tn"]), 2),
        }
        res["thresholds"][f"t{t:.2f}"] = row
        print(f"  [{args.tag} thresh={t:.2f}] {row}")

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print("Saved unified text eval to", out_p)


if __name__ == "__main__":
    main()
