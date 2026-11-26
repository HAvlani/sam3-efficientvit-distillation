"""Target #3A + #3B Complete Benchmark on NVIDIA L40S:
1. Exact 500-image COCO Val + 600-prompt Strictly Held-Out Unseen Open-Vocab evaluation of
   v2 @ 768 and v2 @ 1024 at thresh = {0.50, 0.35, 0.28} (zero retraining calibration).
2. Grounding Head Acceleration Sweep (SAM 3 100% frozen head):
   - Decoder early-exit depth (6, 5, 4, 3, 2 layers) with exact decoder.num_layers update
   - Query pruning (200, 100, 64 queries)
   - torch.compile (Inductor) speedup on vision stack + frozen grounding head!
"""
from __future__ import annotations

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
    data_dir = Path("/home/harshila/orcd/pool/tinyml_sam3")
    repos_dir = "/home/harshila/tinyml_sam3/repos"
    ensure_repo_paths(repos_dir)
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

    base_l1 = data_dir / "checkpoints" / "dereg_kd_l1" / "dereg_kd_best.pt"
    stu_768, _ = load_v2_frozen_head_student(
        data_dir / "checkpoints" / "text_v2_l1_768_step2" / "best_frozen_head.pt",
        base_l1, repos_dir, device,
    )
    stu_1024, _ = load_v2_frozen_head_student(
        data_dir / "checkpoints" / "text_v2_l1_1024_step2" / "best_frozen_head.pt",
        base_l1, repos_dir, device,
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

    # 1. Exact 500-image COCO + 600-prompt Unseen at calibrated thresh = {0.50, 0.35, 0.28}
    print("=== 1. Exact 500-Image COCO + 600-Prompt Unseen Calibration Sweep (v2@768 & v2@1024) ===")
    ths = [0.50, 0.35, 0.28]
    models = [("v2_768", stu_768, 768), ("v2_1024", stu_1024, 1024)]
    c_stats = {
        (m, t): {"ious": [], "bious": [], "s": [], "m": [], "l": [], "h": 0, "fp": 0, "tp": 0, "tn": 0}
        for m, _, _ in models for t in ths
    }
    u_stats = {(m, t): {"ious": [], "h": 0, "fp": 0, "tn": 0} for m, _, _ in models for t in ths}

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
            bouts = {}
            for mn, sm, sz in models:
                fpn = sm.forward_grounding_fpn(preprocess_squash_512(rgb, sz).unsqueeze(0).to(device))
                pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
                bouts[mn] = {"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn}

            for c, gtu in unions.items():
                area = int(gtu.sum())
                sk = "s" if area < 32 * 32 else ("m" if area < 96 * 96 else "l")
                for mn, _, _ in models:
                    out = sam3.forward_grounding(backbone_out={**bouts[mn], **ctxt[c]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                    for t in ths:
                        mm, _, _ = postprocess_grounding_out(out, h, w, thresh=t)
                        st = c_stats[(mn, t)]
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
                for mn, _, _ in models:
                    out = sam3.forward_grounding(backbone_out={**bouts[mn], **ctxt[c]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                    for t in ths:
                        mm, _, _ = postprocess_grounding_out(out, h, w, thresh=t)
                        st = c_stats[(mn, t)]
                        st["tn"] += 1
                        if mm.numel() > 0:
                            st["fp"] += 1

            if idx < 150:
                stt = proc.set_image(Image.fromarray(rgb))
                for ph in rng.sample(unseen, k=4):
                    stt["backbone_out"].update(utxt[ph])
                    mt, _, _ = postprocess_grounding_out(sam3.forward_grounding(backbone_out=stt["backbone_out"], find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), h, w, thresh=0.5)
                    for mn, _, _ in models:
                        os_ = sam3.forward_grounding(backbone_out={**bouts[mn], **utxt[ph]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                        for t in ths:
                            ms, _, _ = postprocess_grounding_out(os_, h, w, thresh=t)
                            us = u_stats[(mn, t)]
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

    cal_500 = {}
    for mn, _, _ in models:
        cal_500[mn] = {}
        for t in ths:
            d = c_stats[(mn, t)]
            p = d["h"] / max(1, d["h"] + d["fp"])
            r = d["h"] / max(1, d["tp"])
            f1 = 100.0 * 2 * p * r / max(1e-8, p + r)
            u = u_stats[(mn, t)]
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
            cal_500[mn][f"t{t:.2f}"] = row
            print(f"  [{mn} thresh={t:.2f}] {row}")

    # 2. Grounding Head Structural Acceleration (Decoder Early-Exit + Query Pruning + torch.compile)
    print("\n=== 2. Grounding Head Acceleration Sweep (Zero Retraining, 100 COCO Val imgs @ thresh=0.35) ===")
    dummy_x768 = torch.randn(1, 3, 768, 768, device=device)
    dummy_x1024 = torch.randn(1, 3, 1024, 1024, device=device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        txt_p = sam3.backbone.forward_text(["person"], device=device)
        fpn_d = stu_1024.forward_grounding_fpn(dummy_x1024)
        pos_d = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn_d]
        bout_d = {"vision_features": fpn_d[-1], "vision_pos_enc": pos_d, "backbone_fpn": fpn_d, **txt_p}
        ms_vis_768 = time_fn(lambda: stu_768.forward_grounding_fpn(dummy_x768), warmup=10, iters=40)
        ms_vis_1024 = time_fn(lambda: stu_1024.forward_grounding_fpn(dummy_x1024), warmup=10, iters=40)

    # Pre-encode 100 COCO val images with stu_1024 for fast sweep
    pre100 = []
    for img_id in eval_ids[:100]:
        rgb = reader.read_rgb(f"val2017/{im2info[img_id]['file_name']}")
        h, w = rgb.shape[:2]
        unions = {}
        for a in im2anns[img_id]:
            c = c2n[a["category_id"]]
            m = decode_coco_ann_mask(a, h, w)
            if m is not None:
                unions[c] = m if c not in unions else (unions[c] | m)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            fpn = stu_1024.forward_grounding_fpn(preprocess_squash_512(rgb, 1024).unsqueeze(0).to(device))
            pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
            bb = {"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn}
        pre100.append((h, w, unions, bb))

    orig_enc_layers = sam3.transformer.encoder.layers
    orig_dec_layers = sam3.transformer.decoder.layers
    orig_dec_num = sam3.transformer.decoder.num_layers
    orig_num_q = sam3.transformer.decoder.num_queries
    orig_q_weight = sam3.transformer.decoder.query_embed.weight.data.clone()
    orig_ref = getattr(sam3.transformer.decoder, "reference_points", None)
    orig_ref_weight = orig_ref.weight.data.clone() if orig_ref is not None else None

    accel_res = {}
    for cfg_name, n_enc, n_dec, n_q in [
        ("full_6E_6D_200Q", 6, 6, 200),
        ("dec_6E_5D_200Q", 6, 5, 200),
        ("dec_6E_4D_200Q", 6, 4, 200),
        ("dec_6E_3D_200Q", 6, 3, 200),
        ("dec_6E_4D_100Q", 6, 4, 100),
        ("dec_6E_3D_100Q", 6, 3, 100),
        ("enc_4E_4D_200Q", 4, 4, 200),
    ]:
        sam3.transformer.encoder.layers = orig_enc_layers[:n_enc]
        sam3.transformer.decoder.layers = orig_dec_layers[:n_dec]
        sam3.transformer.decoder.num_layers = n_dec
        sam3.transformer.decoder.num_queries = n_q
        sam3.transformer.decoder.query_embed.weight = torch.nn.Parameter(orig_q_weight[:n_q], requires_grad=False)
        if orig_ref is not None and orig_ref_weight is not None:
            orig_ref.weight = torch.nn.Parameter(orig_ref_weight[:n_q], requires_grad=False)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            ms_head = time_fn(lambda: sam3.forward_grounding(backbone_out=bout_d, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), warmup=8, iters=30)
            ious_c = []
            for h, w, unions, bb in pre100:
                for c, gtu in unions.items():
                    out = sam3.forward_grounding(backbone_out={**bb, **ctxt[c]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                    mm, _, _ = postprocess_grounding_out(out, h, w, thresh=0.35)
                    ious_c.append(float(compute_iou(mm.any(0).squeeze(0).cpu().numpy().astype(bool), gtu)) if mm.numel() > 0 else 0.0)
        row = {
            "head_ms": round(ms_head, 2),
            "e2e_768_ms": round(ms_vis_768 + ms_head, 2),
            "e2e_1024_ms": round(ms_vis_1024 + ms_head, 2),
            "coco100_mIoU_t35": round(float(np.mean(ious_c)), 2),
        }
        accel_res[cfg_name] = row
        print(f"  [{cfg_name:15s}] {row}")

    # Restore full head & test torch.compile on vision + transformer.encoder
    sam3.transformer.encoder.layers = orig_enc_layers
    sam3.transformer.decoder.layers = orig_dec_layers
    sam3.transformer.decoder.num_layers = orig_dec_num
    sam3.transformer.decoder.num_queries = orig_num_q
    sam3.transformer.decoder.query_embed.weight = torch.nn.Parameter(orig_q_weight, requires_grad=False)
    if orig_ref is not None and orig_ref_weight is not None:
        orig_ref.weight = torch.nn.Parameter(orig_ref_weight, requires_grad=False)

    comp_res = {}
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            c_vis768 = torch.compile(stu_768.forward_grounding_fpn, mode="reduce-overhead")
            c_vis1024 = torch.compile(stu_1024.forward_grounding_fpn, mode="reduce-overhead")
            ms_c768 = time_fn(lambda: c_vis768(dummy_x768), warmup=15, iters=40)
            ms_c1024 = time_fn(lambda: c_vis1024(dummy_x1024), warmup=15, iters=40)
            sam3.transformer.encoder = torch.compile(sam3.transformer.encoder, mode="default")
            ms_chead_6L = time_fn(lambda: sam3.forward_grounding(backbone_out=bout_d, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), warmup=15, iters=40)
            sam3.transformer.decoder.layers = orig_dec_layers[:4]
            sam3.transformer.decoder.num_layers = 4
            ms_chead_4L = time_fn(lambda: sam3.forward_grounding(backbone_out=bout_d, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), warmup=15, iters=40)
        comp_res = {
            "eager_vis_768_ms": round(ms_vis_768, 2),
            "compiled_vis_768_ms": round(ms_c768, 2),
            "eager_vis_1024_ms": round(ms_vis_1024, 2),
            "compiled_vis_1024_ms": round(ms_c1024, 2),
            "compiled_head_6L_ms": round(ms_chead_6L, 2),
            "compiled_head_4L_ms": round(ms_chead_4L, 2),
            "compiled_e2e_768_4L_ms": round(ms_c768 + ms_chead_4L, 2),
            "compiled_e2e_1024_4L_ms": round(ms_c1024 + ms_chead_4L, 2),
        }
        print("  torch.compile:", comp_res)
    except Exception as e:
        comp_res = {"error": str(e)}
        print("  torch.compile error:", e)

    out_p = data_dir / "results" / "bench_text_v2_accel_500.json"
    out_p.write_text(json.dumps({"cal_500": cal_500, "head_accel": accel_res, "torch_compile": comp_res}, indent=2))
    print("Saved results to", out_p)


if __name__ == "__main__":
    main()
