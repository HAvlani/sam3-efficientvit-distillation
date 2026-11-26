"""Evaluate already-trained Unified Dual-Neck L1 (768^2 & 1024^2) + Distilled Text Encoders
at SAM 3's default threshold (tau=0.50) under BOTH unmodified 6E/6D and 6E/4D frozen heads.
Saves results to /home/harshila/orcd/pool/tinyml_sam3/results/eval_distilled_text_t50.json.
"""
from __future__ import annotations

import json
import os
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
from eval_sam3_text_v2 import load_v2_frozen_head_student
from train_distill_text_encoder import (
    UNSEEN_EVAL_PHRASES,
    OpenCLIPStudentTextEncoder,
    SVDCompactTextEncoder,
    teacher_forward_tokens,
)


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    cache_dir = "/home/harshila/orcd/pool/tinyml_sam3/checkpoints/openclip_cache"
    os.environ["HF_HOME"] = cache_dir

    data_dir = Path("/home/harshila/orcd/pool/tinyml_sam3")
    repos_dir = "/home/harshila/tinyml_sam3/repos"
    ckpt_dir = data_dir / "checkpoints" / "distill_text"
    ensure_repo_paths(repos_dir)
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    device = "cuda"
    sam3 = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False,
        device=device,
        eval_mode=True,
        enable_segmentation=True,
        enable_inst_interactivity=False,
    ).eval()
    for p in sam3.parameters():
        p.requires_grad_(False)
    proc = Sam3Processor(sam3, device=device, confidence_threshold=0.5)
    teacher_lb = sam3.backbone.language_backbone
    tokenizer = teacher_lb.tokenizer

    coco_val = json.loads((data_dir / "datasets" / "annotations" / "instances_val2017.json").read_text())
    c2n = {c["id"]: c["name"] for c in coco_val["categories"]}
    all_cats = sorted(c2n.values())
    tok_coco = tokenizer(all_cats, context_length=32)
    tok_unseen = tokenizer(UNSEEN_EVAL_PHRASES, context_length=32)

    # Load all 3 saved distilled text encoders
    students: list[tuple[str, torch.nn.Module]] = []
    specs = [
        ("SVD256_4L", lambda: SVDCompactTextEncoder(teacher_lb, rank=256, layer_indices=[0, 7, 15, 23])),
        ("SVD192_2L", lambda: SVDCompactTextEncoder(teacher_lb, rank=192, layer_indices=[0, 23])),
        ("OpenCLIP_ViTB32", lambda: OpenCLIPStudentTextEncoder(cache_dir)),
    ]
    for name, ctor in specs:
        mod = ctor()
        mod.load_state_dict(torch.load(ckpt_dir / f"{name}_best.pt", map_location="cpu", weights_only=True))
        mod = mod.to(device).eval()
        for p in mod.parameters():
            p.requires_grad_(False)
        students.append((name, mod))

    all_text_models: list[tuple[str, Any, float]] = [("Teacher_354M", teacher_lb, 353.72)]
    for name, mod in students:
        all_text_models.append((name, mod, round(sum(p.numel() for p in mod.parameters()) / 1e6, 2)))

    base_l1 = data_dir / "checkpoints" / "dereg_kd_l1" / "dereg_kd_best.pt"
    v_768, _ = load_v2_frozen_head_student(
        data_dir / "checkpoints" / "unified_dualneck_l1" / "step2b_grounding" / "best_frozen_head.pt",
        base_l1, repos_dir, device,
    )
    v_1024, _ = load_v2_frozen_head_student(
        data_dir / "checkpoints" / "unified_dualneck_l1_1024" / "step2b_grounding" / "best_frozen_head.pt",
        base_l1, repos_dir, device,
    )
    vis_list = [("Uni768", v_768, 768), ("Uni1024", v_1024, 1024)]

    # Pre-encode prompts across all 4 text models
    ctxt_by_m: dict[str, dict[str, dict[str, torch.Tensor]]] = {}
    utxt_by_m: dict[str, dict[str, dict[str, torch.Tensor]]] = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for tname, tmod, _ in all_text_models:
            ctxt_by_m[tname] = {}
            utxt_by_m[tname] = {}
            for ci, c in enumerate(all_cats):
                tb = tok_coco[ci : ci + 1].to(device)
                f, pm = teacher_forward_tokens(tmod, tb) if tname == "Teacher_354M" else tmod.forward_tokens(tb)
                ctxt_by_m[tname][c] = {"language_features": f, "language_mask": pm}
            for ui, u in enumerate(UNSEEN_EVAL_PHRASES):
                tb = tok_unseen[ui : ui + 1].to(device)
                f, pm = teacher_forward_tokens(tmod, tb) if tname == "Teacher_354M" else tmod.forward_tokens(tb)
                utxt_by_m[tname][u] = {"language_features": f, "language_mask": pm}

    orig_dec_layers = sam3.transformer.decoder.layers
    im2info = {im["id"]: im for im in coco_val["images"]}
    im2anns: dict[int, list[dict[str, Any]]] = {}
    for a in coco_val["annotations"]:
        if not a.get("iscrowd", 0):
            im2anns.setdefault(a["image_id"], []).append(a)
    vids = sorted(im2anns.keys())
    rng_e = random.Random(42)
    rng_e.shuffle(vids)
    eval_ids = vids[:500]
    reader = LazyZipReader(str(data_dir / "datasets" / "val2017.zip"))

    heads = [("6L", 6), ("4L", 4)]
    combos = [(vn, tname, hn) for vn, _, _ in vis_list for tname, _, _ in all_text_models for hn, _ in heads]
    c_stats = {k: {"ious": [], "bious": [], "s": [], "m": [], "l": [], "h": 0, "fp": 0, "tp": 0, "tn": 0} for k in combos}
    u_stats = {k: {"ious": [], "h": 0, "fp": 0, "tn": 0} for k in combos}

    th = 0.50
    for idx, img_id in enumerate(eval_ids):
        rgb = reader.read_rgb(f"val2017/{im2info[img_id]['file_name']}")
        h, w = rgb.shape[:2]
        unions = {}
        for a in im2anns[img_id]:
            c = c2n[a["category_id"]]
            m = decode_coco_ann_mask(a, h, w)
            if m is not None:
                unions[c] = m if c not in unions else (unions[c] | m)
        negs = rng_e.sample([c for c in all_cats if c not in unions], k=2)

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            t_masks_unseen = {}
            phs = []
            if idx < 150:
                sam3.transformer.decoder.layers = orig_dec_layers
                sam3.transformer.decoder.num_layers = 6
                stt = proc.set_image(Image.fromarray(rgb))
                phs = rng_e.sample(UNSEEN_EVAL_PHRASES, k=4)
                for ph in phs:
                    stt["backbone_out"].update(utxt_by_m["Teacher_354M"][ph])
                    mt, _, _ = postprocess_grounding_out(
                        sam3.forward_grounding(
                            backbone_out=stt["backbone_out"],
                            find_input=proc.find_stage,
                            geometric_prompt=sam3._get_dummy_prompt(),
                            find_target=None,
                        ),
                        h, w, thresh=0.5,
                    )
                    t_masks_unseen[ph] = mt

            bouts = {}
            for vn, vm, vsz in vis_list:
                fpn = vm.forward_grounding_fpn(preprocess_squash_512(rgb, vsz).unsqueeze(0).to(device))
                pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
                bouts[vn] = {"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn}

            for hn, n_lay in heads:
                sam3.transformer.decoder.layers = orig_dec_layers[:n_lay]
                sam3.transformer.decoder.num_layers = n_lay

                for c, gtu in unions.items():
                    area = int(gtu.sum())
                    sk = "s" if area < 32 * 32 else ("m" if area < 96 * 96 else "l")
                    for vn, _, _ in vis_list:
                        bb = bouts[vn]
                        for tname, _, _ in all_text_models:
                            out = sam3.forward_grounding(
                                backbone_out={**bb, **ctxt_by_m[tname][c]},
                                find_input=proc.find_stage,
                                geometric_prompt=sam3._get_dummy_prompt(),
                                find_target=None,
                            )
                            mm, _, _ = postprocess_grounding_out(out, h, w, thresh=th)
                            st = c_stats[(vn, tname, hn)]
                            st["tp"] += 1
                            if mm.numel() > 0:
                                st["h"] += 1
                                u = mm.any(0).squeeze(0).cpu().numpy().astype(bool)
                                iou, biou = float(compute_iou(u, gtu)), float(compute_boundary_iou(u, gtu))
                            else:
                                iou, biou = 0.0, 0.0
                            st["ious"].append(iou); st["bious"].append(biou); st[sk].append(iou)

                for c in negs:
                    for vn, _, _ in vis_list:
                        bb = bouts[vn]
                        for tname, _, _ in all_text_models:
                            out = sam3.forward_grounding(
                                backbone_out={**bb, **ctxt_by_m[tname][c]},
                                find_input=proc.find_stage,
                                geometric_prompt=sam3._get_dummy_prompt(),
                                find_target=None,
                            )
                            mm, _, _ = postprocess_grounding_out(out, h, w, thresh=th)
                            st = c_stats[(vn, tname, hn)]
                            st["tn"] += 1
                            if mm.numel() > 0:
                                st["fp"] += 1

                if idx < 150:
                    for ph in phs:
                        mt = t_masks_unseen[ph]
                        for vn, _, _ in vis_list:
                            bb = bouts[vn]
                            for tname, _, _ in all_text_models:
                                os_ = sam3.forward_grounding(
                                    backbone_out={**bb, **utxt_by_m[tname][ph]},
                                    find_input=proc.find_stage,
                                    geometric_prompt=sam3._get_dummy_prompt(),
                                    find_target=None,
                                )
                                ms, _, _ = postprocess_grounding_out(os_, h, w, thresh=th)
                                us = u_stats[(vn, tname, hn)]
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

        if (idx + 1) % 100 == 0:
            print(f"[Progress] {idx + 1}/500 images complete...")

    results: dict[str, Any] = {}
    txt_m_map = {tname: tm for tname, _, tm in all_text_models}
    for vn, tname, hn in combos:
        key = f"{vn}_{hn}_{tname}"
        d = c_stats[(vn, tname, hn)]
        p = d["h"] / max(1, d["h"] + d["fp"])
        r = d["h"] / max(1, d["tp"])
        f1 = 100.0 * 2 * p * r / max(1e-8, p + r)
        u = u_stats[(vn, tname, hn)]
        head_m = 24.5 if hn == "6L" else 21.8
        tot_unified_m = round(54.91 + head_m + txt_m_map[tname], 1)
        row = {
            "text_params_M": txt_m_map[tname],
            "e2e_unified_params_M": tot_unified_m,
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
        results[key] = row
        print(f"  [{key:28s} t=0.50] COCO={row['pos_mIoU']} (negFP={row['neg_fp_rate']}) | Unseen={row['unseen_mIoU']} (FP={row['unseen_fp']}) | E2E={tot_unified_m}M")

    out_p = data_dir / "results" / "eval_distilled_text_t50.json"
    out_p.write_text(json.dumps({"threshold": 0.50, "eval_500": results}, indent=2))
    print("Saved default-threshold evaluation to", out_p)


if __name__ == "__main__":
    main()
