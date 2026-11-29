"""Supplemental Evaluation for Single-Pass Unified v2 (`UnifiedStudentModel`):
1. Exact multi-threshold open-vocab grounding (COCO 500 + Unseen 600 @ tau in {0.50, 0.35, 0.28})
   for both 6E/4D and 6E/6D heads across Teacher_354M, OpenCLIP_ViTB32, OpenCLIP_SVD192_6L, OpenCLIP_SVD192_4L
2. Apples-to-apples NVIDIA L40S latency & throughput benchmark comparing SAM 3 Teacher (1008^2),
   EfficientViT-SAM-L1 (512^2), and Unified v2 (768^2 single-pass + 6E/4D batched presence gating)
3. Exact Stage-1-Only (frozen SAM 1 L1 decoder) interactive ablation on Unified v2 (`step1_ready.pt`)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from bench_batched_multiconcept import bench_head_k_present
from datasets_zip import COCOZipValDataset, LazyZipReader, decode_coco_ann_mask, index_hqseg_zip_splits
from eval_sam3_text_v2 import time_fn
from eval_suite import evaluate_coco_points_and_gtbox, evaluate_hqseg_suite
from metrics import compute_boundary_iou, compute_iou
from models_wrapper import EfficientViTSamWrapper, SAM3TeacherWrapper, ensure_repo_paths
from text_grounding_student import preprocess_squash_512
from train_compact_openclip_text import CompactOpenCLIPTextEncoder
from train_distill_text_encoder import (
    UNSEEN_EVAL_PHRASES,
    OpenCLIPStudentTextEncoder,
    teacher_forward_tokens,
)
from unified_student import UnifiedSquashPredictor, build_unified_student_from_ckpt, reset_leaked_cuda_autocast


def masks_from_out_multi_tau(
    out: dict[str, Any], h: int, w: int, taus: tuple[float, ...]
) -> dict[float, torch.Tensor]:
    pres = out["presence_logit_dec"].float().sigmoid()
    probs = (out["pred_logits"].float().sigmoid() * pres.unsqueeze(1)).squeeze(-1)
    pm = out["pred_masks"]
    res: dict[float, torch.Tensor] = {}
    empty = torch.zeros((0, 1, h, w), dtype=torch.bool, device=pres.device)
    for tau in taus:
        keep = probs > tau
        if keep.any():
            res[tau] = (
                F.interpolate(pm[keep].unsqueeze(1).float(), (h, w), mode="bilinear", align_corners=False).sigmoid() > 0.5
            )
        else:
            res[tau] = empty
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unified_ckpt", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_v3/unified_v3_final.pt")
    parser.add_argument("--stage1_ckpt", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_v3/step1_sam3_int.pt")
    parser.add_argument("--text_ckpt_v2p", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_v2_plus/text/OpenCLIP_SVD192_6L_best.pt")
    parser.add_argument("--img_size", type=int, default=0)
    parser.add_argument("--out_json", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/results/eval_unified_v2_supp.json")
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    cache_dir = "/home/harshila/orcd/pool/tinyml_sam3/checkpoints/openclip_cache"
    os.environ["HF_HOME"] = cache_dir

    data_dir = Path("/home/harshila/orcd/pool/tinyml_sam3")
    repos_dir = "/home/harshila/tinyml_sam3/repos"
    ensure_repo_paths(repos_dir)
    from sam3.model.data_misc import FindStage
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    device = "cuda"
    base_l1 = data_dir / "checkpoints" / "efficientvit_sam_l1.pt"
    orig_l1 = data_dir / "checkpoints" / "efficientvit_sam_l1.pt"
    ckpt_final = Path(args.unified_ckpt)
    ckpt_s1 = Path(args.stage1_ckpt)

    student, meta = build_unified_student_from_ckpt(str(ckpt_final), str(base_l1), repos_dir, "efficientvit-sam-l1", device)
    img_size = int(args.img_size if args.img_size > 0 else meta.get("img_size", 768))
    vision_int_m = sum(p.numel() for p in student.parameters()) / 1e6

    # -------------------------------------------------------------------------
    # 1. Exact Multi-Threshold Open-Vocab Grounding (tau in {0.50, 0.35, 0.28})
    # -------------------------------------------------------------------------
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
    reset_leaked_cuda_autocast()
    teacher_lb = sam3.backbone.language_backbone
    tokenizer = teacher_lb.tokenizer

    text_dir_v2 = data_dir / "checkpoints" / "unified_v2" / "text"
    text_dir_v1 = data_dir / "checkpoints" / "distill_text"
    text_models: list[tuple[str, Any, float]] = [("Teacher_354M", teacher_lb, 353.72)]
    txt_specs = [
        ("OpenCLIP_ViTB32", lambda: OpenCLIPStudentTextEncoder(cache_dir), text_dir_v1 / "OpenCLIP_ViTB32_best.pt"),
        ("OpenCLIP_SVD192_6L", lambda: CompactOpenCLIPTextEncoder(cache_dir, rank=192, layer_indices=(0, 2, 4, 6, 9, 11)), Path(args.text_ckpt_v2p)),
        ("OpenCLIP_SVD192_4L", lambda: CompactOpenCLIPTextEncoder(cache_dir, rank=192, layer_indices=(0, 4, 8, 11)), text_dir_v2 / "OpenCLIP_SVD192_4L_best.pt"),
    ]
    for name, ctor, pth in txt_specs:
        if pth.exists():
            mod = ctor()
            mod.load_state_dict(torch.load(pth, map_location="cpu", weights_only=True))
            mod = mod.to(device).eval()
            for p in mod.parameters():
                p.requires_grad_(False)
            text_models.append((name, mod, round(sum(p.numel() for p in mod.parameters()) / 1e6, 2)))

    ds_dir = data_dir / "datasets"
    coco_val = json.loads((ds_dir / "annotations" / "instances_val2017.json").read_text())
    c2n = {c["id"]: c["name"] for c in coco_val["categories"]}
    all_cats = sorted(c2n.values())
    tok_coco = tokenizer(all_cats, context_length=32)
    tok_unseen = tokenizer(UNSEEN_EVAL_PHRASES, context_length=32)

    ctxt_by_m, utxt_by_m = {}, {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for tname, tmod, _ in text_models:
            ctxt_by_m[tname], utxt_by_m[tname] = {}, {}
            for ci, c in enumerate(all_cats):
                tb = tok_coco[ci : ci + 1].to(device)
                f, pm = teacher_forward_tokens(tmod, tb) if tname == "Teacher_354M" else tmod.forward_tokens(tb)
                ctxt_by_m[tname][c] = {"language_features": f, "language_mask": pm}
            for ui, u in enumerate(UNSEEN_EVAL_PHRASES):
                tb = tok_unseen[ui : ui + 1].to(device)
                f, pm = teacher_forward_tokens(tmod, tb) if tname == "Teacher_354M" else tmod.forward_tokens(tb)
                utxt_by_m[tname][u] = {"language_features": f, "language_mask": pm}

    taus = (0.50, 0.35, 0.28)
    heads = [("4L", 4), ("6L", 6)]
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
    reader = LazyZipReader(str(ds_dir / "val2017.zip"))

    combos = [(tname, hn, tau) for tname, _, _ in text_models for hn, _ in heads for tau in taus]
    c_stats = {k: {"ious": [], "bious": [], "s": [], "m": [], "l": [], "h": 0, "fp": 0, "tp": 0, "tn": 0} for k in combos}
    u_stats = {k: {"ious": [], "h": 0, "fp": 0, "tn": 0} for k in combos}

    print("=== 1. Multi-Tau Open-Vocab Grounding (500 COCO + 600 Unseen, tau in {0.50, 0.35, 0.28}) ===")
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
        xs = preprocess_squash_512(rgb, img_size).unsqueeze(0).to(device)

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
                    ot = sam3.forward_grounding(backbone_out=stt["backbone_out"], find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                    t_masks_unseen[ph] = masks_from_out_multi_tau(ot, h, w, (0.50,))[0.50]

            fpn = student.forward_grounding_fpn(xs)
            pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
            bb = {"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn}

            for hn, n_lay in heads:
                sam3.transformer.decoder.layers = orig_dec_layers[:n_lay]
                sam3.transformer.decoder.num_layers = n_lay

                for c, gtu in unions.items():
                    area = int(gtu.sum())
                    sk = "s" if area < 32 * 32 else ("m" if area < 96 * 96 else "l")
                    for tname, _, _ in text_models:
                        out = sam3.forward_grounding(
                            backbone_out={**bb, **ctxt_by_m[tname][c]},
                            find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None,
                        )
                        mmap = masks_from_out_multi_tau(out, h, w, taus)
                        for tau in taus:
                            mm = mmap[tau]
                            st = c_stats[(tname, hn, tau)]
                            st["tp"] += 1
                            if mm.numel() > 0:
                                st["h"] += 1
                                u = mm.any(0).squeeze(0).cpu().numpy().astype(bool)
                                iou, biou = float(compute_iou(u, gtu)), float(compute_boundary_iou(u, gtu))
                            else:
                                iou, biou = 0.0, 0.0
                            st["ious"].append(iou); st["bious"].append(biou); st[sk].append(iou)

                for c in negs:
                    for tname, _, _ in text_models:
                        out = sam3.forward_grounding(
                            backbone_out={**bb, **ctxt_by_m[tname][c]},
                            find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None,
                        )
                        mmap = masks_from_out_multi_tau(out, h, w, taus)
                        for tau in taus:
                            st = c_stats[(tname, hn, tau)]
                            st["tn"] += 1
                            if mmap[tau].numel() > 0:
                                st["fp"] += 1

                if idx < 150:
                    for ph in phs:
                        mt = t_masks_unseen[ph]
                        for tname, _, _ in text_models:
                            os_ = sam3.forward_grounding(
                                backbone_out={**bb, **utxt_by_m[tname][ph]},
                                find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None,
                            )
                            mmap = masks_from_out_multi_tau(os_, h, w, taus)
                            for tau in taus:
                                ms = mmap[tau]
                                us = u_stats[(tname, hn, tau)]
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

    grounding_multi_tau: dict[str, dict[str, Any]] = {}
    txt_m_map = {tname: tm for tname, _, tm in text_models}
    for tname, hn, tau in combos:
        key = f"UniV2_{hn}_{tname}"
        tkey = f"t{tau:.2f}"
        d = c_stats[(tname, hn, tau)]
        p = d["h"] / max(1, d["h"] + d["fp"])
        r = d["h"] / max(1, d["tp"])
        f1 = 100.0 * 2 * p * r / max(1e-8, p + r)
        u = u_stats[(tname, hn, tau)]
        head_m = 24.53 if hn == "6L" else 21.80
        e2e_m = round(vision_int_m + head_m + txt_m_map[tname], 1)
        row = {
            "text_params_M": txt_m_map[tname],
            "e2e_unified_params_M": e2e_m,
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
        grounding_multi_tau.setdefault(key, {})[tkey] = row
        print(f"  [{key:28s} @ {tkey}] COCO={row['pos_mIoU']} (F1={row['presence_F1']}, negFP={row['neg_fp_rate']}) | Unseen={row['unseen_mIoU']} (FP={row['unseen_fp']})")

    # Verify tau=0.50 parity against eval_unified_v2_all.json
    prev_all = json.loads((data_dir / "results" / "eval_unified_v2_all.json").read_text())["grounding_t50"]
    for k in ("UniV2_6L_OpenCLIP_SVD192_6L", "UniV2_4L_OpenCLIP_SVD192_6L"):
        diff = abs(grounding_multi_tau[k]["t0.50"]["pos_mIoU"] - prev_all[k]["pos_mIoU"])
        assert diff <= 0.05, f"Parity check failed for {k}: {diff}"

    # -------------------------------------------------------------------------
    # 2. Apples-to-Apples L40S Speed Benchmark (SAM 3 vs SAM 1 L1 vs Unified v2)
    # -------------------------------------------------------------------------
    print("=== 2. Benchmarking Apples-to-Apples L40S Latency & Throughput ===")
    dummy_rgb = np.random.randint(0, 255, size=(640, 480, 3), dtype=np.uint8)
    dummy_pil = Image.fromarray(dummy_rgb)
    dummy_box = np.array([100.0, 100.0, 300.0, 300.0], dtype=np.float32)

    # 2A. Unified v2 (FP16 interactive + BF16 grounding + batched head)
    uv2_pred = UnifiedSquashPredictor(student, img_size=img_size, device=device)
    dx_768 = preprocess_squash_512(dummy_rgb, img_size).unsqueeze(0).to(device)
    bx_t = torch.tensor([[100.0, 100.0, 300.0, 300.0]], device=device)
    pt_c = torch.tensor([[[200.0, 200.0]]], device=device)
    pt_l = torch.tensor([[1]], device=device, dtype=torch.int32)

    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ms_uv2_pred_e2e = time_fn(lambda: (uv2_pred.set_image(dummy_rgb, False), uv2_pred.predict_box(dummy_box)), warmup=10, iters=40)
            ms_uv2_int_vis = time_fn(lambda: student.forward_interactive_embed(dx_768), warmup=12, iters=60)
            int0 = student.forward_interactive_embed(dx_768)
            ms_uv2_int_dec = time_fn(lambda: student.forward_prompts_squash(int0, (640, 480), boxes=bx_t, multimask_output=True, out_mask_size=None), warmup=12, iters=60)
            ms_uv2_int_gpu_e2e = time_fn(
                lambda: student.forward_prompts_squash(student.forward_interactive_embed(dx_768), (640, 480), point_coords=pt_c, point_labels=pt_l, multimask_output=True, out_mask_size=None),
                warmup=12, iters=60,
            )
            t_b16_int = time_fn(lambda: student.forward_interactive_embed(dx_768.repeat(16, 1, 1, 1)), warmup=6, iters=25)
            t_b8_both = time_fn(lambda: student.encode_image(dx_768.repeat(8, 1, 1, 1)), warmup=6, iters=25)
            t_b16_both = time_fn(lambda: student.encode_image(dx_768.repeat(16, 1, 1, 1)), warmup=6, iters=25)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            ms_uv2_grd_vis = time_fn(lambda: student.forward_grounding_fpn(dx_768), warmup=12, iters=60)
            t_b8_grd = time_fn(lambda: student.forward_grounding_fpn(dx_768.repeat(8, 1, 1, 1)), warmup=6, iters=25)
            fpn0 = student.forward_grounding_fpn(dx_768)
            pos0 = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn0]
            bb0 = {"vision_features": fpn0[-1], "vision_pos_enc": pos0, "backbone_fpn": fpn0}
            lf_all = torch.cat([utxt_by_m["Teacher_354M"][UNSEEN_EVAL_PHRASES[i % 20]]["language_features"] for i in range(32)], dim=1)
            lm_all = torch.cat([utxt_by_m["Teacher_354M"][UNSEEN_EVAL_PHRASES[i % 20]]["language_mask"] for i in range(32)], dim=0)

            sam3.transformer.decoder.layers = orig_dec_layers
            sam3.transformer.decoder.num_layers = 6
            ms_head_6l_n1 = time_fn(
                lambda: sam3.forward_grounding(backbone_out={**bb0, **ctxt_by_m["Teacher_354M"]["person"]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None),
                warmup=10, iters=40,
            )

            sam3.transformer.decoder.layers = orig_dec_layers[:4]
            sam3.transformer.decoder.num_layers = 4
            ms_head_4l_pres = time_fn(lambda: bench_head_k_present(sam3, FindStage, bb0, lf_all[:, :1], lm_all[:1], k_present=1), warmup=10, iters=40)
            ms_head_4l_abs = time_fn(lambda: bench_head_k_present(sam3, FindStage, bb0, lf_all[:, :1], lm_all[:1], k_present=0), warmup=10, iters=40)

            batched_4l = {}
            for n_con in (1, 4, 8, 16, 32):
                k100 = n_con
                k50 = max(1, n_con // 2) if n_con > 1 else 1
                k25 = max(1, n_con // 4) if n_con > 1 else 0
                ms_100 = time_fn(lambda: bench_head_k_present(sam3, FindStage, bb0, lf_all[:, :n_con], lm_all[:n_con], k_present=k100), warmup=6, iters=25)
                ms_50 = time_fn(lambda: bench_head_k_present(sam3, FindStage, bb0, lf_all[:, :n_con], lm_all[:n_con], k_present=k50), warmup=6, iters=25)
                ms_25 = time_fn(lambda: bench_head_k_present(sam3, FindStage, bb0, lf_all[:, :n_con], lm_all[:n_con], k_present=k25), warmup=6, iters=25)
                batched_4l[str(n_con)] = {
                    "ms_100pct": round(ms_100, 2),
                    "cps_100pct": round(1000.0 * n_con / ms_100, 1),
                    "ms_50pct": round(ms_50, 2),
                    "cps_50pct": round(1000.0 * n_con / ms_50, 1),
                    "ms_25pct": round(ms_25, 2),
                    "cps_25pct": round(1000.0 * n_con / ms_25, 1),
                }

    # 2B. Baseline EfficientViT-SAM-L1 (512^2 FP16)
    l1_wrap = EfficientViTSamWrapper("efficientvit-sam-l1", orig_l1, repos_dir, device)
    t_512 = torch.randn(1, 3, 512, 512, device=device)
    t_512_b16 = torch.randn(16, 3, 512, 512, device=device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        ms_l1_pred_e2e = time_fn(lambda: (l1_wrap.set_image(dummy_rgb), l1_wrap.predict_box(dummy_box)), warmup=10, iters=40)
        ms_l1_vis = time_fn(lambda: l1_wrap.model.image_encoder(t_512), warmup=12, iters=60)
        t_l1_b16 = time_fn(lambda: l1_wrap.model.image_encoder(t_512_b16), warmup=8, iters=30)
    del l1_wrap
    torch.cuda.empty_cache()

    # 2C. Full SAM 3 Teacher with inst_interactivity=True (1008^2 BF16) on L40S
    del sam3
    torch.cuda.empty_cache()
    t_wrap = SAM3TeacherWrapper(str(data_dir / "checkpoints" / "sam3.pt"), repos_dir=repos_dir, device=device, use_bf16=True)
    reset_leaked_cuda_autocast()
    pils_b8 = [dummy_pil for _ in range(8)]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        ms_sam3_int_e2e = time_fn(lambda: (t_wrap.set_image(dummy_rgb), t_wrap.predict_box(dummy_box)), warmup=5, iters=20)
        t_sam3_int_b8 = time_fn(lambda: t_wrap.set_image_batch(pils_b8), warmup=4, iters=12)
        ms_sam3_grd_vis = time_fn(lambda: t_wrap.processor.set_image(dummy_pil), warmup=5, iters=20)
        t_sam3_grd_b8 = time_fn(lambda: t_wrap.processor.set_image_batch(pils_b8), warmup=4, iters=12)
        st_t0 = t_wrap.processor.set_image(dummy_pil)
        txt_p = t_wrap.model.backbone.forward_text(["person"], device=device)
        st_t0["backbone_out"].update(txt_p)
        ms_sam3_grd_head = time_fn(
            lambda: t_wrap.model.forward_grounding(backbone_out=st_t0["backbone_out"], find_input=t_wrap.processor.find_stage, geometric_prompt=t_wrap.model._get_dummy_prompt(), find_target=None),
            warmup=6, iters=25,
        )
        t_fpn0 = st_t0["backbone_out"]["backbone_fpn"]
        t_pos0 = [t_wrap.model.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in t_fpn0]
        t_bb0 = {"vision_features": t_fpn0[-1], "vision_pos_enc": t_pos0, "backbone_fpn": t_fpn0}
        ms_sam3_n32_25 = time_fn(lambda: bench_head_k_present(t_wrap.model, FindStage, t_bb0, lf_all, lm_all, k_present=8), warmup=5, iters=15)
    del t_wrap
    torch.cuda.empty_cache()

    l40s_speed = {
        "gpu_name": torch.cuda.get_device_name(0),
        "sam3_teacher": {
            "interactive_e2e_ms": round(ms_sam3_int_e2e, 2),
            "interactive_vision_b8_img_s": round(8000.0 / t_sam3_int_b8, 1),
            "grounding_vision_n1_ms": round(ms_sam3_grd_vis, 2),
            "grounding_vision_b8_img_s": round(8000.0 / t_sam3_grd_b8, 1),
            "grounding_head_6L_n1_ms": round(ms_sam3_grd_head, 2),
            "grounding_e2e_6L_cached_ms": round(ms_sam3_grd_vis + ms_sam3_grd_head, 2),
            "grounding_n32_25hit_ms": round(ms_sam3_n32_25, 2),
            "batched_concepts_per_sec_32_25hit": round(32000.0 / ms_sam3_n32_25, 1),
        },
        "evit_sam_l1": {
            "predictor_e2e_ms": round(ms_l1_pred_e2e, 2),
            "gpu_vision_ms": round(ms_l1_vis, 2),
            "vision_b16_img_s": round(16000.0 / t_l1_b16, 1),
        },
        "unified_v2": {
            "interactive_predictor_e2e_ms": round(ms_uv2_pred_e2e, 2),
            "interactive_gpu_vision_ms": round(ms_uv2_int_vis, 2),
            "interactive_gpu_decoder_ms": round(ms_uv2_int_dec, 2),
            "interactive_gpu_e2e_ms": round(ms_uv2_int_gpu_e2e, 2),
            "interactive_vision_b16_img_s": round(16000.0 / t_b16_int, 1),
            "joint_both_vision_b8_img_s": round(8000.0 / t_b8_both, 1),
            "joint_both_vision_b16_img_s": round(16000.0 / t_b16_both, 1),
            "grounding_vision_n1_ms": round(ms_uv2_grd_vis, 2),
            "grounding_vision_b8_img_s": round(8000.0 / t_b8_grd, 1),
            "head_6L_n1_ms": round(ms_head_6l_n1, 2),
            "e2e_6L_cached_ms": round(ms_uv2_grd_vis + ms_head_6l_n1, 2),
            "head_4L_present_n1_ms": round(ms_head_4l_pres, 2),
            "e2e_4L_present_ms": round(ms_uv2_grd_vis + ms_head_4l_pres, 2),
            "head_4L_absent_gated_n1_ms": round(ms_head_4l_abs, 2),
            "e2e_4L_absent_ms": round(ms_uv2_grd_vis + ms_head_4l_abs, 2),
            "e2e_4L_mixed50_ms": round(ms_uv2_grd_vis + 0.5 * (ms_head_4l_pres + ms_head_4l_abs), 2),
            "batched_4L_concepts_s": batched_4l,
        },
    }
    print("=== 2. L40S Speed Results ===", json.dumps(l40s_speed, indent=2))

    # -------------------------------------------------------------------------
    # 3. Exact Stage-1-Only (Frozen SAM 3 Decoder) Ablation
    # -------------------------------------------------------------------------
    print("=== 3. Evaluating Stage-1-Only Unified Student w/ Frozen SAM 3 Decoder ===")
    del student
    torch.cuda.empty_cache()
    stu_s1, _ = build_unified_student_from_ckpt(str(ckpt_s1), str(orig_l1), repos_dir, "efficientvit-sam-l1", device)
    s1_pred = UnifiedSquashPredictor(stu_s1, img_size=img_size, device=device)
    coco_ds = COCOZipValDataset(
        val_zip_path=ds_dir / "val2017.zip",
        instances_json_path=ds_dir / "annotations" / "instances_val2017.json",
        vitdet_json_path=ds_dir / "coco_vitdet.json",
        max_images=None,
    )
    s1_coco = evaluate_coco_points_and_gtbox(s1_pred, coco_ds, max_clicks=3, max_images=1000)
    hq_splits = index_hqseg_zip_splits(ds_dir / "DIS5K.zip", ds_dir / "thin_object_detection.zip", None)
    s1_hq = evaluate_hqseg_suite(s1_pred, hq_splits)
    s1_ablation = {"coco_interactive": s1_coco, "hqseg": s1_hq}
    print("Stage-1 Frozen Decoder COCO:", s1_coco)
    print("Stage-1 Frozen Decoder HQSeg:", s1_hq.get("HQSeg_MacroAvg"))

    out = {
        "grounding_multi_tau": grounding_multi_tau,
        "l40s_speed": l40s_speed,
        "stage1_frozen_decoder": s1_ablation,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print("Saved supplemental report to", out_p)


if __name__ == "__main__":
    main()
