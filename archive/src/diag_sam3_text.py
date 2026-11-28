"""Phase A Diagnostic: Profile SAM 3 text-prompted concept segmentation & test zero-shot encoder swap."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from datasets_zip import LazyZipReader, decode_coco_ann_mask
from metrics import compute_iou
from models_wrapper import (
    EfficientViTSamWrapper,
    channel_layer_norm_2d,
    ensure_repo_paths,
    preprocess_for_efficientvit_sam,
)


def count_params_m(mod: torch.nn.Module | None) -> float:
    if mod is None:
        return 0.0
    return sum(p.numel() for p in mod.parameters()) / 1e6


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3")
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--num_val_images", type=int, default=150)
    parser.add_argument("--out_json", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/results/diag_sam3_text.json")
    args = parser.parse_args()

    ensure_repo_paths(args.repos_dir)
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    data_dir = Path(args.data_dir)
    device = "cuda"

    print("=== 1. Loading SAM 3 Image Model ===")
    sam3 = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False,
        device=device,
        eval_mode=True,
        enable_segmentation=True,
        enable_inst_interactivity=True,
    )
    sam3.eval()
    for p in sam3.parameters():
        p.requires_grad_(False)
    proc = Sam3Processor(sam3, device=device, confidence_threshold=0.5)

    # Exact parameter breakdown
    param_breakdown = {
        "total_M": round(count_params_m(sam3), 2),
        "vision_trunk_M": round(count_params_m(sam3.backbone.vision_backbone.trunk), 2),
        "vision_grounding_neck_M": round(count_params_m(sam3.backbone.vision_backbone.convs), 2),
        "vision_sam2_neck_M": round(count_params_m(sam3.backbone.vision_backbone.sam2_convs), 2),
        "language_backbone_M": round(count_params_m(sam3.backbone.language_backbone), 2),
        "transformer_encoder_M": round(count_params_m(sam3.transformer.encoder), 2),
        "transformer_decoder_M": round(count_params_m(sam3.transformer.decoder), 2),
        "geometry_encoder_M": round(count_params_m(sam3.geometry_encoder), 2),
        "dot_prod_scoring_M": round(count_params_m(sam3.dot_prod_scoring), 2),
        "segmentation_head_M": round(count_params_m(sam3.segmentation_head), 2),
        "inst_interactive_M": round(count_params_m(sam3.inst_interactive_predictor.model), 2),
    }
    print("Parameter breakdown (M):", json.dumps(param_breakdown, indent=2))

    # Load L0 students (ensure fp32 master weights for clean fp16/bf16 autocast)
    print("=== 2. Loading EfficientViT-SAM-L0 Checkpoints ===")
    l0_sam1 = EfficientViTSamWrapper("efficientvit-sam-l0", data_dir / "checkpoints" / "efficientvit_sam_l0.pt", args.repos_dir, device)
    l0_step1 = EfficientViTSamWrapper("efficientvit-sam-l0", data_dir / "checkpoints" / "feat_kd_l0" / "feat_kd_best.pt", args.repos_dir, device)
    l0_ours = EfficientViTSamWrapper("efficientvit-sam-l0", data_dir / "checkpoints" / "dereg_kd_l0" / "dereg_kd_best.pt", args.repos_dir, device)
    for w_m in (l0_sam1, l0_step1, l0_ours):
        w_m.model.float()

    # Inspect EfficientViT backbone intermediate stage shapes
    dummy_t = torch.randn(1, 3, 512, 512, device=device)
    with torch.inference_mode():
        evit_feats = l0_ours.model.image_encoder.backbone(dummy_t)
        evit_neck = l0_ours.model.image_encoder.neck(evit_feats)
    evit_shapes = {k: list(v.shape) for k, v in evit_feats.items() if isinstance(v, torch.Tensor)}
    if isinstance(evit_neck, dict):
        for k, v in evit_neck.items():
            if isinstance(v, torch.Tensor):
                evit_shapes[f"neck_{k}"] = list(v.shape)
    else:
        evit_shapes["neck_out"] = list(evit_neck.shape)
    print("EfficientViT-L0 shapes:", evit_shapes)

    # Inspect SAM 3 backbone_out shapes & latency breakdown
    dummy_rgb = np.random.randint(0, 255, size=(512, 512, 3), dtype=np.uint8)
    dummy_pil = Image.fromarray(dummy_rgb)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        st = proc.set_image(dummy_pil)
        b_out = st["backbone_out"]
        sam3_fpn_shapes = [list(x.shape) for x in b_out["backbone_fpn"]]
        sam3_pos_shapes = [list(x.shape) for x in b_out["vision_pos_enc"]]
        sam2_fpn_shapes = [list(x.shape) for x in b_out["sam2_backbone_out"]["backbone_fpn"]]
        txt_out = sam3.backbone.forward_text(["person"], device=device)
        txt_shapes = {k: list(v.shape) for k, v in txt_out.items() if isinstance(v, torch.Tensor)}
    print("SAM 3 grounding FPN shapes:", sam3_fpn_shapes)
    print("SAM 3 grounding pos shapes:", sam3_pos_shapes)
    print("SAM 3 sam2 FPN shapes:", sam2_fpn_shapes)
    print("SAM 3 text out shapes:", txt_shapes)

    # Exact GPU latency breakdown (BF16 for SAM 3, FP16 for L0)
    def time_fn(fn, warmup=10, iters=40):
        torch.cuda.synchronize()
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return 1000.0 * (time.perf_counter() - t0) / iters

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        ms_sam3_img = time_fn(lambda: proc.set_image(dummy_pil))
        st_bench = proc.set_image(dummy_pil)
        ms_sam3_txt = time_fn(lambda: sam3.backbone.forward_text(["yellow umbrella"], device=device))
        txt_cached = sam3.backbone.forward_text(["yellow umbrella"], device=device)
        st_bench["backbone_out"].update(txt_cached)
        st_bench["geometric_prompt"] = sam3._get_dummy_prompt()
        ms_sam3_ground = time_fn(lambda: proc._forward_grounding(st_bench))

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        ms_l0_enc = time_fn(lambda: l0_ours.model.image_encoder(dummy_t))

        # Also test if SAM 3 grounding head natively accepts 64x64 / 128x128 / 256x256 FPN!
        fpn_64 = [
            F.interpolate(st_bench["backbone_out"]["backbone_fpn"][0], size=(256, 256), mode="bilinear", align_corners=False),
            F.interpolate(st_bench["backbone_out"]["backbone_fpn"][1], size=(128, 128), mode="bilinear", align_corners=False),
            F.interpolate(st_bench["backbone_out"]["backbone_fpn"][2], size=(64, 64), mode="bilinear", align_corners=False),
        ]
        pos_64 = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn_64]
        st_64 = {
            "original_height": 512,
            "original_width": 512,
            "backbone_out": {
                "vision_features": fpn_64[-1],
                "vision_pos_enc": pos_64,
                "backbone_fpn": fpn_64,
                **txt_cached,
            },
            "geometric_prompt": sam3._get_dummy_prompt(),
        }
        try:
            ms_sam3_ground_64 = time_fn(lambda: proc._forward_grounding(st_64))
        except Exception as e:
            print(f"[64x64 grounding test failed]: {e}")
            ms_sam3_ground_64 = -1.0

    latency_ms = {
        "gpu_name": torch.cuda.get_device_name(0),
        "sam3_vision_backbone_ms": round(ms_sam3_img, 2),
        "sam3_text_encoder_ms": round(ms_sam3_txt, 2),
        "sam3_grounding_head_72_ms": round(ms_sam3_ground, 2),
        "sam3_grounding_head_64_ms": round(ms_sam3_ground_64, 2),
        "sam3_total_1prompt_ms": round(ms_sam3_img + ms_sam3_txt + ms_sam3_ground, 2),
        "sam3_total_cached_txt_ms": round(ms_sam3_img + ms_sam3_ground, 2),
        "l0_image_encoder_ms": round(ms_l0_enc, 2),
        "projected_l0_plus_sam3_ground_72_cached_txt_ms": round(ms_l0_enc + ms_sam3_ground, 2),
        "projected_l0_plus_sam3_ground_64_cached_txt_ms": round(ms_l0_enc + ms_sam3_ground_64, 2) if ms_sam3_ground_64 > 0 else -1.0,
    }
    print("Latency breakdown (ms):", json.dumps(latency_ms, indent=2))

    # 3. Feature alignment distance & Zero-Shot Text Prompt Eval on COCO 2017 val
    print(f"=== 3. Running Feature Distance & Text-Prompt Eval on {args.num_val_images} COCO Val Images ===")
    coco_json = json.loads((data_dir / "datasets" / "annotations" / "instances_val2017.json").read_text())
    cat_id_to_name = {c["id"]: c["name"] for c in coco_json["categories"]}
    all_cat_names = sorted(cat_id_to_name.values())
    img_id_to_info = {im["id"]: im for im in coco_json["images"]}
    img_id_to_anns: dict[int, list[dict[str, Any]]] = {}
    for ann in coco_json["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        img_id_to_anns.setdefault(ann["image_id"], []).append(ann)

    val_ids = sorted(img_id_to_anns.keys())
    rng = random.Random(42)
    rng.shuffle(val_ids)
    eval_ids = val_ids[: args.num_val_images]

    zip_reader = LazyZipReader(str(data_dir / "datasets" / "val2017.zip"))

    # Pre-cache SAM 3 text embeddings for all 80 COCO categories
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        cat_text_cache = {name: sam3.backbone.forward_text([name], device=device) for name in all_cat_names}

    dist_sam2_vs_grd = []
    dist_l0sam1_vs_grd = []
    dist_l0step1_vs_grd = []
    dist_l0ours_vs_grd = []
    raw_sam2_vs_grd = []
    fpn_stds = {0: [], 1: [], 2: []}

    # Metrics: union semantic mask IoU per (image, present category), presence F1, negative FP rate
    sam3_pos_ious, swap_pos_ious = [], []
    sam3_pos_hit, swap_pos_hit = 0, 0
    sam3_neg_fp, swap_neg_fp = 0, 0
    total_pos, total_neg = 0, 0

    for i_idx, img_id in enumerate(eval_ids):
        info = img_id_to_info[img_id]
        rgb = zip_reader.read_rgb(f"val2017/{info['file_name']}")
        h, w = rgb.shape[:2]
        pil_im = Image.fromarray(rgb)

        prep = preprocess_for_efficientvit_sam(rgb, target_img_size=512)
        fh, fw = prep["feat_hw_64"]
        x_t = prep["tensor"].unsqueeze(0).to(device)

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            st = proc.set_image(pil_im)
            b_out = st["backbone_out"]
            grd_fpn = b_out["backbone_fpn"]  # list of 3 tensors: 288, 144, 72
            sam2_top = b_out["sam2_backbone_out"]["backbone_fpn"][2].float()  # (1, 256, 72, 72)
            grd_top = grd_fpn[2].float()  # (1, 256, 72, 72)

            for lvl in range(3):
                fpn_stds[lvl].append(float(grd_fpn[lvl].float().std().item()))

            grd_64 = F.interpolate(grd_top, size=(64, 64), mode="bilinear", align_corners=False)
            sam2_64 = F.interpolate(sam2_top, size=(64, 64), mode="bilinear", align_corners=False)

            dist_sam2_vs_grd.append(float(F.mse_loss(channel_layer_norm_2d(sam2_64), channel_layer_norm_2d(grd_64)).item()))
            raw_sam2_vs_grd.append(float(F.mse_loss(sam2_64, grd_64).item()))

            for wrapper, acc_list in [(l0_sam1, dist_l0sam1_vs_grd), (l0_step1, dist_l0step1_vs_grd), (l0_ours, dist_l0ours_vs_grd)]:
                z_s = wrapper.model.image_encoder(x_t).float()
                z_unpad = z_s[:, :, :fh, :fw]
                z_64 = F.interpolate(z_unpad, size=(64, 64), mode="bilinear", align_corners=False)
                acc_list.append(float(F.mse_loss(channel_layer_norm_2d(z_64), channel_layer_norm_2d(grd_64)).item()))

            # Zero-shot naive swap: build fake FPN from Ours (L0) resized to SAM 3's 3 FPN levels
            z_ours = l0_ours.model.image_encoder(x_t).float()[:, :, :fh, :fw]
            swap_fpn = [
                F.interpolate(z_ours, size=grd_fpn[lvl].shape[-2:], mode="bilinear", align_corners=False).to(grd_fpn[lvl].dtype)
                for lvl in range(3)
            ]
            swap_pos = [
                sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in swap_fpn
            ]
            swap_state = {
                "original_height": h,
                "original_width": w,
                "backbone_out": {
                    "vision_features": swap_fpn[-1],
                    "vision_pos_enc": swap_pos,
                    "backbone_fpn": swap_fpn,
                },
                "geometric_prompt": sam3._get_dummy_prompt(),
            }

            # Group GT masks by category name
            anns = img_id_to_anns[img_id]
            cat_to_union: dict[str, np.ndarray] = {}
            for ann in anns:
                cname = cat_id_to_name[ann["category_id"]]
                m = decode_coco_ann_mask(ann, h, w)
                if m is None:
                    continue
                if cname not in cat_to_union:
                    cat_to_union[cname] = m.copy()
                else:
                    cat_to_union[cname] |= m

            present_cats = sorted(cat_to_union.keys())
            absent_cats = [c for c in all_cat_names if c not in cat_to_union]
            neg_cats = rng.sample(absent_cats, k=min(2, len(absent_cats)))

            for cname in present_cats:
                gt_union = cat_to_union[cname]
                total_pos += 1
                # SAM 3 teacher
                st["backbone_out"].update(cat_text_cache[cname])
                st["geometric_prompt"] = sam3._get_dummy_prompt()
                out_t = proc._forward_grounding(st)
                if out_t["masks"].numel() > 0:
                    pred_u = (out_t["masks"].any(dim=0).squeeze(0).cpu().numpy()).astype(bool)
                    sam3_pos_hit += 1
                    sam3_pos_ious.append(float(compute_iou(pred_u, gt_union)))
                else:
                    sam3_pos_ious.append(0.0)

                # Zero-shot naive swap
                swap_state["backbone_out"].update(cat_text_cache[cname])
                swap_state["geometric_prompt"] = sam3._get_dummy_prompt()
                out_s = proc._forward_grounding(swap_state)
                if out_s["masks"].numel() > 0:
                    pred_s = (out_s["masks"].any(dim=0).squeeze(0).cpu().numpy()).astype(bool)
                    swap_pos_hit += 1
                    swap_pos_ious.append(float(compute_iou(pred_s, gt_union)))
                else:
                    swap_pos_ious.append(0.0)

            for cname in neg_cats:
                total_neg += 1
                st["backbone_out"].update(cat_text_cache[cname])
                st["geometric_prompt"] = sam3._get_dummy_prompt()
                out_t = proc._forward_grounding(st)
                if out_t["masks"].numel() > 0:
                    sam3_neg_fp += 1

                swap_state["backbone_out"].update(cat_text_cache[cname])
                swap_state["geometric_prompt"] = sam3._get_dummy_prompt()
                out_s = proc._forward_grounding(swap_state)
                if out_s["masks"].numel() > 0:
                    swap_neg_fp += 1

        if (i_idx + 1) % 30 == 0:
            print(f"  [{i_idx+1}/{len(eval_ids)}] SAM3 pos mIoU={100*np.mean(sam3_pos_ious):.1f}%, Swap pos mIoU={100*np.mean(swap_pos_ious):.1f}%")

    summary = {
        "param_breakdown": param_breakdown,
        "evit_shapes": evit_shapes,
        "sam3_fpn_shapes": sam3_fpn_shapes,
        "sam3_text_shapes": txt_shapes,
        "latency_ms": latency_ms,
        "feature_alignment": {
            "ln_mse_sam2neck_vs_groundneck": round(float(np.mean(dist_sam2_vs_grd)), 4),
            "raw_mse_sam2neck_vs_groundneck": round(float(np.mean(raw_sam2_vs_grd)), 4),
            "ln_mse_l0_sam1_vs_groundneck": round(float(np.mean(dist_l0sam1_vs_grd)), 4),
            "ln_mse_l0_step1_vs_groundneck": round(float(np.mean(dist_l0step1_vs_grd)), 4),
            "ln_mse_l0_ours_vs_groundneck": round(float(np.mean(dist_l0ours_vs_grd)), 4),
            "sam3_ground_fpn_stds": {str(k): round(float(np.mean(v)), 4) for k, v in fpn_stds.items()},
        },
        "coco_text_eval_150imgs": {
            "num_images": len(eval_ids),
            "total_pos_prompts": total_pos,
            "total_neg_prompts": total_neg,
            "sam3_teacher_pos_mIoU": round(100.0 * float(np.mean(sam3_pos_ious)), 2),
            "sam3_teacher_pos_recall": round(100.0 * sam3_pos_hit / max(1, total_pos), 2),
            "sam3_teacher_neg_fp_rate": round(100.0 * sam3_neg_fp / max(1, total_neg), 2),
            "zeroshot_swap_pos_mIoU": round(100.0 * float(np.mean(swap_pos_ious)), 2),
            "zeroshot_swap_pos_recall": round(100.0 * swap_pos_hit / max(1, total_pos), 2),
            "zeroshot_swap_neg_fp_rate": round(100.0 * swap_neg_fp / max(1, total_neg), 2),
        },
    }
    print("\n=== DIAGNOSTIC SUMMARY ===")
    print(json.dumps(summary, indent=2))
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
