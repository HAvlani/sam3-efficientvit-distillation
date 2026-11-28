"""Fast 90-second diagnostic on L40S:
1. Measure Exact EfficientViT-L0 and L1 latency at 512, 576, 768, and 1024 resolution.
2. Measure per-level sensitivity of SAM 3's FROZEN grounding head (fpn[0], fpn[1], fpn[2])
   to Gaussian perturbations at LN-MSE = {0.10, 0.20, 0.35, 0.50} to see what alignment level
   unlocks SAM 3's 100% frozen grounding head (zero open-vocab overfitting!).
3. Diagnose WHY Frozen-L0 got 14.5% on unseen phrases (recall vs conditional mIoU!).
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from datasets_zip import LazyZipReader, decode_coco_ann_mask
from metrics import compute_iou
from models_wrapper import EfficientViTSamWrapper, ensure_repo_paths
from text_grounding_student import EfficientViTGroundingNeck, preprocess_squash_512
from eval_sam3_text import load_realigned_student, postprocess_grounding_out
from train_text_step2_realign import forward_grounding_with_head


def time_fn(fn, warmup=8, iters=30):
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - t0) / iters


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
        enable_segmentation=True, enable_inst_interactivity=True,
    ).eval()
    proc = Sam3Processor(sam3, device=device, confidence_threshold=0.5)

    # 1. Benchmark EfficientViT-L0 & L1 across resolutions
    print("=== 1. EfficientViT Resolution Latency Benchmark (L40S, bf16) ===")
    for tag, ckpt in [
        ("efficientvit-sam-l0", data_dir / "checkpoints" / "dereg_kd_l0" / "dereg_kd_best.pt"),
        ("efficientvit-sam-l1", data_dir / "checkpoints" / "dereg_kd_l1" / "dereg_kd_best.pt"),
    ]:
        w = EfficientViTSamWrapper(tag, ckpt, repos_dir, device)
        w.model.float().eval()
        neck = EfficientViTGroundingNeck().to(device).eval()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for res in (512, 576, 768, 1024):
                x = torch.randn(1, 3, res, res, device=device)
                ms_bb = time_fn(lambda: w.model.image_encoder.backbone(x))
                ms_full = time_fn(lambda: neck(w.model.image_encoder.backbone(x)))
                bb = w.model.image_encoder.backbone(x)
                s4_shape = tuple(bb["stage4"].shape[-2:])
                s2_shape = tuple(bb["stage2"].shape[-2:])
                print(f"  {tag} @ {res}x{res}: bb={ms_bb:.2f}ms, bb+fpn={ms_full:.2f}ms | stage2={s2_shape}, stage4={s4_shape}")
        del w, neck

    # 2. Frozen Grounding Head Perturbation Sensitivity (on 40 COCO Val images)
    print("\n=== 2. SAM 3 Frozen Grounding Head Sensitivity to Feature Noise (40 COCO Val imgs) ===")
    coco_val = json.loads((data_dir / "datasets" / "annotations" / "instances_val2017.json").read_text())
    cat_id_to_name = {c["id"]: c["name"] for c in coco_val["categories"]}
    img_id_to_info = {im["id"]: im for im in coco_val["images"]}
    img_id_to_anns = {}
    for ann in coco_val["annotations"]:
        if not ann.get("iscrowd", 0):
            img_id_to_anns.setdefault(ann["image_id"], []).append(ann)
    val_ids = sorted(img_id_to_anns.keys())
    random.Random(42).shuffle(val_ids)
    eval_ids = val_ids[:40]
    val_reader = LazyZipReader(str(data_dir / "datasets" / "val2017.zip"))

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        txt_cache = {n: sam3.backbone.forward_text([n], device=device) for n in sorted(cat_id_to_name.values())}

    # Pre-encode 40 images with SAM 3
    cached = []
    for img_id in eval_ids:
        rgb = val_reader.read_rgb(f"val2017/{img_id_to_info[img_id]['file_name']}")
        h, w = rgb.shape[:2]
        unions = {}
        for ann in img_id_to_anns[img_id]:
            c = cat_id_to_name[ann["category_id"]]
            m = decode_coco_ann_mask(ann, h, w)
            if m is not None:
                unions[c] = m if c not in unions else (unions[c] | m)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            st = proc.set_image(Image.fromarray(rgb))
        cached.append((rgb, h, w, unions, [f.clone() for f in st["backbone_out"]["backbone_fpn"]], st["backbone_out"]["vision_pos_enc"]))

    # Measure mIoU when corrupting all 3 FPN levels by Gaussian noise with relative std alpha (LN-MSE ~ 2*(1 - 1/sqrt(1+alpha^2)))
    for name, alphas in [
        ("Clean SAM3 (LN-MSE=0.00)", (0.0, 0.0, 0.0)),
        ("Zero fpn[0] only (288)", ("zero", 0.0, 0.0)),
        ("Zero fpn[1] only (144)", (0.0, "zero", 0.0)),
        ("All noisy alpha=0.35 (LN-MSE~0.11)", (0.35, 0.35, 0.35)),
        ("All noisy alpha=0.50 (LN-MSE~0.21)", (0.50, 0.50, 0.50)),
        ("All noisy alpha=0.70 (LN-MSE~0.36)", (0.70, 0.70, 0.70)),
        ("All noisy alpha=1.00 (LN-MSE~0.59)", (1.00, 1.00, 1.00)),
    ]:
        ious, hits = [], 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for _, h, w, unions, fpn, pos_enc in cached:
                fpn_c = []
                for lvl, a in enumerate(alphas):
                    f = fpn[lvl]
                    if a == "zero":
                        fpn_c.append(torch.zeros_like(f))
                    elif a > 0:
                        noise = torch.randn_like(f) * (f.float().std() * a)
                        fpn_c.append((f.float() + noise).to(f.dtype))
                    else:
                        fpn_c.append(f)
                for c, gt_u in unions.items():
                    bout = {"vision_features": fpn_c[-1], "vision_pos_enc": pos_enc, "backbone_fpn": fpn_c, **txt_cache[c]}
                    out = sam3.forward_grounding(backbone_out=bout, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                    m, _, _ = postprocess_grounding_out(out, h, w)
                    if m.numel() > 0:
                        hits += 1
                        ious.append(float(compute_iou(m.any(dim=0).squeeze(0).cpu().numpy().astype(bool), gt_u)))
                    else:
                        ious.append(0.0)
        print(f"  {name:38s}: mIoU={np.mean(ious):.2f}% | recall={100*hits/len(ious):.1f}%")

    # 3. Diagnose Frozen-L0 on Unseen Open-Vocab Phrases: Recall vs Conditional mIoU!
    print("\n=== 3. Unseen Open-Vocab Failure Breakdown for Frozen-L0 ===")
    stu_frz, tr_frz, sh_frz = load_realigned_student(
        data_dir / "checkpoints" / "text_step2_frozen_l0_ep4" / "best.pt",
        data_dir / "checkpoints" / "dereg_kd_l0" / "dereg_kd_best.pt",
        sam3, repos_dir, device,
    )
    unseen_phrases = [
        "baseball helmet", "red double decker bus", "person wearing glasses", "wooden furniture",
        "front wheel", "white shirt", "green grass", "traffic sign", "brick wall", "animal head",
        "metallic pole", "blue sky", "building facade", "tree branch", "car headlight", "footwear",
        "baseball cap", "wooden bench", "eyeglasses", "striped animal",
    ]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        utxt = {ph: sam3.backbone.forward_text([ph], device=device) for ph in unseen_phrases}
        t_pos, s_hit, cond_ious, pres_vals, qmax_vals = 0, 0, [], [], []
        for rgb, h, w, _, fpn, pos_enc in cached:
            xs = preprocess_squash_512(rgb, 512).unsqueeze(0).to(device)
            fpn_f = stu_frz.forward_grounding_fpn(xs)
            pos_f = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn_f]
            bout_f = {"vision_features": fpn_f[-1], "vision_pos_enc": pos_f, "backbone_fpn": fpn_f}
            for ph in unseen_phrases[:10]:
                td = utxt[ph]
                out_t = sam3.forward_grounding(backbone_out={"vision_features": fpn[-1], "vision_pos_enc": pos_enc, "backbone_fpn": fpn, **td}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                m_t, _, _ = postprocess_grounding_out(out_t, h, w)
                if m_t.numel() == 0:
                    continue
                t_pos += 1
                u_t = m_t.any(dim=0).squeeze(0).cpu().numpy().astype(bool)
                out_s = forward_grounding_with_head(sam3, tr_frz, sh_frz, {**bout_f, **td}, proc.find_stage, sam3._get_dummy_prompt())
                pres_vals.append(float(out_s["presence_logit_dec"].float().sigmoid().item()))
                qmax_vals.append(float(out_s["pred_logits"].float().sigmoid().max().item()))
                m_s, _, _ = postprocess_grounding_out(out_s, h, w)
                if m_s.numel() > 0:
                    s_hit += 1
                    u_s = m_s.any(dim=0).squeeze(0).cpu().numpy().astype(bool)
                    cond_ious.append(float(compute_iou(u_s, u_t)))
        print(f"  Teacher-pos unseen prompts={t_pos} | Student recall={100*s_hit/max(1,t_pos):.1f}% | Cond mIoU (when detected)={np.mean(cond_ious) if cond_ious else 0:.2f}% | Overall={np.sum(cond_ious)/max(1,t_pos):.2f}%")
        print(f"  Mean student presence on unseen pos={np.mean(pres_vals):.3f} | Mean qmax={np.mean(qmax_vals):.3f}")


if __name__ == "__main__":
    main()
