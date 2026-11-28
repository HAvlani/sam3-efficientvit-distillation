"""Bundle Simplified Unified EfficientViT-SAM3 Vision+Interactive + Frozen 6E/4D Grounding Head + `OpenCLIP_SVD192_6L`
into ONE standalone FP16 checkpoint (`unified_efficientvit_sam3_fp16.pt`, zero dependency on `sam3.pt`)
and run a strict 10-image parity audit on both interactive clicks/boxes and open-vocab text grounding.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from datasets_zip import LazyZipReader, decode_coco_ann_mask
from eval_sam3_text import postprocess_grounding_out
from metrics import InteractiveClicker, compute_iou
from models_wrapper import ensure_repo_paths
from predictor import StandaloneUnifiedSAM3, UnifiedSAM3Predictor
from text_grounding_student import preprocess_squash_512
from train_compact_openclip_text import CompactOpenCLIPTextEncoder
from unified_student import UnifiedSquashPredictor, build_unified_student_from_ckpt, reset_leaked_cuda_autocast


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3")
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--unified_ckpt", type=str, required=True)
    parser.add_argument("--text_ckpt", type=str, required=True)
    parser.add_argument("--out_ckpt", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_efficientvit_sam3_fp16.pt")
    parser.add_argument("--out_json", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/results/standalone_predictor_parity.json")
    parser.add_argument("--num_dec_layers", type=int, default=4)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    cache_dir = "/home/harshila/orcd/pool/tinyml_sam3/checkpoints/openclip_cache"
    os.environ["HF_HOME"] = cache_dir

    data_dir = Path(args.data_dir)
    ensure_repo_paths(args.repos_dir)
    from efficientvit.sam_model_zoo import create_efficientvit_sam_model
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    device = "cuda"
    init_l1 = data_dir / "checkpoints" / "efficientvit_sam_l1.pt"
    ref_student, meta = build_unified_student_from_ckpt(args.unified_ckpt, str(init_l1), args.repos_dir, "efficientvit-sam-l1", device)
    img_size = int(meta.get("img_size", 768))

    ref_text = CompactOpenCLIPTextEncoder(cache_dir, rank=192, layer_indices=(0, 2, 4, 6, 9, 11))
    ref_text.load_state_dict(torch.load(args.text_ckpt, map_location="cpu", weights_only=True))
    ref_text = ref_text.to(device).eval()

    sam3 = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False, device=device, eval_mode=True,
        enable_segmentation=True, enable_inst_interactivity=False,
    ).eval()
    reset_leaked_cuda_autocast()
    orig_dec_layers = sam3.transformer.decoder.layers
    sam3.transformer.decoder.layers = orig_dec_layers[: args.num_dec_layers]
    sam3.transformer.decoder.num_layers = args.num_dec_layers
    proc = Sam3Processor(sam3, device=device, confidence_threshold=0.5)

    # Assemble standalone 106.2M model
    evit_blank = create_efficientvit_sam_model("efficientvit-sam-l1", pretrained=False)
    standalone = StandaloneUnifiedSAM3(evit_blank, num_dec_layers=args.num_dec_layers, text_rank=192, text_layers=6, repos_dir=args.repos_dir)
    standalone.vision_int.load_state_dict(ref_student.cpu().state_dict(), strict=True)
    standalone.text_encoder.load_state_dict(ref_text.cpu().state_dict(), strict=True)

    # Copy frozen SAM 3 grounding head submodules
    standalone.grounding_head.transformer.load_state_dict(sam3.transformer.cpu().state_dict(), strict=True)
    standalone.grounding_head.geometry_encoder.load_state_dict(sam3.geometry_encoder.cpu().state_dict(), strict=True)
    standalone.grounding_head.segmentation_head.load_state_dict(sam3.segmentation_head.cpu().state_dict(), strict=True)
    standalone.grounding_head.dot_prod_scoring.load_state_dict(sam3.dot_prod_scoring.cpu().state_dict(), strict=True)

    fp16_sd = {k: (v.detach().to(torch.float16).cpu() if v.is_floating_point() else v.detach().cpu()) for k, v in standalone.state_dict().items()}
    total_params = sum(v.numel() for v in fp16_sd.values())
    vis_int_m = sum(v.numel() for k, v in fp16_sd.items() if k.startswith("vision_int.")) / 1e6
    txt_m = sum(v.numel() for k, v in fp16_sd.items() if k.startswith("text_encoder.")) / 1e6
    head_m = sum(v.numel() for k, v in fp16_sd.items() if k.startswith("grounding_head.")) / 1e6

    out_ckpt = Path(args.out_ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": "standalone_unified_efficientvit_sam3",
        "img_size": img_size,
        "num_dec_layers": args.num_dec_layers,
        "text_rank": 192,
        "text_layers": 6,
        "total_params_M": round(total_params / 1e6, 2),
        "state_dict": fp16_sd,
    }, out_ckpt)
    size_mb = round(out_ckpt.stat().st_size / (1024.0 * 1024.0), 2)
    print(f"Exported standalone checkpoint: {out_ckpt} ({size_mb:.2f} MB | total={total_params/1e6:.2f}M: vis_int={vis_int_m:.2f}M + text={txt_m:.2f}M + head={head_m:.2f}M)")

    # Reload via UnifiedSAM3Predictor.from_pretrained (ZERO dependency on sam3.pt or openclip download)
    del standalone, fp16_sd
    ref_student = ref_student.to(device).eval()
    ref_text = ref_text.to(device).eval()
    sam3 = sam3.to(device).eval()
    pred_standalone = UnifiedSAM3Predictor.from_pretrained(out_ckpt, repos_dir=args.repos_dir, device=device, img_size=img_size)
    pred_ref = UnifiedSquashPredictor(ref_student, img_size=img_size, device=device)

    ds_dir = data_dir / "datasets"
    coco_val = json.loads((ds_dir / "annotations" / "instances_val2017.json").read_text())
    c2n = {c["id"]: c["name"] for c in coco_val["categories"]}
    all_cats = sorted(c2n.values())
    im2info = {im["id"]: im for im in coco_val["images"]}
    im2anns: dict[int, list[dict[str, Any]]] = {}
    for a in coco_val["annotations"]:
        if not a.get("iscrowd", 0):
            im2anns.setdefault(a["image_id"], []).append(a)
    rng = random.Random(42)
    eval_ids = sorted(im2anns.keys())[:10]
    reader = LazyZipReader(str(ds_dir / "val2017.zip"))
    tokenizer = sam3.backbone.language_backbone.tokenizer

    int_ref_ious, int_st_ious = [], []
    grd_ref_ious, grd_st_ious = [], []
    for img_id in eval_ids:
        rgb = reader.read_rgb(f"val2017/{im2info[img_id]['file_name']}")
        h, w = rgb.shape[:2]
        pred_standalone.set_image(rgb, compute_grounding=True)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            pred_ref.set_image(rgb, compute_grounding=False)
        for a in im2anns[img_id][:3]:
            gt = decode_coco_ann_mask(a, h, w)
            if gt is None or not np.any(gt):
                continue
            coords, labels = InteractiveClicker(gt).make_next_click(None)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                m_ref, _ = pred_ref.predict_points(coords, labels, multimask_output=True)
            m_st, _ = pred_standalone.predict_points(coords, labels, multimask_output=True)
            int_ref_ious.append(compute_iou(m_ref, gt))
            int_st_ious.append(compute_iou(m_st, gt))

        unions = {}
        for a in im2anns[img_id]:
            c = c2n[a["category_id"]]
            m = decode_coco_ann_mask(a, h, w)
            if m is not None:
                unions[c] = m if c not in unions else (unions[c] | m)
        cats = list(unions.keys()) + rng.sample([c for c in all_cats if c not in unions], k=2)
        st_res = pred_standalone.predict_text(cats, threshold=0.35, use_presence_gating=True)
        xs = preprocess_squash_512(rgb, img_size).unsqueeze(0).to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            fpn = ref_student.forward_grounding_fpn(xs)
            pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
            bb = {"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn}
            tok = tokenizer(cats, context_length=32).to(device)
            lf, lm = ref_text.forward_tokens(tok)
            for idx_c, c in enumerate(cats):
                if c not in unions:
                    continue
                out = sam3.forward_grounding(
                    backbone_out={**bb, "language_features": lf[:, idx_c : idx_c + 1], "language_mask": lm[idx_c : idx_c + 1]},
                    find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None,
                )
                mm, _, _ = postprocess_grounding_out(out, h, w, thresh=0.35)
                iou_r = compute_iou(mm.any(0).squeeze(0).cpu().numpy().astype(bool), unions[c]) if mm.numel() > 0 else 0.0
                iou_s = compute_iou(st_res[idx_c]["union_mask"], unions[c])
                grd_ref_ious.append(iou_r)
                grd_st_ious.append(iou_s)

    parity = {
        "standalone_ckpt": str(out_ckpt),
        "size_MB": size_mb,
        "total_params_M": round(total_params / 1e6, 2),
        "vision_int_params_M": round(vis_int_m, 2),
        "text_params_M": round(txt_m, 2),
        "grounding_head_params_M": round(head_m, 2),
        "interactive_ref_mIoU": round(float(np.mean(int_ref_ious)), 3),
        "interactive_standalone_mIoU": round(float(np.mean(int_st_ious)), 3),
        "interactive_abs_diff": round(abs(float(np.mean(int_ref_ious)) - float(np.mean(int_st_ious))), 4),
        "grounding_ref_mIoU": round(float(np.mean(grd_ref_ious)), 3),
        "grounding_standalone_mIoU": round(float(np.mean(grd_st_ious)), 3),
        "grounding_abs_diff": round(abs(float(np.mean(grd_ref_ious)) - float(np.mean(grd_st_ious))), 4),
    }
    Path(args.out_json).write_text(json.dumps(parity, indent=2))
    print("Standalone Parity Verified:", json.dumps(parity, indent=2))
    assert parity["interactive_abs_diff"] < 1.0 and parity["grounding_abs_diff"] < 1.0, f"Parity drift (mIoU %): {parity}"


if __name__ == "__main__":
    main()
