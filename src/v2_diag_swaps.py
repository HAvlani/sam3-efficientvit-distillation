"""Controlled A/B/D teacher-student swap diagnostic on COCO val2017 (100 images) + hard negatives.
Isolates:
  - A: Teacher 72x72 (default stretch) + Teacher Text
  - A_lb: Teacher 72x72 (896^2 letterbox) + Teacher Text
  - B: Resized Teacher 56x56 (896^2 letterbox) + Teacher Text   (A_lb vs B = exact 72->56 grid penalty)
  - D: Resized Teacher 56x56 (896^2 letterbox) + Student 12L Text (B vs D = exact text distillation gap)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools.coco import COCO

from datasets_zip import LazyZipReader
from models_wrapper import ensure_repo_paths
from predictor import StandaloneCompactTextEncoder
from unified_student import DEFAULT_DATA_DIR, DEFAULT_REPOS_DIR, reset_leaked_cuda_autocast
from v2_model import letterbox_rgb


def box_iou_max(pred_xyxy: np.ndarray, gt_xywh_list: list[list[float]]) -> float:
    if len(pred_xyxy) == 0 or not gt_xywh_list:
        return 0.0
    ious = []
    for gx, gy, gw, gh in gt_xywh_list:
        gx2, gy2 = gx + gw, gy + gh
        best = 0.0
        for px1, py1, px2, py2 in pred_xyxy:
            ix1, iy1 = max(gx, px1), max(gy, py1)
            ix2, iy2 = min(gx2, px2), min(gy2, py2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = gw * gh + max(0.0, px2 - px1) * max(0.0, py2 - py1) - inter
            if union > 0:
                best = max(best, inter / union)
        ious.append(best)
    return float(np.mean(ious))


def run_grounding_on_fpn(sam3, proc, fpn2: torch.Tensor, text_dict: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, float]:
    from sam3.model.box_ops import box_cxcywh_to_xyxy

    pos2 = sam3.backbone.vision_backbone.position_encoding(fpn2).to(fpn2.dtype)
    bb = {
        "vision_features": fpn2,
        "vision_pos_enc": [pos2],
        "backbone_fpn": [fpn2],
        "language_features": text_dict["language_features"],
        "language_mask": text_dict["language_mask"],
    }
    ot = sam3.forward_grounding(
        backbone_out=bb, find_input=proc.find_stage,
        geometric_prompt=sam3._get_dummy_prompt(), find_target=None,
    )
    pres = ot["presence_logit_dec"].float().sigmoid()
    prob = (ot["pred_logits"].float().sigmoid() * pres.unsqueeze(1)).squeeze(-1)[0]
    bx = (
        ot["pred_boxes_xyxy"][0].float()
        if "pred_boxes_xyxy" in ot
        else box_cxcywh_to_xyxy(ot["pred_boxes"][0].float())
    ).clamp(0.0, 1.0)
    return prob, bx, float(pres[0, 0].item())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=DEFAULT_REPOS_DIR)
    parser.add_argument("--text_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/v2/text_12l_svd192_v2.pt"))
    parser.add_argument("--out_json", type=str, default=os.path.join(DEFAULT_DATA_DIR, "results/diag_v2_swaps_abd.json"))
    parser.add_argument("--num_imgs", type=int, default=100)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    data_dir = Path(args.data_dir)
    os.environ["HF_HOME"] = str(data_dir / "checkpoints" / "openclip_cache")
    ensure_repo_paths(args.repos_dir)

    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    device = "cuda"
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    sam3 = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False, device=device, eval_mode=True,
        enable_segmentation=False, enable_inst_interactivity=False,
    ).eval()
    reset_leaked_cuda_autocast()
    proc = Sam3Processor(sam3, device=device, confidence_threshold=0.35)
    tokenizer = sam3.backbone.language_backbone.tokenizer

    txt_student = StandaloneCompactTextEncoder(rank=192, num_layers=12, num_loops=1)
    txt_student.load_state_dict(torch.load(args.text_ckpt, map_location="cpu", weights_only=True), strict=True)
    txt_student = txt_student.to(device).eval()

    coco_gt = COCO(str(data_dir / "datasets" / "annotations" / "instances_val2017.json"))
    cats = coco_gt.loadCats(coco_gt.getCatIds())
    cat_names = [c["name"] for c in cats]
    cat_by_id = {c["id"]: c["name"] for c in cats}
    img_ids = sorted(coco_gt.getImgIds())[: args.num_imgs]
    reader = LazyZipReader(str(data_dir / "datasets" / "val2017.zip"))

    # Pre-encode all 80 COCO categories through Teacher & Student text encoders + check "visual" norm/cos
    with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
        t_txt = {c: sam3.backbone.forward_text([c], device=device) for c in cat_names}
        tok_all = tokenizer(cat_names, context_length=32).to(device)
        sf_all, sm_all = txt_student.forward_tokens(tok_all)
        s_txt = {c: {"language_features": sf_all[:, i : i + 1], "language_mask": sm_all[i : i + 1]} for i, c in enumerate(cat_names)}

        t_vis = sam3.backbone.forward_text(["visual"], device=device)["language_features"][:3, 0].float()
        sv_f, _ = txt_student.forward_tokens(tokenizer(["visual"], context_length=32).to(device))
        s_vis = sv_f[:3, 0].float()
        vis_cos = F.cosine_similarity(s_vis, t_vis, dim=-1).tolist()
        vis_rel_l2 = float((s_vis - t_vis).norm() / (t_vis.norm() + 1e-6))

    rng = random.Random(42)
    modes = ("A_stretch_72", "A_letterbox_72", "B_letterbox_56", "D_letterbox_56_sText")
    stats = {m: {"pos_iou": [], "pos_hit50": [], "pos_pres": [], "neg_fp35": [], "neg_pres": []} for m in modes}

    t0 = time.perf_counter()
    for img_id in img_ids:
        im_info = coco_gt.loadImgs([img_id])[0]
        anns = [a for a in coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[img_id])) if a.get("iscrowd", 0) == 0]
        if not anns:
            continue
        gt_by_cat: dict[str, list[list[float]]] = {}
        for a in anns:
            gt_by_cat.setdefault(cat_by_id[a["category_id"]], []).append(a["bbox"])
        pos_cats = list(gt_by_cat.keys())[:3]
        neg_pool = [c for c in cat_names if c not in gt_by_cat]
        neg_cats = rng.sample(neg_pool, k=min(3, len(neg_pool)))

        rgb = reader.read_rgb(f"val2017/{im_info['file_name']}")
        h, w = rgb.shape[:2]
        lb_rgb, (nh, nw), _ = letterbox_rgb(rgb, img_size=896)
        sx, sy = 896.0 / max(1, nw), 896.0 / max(1, nh)

        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
            fpn_str_72 = proc.set_image(Image.fromarray(rgb))["backbone_out"]["backbone_fpn"][-1]
            fpn_lb_72 = proc.set_image(Image.fromarray(lb_rgb))["backbone_out"]["backbone_fpn"][-1]
            fpn_lb_56 = F.interpolate(fpn_lb_72.float(), size=(56, 56), mode="bilinear", align_corners=False).to(fpn_lb_72.dtype)

            cfg_inputs = {
                "A_stretch_72": (fpn_str_72, t_txt, False),
                "A_letterbox_72": (fpn_lb_72, t_txt, True),
                "B_letterbox_56": (fpn_lb_56, t_txt, True),
                "D_letterbox_56_sText": (fpn_lb_56, s_txt, True),
            }

            for m_name, (fpn_m, txt_m, is_lb) in cfg_inputs.items():
                for c in pos_cats:
                    prob, bx, pres = run_grounding_on_fpn(sam3, proc, fpn_m, txt_m[c])
                    keep = prob > 0.35
                    bx_k = bx[keep].cpu().numpy()
                    if len(bx_k) > 0:
                        if is_lb:
                            bx_k[:, [0, 2]] = np.clip(bx_k[:, [0, 2]] * sx * w, 0.0, w)
                            bx_k[:, [1, 3]] = np.clip(bx_k[:, [1, 3]] * sy * h, 0.0, h)
                        else:
                            bx_k[:, [0, 2]] *= w
                            bx_k[:, [1, 3]] *= h
                    iou = box_iou_max(bx_k, gt_by_cat[c])
                    stats[m_name]["pos_iou"].append(iou)
                    stats[m_name]["pos_hit50"].append(1.0 if iou >= 0.5 else 0.0)
                    stats[m_name]["pos_pres"].append(pres)
                for c in neg_cats:
                    prob, _, pres = run_grounding_on_fpn(sam3, proc, fpn_m, txt_m[c])
                    stats[m_name]["neg_fp35"].append(1.0 if (prob > 0.35).any().item() else 0.0)
                    stats[m_name]["neg_pres"].append(pres)

    summary = {
        "num_imgs": len(img_ids),
        "visual_token_cos": [round(x, 5) for x in vis_cos],
        "visual_token_rel_l2": round(vis_rel_l2, 5),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "modes": {},
    }
    for m in modes:
        st = stats[m]
        summary["modes"][m] = {
            "pos_mIoU": round(float(np.mean(st["pos_iou"])) * 100.0, 2),
            "pos_recall50": round(float(np.mean(st["pos_hit50"])) * 100.0, 2),
            "pos_pres": round(float(np.mean(st["pos_pres"])), 3),
            "neg_fp_rate35": round(float(np.mean(st["neg_fp35"])) * 100.0, 2),
            "neg_pres": round(float(np.mean(st["neg_pres"])), 3),
        }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
