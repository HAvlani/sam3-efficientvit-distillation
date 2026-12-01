"""Step 1 Complete Diagnostics (zero retraining):
  1. Full B / C_s2a / C_s2b / D / E_s2a / E_s2b swaps on 100 COCO val2017 images (isolates vision KD, Stage 2B gain, & interaction).
  2. B / C / D / E swaps on LVIS v1 Rare categories (isolates whether LVIS Rare gap is vision vs. text).
  3. Dense fusion conditioning ablation (`F_fused` ON vs. OFF + `fusion_gate` norm) on `v2_unified_896_bf16.pt`.
  4. Threshold-free ranked COCO Concept AP (no 0.25 cutoff, top-100/img) for SAM 3 Teacher vs. v2 on 100 images.
  5. Apples-to-apples V100 latency comparison: SAM 3 Teacher (1008^2) vs. v2 (896^2).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from datasets_zip import LazyZipReader
from models_wrapper import ensure_repo_paths
from unified_student import DEFAULT_DATA_DIR, DEFAULT_REPOS_DIR, reset_leaked_cuda_autocast
from v2_diag_swaps import box_iou_max, run_grounding_on_fpn
from v2_model import UnifiedV2Model, letterbox_rgb, preprocess_letterbox


def eval_ranked_coco_ap(coco_gt: COCO, preds: list[dict], img_ids: list[int]) -> dict[str, float]:
    if not preds:
        return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "AP_S": 0.0, "AP_M": 0.0, "AP_L": 0.0}
    coco_dt = coco_gt.loadRes(preds)
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.params.imgIds = img_ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    s = ev.stats
    return {
        "AP": round(float(s[0]) * 100.0, 2),
        "AP50": round(float(s[1]) * 100.0, 2),
        "AP75": round(float(s[2]) * 100.0, 2),
        "AP_S": round(float(s[3]) * 100.0, 2),
        "AP_M": round(float(s[4]) * 100.0, 2),
        "AP_L": round(float(s[5]) * 100.0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=DEFAULT_REPOS_DIR)
    parser.add_argument("--stage2a_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/v2/v2_stage2a_feat.pt"))
    parser.add_argument("--v2_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/v2/v2_unified_896_bf16.pt"))
    parser.add_argument("--out_json", type=str, default=os.path.join(DEFAULT_DATA_DIR, "results/diag_v2_complete.json"))
    parser.add_argument("--num_imgs", type=int, default=100)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    data_dir = Path(args.data_dir)
    os.environ["HF_HOME"] = str(data_dir / "checkpoints" / "openclip_cache")
    ensure_repo_paths(args.repos_dir)

    from efficientvit.sam_model_zoo import create_efficientvit_sam_model
    from sam3.model.box_ops import box_cxcywh_to_xyxy
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    device = "cuda"
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    sam3 = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False, device=device, eval_mode=True,
        enable_segmentation=True, enable_inst_interactivity=True,
    ).eval()
    reset_leaked_cuda_autocast()
    proc = Sam3Processor(sam3, device=device, confidence_threshold=0.35)
    tokenizer = sam3.backbone.language_backbone.tokenizer

    def _load_v2(ckpt_path: str) -> UnifiedV2Model:
        evit = create_efficientvit_sam_model("efficientvit-sam-l1", pretrained=False)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m = UnifiedV2Model(
            evit, img_size=896,
            num_enc_layers=int(ck.get("num_enc_layers", 6)),
            num_dec_layers=int(ck.get("num_dec_layers", 6)),
            text_rank=192, text_layers=12, repos_dir=args.repos_dir,
        )
        m.load_state_dict(ck["state_dict"], strict=True)
        return m.to(device).eval()

    model_s2a = _load_v2(args.stage2a_ckpt)
    model_v2 = _load_v2(args.v2_ckpt)

    coco_gt = COCO(str(data_dir / "datasets" / "annotations" / "instances_val2017.json"))
    cats = coco_gt.loadCats(coco_gt.getCatIds())
    cat_names = [c["name"] for c in cats]
    cat_by_id = {c["id"]: c["name"] for c in cats}
    img_ids = sorted(coco_gt.getImgIds())[: args.num_imgs]
    reader = LazyZipReader(str(data_dir / "datasets" / "val2017.zip"))

    with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
        t_txt = {c: sam3.backbone.forward_text([c], device=device) for c in cat_names}
        tok_all = tokenizer(cat_names, context_length=32).to(device)
        sf_all, sm_all = model_v2.text_encoder.forward_tokens(tok_all)
        s_txt = {c: {"language_features": sf_all[:, i : i + 1], "language_mask": sm_all[i : i + 1]} for i, c in enumerate(cat_names)}

    # --- 1. Full B / C_s2a / C_s2b / D / E_s2a / E_s2b Swaps on 100 COCO images + F_fused ablation ---
    rng = random.Random(42)
    swap_modes = ("B_tVis56_tTxt", "C_s2aVis_tTxt", "C_s2bVis_tTxt", "D_tVis56_sTxt", "E_s2aVis_sTxt", "E_s2bVis_sTxt")
    swap_stats = {m: {"pos_iou": [], "pos_hit50": [], "pos_pres": [], "neg_fp35": [], "neg_pres": []} for m in swap_modes}
    fused_on_ious, fused_off_ious = [], []

    for img_id in img_ids:
        im_info = coco_gt.loadImgs([img_id])[0]
        anns = [a for a in coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[img_id])) if a.get("iscrowd", 0) == 0]
        if not anns:
            continue
        gt_by_cat: dict[str, list[dict]] = {}
        for a in anns:
            gt_by_cat.setdefault(cat_by_id[a["category_id"]], []).append(a)
        pos_cats = list(gt_by_cat.keys())[:3]
        neg_pool = [c for c in cat_names if c not in gt_by_cat]
        neg_cats = rng.sample(neg_pool, k=min(3, len(neg_pool)))

        rgb = reader.read_rgb(f"val2017/{im_info['file_name']}")
        h, w = rgb.shape[:2]
        lb_rgb, (nh, nw), _ = letterbox_rgb(rgb, img_size=896)
        sx, sy = 896.0 / max(1, nw), 896.0 / max(1, nh)
        x_s, _, _ = preprocess_letterbox(rgb, img_size=896)
        x_s = x_s.unsqueeze(0).to(device)

        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
            fpn_t72 = proc.set_image(Image.fromarray(lb_rgb))["backbone_out"]["backbone_fpn"][-1]
            fpn_t56 = F.interpolate(fpn_t72.float(), size=(56, 56), mode="bilinear", align_corners=False).to(fpn_t72.dtype)
            fpn_s2a, _, _ = model_s2a.encode_vision(x_s)
            fpn_s2b, emb2_v2, hrs_v2 = model_v2.encode_vision(x_s)

            cfgs = {
                "B_tVis56_tTxt": (fpn_t56, t_txt),
                "C_s2aVis_tTxt": (fpn_s2a, t_txt),
                "C_s2bVis_tTxt": (fpn_s2b, t_txt),
                "D_tVis56_sTxt": (fpn_t56, s_txt),
                "E_s2aVis_sTxt": (fpn_s2a, s_txt),
                "E_s2bVis_sTxt": (fpn_s2b, s_txt),
            }
            for m_name, (fpn_m, txt_m) in cfgs.items():
                for c in pos_cats:
                    prob, bx, pres = run_grounding_on_fpn(sam3, proc, fpn_m, txt_m[c])
                    keep = prob > 0.35
                    bx_k = bx[keep].cpu().numpy()
                    if len(bx_k) > 0:
                        bx_k[:, [0, 2]] = np.clip(bx_k[:, [0, 2]] * sx * w, 0.0, w)
                        bx_k[:, [1, 3]] = np.clip(bx_k[:, [1, 3]] * sy * h, 0.0, h)
                    iou = box_iou_max(bx_k, [a["bbox"] for a in gt_by_cat[c]])
                    swap_stats[m_name]["pos_iou"].append(iou)
                    swap_stats[m_name]["pos_hit50"].append(1.0 if iou >= 0.5 else 0.0)
                    swap_stats[m_name]["pos_pres"].append(pres)
                for c in neg_cats:
                    prob, _, pres = run_grounding_on_fpn(sam3, proc, fpn_m, txt_m[c])
                    swap_stats[m_name]["neg_fp35"].append(1.0 if (prob > 0.35).any().item() else 0.0)
                    swap_stats[m_name]["neg_pres"].append(pres)

            # Dense fusion ablation on first positive category
            c0 = pos_cats[0]
            gt_union = np.zeros((h, w), dtype=bool)
            for a in gt_by_cat[c0]:
                gt_union |= coco_gt.annToMask(a).astype(bool)
            out_v2, hs_v2 = model_v2.forward_grounding(fpn_s2b, s_txt[c0]["language_features"], s_txt[c0]["language_mask"])
            pr0 = (out_v2["pred_logits"].float().sigmoid() * out_v2["presence_logit_dec"].float().sigmoid().unsqueeze(1)).squeeze(-1)[0]
            bx0 = (out_v2["pred_boxes_xyxy"][0].float() if "pred_boxes_xyxy" in out_v2 else box_cxcywh_to_xyxy(out_v2["pred_boxes"][0].float())).clamp(0.0, 1.0)
            k0 = torch.nonzero(pr0 > 0.30, as_tuple=False).squeeze(-1)
            if len(k0) > 0:
                k0 = k0[:15]
                q0 = model_v2.query_to_mask_proj(hs_v2[0, k0]).unsqueeze(1)
                f0 = model_v2.extract_fused_map(out_v2, 0)
                nh224, nw224 = max(1, round(nh / 4.0)), max(1, round(nw / 4.0))
                m_on, _ = model_v2.decode_masks(emb2_v2, hrs_v2, boxes=bx0[k0] * 896.0, extra_sparse_tokens=q0, fused_feats=f0, multimask_output=False)
                m_off, _ = model_v2.decode_masks(emb2_v2, hrs_v2, boxes=bx0[k0] * 896.0, extra_sparse_tokens=q0, fused_feats=None, multimask_output=False)
                u_on = (F.interpolate(m_on[:, 0, :nh224, :nw224].unsqueeze(1).float(), size=(h, w), mode="bilinear", align_corners=False).squeeze(1) > 0).cpu().numpy().any(axis=0)
                u_off = (F.interpolate(m_off[:, 0, :nh224, :nw224].unsqueeze(1).float(), size=(h, w), mode="bilinear", align_corners=False).squeeze(1) > 0).cpu().numpy().any(axis=0)
                fused_on_ious.append(float((u_on & gt_union).sum()) / max(1, int((u_on | gt_union).sum())))
                fused_off_ious.append(float((u_off & gt_union).sum()) / max(1, int((u_off | gt_union).sum())))

    # --- 2. B / C / D / E Swaps on LVIS Rare categories ---
    lvis_path = data_dir / "datasets" / "annotations" / "lvis_v1_val.json"
    lvis_rare_res = {}
    if lvis_path.exists():
        lvis = json.loads(lvis_path.read_text())
        cat_lvis = {c["id"]: c for c in lvis["categories"]}
        rare_anns_by_img = defaultdict(lambda: defaultdict(list))
        for a in lvis["annotations"]:
            if cat_lvis[a["category_id"]].get("frequency") == "r":
                rare_anns_by_img[a["image_id"]][a["category_id"]].append(a["bbox"])
        rare_imgs = [im for im in lvis["images"] if rare_anns_by_img[im["id"]]][:80]
        r_modes = ("B_tVis56_tTxt", "C_s2bVis_tTxt", "D_tVis56_sTxt", "E_s2bVis_sTxt")
        r_stats = {m: {"iou": [], "hit50": [], "pres": []} for m in r_modes}
        for im in rare_imgs:
            fname = im.get("coco_url", "").split("/")[-1]
            if not fname:
                continue
            try:
                rgb = reader.read_rgb(f"val2017/{fname}")
            except Exception:
                continue
            h, w = rgb.shape[:2]
            lb_rgb, (nh, nw), _ = letterbox_rgb(rgb, img_size=896)
            sx, sy = 896.0 / max(1, nw), 896.0 / max(1, nh)
            x_s, _, _ = preprocess_letterbox(rgb, img_size=896)
            x_s = x_s.unsqueeze(0).to(device)
            with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                fpn_t72 = proc.set_image(Image.fromarray(lb_rgb))["backbone_out"]["backbone_fpn"][-1]
                fpn_t56 = F.interpolate(fpn_t72.float(), size=(56, 56), mode="bilinear", align_corners=False).to(fpn_t72.dtype)
                fpn_s2b, _, _ = model_v2.encode_vision(x_s)
                for cid, gt_boxes in list(rare_anns_by_img[im["id"]].items())[:2]:
                    cname = cat_lvis[cid]["name"].replace("_", " ")
                    tt = sam3.backbone.forward_text([cname], device=device)
                    tok = tokenizer([cname], context_length=32).to(device)
                    sf, sm = model_v2.text_encoder.forward_tokens(tok)
                    st = {"language_features": sf, "language_mask": sm}
                    for m_name, fpn_m, txt_m in (
                        ("B_tVis56_tTxt", fpn_t56, tt),
                        ("C_s2bVis_tTxt", fpn_s2b, tt),
                        ("D_tVis56_sTxt", fpn_t56, st),
                        ("E_s2bVis_sTxt", fpn_s2b, st),
                    ):
                        prob, bx, pres = run_grounding_on_fpn(sam3, proc, fpn_m, txt_m)
                        keep = prob > 0.25
                        bx_k = bx[keep].cpu().numpy()
                        if len(bx_k) > 0:
                            bx_k[:, [0, 2]] = np.clip(bx_k[:, [0, 2]] * sx * w, 0.0, w)
                            bx_k[:, [1, 3]] = np.clip(bx_k[:, [1, 3]] * sy * h, 0.0, h)
                        iou = box_iou_max(bx_k, gt_boxes)
                        r_stats[m_name]["iou"].append(iou)
                        r_stats[m_name]["hit50"].append(1.0 if iou >= 0.5 else 0.0)
                        r_stats[m_name]["pres"].append(pres)
        lvis_rare_res = {
            m: {
                "n": len(v["iou"]),
                "rare_mIoU": round(float(np.mean(v["iou"])) * 100.0, 2) if v["iou"] else 0.0,
                "rare_recall50": round(float(np.mean(v["hit50"])) * 100.0, 2) if v["hit50"] else 0.0,
                "rare_pres": round(float(np.mean(v["pres"])), 3) if v["pres"] else 0.0,
            }
            for m, v in r_stats.items()
        }

    # --- 3. Threshold-free ranked COCO det AP (top-100/img, no 0.25 cutoff) for Teacher vs. v2 (100 imgs) ---
    preds_teacher, preds_v2 = [], []
    for img_id in img_ids:
        im_info = coco_gt.loadImgs([img_id])[0]
        rgb = reader.read_rgb(f"val2017/{im_info['file_name']}")
        h, w = rgb.shape[:2]
        lb_rgb, (nh, nw), _ = letterbox_rgb(rgb, img_size=896)
        sx, sy = 896.0 / max(1, nw), 896.0 / max(1, nh)
        x_s, _, _ = preprocess_letterbox(rgb, img_size=896)
        x_s = x_s.unsqueeze(0).to(device)

        img_cand_t, img_cand_v2 = [], []
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
            fpn_t72 = proc.set_image(Image.fromarray(rgb))["backbone_out"]["backbone_fpn"][-1]
            fpn_v2, _, _ = model_v2.encode_vision(x_s)
            for s in range(0, len(cats), 16):
                e = min(len(cats), s + 16)
                out_v2, _ = model_v2.forward_grounding(fpn_v2, sf_all[:, s:e], sm_all[s:e])
                pv2 = (out_v2["pred_logits"].float().sigmoid() * out_v2["presence_logit_dec"].float().sigmoid().unsqueeze(1)).squeeze(-1)
                bv2 = (out_v2["pred_boxes_xyxy"].float() if "pred_boxes_xyxy" in out_v2 else box_cxcywh_to_xyxy(out_v2["pred_boxes"].float())).clamp(0.0, 1.0)
                for bi in range(e - s):
                    cid = cats[s + bi]["id"]
                    top_v, top_i = torch.topk(pv2[bi], k=5)
                    b_np = bv2[bi, top_i].cpu().numpy()
                    b_np[:, [0, 2]] = np.clip(b_np[:, [0, 2]] * sx * w, 0.0, w)
                    b_np[:, [1, 3]] = np.clip(b_np[:, [1, 3]] * sy * h, 0.0, h)
                    for j in range(5):
                        x1, y1, x2, y2 = b_np[j].tolist()
                        img_cand_v2.append((float(top_v[j].item()), cid, [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]))
            # Teacher all-80 (1-by-1 via cached fpn_t72)
            for c in cats:
                pt, bt, _ = run_grounding_on_fpn(sam3, proc, fpn_t72, t_txt[c["name"]])
                top_v, top_i = torch.topk(pt, k=5)
                b_np = bt[top_i].cpu().numpy()
                b_np[:, [0, 2]] *= w
                b_np[:, [1, 3]] *= h
                for j in range(5):
                    x1, y1, x2, y2 = b_np[j].tolist()
                    img_cand_t.append((float(top_v[j].item()), c["id"], [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]))

        img_cand_v2.sort(key=lambda z: z[0], reverse=True)
        for sc, cid, bbox in img_cand_v2[:100]:
            preds_v2.append({"image_id": img_id, "category_id": cid, "bbox": bbox, "score": sc})
        img_cand_t.sort(key=lambda z: z[0], reverse=True)
        for sc, cid, bbox in img_cand_t[:100]:
            preds_teacher.append({"image_id": img_id, "category_id": cid, "bbox": bbox, "score": sc})

    # --- 4. Apples-to-apples V100 latency: SAM 3 Teacher (1008^2) vs. v2 (896^2) ---
    def _bench(fn, n=20):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return round((time.perf_counter() - t0) * 1000.0 / n, 2)

    dummy_rgb = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    dummy_pil = Image.fromarray(dummy_rgb)
    x_v2 = preprocess_letterbox(dummy_rgb, img_size=896)[0].unsqueeze(0).to(device)
    tok1 = tokenizer(["person"], context_length=32).to(device)
    pt1 = (torch.tensor([[[448.0, 448.0]]], device=device), torch.ones((1, 1), device=device, dtype=torch.int64))
    with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
        stt_t = proc.set_image(dummy_pil)
        t_vis_ms = _bench(lambda: proc.set_image(dummy_pil), n=15)
        t_txt_ms = _bench(lambda: sam3.backbone.forward_text(["person"], device=device), n=20)
        bb_t = {**stt_t["backbone_out"], **t_txt["person"]}
        t_grd_ms = _bench(lambda: sam3.forward_grounding(backbone_out=dict(bb_t), find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), n=15)
        t_int_ms = _bench(lambda: sam3.predict_inst(stt_t, point_coords=np.array([[320., 240.]], dtype=np.float32), point_labels=np.array([1], dtype=np.int32), multimask_output=True), n=15)

        fpn_v, emb_v, hrs_v = model_v2.encode_vision(x_v2)
        lf_v, lm_v = model_v2.text_encoder.forward_tokens(tok1)
        v2_vis_ms = _bench(lambda: model_v2.encode_vision(x_v2), n=20)
        v2_txt_ms = _bench(lambda: model_v2.text_encoder.forward_tokens(tok1), n=20)
        v2_grd_ms = _bench(lambda: model_v2.forward_grounding(fpn_v, lf_v, lm_v), n=20)
        v2_dec_ms = _bench(lambda: model_v2.decode_masks(emb_v, hrs_v, points=pt1, multimask_output=True), n=20)

    out = {
        "coco_100_swaps": {
            m: {
                "pos_mIoU": round(float(np.mean(v["pos_iou"])) * 100.0, 2),
                "pos_recall50": round(float(np.mean(v["pos_hit50"])) * 100.0, 2),
                "pos_pres": round(float(np.mean(v["pos_pres"])), 3),
                "neg_fp_rate35": round(float(np.mean(v["neg_fp35"])) * 100.0, 2),
                "neg_pres": round(float(np.mean(v["neg_pres"])), 3),
            }
            for m, v in swap_stats.items()
        },
        "lvis_rare_swaps": lvis_rare_res,
        "dense_fusion_ablation": {
            "n": len(fused_on_ious),
            "fusion_gate_abs_mean": round(float(model_v2.fusion_gate.detach().abs().mean().item()), 5),
            "fused_on_mIoU": round(float(np.mean(fused_on_ious)) * 100.0, 2) if fused_on_ious else 0.0,
            "fused_off_mIoU": round(float(np.mean(fused_off_ious)) * 100.0, 2) if fused_off_ious else 0.0,
        },
        "ranked_coco_det_ap_100": {
            "sam3_teacher_1008": eval_ranked_coco_ap(coco_gt, preds_teacher, img_ids),
            "v2_896": eval_ranked_coco_ap(coco_gt, preds_v2, img_ids),
        },
        "v100_latency_apples_to_apples": {
            "device": torch.cuda.get_device_name(0),
            "sam3_teacher_1008": {
                "vision_ms": t_vis_ms, "text_ms": t_txt_ms, "grounding_plus_seg_ms": t_grd_ms, "interactive_dec_ms": t_int_ms,
                "interactive_total_ms": round(t_vis_ms + t_int_ms, 2),
                "text_total_ms": round(t_vis_ms + t_txt_ms + t_grd_ms, 2),
            },
            "v2_896": {
                "vision_ms": v2_vis_ms, "text_ms": v2_txt_ms, "grounding_ms": v2_grd_ms, "mask_dec_ms": v2_dec_ms,
                "interactive_total_ms": round(v2_vis_ms + v2_dec_ms, 2),
                "text_total_ms": round(v2_vis_ms + v2_txt_ms + v2_grd_ms + v2_dec_ms, 2),
            },
        },
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
