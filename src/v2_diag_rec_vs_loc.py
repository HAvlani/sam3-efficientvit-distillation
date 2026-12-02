"""Step 1 Pre-Training Diagnostics (zero retraining):
  1. Checkpoint identity check: verify `v2_stage2_vision_detr.pt` matches `v2_unified_896_bf16.pt` trunk (~58% COCO-100 mIoU).
  2. 4-way Recognition vs. Localization decomposition (+ val_dev logit calibration) on COCO-100 & LVIS-Rare (n=81):
       - normal_student (p_pres_S * p_cond_S)
       - student_with_teacher_presence (p_pres_T * p_cond_S)
       - student_with_oracle_box_ranking (student boxes re-ranked by true GT IoU under student score gate)
       - best_box_unthresholded_200 (max IoU over all 200 queries, ignoring confidence)
       - calibrated_student (2-param logit affine calibration fit on disjoint val_dev [4500:4560])
  3. Matched 500-image & 100-image COCO det AP: score > 0.25 vs. threshold-free ranked top-100/img.
  4. Apples-to-apples V100 latency for v1 (768^2) alongside SAM 3 Teacher (1008^2) & v2 (896^2).
  5. Baseline SA-Co/Gold (sa1b, metaclip, attributes) via official CGF1Evaluator (`cgF1`, `IL_MCC`, `IL_FPR`),
     including `F_fused` ON vs. OFF ablation on `attributes` & `metaclip`.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from datasets_zip import LazyZipReader
from models_wrapper import ensure_repo_paths
from unified_student import DEFAULT_DATA_DIR, DEFAULT_REPOS_DIR, reset_leaked_cuda_autocast
from v2_diag_swaps import box_iou_max, run_grounding_on_fpn
from v2_model import (
    UnifiedV2Model,
    boxes_lb_to_orig_xyxy as box_lb_to_orig_xyxy,
    letterbox_rgb,
    preprocess_letterbox,
    unpad_mask_logits,
)


def eval_coco_det_ap(coco_gt: COCO, preds: list[dict], img_ids: list[int]) -> dict[str, float]:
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


def boxes_xyxy_to_gt_ious(pred_xyxy: np.ndarray, gt_xywh: list[list[float]]) -> np.ndarray:
    """Return per-prediction max IoU against any GT box `(N,)`."""
    if len(pred_xyxy) == 0 or not gt_xywh:
        return np.zeros((len(pred_xyxy),), dtype=np.float32)
    gt = np.array([[x, y, x + bw, y + bh] for x, y, bw, bh in gt_xywh], dtype=np.float32)
    px1 = pred_xyxy[:, 0:1]
    py1 = pred_xyxy[:, 1:2]
    px2 = pred_xyxy[:, 2:3]
    py2 = pred_xyxy[:, 3:4]
    ix1 = np.maximum(px1, gt[:, 0][None, :])
    iy1 = np.maximum(py1, gt[:, 1][None, :])
    ix2 = np.minimum(px2, gt[:, 2][None, :])
    iy2 = np.minimum(py2, gt[:, 3][None, :])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    p_area = np.maximum(0.0, px2 - px1) * np.maximum(0.0, py2 - py1)
    g_area = np.maximum(0.0, gt[:, 2] - gt[:, 0]) * np.maximum(0.0, gt[:, 3] - gt[:, 1])
    union = p_area + g_area[None, :] - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1e-6), 0.0)
    return iou.max(axis=1)


def fit_logit_calibration(
    z_pres: list[float], t_pres: list[float], z_cond: list[float], t_cond: list[float]
) -> dict[str, float]:
    """Fit 2-parameter affine logit calibration `sigmoid(a * z + b)` on disjoint `val_dev`."""
    def _fit_1d(zs: list[float], ts: list[float]) -> tuple[float, float]:
        zt = torch.tensor(zs, dtype=torch.float32)
        tt = torch.tensor(ts, dtype=torch.float32).clamp(1e-4, 1 - 1e-4)
        a = torch.nn.Parameter(torch.tensor(1.0))
        b = torch.nn.Parameter(torch.tensor(0.0))
        opt = torch.optim.LBFGS([a, b], lr=0.5, max_iter=80)
        def closure():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(a * zt + b, tt)
            loss.backward()
            return loss
        opt.step(closure)
        return float(a.item()), float(b.item())

    ap, bp = _fit_1d(z_pres, t_pres)
    ac, bc = _fit_1d(z_cond, t_cond) if z_cond else (1.0, 0.0)
    return {"a_pres": round(ap, 4), "b_pres": round(bp, 4), "a_cond": round(ac, 4), "b_cond": round(bc, 4)}


def eval_saco_split_v2(
    model: UnifiedV2Model,
    tokenizer,
    saco_dir: Path,
    split_name: str,
    img_subdir: str,
    device: str,
    amp_dtype: torch.dtype,
    use_fused: bool = True,
    cal: dict[str, float] | None = None,
    score_cutoff: float = 0.25,
    eval_thresholds: tuple[float, ...] = (0.50,),
) -> dict[str, Any]:
    """Run UnifiedV2Model on a staged SA-Co/Gold split and score with official CGF1Evaluator."""
    from sam3.eval.cgf1_eval import CGF1Evaluator
    from sam3.model.box_ops import box_cxcywh_to_xyxy

    gt_paths = [str(saco_dir / "annotations" / f"{split_name}_{t}.json") for t in ("a", "b", "c")]
    gt_a = json.loads(Path(gt_paths[0]).read_text())
    by_file: dict[str, list[dict]] = defaultdict(list)
    for im in gt_a["images"]:
        by_file[im["file_name"]].append(im)

    img_root = saco_dir / "images" / img_subdir
    preds: list[dict] = []
    txt_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_txt(phrases: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        missing = [p for p in phrases if p not in txt_cache]
        if missing:
            tok = tokenizer(missing, context_length=32).to(device)
            sf, sm = model.text_encoder.forward_tokens(tok)
            for i, p in enumerate(missing):
                txt_cache[p] = (sf[:, i : i + 1], sm[i : i + 1])
        return (
            torch.cat([txt_cache[p][0] for p in phrases], dim=1),
            torch.cat([txt_cache[p][1] for p in phrases], dim=0),
        )

    for fname, entries in by_file.items():
        img_path = img_root / fname
        if not img_path.exists():
            continue
        rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=896)
        x_s = x_s.unsqueeze(0).to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
            fpn2, emb2, hr_feats = model.encode_vision(x_s)
            for s in range(0, len(entries), 16):
                chunk = entries[s : s + 16]
                phrases = [e["text_input"] for e in chunk]
                lf, lm = _get_txt(phrases)
                out, hs = model.forward_grounding(fpn2, lf, lm)
                zp = out["presence_logit_dec"].float()
                zc = out["pred_logits"].float().squeeze(-1)
                if cal is not None:
                    probs = torch.sigmoid(cal["a_pres"] * zp + cal["b_pres"]) * torch.sigmoid(cal["a_cond"] * zc + cal["b_cond"])
                else:
                    probs = torch.sigmoid(zp) * torch.sigmoid(zc)
                boxes_norm = (
                    out["pred_boxes_xyxy"].float()
                    if "pred_boxes_xyxy" in out
                    else box_cxcywh_to_xyxy(out["pred_boxes"].float())
                ).clamp(0.0, 1.0)
                for bi, entry in enumerate(chunk):
                    eh, ew = int(entry["height"]), int(entry["width"])
                    keep = probs[bi] >= score_cutoff
                    if not keep.any():
                        continue
                    k_idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
                    if len(k_idx) > 25:
                        k_idx = k_idx[torch.topk(probs[bi, k_idx], 25).indices]
                    f_map = model.extract_fused_map(out, prompt_idx=bi) if use_fused else None
                    pred_m, _ = model.decode_masks(
                        emb2, hr_feats,
                        boxes=boxes_norm[bi, k_idx] * 896.0,
                        raw_queries=hs[bi, k_idx],
                        fused_feats=f_map,
                        multimask_output=False,
                    )
                    masks_bin = unpad_mask_logits(pred_m[:, 0], nh, nw, eh, ew)
                    for j, qi in enumerate(k_idx.tolist()):
                        rle = mask_utils.encode(np.asfortranarray(masks_bin[j].astype(np.uint8)))
                        rle["counts"] = rle["counts"].decode("utf-8")
                        bbox_py = [float(v) for v in mask_utils.toBbox(rle).tolist()]
                        preds.append({
                            "image_id": entry["id"],
                            "category_id": 1,
                            "bbox": bbox_py,
                            "segmentation": rle,
                            "score": float(probs[bi, qi].item()),
                        })

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
        json.dump(preds, tf)
        pred_file = tf.name
    try:
        by_thr = {}
        for thr in eval_thresholds:
            ev = CGF1Evaluator(gt_path=gt_paths, iou_type="segm", verbose=False)
            for ce in ev.coco_evals:
                ce.threshold = float(thr)
            res = ev.evaluate(pred_file)
            by_thr[f"t{thr:.2f}"] = {
                "cgF1": round(res.get("cgF1_eval_segm_cgF1", 0.0) * 100.0, 2),
                "cgF1_50": round(res.get("cgF1_eval_segm_cgF1@0.5", 0.0) * 100.0, 2),
                "pos_micro_F1": round(res.get("cgF1_eval_segm_positive_micro_F1", 0.0) * 100.0, 2),
                "pos_macro_F1": round(res.get("cgF1_eval_segm_positive_macro_F1", 0.0) * 100.0, 2),
                "IL_MCC": round(res.get("cgF1_eval_segm_IL_MCC", 0.0) * 100.0, 2),
                "IL_FPR": round(res.get("cgF1_eval_segm_IL_FPR", 0.0) * 100.0, 2),
            }
    finally:
        os.unlink(pred_file)
    t50 = by_thr.get("t0.50", next(iter(by_thr.values())))
    out_summary: dict[str, Any] = {
        "n_unique_imgs": len(by_file),
        "n_pairs": len(gt_a["images"]),
        "n_preds": len(preds),
        **t50,
    }
    if len(by_thr) > 1:
        out_summary["by_threshold"] = by_thr
    return out_summary


def eval_saco_split_teacher(
    sam3,
    proc,
    saco_dir: Path,
    split_name: str,
    img_subdir: str,
    device: str,
    amp_dtype: torch.dtype,
    max_unique_imgs: int = 80,
) -> dict[str, float]:
    """Run SAM 3 Teacher (1008^2) on a subset of SA-Co/Gold images for reference cgF1 / IL_MCC."""
    from sam3.eval.cgf1_eval import CGF1Evaluator

    gt_paths_orig = [saco_dir / "annotations" / f"{split_name}_{t}.json" for t in ("a", "b", "c")]
    gt_a = json.loads(gt_paths_orig[0].read_text())
    by_file: dict[str, list[dict]] = defaultdict(list)
    for im in gt_a["images"]:
        by_file[im["file_name"]].append(im)
    chosen_files = list(by_file.keys())[:max_unique_imgs]
    chosen_set = set(chosen_files)

    img_root = saco_dir / "images" / img_subdir
    preds: list[dict] = []
    txt_cache: dict[str, dict] = {}

    for fname in chosen_files:
        img_path = img_root / fname
        if not img_path.exists():
            continue
        pil = Image.open(img_path).convert("RGB")
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
            stt = proc.set_image(pil)
            for entry in by_file[fname]:
                ptxt = entry["text_input"]
                if ptxt not in txt_cache:
                    txt_cache[ptxt] = sam3.backbone.forward_text([ptxt], device=device)
                bb = {**stt["backbone_out"], **txt_cache[ptxt]}
                ot = sam3.forward_grounding(
                    backbone_out=bb,
                    find_input=proc.find_stage,
                    geometric_prompt=sam3._get_dummy_prompt(),
                    find_target=None,
                )
                probs = (ot["pred_logits"].float().sigmoid() * ot["presence_logit_dec"].float().sigmoid().unsqueeze(1)).squeeze(-1)[0]
                keep = probs >= 0.5
                if not keep.any():
                    continue
                k_idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
                if len(k_idx) > 25:
                    k_idx = k_idx[torch.topk(probs[k_idx], 25).indices]
                eh, ew = int(entry["height"]), int(entry["width"])
                m_raw = ot["pred_masks"][0, k_idx].float().unsqueeze(1)
                m_up = (F.interpolate(m_raw, size=(eh, ew), mode="bilinear", align_corners=False).squeeze(1) > 0.0).cpu().numpy()
                for j, qi in enumerate(k_idx.tolist()):
                    rle = mask_utils.encode(np.asfortranarray(m_up[j].astype(np.uint8)))
                    rle["counts"] = rle["counts"].decode("utf-8")
                    bbox_py = [float(v) for v in mask_utils.toBbox(rle).tolist()]
                    preds.append({
                        "image_id": entry["id"],
                        "category_id": 1,
                        "bbox": bbox_py,
                        "segmentation": rle,
                        "score": float(probs[qi].item()),
                    })

    tmp_gts = []
    for p in gt_paths_orig:
        j = json.loads(p.read_text())
        j["images"] = [im for im in j["images"] if im["file_name"] in chosen_set]
        ids = {im["id"] for im in j["images"]}
        j["annotations"] = [a for a in j["annotations"] if a["image_id"] in ids]
        tf = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        json.dump(j, tf)
        tf.close()
        tmp_gts.append(tf.name)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as pf:
        json.dump(preds, pf)
        pred_file = pf.name
    try:
        ev = CGF1Evaluator(gt_path=tmp_gts, iou_type="segm", verbose=False)
        res = ev.evaluate(pred_file)
    finally:
        os.unlink(pred_file)
        for g in tmp_gts:
            os.unlink(g)
    return {
        "n_unique_imgs": len(chosen_files),
        "n_preds": len(preds),
        "cgF1": round(res.get("cgF1_eval_segm_cgF1", 0.0) * 100.0, 2),
        "cgF1_50": round(res.get("cgF1_eval_segm_cgF1@0.5", 0.0) * 100.0, 2),
        "pos_macro_F1": round(res.get("cgF1_eval_segm_positive_macro_F1", 0.0) * 100.0, 2),
        "IL_MCC": round(res.get("cgF1_eval_segm_IL_MCC", 0.0) * 100.0, 2),
        "IL_FPR": round(res.get("cgF1_eval_segm_IL_FPR", 0.0) * 100.0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=DEFAULT_REPOS_DIR)
    parser.add_argument("--stage2b_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/v2/v2_stage2_vision_detr.pt"))
    parser.add_argument("--v2_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/v2/v2_unified_896_bf16.pt"))
    parser.add_argument("--v1_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/unified_efficientvit_sam3_bf16.pt"))
    parser.add_argument("--saco_dir", type=str, default=os.path.join(DEFAULT_DATA_DIR, "datasets/saco_gold"))
    parser.add_argument("--out_json", type=str, default=os.path.join(DEFAULT_DATA_DIR, "results/diag_v2_rec_vs_loc.json"))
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

    def _load_v2(path: str) -> tuple[UnifiedV2Model, dict]:
        evit = create_efficientvit_sam_model("efficientvit-sam-l1", pretrained=False)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = UnifiedV2Model(
            evit, img_size=896,
            num_enc_layers=int(ck.get("num_enc_layers", 6)),
            num_dec_layers=int(ck.get("num_dec_layers", 6)),
            text_rank=192, text_layers=12, repos_dir=args.repos_dir,
        )
        m.load_state_dict(ck["state_dict"], strict=True)
        return m.to(device).eval(), ck["state_dict"]

    model_s2b, sd_s2b = _load_v2(args.stage2b_ckpt)
    model_v2, sd_v2 = _load_v2(args.v2_ckpt)

    # 1. Checkpoint identity check
    max_diff_enc = max(
        float((sd_s2b[k].float() - sd_v2[k].float()).abs().max().item())
        for k in sd_s2b if k.startswith("image_encoder.") and sd_s2b[k].is_floating_point()
    )
    max_diff_p2 = float((sd_s2b["neck.out_p2.weight"].float() - sd_v2["neck.out_p2.weight"].float()).abs().max().item())

    coco_gt = COCO(str(data_dir / "datasets" / "annotations" / "instances_val2017.json"))
    cats = coco_gt.loadCats(coco_gt.getCatIds())
    cat_names = [c["name"] for c in cats]
    cat_by_id = {c["id"]: c["name"] for c in cats}
    all_img_ids = sorted(coco_gt.getImgIds())
    img_ids_100 = all_img_ids[:100]
    img_ids_500 = all_img_ids[:500]
    img_ids_dev = all_img_ids[4500:4560]  # Disjoint calibration dev split!
    reader = LazyZipReader(str(data_dir / "datasets" / "val2017.zip"))

    with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
        t_txt = {c: sam3.backbone.forward_text([c], device=device) for c in cat_names}
        tok_all = tokenizer(cat_names, context_length=32).to(device)
        sf_all, sm_all = model_v2.text_encoder.forward_tokens(tok_all)
        s_txt = {c: (sf_all[:, i : i + 1], sm_all[i : i + 1]) for i, c in enumerate(cat_names)}

    # Fit post-hoc logit affine calibration on disjoint val_dev [4500:4560]
    rng_dev = random.Random(123)
    dev_zp, dev_tp, dev_zc, dev_tc = [], [], [], []
    for img_id in img_ids_dev:
        im_info = coco_gt.loadImgs([img_id])[0]
        anns = [a for a in coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[img_id])) if a.get("iscrowd", 0) == 0]
        if not anns:
            continue
        present = list(dict.fromkeys(cat_by_id[a["category_id"]] for a in anns))[:3]
        absent = rng_dev.sample([c for c in cat_names if c not in present], k=3)
        rgb = reader.read_rgb(f"val2017/{im_info['file_name']}")
        lb_rgb, _, _ = letterbox_rgb(rgb, img_size=896)
        x_s, _, _ = preprocess_letterbox(rgb, img_size=896)
        x_s = x_s.unsqueeze(0).to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
            fpn_t72 = proc.set_image(Image.fromarray(lb_rgb))["backbone_out"]["backbone_fpn"][-1]
            fpn_s, _, _ = model_v2.encode_vision(x_s)
            prompts = present + absent
            lf = torch.cat([s_txt[p][0] for p in prompts], dim=1)
            lm = torch.cat([s_txt[p][1] for p in prompts], dim=0)
            out_s, _ = model_v2.forward_grounding(fpn_s, lf, lm)
            for bi, p in enumerate(prompts):
                prob_t, _, pres_t = run_grounding_on_fpn(sam3, proc, fpn_t72, t_txt[p])
                dev_zp.append(float(out_s["presence_logit_dec"][bi, 0].float().item()))
                dev_tp.append(float(pres_t))
                if pres_t > 0.5:
                    # Compare top-5 conditional logits vs top-5 teacher conditional probabilities
                    top_s = out_s["pred_logits"][bi, :, 0].float().topk(5).values
                    top_t = (prob_t / max(pres_t, 1e-3)).clamp(0.0, 1.0).topk(5).values
                    dev_zc.extend(top_s.cpu().tolist())
                    dev_tc.extend(top_t.cpu().tolist())
    cal = fit_logit_calibration(dev_zp, dev_tp, dev_zc, dev_tc)
    print("Disjoint val_dev logit calibration:", cal, flush=True)

    # 2. Recognition vs. Localization decomposition on COCO-100 (+ Stage 2B checkpoint identity mIoU)
    rng = random.Random(42)
    modes = ("normal_student", "teacher_presence", "oracle_box_ranking", "best_box_200", "calibrated_student")
    coco_rec = {m: {"pos_iou": [], "pos_hit50": [], "neg_fp35": []} for m in modes}
    s2b_pos_ious = []
    for img_id in img_ids_100:
        im_info = coco_gt.loadImgs([img_id])[0]
        anns = [a for a in coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[img_id])) if a.get("iscrowd", 0) == 0]
        if not anns:
            continue
        gt_by_cat: dict[str, list[dict]] = {}
        for a in anns:
            gt_by_cat.setdefault(cat_by_id[a["category_id"]], []).append(a)
        pos_cats = list(gt_by_cat.keys())[:3]
        neg_cats = rng.sample([c for c in cat_names if c not in gt_by_cat], k=3)
        rgb = reader.read_rgb(f"val2017/{im_info['file_name']}")
        h, w = rgb.shape[:2]
        lb_rgb, (nh, nw), _ = letterbox_rgb(rgb, img_size=896)
        x_s, _, _ = preprocess_letterbox(rgb, img_size=896)
        x_s = x_s.unsqueeze(0).to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
            fpn_t72 = proc.set_image(Image.fromarray(lb_rgb))["backbone_out"]["backbone_fpn"][-1]
            fpn_s, _, _ = model_v2.encode_vision(x_s)
            fpn_s2b, _, _ = model_s2b.encode_vision(x_s)
            prompts = pos_cats + neg_cats
            lf = torch.cat([s_txt[p][0] for p in prompts], dim=1)
            lm = torch.cat([s_txt[p][1] for p in prompts], dim=0)
            out_s, _ = model_v2.forward_grounding(fpn_s, lf, lm)
            out_s2b, _ = model_s2b.forward_grounding(fpn_s2b, lf[:, :len(pos_cats)], lm[:len(pos_cats)])

            zp = out_s["presence_logit_dec"].float()
            zc = out_s["pred_logits"].float().squeeze(-1)
            ps = torch.sigmoid(zp)
            cs = torch.sigmoid(zc)
            bs_norm = (out_s["pred_boxes_xyxy"].float() if "pred_boxes_xyxy" in out_s else box_cxcywh_to_xyxy(out_s["pred_boxes"].float())).clamp(0.0, 1.0)

            p_s2b = (torch.sigmoid(out_s2b["pred_logits"].float()) * torch.sigmoid(out_s2b["presence_logit_dec"].float()).unsqueeze(1)).squeeze(-1)
            b_s2b = (out_s2b["pred_boxes_xyxy"].float() if "pred_boxes_xyxy" in out_s2b else box_cxcywh_to_xyxy(out_s2b["pred_boxes"].float())).clamp(0.0, 1.0)

            for bi, p in enumerate(prompts):
                _, _, pres_t = run_grounding_on_fpn(sam3, proc, fpn_t72, t_txt[p])
                p_norm = (ps[bi] * cs[bi])
                p_tpres = (float(pres_t) * cs[bi])
                p_cal = torch.sigmoid(cal["a_pres"] * zp[bi] + cal["b_pres"]) * torch.sigmoid(cal["a_cond"] * zc[bi] + cal["b_cond"])
                b_orig = box_lb_to_orig_xyxy(bs_norm[bi], nh, nw, h, w)
                if bi < len(pos_cats):
                    gt_boxes = [a["bbox"] for a in gt_by_cat[p]]
                    all_ious = boxes_xyxy_to_gt_ious(b_orig, gt_boxes)
                    # Stage 2B checkpoint verification
                    k2b = p_s2b[bi] > 0.35
                    s2b_pos_ious.append(box_iou_max(box_lb_to_orig_xyxy(b_s2b[bi, k2b], nh, nw, h, w) if k2b.any() else np.zeros((0, 4)), gt_boxes))

                    # 1. Normal student
                    k = p_norm > 0.35
                    i_norm = float(all_ious[k.cpu().numpy()].max()) if k.any() else 0.0
                    # 2. Teacher presence
                    kt = p_tpres > 0.35
                    i_tpres = float(all_ious[kt.cpu().numpy()].max()) if kt.any() else 0.0
                    # 3. Oracle box ranking (keep top-K count if student passes gate, else 0 -> tests conditional ranking!)
                    k_cnt = int(k.sum().item())
                    i_orac = float(np.sort(all_ious)[-k_cnt:].max()) if k_cnt > 0 else 0.0
                    # 4. Best box ignoring confidence completely across all 200 queries
                    i_best200 = float(all_ious.max()) if len(all_ious) > 0 else 0.0
                    # 5. Calibrated student
                    kc = p_cal > 0.35
                    i_cal = float(all_ious[kc.cpu().numpy()].max()) if kc.any() else 0.0

                    for m, val in (
                        ("normal_student", i_norm),
                        ("teacher_presence", i_tpres),
                        ("oracle_box_ranking", i_orac),
                        ("best_box_200", i_best200),
                        ("calibrated_student", i_cal),
                    ):
                        coco_rec[m]["pos_iou"].append(val)
                        coco_rec[m]["pos_hit50"].append(1.0 if val >= 0.5 else 0.0)
                else:
                    coco_rec["normal_student"]["neg_fp35"].append(1.0 if (p_norm > 0.35).any().item() else 0.0)
                    coco_rec["teacher_presence"]["neg_fp35"].append(1.0 if (p_tpres > 0.35).any().item() else 0.0)
                    coco_rec["calibrated_student"]["neg_fp35"].append(1.0 if (p_cal > 0.35).any().item() else 0.0)

    # 2B. Recognition vs. Localization on LVIS-Rare (exact same n=81 images as v2_diag_complete.py)
    lvis_path = data_dir / "datasets" / "annotations" / "lvis_v1_val.json"
    lvis_rec = {m: {"iou": [], "hit50": []} for m in modes}
    if lvis_path.exists():
        lvis = json.loads(lvis_path.read_text())
        cat_lvis = {c["id"]: c for c in lvis["categories"]}
        rare_anns = defaultdict(lambda: defaultdict(list))
        for a in lvis["annotations"]:
            if cat_lvis[a["category_id"]].get("frequency") == "r":
                rare_anns[a["image_id"]][a["category_id"]].append(a["bbox"])
        rare_imgs = [im for im in lvis["images"] if rare_anns[im["id"]]][:80]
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
            x_s, _, _ = preprocess_letterbox(rgb, img_size=896)
            x_s = x_s.unsqueeze(0).to(device)
            with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                fpn_t72 = proc.set_image(Image.fromarray(lb_rgb))["backbone_out"]["backbone_fpn"][-1]
                fpn_s, _, _ = model_v2.encode_vision(x_s)
                for cid, gt_boxes in list(rare_anns[im["id"]].items())[:2]:
                    cname = cat_lvis[cid]["name"].replace("_", " ")
                    tt = sam3.backbone.forward_text([cname], device=device)
                    _, _, pres_t = run_grounding_on_fpn(sam3, proc, fpn_t72, tt)
                    tok = tokenizer([cname], context_length=32).to(device)
                    sf, sm = model_v2.text_encoder.forward_tokens(tok)
                    out_s, _ = model_v2.forward_grounding(fpn_s, sf, sm)
                    zp = out_s["presence_logit_dec"][0].float()
                    zc = out_s["pred_logits"][0, :, 0].float()
                    ps = torch.sigmoid(zp)
                    cs = torch.sigmoid(zc)
                    bs_norm = (out_s["pred_boxes_xyxy"][0].float() if "pred_boxes_xyxy" in out_s else box_cxcywh_to_xyxy(out_s["pred_boxes"][0].float())).clamp(0.0, 1.0)
                    b_orig = box_lb_to_orig_xyxy(bs_norm, nh, nw, h, w)
                    all_ious = boxes_xyxy_to_gt_ious(b_orig, gt_boxes)

                    p_norm = ps * cs
                    p_tpres = float(pres_t) * cs
                    p_cal = torch.sigmoid(cal["a_pres"] * zp + cal["b_pres"]) * torch.sigmoid(cal["a_cond"] * zc + cal["b_cond"])

                    k = p_norm > 0.25
                    i_norm = float(all_ious[k.cpu().numpy()].max()) if k.any() else 0.0
                    kt = p_tpres > 0.25
                    i_tpres = float(all_ious[kt.cpu().numpy()].max()) if kt.any() else 0.0
                    k_cnt = int(k.sum().item())
                    i_orac = float(np.sort(all_ious)[-k_cnt:].max()) if k_cnt > 0 else 0.0
                    i_best200 = float(all_ious.max()) if len(all_ious) > 0 else 0.0
                    kc = p_cal > 0.25
                    i_cal = float(all_ious[kc.cpu().numpy()].max()) if kc.any() else 0.0

                    for m, val in (
                        ("normal_student", i_norm),
                        ("teacher_presence", i_tpres),
                        ("oracle_box_ranking", i_orac),
                        ("best_box_200", i_best200),
                        ("calibrated_student", i_cal),
                    ):
                        lvis_rec[m]["iou"].append(val)
                        lvis_rec[m]["hit50"].append(1.0 if val >= 0.5 else 0.0)

    # 3. Matched 500-image & 100-image COCO det AP (score > 0.25 vs. threshold-free ranked top-100/img)
    preds_500_t25, preds_500_ranked, preds_100_t25, preds_100_ranked = [], [], [], []
    set_100 = set(img_ids_100)
    for img_id in img_ids_500:
        im_info = coco_gt.loadImgs([img_id])[0]
        rgb = reader.read_rgb(f"val2017/{im_info['file_name']}")
        h, w = rgb.shape[:2]
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=896)
        x_s = x_s.unsqueeze(0).to(device)
        img_cand_ranked = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
            fpn_v2, _, _ = model_v2.encode_vision(x_s)
            for s in range(0, len(cats), 16):
                e = min(len(cats), s + 16)
                out_v2, _ = model_v2.forward_grounding(fpn_v2, sf_all[:, s:e], sm_all[s:e])
                pv2 = (out_v2["pred_logits"].float().sigmoid() * out_v2["presence_logit_dec"].float().sigmoid().unsqueeze(1)).squeeze(-1)
                bv2 = (out_v2["pred_boxes_xyxy"].float() if "pred_boxes_xyxy" in out_v2 else box_cxcywh_to_xyxy(out_v2["pred_boxes"].float())).clamp(0.0, 1.0)
                for bi in range(e - s):
                    cid = cats[s + bi]["id"]
                    top_v, top_i = torch.topk(pv2[bi], k=5)
                    b_np = box_lb_to_orig_xyxy(bv2[bi, top_i], nh, nw, h, w)
                    for j in range(5):
                        sc = float(top_v[j].item())
                        x1, y1, x2, y2 = b_np[j].tolist()
                        box_xywh = [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]
                        img_cand_ranked.append((sc, cid, box_xywh))
                        if sc > 0.25:
                            d = {"image_id": img_id, "category_id": cid, "bbox": box_xywh, "score": sc}
                            preds_500_t25.append(d)
                            if img_id in set_100:
                                preds_100_t25.append(d)
        img_cand_ranked.sort(key=lambda z: z[0], reverse=True)
        for sc, cid, box_xywh in img_cand_ranked[:100]:
            d = {"image_id": img_id, "category_id": cid, "bbox": box_xywh, "score": sc}
            preds_500_ranked.append(d)
            if img_id in set_100:
                preds_100_ranked.append(d)

    # 4. Apples-to-apples V100 latency for v1 (768^2) if checkpoint exists
    v1_latency = {}
    if Path(args.v1_ckpt).exists():
        from predictor import UnifiedSAM3Predictor

        def _bench(fn, n=20):
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n):
                fn()
            torch.cuda.synchronize()
            return round((time.perf_counter() - t0) * 1000.0 / n, 2)

        v1_pred = UnifiedSAM3Predictor.from_pretrained(args.v1_ckpt, repos_dir=args.repos_dir, device=device)
        dummy_rgb = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        v1_pred.set_image(dummy_rgb)
        v1_vis = _bench(lambda: v1_pred.set_image(dummy_rgb), n=20)
        v1_pt = _bench(lambda: v1_pred.predict_points(np.array([[320.0, 240.0]], dtype=np.float32), np.array([1], dtype=np.int64)), n=20)
        v1_txt = _bench(lambda: v1_pred.predict_text(["person"]), n=20)
        v1_latency = {
            "device": torch.cuda.get_device_name(0),
            "vision_ms": v1_vis,
            "interactive_dec_ms": v1_pt,
            "text_end_to_end_cached_vision_ms": v1_txt,
            "interactive_total_ms": round(v1_vis + v1_pt, 2),
            "text_total_ms": round(v1_vis + v1_txt, 2),
        }
        del v1_pred
        torch.cuda.empty_cache()

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Save core diagnostics BEFORE SA-Co splits so nothing is ever lost
    out = {
        "checkpoint_identity": {
            "stage2b_ckpt": args.stage2b_ckpt,
            "v2_ckpt": args.v2_ckpt,
            "max_abs_diff_image_encoder": round(max_diff_enc, 5),
            "max_abs_diff_neck_out_p2": round(max_diff_p2, 5),
            "stage2b_coco100_pos_mIoU": round(float(np.mean(s2b_pos_ious)) * 100.0, 2) if s2b_pos_ious else 0.0,
        },
        "val_dev_logit_calibration": cal,
        "coco_100_rec_vs_loc": {
            m: {
                "pos_mIoU": round(float(np.mean(v["pos_iou"])) * 100.0, 2),
                "pos_recall50": round(float(np.mean(v["pos_hit50"])) * 100.0, 2),
                "neg_fp_rate35": round(float(np.mean(v["neg_fp35"])) * 100.0, 2) if v["neg_fp35"] else None,
            }
            for m, v in coco_rec.items()
        },
        "lvis_rare_rec_vs_loc": {
            m: {
                "n": len(v["iou"]),
                "rare_mIoU": round(float(np.mean(v["iou"])) * 100.0, 2) if v["iou"] else 0.0,
                "rare_recall50": round(float(np.mean(v["hit50"])) * 100.0, 2) if v["hit50"] else 0.0,
            }
            for m, v in lvis_rec.items()
        },
        "matched_coco_det_ap": {
            "coco_100_thresh25": eval_coco_det_ap(coco_gt, preds_100_t25, img_ids_100),
            "coco_100_ranked_top100": eval_coco_det_ap(coco_gt, preds_100_ranked, img_ids_100),
            "coco_500_thresh25": eval_coco_det_ap(coco_gt, preds_500_t25, img_ids_500),
            "coco_500_ranked_top100": eval_coco_det_ap(coco_gt, preds_500_ranked, img_ids_500),
        },
        "v1_v100_latency": v1_latency,
        "saco_gold_baseline": {},
    }
    out_p.write_text(json.dumps(out, indent=2))
    print("CORE DIAGNOSTICS SAVED:", json.dumps(out, indent=2), flush=True)

    # 5. Baseline SA-Co/Gold (sa1b_test, attributes_test, metaclip_test) + F_fused ON vs OFF
    saco_res = {}
    saco_dir = Path(args.saco_dir)
    if (saco_dir / "annotations").exists():
        for split_name, img_sub in (("sa1b_test", "sa1b"), ("attributes_test", "metaclip"), ("metaclip_test", "metaclip")):
            if not (saco_dir / "annotations" / f"{split_name}_a.json").exists():
                continue
            r_on = eval_saco_split_v2(model_v2, tokenizer, saco_dir, split_name, img_sub, device, amp_dtype, use_fused=True, cal=None)
            r_cal = eval_saco_split_v2(model_v2, tokenizer, saco_dir, split_name, img_sub, device, amp_dtype, use_fused=True, cal=cal)
            entry = {"v2_fused_on": r_on, "v2_calibrated": r_cal}
            if split_name in ("metaclip_test", "attributes_test"):
                entry["v2_fused_off"] = eval_saco_split_v2(model_v2, tokenizer, saco_dir, split_name, img_sub, device, amp_dtype, use_fused=False, cal=None)
            entry["sam3_teacher_ref40"] = eval_saco_split_teacher(sam3, proc, saco_dir, split_name, img_sub, device, amp_dtype, max_unique_imgs=40)
            saco_res[split_name] = entry
            out["saco_gold_baseline"] = saco_res
            out_p.write_text(json.dumps(out, indent=2))
            print(f"SA-Co {split_name}:", json.dumps(entry), flush=True)

    print("ALL STEP 1 DIAGNOSTICS COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
