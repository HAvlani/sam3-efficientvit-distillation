"""Fast 5-Minute Isolation Diagnostic on ORCD (`diag_exemplar_and_unification.py`):
Decomposes every single factor behind:
  1. Zero-shot 1-box Visual-Exemplar Discovery (`54.0% -> 15.1%` non-seed discovery):
     - Exact SAM 3 `"visual"` control token (`512` bytes) vs. distilled `6L`/`12L` `"visual"` token
     - Hybrid FPN swapping (`fpn[2]` teacher vs. student vs. `fpn[0,1]` teacher vs. student)
     - Pairwise patch-affinity (`72x72` Gram / RoI-to-sibling cosine similarity) statistics between
       SAM 3 `fpn[2]` and student `fpn[2]`
  2. True Single-Decoder Unification (`MaskDecoder` replacing `2.3M` `segmentation_head`):
     - Decoding surviving DETR text boxes AND exemplar boxes through our clean pure-`u_T` `MaskDecoder`
       (comparing `multimask_output=False` vs `True`) vs. SAM 3's `segmentation_head`
  3. Emergent `1-Click Find-All` (`click -> MaskDecoder -> box -> geometry_encoder -> all instances`):
     - Given ONLY 1 foreground click on a single seed instance in multi-instance scenes (`count >= 2`),
       predict seed mask/box via `MaskDecoder` and discover all sibling instances in the image!
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
from PIL import Image
from tqdm import tqdm
import torch
import torch.nn.functional as F

from datasets_zip import LazyZipReader, decode_coco_ann_mask
from metrics import InteractiveClicker, compute_iou, mask_to_bbox_xyxy
from models_wrapper import ensure_repo_paths
from predictor import StandaloneCompactTextEncoder
from train_text_encoder import UNSEEN_EVAL_PHRASES, postprocess_grounding_out
from unified_student import (
    DEFAULT_DATA_DIR,
    DEFAULT_REPOS_DIR,
    UnifiedSquashPredictor,
    build_unified_student_from_ckpt,
    preprocess_image,
    reset_leaked_cuda_autocast,
)


def postprocess_detr_boxes_and_masks(out: dict[str, Any], h: int, w: int, thresh: float = 0.35):
    """Return `(union_seg_head_mask, boxes_xyxy_pixels, scores)` for surviving queries."""
    pres = out["presence_logit_dec"].float().sigmoid()
    probs = (out["pred_logits"].float().sigmoid() * pres.unsqueeze(1)).squeeze(-1)[0]
    keep = probs > thresh
    if not keep.any():
        return np.zeros((h, w), dtype=bool), np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    m_seg = (
        F.interpolate(out["pred_masks"][0, keep].unsqueeze(1).float(), (h, w), mode="bilinear", align_corners=False)
        .sigmoid()
        .gt(0.5)
        .any(0)
        .squeeze(0)
        .cpu()
        .numpy()
        .astype(bool)
    )
    # `pred_boxes` in SAM 3 grounding output — check format (`xyxy` vs `cxcywh` normalized)!
    pb = out["pred_boxes"][0, keep].float()
    scores = probs[keep].cpu().numpy()
    return m_seg, pb.detach().cpu().numpy(), scores


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    data_dir = Path(DEFAULT_DATA_DIR)
    os.environ["HF_HOME"] = str(data_dir / "checkpoints" / "openclip_cache")
    repos_dir = DEFAULT_REPOS_DIR
    ensure_repo_paths(repos_dir)

    from sam3.model.box_ops import box_cxcywh_to_xyxy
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
    reset_leaked_cuda_autocast()

    student, _ = build_unified_student_from_ckpt(
        str(data_dir / "checkpoints/unified_clean/unified_768_clean.pt"),
        str(data_dir / "checkpoints/efficientvit_sam_l1.pt"),
        repos_dir, "efficientvit-sam-l1", device,
    )
    student.eval()
    vis_pred = UnifiedSquashPredictor(student, img_size=768, device=device)

    txt_6l = StandaloneCompactTextEncoder(rank=192, num_layers=6, num_loops=1)
    txt_6l.load_state_dict(torch.load(data_dir / "checkpoints/unified_clean/text/OpenCLIP_SVD192_6L_1stg.pt", map_location="cpu", weights_only=True))
    txt_6l = txt_6l.to(device).eval()

    txt_6l_old = StandaloneCompactTextEncoder(rank=192, num_layers=6, num_loops=1)
    txt_6l_old.load_state_dict(torch.load(data_dir / "checkpoints/unified_v4/text/OpenCLIP_SVD192_6L_best.pt", map_location="cpu", weights_only=True))
    txt_6l_old = txt_6l_old.to(device).eval()

    tokenizer = sam3.backbone.language_backbone.tokenizer
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        t_vis_tok = sam3.backbone.forward_text(["visual"], device=device)
        tok_v = tokenizer(["visual"], context_length=32).to(device)
        lf_6l, lm_6l = txt_6l.forward_tokens(tok_v)
        s_vis_6l = {"language_features": lf_6l, "language_mask": lm_6l}
        lf_old, lm_old = txt_6l_old.forward_tokens(tok_v)
        s_vis_old = {"language_features": lf_old, "language_mask": lm_old}

        n_act = int((~lm_6l[0]).sum().item())
        cos_6l = F.cosine_similarity(t_vis_tok["language_features"][:n_act, 0].float(), lf_6l[:n_act, 0].float(), dim=-1).tolist()
        cos_old = F.cosine_similarity(t_vis_tok["language_features"][:n_act, 0].float(), lf_old[:n_act, 0].float(), dim=-1).tolist()
        print("Token cosines on ['visual'] | 6L_1stg:", [round(x, 4) for x in cos_6l], "| 6L_old:", [round(x, 4) for x in cos_old])

    # Check how Sam3Processor converts pred_boxes!
    import inspect
    print("=== Sam3Processor._forward_grounding source ===")
    print(inspect.getsource(proc._forward_grounding))

    ds_dir = data_dir / "datasets"
    coco_val = json.loads((ds_dir / "annotations" / "instances_val2017.json").read_text())
    c2n = {c["id"]: c["name"] for c in coco_val["categories"]}
    im2info = {im["id"]: im for im in coco_val["images"]}
    im2anns: dict[int, list[dict[str, Any]]] = {}
    for a in coco_val["annotations"]:
        if not a.get("iscrowd", 0):
            im2anns.setdefault(a["image_id"], []).append(a)

    vids = sorted(im2anns.keys())
    rng = random.Random(42)
    rng.shuffle(vids)
    eval_ids = vids[:200]  # 200 images (~580 prompts, ~250 multi-instance) for fast exact diagnosis
    reader = LazyZipReader(str(ds_dir / "val2017.zip"))

    # Pre-encode all 80 COCO categories with 6L_1stg for Single-Decoder text test
    all_cats = sorted({c["name"] for c in coco_val["categories"]})
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        tok_cats = tokenizer(all_cats, context_length=32).to(device)
        lf_c, lm_c = txt_6l.forward_tokens(tok_cats)
        cat_txt = {c: {"language_features": lf_c[:, i : i + 1], "language_mask": lm_c[i : i + 1]} for i, c in enumerate(all_cats)}

    modes = [
        "teacher_full",
        "stu_fpn_old6L_vis",
        "stu_fpn_new6L_vis",
        "stu_fpn_exact_teacher_vis",
        "hybrid_teacher_fpn2_stu_fpn01",
        "hybrid_stu_fpn2_teacher_fpn01",
        "stu_1click_find_all_exact_vis",
        "stu_single_decoder_exemplar_mmTrue",
        "stu_single_decoder_exemplar_mmFalse",
    ]
    ex_stats = {m: {0.50: {"all": [], "multi": [], "non_seed": []}, 0.35: {"all": [], "multi": [], "non_seed": []}} for m in modes}
    txt_sd_stats = {
        "seg_head": {0.50: [], 0.35: []},
        "mask_dec_mmTrue": {0.50: [], 0.35: []},
        "mask_dec_mmFalse": {0.50: [], 0.35: []},
    }
    sib_cos_t, sib_cos_s, bg_cos_t, bg_cos_s, gram_mse_list = [], [], [], [], []

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for img_id in tqdm(eval_ids, desc="Diagnostic 200 COCO"):
            rgb = reader.read_rgb(f"val2017/{im2info[img_id]['file_name']}")
            h, w = rgb.shape[:2]

            cat_insts: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = {}
            for a in im2anns[img_id]:
                m = decode_coco_ann_mask(a, h, w)
                if m is None or int(m.sum()) < 32:
                    continue
                x, y, bw, bh = a["bbox"]
                if bw < 4 or bh < 4:
                    continue
                cat_insts.setdefault(a["category_id"], []).append(
                    (int(m.sum()), m, np.array([x, y, x + bw, y + bh], dtype=np.float32))
                )
            if not cat_insts:
                continue

            stt = proc.set_image(Image.fromarray(rgb))
            t_fpn = stt["backbone_out"]["backbone_fpn"]
            t_pos = stt["backbone_out"]["vision_pos_enc"]

            vis_pred.set_image(rgb, compute_grounding=True)
            s_fpn = vis_pred.grounding_fpn
            s_pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in s_fpn]

            # Measure normalized 72x72 Gram affinity discrepancy!
            zt = F.normalize(t_fpn[-1][0].float().flatten(1), dim=0)  # (256, 5184)
            zs = F.normalize(s_fpn[-1][0].float().flatten(1), dim=0)  # (256, 5184)
            gt_gram = zt.T @ zt
            gs_gram = zs.T @ zs
            gram_mse_list.append(float(F.mse_loss(gs_gram, gt_gram).item()))

            # Single-decoder text grounding check
            bb_s_base = {"vision_features": s_fpn[-1], "vision_pos_enc": s_pos, "backbone_fpn": s_fpn}
            for cid, inst_list in cat_insts.items():
                cname = c2n[cid]
                gt_union = np.logical_or.reduce([z[1] for z in inst_list])
                out_txt = sam3.forward_grounding(
                    backbone_out={**bb_s_base, **cat_txt[cname]},
                    find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None,
                )
                pres_t = out_txt["presence_logit_dec"].float().sigmoid()
                probs_t = (out_txt["pred_logits"].float().sigmoid() * pres_t.unsqueeze(1)).squeeze(-1)[0]
                # Inspect pred_boxes range on first call: already xyxy normalized in SAM 3!
                pb_raw = out_txt["pred_boxes"][0].float()
                if pb_raw.min() < -0.05 or (pb_raw[:, 2] < pb_raw[:, 0]).any():
                    pb_xyxy_norm = box_cxcywh_to_xyxy(pb_raw)
                else:
                    pb_xyxy_norm = pb_raw
                pb_px = (pb_xyxy_norm.clamp(0.0, 1.0) * torch.tensor([w, h, w, h], device=device, dtype=torch.float32)).cpu().numpy()

                for tau in (0.50, 0.35):
                    keep = (probs_t > tau).cpu().numpy()
                    if keep.any():
                        m_sh = (
                            F.interpolate(out_txt["pred_masks"][0, probs_t > tau].unsqueeze(1).float(), (h, w), mode="bilinear", align_corners=False)
                            .sigmoid().gt(0.5).any(0).squeeze(0).cpu().numpy().astype(bool)
                        )
                        b_keep = pb_px[keep]
                        m_dt, _ = vis_pred.predict_boxes_batch(b_keep, multimask_output=True)
                        m_df, _ = vis_pred.predict_boxes_batch(b_keep, multimask_output=False)
                        u_dt = m_dt.any(axis=0)
                        u_df = m_df.any(axis=0)
                    else:
                        m_sh = u_dt = u_df = np.zeros((h, w), dtype=bool)
                    txt_sd_stats["seg_head"][tau].append(float(compute_iou(m_sh, gt_union)))
                    txt_sd_stats["mask_dec_mmTrue"][tau].append(float(compute_iou(u_dt, gt_union)))
                    txt_sd_stats["mask_dec_mmFalse"][tau].append(float(compute_iou(u_df, gt_union)))

                # Exemplar diagnostics
                inst_list.sort(key=lambda z: z[0], reverse=True)
                _, seed_mask, seed_xyxy = inst_list[0]
                is_multi = len(inst_list) >= 2
                gt_others = np.logical_or.reduce([z[1] for z in inst_list[1:]]) if is_multi else None

                if is_multi and gt_others is not None and gt_others.any():
                    sm_72 = F.interpolate(torch.from_numpy(seed_mask[None, None].astype(np.float32)).to(device), (72, 72), mode="area")[0, 0] > 0.2
                    om_72 = F.interpolate(torch.from_numpy(gt_others[None, None].astype(np.float32)).to(device), (72, 72), mode="area")[0, 0] > 0.2
                    bg_72 = ~(sm_72 | om_72)
                    if sm_72.any() and om_72.any() and bg_72.any():
                        vt_seed = F.normalize(t_fpn[-1][0, :, sm_72].float().mean(dim=-1), dim=0)
                        vs_seed = F.normalize(s_fpn[-1][0, :, sm_72].float().mean(dim=-1), dim=0)
                        vt_sib = F.normalize(t_fpn[-1][0, :, om_72].float(), dim=0)
                        vs_sib = F.normalize(s_fpn[-1][0, :, om_72].float(), dim=0)
                        vt_bg = F.normalize(t_fpn[-1][0, :, bg_72].float(), dim=0)
                        vs_bg = F.normalize(s_fpn[-1][0, :, bg_72].float(), dim=0)
                        sib_cos_t.append(float((vt_seed @ vt_sib).mean().item()))
                        sib_cos_s.append(float((vs_seed @ vs_sib).mean().item()))
                        bg_cos_t.append(float((vt_seed @ vt_bg).mean().item()))
                        bg_cos_s.append(float((vs_seed @ vs_bg).mean().item()))

                def _mk_geo(b_xyxy: np.ndarray):
                    cx = float(0.5 * (b_xyxy[0] + b_xyxy[2]) / float(w))
                    cy = float(0.5 * (b_xyxy[1] + b_xyxy[3]) / float(h))
                    bw_n = float(max(1e-4, (b_xyxy[2] - b_xyxy[0]) / float(w)))
                    bh_n = float(max(1e-4, (b_xyxy[3] - b_xyxy[1]) / float(h)))
                    g = sam3._get_dummy_prompt(num_prompts=1)
                    g.append_boxes(torch.tensor([[[cx, cy, bw_n, bh_n]]], device=device, dtype=torch.float32), torch.ones((1, 1), dtype=torch.bool, device=device))
                    return g

                geo_gt = _mk_geo(seed_xyxy)

                # 1-Click Find-All: 1 foreground click on seed_mask -> MaskDecoder -> predicted box!
                clicker = InteractiveClicker(seed_mask)
                c_pt, c_lb = clicker.make_next_click(None)
                m_1pt, _ = vis_pred.predict_points(c_pt, c_lb, multimask_output=True)
                pred_box_1pt = mask_to_bbox_xyxy(m_1pt)
                if pred_box_1pt is None:
                    x0, y0 = float(c_pt[0, 0]), float(c_pt[0, 1])
                    pred_box_1pt = np.array([max(0, x0 - 8), max(0, y0 - 8), min(w, x0 + 8), min(h, y0 + 8)], dtype=np.float32)
                geo_1pt = _mk_geo(pred_box_1pt)

                hyb_t2_fpn = [s_fpn[0], s_fpn[1], t_fpn[2]]
                hyb_s2_fpn = [t_fpn[0], t_fpn[1], s_fpn[2]]

                runs = [
                    ("teacher_full", {"vision_features": t_fpn[-1], "vision_pos_enc": t_pos, "backbone_fpn": t_fpn, **t_vis_tok}, geo_gt),
                    ("stu_fpn_old6L_vis", {**bb_s_base, **s_vis_old}, geo_gt),
                    ("stu_fpn_new6L_vis", {**bb_s_base, **s_vis_6l}, geo_gt),
                    ("stu_fpn_exact_teacher_vis", {**bb_s_base, **t_vis_tok}, geo_gt),
                    ("hybrid_teacher_fpn2_stu_fpn01", {"vision_features": t_fpn[-1], "vision_pos_enc": [s_pos[0], s_pos[1], t_pos[2]], "backbone_fpn": hyb_t2_fpn, **t_vis_tok}, geo_gt),
                    ("hybrid_stu_fpn2_teacher_fpn01", {"vision_features": s_fpn[-1], "vision_pos_enc": [t_pos[0], t_pos[1], s_pos[2]], "backbone_fpn": hyb_s2_fpn, **t_vis_tok}, geo_gt),
                    ("stu_1click_find_all_exact_vis", {**bb_s_base, **t_vis_tok}, geo_1pt),
                ]

                out_exact_s = None
                for mname, bb_d, g_in in runs:
                    out_e = sam3.forward_grounding(backbone_out=bb_d, find_input=proc.find_stage, geometric_prompt=g_in, find_target=None)
                    if mname == "stu_fpn_exact_teacher_vis":
                        out_exact_s = out_e
                    for tau in (0.50, 0.35):
                        me, _, _ = postprocess_grounding_out(out_e, h, w, thresh=tau)
                        p_m = me.any(0).squeeze(0).cpu().numpy().astype(bool) if me.numel() > 0 else np.zeros((h, w), dtype=bool)
                        ex_stats[mname][tau]["all"].append(float(compute_iou(p_m, gt_union)))
                        if is_multi and gt_others is not None and gt_others.any():
                            ex_stats[mname][tau]["multi"].append(float(compute_iou(p_m, gt_union)))
                            ex_stats[mname][tau]["non_seed"].append(float(compute_iou(p_m & (~seed_mask), gt_others)))

                # Single-decoder exemplar test on `out_exact_s`
                assert out_exact_s is not None
                pres_e = out_exact_s["presence_logit_dec"].float().sigmoid()
                probs_e = (out_exact_s["pred_logits"].float().sigmoid() * pres_e.unsqueeze(1)).squeeze(-1)[0]
                pb_eraw = out_exact_s["pred_boxes"][0].float()
                pb_enorm = box_cxcywh_to_xyxy(pb_eraw) if (pb_eraw.min() < -0.05 or (pb_eraw[:, 2] < pb_eraw[:, 0]).any()) else pb_eraw
                pb_epx = (pb_enorm.clamp(0.0, 1.0) * torch.tensor([w, h, w, h], device=device, dtype=torch.float32)).cpu().numpy()
                for tau in (0.50, 0.35):
                    ke = (probs_e > tau).cpu().numpy()
                    if ke.any():
                        be = pb_epx[ke]
                        me_t, _ = vis_pred.predict_boxes_batch(be, multimask_output=True)
                        me_f, _ = vis_pred.predict_boxes_batch(be, multimask_output=False)
                        ue_t, ue_f = me_t.any(axis=0), me_f.any(axis=0)
                    else:
                        ue_t = ue_f = np.zeros((h, w), dtype=bool)
                    for mname, um in (("stu_single_decoder_exemplar_mmTrue", ue_t), ("stu_single_decoder_exemplar_mmFalse", ue_f)):
                        ex_stats[mname][tau]["all"].append(float(compute_iou(um, gt_union)))
                        if is_multi and gt_others is not None and gt_others.any():
                            ex_stats[mname][tau]["multi"].append(float(compute_iou(um, gt_union)))
                            ex_stats[mname][tau]["non_seed"].append(float(compute_iou(um & (~seed_mask), gt_others)))

    summary = {
        "affinity_geometry_72x72": {
            "gram_mse_mean": round(float(np.mean(gram_mse_list)), 5),
            "teacher_seed_to_sibling_cos": round(float(np.mean(sib_cos_t)), 4),
            "teacher_seed_to_bg_cos": round(float(np.mean(bg_cos_t)), 4),
            "teacher_contrast_margin": round(float(np.mean(sib_cos_t) - np.mean(bg_cos_t)), 4),
            "student_seed_to_sibling_cos": round(float(np.mean(sib_cos_s)), 4),
            "student_seed_to_bg_cos": round(float(np.mean(bg_cos_s)), 4),
            "student_contrast_margin": round(float(np.mean(sib_cos_s) - np.mean(bg_cos_s)), 4),
        },
        "exemplar_modes": {
            m: {
                f"t{tau:.2f}": {
                    "all_union_mIoU": round(float(np.mean(d["all"])), 2),
                    "multi_union_mIoU": round(float(np.mean(d["multi"])), 2),
                    "non_seed_discovery_mIoU": round(float(np.mean(d["non_seed"])), 2),
                }
                for tau, d in dt.items()
            }
            for m, dt in ex_stats.items()
        },
        "single_decoder_text_200img": {
            k: {f"t{tau:.2f}": round(float(np.mean(v)), 2) for tau, v in dv.items()}
            for k, dv in txt_sd_stats.items()
        },
    }
    out_p = data_dir / "results" / "diag_exemplar_unification.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
