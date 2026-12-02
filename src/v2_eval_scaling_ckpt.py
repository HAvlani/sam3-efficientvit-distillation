"""Standardized `val_dev` checkpoint evaluator for Stage 2B grounding ablations and scaling.
Strictly disjoint from held-out `test_report` (`val2017[:500]`, `sa1b_test[:200]`, LVIS `[:250]`):
  - COCO `val_dev`: `sorted(val2017)[4500:4600]` (grounding mIoU, neg FP, ranked det AP, 1-box exemplar mIoU)
  - LVIS Rare `val_dev`: up to 80 LVIS Rare images outside `val2017[:500]`
  - SA-Co `sa1b_dev`: 50 unique images `[200:250]` (`cgF1`, `IL_MCC`, `IL_FPR`)
  - Interactive feature retention probe: swaps reference decoder heads onto the candidate trunk (`100` instances).
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from pycocotools.coco import COCO

from datasets_zip import LazyZipReader
from models_wrapper import ensure_repo_paths
from v2_diag_rec_vs_loc import boxes_xyxy_to_gt_ious, eval_coco_det_ap, eval_saco_split_v2
from v2_eval_and_export import eval_interactive_coco
from v2_model import (
    AUTO_DATA_DIR,
    AUTO_REPOS_DIR,
    boxes_lb_to_orig_xyxy,
    build_sam3_tokenizer,
    load_efficientvit_sam3,
    preprocess_letterbox,
    unpack_grounding_outputs,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=AUTO_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=AUTO_REPOS_DIR)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--decoder_ref_ckpt", type=str, default="", help="Optional decoder ckpt to swap onto Stage-2-only trunks")
    parser.add_argument("--saco_dir", type=str, default=os.path.join(AUTO_DATA_DIR, "datasets/saco_gold"))
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--out_json", type=str, default=os.path.join(AUTO_DATA_DIR, "results/scaling_grounding.json"))
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    data_dir = Path(args.data_dir)
    os.environ["HF_HOME"] = str(data_dir / "checkpoints" / "openclip_cache")
    ensure_repo_paths(args.repos_dir)

    device = "cuda"
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = build_sam3_tokenizer(args.repos_dir)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = dict(ck["state_dict"])
    if args.decoder_ref_ckpt and Path(args.decoder_ref_ckpt).exists() and Path(args.decoder_ref_ckpt).resolve() != Path(args.ckpt).resolve():
        ref_sd = torch.load(args.decoder_ref_ckpt, map_location="cpu", weights_only=False)["state_dict"]
        for k, v in ref_sd.items():
            if k.startswith(("mask_decoder.", "prompt_encoder.", "query_to_mask_proj.", "query_mask_mlp.", "fusion_to_mask.", "fusion_gate", "query_spatial_proj.", "query_spatial_gate", "neck.int_proj.", "neck.lat_s1.", "neck.top_p1.", "neck.norm_p1.", "neck.hr1.", "neck.lat_s0.", "neck.top_p0.", "neck.norm_p0.", "neck.hr0.", "neck.s0_edge.")):
                sd[k] = v

    model, _ = load_efficientvit_sam3(args.ckpt, repos_dir=args.repos_dir, device=device, eval_mode=True, state_dict_override=sd)

    coco_gt = COCO(str(data_dir / "datasets" / "annotations" / "instances_val2017.json"))
    cats = coco_gt.loadCats(coco_gt.getCatIds())
    cat_names = [c["name"] for c in cats]
    cat_by_id = {c["id"]: c["name"] for c in cats}
    all_ids = sorted(coco_gt.getImgIds())
    test_500_files = {coco_gt.loadImgs([i])[0]["file_name"] for i in all_ids[:500]}
    dev_ids = all_ids[4500:4600]
    reader = LazyZipReader(str(data_dir / "datasets" / "val2017.zip"))

    with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
        tok_all = tokenizer(cat_names, context_length=32).to(device)
        sf_all, sm_all = model.text_encoder.forward_tokens(tok_all)
        tok_vis = tokenizer(["visual"], context_length=32).to(device)
        vf, vm = model.text_encoder.forward_tokens(tok_vis)

    rng = random.Random(77)
    pos_ious, pos_hit50, pos_pres, neg_fp35, neg_pres, ex_box_ious = [], [], [], [], [], []
    det_preds_ranked, det_preds_nms80 = [], []
    import torchvision

    for img_id in dev_ids:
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
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=896)
        x_s = x_s.unsqueeze(0).to(device)

        img_cand, img_cand_nms = [], []
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
            fpn2, _, _ = model.encode_vision(x_s)
            for s in range(0, len(cats), 16):
                e = min(len(cats), s + 16)
                out, _ = model.forward_grounding(fpn2, sf_all[:, s:e], sm_all[s:e])
                pres, _, probs, bx = unpack_grounding_outputs(out)
                for bi in range(e - s):
                    cname = cats[s + bi]["name"]
                    cid = cats[s + bi]["id"]
                    top_v, top_i = torch.topk(probs[bi], k=20)
                    b_top = boxes_lb_to_orig_xyxy(bx[bi, top_i], nh, nw, h, w)
                    for j in range(20):
                        x1, y1, x2, y2 = b_top[j].tolist()
                        img_cand.append((float(top_v[j].item()), cid, [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]))
                    kept_nms = torchvision.ops.nms(bx[bi, top_i], top_v, 0.80)
                    for j in kept_nms.tolist():
                        x1, y1, x2, y2 = b_top[j].tolist()
                        img_cand_nms.append((float(top_v[j].item()), cid, [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]))
                    if cname in pos_cats:
                        k = probs[bi] > 0.35
                        b_k = boxes_lb_to_orig_xyxy(bx[bi, k], nh, nw, h, w) if k.any() else np.zeros((0, 4))
                        iou = float(boxes_xyxy_to_gt_ious(b_k, [a["bbox"] for a in gt_by_cat[cname]]).max()) if len(b_k) > 0 else 0.0
                        pos_ious.append(iou)
                        pos_hit50.append(1.0 if iou >= 0.5 else 0.0)
                        pos_pres.append(float(pres[bi].item()))
                    elif cname in neg_cats:
                        neg_fp35.append(1.0 if (probs[bi] > 0.35).any().item() else 0.0)
                        neg_pres.append(float(pres[bi].item()))

            a0 = anns[0]
            sx, sy = float(nw) / max(1, w), float(nh) / max(1, h)
            gx, gy, gw, gh = a0["bbox"]
            ex_box = torch.tensor([[[(gx + 0.5 * gw) * sx / 896.0, (gy + 0.5 * gh) * sy / 896.0, max(1e-3, gw * sx / 896.0), max(1e-3, gh * sy / 896.0)]]], device=device)
            oe, _ = model.forward_grounding(fpn2, vf, vm, boxes_cxcywh=ex_box, box_labels=torch.ones((1, 1), dtype=torch.long, device=device))
            _, _, pe_all, bxe_all = unpack_grounding_outputs(oe)
            pe, bxe = pe_all[0], bxe_all[0]
            ke = pe > 0.30
            same_gt = [a["bbox"] for a in anns if a["category_id"] == a0["category_id"]]
            b_ex = boxes_lb_to_orig_xyxy(bxe[ke], nh, nw, h, w) if ke.any() else np.zeros((0, 4))
            ex_box_ious.append(float(boxes_xyxy_to_gt_ious(b_ex, same_gt).max()) if len(b_ex) > 0 else 0.0)

        img_cand.sort(key=lambda z: z[0], reverse=True)
        for sc, cid, bbox in img_cand[:100]:
            det_preds_ranked.append({"image_id": img_id, "category_id": cid, "bbox": bbox, "score": sc})
        img_cand_nms.sort(key=lambda z: z[0], reverse=True)
        for sc, cid, bbox in img_cand_nms[:100]:
            det_preds_nms80.append({"image_id": img_id, "category_id": cid, "bbox": bbox, "score": sc})

    lvis_dev_res = {}
    lvis_path = data_dir / "datasets" / "annotations" / "lvis_v1_val.json"
    if lvis_path.exists():
        lvis = json.loads(lvis_path.read_text())
        cat_lvis = {c["id"]: c for c in lvis["categories"]}
        rare_anns = defaultdict(lambda: defaultdict(list))
        for a in lvis["annotations"]:
            if cat_lvis[a["category_id"]].get("frequency") == "r":
                rare_anns[a["image_id"]][a["category_id"]].append(a["bbox"])
        rare_imgs = [im for im in lvis["images"] if rare_anns[im["id"]] and im.get("coco_url", "").split("/")[-1] not in test_500_files][:80]
        r_ious, r_hit50, r_pres = [], [], []
        for im in rare_imgs:
            fname = im.get("coco_url", "").split("/")[-1]
            try:
                rgb = reader.read_rgb(f"val2017/{fname}")
            except Exception:
                continue
            h, w = rgb.shape[:2]
            x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=896)
            x_s = x_s.unsqueeze(0).to(device)
            with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                fpn2, _, _ = model.encode_vision(x_s)
                cids = list(rare_anns[im["id"]].keys())[:2]
                names = [cat_lvis[c]["name"].replace("_", " ") for c in cids]
                tok = tokenizer(names, context_length=32).to(device)
                lf, lm = model.text_encoder.forward_tokens(tok)
                out, _ = model.forward_grounding(fpn2, lf, lm)
                pres, _, probs, bx = unpack_grounding_outputs(out)
                for bi, cid in enumerate(cids):
                    k = probs[bi] > 0.25
                    b_k = boxes_lb_to_orig_xyxy(bx[bi, k], nh, nw, h, w) if k.any() else np.zeros((0, 4))
                    iou = float(boxes_xyxy_to_gt_ious(b_k, rare_anns[im["id"]][cid]).max()) if len(b_k) > 0 else 0.0
                    r_ious.append(iou)
                    r_hit50.append(1.0 if iou >= 0.5 else 0.0)
                    r_pres.append(float(pres[bi].item()))
        lvis_dev_res = {
            "n": len(r_ious),
            "rare_mIoU": round(float(np.mean(r_ious)) * 100.0, 2) if r_ious else 0.0,
            "rare_recall50": round(float(np.mean(r_hit50)) * 100.0, 2) if r_hit50 else 0.0,
            "rare_pres": round(float(np.mean(r_pres)), 3) if r_pres else 0.0,
        }

    saco_dev_res = {}
    saco_dir = Path(args.saco_dir)
    if (saco_dir / "annotations" / "sa1b_dev_a.json").exists():
        saco_dev_res = eval_saco_split_v2(
            model, tokenizer, saco_dir, "sa1b_dev", "sa1b", device, amp_dtype,
            use_fused=True, cal=None, eval_thresholds=(0.30, 0.35, 0.40, 0.45, 0.50),
        )

    int_probe = eval_interactive_coco(model, coco_gt, reader, dev_ids, device, amp_dtype, max_instances=100)

    entry = {
        "ckpt": args.ckpt,
        "coco_dev_100": {
            "pos_mIoU": round(float(np.mean(pos_ious)) * 100.0, 2) if pos_ious else 0.0,
            "pos_recall50": round(float(np.mean(pos_hit50)) * 100.0, 2) if pos_hit50 else 0.0,
            "pos_pres": round(float(np.mean(pos_pres)), 3) if pos_pres else 0.0,
            "neg_fp_rate35": round(float(np.mean(neg_fp35)) * 100.0, 2) if neg_fp35 else 0.0,
            "neg_pres": round(float(np.mean(neg_pres)), 3) if neg_pres else 0.0,
            "ranked_det_AP": eval_coco_det_ap(coco_gt, det_preds_ranked, dev_ids),
            "ranked_det_AP_nms80": eval_coco_det_ap(coco_gt, det_preds_nms80, dev_ids),
            "exemplar_box_mIoU": round(float(np.mean(ex_box_ious)) * 100.0, 2) if ex_box_ious else 0.0,
        },
        "lvis_rare_dev": lvis_dev_res,
        "saco_sa1b_dev": saco_dev_res,
        "interactive_probe_dev": int_probe,
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(out_p.read_text()) if out_p.exists() else {}
    existing[args.tag] = entry
    out_p.write_text(json.dumps(existing, indent=2))
    print(f"=== {args.tag} ===", flush=True)
    print(json.dumps(entry, indent=2), flush=True)


if __name__ == "__main__":
    main()
