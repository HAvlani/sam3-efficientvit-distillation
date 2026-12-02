"""Stage 2B Functional Semantic Grounding Distillation (and Optional Readout-Only Calibration).

Trains `EfficientViT-L1 + NativeSharedFPNNeck` end-to-end through the frozen SAM 3 `6E/6D` DETR +
`SequenceGeometryEncoder` (`--readout_only` optionally calibrates only the terminal `1.31M` readout heads
`presence_token_out_norm`, `presence_token_head`, and `dot_prod_scoring` with zero vision/box drift).

Key design:
  - Decoupled SAM 3 factorized loss in logit space (`L_pres` + conditional `L_obj` + Hungarian L1/GIoU/query MSE),
  - Dense intermediate fusion-encoder KD (`--fusion_kd_weight`, `0.2x` letterbox padding weight),
  - Leak-free multi-granularity curriculum (`train2017` categories, caption-matched LVIS rare/common positives,
    caption attribute/material/part phrases, sibling hard negatives, and 1-box `"visual"` exemplar KD),
  - Pure `FP32` student forward/backward + cloned `bs=4` BN running-stat calibration at checkpoint save.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment

from datasets_zip import LazyZipReader
from models_wrapper import ensure_repo_paths
from train_text_encoder import COLORS, build_lr_lambda
from v2_model import (
    AUTO_DATA_DIR,
    AUTO_REPOS_DIR,
    build_sam3_tokenizer,
    letterbox_rgb,
    load_efficientvit_sam3,
    preprocess_letterbox,
)
from v2_train_vision_detr import feature_kd_loss

MATERIALS = [
    "wooden", "metal", "leather", "plastic", "glass", "ceramic",
    "fabric", "denim", "striped", "spotted", "silver", "golden",
]

PARTS_BY_SUPERCAT = {
    "person": ["head", "face", "hand", "arm", "leg", "shoe", "shirt", "jacket", "hair", "hat"],
    "animal": ["head", "ear", "eye", "tail", "leg", "paw", "wing", "beak", "horn", "nose"],
    "vehicle": ["wheel", "tire", "windshield", "headlight", "door", "window", "mirror", "bumper"],
    "accessory": ["handle", "strap", "zipper", "buckle", "pocket", "brim"],
    "furniture": ["leg", "backrest", "cushion", "armrest", "drawer", "tabletop"],
    "electronic": ["screen", "keyboard", "button", "cord", "handle", "lens"],
    "kitchen": ["handle", "lid", "rim", "spout", "blade", "label"],
    "food": ["slice", "crust", "stem", "peel", "topping"],
    "sports": ["handle", "wheel", "blade", "net", "rim"],
    "outdoor": ["post", "sign", "pole", "light", "roof"],
}

ATTR_WORDS = set(list(COLORS) + MATERIALS + [
    "small", "large", "big", "tall", "short", "long", "round", "square",
    "old", "new", "young", "bright", "dark", "shiny", "empty", "full", "open", "closed",
])


def extract_caption_phrases(captions: list[str], noun_vocab: set[str], rng: random.Random) -> list[str]:
    """Extract clean 2-3 word attribute/material/noun phrases from an image's `train2017` captions."""
    out = []
    for cap in captions:
        words = re.findall(r"[a-z]+", cap.lower())
        for i, w in enumerate(words):
            if w in ATTR_WORDS and i + 1 < len(words):
                nxt = words[i + 1]
                if len(nxt) >= 3 and nxt not in ("and", "the", "with", "for", "from", "that", "this", "are", "was", "has"):
                    out.append(f"{w} {nxt}")
                if i + 2 < len(words) and words[i + 2] in noun_vocab:
                    out.append(f"{w} {nxt} {words[i + 2]}")
            elif w in noun_vocab and i > 0 and words[i - 1] not in ("a", "an", "the", "of", "in", "on", "to", "at", "by", "and", "with", "is", "are"):
                out.append(f"{words[i - 1]} {w}")
    out = list(dict.fromkeys(out))
    rng.shuffle(out)
    return out


def compute_factorized_grounding_loss(
    pres_logit_s: torch.Tensor,
    cond_logit_s: torch.Tensor,
    box_s: torch.Tensor,
    hs_s: torch.Tensor | None,
    pres_t: torch.Tensor,
    cond_t: torch.Tensor,
    joint_t: torch.Tensor,
    box_t: torch.Tensor,
    hs_t: torch.Tensor | None,
    readout_only: bool = False,
) -> tuple[torch.Tensor, float, str]:
    """Decoupled SAM 3 factorized functional KD in logit space."""
    from sam3.model.box_ops import generalized_box_iou

    pt_val = float(pres_t.item())
    w_pres = (1.5 if readout_only else 2.5) if (pt_val > 0.35 or pt_val < 0.15) else 0.4
    l_pres = w_pres * F.binary_cross_entropy_with_logits(pres_logit_s, pres_t.clamp(1e-4, 1.0 - 1e-4))

    pres_s = pres_logit_s.sigmoid()
    cond_s = cond_logit_s.sigmoid()
    joint_s = (cond_s * pres_s).clamp(1e-4, 1.0 - 1e-4)
    keep = joint_t > (0.25 if readout_only else 0.30)

    if pt_val > (0.30 if readout_only else 0.35) and keep.any():
        tb = box_t[keep]
        tc = cond_t[keep].clamp(1e-4, 1.0 - 1e-4)
        tj = joint_t[keep].clamp(1e-4, 1.0 - 1e-4)
        with torch.no_grad():
            cost_l1 = torch.cdist(box_s, tb, p=1)
            cost_giou = -generalized_box_iou(box_s, tb)
            cost_cls = (cond_s.unsqueeze(1) - tc.unsqueeze(0)).abs()
            cost = ((2.0 * cost_l1 + cost_giou) if readout_only else (2.0 * cost_l1 + cost_giou + cost_cls)).cpu().numpy()
            row_ind, col_ind = linear_sum_assignment(cost)
        s_idx = torch.as_tensor(row_ind, device=box_s.device, dtype=torch.long)
        t_idx = torch.as_tensor(col_ind, device=box_s.device, dtype=torch.long)
        n_pos = max(1, len(s_idx))

        neg_mask = torch.ones_like(cond_s, dtype=torch.bool)
        neg_mask[s_idx] = False
        neg_c = cond_s[neg_mask].clamp(1e-4, 1.0 - 1e-4)
        l_neg = ((neg_c ** 2) * (-torch.log(1.0 - neg_c))).sum() / float(n_pos)

        if readout_only:
            from sam3.model.box_ops import box_iou

            with torch.no_grad():
                pair_iou, _ = box_iou(box_s[s_idx], tb[t_idx])
                diag_iou = torch.diag(pair_iou)
                good = diag_iou >= 0.25
            l_pos = F.binary_cross_entropy_with_logits(cond_logit_s[s_idx[good]], tc[t_idx[good]]) if good.any() else 0.0
            l_joint = F.binary_cross_entropy(joint_s[s_idx[good]], tj[t_idx[good]]) if good.any() else 0.0
            return l_pres + 1.5 * l_pos + 0.5 * l_joint + 0.5 * l_neg, float(joint_s[s_idx].max().item()), "pos"

        l_l1 = F.l1_loss(box_s[s_idx], tb[t_idx])
        giou_diag = torch.diag(generalized_box_iou(box_s[s_idx], tb[t_idx]))
        l_giou = (1.0 - giou_diag).mean()
        l_pos = F.binary_cross_entropy_with_logits(cond_logit_s[s_idx], tc[t_idx])
        l_query = F.mse_loss(hs_s[s_idx].float(), hs_t[keep][t_idx].float()) if (hs_s is not None and hs_t is not None) else 0.0
        l_obj = 2.0 * l_l1 + 1.0 * l_giou + 1.5 * l_pos + 0.5 * l_neg + 0.5 * l_query
        return l_pres + pt_val * l_obj, float(joint_s[s_idx].max().item()), "pos"

    if pt_val < 0.15:
        top5_js = ((cond_s.detach() if not readout_only else cond_s) * pres_s).clamp(1e-4, 1.0 - 1e-4).topk(5).values
        top5_jt = joint_t.topk(5).values.clamp(1e-4, 1.0 - 1e-4)
        l_fp_guard = 0.6 * F.binary_cross_entropy(top5_js, top5_jt)
        return l_pres + l_fp_guard, float(joint_s.max().item()), "neg"

    return l_pres, float(joint_s.max().item()), "ambig"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=AUTO_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=AUTO_REPOS_DIR)
    parser.add_argument("--init_ckpt", type=str, default=os.path.join(AUTO_DATA_DIR, "checkpoints/v2/v2_stage2_vision_detr.pt"))
    parser.add_argument("--resume_state", type=str, default="")
    parser.add_argument("--out_ckpt", type=str, required=True)
    parser.add_argument("--save_state", type=str, default="")
    parser.add_argument("--start_step", type=int, default=0)
    parser.add_argument("--end_step", type=int, default=2500)
    parser.add_argument("--total_schedule_steps", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=5.0e-5)
    parser.add_argument("--fusion_kd_weight", type=float, default=0.35)
    parser.add_argument("--exemplar_every", type=int, default=2)
    parser.add_argument("--readout_only", action="store_true")
    parser.add_argument("--l2_anchor", type=float, default=0.15)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    data_dir = Path(args.data_dir)
    os.environ["HF_HOME"] = str(data_dir / "checkpoints" / "openclip_cache")
    ensure_repo_paths(args.repos_dir)

    from sam3.model.box_ops import box_cxcywh_to_xyxy
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    device = "cuda"
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    sam3 = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False, device=device, eval_mode=True,
        enable_segmentation=False, enable_inst_interactivity=True,
    ).eval()
    for p in sam3.parameters():
        p.requires_grad_(False)
    proc = Sam3Processor(sam3, device=device, confidence_threshold=0.35)
    no_mem = sam3.inst_interactive_predictor.model.no_mem_embed.detach().view(1, 256, 1, 1)
    tokenizer = build_sam3_tokenizer(args.repos_dir)

    model, ck = load_efficientvit_sam3(args.init_ckpt, repos_dir=args.repos_dir, device=device, eval_mode=True)
    num_enc = int(ck.get("num_enc_layers", 6))
    num_dec = int(ck.get("num_dec_layers", 6))

    for p in model.parameters():
        p.requires_grad_(False)

    init_clones: list[torch.Tensor] = []
    if args.readout_only:
        dec = model.grounding_head.transformer.decoder
        for rm in (dec.presence_token_out_norm, dec.presence_token_head, model.grounding_head.dot_prod_scoring):
            rm.train()
            for p in rm.parameters():
                p.requires_grad_(True)
        trainable = [p for p in model.parameters() if p.requires_grad]
        init_clones = [p.detach().clone() for p in trainable]
        opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    else:
        model.image_encoder.train()
        model.neck.train()
        for p in (*model.image_encoder.parameters(), *model.neck.parameters()):
            p.requires_grad_(True)
        trainable = [p for p in (*model.image_encoder.parameters(), *model.neck.parameters()) if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(warmup_steps=100 if args.readout_only else 150, total_steps=args.total_schedule_steps))

    rng = random.Random(2027)
    if args.resume_state and Path(args.resume_state).exists():
        st = torch.load(args.resume_state, map_location="cpu", weights_only=False)
        if "model_raw" in st:
            model.load_state_dict(st["model_raw"], strict=False)
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        if "rng_state" in st:
            rng.setstate(st["rng_state"])
        print(f"Resumed grounding distillation from {args.resume_state} at step {args.start_step}", flush=True)

    coco_tr = json.loads((data_dir / "datasets" / "annotations" / "instances_train2017.json").read_text())
    cat_id_to_info = {c["id"]: c for c in coco_tr["categories"]}
    cat_names = [c["name"] for c in coco_tr["categories"]]
    coco_cat_set = {c.lower() for c in cat_names}
    supercat_to_cats: dict[str, list[str]] = defaultdict(list)
    cat_to_supercat: dict[str, str] = {}
    for c in coco_tr["categories"]:
        supercat_to_cats[c["supercategory"]].append(c["name"])
        cat_to_supercat[c["name"]] = c["supercategory"]

    img_cats: dict[int, list[str]] = {}
    for a in coco_tr["annotations"]:
        img_cats.setdefault(a["image_id"], []).append(cat_id_to_info[a["category_id"]]["name"])

    img_captions: dict[int, list[str]] = defaultdict(list)
    ann_zip_path = data_dir / "datasets" / "annotations_trainval2017.zip"
    if ann_zip_path.exists():
        with zipfile.ZipFile(ann_zip_path, "r") as zf:
            cap_tr = json.loads(zf.read("annotations/captions_train2017.json"))
        for ann in cap_tr["annotations"]:
            img_captions[ann["image_id"]].append(ann["caption"])
        del cap_tr

    lvis_by_head: dict[str, list[str]] = defaultdict(list)
    noun_vocab: set[str] = set(cat_names)
    rare_1w, rare_mw, com_1w, com_mw = {}, {}, {}, {}
    lvis_path = data_dir / "datasets" / "annotations" / "lvis_v1_val.json"
    if lvis_path.exists():
        lvis_meta = json.loads(lvis_path.read_text())["categories"]
        for c in lvis_meta:
            nm = c["name"].replace("_", " ").strip().lower()
            noun_vocab.add(nm)
            lvis_by_head[nm.split()[-1]].append(nm)
            freq = c.get("frequency")
            if nm not in coco_cat_set and freq in ("r", "c"):
                for v in [nm] + [s.replace("_", " ").strip().lower() for s in c.get("synonyms", [])[:2]]:
                    if len(v) < 3:
                        continue
                    lvis_by_head[v.split()[-1]].append(v)
                    for form in (v, v + "s", v + "es"):
                        if " " not in form:
                            (rare_1w if freq == "r" else com_1w)[form] = nm
                        else:
                            (rare_mw if freq == "r" else com_mw)[form] = nm
        del lvis_meta

    imgs = [(im["id"], f"train2017/{im['file_name']}", list(dict.fromkeys(img_cats[im["id"]]))) for im in coco_tr["images"] if img_cats.get(im["id"])]
    random.Random(303).shuffle(imgs)

    rare_img_pool, common_img_pool = [], []
    r_keys, c_keys = rare_1w.keys(), com_1w.keys()
    for iid, rel_p, pcats in imgs:
        clist = img_captions.get(iid)
        if not clist:
            continue
        blob = " | ".join(c.lower() for c in clist)
        toks = set(re.findall(r"[a-z]+", blob))
        rh = {rare_1w[w] for w in (toks & r_keys)}
        for ph, can in rare_mw.items():
            if ph in blob:
                rh.add(can)
        if rh:
            rare_img_pool.append((iid, rel_p, pcats, sorted(rh)))
        ch = {com_1w[w] for w in (toks & c_keys)}
        if ch:
            common_img_pool.append((iid, rel_p, pcats, sorted(ch)))
    random.Random(404).shuffle(rare_img_pool)
    random.Random(505).shuffle(common_img_pool)
    reader = LazyZipReader(str(data_dir / "datasets" / "train2017.zip"))

    t_txt_cache: dict[str, dict] = {}
    s_txt_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
        t_vis_txt = sam3.backbone.forward_text(["visual"], device=device)
        tok_v = tokenizer(["visual"], context_length=32).to(device)
        svf, svm = model.text_encoder.forward_tokens(tok_v)

    def _get_text_pair(phrases: list[str]) -> tuple[list[dict], torch.Tensor, torch.Tensor]:
        if len(t_txt_cache) > 4000:
            t_txt_cache.clear()
            s_txt_cache.clear()
        missing = [p for p in dict.fromkeys(phrases) if p not in t_txt_cache]
        if missing:
            with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                for p in missing:
                    t_txt_cache[p] = sam3.backbone.forward_text([p], device=device)
                tok = tokenizer(missing, context_length=32).to(device)
                sf, sm = model.text_encoder.forward_tokens(tok)
                for i, p in enumerate(missing):
                    s_txt_cache[p] = (sf[:, i : i + 1], sm[i : i + 1])
        return (
            [t_txt_cache[p] for p in phrases],
            torch.cat([s_txt_cache[p][0] for p in phrases], dim=1),
            torch.cat([s_txt_cache[p][1] for p in phrases], dim=0),
        )

    hard_attrs = list(COLORS[:8]) + MATERIALS[:6]
    mode_lbl = "Readout-Only Calibration" if args.readout_only else f"Functional Grounding KD (fusion_w={args.fusion_kd_weight})"
    print(f"[Stage 2B — {mode_lbl}] steps {args.start_step + 1}..{args.end_step}...", flush=True)
    run_loss = 0.0
    pos_ps, neg_ps, ex_ps = [], [], []

    for step in range(args.start_step + 1, args.end_step + 1):
        u_draw = rng.random()
        matched_pos_pool: list[str] = []
        if rare_img_pool and u_draw < 0.30:
            img_id, rel_path, present_cats, matched_pos_pool = rare_img_pool[rng.randrange(len(rare_img_pool))]
        elif common_img_pool and u_draw < 0.55:
            img_id, rel_path, present_cats, matched_pos_pool = common_img_pool[rng.randrange(len(common_img_pool))]
        else:
            img_id, rel_path, present_cats = imgs[(step - 1) % len(imgs)]

        rgb = reader.read_rgb(rel_path)
        lb_rgb, (nh, nw), _ = letterbox_rgb(rgb, img_size=896)
        x_s, _, _ = preprocess_letterbox(rgb, img_size=896)
        x_s = x_s.unsqueeze(0).to(device)
        hw56 = [(max(1, round(nh / 16.0)), max(1, round(nw / 16.0)))]
        hw112 = [(max(1, round(nh / 8.0)), max(1, round(nw / 8.0)))]
        hw224 = [(max(1, round(nh / 4.0)), max(1, round(nw / 4.0)))]

        pos_coco = rng.choice(present_cats)
        sc = cat_to_supercat.get(pos_coco, "")
        p1 = rng.choice(matched_pos_pool) if matched_pos_pool else pos_coco
        cap_phrases = extract_caption_phrases(img_captions.get(img_id, []), noun_vocab, rng)
        if cap_phrases and rng.random() < 0.70:
            p2 = cap_phrases[0]
        else:
            p2 = f"{pos_coco} {rng.choice(PARTS_BY_SUPERCAT.get(sc, ['handle', 'wheel', 'head', 'edge', 'top']))}"
        p3 = f"{rng.choice(hard_attrs)} {p1}"
        present_all = set(present_cats) | set(matched_pos_pool)
        sibs = [s for s in (supercat_to_cats.get(sc, []) + lvis_by_head.get(pos_coco.split()[-1], [])) if s not in present_all]
        p4 = rng.choice(sibs) if (sibs and rng.random() < 0.60) else rng.choice([c for c in cat_names if c not in present_all] or cat_names)
        chosen = list(dict.fromkeys([p1, p2, p3, p4]))
        t_txt_list, lf_b, lm_b = _get_text_pair(chosen)

        do_exemplar = (args.exemplar_every > 0) and (step % args.exemplar_every == 0)
        ex_seed_box = None
        ex_teacher_target = None

        with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
            stt = proc.set_image(Image.fromarray(lb_rgb))
            t_fpn2 = stt["backbone_out"]["backbone_fpn"][-1]
            t_sam2 = stt["backbone_out"]["sam2_backbone_out"]["backbone_fpn"]
            t_emb2 = t_sam2[2] + no_mem.to(t_sam2[2].dtype)

            t_targets = []
            t_fused_list = []
            for pi, t_txt_i in enumerate(t_txt_list):
                bb = {**stt["backbone_out"], **t_txt_i}
                prompt_t, prompt_mask_t, bb_t = sam3._encode_prompt(bb, proc.find_stage, sam3._get_dummy_prompt())
                bb_t, enc_t, _ = sam3._run_encoder(bb_t, proc.find_stage, prompt_t, prompt_mask_t)
                out_t = {"encoder_hidden_states": enc_t["encoder_hidden_states"]}
                out_t, hs_t = sam3._run_decoder(
                    memory=enc_t["encoder_hidden_states"], pos_embed=enc_t["pos_embed"], src_mask=enc_t["padding_mask"],
                    out=out_t, prompt=prompt_t, prompt_mask=prompt_mask_t, encoder_out=enc_t,
                )
                pres_t = out_t["presence_logit_dec"].float().sigmoid()[0, 0]
                cond_t = out_t["pred_logits"].float().sigmoid()[0, :, 0]
                joint_t = cond_t * pres_t
                bx_t = (out_t["pred_boxes_xyxy"][0].float() if "pred_boxes_xyxy" in out_t else box_cxcywh_to_xyxy(out_t["pred_boxes"][0].float())).clamp(0.0, 1.0)
                t_targets.append((pres_t, cond_t, joint_t, bx_t, hs_t[-1][0].float()))
                if (not args.readout_only) and args.fusion_kd_weight > 0.0:
                    t_fused_list.append(enc_t["encoder_hidden_states"].permute(1, 2, 0).reshape(1, 256, 72, 72))

                if do_exemplar and pi == 0 and ex_seed_box is None and (joint_t > 0.45).any():
                    top_q = int(joint_t.argmax().item())
                    cxcywh = out_t["pred_boxes"][0, top_q].float().clone()
                    cxcywh[0] = (cxcywh[0] + rng.uniform(-0.02, 0.02)).clamp(0.02, 0.98)
                    cxcywh[1] = (cxcywh[1] + rng.uniform(-0.02, 0.02)).clamp(0.02, 0.98)
                    cxcywh[2] = (cxcywh[2] * rng.uniform(0.95, 1.05)).clamp(0.02, 1.0)
                    cxcywh[3] = (cxcywh[3] * rng.uniform(0.95, 1.05)).clamp(0.02, 1.0)
                    ex_seed_box = cxcywh.view(1, 1, 4)

            if ex_seed_box is not None:
                bb_e = {**stt["backbone_out"], **t_vis_txt}
                geo_t = sam3._get_dummy_prompt(num_prompts=1)
                geo_t.append_boxes(ex_seed_box, torch.ones((1, 1), dtype=torch.long, device=device))
                pe_t, pme_t, bb_e = sam3._encode_prompt(bb_e, proc.find_stage, geo_t)
                bb_e, ence_t, _ = sam3._run_encoder(bb_e, proc.find_stage, pe_t, pme_t)
                oe_t, hse_t = sam3._run_decoder(
                    memory=ence_t["encoder_hidden_states"], pos_embed=ence_t["pos_embed"], src_mask=ence_t["padding_mask"],
                    out={"encoder_hidden_states": ence_t["encoder_hidden_states"]}, prompt=pe_t, prompt_mask=pme_t, encoder_out=ence_t,
                )
                ep_t = oe_t["presence_logit_dec"].float().sigmoid()[0, 0]
                ec_t = oe_t["pred_logits"].float().sigmoid()[0, :, 0]
                eb_t = (oe_t["pred_boxes_xyxy"][0].float() if "pred_boxes_xyxy" in oe_t else box_cxcywh_to_xyxy(oe_t["pred_boxes"][0].float())).clamp(0.0, 1.0)
                ef_t = ence_t["encoder_hidden_states"].permute(1, 2, 0).reshape(1, 256, 72, 72) if ((not args.readout_only) and args.fusion_kd_weight > 0.0) else None
                ex_teacher_target = (ep_t, ec_t, ec_t * ep_t, eb_t, hse_t[-1][0].float(), ef_t)

            if args.readout_only:
                fpn2_frozen, _, _ = model.encode_vision(x_s.float())

        with torch.autocast("cuda", enabled=False):
            if args.readout_only:
                fpn2 = fpn2_frozen.float()
                l_feat = torch.tensor(0.0, device=device)
            else:
                fpn2, emb2, (hr0, hr1) = model.encode_vision(x_s.float())
                l_feat = (
                    feature_kd_loss(fpn2, t_fpn2, valid_hw=hw56)
                    + 0.5 * feature_kd_loss(emb2, t_emb2, valid_hw=hw56)
                    + 0.25 * feature_kd_loss(hr1, t_sam2[1], valid_hw=hw112)
                    + 0.25 * feature_kd_loss(hr0, t_sam2[0], valid_hw=hw224)
                )

            out_s, hs_s = model.forward_grounding(fpn2, lf_b.float(), lm_b)
            if ex_seed_box is not None:
                oe_s, hse_s = model.forward_grounding(
                    fpn2, svf.float(), svm,
                    boxes_cxcywh=ex_seed_box.float(),
                    box_labels=torch.ones((1, 1), dtype=torch.long, device=device),
                )

            pres_logits_s = out_s["presence_logit_dec"].float()[:, 0]
            cond_logits_s = out_s["pred_logits"].float().squeeze(-1)
            bx_s = (out_s["pred_boxes_xyxy"].float() if "pred_boxes_xyxy" in out_s else box_cxcywh_to_xyxy(out_s["pred_boxes"].float())).clamp(0.0, 1.0)
            if args.readout_only:
                bx_s = bx_s.detach()

            l_grd = torch.tensor(0.0, device=device)
            for qi, (pt_pres, pt_cond, pt_joint, pt_box, pt_hs) in enumerate(t_targets):
                l_q, mp, tag = compute_factorized_grounding_loss(
                    pres_logits_s[qi], cond_logits_s[qi], bx_s[qi], None if args.readout_only else hs_s[qi].float(),
                    pt_pres, pt_cond, pt_joint, pt_box, None if args.readout_only else pt_hs,
                    readout_only=args.readout_only,
                )
                l_grd = l_grd + l_q
                if tag == "pos":
                    pos_ps.append(mp)
                elif tag == "neg":
                    neg_ps.append(mp)
            l_grd = l_grd / float(len(chosen))

            l_fus = torch.tensor(0.0, device=device)
            if (not args.readout_only) and args.fusion_kd_weight > 0.0:
                n_p = len(chosen)
                s_fus = out_s["encoder_hidden_states"].permute(1, 2, 0).reshape(n_p, 256, 56, 56)
                l_fus = feature_kd_loss(s_fus, torch.cat(t_fused_list, dim=0), valid_hw=hw56 * n_p)

            l_ex = torch.tensor(0.0, device=device)
            if ex_teacher_target is not None:
                ep_t, ec_t, ej_t, eb_t, ehs_t, ef_t = ex_teacher_target
                eb_s = (oe_s["pred_boxes_xyxy"][0].float() if "pred_boxes_xyxy" in oe_s else box_cxcywh_to_xyxy(oe_s["pred_boxes"][0].float())).clamp(0.0, 1.0)
                if args.readout_only:
                    eb_s = eb_s.detach()
                l_ex, emp, _ = compute_factorized_grounding_loss(
                    oe_s["presence_logit_dec"].float()[0, 0],
                    oe_s["pred_logits"].float()[0, :, 0],
                    eb_s, None if args.readout_only else hse_s[0].float(),
                    ep_t, ec_t, ej_t, eb_t, None if args.readout_only else ehs_t,
                    readout_only=args.readout_only,
                )
                if (not args.readout_only) and args.fusion_kd_weight > 0.0 and ef_t is not None:
                    s_ef = oe_s["encoder_hidden_states"].permute(1, 2, 0).reshape(1, 256, 56, 56)
                    l_ex = l_ex + 0.5 * args.fusion_kd_weight * feature_kd_loss(s_ef, ef_t, valid_hw=hw56)
                ex_ps.append(emp)

            if args.readout_only:
                n_el = max(1, sum(p.numel() for p in trainable))
                l_anchor = sum((p - p0).pow(2).sum() for p, p0 in zip(trainable, init_clones)) / float(n_el)
                loss = l_grd + 0.5 * l_ex + (args.l2_anchor * 1000.0) * l_anchor
            else:
                loss = 0.65 * l_feat + l_grd + args.fusion_kd_weight * l_fus + 0.5 * l_ex

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        if torch.isfinite(gn):
            opt.step()
        sched.step()
        run_loss += float(loss.item())

        if step % 250 == 0:
            pp = sum(pos_ps) / max(1, len(pos_ps))
            np_ = sum(neg_ps) / max(1, len(neg_ps))
            ep_ = sum(ex_ps) / max(1, len(ex_ps))
            print(
                f"[Stage 2B] Step {step}/{args.end_step} | lr={sched.get_last_lr()[0]:.2e} "
                f"| loss={run_loss / 250.0:.4f} | pos_p={pp:.3f} neg_p={np_:.3f} ex_p={ep_:.3f}",
                flush=True,
            )
            run_loss = 0.0
            pos_ps.clear()
            neg_ps.clear()
            ex_ps.clear()

    if args.save_state:
        sp = Path(args.save_state)
        sp.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_raw": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "rng_state": rng.getstate(),
                "step": args.end_step,
            },
            sp,
        )
        print(f"Saved resume state to {sp}", flush=True)

    eval_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if not args.readout_only:
        enc_cal = copy.deepcopy(model.image_encoder).to(device).train()
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            for bi in range(25):
                batch_x = [preprocess_letterbox(reader.read_rgb(imgs[(bi * 4 + j) % len(imgs)][1]), img_size=896)[0] for j in range(4)]
                enc_cal.backbone(torch.stack(batch_x, dim=0).to(device).float())
        for k, v in enc_cal.state_dict().items():
            eval_sd[f"image_encoder.{k}"] = v.detach().cpu()

    out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": eval_sd,
            "img_size": 896,
            "num_enc_layers": num_enc,
            "num_dec_layers": num_dec,
            "stage2b_step": args.end_step,
            "fusion_kd_weight": args.fusion_kd_weight,
            "readout_only": args.readout_only,
        },
        out_p,
    )
    print(f"Saved Stage 2B checkpoint to {out_p}", flush=True)


if __name__ == "__main__":
    main()
