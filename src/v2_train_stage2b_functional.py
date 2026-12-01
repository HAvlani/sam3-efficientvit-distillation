"""Stage 2B (v2): Frozen-Head Functional Semantic Grounding KD with Hard Negatives.
Keeps SAM 3's pretrained `6E/6D` DETR and `text_encoder` completely frozen (`.eval()`),
and backpropagates *through* the frozen grounding head into `image_encoder + neck` using:
  - Positive concepts + teacher-verified hard-negative prompts (wrong color/attribute or absent category),
  - Presence BCE + sum-normalized Focal score KD + Hungarian L1/GIoU box KD + matched query MSE,
  - `0.5x` feature pyramid anchor (`fpn2`, `emb2 + no_mem`, `hr1`, `hr0`).
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment

from datasets_zip import LazyZipReader
from models_wrapper import ensure_repo_paths
from train_text_encoder import COLORS, build_lr_lambda
from unified_student import DEFAULT_DATA_DIR, DEFAULT_REPOS_DIR, reset_leaked_cuda_autocast
from v2_model import UnifiedV2Model, letterbox_rgb, preprocess_letterbox
from v2_train_vision_detr import feature_kd_loss


def compute_functional_grounding_loss(
    prob_s: torch.Tensor,
    box_s: torch.Tensor,
    pres_s: torch.Tensor,
    hs_s: torch.Tensor,
    prob_t: torch.Tensor,
    box_t: torch.Tensor,
    pres_t: torch.Tensor,
    hs_t: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    from sam3.model.box_ops import generalized_box_iou

    loss = F.binary_cross_entropy(pres_s.clamp(1e-4, 1 - 1e-4), pres_t.clamp(1e-4, 1 - 1e-4))
    p_clamped = prob_s.clamp(1e-4, 1 - 1e-4)
    keep = prob_t > 0.35
    if keep.any():
        tb = box_t[keep]
        tp = prob_t[keep]
        th = hs_t[keep]
        with torch.no_grad():
            cost_l1 = torch.cdist(box_s, tb, p=1)
            cost_giou = -generalized_box_iou(box_s, tb)
            cost_cls = (p_clamped.unsqueeze(1) - tp.unsqueeze(0)).abs()
            cost = (2.0 * cost_l1 + cost_giou + cost_cls).cpu().numpy()
            row_ind, col_ind = linear_sum_assignment(cost)
        s_idx = torch.as_tensor(row_ind, device=prob_s.device, dtype=torch.long)
        t_idx = torch.as_tensor(col_ind, device=prob_s.device, dtype=torch.long)
        n_pos = max(1, len(s_idx))

        l_l1 = F.l1_loss(box_s[s_idx], tb[t_idx])
        giou_diag = torch.diag(generalized_box_iou(box_s[s_idx], tb[t_idx]))
        l_giou = (1.0 - giou_diag).mean()
        l_pos = F.binary_cross_entropy(p_clamped[s_idx], tp[t_idx].clamp(1e-4, 1 - 1e-4))
        l_query = F.mse_loss(hs_s[s_idx].float(), th[t_idx].float())

        neg_mask = torch.ones_like(prob_s, dtype=torch.bool)
        neg_mask[s_idx] = False
        neg_p = p_clamped[neg_mask]
        # Sum-normalized focal negative loss (standard DETR normalization)
        l_neg = ((neg_p ** 2) * (-torch.log(1.0 - neg_p))).sum() / float(n_pos)
        loss = loss + 2.0 * l_l1 + 1.0 * l_giou + 1.5 * l_pos + 0.5 * l_neg + 0.5 * l_query
        return loss, float(prob_s[s_idx].max().item())

    # Negative / hard-negative prompt: suppress all queries with focal loss
    l_neg_all = ((p_clamped ** 2) * (-torch.log(1.0 - p_clamped))).sum() / 4.0
    return loss + 0.5 * l_neg_all, float(prob_s.max().item())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=DEFAULT_REPOS_DIR)
    parser.add_argument("--stage2a_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/v2/v2_stage2a_feat.pt"))
    parser.add_argument("--out_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/v2/v2_stage2_vision_detr.pt"))
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--lr", type=float, default=6.0e-5)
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
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    sam3 = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False, device=device, eval_mode=True,
        enable_segmentation=False, enable_inst_interactivity=True,
    ).eval()
    reset_leaked_cuda_autocast()
    for p in sam3.parameters():
        p.requires_grad_(False)
    proc = Sam3Processor(sam3, device=device, confidence_threshold=0.35)
    no_mem = sam3.inst_interactive_predictor.model.no_mem_embed.detach().view(1, 256, 1, 1)
    tokenizer = sam3.backbone.language_backbone.tokenizer

    evit = create_efficientvit_sam_model("efficientvit-sam-l1", pretrained=False)
    ck = torch.load(args.stage2a_ckpt, map_location="cpu", weights_only=False)
    num_enc = int(ck.get("num_enc_layers", 6))
    num_dec = int(ck.get("num_dec_layers", 6))
    model = UnifiedV2Model(evit, img_size=896, num_enc_layers=num_enc, num_dec_layers=num_dec, text_rank=192, text_layers=12, repos_dir=args.repos_dir)
    model.load_state_dict(ck["state_dict"], strict=True)
    model = model.to(device)

    # Freeze grounding head, text tower, and mask decoder in eval() mode — backprop through frozen DETR into vision!
    for mod in (model.grounding_head, model.text_encoder, model.prompt_encoder, model.mask_decoder, model.query_to_mask_proj, model.fusion_to_mask):
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)
    model.fusion_gate.requires_grad_(False)
    model.image_encoder.train()
    model.neck.train()

    trainable = [p for p in (*model.image_encoder.parameters(), *model.neck.parameters()) if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(warmup_steps=150, total_steps=args.steps))

    coco_tr = json.loads((data_dir / "datasets" / "annotations" / "instances_train2017.json").read_text())
    cat_id_to_name = {c["id"]: c["name"] for c in coco_tr["categories"]}
    cat_names = [c["name"] for c in coco_tr["categories"]]
    img_cats: dict[int, list[str]] = {}
    for a in coco_tr["annotations"]:
        img_cats.setdefault(a["image_id"], []).append(cat_id_to_name[a["category_id"]])
    imgs = [(f"train2017/{im['file_name']}", list(dict.fromkeys(img_cats[im["id"]]))) for im in coco_tr["images"] if img_cats.get(im["id"])]
    random.Random(101).shuffle(imgs)
    reader = LazyZipReader(str(data_dir / "datasets" / "train2017.zip"))

    # Pre-encode all 80 COCO categories + color-perturbed hard-negative variants
    hard_colors = COLORS[:6]  # e.g. red, blue, green, black, white, yellow
    all_prompts = list(dict.fromkeys(cat_names + [f"{col} {c}" for col in hard_colors for c in cat_names]))
    with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
        t_prompts = {p: sam3.backbone.forward_text([p], device=device) for p in all_prompts}
        tok_all = tokenizer(all_prompts, context_length=32).to(device)
        sf_a, sm_a = model.text_encoder.forward_tokens(tok_all)
        s_prompts = {p: (sf_a[:, i : i + 1], sm_a[i : i + 1]) for i, p in enumerate(all_prompts)}

    rng = random.Random(2026)
    print(f"Stage 2B v2 frozen-head functional KD + hard negatives for {args.steps} steps...", flush=True)
    run_loss = 0.0
    pos_ps, neg_ps = [], []
    for step in range(1, args.steps + 1):
        rel_path, present_cats = imgs[(step - 1) % len(imgs)]
        rgb = reader.read_rgb(rel_path)
        lb_rgb, (nh, nw), _ = letterbox_rgb(rgb, img_size=896)
        x_s, _, _ = preprocess_letterbox(rgb, img_size=896)
        x_s = x_s.unsqueeze(0).to(device)
        hw56 = [(max(1, round(nh / 16.0)), max(1, round(nw / 16.0)))]
        hw112 = [(max(1, round(nh / 8.0)), max(1, round(nw / 8.0)))]
        hw224 = [(max(1, round(nh / 4.0)), max(1, round(nw / 4.0)))]

        pos_cat = rng.choice(present_cats)
        hard_cand = f"{rng.choice(hard_colors)} {pos_cat}"
        absent_pool = [c for c in cat_names if c not in present_cats]
        abs_cat = rng.choice(absent_pool if absent_pool else cat_names)
        chosen = [pos_cat, hard_cand, abs_cat]

        with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
            stt = proc.set_image(Image.fromarray(lb_rgb))
            t_fpn2 = stt["backbone_out"]["backbone_fpn"][-1]
            t_sam2 = stt["backbone_out"]["sam2_backbone_out"]["backbone_fpn"]
            t_emb2 = t_sam2[2] + no_mem.to(t_sam2[2].dtype)

            t_targets = []
            for ptxt in chosen:
                bb = {**stt["backbone_out"], **t_prompts[ptxt]}
                # Run teacher grounding and capture final decoder query embeddings
                prompt_t, prompt_mask_t, bb_t = sam3._encode_prompt(bb, proc.find_stage, sam3._get_dummy_prompt())
                bb_t, enc_t, _ = sam3._run_encoder(bb_t, proc.find_stage, prompt_t, prompt_mask_t)
                out_t = {"encoder_hidden_states": enc_t["encoder_hidden_states"]}
                out_t, hs_t = sam3._run_decoder(
                    memory=enc_t["encoder_hidden_states"],
                    pos_embed=enc_t["pos_embed"],
                    src_mask=enc_t["padding_mask"],
                    out=out_t,
                    prompt=prompt_t,
                    prompt_mask=prompt_mask_t,
                    encoder_out=enc_t,
                )
                pres_t = out_t["presence_logit_dec"].float().sigmoid()
                prob_t = (out_t["pred_logits"].float().sigmoid() * pres_t.unsqueeze(1)).squeeze(-1)[0]
                bx_t = (
                    out_t["pred_boxes_xyxy"][0].float()
                    if "pred_boxes_xyxy" in out_t
                    else box_cxcywh_to_xyxy(out_t["pred_boxes"][0].float())
                ).clamp(0.0, 1.0)
                t_targets.append((prob_t, bx_t, pres_t[0, 0], hs_t[-1][0].float()))

        with torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
            fpn2, emb2, (hr0, hr1) = model.encode_vision(x_s)
            lf_b = torch.cat([s_prompts[p][0] for p in chosen], dim=1)
            lm_b = torch.cat([s_prompts[p][1] for p in chosen], dim=0)
            out_s, hs_s = model.forward_grounding(fpn2, lf_b, lm_b)

        l_feat = (
            feature_kd_loss(fpn2, t_fpn2, valid_hw=hw56)
            + 0.5 * feature_kd_loss(emb2, t_emb2, valid_hw=hw56)
            + 0.25 * feature_kd_loss(hr1, t_sam2[1], valid_hw=hw112)
            + 0.25 * feature_kd_loss(hr0, t_sam2[0], valid_hw=hw224)
        )
        pres_s = out_s["presence_logit_dec"].float().sigmoid()
        prob_s = (out_s["pred_logits"].float().sigmoid() * pres_s.unsqueeze(1)).squeeze(-1)
        bx_s = (
            out_s["pred_boxes_xyxy"].float()
            if "pred_boxes_xyxy" in out_s
            else box_cxcywh_to_xyxy(out_s["pred_boxes"].float())
        ).clamp(0.0, 1.0)

        l_grd = torch.tensor(0.0, device=device)
        for qi, (pt_prob, pt_box, pt_pres, pt_hs) in enumerate(t_targets):
            l_q, mp = compute_functional_grounding_loss(
                prob_s[qi], bx_s[qi], pres_s[qi, 0], hs_s[qi].float(),
                pt_prob, pt_box, pt_pres, pt_hs,
            )
            l_grd = l_grd + l_q
            if (pt_prob > 0.35).any():
                pos_ps.append(mp)
            else:
                neg_ps.append(mp)

        loss = 0.5 * l_feat + l_grd / float(len(chosen))

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run_loss += float(loss.item())

        if step % 250 == 0:
            pp = sum(pos_ps) / max(1, len(pos_ps))
            np_ = sum(neg_ps) / max(1, len(neg_ps))
            print(f"[Stage 2B v2] Step {step}/{args.steps} | loss={run_loss / 250.0:.4f} | pos_p={pp:.3f} neg_p={np_:.3f}", flush=True)
            run_loss = 0.0
            pos_ps.clear()
            neg_ps.clear()

    out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "img_size": 896, "num_enc_layers": num_enc, "num_dec_layers": num_dec}, out_p)
    print(f"Saved Stage 2B v2 checkpoint to {out_p}")


if __name__ == "__main__":
    main()
