"""Stage 3 (v2): Locked-Pyramid Single-Decoder Mask Distillation.
Locks `image_encoder`, `neck` (shared pyramid), `grounding_head` (`4E/3D` DETR), and `text_encoder`
(`0.00%` drift!), and distills the single `MaskDecoder` + `query_to_mask_proj` jointly on:
  1. SAM 3 interactive 4-slot clicks/boxes (pure-`u_T` + stateful `mask_input` rollouts), and
  2. SAM 3 teacher concept/stuff masks prompted by `(DETR box + projected DETR query token)`.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from datasets_zip import LazyZipReader
from models_wrapper import ensure_repo_paths
from train_text_encoder import OPEN_VOCAB_PHRASES, build_lr_lambda
from unified_student import DEFAULT_DATA_DIR, DEFAULT_REPOS_DIR, reset_leaked_cuda_autocast
from v2_model import UnifiedV2Model, letterbox_rgb, preprocess_letterbox


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    probs = logits.sigmoid().flatten(1)
    t = targets.flatten(1)
    inter = (probs * t).sum(dim=1)
    denom = probs.sum(dim=1) + t.sum(dim=1)
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def ln_mse_valid(s_map: torch.Tensor, t_map: torch.Tensor, h_v: int, w_v: int) -> torch.Tensor:
    c_dim = s_map.shape[1]
    s_v = s_map[:, :, :h_v, :w_v].float().permute(0, 2, 3, 1)
    t_v = F.interpolate(t_map.float(), size=(h_v, w_v), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
    return F.mse_loss(F.layer_norm(s_v, (c_dim,)), F.layer_norm(t_v, (c_dim,)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=DEFAULT_REPOS_DIR)
    parser.add_argument("--stage2_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/v2/v2_stage2_vision_detr.pt"))
    parser.add_argument("--out_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/v2/v2_unified_896_bf16.pt"))
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--lr", type=float, default=1.5e-4)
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
    sam3_full = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False, device=device, eval_mode=True,
        enable_segmentation=True, enable_inst_interactivity=True,
    ).eval()
    reset_leaked_cuda_autocast()
    for p in sam3_full.parameters():
        p.requires_grad_(False)
    proc = Sam3Processor(sam3_full, device=device, confidence_threshold=0.35)

    evit = create_efficientvit_sam_model("efficientvit-sam-l1", pretrained=False)
    ck2 = torch.load(args.stage2_ckpt, map_location="cpu", weights_only=False)
    num_enc = int(ck2.get("num_enc_layers", 6))
    num_dec = int(ck2.get("num_dec_layers", 6))
    model = UnifiedV2Model(evit, img_size=896, num_enc_layers=num_enc, num_dec_layers=num_dec, text_rank=192, text_layers=12, repos_dir=args.repos_dir)
    model.load_state_dict(ck2["state_dict"], strict=True)
    # Warm-init `MaskDecoder` + `PromptEncoder` from SAM 3's interactive predictor weights
    model.mask_decoder.load_state_dict(sam3_full.inst_interactive_predictor.model.sam_mask_decoder.state_dict(), strict=True)
    model.prompt_encoder.load_state_dict(sam3_full.inst_interactive_predictor.model.sam_prompt_encoder.state_dict(), strict=True)
    model = model.to(device)

    # Lock shared vision pyramid, DETR, and text tower in eval() mode -> frozen BN + 0.00% grounding drift!
    for mod in (model.image_encoder, model.neck.lat_s2, model.neck.lat_s3, model.neck.lat_s4, model.neck.fuse_p2, model.neck.norm_p2, model.neck.out_p2, model.grounding_head, model.text_encoder):
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)
    no_mem = sam3_full.inst_interactive_predictor.model.no_mem_embed.detach().view(1, 256, 1, 1)

    trainable = [
        model.neck.int_proj,
        model.neck.lat_s1, model.neck.top_p1, model.neck.norm_p1, model.neck.hr1,
        model.neck.lat_s0, model.neck.top_p0, model.neck.norm_p0, model.neck.hr0,
        model.prompt_encoder,
        model.mask_decoder,
        model.query_to_mask_proj,
        model.fusion_to_mask,
    ]
    model.fusion_gate.requires_grad_(True)
    opt_params = [p for m in trainable for p in m.parameters() if p.requires_grad] + [model.fusion_gate]
    opt = torch.optim.AdamW(opt_params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(warmup_steps=300, total_steps=args.steps))

    coco_tr = json.loads((data_dir / "datasets" / "annotations" / "instances_train2017.json").read_text())
    cat_id_to_name = {c["id"]: c["name"] for c in coco_tr["categories"]}
    img_id_to_cats: dict[int, list[str]] = {}
    for a in coco_tr["annotations"]:
        img_id_to_cats.setdefault(a["image_id"], []).append(cat_id_to_name[a["category_id"]])
    imgs = [(f"train2017/{im['file_name']}", list(dict.fromkeys(img_id_to_cats.get(im["id"], [])))) for im in coco_tr["images"] if img_id_to_cats.get(im["id"])]
    random.Random(42).shuffle(imgs)
    reader = LazyZipReader(str(data_dir / "datasets" / "train2017.zip"))

    prompt_pool = list(dict.fromkeys([c["name"] for c in coco_tr["categories"]] + list(OPEN_VOCAB_PHRASES)))
    tokenizer = sam3_full.backbone.language_backbone.tokenizer
    with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
        t_prompts = {p: sam3_full.backbone.forward_text([p], device=device) for p in prompt_pool}
        tok_pool = tokenizer(prompt_pool, context_length=32).to(device)
        sf_p, sm_p = model.text_encoder.forward_tokens(tok_pool)
        s_prompts = {p: (sf_p[:, i : i + 1], sm_p[i : i + 1]) for i, p in enumerate(prompt_pool)}

    rng = random.Random(999)
    print(f"Stage 3 v2 training (single query-conditioned `MaskDecoder`) for {args.steps} updates...", flush=True)
    run_loss = 0.0
    updates = 0
    img_idx = 0
    while updates < args.steps:
        rel_path, present_cats = imgs[img_idx % len(imgs)]
        img_idx += 1
        rgb = reader.read_rgb(rel_path)
        lb_rgb, _, _ = letterbox_rgb(rgb, img_size=896)
        x_s, _, _ = preprocess_letterbox(rgb, img_size=896)
        x_s = x_s.unsqueeze(0).to(device)
        cand_prompts = [rng.choice(OPEN_VOCAB_PHRASES), rng.choice(present_cats)] if rng.random() < 0.25 else [rng.choice(present_cats)]

        with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
            stt = proc.set_image(Image.fromarray(lb_rgb))
            ot = None
            prob_t = None
            keep = None
            ptxt = cand_prompts[0]
            for cp in cand_prompts:
                bb = {**stt["backbone_out"], **t_prompts[cp]}
                ot_try = sam3_full.forward_grounding(
                    backbone_out=bb, find_input=proc.find_stage,
                    geometric_prompt=sam3_full._get_dummy_prompt(), find_target=None,
                )
                pres_t = ot_try["presence_logit_dec"].float().sigmoid()
                prob_try = (ot_try["pred_logits"].float().sigmoid() * pres_t.unsqueeze(1)).squeeze(-1)[0]
                keep_try = prob_try > 0.35
                if keep_try.any():
                    ptxt, ot, prob_t, keep = cp, ot_try, prob_try, keep_try
                    break
            if keep is None:
                continue

            # Take up to 4 teacher concept instances per step (already natively in 896x896 letterbox space!)
            top_idx = torch.topk(prob_t, k=min(4, int(keep.sum().item()))).indices
            t_masks_raw = ot["pred_masks"][0, top_idx].float()
            t_masks_224 = F.interpolate(t_masks_raw.unsqueeze(1), size=(224, 224), mode="bilinear", align_corners=False)
            t_bin_224 = (t_masks_224 > 0.0).float()

            fpn2, _, _ = model.encode_vision(x_s)
            out_s, hs_s = model.forward_grounding(fpn2, *s_prompts[ptxt])
            bx_s = (
                out_s["pred_boxes_xyxy"][0].float()
                if "pred_boxes_xyxy" in out_s
                else box_cxcywh_to_xyxy(out_s["pred_boxes"][0].float())
            ).clamp(0.0, 1.0)
            bx_t = (
                ot["pred_boxes_xyxy"][0, top_idx].float()
                if "pred_boxes_xyxy" in ot
                else box_cxcywh_to_xyxy(ot["pred_boxes"][0, top_idx].float())
            ).clamp(0.0, 1.0)
            matched = torch.cdist(bx_s, bx_t, p=1).argmin(dim=0)
            matched_boxes_896 = bx_s[matched] * 896.0
            matched_queries = hs_s[0, matched]  # (K, 256)

            # Amortize `proc.set_image` across up to 4 interactive prompts (points + boxes across instances)
            t_sam2_fpn = stt["backbone_out"]["sam2_backbone_out"]["backbone_fpn"]
            int_pt_list, int_pt_t_m, int_pt_t_i = [], [], []
            int_bx_list, int_bx_t_m, int_bx_t_i = [], [], []
            for inst_i in range(len(top_idx)):
                fg_yx = torch.nonzero(t_bin_224[inst_i, 0] > 0.5, as_tuple=False)
                if len(fg_yx) > 0 and len(int_pt_list) < 2:
                    pick = fg_yx[rng.randrange(len(fg_yx))]
                    py_896, px_896 = float(pick[0].item()) * 4.0, float(pick[1].item()) * 4.0
                    tm_np, ti_np, _ = sam3_full.predict_inst(
                        stt,
                        point_coords=np.array([[px_896, py_896]], dtype=np.float32),
                        point_labels=np.array([1], dtype=np.int32),
                        multimask_output=True,
                        return_logits=True,
                    )
                    int_pt_list.append([px_896, py_896])
                    tm_224 = F.interpolate(
                        torch.from_numpy(tm_np).float().to(device).unsqueeze(0),
                        size=(224, 224), mode="bilinear", align_corners=False,
                    ).squeeze(0)
                    int_pt_t_m.append(tm_224)
                    int_pt_t_i.append(torch.from_numpy(ti_np).float().to(device))
                if len(int_bx_list) < 2:
                    bi_896 = bx_t[inst_i] * 896.0
                    tm_np, ti_np, _ = sam3_full.predict_inst(
                        stt,
                        box=bi_896.cpu().numpy()[None, :],
                        multimask_output=True,
                        return_logits=True,
                    )
                    int_bx_list.append(bi_896)
                    tm_224 = F.interpolate(
                        torch.from_numpy(tm_np).float().to(device).unsqueeze(0),
                        size=(224, 224), mode="bilinear", align_corners=False,
                    ).squeeze(0)
                    int_bx_t_m.append(tm_224)
                    int_bx_t_i.append(torch.from_numpy(ti_np).float().to(device))

        nh56, nw56, nh112, nw112, nh_224, nw_224 = 56, 56, 112, 112, 224, 224
        fused_map = model.extract_fused_map(out_s, prompt_idx=0).detach()
        t_emb2_ref = t_sam2_fpn[2] + no_mem.to(t_sam2_fpn[2].dtype)
        with torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
            _, emb2, hr_feats = model.encode_vision(x_s)
            q_tok = model.query_to_mask_proj(matched_queries).unsqueeze(1)  # (K, 1, 256)
            pred_m, _ = model.decode_masks(
                emb2, hr_feats,
                boxes=matched_boxes_896,
                extra_sparse_tokens=q_tok,
                fused_feats=fused_map,
                multimask_output=False,
            )
            pred_pt_m, pred_pt_i = (None, None)
            if int_pt_list:
                pt_coords = torch.tensor(int_pt_list, device=device, dtype=torch.float32).unsqueeze(1)
                pt_labels = torch.ones((len(int_pt_list), 1), device=device, dtype=torch.int64)
                pred_pt_m, pred_pt_i = model.decode_masks(emb2, hr_feats, points=(pt_coords, pt_labels), multimask_output=True)
            pred_bx_m, pred_bx_i = (None, None)
            if int_bx_list:
                bx_tensor = torch.stack(int_bx_list, dim=0).to(device)
                pred_bx_m, pred_bx_i = model.decode_masks(emb2, hr_feats, boxes=bx_tensor, multimask_output=True)

        # Anchor emb2/hr1/hr0 gently to sam2_backbone_out (+ no_mem_embed) so interactive space never drifts
        loss_anchor = 0.25 * (
            ln_mse_valid(emb2, t_emb2_ref, nh56, nw56)
            + 0.5 * ln_mse_valid(hr_feats[1], t_sam2_fpn[1], nh112, nw112)
            + 0.5 * ln_mse_valid(hr_feats[0], t_sam2_fpn[0], nh_224, nw_224)
        )
        loss_concept = (
            F.binary_cross_entropy_with_logits(pred_m.float(), t_bin_224)
            + 0.5 * F.binary_cross_entropy_with_logits(pred_m.float(), torch.sigmoid(t_masks_224))
            + dice_loss(pred_m.float(), t_bin_224)
        )
        loss = loss_concept + loss_anchor
        loss_int = torch.tensor(0.0, device=device)
        if pred_pt_m is not None:
            t_pm = torch.stack(int_pt_t_m, dim=0)
            t_pi = torch.stack(int_pt_t_i, dim=0)
            t_pbin = (t_pm > 0.0).float()
            loss_int = loss_int + (
                F.binary_cross_entropy_with_logits(pred_pt_m.float(), t_pbin)
                + 0.5 * F.binary_cross_entropy_with_logits(pred_pt_m.float(), torch.sigmoid(t_pm))
                + dice_loss(pred_pt_m.float().reshape(-1, 1, 224, 224), t_pbin.reshape(-1, 1, 224, 224))
                + 0.5 * F.mse_loss(pred_pt_i.float(), t_pi)
            )
            # Stateful mask_input refinement on first point prompt
            best_k = int(t_pi[0].argmax().item())
            with torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                pred_ref, _ = model.decode_masks(
                    emb2, hr_feats,
                    points=(pt_coords[:1], pt_labels[:1]),
                    mask_input=pred_pt_m[:1, best_k : best_k + 1].detach(),
                    multimask_output=False,
                )
            t_ref_bin = t_pbin[:1, best_k : best_k + 1]
            loss_int = loss_int + 0.5 * (
                F.binary_cross_entropy_with_logits(pred_ref.float(), t_ref_bin)
                + dice_loss(pred_ref.float(), t_ref_bin)
            )
        if pred_bx_m is not None:
            t_bm = torch.stack(int_bx_t_m, dim=0)
            t_bi = torch.stack(int_bx_t_i, dim=0)
            t_bbin = (t_bm > 0.0).float()
            loss_int = loss_int + (
                F.binary_cross_entropy_with_logits(pred_bx_m.float(), t_bbin)
                + 0.5 * F.binary_cross_entropy_with_logits(pred_bx_m.float(), torch.sigmoid(t_bm))
                + dice_loss(pred_bx_m.float().reshape(-1, 1, 224, 224), t_bbin.reshape(-1, 1, 224, 224))
                + 0.5 * F.mse_loss(pred_bx_i.float(), t_bi)
            )
        loss = loss + 1.0 * loss_int

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run_loss += float(loss.item())
        updates += 1

        if updates % 250 == 0:
            print(f"[Stage 3 v2] Update {updates}/{args.steps} | loss={run_loss / 250.0:.4f}", flush=True)
            run_loss = 0.0

    bf16_sd = {k: (v.detach().to(torch.bfloat16).cpu() if (v.is_floating_point() and v.ndim >= 2) else v.detach().cpu()) for k, v in model.state_dict().items()}
    out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": bf16_sd, "img_size": 896, "num_enc_layers": num_enc, "num_dec_layers": num_dec}, out_p)
    print(f"Saved Stage 3 v2 BF16 checkpoint to {out_p}")


if __name__ == "__main__":
    main()
