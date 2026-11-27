"""Unified v2 Stage-2B Grounding Calibration (100% Frozen Backbone, lat_s2/3/4, Interactive Adapter, & SAM 3 Head):
Trains ONLY the shared GroupNorm FPN grounding branch (`fuse_p2`, `norm_p2`, `out_p2`, and fpn0/1 laterals)
across 6,000 images x 2 epochs with clean open-vocabulary object/part/material phrases + COCO categories,
while keeping `backbone`, shared `lat_s2/3/4` (`p2_in`), `int_*`, `int_norm`, `prompt_encoder`, & `mask_decoder`
100% FROZEN for orthogonal parallel Stage 2A + 2B training!
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets_zip import LazyZipReader, decode_coco_ann_mask
from eval_sam3_text import postprocess_grounding_out
from models_wrapper import channel_layer_norm_2d, ensure_repo_paths
from text_grounding_student import preprocess_squash_512
from train_distill_text_encoder import UNSEEN_EVAL_PHRASES, is_leaked
from train_text_step2_realign import OPEN_VOCAB_PHRASES, set_bn_eval
from train_text_v2_frozen_head_step2 import SquashImageDataset, collate_fn, eval_val_frozen
from unified_student import build_unified_student_from_ckpt, reset_leaked_cuda_autocast

EXTRA_OV_PHRASES = [
    "glass window", "car tire", "wooden table", "brick building", "metal fence",
    "ceramic plate", "leather bag", "tall tree", "paved road", "clear sky",
    "human hand", "bicycle wheel", "train track", "stone wall", "plastic bottle",
    "paper cup", "street lamp", "computer monitor", "office chair", "kitchen counter",
    "wooden door", "metal gate", "green bush", "flower pot", "cardboard box",
    "denim jeans", "cotton shirt", "wool sweater", "athletic shoe", "rubber tire",
    "side mirror", "license plate", "windshield", "traffic cone", "fire hydrant",
    "stop sign", "park bench", "wooden chair", "dining table", "sofa cushion",
    "bed pillow", "glass bottle", "tin can", "coffee mug", "wine glass",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step1_ckpt", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_v2/step1_ready.pt")
    parser.add_argument("--init_evit_ckpt", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/dereg_kd_l1/dereg_kd_best.pt")
    parser.add_argument("--data_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3")
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--out_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_v2")
    parser.add_argument("--img_size", type=int, default=768)
    parser.add_argument("--max_train_images", type=int, default=6000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr_neck", type=float, default=4.0e-5)
    args = parser.parse_args()

    ensure_repo_paths(args.repos_dir)
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    device = "cuda"
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Unified v2 Stage 2B: Grounding Calibration ({args.max_train_images} imgs x {args.epochs} ep, lr={args.lr_neck:.1e}) ===")
    sam3 = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False,
        device=device,
        eval_mode=True,
        enable_segmentation=True,
        enable_inst_interactivity=False,
    ).eval()
    for p in sam3.parameters():
        p.requires_grad_(False)
    proc = Sam3Processor(sam3, device=device, confidence_threshold=0.5)
    reset_leaked_cuda_autocast()
    print(f"[Autocast Check] cuda_autocast_enabled={torch.is_autocast_enabled('cuda')}")

    student, _ = build_unified_student_from_ckpt(args.step1_ckpt, args.init_evit_ckpt, args.repos_dir, "efficientvit-sam-l1", device)

    # Freeze backbone, lat_s2/3/4, int_*, int_norm, prompt_encoder, & mask_decoder
    for p in student.parameters():
        p.requires_grad_(False)
    grd_cal_mods = student.shared_neck.grounding_calibration_modules()
    train_params = [p for m in grd_cal_mods for p in m.parameters()]
    train_ids = {id(p) for p in train_params}
    for p in train_params:
        p.requires_grad_(True)

    frozen_ref = {
        k: v.detach().clone().cpu()
        for k, v in student.state_dict().items()
        if not any(
            k.startswith(f"shared_neck.{mname}.")
            for mname in ("fuse_p2", "norm_p2", "out_p2", "lat_s1", "top_p1", "norm_p1", "out_p1", "lat_s0", "top_p0", "norm_p0", "out_p0")
        )
    }
    print(f"Trainable grounding calibration params: {sum(p.numel() for p in train_params)/1e6:.2f}M (frozen tensors audited={len(frozen_ref)})")

    coco_val = json.loads((data_dir / "datasets" / "annotations" / "instances_val2017.json").read_text())
    cat_id_to_name = {c["id"]: c["name"] for c in coco_val["categories"]}
    all_cat_names = sorted(cat_id_to_name.values())

    safe_ov = [p for p in OPEN_VOCAB_PHRASES if not is_leaked(p)]
    safe_extra = [p for p in EXTRA_OV_PHRASES if not is_leaked(p)]
    mined_pool = sorted((set(safe_ov) | set(safe_extra)) - set(all_cat_names))
    all_phrases = sorted(set(all_cat_names) | set(mined_pool))
    assert all(not is_leaked(p) for p in all_phrases), "Leakage detected in Stage-2B prompt pool!"
    print(f"Pre-encoding {len(all_phrases)} grounding prompts ({len(mined_pool)} clean OV phrases + {len(all_cat_names)} COCO cats, 0 leakage verified)")

    coco_tr = json.loads((data_dir / "datasets" / "annotations" / "instances_train2017.json").read_text())
    train_img_id_to_cats: dict[int, list[str]] = {}
    for ann in coco_tr["annotations"]:
        if not ann.get("iscrowd", 0) and ann["category_id"] in cat_id_to_name:
            train_img_id_to_cats.setdefault(ann["image_id"], []).append(cat_id_to_name[ann["category_id"]])
    train_img_id_to_cats = {k: sorted(set(v)) for k, v in train_img_id_to_cats.items()}
    del coco_tr

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        text_cache = {ph: sam3.backbone.forward_text([ph], device=device) for ph in all_phrases}
        unseen_txt = {ph: sam3.backbone.forward_text([ph], device=device) for ph in UNSEEN_EVAL_PHRASES}

    img_id_to_info = {im["id"]: im for im in coco_val["images"]}
    img_id_to_anns: dict[int, list[dict[str, Any]]] = {}
    for ann in coco_val["annotations"]:
        if not ann.get("iscrowd", 0):
            img_id_to_anns.setdefault(ann["image_id"], []).append(ann)

    val_ids = sorted(img_id_to_anns.keys())
    rng = random.Random(42)
    rng.shuffle(val_ids)
    val_reader = LazyZipReader(str(data_dir / "datasets" / "val2017.zip"))
    val_items, unseen_items = [], []
    for i_idx, img_id in enumerate(val_ids[:100]):
        rgb = val_reader.read_rgb(f"val2017/{img_id_to_info[img_id]['file_name']}")
        h, w = rgb.shape[:2]
        xs = preprocess_squash_512(rgb, size=args.img_size)
        pos_unions: dict[str, np.ndarray] = {}
        for ann in img_id_to_anns[img_id]:
            c = cat_id_to_name[ann["category_id"]]
            m = decode_coco_ann_mask(ann, h, w)
            if m is not None:
                pos_unions[c] = m if c not in pos_unions else (pos_unions[c] | m)
        absent = [c for c in all_cat_names if c not in pos_unions]
        val_items.append({"x_student": xs, "hw": (h, w), "pos_unions": pos_unions, "neg_cats": rng.sample(absent, k=2)})

        if i_idx < 80:
            pairs = []
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                st_t = proc.set_image(Image.fromarray(rgb))
                for ph in rng.sample(UNSEEN_EVAL_PHRASES, k=4):
                    st_t["backbone_out"].update(unseen_txt[ph])
                    ot = sam3.forward_grounding(
                        backbone_out=st_t["backbone_out"],
                        find_input=proc.find_stage,
                        geometric_prompt=sam3._get_dummy_prompt(),
                        find_target=None,
                    )
                    mt, _, _ = postprocess_grounding_out(ot, h, w, thresh=0.5)
                    pairs.append((ph, mt.any(0).squeeze(0).cpu().numpy().astype(bool) if mt.numel() > 0 else None))
            unseen_items.append({"x_student": xs, "hw": (h, w), "pairs": pairs})

    init_val = eval_val_frozen(student, sam3, proc, val_items, text_cache, unseen_items, unseen_txt, device)
    print(f"==> Epoch 0 (Step 1 Frozen-Head Baseline, 100 COCO + 80x4 Unseen): {init_val}")
    cal_floor = init_val["pos_mIoU"] + 5.0

    manifest = json.loads((data_dir / "cache" / "manifest_50000.json").read_text())
    train_ids = list(range(49000))
    random.Random(2026).shuffle(train_ids)
    train_ids = train_ids[: args.max_train_images]
    ds = SquashImageDataset(manifest, train_ids, img_size=args.img_size)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, collate_fn=collate_fn, drop_last=True)

    optimizer = torch.optim.AdamW([{"params": train_params, "lr": args.lr_neck}], weight_decay=1e-2)
    total_steps = args.epochs * len(loader)
    warmup = min(300, max(50, total_steps // 15))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    best_cal_comb = -1.0
    best_fallback_comb = 0.5 * init_val["pos_mIoU"] + 0.5 * init_val["unseen_mIoU"]
    found_calibrated = False
    history: list[dict[str, Any]] = [{"epoch": 0, "val": init_val}]
    torch.save({"evit_model": "efficientvit-sam-l1", "img_size": args.img_size, "epoch": 0.0, "val": init_val, "unified_state_dict": student.state_dict()}, out_dir / "step2b_grounding_best.pt")

    def maybe_save_best(mv: dict[str, float], ep_tag: float) -> None:
        nonlocal best_cal_comb, best_fallback_comb, found_calibrated
        comb = 0.5 * mv["pos_mIoU"] + 0.5 * mv["unseen_mIoU"]
        mv["comb_score"] = round(comb, 2)
        is_cal = mv["pos_mIoU"] >= cal_floor
        payload = {"evit_model": "efficientvit-sam-l1", "img_size": args.img_size, "epoch": ep_tag, "val": mv, "unified_state_dict": student.state_dict()}
        if is_cal and comb >= best_cal_comb:
            best_cal_comb = comb
            found_calibrated = True
            torch.save(payload, out_dir / "step2b_grounding_best.pt")
            print(f"    [New Best Calibrated] comb={comb:.2f} (pos={mv['pos_mIoU']:.2f}%, unseen={mv['unseen_mIoU']:.2f}%) saved!")
        elif (not found_calibrated) and comb >= best_fallback_comb:
            best_fallback_comb = comb
            torch.save(payload, out_dir / "step2b_grounding_best.pt")
            print(f"    [New Fallback Best] comb={comb:.2f} (pos={mv['pos_mIoU']:.2f}%, unseen={mv['unseen_mIoU']:.2f}%) saved!")

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        student.train()
        student.backbone.eval()
        set_bn_eval(student.backbone)
        w_loss = w_logit = w_mask = w_enc = w_fpn = 0.0
        w_n = 0

        for step_idx, batch in enumerate(loader):
            rgbs = batch["rgbs"]
            image_ids = batch["image_ids"]
            xs = batch["x_student"].to(device, non_blocking=True)
            pil_batch = [Image.fromarray(r) for r in rgbs]

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                t_fpn = proc.set_image_batch(pil_batch)["backbone_out"]["backbone_fpn"]

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                with torch.no_grad():
                    bb_dict = student.backbone(xs)
                s_fpn = student.shared_neck.forward_grounding(bb_dict)

                l_fpn = torch.tensor(0.0, device=device, dtype=torch.float32)
                for lvl, std_l, w_l in ((0, 0.02, 0.25), (1, 1.29, 0.50), (2, 0.74, 2.00)):
                    s_l = s_fpn[lvl].float()
                    t_l = t_fpn[lvl].float()
                    l_fpn = l_fpn + w_l * (
                        F.smooth_l1_loss(s_l / std_l, t_l / std_l, beta=1.0)
                        + F.mse_loss(channel_layer_norm_2d(s_l), channel_layer_norm_2d(t_l))
                    )
                l_fpn = l_fpn / 2.75

                l_logit_acc = torch.tensor(0.0, device=device, dtype=torch.float32)
                l_mask_acc = torch.tensor(0.0, device=device, dtype=torch.float32)
                l_box_acc = torch.tensor(0.0, device=device, dtype=torch.float32)
                l_enc_acc = torch.tensor(0.0, device=device, dtype=torch.float32)
                n_prompts = 0

                for b_i in range(len(rgbs)):
                    present = train_img_id_to_cats.get(image_ids[b_i], [])
                    prompts_b: list[str] = []
                    if len(present) >= 2:
                        prompts_b.extend(random.sample(present, k=2))
                    elif len(present) == 1:
                        prompts_b.append(present[0])
                        prompts_b.append(random.choice(mined_pool))
                    else:
                        prompts_b.append(random.choice(mined_pool))
                    if random.random() < 0.45:
                        absent = [c for c in all_cat_names if c not in present]
                        prompts_b.append(random.choice(absent))
                    else:
                        prompts_b.append(random.choice(mined_pool))

                    for cname in prompts_b:
                        txt_d = text_cache[cname]
                        with torch.no_grad():
                            t_fpn_b = [f[b_i : b_i + 1] for f in t_fpn]
                            t_pos_b = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in t_fpn_b]
                            t_out = sam3.forward_grounding(
                                backbone_out={"vision_features": t_fpn_b[-1], "vision_pos_enc": t_pos_b, "backbone_fpn": t_fpn_b, **txt_d},
                                find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None,
                            )

                        s_fpn_b = [f[b_i : b_i + 1] for f in s_fpn]
                        s_pos_b = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in s_fpn_b]
                        s_out = sam3.forward_grounding(
                            backbone_out={"vision_features": s_fpn_b[-1], "vision_pos_enc": s_pos_b, "backbone_fpn": s_fpn_b, **txt_d},
                            find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None,
                        )

                        with torch.amp.autocast("cuda", enabled=False):
                            l_enc = F.mse_loss(s_out["encoder_hidden_states"].float(), t_out["encoder_hidden_states"].float())
                            t_pres = t_out["presence_logit_dec"].float()
                            s_pres = s_out["presence_logit_dec"].float()
                            l_pres = 2.0 * F.binary_cross_entropy_with_logits(s_pres, t_pres.sigmoid()) + 0.25 * F.mse_loss(s_pres, t_pres)

                            t_qlog = t_out["pred_logits"].float()
                            s_qlog = s_out["pred_logits"].float()
                            t_qp = t_qlog.sigmoid()
                            q_w = 1.0 + 25.0 * torch.maximum(t_qp, s_qlog.detach().sigmoid())
                            l_qbce = (F.binary_cross_entropy_with_logits(s_qlog, t_qp, reduction="none") * q_w).sum() / q_w.sum()
                            l_qmse = (F.mse_loss(s_qlog, t_qlog, reduction="none") * q_w).sum() / q_w.sum()
                            l_q = 4.0 * l_qbce + 0.20 * l_qmse

                            t_qprob = (t_qp * t_pres.sigmoid().unsqueeze(1)).squeeze(-1).squeeze(0)
                            top_idx = torch.topk(t_qprob, k=8).indices
                            sel_idx = torch.unique(torch.cat([top_idx, torch.where(t_qprob > 0.15)[0]]))
                            w_q = t_qprob[sel_idx] + 0.05
                            w_q = w_q / w_q.sum()

                            l_box = (F.l1_loss(s_out["pred_boxes"].float()[0, sel_idx], t_out["pred_boxes"].float()[0, sel_idx], reduction="none").mean(-1) * w_q).sum()
                            t_m = t_out["pred_masks"].float()[0, sel_idx]
                            s_m = s_out["pred_masks"].float()[0, sel_idx]
                            l_mbce = (F.binary_cross_entropy_with_logits(s_m, t_m.sigmoid(), reduction="none").mean((-2, -1)) * w_q).sum()
                            s_mp, t_mp = s_m.sigmoid(), (t_m > 0.0).float()
                            l_mdice = ((1.0 - 2.0 * (s_mp * t_mp).sum((-2, -1)) / (s_mp.sum((-2, -1)) + t_mp.sum((-2, -1)) + 1.0)) * w_q).sum()
                            l_mask_val = l_mbce + l_mdice
                            if "semantic_seg" in t_out and "semantic_seg" in s_out:
                                l_mask_val = l_mask_val + 0.5 * F.binary_cross_entropy_with_logits(
                                    s_out["semantic_seg"].float(), t_out["semantic_seg"].float().sigmoid()
                                )

                            l_enc_acc = l_enc_acc + l_enc
                            l_logit_acc = l_logit_acc + (l_pres + 1.5 * l_q)
                            l_box_acc = l_box_acc + l_box
                            l_mask_acc = l_mask_acc + l_mask_val
                        n_prompts += 1

                l_enc_acc = l_enc_acc / max(1, n_prompts)
                l_logit_acc = l_logit_acc / max(1, n_prompts)
                l_box_acc = l_box_acc / max(1, n_prompts)
                l_mask_acc = l_mask_acc / max(1, n_prompts)
                loss = 4.5 * l_fpn + 2.0 * l_enc_acc + 1.5 * l_logit_acc + 1.5 * l_box_acc + 1.5 * l_mask_acc

            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            optimizer.step()
            scheduler.step()

            w_loss += float(loss.item())
            w_logit += float(l_logit_acc.item())
            w_mask += float(l_mask_acc.item())
            w_enc += float(l_enc_acc.item())
            w_fpn += float(l_fpn.item())
            w_n += 1

            if (step_idx + 1) in (10, 100) or (step_idx + 1) % 250 == 0 or (step_idx + 1) == len(loader):
                print(
                    f"[S2B Ep {epoch}/{args.epochs} | {step_idx+1}/{len(loader)}] "
                    f"loss={w_loss/w_n:.3f} enc={w_enc/w_n:.3f} logit={w_logit/w_n:.3f} "
                    f"mask={w_mask/w_n:.3f} fpn={w_fpn/w_n:.3f} ({time.perf_counter()-t_ep:.0f}s)"
                )
                w_loss = w_logit = w_mask = w_enc = w_fpn = 0.0
                w_n = 0

            if (step_idx + 1) % 500 == 0 and (step_idx + 1) < len(loader):
                mv = eval_val_frozen(student, sam3, proc, val_items, text_cache, unseen_items, unseen_txt, device)
                ep_f = round(epoch - 1 + (step_idx + 1) / len(loader), 2)
                maybe_save_best(mv, ep_f)
                print(f"  --> [Mid Ep {epoch} step {step_idx+1}] Frozen-Head Val: {mv}")
                history.append({"epoch": ep_f, "val": mv})
                (out_dir / "history_step2b.json").write_text(json.dumps(history, indent=2))
                student.train()
                student.backbone.eval()
                set_bn_eval(student.backbone)

        vm = eval_val_frozen(student, sam3, proc, val_items, text_cache, unseen_items, unseen_txt, device)
        maybe_save_best(vm, float(epoch))
        print(f"==> [Ep {epoch} End] Frozen-Head Val: {vm}")
        history.append({"epoch": epoch, "val": vm})
        (out_dir / "history_step2b.json").write_text(json.dumps(history, indent=2))
        payload = {"evit_model": "efficientvit-sam-l1", "img_size": args.img_size, "epoch": epoch, "val": vm, "unified_state_dict": student.state_dict()}
        torch.save(payload, out_dir / "step2b_grounding_last.pt")

    best_ck = torch.load(out_dir / "step2b_grounding_best.pt", map_location="cpu", weights_only=False)
    cur_sd = best_ck["unified_state_dict"]
    mutated = [k for k, ref in frozen_ref.items() if not torch.equal(cur_sd[k], ref)]
    print(f"[Step-2B Invariance Audit] Mutated frozen tensors: {len(mutated)}")
    assert len(mutated) == 0, f"Step-2B mutated frozen tensors: {mutated[:5]}"
    print(f"=== Unified v2 Stage 2B Complete! Best val={best_ck['val']} ===")


if __name__ == "__main__":
    main()
