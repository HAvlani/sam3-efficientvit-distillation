"""Step 2 Text-Grounding Realignment (1-to-1 Teacher Query & Feature Distillation):
Takes our Step-1 Dual-Neck EfficientViT-L0 student + a copy of SAM 3's lightweight 24.5M grounding
head (transformer + segmentation_head), keeping SAM 3's 353.7M language_backbone and dot_prod_scoring
100% FROZEN to preserve open-vocabulary text alignment.

Because the student grounding head initializes from SAM 3's exact weights, all 200 DETR object
queries correspond 1-to-1 with the teacher's queries (zero Hungarian matching noise!), enabling
dense, label-free distillation across COCO categories AND free-form open-vocabulary phrases!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from datasets_zip import LazyZipReader, decode_coco_ann_mask
from metrics import compute_iou
from models_wrapper import EfficientViTSamWrapper, channel_layer_norm_2d, ensure_repo_paths, recalibrate_encoder_bn_stats
from text_grounding_student import (
    DualNeckEfficientViTSam3Text,
    EfficientViTGroundingNeck,
    preprocess_squash_512,
)

# Diverse open-vocabulary / descriptive / non-COCO phrases labeled automatically by SAM 3 teacher
OPEN_VOCAB_PHRASES = [
    "person", "man", "woman", "child", "face", "hand", "head", "hair", "hat", "glasses", "shirt", "jacket", "pants", "shoes",
    "animal", "bird", "dog", "cat", "horse", "cow", "elephant", "bear", "zebra", "giraffe", "insect", "fish", "duck",
    "vehicle", "car", "truck", "bus", "train", "airplane", "boat", "bicycle", "motorcycle", "wheel", "tire", "window", "door",
    "building", "house", "bridge", "road", "sidewalk", "street sign", "traffic light", "lamp", "pole", "fence", "wall", "roof",
    "tree", "plant", "flower", "grass", "leaf", "sky", "cloud", "mountain", "water", "ocean", "snow", "rock", "sand",
    "furniture", "chair", "table", "desk", "sofa", "bed", "pillow", "blanket", "curtain", "mirror", "clock", "painting", "rug",
    "food", "fruit", "vegetable", "bread", "cake", "pizza", "drink", "bottle", "cup", "glass", "plate", "bowl", "fork", "knife",
    "bag", "backpack", "umbrella", "book", "phone", "laptop", "screen", "keyboard", "camera", "ball", "racket", "bat", "helmet",
    "red object", "white object", "black object", "blue object", "wooden object", "metal object", "plastic object",
]


def set_bn_eval(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm)):
            m.eval()


class TextDistillDataset(Dataset):
    def __init__(self, manifest: list[dict[str, Any]], indices: list[int], img_size: int = 512):
        self.records = [manifest[i] for i in indices]
        self.img_size = img_size
        self._readers: dict[str, LazyZipReader] = {}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        zp = rec["zip_path"]
        if zp not in self._readers:
            self._readers[zp] = LazyZipReader(zp)
        rgb = self._readers[zp].read_rgb(rec["img_member"])
        return {
            "rgb": rgb,
            "x_student": preprocess_squash_512(rgb, size=self.img_size),
            "source": rec.get("source", "coco"),
            "image_id": rec.get("image_id", -1),
        }


def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "rgbs": [b["rgb"] for b in batch],
        "x_student": torch.stack([b["x_student"] for b in batch], dim=0),
        "sources": [b["source"] for b in batch],
        "image_ids": [b["image_id"] for b in batch],
    }


def forward_grounding_with_head(
    sam3_shell: nn.Module,
    transformer: nn.Module,
    seg_head: nn.Module,
    backbone_out: dict[str, Any],
    find_stage: Any,
    geometric_prompt: Any,
) -> dict[str, Any]:
    """Run SAM 3 grounding using the student's realigned (transformer, seg_head) and frozen scoring/prompt."""
    prompt, prompt_mask, backbone_out = sam3_shell._encode_prompt(backbone_out, find_stage, geometric_prompt)
    feat_tuple = sam3_shell._get_img_feats(backbone_out, find_stage.img_ids)
    backbone_out, img_feats, img_pos_embeds, vis_feat_sizes = feat_tuple

    prompt_pos_embed = torch.zeros_like(prompt)
    memory = transformer.encoder(
        src=img_feats.copy(),
        src_key_padding_mask=None,
        src_pos=img_pos_embeds.copy(),
        prompt=prompt,
        prompt_pos=prompt_pos_embed,
        prompt_key_padding_mask=prompt_mask,
        feat_sizes=vis_feat_sizes,
        encoder_extra_kwargs=None,
    )
    encoder_out = {
        "encoder_hidden_states": memory["memory"],
        "pos_embed": memory["pos_embed"],
        "padding_mask": memory["padding_mask"],
        "level_start_index": memory["level_start_index"],
        "spatial_shapes": memory["spatial_shapes"],
        "valid_ratios": memory["valid_ratios"],
        "vis_feat_sizes": vis_feat_sizes,
        "prompt_before_enc": prompt,
        "prompt_after_enc": memory.get("memory_text", prompt),
        "prompt_mask": prompt_mask,
    }
    out: dict[str, Any] = {
        "encoder_hidden_states": encoder_out["encoder_hidden_states"],
    }

    # Run student transformer decoder (using frozen dot_prod_scoring inside sam3_shell!)
    orig_dec = sam3_shell.transformer.decoder
    sam3_shell.transformer.decoder = transformer.decoder
    try:
        out, hs = sam3_shell._run_decoder(
            memory=out["encoder_hidden_states"],
            pos_embed=encoder_out["pos_embed"],
            src_mask=encoder_out["padding_mask"],
            out=out,
            prompt=prompt,
            prompt_mask=prompt_mask,
            encoder_out=encoder_out,
        )
    finally:
        sam3_shell.transformer.decoder = orig_dec

    # Run student segmentation head
    num_o2o = hs.size(2)
    obj_queries = hs[:, :, :num_o2o]
    seg_out = seg_head(
        backbone_feats=backbone_out["backbone_fpn"],
        obj_queries=obj_queries,
        image_ids=find_stage.img_ids,
        encoder_hidden_states=out["encoder_hidden_states"],
        act_ckpt_enable=False,
        prompt=prompt,
        prompt_mask=prompt_mask,
    )
    for k, v in seg_out.items():
        if k in seg_head.instance_keys:
            out[k] = v[:, :num_o2o]
        else:
            out[k] = v
    out["decoder_hs"] = hs[-1]  # (B, Q, 256)
    return out


@torch.no_grad()
def evaluate_val_text(
    student: DualNeckEfficientViTSam3Text,
    stu_transformer: nn.Module,
    stu_seg_head: nn.Module,
    sam3: nn.Module,
    proc: Any,
    val_items: list[dict[str, Any]],
    cat_text_cache: dict[str, dict[str, torch.Tensor]],
    device: str = "cuda",
) -> dict[str, float]:
    student.eval()
    stu_transformer.eval()
    stu_seg_head.eval()

    pos_ious, pos_hits, neg_fps, total_pos, total_neg = [], 0, 0, 0, 0
    pres_pos_vals, pres_neg_vals, qmax_pos_vals, qmax_neg_vals = [], [], [], []

    for item in val_items:
        x_s = item["x_student"].unsqueeze(0).to(device)
        h, w = item["hw"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fpn = student.forward_grounding_fpn(x_s)
            pos_enc = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
            base_bout = {"vision_features": fpn[-1], "vision_pos_enc": pos_enc, "backbone_fpn": fpn}

            for cname, gt_u in item["pos_unions"].items():
                total_pos += 1
                bout = {**base_bout, **cat_text_cache[cname]}
                out = forward_grounding_with_head(
                    sam3, stu_transformer, stu_seg_head, bout, proc.find_stage, sam3._get_dummy_prompt()
                )
                pres = out["presence_logit_dec"].float().sigmoid()
                pres_pos_vals.append(float(pres.item()))
                qmax_pos_vals.append(float(out["pred_logits"].float().sigmoid().max().item()))
                probs = (out["pred_logits"].float().sigmoid() * pres.unsqueeze(1)).squeeze(-1)
                keep = probs > 0.5
                if keep.any():
                    masks = F.interpolate(
                        out["pred_masks"][keep].unsqueeze(1).float(), (h, w), mode="bilinear", align_corners=False
                    ).sigmoid() > 0.5
                    pred_u = masks.any(dim=0).squeeze(0).cpu().numpy().astype(bool)
                    pos_hits += 1
                    pos_ious.append(float(compute_iou(pred_u, gt_u)))
                else:
                    pos_ious.append(0.0)

            for cname in item["neg_cats"]:
                total_neg += 1
                bout = {**base_bout, **cat_text_cache[cname]}
                out = forward_grounding_with_head(
                    sam3, stu_transformer, stu_seg_head, bout, proc.find_stage, sam3._get_dummy_prompt()
                )
                pres = out["presence_logit_dec"].float().sigmoid()
                pres_neg_vals.append(float(pres.item()))
                qmax_neg_vals.append(float(out["pred_logits"].float().sigmoid().max().item()))
                probs = (out["pred_logits"].float().sigmoid() * pres.unsqueeze(1)).squeeze(-1)
                if (probs > 0.5).any():
                    neg_fps += 1

    prec = pos_hits / max(1, pos_hits + neg_fps)
    rec = pos_hits / max(1, total_pos)
    f1 = 100.0 * (2.0 * prec * rec / max(1e-8, prec + rec))
    return {
        "pos_mIoU": round(float(np.mean(pos_ious)), 2),
        "pos_recall": round(100.0 * rec, 2),
        "neg_fp_rate": round(100.0 * neg_fps / max(1, total_neg), 2),
        "presence_F1": round(f1, 2),
        "mean_pres_pos": round(float(np.mean(pres_pos_vals)), 3),
        "mean_pres_neg": round(float(np.mean(pres_neg_vals)), 3),
        "mean_qmax_pos": round(float(np.mean(qmax_pos_vals)), 3),
        "mean_qmax_neg": round(float(np.mean(qmax_neg_vals)), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step1_ckpt", type=str, default="", help="Optional pre-warmed dual-neck checkpoint; if empty, runs built-in FPN neck warmup")
    parser.add_argument("--resume_ckpt", type=str, default="", help="Optional Step-2 checkpoint to resume full (evit_sam, grounding_neck, transformer, seg_head) weights from")
    parser.add_argument("--data_seed", type=int, default=2026, help="Random seed for shuffling manifest_50000 training subset")
    parser.add_argument("--base_l0_ckpt", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/dereg_kd_l0/dereg_kd_best.pt")
    parser.add_argument("--data_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3")
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--freeze_backbone", action="store_true", help="Keep EfficientViT-L0 100% frozen (zero interactive regression)")
    parser.add_argument("--neck_warmup_steps", type=int, default=800, help="Initial FPN-only warmup steps on fresh grounding neck")
    parser.add_argument("--max_train_images", type=int, default=14000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr_head", type=float, default=6e-5)
    parser.add_argument("--lr_neck", type=float, default=2e-4)
    parser.add_argument("--lr_backbone", type=float, default=1.5e-5)
    parser.add_argument("--lambda_interactive_anchor", type=float, default=0.5)
    parser.add_argument("--val_images", type=int, default=100)
    args = parser.parse_args()

    ensure_repo_paths(args.repos_dir)
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    device = "cuda"
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Step 2 Text-Grounding Realignment (freeze_backbone={args.freeze_backbone}) ===")
    sam3 = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False,
        device=device,
        eval_mode=True,
        enable_segmentation=True,
        enable_inst_interactivity=True,
    )
    sam3.eval()
    for p in sam3.parameters():
        p.requires_grad_(False)
    proc = Sam3Processor(sam3, device=device, confidence_threshold=0.5)

    # Load Base EfficientViT-SAM-L0 student & attach clean stabilized GroundingFPNNeck
    wrap = EfficientViTSamWrapper("efficientvit-sam-l0", args.base_l0_ckpt, args.repos_dir, device)
    wrap.model.float()
    student = DualNeckEfficientViTSam3Text(wrap.model, EfficientViTGroundingNeck()).to(device)
    if args.step1_ckpt:
        s1 = torch.load(args.step1_ckpt, map_location="cpu", weights_only=False)
        student.evit_sam.load_state_dict(s1["evit_sam_state_dict"])
        student.grounding_neck.load_state_dict(s1["grounding_neck_state_dict"])

    # Load manifest early so optional neck warmup can run cleanly
    manifest = json.loads((data_dir / "cache" / "manifest_50000.json").read_text())

    # Optional Stage 1 built-in FPN neck warmup (only trains 6.5M grounding neck, keeps backbone 100% frozen)
    warmup_cache_path = out_dir / "warmup.pt"
    if args.resume_ckpt:
        print(f"=== Skipping Stage 1 warmup (resuming full Step-2 checkpoint from {args.resume_ckpt}) ===")
    elif not args.step1_ckpt and warmup_cache_path.exists():
        print(f"=== Loading cached Stage 1 FPN neck warmup from {warmup_cache_path} ===")
        w_ckpt = torch.load(warmup_cache_path, map_location="cpu", weights_only=False)
        student.grounding_neck.load_state_dict(w_ckpt["grounding_neck_state_dict"])
    elif not args.step1_ckpt and args.neck_warmup_steps > 0:
        print(f"=== Built-in Stage 1 FPN Neck Warmup ({args.neck_warmup_steps} steps @ batch=8) ===")
        for p in student.parameters():
            p.requires_grad_(False)
        for p in student.grounding_neck.parameters():
            p.requires_grad_(True)
        w_ids = list(range(len(manifest)))
        random.Random(777).shuffle(w_ids)
        w_ids = w_ids[: args.neck_warmup_steps * 8 + 16]
        w_ds = TextDistillDataset(manifest, w_ids, img_size=512)
        w_loader = DataLoader(w_ds, batch_size=8, shuffle=True, num_workers=2, pin_memory=True, collate_fn=collate_fn, drop_last=True)
        w_opt = torch.optim.AdamW(list(student.grounding_neck.parameters()), lr=6e-5, weight_decay=1e-2)
        w_sched = torch.optim.lr_scheduler.CosineAnnealingLR(w_opt, T_max=args.neck_warmup_steps, eta_min=2e-5)
        student.train()
        set_bn_eval(student.evit_sam.image_encoder)
        t_w0 = time.perf_counter()
        w_loss_acc = 0.0
        for wi, wb in enumerate(w_loader):
            if wi >= args.neck_warmup_steps:
                break
            pils = [Image.fromarray(r) for r in wb["rgbs"]]
            xs = wb["x_student"].to(device, non_blocking=True)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                t_st = proc.set_image_batch(pils)
                t_fpn = t_st["backbone_out"]["backbone_fpn"]
            w_opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s_fpn = student.forward_grounding_fpn(xs)
                l_fpn = torch.tensor(0.0, device=device, dtype=torch.float32)
                for lvl, std_l, w_l in ((0, 0.02, 0.35), (1, 1.29, 0.75), (2, 0.74, 1.50)):
                    s_l = s_fpn[lvl].float()
                    t_l = F.interpolate(t_fpn[lvl].float(), size=s_l.shape[-2:], mode="bilinear", align_corners=False)
                    l_fpn = l_fpn + w_l * (F.smooth_l1_loss(s_l / std_l, t_l / std_l, beta=1.0) + 0.5 * F.mse_loss(channel_layer_norm_2d(s_l), channel_layer_norm_2d(t_l)))
                l_fpn = l_fpn / 2.6
            l_fpn.backward()
            torch.nn.utils.clip_grad_norm_(student.grounding_neck.parameters(), 1.0)
            w_opt.step()
            w_sched.step()
            w_loss_acc += float(l_fpn.item())
            if (wi + 1) % 100 == 0 or (wi + 1) == args.neck_warmup_steps:
                stds = [round(f.float().std().item(), 3) for f in s_fpn]
                print(f"  [Warmup {wi+1}/{args.neck_warmup_steps}] fpn_loss={w_loss_acc/(wi+1):.4f} s_stds={stds} ({time.perf_counter()-t_w0:.0f}s)")
        torch.save({"grounding_neck_state_dict": student.grounding_neck.state_dict()}, warmup_cache_path)
        print(f"  Saved Stage 1 warmup cache to {warmup_cache_path}")

    # Clone SAM 3's compact 23.35M grounding head (transformer + seg_head) for 1-to-1 realignment!
    # SAM 3's language_backbone (353.7M) & dot_prod_scoring (1.18M) remain 100% FROZEN!
    # Keep stu_transformer & stu_seg_head in eval() mode during gradient updates: they contain no
    # BatchNorm layers, eval() disables SAM 3's buggy activation checkpointing wrapper (which asserts
    # use_act_checkpoint when training=True and mismatches bfloat16 autocast on recompute), and keeps
    # dropout=0.0 for deterministic 1-to-1 query distillation against the frozen teacher.
    stu_transformer = copy.deepcopy(sam3.transformer).float().to(device)
    stu_seg_head = copy.deepcopy(sam3.segmentation_head).float().to(device)
    if args.resume_ckpt:
        res_p = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        student.evit_sam.load_state_dict(res_p["evit_sam_state_dict"], strict=True)
        student.grounding_neck.load_state_dict(res_p["grounding_neck_state_dict"], strict=True)
        stu_transformer.load_state_dict(res_p["transformer_state_dict"], strict=True)
        stu_seg_head.load_state_dict(res_p["seg_head_state_dict"], strict=True)
        print(f"Loaded full resumed Step-2 state from {args.resume_ckpt} (prev val={res_p.get('val_coco_text')})")
    stu_transformer.eval()
    stu_seg_head.eval()
    for p in stu_transformer.parameters():
        p.requires_grad_(True)
    for p in stu_seg_head.parameters():
        p.requires_grad_(True)

    for p in student.parameters():
        p.requires_grad_(False)
    for p in student.grounding_neck.parameters():
        p.requires_grad_(True)

    param_groups = [
        {"params": list(stu_transformer.parameters()) + list(stu_seg_head.parameters()), "lr": args.lr_head},
        {"params": list(student.grounding_neck.parameters()), "lr": args.lr_neck},
    ]
    if not args.freeze_backbone:
        # Adapt only the global linear-attention semantic stages (stage3, stage4) + interactive neck
        # to avoid low-level stage0/1 BN drift while preserving interactive accuracy.
        bb_params = []
        for name, p in student.evit_sam.image_encoder.named_parameters():
            if any(k in name for k in ("stages.3", "stages.4", "neck")):
                p.requires_grad_(True)
                bb_params.append(p)
        param_groups.append({"params": bb_params, "lr": args.lr_backbone})
        print(f"Joint mode: unfreezing {sum(p.numel() for p in bb_params)/1e6:.2f}M semantic backbone params (stage3/4+neck) at lr={args.lr_backbone}")

    head_m = (sum(p.numel() for p in stu_transformer.parameters()) + sum(p.numel() for p in stu_seg_head.parameters())) / 1e6
    print(f"Realigning compact grounding head ({head_m:.2f}M) + dual neck (6.51M) | dot_prod_scoring & text_encoder FROZEN")

    # Prepare validation set & pre-cache text embeddings for COCO + open-vocab phrases
    coco_val = json.loads((data_dir / "datasets" / "annotations" / "instances_val2017.json").read_text())
    cat_id_to_name = {c["id"]: c["name"] for c in coco_val["categories"]}
    all_cat_names = sorted(cat_id_to_name.values())
    all_phrases = sorted(set(all_cat_names) | set(OPEN_VOCAB_PHRASES))

    # Build train2017 image_id -> present category names lookup (fast ~2s load)
    print("Loading COCO train2017 category lookup...")
    coco_tr = json.loads((data_dir / "datasets" / "annotations" / "instances_train2017.json").read_text())
    train_img_id_to_cats: dict[int, list[str]] = {}
    for ann in coco_tr["annotations"]:
        if not ann.get("iscrowd", 0) and ann["category_id"] in cat_id_to_name:
            train_img_id_to_cats.setdefault(ann["image_id"], []).append(cat_id_to_name[ann["category_id"]])
    train_img_id_to_cats = {k: sorted(set(v)) for k, v in train_img_id_to_cats.items()}
    del coco_tr
    print(f"Indexed {len(train_img_id_to_cats)} COCO train images with category names.")

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        text_cache = {ph: sam3.backbone.forward_text([ph], device=device) for ph in all_phrases}
    print(f"Cached {len(text_cache)} SAM 3 text embeddings (80 COCO + {len(all_phrases)-len(all_cat_names)} open-vocab phrases).")

    img_id_to_info = {im["id"]: im for im in coco_val["images"]}
    img_id_to_anns: dict[int, list[dict[str, Any]]] = {}
    for ann in coco_val["annotations"]:
        if not ann.get("iscrowd", 0):
            img_id_to_anns.setdefault(ann["image_id"], []).append(ann)

    val_ids = sorted(img_id_to_anns.keys())
    rng = random.Random(42)
    rng.shuffle(val_ids)
    eval_ids = val_ids[: args.val_images]
    val_reader = LazyZipReader(str(data_dir / "datasets" / "val2017.zip"))
    val_items = []
    for img_id in eval_ids:
        info = img_id_to_info[img_id]
        rgb = val_reader.read_rgb(f"val2017/{info['file_name']}")
        h, w = rgb.shape[:2]
        pos_unions: dict[str, np.ndarray] = {}
        for ann in img_id_to_anns[img_id]:
            cname = cat_id_to_name[ann["category_id"]]
            m = decode_coco_ann_mask(ann, h, w)
            if m is not None:
                pos_unions[cname] = m.copy() if cname not in pos_unions else (pos_unions[cname] | m)
        absent = [c for c in all_cat_names if c not in pos_unions]
        val_items.append({
            "x_student": preprocess_squash_512(rgb, 512),
            "hw": (h, w),
            "pos_unions": pos_unions,
            "neg_cats": rng.sample(absent, k=min(2, len(absent))),
        })

    # Baseline check before Step 2 realignment
    init_val = evaluate_val_text(student, stu_transformer, stu_seg_head, sam3, proc, val_items, text_cache, device)
    print(f"==> Epoch 0 (Before Step 2 Realignment) Val COCO Text: {init_val}")

    # Build training loader (manifest already loaded above)
    train_ids = list(range(len(manifest)))
    random.Random(args.data_seed).shuffle(train_ids)
    train_ids = train_ids[: args.max_train_images]
    ds = TextDistillDataset(manifest, train_ids, img_size=512)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, collate_fn=collate_fn, drop_last=True)

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-2)
    total_steps = args.epochs * len(loader)
    warmup = min(400, max(50, total_steps // 20))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_miou = init_val["pos_mIoU"]
    history = [{"epoch": 0, "val_coco_text": init_val}]

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        student.train()
        set_bn_eval(student.evit_sam.image_encoder)
        stu_transformer.eval()
        stu_seg_head.eval()

        ep_loss, ep_logit, ep_mask, ep_box, ep_fpn = 0.0, 0.0, 0.0, 0.0, 0.0
        win_loss, win_logit, win_mask, win_box, win_fpn, win_n = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        n_steps = 0

        for step_idx, batch in enumerate(loader):
            rgbs = batch["rgbs"]
            image_ids = batch["image_ids"]
            x_s = batch["x_student"].to(device, non_blocking=True)
            pil_batch = [Image.fromarray(r) for r in rgbs]

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                t_state = proc.set_image_batch(pil_batch)
                t_grd_fpn = t_state["backbone_out"]["backbone_fpn"]
                t_sam2_top = t_state["backbone_out"]["sam2_backbone_out"]["backbone_fpn"][2]

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if not args.freeze_backbone:
                    s_fpn, s_sam = student.forward_both(x_s)
                else:
                    s_fpn = student.forward_grounding_fpn(x_s)
                    s_sam = None

                # Auxiliary 3-level FPN anchor loss (SmoothL1 prevents scale spikes)
                l_fpn = torch.tensor(0.0, device=device, dtype=torch.float32)
                for lvl, std_l, w_l in ((0, 0.02, 0.35), (1, 1.29, 0.75), (2, 0.74, 1.50)):
                    s_l = s_fpn[lvl].float()
                    t_l = F.interpolate(t_grd_fpn[lvl].float(), size=s_l.shape[-2:], mode="bilinear", align_corners=False)
                    l_fpn = l_fpn + w_l * (F.smooth_l1_loss(s_l / std_l, t_l / std_l, beta=1.0) + 0.5 * F.mse_loss(channel_layer_norm_2d(s_l), channel_layer_norm_2d(t_l)))
                l_fpn = l_fpn / 2.6

                l_logit_acc = torch.tensor(0.0, device=device, dtype=torch.float32)
                l_mask_acc = torch.tensor(0.0, device=device, dtype=torch.float32)
                l_box_acc = torch.tensor(0.0, device=device, dtype=torch.float32)
                n_prompts = 0

                for b_i in range(len(rgbs)):
                    present = train_img_id_to_cats.get(image_ids[b_i], [])
                    # Balanced prompt mix: up to 2 present COCO concepts + 1 absent/open-vocab prompt
                    prompts_b = []
                    if len(present) >= 2:
                        prompts_b.extend(random.sample(present, k=2))
                    elif len(present) == 1:
                        prompts_b.append(present[0])
                        prompts_b.append(random.choice(OPEN_VOCAB_PHRASES))
                    else:
                        prompts_b.append(random.choice(OPEN_VOCAB_PHRASES))
                    if random.random() < 0.65:
                        absent_pool = [c for c in all_cat_names if c not in present]
                        prompts_b.append(random.choice(absent_pool))
                    else:
                        prompts_b.append(random.choice(OPEN_VOCAB_PHRASES))

                    for cname in prompts_b:
                        txt_d = text_cache[cname]
                        with torch.no_grad():
                            t_fpn_b = [f[b_i : b_i + 1] for f in t_grd_fpn]
                            t_pos_b = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in t_fpn_b]
                            t_bout = {"vision_features": t_fpn_b[-1], "vision_pos_enc": t_pos_b, "backbone_fpn": t_fpn_b, **txt_d}
                            t_out = sam3.forward_grounding(
                                backbone_out=t_bout,
                                find_input=proc.find_stage,
                                geometric_prompt=sam3._get_dummy_prompt(),
                                find_target=None,
                            )

                        s_fpn_b = [f[b_i : b_i + 1] for f in s_fpn]
                        s_pos_b = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in s_fpn_b]
                        s_bout = {"vision_features": s_fpn_b[-1], "vision_pos_enc": s_pos_b, "backbone_fpn": s_fpn_b, **txt_d}
                        s_out = forward_grounding_with_head(
                            sam3, stu_transformer, stu_seg_head, s_bout, proc.find_stage, sam3._get_dummy_prompt()
                        )

                        with torch.amp.autocast("cuda", enabled=False):
                            # 1. Exact 1-to-1 presence logit + positive-query-reweighted 200-query distillation
                            t_pres = t_out["presence_logit_dec"].float()
                            s_pres = s_out["presence_logit_dec"].float()
                            l_pres = 2.0 * F.binary_cross_entropy_with_logits(s_pres, t_pres.sigmoid()) + 0.25 * F.mse_loss(s_pres, t_pres)

                            t_qlog = t_out["pred_logits"].float()  # (1, 200, 1)
                            s_qlog = s_out["pred_logits"].float()
                            t_qprob_raw = t_qlog.sigmoid()
                            # Reweight foreground queries (~1-3 of 200) so background queries (~198) cannot drown them
                            q_weights = 1.0 + 40.0 * t_qprob_raw
                            l_q_bce = (F.binary_cross_entropy_with_logits(s_qlog, t_qprob_raw, reduction="none") * q_weights).sum() / q_weights.sum()
                            l_q_mse = (F.mse_loss(s_qlog, t_qlog, reduction="none") * q_weights).sum() / q_weights.sum()
                            l_q = 4.0 * l_q_bce + 0.20 * l_q_mse

                            # 2. 1-to-1 box + mask distillation weighted by teacher query confidence!
                            t_qprob = (t_qlog.sigmoid() * t_pres.sigmoid().unsqueeze(1)).squeeze(-1).squeeze(0)  # (200,)
                            # Always supervise top-8 teacher queries (even on low-conf prompts) + all active queries (>0.15)
                            top_idx = torch.topk(t_qprob, k=8).indices
                            active_mask = t_qprob > 0.15
                            sel_idx = torch.unique(torch.cat([top_idx, torch.where(active_mask)[0]]))
                            w_q = (t_qprob[sel_idx] + 0.05)  # weight active queries strongly
                            w_q = w_q / w_q.sum()

                            # Box L1 loss on selected 1-to-1 queries
                            t_box = t_out["pred_boxes"].float()[0, sel_idx]  # (K, 4)
                            s_box = s_out["pred_boxes"].float()[0, sel_idx]
                            l_box = (F.l1_loss(s_box, t_box, reduction="none").mean(dim=-1) * w_q).sum()

                            # Mask soft-logit BCE + Dice on selected 1-to-1 queries
                            t_m = t_out["pred_masks"].float()[0, sel_idx]  # (K, Ht, Wt)
                            s_m = s_out["pred_masks"].float()[0, sel_idx]  # (K, Hs, Ws)
                            if t_m.shape[-2:] != s_m.shape[-2:]:
                                t_m = F.interpolate(t_m.unsqueeze(1), size=s_m.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
                            l_mbce = (F.binary_cross_entropy_with_logits(s_m, t_m.sigmoid(), reduction="none").mean(dim=(-2, -1)) * w_q).sum()
                            s_mp = s_m.sigmoid()
                            t_mp = (t_m > 0.0).float()
                            inter = (s_mp * t_mp).sum(dim=(-2, -1))
                            denom = s_mp.sum(dim=(-2, -1)) + t_mp.sum(dim=(-2, -1)) + 1.0
                            l_mdice = ((1.0 - 2.0 * inter / denom) * w_q).sum()

                            l_logit_acc = l_logit_acc + (l_pres + 1.5 * l_q)
                            l_box_acc = l_box_acc + l_box
                            l_mask_val = l_mbce + l_mdice
                            if "semantic_seg" in t_out and "semantic_seg" in s_out:
                                t_sem = t_out["semantic_seg"].float()
                                s_sem = s_out["semantic_seg"].float()
                                if t_sem.shape[-2:] != s_sem.shape[-2:]:
                                    t_sem = F.interpolate(t_sem, size=s_sem.shape[-2:], mode="bilinear", align_corners=False)
                                l_mask_val = l_mask_val + 0.5 * F.binary_cross_entropy_with_logits(s_sem, t_sem.sigmoid())
                            l_mask_acc = l_mask_acc + l_mask_val
                        n_prompts += 1

                if n_prompts > 0:
                    l_logit_acc = l_logit_acc / n_prompts
                    l_box_acc = l_box_acc / n_prompts
                    l_mask_acc = l_mask_acc / n_prompts

                loss = 0.4 * l_fpn + 1.5 * l_logit_acc + 2.0 * l_box_acc + 2.0 * l_mask_acc
                if not args.freeze_backbone and args.lambda_interactive_anchor > 0.0 and s_sam is not None:
                    t_sam2_64 = F.interpolate(t_sam2_top.float(), size=s_sam.shape[-2:], mode="bilinear", align_corners=False)
                    loss = loss + args.lambda_interactive_anchor * F.mse_loss(channel_layer_norm_2d(s_sam.float()), channel_layer_norm_2d(t_sam2_64))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(stu_transformer.parameters()) + list(stu_seg_head.parameters()) + list(student.parameters()), 2.0
            )
            optimizer.step()
            scheduler.step()

            n_steps += 1
            ep_loss += float(loss.item())
            ep_logit += float(l_logit_acc.item())
            ep_mask += float(l_mask_acc.item())
            ep_box += float(l_box_acc.item())
            ep_fpn += float(l_fpn.item())
            win_n += 1
            win_loss += float(loss.item())
            win_logit += float(l_logit_acc.item())
            win_mask += float(l_mask_acc.item())
            win_box += float(l_box_acc.item())
            win_fpn += float(l_fpn.item())

            if (step_idx + 1) in (10, 100) or (step_idx + 1) % 500 == 0 or (step_idx + 1) == len(loader):
                elapsed = time.perf_counter() - t_ep
                s_stds = [round(f.float().std().item(), 3) for f in s_fpn]
                print(
                    f"[Step2 Ep {epoch}/{args.epochs} | {step_idx+1}/{len(loader)}] "
                    f"loss={win_loss/win_n:.4f} logit={win_logit/win_n:.4f} mask={win_mask/win_n:.4f} "
                    f"box={win_box/win_n:.4f} fpn={win_fpn/win_n:.4f} s_stds={s_stds} ({elapsed:.0f}s)"
                )
                win_loss, win_logit, win_mask, win_box, win_fpn, win_n = 0.0, 0.0, 0.0, 0.0, 0.0, 0

            # Mid-epoch validation checkpoint every 1000 steps so we watch real-time accuracy climb!
            if (step_idx + 1) % 1000 == 0 and (step_idx + 1) < len(loader):
                mid_val = evaluate_val_text(student, stu_transformer, stu_seg_head, sam3, proc, val_items, text_cache, device)
                print(f"  --> [Mid Ep {epoch} step {step_idx+1}] Val COCO Text: {mid_val}")
                history.append({"epoch": round(epoch - 1 + (step_idx + 1) / len(loader), 2), "step": step_idx + 1, "val_coco_text": mid_val})
                (out_dir / "history.json").write_text(json.dumps(history, indent=2))
                student.train()
                set_bn_eval(student.evit_sam.image_encoder)
                stu_transformer.eval()
                stu_seg_head.eval()
                if mid_val["pos_mIoU"] > best_miou:
                    best_miou = mid_val["pos_mIoU"]
                    torch.save({
                        "freeze_backbone": args.freeze_backbone,
                        "epoch": epoch,
                        "step": step_idx + 1,
                        "val_coco_text": mid_val,
                        "evit_sam_state_dict": student.evit_sam.state_dict(),
                        "grounding_neck_state_dict": student.grounding_neck.state_dict(),
                        "transformer_state_dict": stu_transformer.state_dict(),
                        "seg_head_state_dict": stu_seg_head.state_dict(),
                    }, out_dir / "best.pt")
                    print(f"      [New Best] pos_mIoU={best_miou:.2f}% saved!")

        if not args.freeze_backbone:
            recalibrate_encoder_bn_stats(student.evit_sam.image_encoder, manifest, train_ids, num_images=256, batch_size=16, device=device)
        val_metrics = evaluate_val_text(student, stu_transformer, stu_seg_head, sam3, proc, val_items, text_cache, device)
        ep_rec = {
            "epoch": epoch,
            "train_loss": round(ep_loss / max(1, n_steps), 4),
            "val_coco_text": val_metrics,
            "elapsed_sec": round(time.perf_counter() - t_ep, 1),
        }
        history.append(ep_rec)
        print(f"==> Step2 Epoch {epoch} Val COCO Text: {val_metrics}")

        payload = {
            "freeze_backbone": args.freeze_backbone,
            "epoch": epoch,
            "val_coco_text": val_metrics,
            "evit_sam_state_dict": student.evit_sam.state_dict(),
            "grounding_neck_state_dict": student.grounding_neck.state_dict(),
            "transformer_state_dict": stu_transformer.state_dict(),
            "seg_head_state_dict": stu_seg_head.state_dict(),
        }
        torch.save(payload, out_dir / "last.pt")
        if val_metrics["pos_mIoU"] > best_miou:
            best_miou = val_metrics["pos_mIoU"]
            torch.save(payload, out_dir / "best.pt")
            print(f"    [New Best] pos_mIoU={best_miou:.2f}% saved to {out_dir / 'best.pt'}")
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    print(f"=== Step 2 Text-Grounding Realignment Complete! Best pos_mIoU={best_miou:.2f}% ===")


if __name__ == "__main__":
    main()
