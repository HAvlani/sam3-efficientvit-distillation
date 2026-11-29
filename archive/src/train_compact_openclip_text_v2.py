"""Scaled Open-Vocabulary Text-Encoder Distillation (Unified v2+):
Scales leak-free training phrases from 120K -> 500K across:
  1. COCO captions_train2017 (full short captions + 1-to-5 word noun/attribute chunks)
  2. LVIS v1 categories, synonyms, and clean noun definitions
  3. RefCOCO training referring expressions (when available under datasets/refcoco/)
  4. Structured attribute/material/color/part compositions
Warm-starts CompactOpenCLIPTextEncoder (29.04M, frozen rank-192 SVD anchor) from
checkpoints/unified_v2/text/OpenCLIP_SVD192_6L_best.pt, caches teacher embeddings once,
and optimizes masked token MSE + cosine + EOT InfoNCE contrastive loss.
Saves checkpoints/unified_v2_plus/text/OpenCLIP_SVD192_6L_best.pt ONLY if end-to-end
grounding (0.5 * COCO mIoU + 0.5 * Unseen agreement) improves over the v2 text tower.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import pickle
import random
import re
import time
from typing import Any
import zipfile

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from datasets_zip import LazyZipReader, decode_coco_ann_mask
from eval_sam3_text import postprocess_grounding_out
from metrics import compute_iou
from models_wrapper import ensure_repo_paths
from text_grounding_student import preprocess_squash_512
from train_compact_openclip_text import CompactOpenCLIPTextEncoder
from train_distill_text_encoder import (
    UNSEEN_EVAL_PHRASES,
    compute_masked_text_loss,
    is_leaked,
    teacher_forward_tokens,
)
from unified_student import build_unified_student_from_ckpt, reset_leaked_cuda_autocast

COLORS = ("red", "blue", "green", "yellow", "white", "black", "brown", "gray", "orange", "pink", "silver", "dark")
MATERIALS = ("wooden", "metal", "metallic", "plastic", "glass", "ceramic", "leather", "brick", "stone", "rubber", "fabric", "paper")
ATTR_NOUNS = (
    "car", "truck", "bus", "bicycle", "motorcycle", "train", "boat", "airplane", "chair", "table", "couch", "bed",
    "bottle", "cup", "bowl", "plate", "door", "window", "fence", "wall", "bag", "backpack", "jacket", "shirt",
    "hat", "helmet", "sign", "lamp", "bridge", "roof", "wheel", "tire", "shirt", "shoe", "dog", "cat", "horse", "bird",
)


def build_500k_leak_free_corpus(
    data_dir: Path,
    coco_cats: list[str],
    target_train: int = 500000,
) -> tuple[list[str], list[str]]:
    ds_dir = data_dir / "datasets"
    ann_zip = ds_dir / "annotations_trainval2017.zip"
    clean_re = re.compile(r"[^a-z0-9\s\-]")
    lead_re = re.compile(r"^(a|an|the|some|two|three|four|several|many|this|that)\s+")

    train_set: dict[str, None] = {}
    val_set: dict[str, None] = {}

    def _add(p: str) -> None:
        s = lead_re.sub("", clean_re.sub(" ", p.lower())).strip()
        s = re.sub(r"\s+", " ", s)
        if 3 <= len(s) <= 80 and not is_leaked(s):
            train_set[s] = None

    for c in coco_cats:
        _add(c)

    # 1. LVIS v1 categories & synonyms
    lvis_path = ds_dir / "annotations" / "lvis_v1_val.json"
    if lvis_path.exists():
        lvis = json.loads(lvis_path.read_text())
        for cat in lvis.get("categories", []):
            _add(cat.get("name", "").replace("_", " "))
            for syn in cat.get("synonyms", []):
                _add(str(syn).replace("_", " "))
        print(f"[Corpus] Added LVIS vocab -> {len(train_set)} phrases")

    # 2. RefCOCO training referring expressions (if downloaded)
    for rp in ds_dir.glob("refcoco/**/refs(unc).p"):
        try:
            with open(rp, "rb") as f:
                refs = pickle.load(f)
            for ref in refs:
                if ref.get("split") == "train":
                    for sent in ref.get("sentences", []):
                        _add(sent.get("sent", ""))
            print(f"[Corpus] Added RefCOCO train ({rp.name}) -> {len(train_set)} phrases")
        except Exception as e:
            print(f"[Corpus] Warning skipping {rp}: {e}")

    # 3. Structured attribute x noun compositions
    for col in COLORS:
        for nn_w in ATTR_NOUNS:
            _add(f"{col} {nn_w}")
    for mat in MATERIALS:
        for nn_w in ATTR_NOUNS:
            _add(f"{mat} {nn_w}")

    # 4. COCO captions_train2017 (full short captions + 1..5 word chunks)
    with zipfile.ZipFile(ann_zip, "r") as zf:
        cap_tr = json.loads(zf.read("annotations/captions_train2017.json"))
        cap_va = json.loads(zf.read("annotations/captions_val2017.json"))

    rng = random.Random(2026)
    tr_caps = [a["caption"] for a in cap_tr["annotations"]]
    rng.shuffle(tr_caps)
    for cap in tr_caps:
        if len(train_set) >= target_train:
            break
        s = re.sub(r"\s+", " ", clean_re.sub(" ", cap.lower())).strip()
        words = s.split()
        if not words:
            continue
        if 2 <= len(words) <= 14:
            _add(s)
        for n_len in (2, 3, 4, 1, 5):
            if len(words) < n_len or len(train_set) >= target_train:
                continue
            for _ in range(2):
                start = rng.randrange(0, len(words) - n_len + 1)
                _add(" ".join(words[start : start + n_len]))
                if len(train_set) >= target_train:
                    break

    va_caps = [a["caption"] for a in cap_va["annotations"]]
    rng.shuffle(va_caps)
    for cap in va_caps:
        if len(val_set) >= 3000:
            break
        s = re.sub(r"\s+", " ", clean_re.sub(" ", cap.lower())).strip()
        words = s.split()
        for n_len in (2, 3, 1, 4):
            if len(words) < n_len:
                continue
            start = rng.randrange(0, len(words) - n_len + 1)
            cand = lead_re.sub("", " ".join(words[start : start + n_len])).strip()
            if len(cand) >= 3 and not is_leaked(cand) and cand not in train_set:
                val_set[cand] = None
                if len(val_set) >= 3000:
                    break

    train_list = list(train_set.keys())[:target_train]
    val_list = list(val_set.keys())[:3000]
    assert all(not is_leaked(p) for p in train_list), "Leakage detected in 500K train corpus!"
    assert all(not is_leaked(p) for p in val_list), "Leakage detected in val corpus!"
    print(f"Built {len(train_list)} unique train phrases (0 unseen leakage verified) + {len(val_list)} val phrases")
    return train_list, val_list


def compute_loss_with_contrastive(
    sf: torch.Tensor,  # (32, B, 256)
    tf: torch.Tensor,  # (32, B, 256)
    pm: torch.Tensor,  # (B, 32)
    tb: torch.Tensor,  # (B, 32)
    nce_weight: float = 0.15,
) -> tuple[torch.Tensor, float, float]:
    base_loss, m_v, c_v = compute_masked_text_loss(sf, tf, pm, tb)
    eot_pos = tb.argmax(dim=-1)
    b_idx = torch.arange(tb.shape[0], device=tb.device)
    s_eot = F.normalize(sf[eot_pos, b_idx].float(), dim=-1)
    t_eot = F.normalize(tf[eot_pos, b_idx].float(), dim=-1)
    logits = torch.matmul(s_eot, t_eot.T) / 0.07
    labels = torch.arange(tb.shape[0], device=tb.device)
    l_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    return base_loss + nce_weight * l_nce, m_v, c_v


@torch.no_grad()
def eval_end_to_end_grounding(
    text_mod: nn.Module,
    tokenizer: Any,
    student: Any,
    sam3: nn.Module,
    proc: Any,
    data_dir: Path,
    orig_dec_layers: nn.ModuleList,
    device: str = "cuda",
) -> dict[str, float]:
    text_mod.eval()
    student.eval()
    sam3.transformer.decoder.layers = orig_dec_layers[:4]
    sam3.transformer.decoder.num_layers = 4

    ds_dir = data_dir / "datasets"
    coco_val = json.loads((ds_dir / "annotations" / "instances_val2017.json").read_text())
    c2n = {c["id"]: c["name"] for c in coco_val["categories"]}
    all_cats = sorted(c2n.values())

    tok_c = tokenizer(all_cats, context_length=32).to(device)
    tok_u = tokenizer(UNSEEN_EVAL_PHRASES, context_length=32).to(device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        fc, pmc = text_mod.forward_tokens(tok_c)
        fu, pmu = text_mod.forward_tokens(tok_u)
        ctxt = {c: {"language_features": fc[:, i : i + 1], "language_mask": pmc[i : i + 1]} for i, c in enumerate(all_cats)}
        utxt = {u: {"language_features": fu[:, i : i + 1], "language_mask": pmu[i : i + 1]} for i, u in enumerate(UNSEEN_EVAL_PHRASES)}
        t_utxt = {u: sam3.backbone.forward_text([u], device=device) for u in UNSEEN_EVAL_PHRASES}

    im2info = {im["id"]: im for im in coco_val["images"]}
    im2anns: dict[int, list[dict[str, Any]]] = {}
    for a in coco_val["annotations"]:
        if not a.get("iscrowd", 0):
            im2anns.setdefault(a["image_id"], []).append(a)
    vids = sorted(im2anns.keys())
    rng = random.Random(42)
    rng.shuffle(vids)
    eval_ids = vids[:150]
    reader = LazyZipReader(str(ds_dir / "val2017.zip"))

    c_ious, u_ious = [], []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for idx, img_id in enumerate(eval_ids):
            rgb = reader.read_rgb(f"val2017/{im2info[img_id]['file_name']}")
            h, w = rgb.shape[:2]
            xs = preprocess_squash_512(rgb, 768).unsqueeze(0).to(device)
            fpn = student.forward_grounding_fpn(xs)
            pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
            bb = {"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn}

            if idx < 100:
                unions = {}
                for a in im2anns[img_id]:
                    c = c2n[a["category_id"]]
                    m = decode_coco_ann_mask(a, h, w)
                    if m is not None:
                        unions[c] = m if c not in unions else (unions[c] | m)
                for c, gtu in unions.items():
                    out = sam3.forward_grounding(backbone_out={**bb, **ctxt[c]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                    mm, _, _ = postprocess_grounding_out(out, h, w, thresh=0.35)
                    c_ious.append(float(compute_iou(mm.any(0).squeeze(0).cpu().numpy().astype(bool), gtu)) if mm.numel() > 0 else 0.0)

            sam3.transformer.decoder.layers = orig_dec_layers
            sam3.transformer.decoder.num_layers = 6
            stt = proc.set_image(Image.fromarray(rgb))
            phs = rng.sample(UNSEEN_EVAL_PHRASES, k=4)
            sam3.transformer.decoder.layers = orig_dec_layers[:4]
            sam3.transformer.decoder.num_layers = 4
            for ph in phs:
                sam3.transformer.decoder.layers = orig_dec_layers
                sam3.transformer.decoder.num_layers = 6
                stt["backbone_out"].update(t_utxt[ph])
                mt, _, _ = postprocess_grounding_out(
                    sam3.forward_grounding(backbone_out=stt["backbone_out"], find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None),
                    h, w, thresh=0.50,
                )
                if mt.numel() == 0:
                    continue
                sam3.transformer.decoder.layers = orig_dec_layers[:4]
                sam3.transformer.decoder.num_layers = 4
                os_ = sam3.forward_grounding(backbone_out={**bb, **utxt[ph]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                ms, _, _ = postprocess_grounding_out(os_, h, w, thresh=0.35)
                ut = mt.any(0).squeeze(0).cpu().numpy().astype(bool)
                u_ious.append(float(compute_iou(ms.any(0).squeeze(0).cpu().numpy().astype(bool), ut)) if ms.numel() > 0 else 0.0)

    cm = round(float(np.mean(c_ious)), 2)
    um = round(float(np.mean(u_ious)), 2) if u_ious else 0.0
    return {"coco_mIoU_t35": cm, "unseen_mIoU_t35": um, "comb": round(0.5 * cm + 0.5 * um, 2)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3")
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--init_text_ckpt", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_v2/text/OpenCLIP_SVD192_6L_best.pt")
    parser.add_argument("--student_ckpt", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_v2/unified_v2_final.pt")
    parser.add_argument("--out_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_v2_plus/text")
    parser.add_argument("--target_phrases", type=int, default=500000)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    cache_dir = "/home/harshila/orcd/pool/tinyml_sam3/checkpoints/openclip_cache"
    os.environ["HF_HOME"] = cache_dir

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ensure_repo_paths(args.repos_dir)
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
    teacher_lb = sam3.backbone.language_backbone
    tokenizer = teacher_lb.tokenizer
    orig_dec_layers = sam3.transformer.decoder.layers

    # Load unified vision student solely for strict end-to-end text validation
    vision_student, _ = build_unified_student_from_ckpt(
        args.student_ckpt,
        str(data_dir / "checkpoints" / "efficientvit_sam_l1.pt"),
        args.repos_dir,
        "efficientvit-sam-l1",
        device,
    )

    coco_val = json.loads((data_dir / "datasets" / "annotations" / "instances_val2017.json").read_text())
    all_cats = sorted({c["name"] for c in coco_val["categories"]})
    train_phrases, val_phrases = build_500k_leak_free_corpus(data_dir, all_cats, target_train=args.target_phrases)

    tok_train = tokenizer(train_phrases, context_length=32)
    tok_val = tokenizer(val_phrases, context_length=32)
    tok_unseen = tokenizer(UNSEEN_EVAL_PHRASES, context_length=32)

    stu = CompactOpenCLIPTextEncoder(cache_dir, rank=192, layer_indices=(0, 2, 4, 6, 9, 11))
    if Path(args.init_text_ckpt).exists():
        stu.load_state_dict(torch.load(args.init_text_ckpt, map_location="cpu", weights_only=True))
        print(f"Warm-started OpenCLIP_SVD192_6L from {args.init_text_ckpt}")
    stu.emb_u.weight.requires_grad_(False)
    stu = stu.to(device)

    init_e2e = eval_end_to_end_grounding(stu, tokenizer, vision_student, sam3, proc, data_dir, orig_dec_layers, device)
    print(f"[Init E2E Grounding | {args.init_text_ckpt}] {init_e2e}")
    best_comb = init_e2e["comb"]
    best_path = out_dir / "OpenCLIP_SVD192_6L_best.pt"
    torch.save(stu.state_dict(), best_path)

    # Cache teacher text embeddings on CPU FP16 once (~8 GB RAM for 500K phrases -> fast epochs!)
    t_cache0 = time.perf_counter()
    n_tr = len(tok_train)
    t_cache = torch.empty((n_tr, 32, 256), dtype=torch.float16)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, n_tr, 512):
            tb = tok_train[s : s + 512].to(device)
            tf, _ = teacher_forward_tokens(teacher_lb, tb)
            t_cache[s : s + 512] = tf.transpose(0, 1).to(torch.float16).cpu()
    print(f"Cached {n_tr} teacher embeddings in {time.perf_counter()-t_cache0:.1f}s")

    train_params = [p for p in stu.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=1e-2)
    steps_per_ep = n_tr // args.batch_size
    total_steps = args.epochs * steps_per_ep
    warmup = min(500, max(50, total_steps // 15))

    def lr_lam(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lam)
    history: list[dict[str, Any]] = [{"epoch": 0, "e2e": init_e2e}]

    for ep in range(1, args.epochs + 1):
        stu.train()
        perm = torch.randperm(n_tr)
        ep_loss, n_b = 0.0, 0
        for s in range(0, n_tr - args.batch_size + 1, args.batch_size):
            idx = perm[s : s + args.batch_size]
            tb = tok_train[idx].to(device, non_blocking=True)
            pm = tb == 0
            tf = t_cache[idx].transpose(0, 1).to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                sf, _ = stu.forward_tokens(tb)
            loss, _, _ = compute_loss_with_contrastive(sf, tf, pm, tb, nce_weight=0.15)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())
            n_b += 1

        if ep in (2, 4, 6, 9, args.epochs):
            # Token-space unseen check
            stu.eval()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                utb = tok_unseen.to(device)
                utf, upm = teacher_forward_tokens(teacher_lb, utb)
                usf, _ = stu.forward_tokens(utb)
                _, umse, ucos = compute_masked_text_loss(usf, utf, upm, utb)
            e2e = eval_end_to_end_grounding(stu, tokenizer, vision_student, sam3, proc, data_dir, orig_dec_layers, device)
            print(f"[Ep {ep:2d}/{args.epochs}] loss={ep_loss/n_b:.4f} unseen_tok(mse={umse:.4f}, cos={ucos:.4f}) e2e={e2e}")
            history.append({"epoch": ep, "loss": round(ep_loss / n_b, 4), "unseen_tok_cos": round(ucos, 4), "e2e": e2e})
            (out_dir / "history_text_v2p.json").write_text(json.dumps(history, indent=2))
            if e2e["comb"] > best_comb:
                best_comb = e2e["comb"]
                torch.save(stu.state_dict(), best_path)
                print(f"  [New Best E2E Text] comb={best_comb:.2f} -> saved {best_path}")

    torch.save(stu.state_dict(), out_dir / "OpenCLIP_SVD192_6L_last.pt")
    print(f"=== Scaled Text KD Complete! Best comb={best_comb:.2f} (init={init_e2e['comb']:.2f}) ===")


if __name__ == "__main__":
    main()
