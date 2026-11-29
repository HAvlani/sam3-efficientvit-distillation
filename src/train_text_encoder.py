"""Canonical Open-Vocabulary Text Encoder Distillation & Frozen-Head Calibration (`OpenCLIP_SVD192_6L`):
Combines:
  - Stage A (500K Rich Open-World Phrase Alignment with Norm Preservation): distills SAM 3's
    `353.72M` `VETextEncoder` into the `29.04M` `StandaloneCompactTextEncoder` across COCO captions,
    LVIS v1 categories/synonyms/definitions, RefCOCO train expressions, and attribute/part compositions
    (strictly verified 0 unseen leakage), adding token L2-norm matching alongside MSE, Cosine, EOT,
    and InfoNCE losses to eliminate `dot_prod_scoring` logit attenuation.
  - Stage B (Frozen SAM 3 `6E/4D` Cross-Modal Presence & Query-Logit Calibration): refines the text
    encoder directly through SAM 3's 100%-frozen cross-modal encoder + 4L decoder over paired
    training image + caption-chunk/category prompts alongside a `500K` token anchor.
Saves checkpoints/unified_v4/text/OpenCLIP_SVD192_6L_best.pt strictly if held-out combined
grounding score (`0.45 * COCO_mIoU_t35 + 0.55 * Unseen_mIoU_t35`) improves without raising Neg FP.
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
from metrics import compute_iou
from models_wrapper import ensure_repo_paths
from predictor import StandaloneCompactTextEncoder
from unified_student import (
    DEFAULT_DATA_DIR,
    DEFAULT_REPOS_DIR,
    build_unified_student_from_ckpt,
    preprocess_image,
    reset_leaked_cuda_autocast,
)

UNSEEN_EVAL_PHRASES = [
    "baseball helmet", "red double decker bus", "person wearing glasses", "wooden furniture",
    "front wheel", "white shirt", "green grass", "traffic sign", "brick wall", "animal head",
    "metallic pole", "blue sky", "building facade", "tree branch", "car headlight", "footwear",
    "baseball cap", "wooden bench", "eyeglasses", "striped animal",
]

BANNED_SUBSTRINGS = {
    "baseball helmet", "double decker", "wearing glasses", "wooden furniture",
    "front wheel", "white shirt", "green grass", "traffic sign", "brick wall",
    "animal head", "metallic pole", "blue sky", "building facade", "tree branch",
    "car headlight", "footwear", "baseball cap", "wooden bench", "eyeglasses", "striped animal",
}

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

COLORS = ("red", "blue", "green", "yellow", "white", "black", "brown", "gray", "orange", "pink", "silver", "dark", "golden", "purple", "beige")
MATERIALS = ("wooden", "metal", "metallic", "plastic", "glass", "ceramic", "leather", "brick", "stone", "rubber", "fabric", "paper", "concrete", "steel")
TEXTURES = ("striped", "spotted", "checkered", "shiny", "rusty", "large", "small", "tall", "old", "broken", "open", "closed")
ATTR_NOUNS = (
    "car", "truck", "bus", "bicycle", "motorcycle", "train", "boat", "airplane", "chair", "table", "couch", "bed",
    "bottle", "cup", "bowl", "plate", "door", "window", "fence", "wall", "bag", "backpack", "jacket", "shirt",
    "hat", "helmet", "sign", "lamp", "bridge", "roof", "wheel", "tire", "shoe", "dog", "cat", "horse", "bird",
    "bench", "pole", "tree", "house", "box", "basket", "mirror", "clock", "umbrella", "cabinet", "shelf",
)
PART_PHRASES = (
    "car door", "car window", "car roof", "car bumper", "truck bed", "bus window", "bicycle seat", "bicycle frame",
    "dog tail", "dog ear", "cat ear", "cat tail", "horse leg", "horse mane", "bird wing", "bird beak",
    "table leg", "chair back", "chair leg", "shirt sleeve", "jacket collar", "house roof", "house window",
    "tree trunk", "tree leaf", "flower petal", "paved road", "stone bridge", "wooden door", "metal gate",
    "office chair", "dining table", "kitchen counter", "traffic cone", "street lamp", "fire hydrant", "stop sign",
    "side mirror", "license plate", "windshield", "train track", "coffee mug", "wine glass", "computer monitor",
)


def is_leaked(phrase: str) -> bool:
    pl = phrase.lower().strip()
    return any(b in pl for b in BANNED_SUBSTRINGS)


@torch.no_grad()
def teacher_forward_tokens(teacher_lb, tok_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run frozen SAM 3 `VETextEncoder` directly from pre-tokenized tensor `(B, 32)`."""
    pad_mask = tok_ids == 0
    _, text_mem = teacher_lb.encoder(tok_ids)
    feats = teacher_lb.resizer(text_mem.transpose(0, 1))
    return feats, pad_mask


def postprocess_grounding_out(out: dict[str, Any], h: int, w: int, thresh: float = 0.5) -> tuple[torch.Tensor, torch.Tensor, float]:
    pres = out["presence_logit_dec"].float().sigmoid()
    probs = (out["pred_logits"].float().sigmoid() * pres.unsqueeze(1)).squeeze(-1)
    keep = probs > thresh
    if keep.any():
        masks = F.interpolate(
            out["pred_masks"][keep].unsqueeze(1).float(), (h, w), mode="bilinear", align_corners=False
        ).sigmoid() > 0.5
        scores = probs[keep]
    else:
        masks = torch.zeros((0, 1, h, w), dtype=torch.bool, device=pres.device)
        scores = torch.zeros((0,), dtype=torch.float32, device=pres.device)
    return masks, scores, float(pres.item())


def build_rich_500k_corpus(
    data_dir: Path,
    coco_cats: list[str],
    target_train: int = 500000,
) -> tuple[list[str], list[str], dict[int, list[str]]]:
    """
    Build a 500K leak-free open-vocabulary phrase corpus + per-image clean caption chunks
    over COCO captions_train2017, LVIS v1 (names, synonyms, definitions), RefCOCO train, and compositions.
    """
    ds_dir = data_dir / "datasets"
    ann_zip = ds_dir / "annotations_trainval2017.zip"
    clean_re = re.compile(r"[^a-z0-9\s\-]")
    lead_re = re.compile(r"^(a|an|the|some|two|three|four|several|many|this|that)\s+")

    train_set: dict[str, None] = {}
    val_set: dict[str, None] = {}

    def _clean(p: str) -> str:
        s = lead_re.sub("", clean_re.sub(" ", p.lower())).strip()
        return re.sub(r"\s+", " ", s)

    def _add(p: str) -> str | None:
        s = _clean(p)
        if 3 <= len(s) <= 80 and not is_leaked(s):
            train_set[s] = None
            return s
        return None

    for c in coco_cats + OPEN_VOCAB_PHRASES + list(PART_PHRASES):
        _add(c)

    # 1. LVIS v1 categories, synonyms, and clean noun glosses
    lvis_path = ds_dir / "annotations" / "lvis_v1_val.json"
    if lvis_path.exists():
        lvis = json.loads(lvis_path.read_text())
        for cat in lvis.get("categories", []):
            _add(cat.get("name", "").replace("_", " "))
            for syn in cat.get("synonyms", []):
                _add(str(syn).replace("_", " "))
            defn = str(cat.get("def", ""))
            for seg in re.split(r"[;,.()]", defn):
                words = _clean(seg).split()
                if 1 <= len(words) <= 5:
                    _add(" ".join(words))
        print(f"[Corpus] Added LVIS vocab/defs -> {len(train_set)} phrases")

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

    # 3. Structured attribute x noun compositions (colors, materials, textures)
    for pref in COLORS + MATERIALS + TEXTURES:
        for nn_w in ATTR_NOUNS:
            _add(f"{pref} {nn_w}")

    # 4. COCO captions_train2017 (full short captions + 1..5 word chunks + per-image lookup)
    with zipfile.ZipFile(ann_zip, "r") as zf:
        cap_tr = json.loads(zf.read("annotations/captions_train2017.json"))
        cap_va = json.loads(zf.read("annotations/captions_val2017.json"))

    img_to_chunks: dict[int, list[str]] = {}
    rng = random.Random(2026)
    tr_anns = list(cap_tr["annotations"])
    rng.shuffle(tr_anns)
    for ann in tr_anns:
        cap = ann["caption"]
        img_id = int(ann["image_id"])
        s = re.sub(r"\s+", " ", clean_re.sub(" ", cap.lower())).strip()
        words = s.split()
        if not words:
            continue
        if len(train_set) < target_train and 2 <= len(words) <= 14:
            _add(s)
        for n_len in (2, 3, 4, 1, 5):
            if len(words) < n_len:
                continue
            for _ in range(2):
                start = rng.randrange(0, len(words) - n_len + 1)
                cand = " ".join(words[start : start + n_len])
                c_ok = _add(cand) if len(train_set) < target_train else _clean(cand)
                if c_ok and 3 <= len(c_ok) <= 40 and not is_leaked(c_ok):
                    lst = img_to_chunks.setdefault(img_id, [])
                    if len(lst) < 6 and c_ok not in lst:
                        lst.append(c_ok)
        if len(train_set) >= target_train and len(img_to_chunks) >= 50000:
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
            cand = _clean(" ".join(words[start : start + n_len]))
            if len(cand) >= 3 and not is_leaked(cand) and cand not in train_set:
                val_set[cand] = None
                if len(val_set) >= 3000:
                    break

    train_list = list(train_set.keys())[:target_train]
    val_list = list(val_set.keys())[:3000]
    assert all(not is_leaked(p) for p in train_list), "Leakage detected in train corpus!"
    assert all(not is_leaked(p) for p in val_list), "Leakage detected in val corpus!"
    print(f"Built {len(train_list)} train phrases (0 leakage) + {len(val_list)} val phrases + {len(img_to_chunks)} img chunk pools")
    return train_list, val_list, img_to_chunks


def compute_norm_preserving_text_loss(
    s_feats: torch.Tensor,  # (32, B, 256)
    t_feats: torch.Tensor,  # (32, B, 256)
    pad_mask: torch.Tensor, # (B, 32) True=pad
    tok_ids: torch.Tensor,  # (B, 32)
    nce_weight: float = 0.15,
) -> tuple[torch.Tensor, float, float]:
    """Masked token MSE + Cosine + L2-norm SmoothL1 + EOT alignment + symmetric InfoNCE."""
    sf = s_feats.float()
    tf = t_feats.float()
    valid_2d = (~pad_mask).T.float()  # (32, B)
    valid = valid_2d.unsqueeze(-1)
    n_val = valid.sum().clamp(min=1.0)

    sq = ((sf - tf) ** 2) * valid
    l_mse = sq.sum() / (n_val * 256.0)

    mean_cos = (F.cosine_similarity(sf, tf, dim=-1) * valid_2d).sum() / n_val
    l_cos = 1.0 - mean_cos

    l_norm = (F.smooth_l1_loss(sf.norm(dim=-1), tf.norm(dim=-1), reduction="none", beta=0.5) * valid_2d).sum() / n_val

    eot_pos = tok_ids.argmax(dim=-1)
    b_idx = torch.arange(tok_ids.shape[0], device=tok_ids.device)
    sf_eot = sf[eot_pos, b_idx]
    tf_eot = tf[eot_pos, b_idx]
    l_eot = (
        F.mse_loss(sf_eot, tf_eot)
        + (1.0 - F.cosine_similarity(sf_eot, tf_eot, dim=-1).mean())
        + 0.25 * F.smooth_l1_loss(sf_eot.norm(dim=-1), tf_eot.norm(dim=-1), beta=0.5)
    )

    s_n = F.normalize(sf_eot, dim=-1)
    t_n = F.normalize(tf_eot, dim=-1)
    logits = torch.matmul(s_n, t_n.T) / 0.07
    labels = torch.arange(tok_ids.shape[0], device=tok_ids.device)
    l_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

    loss = l_mse + l_cos + 0.25 * l_norm + 0.5 * l_eot + nce_weight * l_nce
    return loss, float(l_mse.item()), float(mean_cos.item())


@torch.no_grad()
def evaluate_heldout_grounding(
    text_mod: nn.Module,
    tokenizer: Any,
    vision_student: Any,
    sam3: nn.Module,
    proc: Any,
    data_dir: Path,
    orig_dec_layers: nn.ModuleList,
    device: str = "cuda",
    num_imgs: int = 150,
) -> dict[str, float]:
    """
    Exact held-out 150-image COCO Val + 600-prompt Unseen Open-Vocab validation gate matching
    `eval_unified_all.py` (appends 0.0 on teacher-present misses + measures `neg_fp` and `unseen_fp`).
    """
    text_mod.eval()
    vision_student.eval()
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
    eval_ids = vids[:num_imgs]
    reader = LazyZipReader(str(ds_dir / "val2017.zip"))

    taus = (0.35, 0.50)
    c_stats = {t: {"ious": [], "fp": 0, "tn": 0} for t in taus}
    u_stats = {t: {"ious": [], "fp": 0, "tn": 0} for t in taus}

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for img_id in eval_ids:
            rgb = reader.read_rgb(f"val2017/{im2info[img_id]['file_name']}")
            h, w = rgb.shape[:2]
            xs = preprocess_image(rgb, 768).unsqueeze(0).to(device)
            fpn = vision_student.forward_grounding_fpn(xs)
            pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
            bb = {"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn}

            sam3.transformer.decoder.layers = orig_dec_layers
            sam3.transformer.decoder.num_layers = 6
            stt = proc.set_image(Image.fromarray(rgb))
            phs = rng.sample(UNSEEN_EVAL_PHRASES, k=4)
            t_unseen_masks = {}
            for ph in phs:
                stt["backbone_out"].update(t_utxt[ph])
                mt, _, _ = postprocess_grounding_out(
                    sam3.forward_grounding(backbone_out=stt["backbone_out"], find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None),
                    h, w, thresh=0.50,
                )
                t_unseen_masks[ph] = mt

            sam3.transformer.decoder.layers = orig_dec_layers[:4]
            sam3.transformer.decoder.num_layers = 4

            unions = {}
            for a in im2anns[img_id]:
                c = c2n[a["category_id"]]
                m = decode_coco_ann_mask(a, h, w)
                if m is not None:
                    unions[c] = m if c not in unions else (unions[c] | m)
            negs = rng.sample([c for c in all_cats if c not in unions], k=2)

            for c, gtu in unions.items():
                out = sam3.forward_grounding(backbone_out={**bb, **ctxt[c]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                for tau in taus:
                    mm, _, _ = postprocess_grounding_out(out, h, w, thresh=tau)
                    c_stats[tau]["ious"].append(float(compute_iou(mm.any(0).squeeze(0).cpu().numpy().astype(bool), gtu)) if mm.numel() > 0 else 0.0)
            for c in negs:
                out = sam3.forward_grounding(backbone_out={**bb, **ctxt[c]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                for tau in taus:
                    mm, _, _ = postprocess_grounding_out(out, h, w, thresh=tau)
                    c_stats[tau]["tn"] += 1
                    if mm.numel() > 0:
                        c_stats[tau]["fp"] += 1

            for ph in phs:
                mt = t_unseen_masks[ph]
                os_ = sam3.forward_grounding(backbone_out={**bb, **utxt[ph]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                for tau in taus:
                    ms, _, _ = postprocess_grounding_out(os_, h, w, thresh=tau)
                    if mt.numel() == 0:
                        u_stats[tau]["tn"] += 1
                        if ms.numel() > 0:
                            u_stats[tau]["fp"] += 1
                    else:
                        ut = mt.any(0).squeeze(0).cpu().numpy().astype(bool)
                        u_stats[tau]["ious"].append(float(compute_iou(ms.any(0).squeeze(0).cpu().numpy().astype(bool), ut)) if ms.numel() > 0 else 0.0)

    sam3.transformer.decoder.layers = orig_dec_layers[:4]
    sam3.transformer.decoder.num_layers = 4
    c35 = float(np.mean(c_stats[0.35]["ious"]))
    u35 = float(np.mean(u_stats[0.35]["ious"]))
    nfp35 = 100.0 * c_stats[0.35]["fp"] / max(1, c_stats[0.35]["tn"])
    ufp35 = 100.0 * u_stats[0.35]["fp"] / max(1, u_stats[0.35]["tn"])
    return {
        "coco_mIoU_t35": round(c35, 2),
        "unseen_mIoU_t35": round(u35, 2),
        "neg_fp_t35": round(nfp35, 2),
        "unseen_fp_t35": round(ufp35, 2),
        "coco_mIoU_t50": round(float(np.mean(c_stats[0.50]["ious"])), 2),
        "unseen_mIoU_t50": round(float(np.mean(u_stats[0.50]["ious"])), 2),
        "comb": round(0.45 * c35 + 0.55 * u35, 2),
    }


def build_lr_lambda(warmup_steps: int, total_steps: int):
    def _fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
    return _fn


def compute_trajectory_loss(
    stu_hiddens: list[torch.Tensor],
    tea_hiddens: list[torch.Tensor],
    pad_mask: torch.Tensor,
    tea_indices: tuple[int, ...] = (1, 3, 5, 7, 9, 11),
) -> torch.Tensor:
    """Align intermediate causal transformer hidden trajectories (`6L` blocks `[0..5]` <- `12L` blocks `(1,3,5,7,9,11)`)."""
    valid = ~pad_mask
    acc = torch.tensor(0.0, device=pad_mask.device, dtype=torch.float32)
    with torch.amp.autocast("cuda", enabled=False):
        for s_idx, t_idx in enumerate(tea_indices):
            hs = F.layer_norm(stu_hiddens[s_idx].float(), (stu_hiddens[s_idx].shape[-1],))[valid]
            ht = F.layer_norm(tea_hiddens[t_idx].detach().float(), (tea_hiddens[t_idx].shape[-1],))[valid]
            l_mse = F.mse_loss(hs, ht)
            l_cos = (1.0 - F.cosine_similarity(hs, ht, dim=-1)).mean()
            acc = acc + (l_mse + l_cos)
    return acc / float(len(tea_indices))


def _fast_exact_svd_rank(w_emb: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact rank-`r` SVD of `(V, D)` (`49408 x 512`) via `D x D` symmetric eigendecomposition in <5 ms."""
    w64 = w_emb.detach().to(torch.float64).cpu()
    gram = w64.T @ w64  # (512, 512)
    evals, evecs = torch.linalg.eigh(gram)
    idx = torch.argsort(evals, descending=True)[:rank]
    v_r = evecs[:, idx]  # (512, rank)
    s_r = torch.sqrt(torch.clamp(evals[idx], min=1e-12))  # (rank,)
    u_r = (w64 @ v_r) / s_r.unsqueeze(0)  # (49408, rank), orthonormal columns
    sv_t = (v_r * s_r.unsqueeze(0)).to(torch.float32).contiguous()  # (512, rank) == (diag(S_r) @ Vh_r).T
    return u_r.to(torch.float32).contiguous(), sv_t


def init_12l_svd_from_v1_or_openclip(cache_dir: str, v1_ckpt_path: Path, rank: int = 192) -> StandaloneCompactTextEncoder:
    """Build 12-layer rank-192 SVD OpenCLIP text encoder (`48.0M`), warm-starting from v1 `OpenCLIP_ViTB32_best.pt` if present."""
    if v1_ckpt_path.exists():
        stu_12l = StandaloneCompactTextEncoder(rank=rank, num_layers=12)
        sd_v1 = torch.load(v1_ckpt_path, map_location="cpu", weights_only=True)
        assert "token_embedding.weight" in sd_v1, "Expected token_embedding.weight in v1 OpenCLIP checkpoint"
        u_r, sv_t = _fast_exact_svd_rank(sd_v1["token_embedding.weight"], rank=rank)
        stu_12l.emb_u.weight.data.copy_(u_r)
        stu_12l.emb_v.weight.data.copy_(sv_t)
        rem = {}
        for k, v in sd_v1.items():
            if k in ("token_embedding.weight", "attn_mask", "text_projection"):
                continue
            rem[k] = v[:32].contiguous() if k == "positional_embedding" else v
        missing, unexpected = stu_12l.load_state_dict(rem, strict=False)
        bad_miss = [k for k in missing if not k.startswith(("emb_u.", "emb_v."))]
        assert not unexpected and not bad_miss, f"Mismatch loading v1 keys: miss={bad_miss[:5]}, unexp={unexpected[:5]}"
        print(f"Initialized OpenCLIP_SVD192_12L (48.0M) via exact rank-{rank} SVD of {v1_ckpt_path}")
    else:
        stu_12l = StandaloneCompactTextEncoder.from_openclip_svd(cache_dir, rank=rank, layer_indices=tuple(range(12)))
    stu_12l.emb_u.weight.requires_grad_(False)
    return stu_12l


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=DEFAULT_REPOS_DIR)
    parser.add_argument("--init_text_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/unified_v4/text/OpenCLIP_SVD192_6L_best.pt"))
    parser.add_argument("--student_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/unified_v4/unified_v4_final.pt"))
    parser.add_argument("--out_dir", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/unified_v4/text"))
    parser.add_argument("--target_phrases", type=int, default=500000)
    parser.add_argument("--epochs_12l", type=int, default=6)
    parser.add_argument("--stage_a_epochs", type=int, default=8)
    parser.add_argument("--stage_b_steps", type=int, default=1000)
    parser.add_argument("--batch_size_a", type=int, default=512)
    parser.add_argument("--lr_12l", type=float, default=8.0e-5)
    parser.add_argument("--lr_a", type=float, default=8.0e-5)
    parser.add_argument("--lr_b", type=float, default=2.0e-5)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    data_dir = Path(args.data_dir)
    cache_dir = str(data_dir / "checkpoints" / "openclip_cache")
    os.environ["HF_HOME"] = cache_dir
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_path = data_dir / "results" / "histories" / "text_v4_distill.json"
    hist_path.parent.mkdir(parents=True, exist_ok=True)

    ensure_repo_paths(args.repos_dir)
    from sam3.model.data_misc import FindStage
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

    vision_student, _ = build_unified_student_from_ckpt(
        args.student_ckpt,
        str(data_dir / "checkpoints" / "efficientvit_sam_l1.pt"),
        args.repos_dir,
        "efficientvit-sam-l1",
        device,
    )
    vision_student.eval()
    for p in vision_student.parameters():
        p.requires_grad_(False)

    coco_val = json.loads((data_dir / "datasets" / "annotations" / "instances_val2017.json").read_text())
    c2n = {c["id"]: c["name"] for c in coco_val["categories"]}
    all_cats = sorted(c2n.values())
    train_phrases, val_phrases, img_to_chunks = build_rich_500k_corpus(data_dir, all_cats, target_train=args.target_phrases)

    tok_train = tokenizer(train_phrases, context_length=32)
    tok_unseen = tokenizer(UNSEEN_EVAL_PHRASES, context_length=32)

    # Cache teacher text embeddings in BF16 on CPU once (~8 GB RAM)
    t0 = time.perf_counter()
    n_tr = len(tok_train)
    t_cache = torch.empty((n_tr, 32, 256), dtype=torch.bfloat16)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, n_tr, 512):
            tb = tok_train[s : s + 512].to(device)
            tf, _ = teacher_forward_tokens(teacher_lb, tb)
            t_cache[s : s + 512] = tf.transpose(0, 1).to(torch.bfloat16).cpu()
    print(f"Cached {n_tr} teacher BF16 embeddings in {time.perf_counter() - t0:.1f}s")

    # =========================================================================
    # PHASE 1: OpenCLIP_SVD192_12L (48.0M — Pure Vocabulary SVD, Full 12L Depth)
    # =========================================================================
    best_12l_path = out_dir / "OpenCLIP_SVD192_12L_best.pt"
    done_12l_path = out_dir / "OpenCLIP_SVD192_12L_done.pt"
    v1_path = data_dir / "checkpoints" / "distill_text" / "OpenCLIP_ViTB32_best.pt"
    stu_12l = init_12l_svd_from_v1_or_openclip(cache_dir, v1_path, rank=192).to(device)

    history: dict[str, Any] = {"svd_12l": [], "init": {}, "stage_a": [], "stage_b": []}
    if done_12l_path.exists() and best_12l_path.exists():
        m12 = torch.load(done_12l_path, map_location="cpu", weights_only=False)
        history["svd_12l"] = m12.get("svd_12l", [])
        stu_12l.load_state_dict(torch.load(best_12l_path, map_location="cpu", weights_only=True), strict=True)
        stu_12l = stu_12l.to(device).eval()
        print(f"Resumed completed OpenCLIP_SVD192_12L from {best_12l_path}")
    else:
        init_12l = evaluate_heldout_grounding(stu_12l, tokenizer, vision_student, sam3, proc, data_dir, orig_dec_layers, device)
        print(f"[Init 12L SVD (48.0M) E2E] {init_12l}")
        best_12l_comb = init_12l["comb"]
        max_12l_fp = max(3.5, init_12l["neg_fp_t35"] + 0.8)
        torch.save(stu_12l.state_dict(), best_12l_path)
        history["svd_12l"].append({"epoch": 0, **init_12l})

        params_12l = [p for p in stu_12l.parameters() if p.requires_grad]
        opt_12l = torch.optim.AdamW(params_12l, lr=args.lr_12l, weight_decay=1e-2)
        steps_per_ep = max(1, n_tr // args.batch_size_a)
        sched_12l = torch.optim.lr_scheduler.LambdaLR(opt_12l, build_lr_lambda(200, args.epochs_12l * steps_per_ep))

        for ep in range(1, args.epochs_12l + 1):
            stu_12l.train()
            perm = torch.randperm(n_tr)
            ep_loss, n_b = 0.0, 0
            for s in range(0, n_tr - args.batch_size_a + 1, args.batch_size_a):
                idx = perm[s : s + args.batch_size_a]
                tb = tok_train[idx].to(device, non_blocking=True)
                pm = tb == 0
                tf = t_cache[idx].transpose(0, 1).to(device, non_blocking=True)
                opt_12l.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    sf, _ = stu_12l.forward_tokens(tb)
                loss, _, _ = compute_norm_preserving_text_loss(sf, tf, pm, tb, nce_weight=0.15)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params_12l, 1.0)
                opt_12l.step()
                sched_12l.step()
                ep_loss += float(loss.item())
                n_b += 1

            if ep in (2, 4, args.epochs_12l):
                stu_12l.eval()
                e2e_12 = evaluate_heldout_grounding(stu_12l, tokenizer, vision_student, sam3, proc, data_dir, orig_dec_layers, device)
                print(f"[12L SVD Ep {ep:2d}/{args.epochs_12l}] loss={ep_loss/max(1,n_b):.4f} e2e={e2e_12}")
                history["svd_12l"].append({"epoch": ep, "loss": round(ep_loss / max(1, n_b), 4), **e2e_12})
                hist_path.write_text(json.dumps(history, indent=2) + "\n")
                if e2e_12["comb"] > best_12l_comb and e2e_12["neg_fp_t35"] <= max_12l_fp:
                    best_12l_comb = e2e_12["comb"]
                    torch.save(stu_12l.state_dict(), best_12l_path)
                    print(f"  [New Best 12L SVD] comb={best_12l_comb:.2f} -> saved {best_12l_path}")

        stu_12l.load_state_dict(torch.load(best_12l_path, map_location="cpu", weights_only=True), strict=True)
        stu_12l = stu_12l.to(device).eval()
        tmp_12 = out_dir / "OpenCLIP_SVD192_12L_done.pt.tmp"
        torch.save({"svd_12l": history["svd_12l"]}, tmp_12)
        os.replace(tmp_12, done_12l_path)

    for p in stu_12l.parameters():
        p.requires_grad_(False)

    # =========================================================================
    # PHASE 2 (STAGE A): 12L -> 6L Hidden-Trajectory Healing + 500K SAM 3 KD
    # =========================================================================
    stu = StandaloneCompactTextEncoder.from_openclip_svd(cache_dir, rank=192, layer_indices=(0, 2, 4, 6, 9, 11))
    fallback_6l = data_dir / "checkpoints" / "unified_v2_plus" / "text" / "OpenCLIP_SVD192_6L_best.pt"
    init_6l_src = Path(args.init_text_ckpt) if Path(args.init_text_ckpt).exists() else fallback_6l
    if init_6l_src.exists():
        stu.load_state_dict(torch.load(init_6l_src, map_location="cpu", weights_only=True), strict=True)
        print(f"Warm-started OpenCLIP_SVD192_6L from {init_6l_src}")
    stu.emb_u.weight.requires_grad_(False)
    stu = stu.to(device)

    best_path = out_dir / "OpenCLIP_SVD192_6L_best.pt"
    stage_a_done_path = out_dir / "OpenCLIP_SVD192_6L_stageA_traj_done.pt"
    resumed_stage_a = stage_a_done_path.exists() and best_path.exists()
    if resumed_stage_a:
        meta_a = torch.load(stage_a_done_path, map_location="cpu", weights_only=False)
        best_comb = float(meta_a["best_comb"])
        max_neg_fp = float(meta_a["max_neg_fp"])
        history.update(meta_a["history"])
        init_e2e = history["init"]
        stu.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True), strict=True)
        stu = stu.to(device)
        print(f"Resumed past completed 6L Trajectory Stage A from {stage_a_done_path} (best_comb={best_comb:.2f})")
    else:
        init_e2e = evaluate_heldout_grounding(stu, tokenizer, vision_student, sam3, proc, data_dir, orig_dec_layers, device)
        print(f"[Init 6L E2E Grounding] {init_e2e}")
        best_comb = init_e2e["comb"]
        max_neg_fp = max(3.0, init_e2e["neg_fp_t35"] + 0.8)
        torch.save(stu.state_dict(), best_path)
        history["init"] = init_e2e

    train_params = [p for p in stu.parameters() if p.requires_grad]
    if not resumed_stage_a:
        opt_a = torch.optim.AdamW(train_params, lr=args.lr_a, weight_decay=1e-2)
        steps_per_ep = max(1, n_tr // args.batch_size_a)
        sched_a = torch.optim.lr_scheduler.LambdaLR(opt_a, build_lr_lambda(250, args.stage_a_epochs * steps_per_ep))

        for ep in range(1, args.stage_a_epochs + 1):
            stu.train()
            perm = torch.randperm(n_tr)
            ep_loss, ep_traj, n_b = 0.0, 0.0, 0
            for s in range(0, n_tr - args.batch_size_a + 1, args.batch_size_a):
                idx = perm[s : s + args.batch_size_a]
                tb = tok_train[idx].to(device, non_blocking=True)
                pm = tb == 0
                tf = t_cache[idx].transpose(0, 1).to(device, non_blocking=True)
                opt_a.zero_grad(set_to_none=True)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    _, _, h_12l = stu_12l.forward_tokens_with_hidden(tb)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    sf, _, h_6l = stu.forward_tokens_with_hidden(tb)
                l_out, _, _ = compute_norm_preserving_text_loss(sf, tf, pm, tb, nce_weight=0.15)
                l_traj = compute_trajectory_loss(h_6l, h_12l, pm, tea_indices=(1, 3, 5, 7, 9, 11))
                loss = l_out + 0.35 * l_traj
                loss.backward()
                torch.nn.utils.clip_grad_norm_(train_params, 1.0)
                opt_a.step()
                sched_a.step()
                ep_loss += float(l_out.item())
                ep_traj += float(l_traj.item())
                n_b += 1

            if ep in (2, 4, 6, args.stage_a_epochs):
                stu.eval()
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    utb = tok_unseen.to(device)
                    utf, upm = teacher_forward_tokens(teacher_lb, utb)
                    usf, _ = stu.forward_tokens(utb)
                    _, _, ucos = compute_norm_preserving_text_loss(usf, utf, upm, utb, nce_weight=0.0)
                e2e = evaluate_heldout_grounding(stu, tokenizer, vision_student, sam3, proc, data_dir, orig_dec_layers, device)
                print(f"[6L Traj Ep {ep:2d}/{args.stage_a_epochs}] out={ep_loss/max(1,n_b):.4f} traj={ep_traj/max(1,n_b):.4f} unseen_cos={ucos:.4f} e2e={e2e}")
                history["stage_a"].append({"epoch": ep, "loss": round(ep_loss / max(1, n_b), 4), "traj_loss": round(ep_traj / max(1, n_b), 4), "unseen_tok_cos": round(ucos, 4), **e2e})
                hist_path.write_text(json.dumps(history, indent=2) + "\n")
                if e2e["comb"] > best_comb and e2e["neg_fp_t35"] <= max_neg_fp:
                    best_comb = e2e["comb"]
                    torch.save(stu.state_dict(), best_path)
                    print(f"  [New Best 6L Traj Stage A] comb={best_comb:.2f} -> saved {best_path}")

        tmp_a = out_dir / "OpenCLIP_SVD192_6L_stageA_traj_done.pt.tmp"
        torch.save({"best_comb": best_comb, "max_neg_fp": max_neg_fp, "history": history}, tmp_a)
        os.replace(tmp_a, stage_a_done_path)

    del stu_12l
    torch.cuda.empty_cache()

    # Load best Stage-A weights before Stage B
    stu.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True), strict=True)
    stu = stu.to(device)

    # =========================================================================
    # STAGE B: Frozen 6E/4D Cross-Modal Presence & Query-Logit Calibration
    # =========================================================================
    print(f"=== Starting Stage B Frozen-Head Cross-Modal Calibration ({args.stage_b_steps} steps) ===")
    coco_tr = json.loads((data_dir / "datasets" / "annotations" / "instances_train2017.json").read_text())
    tr_id_to_cats: dict[int, list[str]] = {}
    for ann in coco_tr["annotations"]:
        if not ann.get("iscrowd", 0) and ann["category_id"] in c2n:
            tr_id_to_cats.setdefault(int(ann["image_id"]), []).append(c2n[ann["category_id"]])
    tr_id_to_cats = {k: sorted(set(v)) for k, v in tr_id_to_cats.items()}
    del coco_tr

    manifest_50k = json.loads((data_dir / "datasets" / "manifest_50000.json").read_text())
    coco_recs = [
        r for r in manifest_50k[:49000]
        if r["source"] == "coco" and int(r["image_id"]) in tr_id_to_cats
    ]
    readers = {zp: LazyZipReader(zp) for zp in {r["zip_path"] for r in coco_recs}}
    safe_pool = [p for p in OPEN_VOCAB_PHRASES + list(PART_PHRASES) if not is_leaked(p)]

    sam3.transformer.decoder.layers = orig_dec_layers[:4]
    sam3.transformer.decoder.num_layers = 4
    opt_b = torch.optim.AdamW(train_params, lr=args.lr_b, weight_decay=1e-2)
    sched_b = torch.optim.lr_scheduler.LambdaLR(opt_b, build_lr_lambda(150, args.stage_b_steps))
    rng_b = random.Random(2027)
    find_in = FindStage(
        img_ids=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long, device=device),
        text_ids=torch.arange(8, dtype=torch.long, device=device),
        input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
        input_points=None, input_points_mask=None,
    )
    geo_b = sam3._get_dummy_prompt(num_prompts=8)

    b_loss_acc, b_pres_acc, b_q_acc = 0.0, 0.0, 0.0
    for step in range(1, args.stage_b_steps + 1):
        stu.train()
        rec0, rec1 = rng_b.choice(coco_recs), rng_b.choice(coco_recs)
        rgb0 = readers[rec0["zip_path"]].read_rgb(rec0["img_member"])
        rgb1 = readers[rec1["zip_path"]].read_rgb(rec1["img_member"])
        x_pair = torch.stack([preprocess_image(rgb0, 768), preprocess_image(rgb1, 768)], dim=0).to(device)

        prompts_8: list[str] = []
        for rec in (rec0, rec1):
            iid = int(rec["image_id"])
            pres_cats = tr_id_to_cats[iid]
            chunks = img_to_chunks.get(iid, [])
            absent = [c for c in all_cats if c not in pres_cats]
            p_pos = rng_b.choice(pres_cats)
            p_chk = rng_b.choice(chunks) if chunks else rng_b.choice(pres_cats)
            p_chk2 = rng_b.choice(chunks) if len(chunks) > 1 else rng_b.choice(safe_pool)
            p_neg = rng_b.choice(absent) if absent else rng_b.choice(safe_pool)
            prompts_8.extend([p_pos, p_chk, p_chk2, p_neg])

        tok_8 = tokenizer(prompts_8, context_length=32).to(device)
        idx_anc = torch.randint(0, n_tr, (256,))
        tb_anc = tok_train[idx_anc].to(device, non_blocking=True)
        pm_anc = tb_anc == 0
        tf_anc = t_cache[idx_anc].transpose(0, 1).to(device, non_blocking=True)

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            fpn_pair = vision_student.forward_grounding_fpn(x_pair)
            pos_pair = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn_pair]
            tf_8, pm_8 = teacher_forward_tokens(teacher_lb, tok_8)
            bb_t = {
                "vision_features": fpn_pair[-1],
                "vision_pos_enc": pos_pair,
                "backbone_fpn": fpn_pair,
                "language_features": tf_8,
                "language_mask": pm_8,
            }
            pr_t, pmask_t, bb_t = sam3._encode_prompt(bb_t, find_in, geo_b)
            _, enc_t, _ = sam3._run_encoder(bb_t, find_in, pr_t, pmask_t)
            out_t = {"encoder_hidden_states": enc_t["encoder_hidden_states"]}
            out_t, _ = sam3._run_decoder(
                memory=enc_t["encoder_hidden_states"], pos_embed=enc_t["pos_embed"],
                src_mask=enc_t["padding_mask"], out=out_t, prompt=pr_t, prompt_mask=pmask_t, encoder_out=enc_t,
            )

        opt_b.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sf_8, _ = stu.forward_tokens(tok_8)
            bb_s = {
                "vision_features": fpn_pair[-1],
                "vision_pos_enc": pos_pair,
                "backbone_fpn": fpn_pair,
                "language_features": sf_8,
                "language_mask": pm_8,
            }
            pr_s, pmask_s, bb_s = sam3._encode_prompt(bb_s, find_in, geo_b)
            _, enc_s, _ = sam3._run_encoder(bb_s, find_in, pr_s, pmask_s)
            out_s = {"encoder_hidden_states": enc_s["encoder_hidden_states"]}
            out_s, _ = sam3._run_decoder(
                memory=enc_s["encoder_hidden_states"], pos_embed=enc_s["pos_embed"],
                src_mask=enc_s["padding_mask"], out=out_s, prompt=pr_s, prompt_mask=pmask_s, encoder_out=enc_s,
            )
            sf_anc, _ = stu.forward_tokens(tb_anc)

        with torch.amp.autocast("cuda", enabled=False):
            t_pres, s_pres = out_t["presence_logit_dec"].float(), out_s["presence_logit_dec"].float()
            l_pres = 2.0 * F.binary_cross_entropy_with_logits(s_pres, t_pres.sigmoid()) + 0.25 * F.mse_loss(s_pres, t_pres)

            t_ql, s_ql = out_t["pred_logits"].float(), out_s["pred_logits"].float()
            t_qp = t_ql.sigmoid()
            qw = 1.0 + 20.0 * torch.maximum(t_qp, s_ql.detach().sigmoid())
            l_q = (
                2.0 * (F.binary_cross_entropy_with_logits(s_ql, t_qp, reduction="none") * qw).sum() / qw.sum()
                + 0.15 * (F.mse_loss(s_ql, t_ql, reduction="none") * qw).sum() / qw.sum()
            )
            l_penc = torch.tensor(0.0, device=device)
            if "prompt_after_enc" in enc_s and "prompt_after_enc" in enc_t:
                ps_e, pt_e = enc_s["prompt_after_enc"].float(), enc_t["prompt_after_enc"].float()
                l_penc = F.mse_loss(ps_e, pt_e) + (1.0 - F.cosine_similarity(ps_e, pt_e, dim=-1).mean())
            l_anc, _, _ = compute_norm_preserving_text_loss(sf_anc, tf_anc, pm_anc, tb_anc, nce_weight=0.15)
            loss = 0.35 * (l_pres + l_q + 0.5 * l_penc) + 1.0 * l_anc

        loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt_b.step()
        sched_b.step()
        b_loss_acc += float(loss.item())
        b_pres_acc += float(l_pres.item())
        b_q_acc += float(l_q.item())

        if step % 250 == 0:
            print(f"[Stage B {step:4d}/{args.stage_b_steps}] loss={b_loss_acc/250:.4f} pres={b_pres_acc/250:.4f} qlog={b_q_acc/250:.4f}")
            b_loss_acc = b_pres_acc = b_q_acc = 0.0

        if step % 500 == 0 or step == args.stage_b_steps:
            e2e = evaluate_heldout_grounding(stu, tokenizer, vision_student, sam3, proc, data_dir, orig_dec_layers, device)
            print(f"  >>> Stage B Held-Out Eval @ step {step}: {e2e}")
            history["stage_b"].append({"step": step, **e2e})
            hist_path.write_text(json.dumps(history, indent=2) + "\n")
            if e2e["comb"] > best_comb and e2e["neg_fp_t35"] <= max_neg_fp:
                best_comb = e2e["comb"]
                torch.save(stu.state_dict(), best_path)
                print(f"  [New Best Stage B] comb={best_comb:.2f} -> saved {best_path}")

    torch.save(stu.state_dict(), out_dir / "OpenCLIP_SVD192_6L_last.pt")
    print(f"=== Text V4 Complete! Best comb={best_comb:.2f} (init={init_e2e['comb']:.2f}) -> {best_path} ===")


if __name__ == "__main__":
    main()
