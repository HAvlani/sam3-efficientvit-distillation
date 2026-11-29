"""Clean 1-Stage Image-Free Open-Vocabulary Text Scaling Suite (`train_text_encoder.py`):
Isolates Vocabulary Matrix Rank, Unique Layer Parameters, and Sequential Attention Depth
by aligning compact OpenCLIP text towers directly against SAM 3's frozen `353.7M` `VETextEncoder`
over `500,000` leak-free phrases (ZERO images, ZERO trajectory loss, ZERO grounding-head mutations):
  1. Vocabulary SVD Rank Sweep at `12L`:
       - `OpenCLIP_SVD64_12L`  (`41.6M` total, `3.26M` vocab = `7.8x` smaller vs OpenCLIP, `15.5x` vs SAM 3)
       - `OpenCLIP_SVD128_12L` (`44.8M` total, `6.42M` vocab = `3.9x` vs OpenCLIP, `7.9x` vs SAM 3)
       - `OpenCLIP_SVD192_12L` (`48.0M` total, `9.58M` vocab = `2.6x` vs OpenCLIP, `5.3x` vs SAM 3)
       - `OpenCLIP_Full_12L`   (`63.7M` total, `25.30M` full `49,408 x 512` vocab)
  2. Depth & Sequential Message-Passing Sweep at Rank `192`:
       - `OpenCLIP_SVD192_4L`      (`22.7M`, `4` unique layers, `4` passes)
       - `OpenCLIP_SVD192_6L_1stg` (`29.0M`, `6` unique layers, `6` passes — pure 1-stage image-free)
       - `OpenCLIP_SVD192_6L_stgB` (`29.0M`, `6` unique layers, `6` passes + 1K cross-modal calibration)
       - `OpenCLIP_SVD192_6Lx2`    (`29.0M`, `6` unique layers, `12` sequential passes via weight-shared loop!)
       - `SAM3_VETextEncoder_24L`  (`353.7M`, `24` layers, teacher reference)
Evaluates ALL 9 variants on the full 500-image COCO 2017 Val + 600 held-out compositional prompts
under SAM 3's 100%-intact `6E/6D` head (at native `tau=0.50` and `tau=0.35`, plus `6E/4D` speed ablation).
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
from metrics import compute_boundary_iou, compute_iou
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


def build_rich_500k_corpus(data_dir: Path, coco_cats: list[str], target_train: int = 500000) -> list[str]:
    ds_dir = data_dir / "datasets"
    ann_zip = ds_dir / "annotations_trainval2017.zip"
    clean_re = re.compile(r"[^a-z0-9\s\-]")
    lead_re = re.compile(r"^(a|an|the|some|two|three|four|several|many|this|that)\s+")
    train_set: dict[str, None] = {}

    def _clean(p: str) -> str:
        s = lead_re.sub("", clean_re.sub(" ", p.lower())).strip()
        return re.sub(r"\s+", " ", s)

    def _add(p: str) -> None:
        s = _clean(p)
        if 3 <= len(s) <= 80 and not is_leaked(s):
            train_set[s] = None

    for c in coco_cats + OPEN_VOCAB_PHRASES + list(PART_PHRASES):
        _add(c)

    lvis_path = ds_dir / "annotations" / "lvis_v1_val.json"
    if lvis_path.exists():
        lvis = json.loads(lvis_path.read_text())
        for cat in lvis.get("categories", []):
            _add(cat.get("name", "").replace("_", " "))
            for syn in cat.get("synonyms", []):
                _add(str(syn).replace("_", " "))
            for seg in re.split(r"[;,.()]", str(cat.get("def", ""))):
                words = _clean(seg).split()
                if 1 <= len(words) <= 5:
                    _add(" ".join(words))

    for rp in ds_dir.glob("refcoco/**/refs(unc).p"):
        try:
            with open(rp, "rb") as f:
                refs = pickle.load(f)
            for ref in refs:
                if ref.get("split") == "train":
                    for sent in ref.get("sentences", []):
                        _add(sent.get("sent", ""))
        except Exception:
            pass

    for pref in COLORS + MATERIALS + TEXTURES:
        for nn_w in ATTR_NOUNS:
            _add(f"{pref} {nn_w}")

    with zipfile.ZipFile(ann_zip, "r") as zf:
        cap_tr = json.loads(zf.read("annotations/captions_train2017.json"))

    rng = random.Random(2026)
    tr_anns = list(cap_tr["annotations"])
    rng.shuffle(tr_anns)
    for ann in tr_anns:
        s = re.sub(r"\s+", " ", clean_re.sub(" ", ann["caption"].lower())).strip()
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
                _add(" ".join(words[start : start + n_len]))
        if len(train_set) >= target_train:
            break

    out = list(train_set.keys())[:target_train]
    assert all(not is_leaked(p) for p in out), "Leakage detected in train corpus!"
    print(f"Built {len(out)} leak-free open-vocabulary phrases (0 unseen overlap).")
    return out


def compute_norm_preserving_text_loss(
    s_feats: torch.Tensor,
    t_feats: torch.Tensor,
    pad_mask: torch.Tensor,
    tok_ids: torch.Tensor,
    nce_weight: float = 0.15,
) -> torch.Tensor:
    sf, tf = s_feats.float(), t_feats.float()
    valid_2d = (~pad_mask).T.float()
    valid = valid_2d.unsqueeze(-1)
    n_val = valid.sum().clamp(min=1.0)

    l_mse = (((sf - tf) ** 2) * valid).sum() / (n_val * 256.0)
    l_cos = 1.0 - (F.cosine_similarity(sf, tf, dim=-1) * valid_2d).sum() / n_val
    l_norm = (F.smooth_l1_loss(sf.norm(dim=-1), tf.norm(dim=-1), reduction="none", beta=0.5) * valid_2d).sum() / n_val

    eot_pos = tok_ids.argmax(dim=-1)
    b_idx = torch.arange(tok_ids.shape[0], device=tok_ids.device)
    sf_eot, tf_eot = sf[eot_pos, b_idx], tf[eot_pos, b_idx]
    l_eot = (
        F.mse_loss(sf_eot, tf_eot)
        + (1.0 - F.cosine_similarity(sf_eot, tf_eot, dim=-1).mean())
        + 0.25 * F.smooth_l1_loss(sf_eot.norm(dim=-1), tf_eot.norm(dim=-1), beta=0.5)
    )

    s_n, t_n = F.normalize(sf_eot, dim=-1), F.normalize(tf_eot, dim=-1)
    logits = torch.matmul(s_n, t_n.T) / 0.07
    labels = torch.arange(tok_ids.shape[0], device=tok_ids.device)
    l_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    return l_mse + l_cos + 0.25 * l_norm + 0.5 * l_eot + nce_weight * l_nce


def build_lr_lambda(warmup_steps: int, total_steps: int):
    def _fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
    return _fn


class OpenCLIPFullTextAdapter(nn.Module):
    """Uncompressed `63.67M` 12-layer OpenCLIP ViT-B/32 text adapter (`49,408 x 512` full vocab)."""

    def __init__(self, cache_dir: str):
        super().__init__()
        import open_clip

        clip_m, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k", cache_dir=cache_dir)
        del clip_m.visual
        self.token_embedding = clip_m.token_embedding
        self.positional_embedding = nn.Parameter(clip_m.positional_embedding[:32].detach().clone())
        self.transformer = clip_m.transformer
        self.ln_final = clip_m.ln_final
        self.register_buffer("attn_mask", clip_m.attn_mask[:32, :32].detach().clone(), persistent=False)
        self.skip_proj = nn.Linear(512, 256)
        self.mlp_adapter = nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 256))

    def forward_tokens(self, tok_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = tok_ids.shape[1]
        attn_mask_pad = tok_ids == 0
        x = self.token_embedding(tok_ids) + self.positional_embedding[:seq_len]
        x = self.transformer(x, attn_mask=self.attn_mask[:seq_len, :seq_len].to(x.dtype))
        x = self.ln_final(x)
        h = self.skip_proj(x) + self.mlp_adapter(x)
        return h.transpose(0, 1), attn_mask_pad


def init_12l_svd_from_v1(cache_dir: str, v1_ckpt_path: Path, rank: int) -> StandaloneCompactTextEncoder:
    stu = StandaloneCompactTextEncoder(rank=rank, num_layers=12, num_loops=1)
    if v1_ckpt_path.exists():
        sd_v1 = torch.load(v1_ckpt_path, map_location="cpu", weights_only=True)
        u_r, sv_t = StandaloneCompactTextEncoder._fast_svd_factors(sd_v1["token_embedding.weight"], rank=rank)
        stu.emb_u.weight.data.copy_(u_r)
        stu.emb_v.weight.data.copy_(sv_t)
        rem = {
            k: (v[:32].contiguous() if k == "positional_embedding" else v)
            for k, v in sd_v1.items()
            if k not in ("token_embedding.weight", "attn_mask", "text_projection")
        }
        stu.load_state_dict(rem, strict=False)
    else:
        stu = StandaloneCompactTextEncoder.from_openclip_svd(cache_dir, rank=rank, layer_indices=tuple(range(12)), num_loops=1)
    stu.emb_u.weight.requires_grad_(False)
    return stu


def train_one_stage_image_free(
    name: str,
    model: StandaloneCompactTextEncoder,
    out_ckpt: Path,
    tok_train: torch.Tensor,
    t_cache: torch.Tensor,
    epochs: int = 6,
    batch_size: int = 512,
    lr: float = 1.0e-4,
    device: str = "cuda",
) -> list[dict[str, float]]:
    if out_ckpt.exists():
        model.load_state_dict(torch.load(out_ckpt, map_location="cpu", weights_only=True), strict=True)
        print(f"[{name}] Loaded existing checkpoint {out_ckpt}")
        return []

    model = model.to(device)
    model.emb_u.weight.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    n_tr = len(tok_train)
    steps_per_ep = max(1, n_tr // batch_size)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(200, epochs * steps_per_ep))

    logs = []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        ep_loss, nb = 0.0, 0
        for s in range(0, n_tr - batch_size + 1, batch_size):
            idx = perm[s : s + batch_size]
            tb = tok_train[idx].to(device, non_blocking=True)
            pm = tb == 0
            tf = t_cache[idx].transpose(0, 1).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                sf, _ = model.forward_tokens(tb)
            loss = compute_norm_preserving_text_loss(sf, tf, pm, tb, nce_weight=0.15)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            nb += 1
        avg_l = round(ep_loss / max(1, nb), 4)
        logs.append({"epoch": ep, "loss": avg_l})
        print(f"[{name} Ep {ep}/{epochs}] loss={avg_l:.4f} ({time.perf_counter() - t0:.1f}s)")

    model.eval()
    tmp_p = out_ckpt.with_suffix(".pt.tmp")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, tmp_p)
    os.replace(tmp_p, out_ckpt)
    print(f"[{name}] Saved {out_ckpt}")
    return logs


@torch.no_grad()
def evaluate_full_500_suite(
    towers: dict[str, dict[str, Any]],
    vision_student: nn.Module,
    sam3: nn.Module,
    proc: Any,
    tokenizer: Any,
    data_dir: Path,
    orig_dec_layers: nn.ModuleList,
    device: str = "cuda",
) -> dict[str, Any]:
    """
    Evaluate ALL text towers on the exact 500-image COCO Val + 600-prompt Unseen Compositional suite
    under SAM 3's intact `6E/6D` head (`tau in {0.50, 0.35}`), plus `6E/4D` speed/accuracy comparison!
    Caches vision FPN + teacher unseen reference masks ONCE across all 500 images for fast, exact comparison.
    """
    ds_dir = data_dir / "datasets"
    coco_val = json.loads((ds_dir / "annotations" / "instances_val2017.json").read_text())
    c2n = {c["id"]: c["name"] for c in coco_val["categories"]}
    all_cats = sorted(c2n.values())
    im2info = {im["id"]: im for im in coco_val["images"]}
    im2anns: dict[int, list[dict[str, Any]]] = {}
    for a in coco_val["annotations"]:
        if not a.get("iscrowd", 0):
            im2anns.setdefault(a["image_id"], []).append(a)

    vids = sorted(im2anns.keys())
    rng = random.Random(42)
    rng.shuffle(vids)
    eval_ids = vids[:500]
    reader = LazyZipReader(str(ds_dir / "val2017.zip"))

    tok_c = tokenizer(all_cats, context_length=32).to(device)
    tok_u = tokenizer(UNSEEN_EVAL_PHRASES, context_length=32).to(device)

    # Pre-encode all 80 COCO categories + 20 unseen phrases for every tower + measure text latency
    encoded: dict[str, dict[str, Any]] = {}
    for tname, info in towers.items():
        fn = info["encode_fn"]
        torch.cuda.synchronize()
        for _ in range(5):
            _ = fn(tok_u[:1])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(40):
            _ = fn(tok_u[:1])
        torch.cuda.synchronize()
        txt_ms = round(1000.0 * (time.perf_counter() - t0) / 40.0, 3)

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            fc, pmc = fn(tok_c)
            fu, pmu = fn(tok_u)
        encoded[tname] = {
            "txt_ms": txt_ms,
            "cats": {c: {"language_features": fc[:, i : i + 1], "language_mask": pmc[i : i + 1]} for i, c in enumerate(all_cats)},
            "unseen": {u: {"language_features": fu[:, i : i + 1], "language_mask": pmu[i : i + 1]} for i, u in enumerate(UNSEEN_EVAL_PHRASES)},
        }

    # Build per-image negative & unseen prompt schedule + SAM 3 teacher reference masks on 6E/6D
    sam3.transformer.decoder.layers = orig_dec_layers
    sam3.transformer.decoder.num_layers = 6
    t_unseen_cache = {u: sam3.backbone.forward_text([u], device=device) for u in UNSEEN_EVAL_PHRASES}

    taus = (0.50, 0.35)
    dec_configs = (("6E_6D", 6), ("6E_4D", 4))
    acc: dict[str, Any] = {
        dc_name: {
            tname: {
                tau: {"c_iou": [], "c_biou": [], "c_s": [], "c_m": [], "c_l": [], "c_rec": 0, "c_tot": 0, "c_fp": 0, "c_tn": 0, "u_iou": [], "u_biou": [], "u_rec": 0, "u_tot": 0, "u_fp": 0, "u_tn": 0}
                for tau in taus
            }
            for tname in towers
        }
        for dc_name, _ in dec_configs
    }

    rng_s = random.Random(12345)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for idx_i, img_id in enumerate(eval_ids):
            rgb = reader.read_rgb(f"val2017/{im2info[img_id]['file_name']}")
            h, w = rgb.shape[:2]

            # Student 768^2 FPN (computed ONCE per image!)
            xs = preprocess_image(rgb, 768).unsqueeze(0).to(device)
            fpn = vision_student.forward_grounding_fpn(xs)
            pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
            bb_stu = {"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn}

            # Teacher unseen reference on 6E/6D @ tau=0.50 (300 images x 2 prompts = 600 prompts, matching canonical protocol)
            unseen_pairs: list[tuple[str, np.ndarray | None]] = []
            if idx_i < 300:
                sam3.transformer.decoder.layers = orig_dec_layers
                sam3.transformer.decoder.num_layers = 6
                stt = proc.set_image(Image.fromarray(rgb))
                for ph in rng_s.sample(UNSEEN_EVAL_PHRASES, k=2):
                    stt["backbone_out"].update(t_unseen_cache[ph])
                    ot = sam3.forward_grounding(backbone_out=stt["backbone_out"], find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                    mt, _, _ = postprocess_grounding_out(ot, h, w, thresh=0.50)
                    unseen_pairs.append((ph, mt.any(0).squeeze(0).cpu().numpy().astype(bool) if mt.numel() > 0 else None))

            unions: dict[str, np.ndarray] = {}
            cat_areas: dict[str, int] = {}
            for a in im2anns[img_id]:
                c = c2n[a["category_id"]]
                m = decode_coco_ann_mask(a, h, w)
                if m is not None and m.any():
                    unions[c] = m if c not in unions else (unions[c] | m)
                    cat_areas[c] = int(unions[c].sum())
            negs = rng_s.sample([c for c in all_cats if c not in unions], k=2)

            from sam3.model.data_misc import FindStage
            pos_list = list(unions.items())
            all_p_types: list[tuple[str, str, Any]] = (
                [("pos", c, gtu) for c, gtu in pos_list]
                + [("neg", c, None) for c in negs]
                + [("uns", ph, ut) for ph, ut in unseen_pairs]
            )
            n_q = len(all_p_types)
            find_in_q = FindStage(
                img_ids=torch.zeros(n_q, dtype=torch.long, device=device),
                text_ids=torch.arange(n_q, dtype=torch.long, device=device),
                input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
                input_points=None, input_points_mask=None,
            )
            geo_q = sam3._get_dummy_prompt(num_prompts=n_q)

            for dc_name, n_dec in dec_configs:
                sam3.transformer.decoder.layers = orig_dec_layers[:n_dec]
                sam3.transformer.decoder.num_layers = n_dec
                for tname in towers:
                    enc_t = encoded[tname]
                    lf_list, lm_list = [], []
                    for kind, key_s, _ in all_p_types:
                        d_src = enc_t["unseen"][key_s] if kind == "uns" else enc_t["cats"][key_s]
                        lf_list.append(d_src["language_features"])
                        lm_list.append(d_src["language_mask"])
                    bb_q = {
                        **bb_stu,
                        "language_features": torch.cat(lf_list, dim=1),
                        "language_mask": torch.cat(lm_list, dim=0),
                    }
                    out_q = sam3.forward_grounding(backbone_out=bb_q, find_input=find_in_q, geometric_prompt=geo_q, find_target=None)
                    pres_q = out_q["presence_logit_dec"].float().sigmoid()
                    probs_q = (out_q["pred_logits"].float().sigmoid() * pres_q.unsqueeze(1)).squeeze(-1)
                    raw_m_q = out_q["pred_masks"]

                    for q_i, (kind, key_s, tgt) in enumerate(all_p_types):
                        for tau in taus:
                            st = acc[dc_name][tname][tau]
                            keep = probs_q[q_i] > tau
                            has_det = bool(keep.any().item())
                            if has_det:
                                pred_u = (
                                    F.interpolate(raw_m_q[q_i, keep].unsqueeze(1).float(), (h, w), mode="bilinear", align_corners=False)
                                    .gt(0.0).any(0).squeeze(0).cpu().numpy().astype(bool)
                                )
                            else:
                                pred_u = None

                            if kind == "pos":
                                st["c_tot"] += 1
                                area = cat_areas[key_s]
                                if pred_u is not None:
                                    iou_v = float(compute_iou(pred_u, tgt))
                                    biou_v = float(compute_boundary_iou(pred_u, tgt))
                                    if iou_v >= 50.0:
                                        st["c_rec"] += 1
                                else:
                                    iou_v, biou_v = 0.0, 0.0
                                st["c_iou"].append(iou_v)
                                st["c_biou"].append(biou_v)
                                if area < 1024:
                                    st["c_s"].append(iou_v)
                                elif area < 9216:
                                    st["c_m"].append(iou_v)
                                else:
                                    st["c_l"].append(iou_v)
                            elif kind == "neg":
                                st["c_tn"] += 1
                                if has_det:
                                    st["c_fp"] += 1
                            else:
                                if tgt is None:
                                    st["u_tn"] += 1
                                    if has_det:
                                        st["u_fp"] += 1
                                else:
                                    st["u_tot"] += 1
                                    if pred_u is not None:
                                        ui = float(compute_iou(pred_u, tgt))
                                        ub = float(compute_boundary_iou(pred_u, tgt))
                                        if ui >= 50.0:
                                            st["u_rec"] += 1
                                    else:
                                        ui, ub = 0.0, 0.0
                                    st["u_iou"].append(ui)
                                    st["u_biou"].append(ub)

            if (idx_i + 1) % 50 == 0:
                print(f"[EvalTextSuite] Processed {idx_i + 1}/500 images")

    sam3.transformer.decoder.layers = orig_dec_layers
    sam3.transformer.decoder.num_layers = 6

    summary: dict[str, Any] = {"towers_meta": {}, "results": {}}
    for tname, info in towers.items():
        summary["towers_meta"][tname] = {
            "text_params_M": info["text_params_M"],
            "vocab_params_M": info["vocab_params_M"],
            "rank": info["rank"],
            "unique_layers": info["unique_layers"],
            "seq_passes": info["seq_passes"],
            "text_latency_ms": encoded[tname]["txt_ms"],
        }
    for dc_name, _ in dec_configs:
        summary["results"][dc_name] = {}
        for tname in towers:
            summary["results"][dc_name][tname] = {}
            for tau in taus:
                st = acc[dc_name][tname][tau]
                tp = st["c_rec"]
                fn_c = st["c_tot"] - tp
                fp_c = st["c_fp"]
                prec = tp / max(1, tp + fp_c)
                rec = tp / max(1, st["c_tot"])
                f1 = 200.0 * prec * rec / max(1e-8, prec + rec)
                summary["results"][dc_name][tname][f"t{tau:.2f}"] = {
                    "pos_mIoU": round(float(np.mean(st["c_iou"])), 2),
                    "pos_BIoU": round(float(np.mean(st["c_biou"])), 2),
                    "pos_mIoU_S": round(float(np.mean(st["c_s"])), 2) if st["c_s"] else 0.0,
                    "pos_mIoU_M": round(float(np.mean(st["c_m"])), 2) if st["c_m"] else 0.0,
                    "pos_mIoU_L": round(float(np.mean(st["c_l"])), 2) if st["c_l"] else 0.0,
                    "pos_recall": round(100.0 * rec, 2),
                    "neg_fp_rate": round(100.0 * fp_c / max(1, st["c_tn"]), 2),
                    "presence_F1": round(f1, 2),
                    "unseen_mIoU": round(float(np.mean(st["u_iou"])), 2) if st["u_iou"] else 0.0,
                    "unseen_BIoU": round(float(np.mean(st["u_biou"])), 2) if st["u_biou"] else 0.0,
                    "unseen_rec": round(100.0 * st["u_rec"] / max(1, st["u_tot"]), 2),
                    "unseen_fp": round(100.0 * st["u_fp"] / max(1, st["u_tn"]), 2),
                }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=DEFAULT_REPOS_DIR)
    parser.add_argument("--student_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/unified_v4/unified_v4_final.pt"))
    parser.add_argument("--out_dir", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/unified_clean/text"))
    parser.add_argument("--out_json", type=str, default=os.path.join(DEFAULT_DATA_DIR, "results/eval_text_scaling_clean.json"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=512)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    data_dir = Path(args.data_dir)
    cache_dir = str(data_dir / "checkpoints" / "openclip_cache")
    os.environ["HF_HOME"] = cache_dir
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
    all_cats = sorted({c["name"] for c in coco_val["categories"]})
    v1_full_path = data_dir / "checkpoints" / "distill_text" / "OpenCLIP_ViTB32_best.pt"
    v4_12l_path = data_dir / "checkpoints" / "unified_v4" / "text" / "OpenCLIP_SVD192_12L_best.pt"
    v4_6l_stgb_path = data_dir / "checkpoints" / "unified_v4" / "text" / "OpenCLIP_SVD192_6L_best.pt"
    v2_4l_path = data_dir / "checkpoints" / "unified_v2" / "text" / "OpenCLIP_SVD192_4L_best.pt"

    train_histories: dict[str, Any] = {}
    need_train = not all(
        (out_dir / fn).exists()
        for fn in ("OpenCLIP_SVD64_12L.pt", "OpenCLIP_SVD128_12L.pt", "OpenCLIP_SVD192_6L_1stg.pt", "OpenCLIP_SVD192_6Lx2.pt")
    )
    if not need_train:
        print("All 4 newly trained text checkpoints already exist — skipping 500K teacher caching!")
        tok_train = torch.empty((1, 32), dtype=torch.long)
        t_cache = torch.empty((1, 32, 256), dtype=torch.bfloat16)
    else:
        phrases = build_rich_500k_corpus(data_dir, all_cats, target_train=500000)
        tok_train = tokenizer(phrases, context_length=32)
        t0 = time.perf_counter()
        n_tr = len(tok_train)
        t_cache = torch.empty((n_tr, 32, 256), dtype=torch.bfloat16)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, n_tr, 512):
                tb = tok_train[s : s + 512].to(device)
                tf, _ = teacher_forward_tokens(teacher_lb, tb)
                t_cache[s : s + 512] = tf.transpose(0, 1).to(torch.bfloat16).cpu()
        print(f"Cached {n_tr} teacher BF16 embeddings in {time.perf_counter() - t0:.1f}s")

    # 1. Rank-64 12L (41.6M)
    m_svd64_12l = init_12l_svd_from_v1(cache_dir, v1_full_path, rank=64)
    train_histories["SVD64_12L"] = train_one_stage_image_free(
        "SVD64_12L", m_svd64_12l, out_dir / "OpenCLIP_SVD64_12L.pt", tok_train, t_cache, epochs=args.epochs, batch_size=args.batch_size, lr=1.0e-4, device=device
    )

    # 2. Rank-128 12L (44.8M)
    m_svd128_12l = init_12l_svd_from_v1(cache_dir, v1_full_path, rank=128)
    train_histories["SVD128_12L"] = train_one_stage_image_free(
        "SVD128_12L", m_svd128_12l, out_dir / "OpenCLIP_SVD128_12L.pt", tok_train, t_cache, epochs=args.epochs, batch_size=args.batch_size, lr=8.0e-5, device=device
    )

    # 3. Clean 1-Stage Image-Free 6L (29.0M)
    m_svd192_6l_1stg = StandaloneCompactTextEncoder.from_openclip_svd(cache_dir, rank=192, layer_indices=(0, 2, 4, 6, 9, 11), num_loops=1)
    train_histories["SVD192_6L_1stg"] = train_one_stage_image_free(
        "SVD192_6L_1stg", m_svd192_6l_1stg, out_dir / "OpenCLIP_SVD192_6L_1stg.pt", tok_train, t_cache, epochs=args.epochs, batch_size=args.batch_size, lr=2.0e-4, device=device
    )

    # 4. Weight-Shared Looped 6L x 2 (29.0M params, 12 sequential passes!)
    m_svd192_6lx2 = StandaloneCompactTextEncoder(rank=192, num_layers=6, num_loops=2)
    sd_6l_base = {k: v for k, v in m_svd192_6l_1stg.cpu().state_dict().items() if k != "loop_embed"}
    m_svd192_6lx2.load_state_dict(sd_6l_base, strict=False)
    train_histories["SVD192_6Lx2"] = train_one_stage_image_free(
        "SVD192_6Lx2", m_svd192_6lx2, out_dir / "OpenCLIP_SVD192_6Lx2.pt", tok_train, t_cache, epochs=args.epochs, batch_size=args.batch_size, lr=1.5e-4, device=device
    )

    del t_cache, tok_train
    torch.cuda.empty_cache()

    # Load existing reference towers for unified comparison
    m_svd192_12l = StandaloneCompactTextEncoder(rank=192, num_layers=12, num_loops=1)
    m_svd192_12l.load_state_dict(torch.load(v4_12l_path, map_location="cpu", weights_only=True), strict=True)
    m_svd192_12l = m_svd192_12l.to(device).eval()

    m_svd192_6l_stgb = StandaloneCompactTextEncoder(rank=192, num_layers=6, num_loops=1)
    m_svd192_6l_stgb.load_state_dict(torch.load(v4_6l_stgb_path, map_location="cpu", weights_only=True), strict=True)
    m_svd192_6l_stgb = m_svd192_6l_stgb.to(device).eval()

    m_svd192_4l = StandaloneCompactTextEncoder(rank=192, num_layers=4, num_loops=1)
    m_svd192_4l.load_state_dict(torch.load(v2_4l_path, map_location="cpu", weights_only=True), strict=True)
    m_svd192_4l = m_svd192_4l.to(device).eval()

    m_full_12l = OpenCLIPFullTextAdapter(cache_dir)
    sd_full = {k: (v[:32].contiguous() if k == "positional_embedding" else v) for k, v in torch.load(v1_full_path, map_location="cpu", weights_only=True).items() if k not in ("attn_mask", "text_projection")}
    m_full_12l.load_state_dict(sd_full, strict=False)
    m_full_12l = m_full_12l.to(device).eval()

    m_svd64_12l = m_svd64_12l.to(device).eval()
    m_svd128_12l = m_svd128_12l.to(device).eval()
    m_svd192_6l_1stg = m_svd192_6l_1stg.to(device).eval()
    m_svd192_6lx2 = m_svd192_6lx2.to(device).eval()

    def _p_count(m: nn.Module) -> float:
        return round(sum(p.numel() for p in m.parameters()) / 1e6, 2)

    def _v_count(m: StandaloneCompactTextEncoder) -> float:
        return round((m.emb_u.weight.numel() + m.emb_v.weight.numel()) / 1e6, 2)

    towers = {
        "Teacher_24L_Full": {
            "encode_fn": lambda tok: teacher_forward_tokens(teacher_lb, tok),
            "text_params_M": round(sum(p.numel() for p in teacher_lb.parameters()) / 1e6, 2),
            "vocab_params_M": round(teacher_lb.encoder.token_embedding.weight.numel() / 1e6, 2),
            "rank": 1024, "unique_layers": 24, "seq_passes": 24,
        },
        "OpenCLIP_Full_12L": {
            "encode_fn": m_full_12l.forward_tokens,
            "text_params_M": _p_count(m_full_12l),
            "vocab_params_M": round(m_full_12l.token_embedding.weight.numel() / 1e6, 2),
            "rank": 512, "unique_layers": 12, "seq_passes": 12,
        },
        "OpenCLIP_SVD192_12L": {
            "encode_fn": m_svd192_12l.forward_tokens,
            "text_params_M": _p_count(m_svd192_12l), "vocab_params_M": _v_count(m_svd192_12l),
            "rank": 192, "unique_layers": 12, "seq_passes": 12,
        },
        "OpenCLIP_SVD128_12L": {
            "encode_fn": m_svd128_12l.forward_tokens,
            "text_params_M": _p_count(m_svd128_12l), "vocab_params_M": _v_count(m_svd128_12l),
            "rank": 128, "unique_layers": 12, "seq_passes": 12,
        },
        "OpenCLIP_SVD64_12L": {
            "encode_fn": m_svd64_12l.forward_tokens,
            "text_params_M": _p_count(m_svd64_12l), "vocab_params_M": _v_count(m_svd64_12l),
            "rank": 64, "unique_layers": 12, "seq_passes": 12,
        },
        "OpenCLIP_SVD192_6Lx2_Looped": {
            "encode_fn": m_svd192_6lx2.forward_tokens,
            "text_params_M": _p_count(m_svd192_6lx2), "vocab_params_M": _v_count(m_svd192_6lx2),
            "rank": 192, "unique_layers": 6, "seq_passes": 12,
        },
        "OpenCLIP_SVD192_6L_1stg": {
            "encode_fn": m_svd192_6l_1stg.forward_tokens,
            "text_params_M": _p_count(m_svd192_6l_1stg), "vocab_params_M": _v_count(m_svd192_6l_1stg),
            "rank": 192, "unique_layers": 6, "seq_passes": 6,
        },
        "OpenCLIP_SVD192_6L_stgB": {
            "encode_fn": m_svd192_6l_stgb.forward_tokens,
            "text_params_M": _p_count(m_svd192_6l_stgb), "vocab_params_M": _v_count(m_svd192_6l_stgb),
            "rank": 192, "unique_layers": 6, "seq_passes": 6,
        },
        "OpenCLIP_SVD192_4L": {
            "encode_fn": m_svd192_4l.forward_tokens,
            "text_params_M": _p_count(m_svd192_4l), "vocab_params_M": _v_count(m_svd192_4l),
            "rank": 192, "unique_layers": 4, "seq_passes": 4,
        },
    }

    eval_out = evaluate_full_500_suite(towers, vision_student, sam3, proc, tokenizer, data_dir, orig_dec_layers, device)
    eval_out["train_histories"] = train_histories
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(eval_out, indent=2) + "\n")
    print(f"=== Saved complete 9-tower Rank x Depth x Loop evaluation to {out_json} ===")


if __name__ == "__main__":
    main()
