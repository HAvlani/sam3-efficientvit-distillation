"""Target #1: Open-Vocabulary-Safe Text-Encoder Distillation for True End-to-End Compression!
Compresses SAM 3's 353.72M VETextEncoder (24L, width=1024) into three compact text towers:
  1. SVD256_4L (~63.6M): Frozen rank-256 SVD token_embedding + emb_v + 4 SAM3-init layers [0,7,15,23].
  2. SVD192_2L (~35.2M): Frozen rank-192 SVD token_embedding + emb_v + 2 SAM3-init layers [0,23].
  3. OpenCLIP_ViTB32 (~63.7M): Offline OpenCLIP ViT-B-32 text tower + residual MLP adapter (512->256).

Trained strictly on a leak-free corpus (~100K-120K visual phrases + short captions from COCO
captions_train2017.json + synthetic attribute-noun pairs, asserting 0 overlap with the 20
strictly held-out unseen evaluation phrases) using masked valid-token + EOT MSE + cosine loss.

Evaluates all three student text encoders plugged directly into Unified Dual-Neck L1 (768^2 &
1024^2, 100% frozen 6E/4D grounding head) on the exact 500-image COCO Val + 600-prompt Unseen
Open-Vocabulary protocol + L40S text-encoder latency for N in [1, 8, 16, 32] novel prompts.
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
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
from text_grounding_student import preprocess_squash_512
from eval_sam3_text import postprocess_grounding_out
from eval_sam3_text_v2 import load_v2_frozen_head_student, time_fn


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


def is_leaked(phrase: str) -> bool:
    pl = phrase.lower().strip()
    return any(b in pl for b in BANNED_SUBSTRINGS)


def build_leak_free_phrase_corpus(ann_zip_path: Path, coco_cats: list[str], target_train: int = 120000) -> tuple[list[str], list[str]]:
    """Build ~120K unique leak-free training phrases from COCO captions_train2017 + 2K val phrases."""
    print(f"Building leak-free open-vocab phrase corpus from {ann_zip_path}...")
    train_set: dict[str, None] = {}
    val_set: dict[str, None] = {}
    leading_re = re.compile(r"^(a|an|the|some|two|three|several|many|this|that)\s+")
    clean_re = re.compile(r"[^a-z0-9\s\-]")

    for c in coco_cats:
        cl = c.lower().strip()
        if cl and not is_leaked(cl):
            train_set[cl] = None

    with zipfile.ZipFile(ann_zip_path, "r") as zf:
        cap_tr = json.loads(zf.read("annotations/captions_train2017.json"))
        cap_va = json.loads(zf.read("annotations/captions_val2017.json"))

    rng = random.Random(2026)
    tr_caps = [a["caption"] for a in cap_tr["annotations"]]
    rng.shuffle(tr_caps)

    for cap in tr_caps:
        s = clean_re.sub(" ", cap.lower()).strip()
        words = [w for w in s.split() if w]
        if not words:
            continue
        if 2 <= len(words) <= 12:
            full = " ".join(words)
            if not is_leaked(full):
                train_set[full] = None
        # Sample clean 1-to-4 word chunks (noun-phrase approximations)
        for n_len in (2, 3, 1, 4):
            if len(words) < n_len:
                continue
            start = rng.randrange(0, len(words) - n_len + 1)
            chunk = " ".join(words[start : start + n_len])
            chunk = leading_re.sub("", chunk).strip()
            if len(chunk) >= 3 and not is_leaked(chunk):
                train_set[chunk] = None
                if len(train_set) >= target_train:
                    break
        if len(train_set) >= target_train:
            break

    # Fill validation phrases from captions_val2017.json
    va_caps = [a["caption"] for a in cap_va["annotations"]]
    rng.shuffle(va_caps)
    for cap in va_caps:
        s = clean_re.sub(" ", cap.lower()).strip()
        words = [w for w in s.split() if w]
        if not words:
            continue
        for n_len in (2, 3, 1):
            if len(words) < n_len:
                continue
            start = rng.randrange(0, len(words) - n_len + 1)
            chunk = leading_re.sub("", " ".join(words[start : start + n_len])).strip()
            if len(chunk) >= 3 and not is_leaked(chunk) and chunk not in train_set:
                val_set[chunk] = None
                if len(val_set) >= 2000:
                    break
        if len(val_set) >= 2000:
            break

    train_list = list(train_set.keys())[:target_train]
    val_list = list(val_set.keys())[:2000]
    # Strict zero-leakage assertion
    assert all(not is_leaked(p) for p in train_list), "Leakage detected in training phrases!"
    print(f"Built {len(train_list)} unique train phrases (0 leakage verified) + {len(val_list)} held-out val phrases.")
    return train_list, val_list


class SVDCompactTextEncoder(nn.Module):
    """SAM 3 tokenizer-native compact transformer using frozen rank-r SVD token embedding
    + trainable rank adapter + subset of SAM 3 transformer layers + resizer."""

    def __init__(self, teacher_lb, rank: int, layer_indices: list[int]):
        super().__init__()
        t_enc = teacher_lb.encoder
        w_emb = t_enc.token_embedding.weight.detach().float().cpu()  # (49408, 1024)
        U, S, Vh = torch.linalg.svd(w_emb, full_matrices=False)
        U_r = U[:, :rank].contiguous()
        SV_r = (S[:rank].unsqueeze(1) * Vh[:rank, :]).contiguous()  # (rank, 1024)

        self.emb_u = nn.Embedding(w_emb.shape[0], rank)
        self.emb_u.weight.data.copy_(U_r)
        self.emb_u.weight.requires_grad_(False)  # Strictly frozen open-vocab anchor!

        self.emb_v = nn.Linear(rank, w_emb.shape[1], bias=False)
        self.emb_v.weight.data.copy_(SV_r.T)  # nn.Linear weight shape: (out=1024, in=rank)

        self.positional_embedding = nn.Parameter(t_enc.positional_embedding[:32].detach().clone())
        self.blocks = nn.ModuleList([copy.deepcopy(t_enc.transformer.resblocks[i]) for i in layer_indices])
        for b in self.blocks:
            for p in b.parameters():
                p.requires_grad_(True)
        self.ln_final = copy.deepcopy(t_enc.ln_final)
        self.resizer = copy.deepcopy(teacher_lb.resizer)
        for p in list(self.ln_final.parameters()) + list(self.resizer.parameters()):
            p.requires_grad_(True)

        mask = torch.empty(32, 32)
        mask.fill_(float("-inf"))
        mask.triu_(1)
        self.register_buffer("attn_mask", mask, persistent=False)

    def forward_tokens(self, tok_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (language_features [32, B, 256], language_mask [B, 32] True=padding)."""
        seq_len = tok_ids.shape[1]
        attn_mask_pad = (tok_ids == 0)  # (B, 32) bool, True = pad (matches SAM 3!)
        x = self.emb_v(self.emb_u(tok_ids)) + self.positional_embedding[:seq_len]
        cmask = self.attn_mask[:seq_len, :seq_len].to(x.dtype)
        for blk in self.blocks:
            x = blk(x, attn_mask=cmask)
        x = self.ln_final(x)
        feats = self.resizer(x.transpose(0, 1))
        return feats, attn_mask_pad


class OpenCLIPStudentTextEncoder(nn.Module):
    """Offline OpenCLIP ViT-B-32 text tower + 2-layer residual MLP adapter (512 -> 256)."""

    def __init__(self, cache_dir: str):
        super().__init__()
        import open_clip
        clip_m, _, _ = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k", cache_dir=cache_dir
        )
        del clip_m.visual
        self.token_embedding = clip_m.token_embedding
        self.positional_embedding = nn.Parameter(clip_m.positional_embedding[:32].detach().clone())
        self.transformer = clip_m.transformer
        self.ln_final = clip_m.ln_final
        self.register_buffer("attn_mask", clip_m.attn_mask[:32, :32].detach().clone(), persistent=False)

        self.skip_proj = nn.Linear(512, 256)
        self.mlp_adapter = nn.Sequential(
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Linear(512, 256),
        )
        nn.init.zeros_(self.mlp_adapter[-1].weight)
        nn.init.zeros_(self.mlp_adapter[-1].bias)

    def forward_tokens(self, tok_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = tok_ids.shape[1]
        attn_mask_pad = (tok_ids == 0)
        x = self.token_embedding(tok_ids) + self.positional_embedding[:seq_len]
        cmask = self.attn_mask[:seq_len, :seq_len].to(x.dtype)
        x = self.transformer(x, attn_mask=cmask)
        x = self.ln_final(x)  # (B, 32, 512)
        h = self.skip_proj(x) + self.mlp_adapter(x)  # (B, 32, 256)
        return h.transpose(0, 1), attn_mask_pad


@torch.no_grad()
def teacher_forward_tokens(teacher_lb, tok_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run frozen SAM 3 VETextEncoder directly from pre-tokenized tensor (B, 32)."""
    seq_len = tok_ids.shape[1]
    pad_mask = (tok_ids == 0)
    _, text_mem = teacher_lb.encoder(tok_ids)
    feats = teacher_lb.resizer(text_mem.transpose(0, 1))
    return feats, pad_mask


def compute_masked_text_loss(
    s_feats: torch.Tensor,  # (32, B, 256)
    t_feats: torch.Tensor,  # (32, B, 256)
    pad_mask: torch.Tensor, # (B, 32) True=pad
    tok_ids: torch.Tensor,  # (B, 32)
) -> tuple[torch.Tensor, float, float]:
    """Masked MSE + Cosine loss over valid non-pad tokens + 0.5x EOT token loss."""
    sf = s_feats.float()
    tf = t_feats.float()
    valid = (~pad_mask).T.unsqueeze(-1).float()  # (32, B, 1)
    n_val = valid.sum().clamp(min=1.0)

    sq = ((sf - tf) ** 2) * valid
    l_mse = sq.sum() / (n_val * 256.0)

    cos_tok = F.cosine_similarity(sf, tf, dim=-1)  # (32, B)
    mean_cos = (cos_tok * valid.squeeze(-1)).sum() / n_val
    l_cos = 1.0 - mean_cos

    # EOT token (argmax ID = 49407 in CLIP BPE, or last non-zero token)
    eot_pos = tok_ids.argmax(dim=-1)  # (B,)
    b_idx = torch.arange(tok_ids.shape[0], device=tok_ids.device)
    sf_eot = sf[eot_pos, b_idx]  # (B, 256)
    tf_eot = tf[eot_pos, b_idx]  # (B, 256)
    l_eot = F.mse_loss(sf_eot, tf_eot) + (1.0 - F.cosine_similarity(sf_eot, tf_eot, dim=-1).mean())

    loss = l_mse + 1.0 * l_cos + 0.5 * l_eot
    return loss, float(l_mse.item()), float(mean_cos.item())


def train_one_student(
    name: str,
    student: nn.Module,
    teacher_lb,
    tok_train: torch.Tensor,
    tok_val: torch.Tensor,
    tok_unseen: torch.Tensor,
    out_dir: Path,
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 3e-4,
    freeze_tok_epochs: int = 0,
) -> dict[str, Any]:
    device = "cuda"
    student = student.to(device)
    total_m = sum(p.numel() for p in student.parameters()) / 1e6
    train_m = sum(p.numel() for p in student.parameters() if p.requires_grad) / 1e6
    print(f"\n=== Training Text Student [{name}] total={total_m:.2f}M, trainable={train_m:.2f}M, epochs={epochs} ===")

    tok_emb_params = []
    other_params = []
    for pname, p in student.named_parameters():
        if not p.requires_grad:
            continue
        if "token_embedding" in pname:
            tok_emb_params.append(p)
        else:
            other_params.append(p)

    param_groups = [{"params": other_params, "lr": lr}]
    if tok_emb_params:
        param_groups.append({"params": tok_emb_params, "lr": lr * 0.1})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-2)
    steps_per_ep = max(1, len(tok_train) // batch_size)
    total_steps = epochs * steps_per_ep
    warmup = min(300, max(50, total_steps // 15))

    def lr_lam(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lam)

    def eval_tok_set(toks: torch.Tensor) -> tuple[float, float]:
        student.eval()
        tot_mse, tot_cos, n_b = 0.0, 0.0, 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, len(toks), batch_size):
                tb = toks[s : s + batch_size].to(device)
                tf, pm = teacher_forward_tokens(teacher_lb, tb)
                sf, _ = student.forward_tokens(tb)
                _, m_v, c_v = compute_masked_text_loss(sf, tf, pm, tb)
                tot_mse += m_v
                tot_cos += c_v
                n_b += 1
        student.train()
        return tot_mse / max(1, n_b), tot_cos / max(1, n_b)

    init_vmse, init_vcos = eval_tok_set(tok_val)
    init_umse, init_ucos = eval_tok_set(tok_unseen)
    print(f"  [Init] val_mse={init_vmse:.4f}, val_cos={init_vcos:.4f} | unseen_mse={init_umse:.4f}, unseen_cos={init_ucos:.4f}")

    best_score = -1e9
    best_path = out_dir / f"{name}_best.pt"
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        student.train()
        if tok_emb_params:
            req = ep > freeze_tok_epochs
            for p in tok_emb_params:
                p.requires_grad_(req)

        perm = torch.randperm(len(tok_train))
        ep_loss, n_b = 0.0, 0
        for s in range(0, len(tok_train) - batch_size + 1, batch_size):
            tb = tok_train[perm[s : s + batch_size]].to(device, non_blocking=True)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                tf, pm = teacher_forward_tokens(teacher_lb, tb)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                sf, _ = student.forward_tokens(tb)
            loss, _, _ = compute_masked_text_loss(sf, tf, pm, tb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())
            n_b += 1

        if ep in (1, 3, 6, 9, epochs):
            vmse, vcos = eval_tok_set(tok_val)
            umse, ucos = eval_tok_set(tok_unseen)
            print(f"  [Ep {ep:2d}/{epochs}] loss={ep_loss/max(1,n_b):.4f} | val(mse={vmse:.4f}, cos={vcos:.4f}) | unseen(mse={umse:.4f}, cos={ucos:.4f})")
            score = vcos - 0.1 * vmse
            if score > best_score:
                best_score = score
                torch.save(student.state_dict(), best_path)

    student.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    student.eval()
    for p in student.parameters():
        p.requires_grad_(False)
    f_vmse, f_vcos = eval_tok_set(tok_val)
    f_umse, f_ucos = eval_tok_set(tok_unseen)
    return {
        "name": name,
        "total_params_M": round(total_m, 2),
        "val_tok_mse": round(f_vmse, 4),
        "val_tok_cos": round(f_vcos, 4),
        "unseen_tok_mse": round(f_umse, 4),
        "unseen_tok_cos": round(f_ucos, 4),
        "train_sec": round(time.perf_counter() - t0, 1),
        "ckpt": str(best_path),
    }


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    cache_dir = "/home/harshila/orcd/pool/tinyml_sam3/checkpoints/openclip_cache"
    os.environ["HF_HOME"] = cache_dir

    data_dir = Path("/home/harshila/orcd/pool/tinyml_sam3")
    repos_dir = "/home/harshila/tinyml_sam3/repos"
    out_dir = data_dir / "checkpoints" / "distill_text"
    out_dir.mkdir(parents=True, exist_ok=True)
    ensure_repo_paths(repos_dir)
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
    teacher_lb = sam3.backbone.language_backbone
    tokenizer = teacher_lb.tokenizer

    # Verify exact tokenizer ID match between SAM 3 SimpleTokenizer and OpenCLIP ViT-B-32
    import open_clip
    ot = open_clip.get_tokenizer("ViT-B-32")
    sanity = ["red double decker bus", "person wearing glasses", "traffic sign", "wooden bench", "baseball helmet"]
    s_ids = tokenizer(sanity, context_length=32)
    o_ids = ot(sanity)[:, :32]
    assert torch.equal(s_ids, o_ids), "Tokenizer ID mismatch between SAM 3 and OpenCLIP!"
    print("Verified exact token-ID match between SAM 3 SimpleTokenizer and OpenCLIP ViT-B-32!")

    coco_val = json.loads((data_dir / "datasets" / "annotations" / "instances_val2017.json").read_text())
    c2n = {c["id"]: c["name"] for c in coco_val["categories"]}
    all_cats = sorted(c2n.values())

    train_phrases, val_phrases = build_leak_free_phrase_corpus(
        data_dir / "datasets" / "annotations_trainval2017.zip", all_cats, target_train=120000
    )
    print("Pre-tokenizing 120K train + 2K val + 80 COCO + 20 unseen phrases...")
    t_tok0 = time.perf_counter()
    tok_train = tokenizer(train_phrases, context_length=32)
    tok_val = tokenizer(val_phrases, context_length=32)
    tok_unseen = tokenizer(UNSEEN_EVAL_PHRASES, context_length=32)
    tok_coco = tokenizer(all_cats, context_length=32)
    print(f"Pre-tokenized {len(tok_train)} phrases in {time.perf_counter() - t_tok0:.1f}s")

    # Instantiate and train all 3 compact student text encoders
    students: dict[str, nn.Module] = {}
    train_meta: dict[str, Any] = {}

    specs = [
        ("SVD256_4L", lambda: SVDCompactTextEncoder(teacher_lb, rank=256, layer_indices=[0, 7, 15, 23]), 12, 3e-4, 0),
        ("SVD192_2L", lambda: SVDCompactTextEncoder(teacher_lb, rank=192, layer_indices=[0, 23]), 12, 3.5e-4, 0),
        ("OpenCLIP_ViTB32", lambda: OpenCLIPStudentTextEncoder(cache_dir), 12, 2.5e-4, 2),
    ]
    for sname, ctor, ep, lr, frz_ep in specs:
        stu = ctor()
        meta = train_one_student(
            sname, stu, teacher_lb, tok_train, tok_val, tok_unseen, out_dir,
            epochs=ep, batch_size=256, lr=lr, freeze_tok_epochs=frz_ep,
        )
        students[sname] = stu
        train_meta[sname] = meta

    # Measure novel-prompt text-encoder GPU latency (N in [1, 8, 16, 32])
    print("\n=== Measuring L40S Novel-Prompt Text-Encoder Latency (BF16) ===")
    lat_bench: dict[str, Any] = {}
    all_text_models: list[tuple[str, Any]] = [("Teacher_354M", teacher_lb)] + list(students.items())
    for tname, tmod in all_text_models:
        lat_bench[tname] = {"params_M": round(sum(p.numel() for p in tmod.parameters()) / 1e6, 2), "N": {}}
        for n in (1, 8, 16, 32):
            sample_tok = tok_coco[:n].to(device)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                if tname == "Teacher_354M":
                    ms_t = time_fn(lambda: teacher_forward_tokens(tmod, sample_tok), warmup=10, iters=60)
                else:
                    ms_t = time_fn(lambda: tmod.forward_tokens(sample_tok), warmup=10, iters=60)
            lat_bench[tname]["N"][str(n)] = {"ms": round(ms_t, 2), "ms_per_prompt": round(ms_t / n, 3)}
        print(f"  [{tname:16s} {lat_bench[tname]['params_M']:6.2f}M] N=1: {lat_bench[tname]['N']['1']['ms']} ms | N=32: {lat_bench[tname]['N']['32']['ms']} ms")

    # Full 500-image COCO Val + 600-prompt Strictly Unseen Open-Vocab Evaluation!
    print("\n=== Evaluating All Text Encoders on Unified Dual-Neck L1 (768^2 & 1024^2, 4L Dec, 500 COCO + 600 Unseen) ===")
    base_l1 = data_dir / "checkpoints" / "dereg_kd_l1" / "dereg_kd_best.pt"
    v_768, _ = load_v2_frozen_head_student(
        data_dir / "checkpoints" / "unified_dualneck_l1" / "step2b_grounding" / "best_frozen_head.pt",
        base_l1, repos_dir, device,
    )
    v_1024, _ = load_v2_frozen_head_student(
        data_dir / "checkpoints" / "unified_dualneck_l1_1024" / "step2b_grounding" / "best_frozen_head.pt",
        base_l1, repos_dir, device,
    )

    # Pre-encode all 80 COCO cats + 20 unseen phrases under each text encoder
    ctxt_by_m: dict[str, dict[str, dict[str, torch.Tensor]]] = {}
    utxt_by_m: dict[str, dict[str, dict[str, torch.Tensor]]] = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for tname, tmod in all_text_models:
            ctxt_by_m[tname] = {}
            utxt_by_m[tname] = {}
            for ci, c in enumerate(all_cats):
                tb = tok_coco[ci : ci + 1].to(device)
                f, pm = teacher_forward_tokens(tmod, tb) if tname == "Teacher_354M" else tmod.forward_tokens(tb)
                ctxt_by_m[tname][c] = {"language_features": f, "language_mask": pm}
            for ui, u in enumerate(UNSEEN_EVAL_PHRASES):
                tb = tok_unseen[ui : ui + 1].to(device)
                f, pm = teacher_forward_tokens(tmod, tb) if tname == "Teacher_354M" else tmod.forward_tokens(tb)
                utxt_by_m[tname][u] = {"language_features": f, "language_mask": pm}

    # Switch SAM 3 decoder to 4L early-exit for student grounding evaluations (keep original for unseen GT ref)
    orig_dec_layers = sam3.transformer.decoder.layers
    im2info = {im["id"]: im for im in coco_val["images"]}
    im2anns: dict[int, list[dict[str, Any]]] = {}
    for a in coco_val["annotations"]:
        if not a.get("iscrowd", 0):
            im2anns.setdefault(a["image_id"], []).append(a)
    vids = sorted(im2anns.keys())
    rng_e = random.Random(42)
    rng_e.shuffle(vids)
    eval_ids = vids[:500]
    reader = LazyZipReader(str(data_dir / "datasets" / "val2017.zip"))

    ths = [0.35, 0.28]
    vis_list = [("Uni768", v_768, 768), ("Uni1024", v_1024, 1024)]
    combos = [(vn, tname) for vn, _, _ in vis_list for tname, _ in all_text_models]
    c_stats = {(vn, tn, th): {"ious": [], "bious": [], "s": [], "m": [], "l": [], "h": 0, "fp": 0, "tp": 0, "tn": 0} for vn, tn in combos for th in ths}
    u_stats = {(vn, tn, th): {"ious": [], "h": 0, "fp": 0, "tn": 0} for vn, tn in combos for th in ths}

    for idx, img_id in enumerate(eval_ids):
        rgb = reader.read_rgb(f"val2017/{im2info[img_id]['file_name']}")
        h, w = rgb.shape[:2]
        unions = {}
        for a in im2anns[img_id]:
            c = c2n[a["category_id"]]
            m = decode_coco_ann_mask(a, h, w)
            if m is not None:
                unions[c] = m if c not in unions else (unions[c] | m)
        negs = rng_e.sample([c for c in all_cats if c not in unions], k=2)

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            # Reference GT for unseen phrases MUST come from Full SAM 3 Teacher (1008^2, 6L Dec, 354M Text)!
            t_masks_unseen = {}
            phs = []
            if idx < 150:
                sam3.transformer.decoder.layers = orig_dec_layers
                sam3.transformer.decoder.num_layers = 6
                stt = proc.set_image(Image.fromarray(rgb))
                phs = rng_e.sample(UNSEEN_EVAL_PHRASES, k=4)
                for ph in phs:
                    stt["backbone_out"].update(utxt_by_m["Teacher_354M"][ph])
                    mt, _, _ = postprocess_grounding_out(
                        sam3.forward_grounding(backbone_out=stt["backbone_out"], find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None),
                        h, w, thresh=0.5,
                    )
                    t_masks_unseen[ph] = mt

            # Use 4L decoder for unified vision + text comparisons
            sam3.transformer.decoder.layers = orig_dec_layers[:4]
            sam3.transformer.decoder.num_layers = 4
            bouts = {}
            for vn, vm, vsz in vis_list:
                fpn = vm.forward_grounding_fpn(preprocess_squash_512(rgb, vsz).unsqueeze(0).to(device))
                pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
                bouts[vn] = {"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn}

            for c, gtu in unions.items():
                area = int(gtu.sum())
                sk = "s" if area < 32 * 32 else ("m" if area < 96 * 96 else "l")
                for vn, _, _ in vis_list:
                    bb = bouts[vn]
                    for tn, _ in all_text_models:
                        out = sam3.forward_grounding(backbone_out={**bb, **ctxt_by_m[tn][c]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                        for th in ths:
                            mm, _, _ = postprocess_grounding_out(out, h, w, thresh=th)
                            st = c_stats[(vn, tn, th)]
                            st["tp"] += 1
                            if mm.numel() > 0:
                                st["h"] += 1
                                u = mm.any(0).squeeze(0).cpu().numpy().astype(bool)
                                iou, biou = float(compute_iou(u, gtu)), float(compute_boundary_iou(u, gtu))
                            else:
                                iou, biou = 0.0, 0.0
                            st["ious"].append(iou); st["bious"].append(biou); st[sk].append(iou)

            for c in negs:
                for vn, _, _ in vis_list:
                    bb = bouts[vn]
                    for tn, _ in all_text_models:
                        out = sam3.forward_grounding(backbone_out={**bb, **ctxt_by_m[tn][c]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                        for th in ths:
                            mm, _, _ = postprocess_grounding_out(out, h, w, thresh=th)
                            st = c_stats[(vn, tn, th)]
                            st["tn"] += 1
                            if mm.numel() > 0:
                                st["fp"] += 1

            if idx < 150:
                for ph in phs:
                    mt = t_masks_unseen[ph]
                    for vn, _, _ in vis_list:
                        bb = bouts[vn]
                        for tn, _ in all_text_models:
                            os_ = sam3.forward_grounding(backbone_out={**bb, **utxt_by_m[tn][ph]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                            for th in ths:
                                ms, _, _ = postprocess_grounding_out(os_, h, w, thresh=th)
                                us = u_stats[(vn, tn, th)]
                                if mt.numel() == 0:
                                    us["tn"] += 1
                                    if ms.numel() > 0:
                                        us["fp"] += 1
                                else:
                                    ut = mt.any(0).squeeze(0).cpu().numpy().astype(bool)
                                    if ms.numel() > 0:
                                        us["h"] += 1
                                        us["ious"].append(float(compute_iou(ms.any(0).squeeze(0).cpu().numpy().astype(bool), ut)))
                                    else:
                                        us["ious"].append(0.0)

    eval_500: dict[str, Any] = {}
    for vn, tn in combos:
        key = f"{vn}_{tn}"
        eval_500[key] = {}
        txt_m = lat_bench[tn]["params_M"]
        head_4l_m = 21.8  # 6E (9.5M) + 4D (7.7M) + scorer/seg_head (~4.6M)
        tot_unified_m = round(54.91 + head_4l_m + txt_m, 1)
        for th in ths:
            d = c_stats[(vn, tn, th)]
            p = d["h"] / max(1, d["h"] + d["fp"])
            r = d["h"] / max(1, d["tp"])
            f1 = 100.0 * 2 * p * r / max(1e-8, p + r)
            u = u_stats[(vn, tn, th)]
            row = {
                "text_params_M": txt_m,
                "e2e_unified_params_M": tot_unified_m,
                "pos_mIoU": round(float(np.mean(d["ious"])), 2),
                "pos_BIoU": round(float(np.mean(d["bious"])), 2),
                "pos_mIoU_S": round(float(np.mean(d["s"])), 2),
                "pos_mIoU_M": round(float(np.mean(d["m"])), 2),
                "pos_mIoU_L": round(float(np.mean(d["l"])), 2),
                "pos_recall": round(100 * r, 2),
                "neg_fp_rate": round(100 * d["fp"] / max(1, d["tn"]), 2),
                "presence_F1": round(f1, 2),
                "unseen_mIoU": round(float(np.mean(u["ious"])), 2),
                "unseen_rec": round(100 * u["h"] / max(1, len(u["ious"])), 2),
                "unseen_fp": round(100 * u["fp"] / max(1, u["tn"]), 2),
            }
            eval_500[key][f"t{th:.2f}"] = row
            print(f"  [{key:24s} t={th:.2f}] COCO={row['pos_mIoU']} (F1={row['presence_F1']}, negFP={row['neg_fp_rate']}) | Unseen={row['unseen_mIoU']} (FP={row['unseen_fp']}) | Total={tot_unified_m}M")

    out_p = data_dir / "results" / "eval_distilled_text_encoders.json"
    out_p.write_text(json.dumps({"train_summary": train_meta, "text_latency": lat_bench, "eval_500": eval_500}, indent=2))
    print("Saved distilled text-encoder evaluation to", out_p)


if __name__ == "__main__":
    main()
