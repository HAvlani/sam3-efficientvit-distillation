"""Stage 1 (v2): Balanced Image-Free `12L` SVD-192 Text Distillation.
Fixes tail-noun coverage (LVIS 1,203 categories + synonyms + definitions + attribute combinations)
and embeds SAM 3's exact `"visual"` / `""` control tokens directly inside the text tower.
Zero images, zero SA-Co concept labels.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import re
import time
import zipfile
from pathlib import Path

import torch
import torch.nn.functional as F

from models_wrapper import ensure_repo_paths
from predictor import StandaloneCompactTextEncoder
from train_text_encoder import (
    ATTR_NOUNS,
    COLORS,
    MATERIALS,
    OPEN_VOCAB_PHRASES,
    PART_PHRASES,
    TEXTURES,
    build_lr_lambda,
    compute_norm_preserving_text_loss,
    is_leaked,
)
from unified_student import DEFAULT_DATA_DIR, DEFAULT_REPOS_DIR, reset_leaked_cuda_autocast


def build_v2_balanced_corpus(data_dir: Path, target_total: int = 500000) -> tuple[list[str], list[str], list[str]]:
    """
    Build a balanced leak-free corpus:
      - `tail_phrases`: LVIS categories, synonyms, short definitions, and attribute+LVIS nouns (oversampled in training!)
      - `base_phrases`: COCO categories, RefCOCO train expressions, and COCO captions
      - `control_tokens`: Exact SAM 3 control prompts (`"visual"`, `""`)
    """
    ds_dir = data_dir / "datasets"
    clean_re = re.compile(r"[^a-z0-9\s\-]")
    lead_re = re.compile(r"^(a|an|the|some|two|three|four|several|many|this|that)\s+")

    def _clean(p: str) -> str:
        s = lead_re.sub("", clean_re.sub(" ", p.lower())).strip()
        return re.sub(r"\s+", " ", s)

    tail_set: dict[str, None] = {}
    base_set: dict[str, None] = {}

    def _add_tail(p: str) -> None:
        s = _clean(p)
        if 2 <= len(s) <= 80 and not is_leaked(s):
            tail_set[s] = None

    def _add_base(p: str) -> None:
        s = _clean(p)
        if 2 <= len(s) <= 80 and not is_leaked(s):
            base_set[s] = None

    # 1. LVIS 1,203 categories + synonyms + definitions + attribute combinations
    lvis_path = ds_dir / "annotations" / "lvis_v1_val.json"
    lvis_nouns: list[str] = []
    if lvis_path.exists():
        lvis = json.loads(lvis_path.read_text())
        for cat in lvis.get("categories", []):
            cname = cat.get("name", "").replace("_", " ")
            _add_tail(cname)
            lvis_nouns.append(_clean(cname))
            for syn in cat.get("synonyms", []):
                sname = str(syn).replace("_", " ")
                _add_tail(sname)
                lvis_nouns.append(_clean(sname))
            for seg in re.split(r"[;,.()]", str(cat.get("def", ""))):
                words = _clean(seg).split()
                if 1 <= len(words) <= 5:
                    _add_tail(" ".join(words))

    lvis_nouns = [n for n in dict.fromkeys(lvis_nouns) if n]
    rng = random.Random(2026)
    for pref in COLORS + MATERIALS + TEXTURES:
        for nn_w in ATTR_NOUNS:
            _add_tail(f"{pref} {nn_w}")
        for ln in rng.sample(lvis_nouns, k=min(120, len(lvis_nouns))):
            _add_tail(f"{pref} {ln}")

    # 2. COCO categories + open-vocab + RefCOCO train expressions + COCO captions
    coco_val = json.loads((ds_dir / "annotations" / "instances_val2017.json").read_text())
    for c in coco_val["categories"]:
        _add_base(c["name"])
    for p in OPEN_VOCAB_PHRASES + list(PART_PHRASES):
        _add_base(p)

    for rp in ds_dir.glob("refcoco/**/refs(unc).p"):
        try:
            with open(rp, "rb") as f:
                refs = pickle.load(f)
            for ref in refs:
                if ref.get("split") == "train":
                    for sent in ref.get("sentences", []):
                        _add_base(sent.get("sent", ""))
        except Exception:
            pass

    ann_zip = ds_dir / "annotations_trainval2017.zip"
    with zipfile.ZipFile(ann_zip, "r") as zf:
        cap_tr = json.loads(zf.read("annotations/captions_train2017.json"))
    tr_anns = list(cap_tr["annotations"])
    rng.shuffle(tr_anns)
    for ann in tr_anns:
        s = re.sub(r"\s+", " ", clean_re.sub(" ", ann["caption"].lower())).strip()
        words = s.split()
        if not words:
            continue
        if len(base_set) < target_total and 2 <= len(words) <= 14:
            _add_base(s)
        for n_len in (2, 3, 4, 1, 5):
            if len(words) >= n_len:
                start = rng.randrange(0, len(words) - n_len + 1)
                _add_base(" ".join(words[start : start + n_len]))
        if len(base_set) + len(tail_set) >= target_total:
            break

    tail_list = list(tail_set.keys())
    base_list = list(base_set.keys())[: max(1, target_total - len(tail_list))]
    ctrl_list = ["visual", ""]
    assert all(not is_leaked(p) for p in tail_list + base_list), "Leakage detected!"
    print(f"Built v2 corpus: {len(tail_list)} tail/LVIS phrases + {len(base_list)} base phrases + {len(ctrl_list)} control tokens.")
    return tail_list, base_list, ctrl_list


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=DEFAULT_REPOS_DIR)
    parser.add_argument("--out_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/v2/text_12l_svd192_v2.pt"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    data_dir = Path(args.data_dir)
    cache_dir = str(data_dir / "checkpoints" / "openclip_cache")
    os.environ["HF_HOME"] = cache_dir
    ensure_repo_paths(args.repos_dir)

    from sam3.model_builder import build_sam3_image_model

    device = "cuda"
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    sam3 = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False, device=device, eval_mode=True,
        enable_segmentation=False, enable_inst_interactivity=False,
    ).eval()
    reset_leaked_cuda_autocast()
    tokenizer = sam3.backbone.language_backbone.tokenizer

    tail_phrases, base_phrases, ctrl_tokens = build_v2_balanced_corpus(data_dir, target_total=500000)

    # Repeat tail phrases 3x so LVIS/tail nouns are strongly represented in every epoch
    all_unique = list(dict.fromkeys(tail_phrases + base_phrases + ctrl_tokens))
    print(f"Caching SAM 3 VETextEncoder targets for {len(all_unique)} unique phrases...", flush=True)
    t0 = time.perf_counter()
    tok_all = tokenizer(all_unique, context_length=32)
    feats_cpu = torch.empty((len(all_unique), 32, 256), dtype=amp_dtype)
    mask_cpu = torch.empty((len(all_unique), 32), dtype=torch.bool)
    with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
        for s in range(0, len(all_unique), 1024):
            e = min(len(all_unique), s + 1024)
            td = sam3.backbone.forward_text(all_unique[s:e], device=device)
            feats_cpu[s:e] = td["language_features"].transpose(0, 1).detach().cpu().to(amp_dtype)
            mask_cpu[s:e] = td["language_mask"].detach().cpu()
    print(f"Cached {len(all_unique)} phrases in {time.perf_counter() - t0:.1f}s.", flush=True)

    p2i = {p: i for i, p in enumerate(all_unique)}
    ctrl_idx = torch.tensor([p2i[c] for c in ctrl_tokens], dtype=torch.long, device=device)
    t_vis_ref = feats_cpu[p2i["visual"], :3].float().to(device)  # (3, 256)

    # Free SAM 3 teacher before training student
    del sam3
    torch.cuda.empty_cache()

    train_indices = [p2i[p] for p in tail_phrases] * 3 + [p2i[p] for p in base_phrases]
    train_idx_t = torch.tensor(train_indices, dtype=torch.long)

    student = StandaloneCompactTextEncoder.from_openclip_svd(
        cache_dir=cache_dir, rank=192, layer_indices=tuple(range(12)), num_loops=1
    ).to(device).train()

    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    steps_per_ep = (len(train_idx_t) + args.batch_size - 1) // args.batch_size
    total_steps = args.epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(warmup_steps=max(50, total_steps // 20), total_steps=total_steps))

    print(f"Training v2 12L SVD-192 text tower ({len(train_idx_t)} samples/epoch, {args.epochs} epochs)...", flush=True)
    for ep in range(1, args.epochs + 1):
        perm = train_idx_t[torch.randperm(len(train_idx_t))]
        ep_loss = 0.0
        n_b = 0
        for s in range(0, len(perm), args.batch_size):
            idx = perm[s : s + args.batch_size]
            tok_b = tok_all[idx].to(device)
            tf_b = feats_cpu[idx].transpose(0, 1).to(device)
            tm_b = mask_cpu[idx].to(device)

            with torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
                sf_b, _ = student.forward_tokens(tok_b)
                loss_main = compute_norm_preserving_text_loss(sf_b, tf_b, tm_b, tok_b, nce_weight=0.15)

                # Explicit control-token alignment (`"visual"`, `""`) directly in text KD — zero special runtime buffer needed!
                tok_c = tok_all[ctrl_idx.cpu()].to(device)
                tf_c = feats_cpu[ctrl_idx.cpu()].transpose(0, 1).to(device)
                tm_c = mask_cpu[ctrl_idx.cpu()].to(device)
                sf_c, _ = student.forward_tokens(tok_c)
                loss_ctrl = compute_norm_preserving_text_loss(sf_c, tf_c, tm_c, tok_c, nce_weight=0.0)
                loss = loss_main + 0.5 * loss_ctrl

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ep_loss += float(loss.item())
            n_b += 1

        with torch.inference_mode():
            tok_v = tok_all[p2i["visual"] : p2i["visual"] + 1].to(device)
            sv, _ = student.forward_tokens(tok_v)
            cos_vis = F.cosine_similarity(sv[:3, 0].float(), t_vis_ref, dim=-1).tolist()
        print(f"Epoch {ep}/{args.epochs} | loss={ep_loss / max(1, n_b):.4f} | 'visual' token cos={[round(x, 4) for x in cos_vis]}", flush=True)

    out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(student.state_dict(), out_p)
    print(f"Saved v2 text checkpoint to {out_p}")


if __name__ == "__main__":
    main()
