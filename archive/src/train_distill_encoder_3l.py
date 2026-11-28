"""Target #2B: Open-Vocabulary-Safe Feature-Level 6L -> 3L Cross-Modal Encoder Distillation!
Replaces SAM 3's 6-layer cross-modal transformer encoder (9.5M) with a 3-layer student encoder (4.75M,
initialized from layers [0, 2, 5]) while keeping SAM 3's 4-layer DETR decoder, dot-product scorer,
mask head, and 353.7M text encoder 100% FROZEN.

Trained purely via dense (5184, 256) teacher cross-modal memory feature matching (MSE + cosine) over
~1,000+ diverse open-vocabulary visual phrases (strictly disjoint from the 20 held-out unseen test
phrases) on cached 50K fpn[2] feature maps -> zero binary COCO label overfitting!
Immediately evaluates the resulting 3E/4D accelerated grounding head on 500 COCO Val + 600 Unseen Prompts
and benchmarks eager BF16 + CUDA Graph latency on L40S.
"""
from __future__ import annotations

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


def build_diverse_open_vocab_phrases(coco_cats: list[str]) -> list[str]:
    """Build ~1,100 diverse visual phrases strictly disjoint from UNSEEN_EVAL_PHRASES."""
    banned = set(p.lower() for p in UNSEEN_EVAL_PHRASES)
    banned_sub = {"baseball helmet", "double decker", "wearing glasses", "wooden furniture",
                  "front wheel", "white shirt", "green grass", "traffic sign", "brick wall",
                  "animal head", "metallic pole", "blue sky", "building facade", "tree branch",
                  "car headlight", "footwear", "baseball cap", "wooden bench", "eyeglasses", "striped animal"}

    nouns = [
        "man", "woman", "child", "boy", "girl", "player", "rider", "crowd", "face", "hand", "arm", "leg",
        "jacket", "coat", "sweater", "dress", "pants", "jeans", "shorts", "hat", "scarf", "gloves", "bag",
        "helmet", "uniform", "jersey", "suit", "tie", "apron", "vest", "hoodie", "skirt", "socks",
        "sedan", "pickup truck", "van", "taxi", "ambulance", "firetruck", "scooter", "minivan", "trailer",
        "wheel", "tire", "windshield", "bumper", "mirror", "license plate", "door", "window", "roof", "hood",
        "wing", "propeller", "sail", "oar", "handlebar", "pedal", "seat", "saddle", "tracks", "bridge",
        "road", "sidewalk", "crosswalk", "curb", "fence", "gate", "railing", "stairs", "balcony", "chimney",
        "tower", "pillar", "column", "arch", "awning", "curtain", "blinds", "rug", "carpet", "pillow",
        "blanket", "mattress", "bookshelf", "cabinet", "drawer", "countertop", "desk", "stool", "armchair",
        "lamp", "chandelier", "fan", "mirror", "painting", "poster", "frame", "calendar", "whiteboard",
        "plate", "platter", "mug", "glass", "pitcher", "teapot", "pan", "pot", "kettle", "cutting board",
        "bread", "cheese", "salad", "pasta", "rice", "soup", "steak", "burger", "fries", "cookie", "fruit",
        "vegetable", "tomato", "onion", "lettuce", "lemon", "strawberry", "grape", "melon", "coffee", "juice",
        "flower", "leaf", "bush", "hedge", "trunk", "bark", "rock", "boulder", "sand", "snow", "water",
        "ocean", "river", "lake", "pond", "cloud", "mountain", "hill", "cliff", "beach", "forest", "field",
        "puppy", "kitten", "horse", "pony", "calf", "lamb", "goat", "pig", "duck", "goose", "eagle", "owl",
        "seagull", "pigeon", "parrot", "fish", "whale", "dolphin", "turtle", "frog", "butterfly", "insect",
        "tail", "ear", "horn", "beak", "feather", "paw", "hoof", "mane", "fur", "snout", "whiskers",
        "camera", "tripod", "microphone", "speaker", "headphones", "guitar", "piano", "drum", "violin",
        "basket", "box", "crate", "barrel", "bucket", "trash can", "mailbox", "hydrant", "lamp post", "wire",
        "banner", "flag", "billboard", "menu", "newspaper", "magazine", "notebook", "pen", "pencil", "marker",
        "ball", "net", "goal", "hoop", "racket", "club", "stick", "glove", "pad", "mat", "cone", "rope",
        "towel", "soap", "faucet", "shower", "mirror", "bathtub", "counter", "shelf", "rack", "hanger",
    ]
    adjs = [
        "red", "blue", "yellow", "black", "orange", "brown", "gray", "pink", "purple", "silver", "golden",
        "dark", "bright", "large", "small", "tall", "long", "round", "square", "flat", "curved", "open",
        "closed", "empty", "full", "old", "modern", "plastic", "glass", "ceramic", "leather", "fabric",
        "stone", "concrete", "steel", "iron", "paper", "cardboard", "woven", "painted", "shiny", "wet",
        "hanging", "standing", "sitting", "parked", "flying", "running", "smiling", "holding", "blurry",
    ]
    phrases = list(dict.fromkeys(coco_cats + nouns))
    rng = random.Random(1234)
    pairs = [(a, n) for a in adjs for n in nouns[:70]]
    rng.shuffle(pairs)
    for a, n in pairs:
        p = f"{a} {n}"
        pl = p.lower()
        if pl in banned or any(b in pl for b in banned_sub):
            continue
        phrases.append(p)
        if len(phrases) >= 1100:
            break
    # Final safety filter
    clean = [p for p in phrases if p.lower() not in banned and not any(b in p.lower() for b in banned_sub)]
    return clean


def main() -> None:
    data_dir = Path("/home/harshila/orcd/pool/tinyml_sam3")
    repos_dir = "/home/harshila/tinyml_sam3/repos"
    out_dir = data_dir / "checkpoints" / "distill_enc3l"
    out_dir.mkdir(parents=True, exist_ok=True)
    ensure_repo_paths(repos_dir)
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    device = "cuda"
    print("=== Target #2B: Open-Vocab-Safe Feature-Level 6L -> 3L Cross-Modal Encoder Distillation ===")
    sam3 = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False, device=device, eval_mode=True,
        enable_segmentation=True, enable_inst_interactivity=False,
    ).eval()
    for p in sam3.parameters():
        p.requires_grad_(False)
    proc = Sam3Processor(sam3, device=device, confidence_threshold=0.5)

    # Create 3-layer student encoder initialized from SAM 3's layers [0, 2, 5]
    teacher_encoder = sam3.transformer.encoder
    student_encoder = copy.deepcopy(teacher_encoder)
    student_encoder.layers = nn.ModuleList([
        copy.deepcopy(teacher_encoder.layers[0]),
        copy.deepcopy(teacher_encoder.layers[2]),
        copy.deepcopy(teacher_encoder.layers[5]),
    ])
    student_encoder.num_layers = 3
    student_encoder.to(device).train()
    for p in student_encoder.parameters():
        p.requires_grad_(True)
    n_enc_params = sum(p.numel() for p in student_encoder.parameters()) / 1e6
    print(f"Student 3-layer encoder trainable params: {n_enc_params:.2f}M (50% of 6-layer teacher)")

    # Build ~1,100 diverse open-vocab phrases and pre-encode text embeddings once!
    coco_val = json.loads((data_dir / "datasets" / "annotations" / "instances_val2017.json").read_text())
    c2n = {c["id"]: c["name"] for c in coco_val["categories"]}
    all_cats = sorted(c2n.values())
    phrases = build_diverse_open_vocab_phrases(all_cats)
    print(f"Pre-encoding {len(phrases)} diverse open-vocab training phrases (disjoint from 20 unseen eval phrases)...")
    t0_txt = time.perf_counter()
    txt_bank: list[tuple[torch.Tensor, torch.Tensor]] = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for p in phrases:
            t_out = sam3.backbone.forward_text([p], device=device)
            # Keep on GPU (tiny: ~1100 * 32 * 256 * 2 bytes ~= 18 MB total!)
            txt_bank.append((t_out["language_features"].detach().clone(), t_out["language_mask"].detach().clone()))
    print(f"Pre-encoded {len(txt_bank)} phrases in {time.perf_counter() - t0_txt:.1f}s")

    # Precompute constant 72x72 positional encoding + dummy geometry prompt for B=4
    B = 4
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        dummy_fpn2 = torch.zeros(B, 256, 72, 72, device=device)
        pos2_b = sam3.backbone.vision_backbone.position_encoding(dummy_fpn2).to(torch.bfloat16)
        src_pos_b = [pos2_b.flatten(2).permute(2, 0, 1).contiguous()]
        feat_sizes_b = [(72, 72)]
        # Extract dummy geometry prompt for B=1 once and tile to B
        dummy_p = sam3._get_dummy_prompt()
        fpn_one = [torch.zeros(1, 256, 288, 288, device=device, dtype=torch.bfloat16),
                   torch.zeros(1, 256, 144, 144, device=device, dtype=torch.bfloat16),
                   torch.zeros(1, 256, 72, 72, device=device, dtype=torch.bfloat16)]
        pos_one = [sam3.backbone.vision_backbone.position_encoding(f).to(torch.bfloat16) for f in fpn_one]
        g_feats_1, g_masks_1 = sam3.geometry_encoder(
            geo_prompt=dummy_p,
            img_feats=[fpn_one[-1].flatten(2).permute(2, 0, 1)],
            img_sizes=[(72, 72)],
            img_pos_embeds=[pos_one[-1].flatten(2).permute(2, 0, 1)],
        )
        geo_feats_b = g_feats_1.expand(-1, B, -1).contiguous()
        geo_masks_b = g_masks_1.expand(B, -1).contiguous()

    # Train over 24 cached chunks (24,000 images) x 2 epochs = 12,000 steps (48,000 dense memory alignments!)
    grd_cache = data_dir / "cache_grd_fpn2"
    train_chunks = list(range(24))
    val_chunk = 49
    val_feats = torch.load(grd_cache / f"grd_fpn2_chunk_{val_chunk:03d}.pt", map_location="cpu", weights_only=True)[:128]

    epochs = 2
    total_steps = epochs * len(train_chunks) * (1000 // B)
    optimizer = torch.optim.AdamW(student_encoder.parameters(), lr=2.5e-4, weight_decay=1e-2)
    warmup = 300

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def eval_mem_val() -> tuple[float, float]:
        student_encoder.eval()
        tot_mse, tot_cos, n_b = 0.0, 0.0, 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, len(val_feats), B):
                f2 = val_feats[s : s + B].to(device, dtype=torch.bfloat16)
                src = [f2.flatten(2).permute(2, 0, 1).contiguous()]
                t_feats_l, t_masks_l = [], []
                for bi in range(B):
                    tf, tm = txt_bank[(s + bi) % len(txt_bank)]
                    t_feats_l.append(tf)
                    t_masks_l.append(tm)
                pr = torch.cat([torch.cat(t_feats_l, dim=1), geo_feats_b], dim=0)
                pm = torch.cat([torch.cat(t_masks_l, dim=0), geo_masks_b], dim=1)
                ppos = torch.zeros_like(pr)
                t_out = teacher_encoder(src=src.copy(), src_key_padding_mask=None, src_pos=src_pos_b.copy(), prompt=pr, prompt_pos=ppos, prompt_key_padding_mask=pm, feat_sizes=feat_sizes_b)
                s_out = student_encoder(src=src.copy(), src_key_padding_mask=None, src_pos=src_pos_b.copy(), prompt=pr, prompt_pos=ppos, prompt_key_padding_mask=pm, feat_sizes=feat_sizes_b)
                tm_v, sm_v = t_out["memory"].float(), s_out["memory"].float()
                tot_mse += float(F.mse_loss(sm_v, tm_v).item())
                tot_cos += float(F.cosine_similarity(sm_v, tm_v, dim=-1).mean().item())
                n_b += 1
        student_encoder.train()
        return tot_mse / max(1, n_b), tot_cos / max(1, n_b)

    init_mse, init_cos = eval_mem_val()
    print(f"[Init 3L Encoder Val] mem_mse={init_mse:.4f}, mem_cos={init_cos:.4f}")

    g_step = 0
    best_mse = 999.0
    rng = random.Random(77)
    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        c_ord = train_chunks.copy()
        rng.shuffle(c_ord)
        ep_loss, ep_n = 0.0, 0
        for cid in c_ord:
            feats = torch.load(grd_cache / f"grd_fpn2_chunk_{cid:03d}.pt", map_location="cpu", weights_only=True)
            perm = torch.randperm(len(feats))
            for s in range(0, len(feats) - B + 1, B):
                idx = perm[s : s + B]
                f2 = feats[idx].to(device, dtype=torch.bfloat16)
                # Add tiny feature jitter on 35% of batches so 3L encoder is also robust to student vision noise!
                if rng.random() < 0.35:
                    f2 = f2 + 0.12 * torch.randn_like(f2)
                src = [f2.flatten(2).permute(2, 0, 1).contiguous()]
                t_feats_l, t_masks_l = [], []
                for _ in range(B):
                    tf, tm = txt_bank[rng.randrange(len(txt_bank))]
                    t_feats_l.append(tf)
                    t_masks_l.append(tm)
                pr = torch.cat([torch.cat(t_feats_l, dim=1), geo_feats_b], dim=0)
                pm = torch.cat([torch.cat(t_masks_l, dim=0), geo_masks_b], dim=1)
                ppos = torch.zeros_like(pr)

                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    t_out = teacher_encoder(src=src.copy(), src_key_padding_mask=None, src_pos=src_pos_b.copy(), prompt=pr, prompt_pos=ppos, prompt_key_padding_mask=pm, feat_sizes=feat_sizes_b)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    s_out = student_encoder(src=src.copy(), src_key_padding_mask=None, src_pos=src_pos_b.copy(), prompt=pr, prompt_pos=ppos, prompt_key_padding_mask=pm, feat_sizes=feat_sizes_b)
                sm_v, tm_v = s_out["memory"].float(), t_out["memory"].float()
                loss = F.mse_loss(sm_v, tm_v) + 0.5 * (1.0 - F.cosine_similarity(sm_v, tm_v, dim=-1).mean())
                if "memory_text" in s_out and "memory_text" in t_out and s_out["memory_text"] is not None:
                    loss = loss + 0.25 * F.mse_loss(s_out["memory_text"].float(), t_out["memory_text"].float())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student_encoder.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                ep_loss += float(loss.item())
                ep_n += 1
                g_step += 1

        vmse, vcos = eval_mem_val()
        print(f"[Ep {ep}/{epochs}] train_loss={ep_loss/max(1,ep_n):.4f} | val_mem_mse={vmse:.4f}, val_mem_cos={vcos:.4f} ({time.perf_counter()-t_ep:.0f}s)")
        if vmse < best_mse:
            best_mse = vmse
            torch.save(student_encoder.state_dict(), out_dir / "enc3l_best.pt")

    student_encoder.load_state_dict(torch.load(out_dir / "enc3l_best.pt", map_location="cpu", weights_only=True))
    student_encoder.eval()
    for p in student_encoder.parameters():
        p.requires_grad_(False)

    # Full 500-image COCO Val + 600-prompt Strictly Unseen Open-Vocab evaluation + Latency!
    print("\n=== Evaluating Distilled 3E/4D Grounding Head on 500 COCO Val + 600 Unseen Prompts ===")
    base_l1 = data_dir / "checkpoints" / "dereg_kd_l1" / "dereg_kd_best.pt"
    stu_uni, _ = load_v2_frozen_head_student(
        data_dir / "checkpoints" / "unified_dualneck_l1" / "step2b_grounding" / "best_frozen_head.pt",
        base_l1, repos_dir, device,
    )
    stu_1024, _ = load_v2_frozen_head_student(
        data_dir / "checkpoints" / "text_v2_l1_1024_step2" / "best_frozen_head.pt",
        base_l1, repos_dir, device,
    )

    orig_enc = sam3.transformer.encoder
    orig_dec_layers = sam3.transformer.decoder.layers

    # Latency benchmark with distilled 3E / 4D (eager + CUDA Graph)
    sam3.transformer.encoder = student_encoder
    sam3.transformer.decoder.layers = orig_dec_layers[:4]
    sam3.transformer.decoder.num_layers = 4

    dx768 = torch.randn(1, 3, 768, 768, device=device)
    dx1024 = torch.randn(1, 3, 1024, 1024, device=device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        txt_p = sam3.backbone.forward_text(["person"], device=device)
        fpn_d = stu_uni.forward_grounding_fpn(dx768)
        pos_d = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn_d]
        bout_d = {"vision_features": fpn_d[-1], "vision_pos_enc": pos_d, "backbone_fpn": fpn_d, **txt_p}
        ms_v768 = time_fn(lambda: stu_uni.forward_grounding_fpn(dx768), warmup=10, iters=50)
        ms_v1024 = time_fn(lambda: stu_1024.forward_grounding_fpn(dx1024), warmup=10, iters=50)
        ms_h_3e4d = time_fn(lambda: sam3.forward_grounding(backbone_out=bout_d, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), warmup=10, iters=50)

    # CUDA Graph timing for 3E/4D
    cg_3e4d = {}
    for label, sm, dx in [("cg_uni768_3E4D", stu_uni, dx768), ("cg_v2_1024_3E4D", stu_1024, dx1024)]:
        try:
            static_x = dx.clone()
            dp = sam3._get_dummy_prompt()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(5):
                    fpn_ = sm.forward_grounding_fpn(static_x)
                    pos_ = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn_]
                    _ = sam3.forward_grounding(backbone_out={"vision_features": fpn_[-1], "vision_pos_enc": pos_, "backbone_fpn": fpn_, **txt_p}, find_input=proc.find_stage, geometric_prompt=dp, find_target=None)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                fpn_ = sm.forward_grounding_fpn(static_x)
                pos_ = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn_]
                _ = sam3.forward_grounding(backbone_out={"vision_features": fpn_[-1], "vision_pos_enc": pos_, "backbone_fpn": fpn_, **txt_p}, find_input=proc.find_stage, geometric_prompt=dp, find_target=None)
            ms_cg = time_fn(lambda: g.replay(), warmup=20, iters=100)
            cg_3e4d[label] = {"e2e_ms": round(ms_cg, 2), "fps": round(1000.0 / ms_cg, 1)}
        except Exception as e:
            cg_3e4d[label] = {"error": str(e)}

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
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        ctxt = {n: sam3.backbone.forward_text([n], device=device) for n in all_cats}
        utxt = {p: sam3.backbone.forward_text([p], device=device) for p in UNSEEN_EVAL_PHRASES}

    ths = [0.35, 0.28]
    models = [("uni768_3E4D", stu_uni, 768), ("v2_1024_3E4D", stu_1024, 1024)]
    c_stats = {(m, t): {"ious": [], "bious": [], "s": [], "m": [], "l": [], "h": 0, "fp": 0, "tp": 0, "tn": 0} for m, _, _ in models for t in ths}
    u_stats = {(m, t): {"ious": [], "h": 0, "fp": 0, "tn": 0} for m, _, _ in models for t in ths}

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
            bouts = {}
            for mn, sm, sz in models:
                fpn = sm.forward_grounding_fpn(preprocess_squash_512(rgb, sz).unsqueeze(0).to(device))
                pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
                bouts[mn] = {"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn}

            for c, gtu in unions.items():
                area = int(gtu.sum())
                sk = "s" if area < 32 * 32 else ("m" if area < 96 * 96 else "l")
                for mn, _, _ in models:
                    out = sam3.forward_grounding(backbone_out={**bouts[mn], **ctxt[c]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                    for t in ths:
                        mm, _, _ = postprocess_grounding_out(out, h, w, thresh=t)
                        st = c_stats[(mn, t)]
                        st["tp"] += 1
                        if mm.numel() > 0:
                            st["h"] += 1
                            u = mm.any(0).squeeze(0).cpu().numpy().astype(bool)
                            iou, biou = float(compute_iou(u, gtu)), float(compute_boundary_iou(u, gtu))
                        else:
                            iou, biou = 0.0, 0.0
                        st["ious"].append(iou); st["bious"].append(biou); st[sk].append(iou)

            for c in negs:
                for mn, _, _ in models:
                    out = sam3.forward_grounding(backbone_out={**bouts[mn], **ctxt[c]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                    for t in ths:
                        mm, _, _ = postprocess_grounding_out(out, h, w, thresh=t)
                        st = c_stats[(mn, t)]
                        st["tn"] += 1
                        if mm.numel() > 0:
                            st["fp"] += 1

            if idx < 150:
                # Reference teacher uses FULL 6E/6D head!
                sam3.transformer.encoder = orig_enc
                sam3.transformer.decoder.layers = orig_dec_layers
                sam3.transformer.decoder.num_layers = 6
                stt = proc.set_image(Image.fromarray(rgb))
                phs = rng_e.sample(UNSEEN_EVAL_PHRASES, k=4)
                t_masks = {}
                for ph in phs:
                    stt["backbone_out"].update(utxt[ph])
                    mt, _, _ = postprocess_grounding_out(sam3.forward_grounding(backbone_out=stt["backbone_out"], find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None), h, w, thresh=0.5)
                    t_masks[ph] = mt
                # Restore 3E/4D student head
                sam3.transformer.encoder = student_encoder
                sam3.transformer.decoder.layers = orig_dec_layers[:4]
                sam3.transformer.decoder.num_layers = 4
                for ph in phs:
                    mt = t_masks[ph]
                    for mn, _, _ in models:
                        os_ = sam3.forward_grounding(backbone_out={**bouts[mn], **utxt[ph]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                        for t in ths:
                            ms, _, _ = postprocess_grounding_out(os_, h, w, thresh=t)
                            us = u_stats[(mn, t)]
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

    final_res: dict[str, Any] = {
        "best_val_mem_mse": round(best_mse, 4),
        "num_train_phrases": len(phrases),
        "latency": {
            "vis_768_ms": round(ms_v768, 2),
            "vis_1024_ms": round(ms_v1024, 2),
            "head_3E4D_ms": round(ms_h_3e4d, 2),
            "e2e_768_3E4D_ms": round(ms_v768 + ms_h_3e4d, 2),
            "e2e_1024_3E4D_ms": round(ms_v1024 + ms_h_3e4d, 2),
            "cuda_graphs": cg_3e4d,
        },
        "eval_500": {},
    }
    for mn, _, _ in models:
        final_res["eval_500"][mn] = {}
        for t in ths:
            d = c_stats[(mn, t)]
            p = d["h"] / max(1, d["h"] + d["fp"])
            r = d["h"] / max(1, d["tp"])
            f1 = 100.0 * 2 * p * r / max(1e-8, p + r)
            u = u_stats[(mn, t)]
            row = {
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
            final_res["eval_500"][mn][f"t{t:.2f}"] = row
            print(f"  [{mn} thresh={t:.2f}] {row}")

    out_p = data_dir / "results" / "eval_enc3l_dec4l_500.json"
    out_p.write_text(json.dumps(final_res, indent=2))
    print("Saved 3E/4D results to", out_p)


if __name__ == "__main__":
    main()
