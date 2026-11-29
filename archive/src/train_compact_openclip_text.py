"""Compact SVD-Factored OpenCLIP Text Encoder for Unified v2:
Factorizes OpenCLIP ViT-B-32's 25.3M token embedding table (49,408 x 512) with frozen rank-192 SVD
(9.49M frozen anchor + 0.10M trainable rank projection) and prunes 12L -> 6L / 4L transformer blocks,
reducing text encoder parameters from 63.67M -> ~29.0M (6L) or ~22.7M (4L) while preserving CLIP's
open-vocabulary compositional priors.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn as nn

from models_wrapper import ensure_repo_paths
from train_distill_text_encoder import (
    UNSEEN_EVAL_PHRASES,
    build_leak_free_phrase_corpus,
    teacher_forward_tokens,
    train_one_student,
)


class CompactOpenCLIPTextEncoder(nn.Module):
    """OpenCLIP ViT-B-32 with frozen SVD token embedding + selected layers + residual MLP adapter."""

    def __init__(
        self,
        cache_dir: str,
        rank: int = 192,
        layer_indices: tuple[int, ...] | list[int] = (0, 2, 4, 6, 9, 11),
    ):
        super().__init__()
        import open_clip

        clip_m, _, _ = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k", cache_dir=cache_dir
        )
        del clip_m.visual

        w_emb = clip_m.token_embedding.weight.detach().float().cpu()  # (49408, 512)
        u_mat, s_vals, vh_mat = torch.linalg.svd(w_emb, full_matrices=False)
        u_r = u_mat[:, :rank].contiguous()
        sv_r = (s_vals[:rank].unsqueeze(1) * vh_mat[:rank, :]).contiguous()  # (rank, 512)

        self.emb_u = nn.Embedding(w_emb.shape[0], rank)
        self.emb_u.weight.data.copy_(u_r)
        self.emb_u.weight.requires_grad_(False)  # Frozen open-vocab spectral anchor

        self.emb_v = nn.Linear(rank, w_emb.shape[1], bias=False)
        self.emb_v.weight.data.copy_(sv_r.T)  # (out=512, in=rank)

        self.positional_embedding = nn.Parameter(clip_m.positional_embedding[:32].detach().clone())
        tr = copy.deepcopy(clip_m.transformer)
        tr.resblocks = nn.ModuleList([copy.deepcopy(clip_m.transformer.resblocks[i]) for i in layer_indices])
        tr.layers = len(layer_indices)
        self.transformer = tr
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
        attn_mask_pad = tok_ids == 0
        x = self.emb_v(self.emb_u(tok_ids)) + self.positional_embedding[:seq_len]
        cmask = self.attn_mask[:seq_len, :seq_len].to(x.dtype)
        x = self.transformer(x, attn_mask=cmask)
        x = self.ln_final(x)  # (B, 32, 512)
        h = self.skip_proj(x) + self.mlp_adapter(x)  # (B, 32, 256)
        return h.transpose(0, 1), attn_mask_pad


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3")
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--target_phrases", type=int, default=200000)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=256)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    cache_dir = "/home/harshila/orcd/pool/tinyml_sam3/checkpoints/openclip_cache"
    os.environ["HF_HOME"] = cache_dir

    data_dir = Path(args.data_dir)
    out_dir = data_dir / "checkpoints" / "unified_v2" / "text"
    out_dir.mkdir(parents=True, exist_ok=True)
    ensure_repo_paths(args.repos_dir)
    from sam3.model_builder import build_sam3_image_model

    device = "cuda"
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
    teacher_lb = sam3.backbone.language_backbone
    tokenizer = teacher_lb.tokenizer

    coco_val = json.loads((data_dir / "datasets" / "annotations" / "instances_val2017.json").read_text())
    all_cats = sorted({c["name"] for c in coco_val["categories"]})

    train_phrases, val_phrases = build_leak_free_phrase_corpus(
        data_dir / "datasets" / "annotations_trainval2017.zip",
        all_cats,
        target_train=args.target_phrases,
    )
    tok_train = tokenizer(train_phrases, context_length=32)
    tok_val = tokenizer(val_phrases, context_length=32)
    tok_unseen = tokenizer(UNSEEN_EVAL_PHRASES, context_length=32)

    specs = [
        ("OpenCLIP_SVD192_6L", lambda: CompactOpenCLIPTextEncoder(cache_dir, rank=192, layer_indices=(0, 2, 4, 6, 9, 11)), args.epochs, 3.0e-4),
        ("OpenCLIP_SVD192_4L", lambda: CompactOpenCLIPTextEncoder(cache_dir, rank=192, layer_indices=(0, 4, 8, 11)), args.epochs, 3.5e-4),
    ]

    students: dict[str, nn.Module] = {}
    meta: dict[str, Any] = {}
    for name, ctor, ep, lr in specs:
        stu = ctor()
        m = train_one_student(
            name, stu, teacher_lb, tok_train, tok_val, tok_unseen, out_dir,
            epochs=ep, batch_size=args.batch_size, lr=lr, freeze_tok_epochs=0,
        )
        students[name] = stu
        meta[name] = m

    lat_bench: dict[str, Any] = {}
    for tname, tmod in [("Teacher_354M", teacher_lb)] + list(students.items()):
        lat_bench[tname] = {"params_M": round(sum(p.numel() for p in tmod.parameters()) / 1e6, 2), "N": {}}
        for n in (1, 8, 16, 32):
            tb = tok_unseen[:n] if n <= len(tok_unseen) else tok_unseen.repeat((n + len(tok_unseen) - 1) // len(tok_unseen), 1)[:n]
            tb = tb.to(device)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(10):
                    teacher_forward_tokens(tmod, tb) if tname == "Teacher_354M" else tmod.forward_tokens(tb)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(60):
                    teacher_forward_tokens(tmod, tb) if tname == "Teacher_354M" else tmod.forward_tokens(tb)
                torch.cuda.synchronize()
            lat_bench[tname]["N"][str(n)] = round(1000.0 * (time.perf_counter() - t0) / 60.0, 3)

    out_json = data_dir / "results" / "compact_text_bench.json"
    out_json.write_text(json.dumps({"train_meta": meta, "latency_ms": lat_bench}, indent=2))
    print("Saved compact text benchmark to", out_json)


if __name__ == "__main__":
    main()
