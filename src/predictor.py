"""Self-Contained Standalone 106.2M Unified EfficientViT-SAM3 Model & Predictor (`UnifiedSAM3Predictor`).
Loads from ONE portable checkpoint (`unified_efficientvit_sam3_fp16.pt`) with ZERO dependency on `sam3.pt`
or pretrained OpenCLIP weight downloads, serving:
  - Single-pass multi-resolution vision encoding (`768^2` fast default or `1024^2` high-res mode)
  - Geometric interactive segmentation via SAM 3's native high-res `[288^2, 144^2, 72^2]` decoder:
    `predict_points(...)`, `predict_box(...)`
  - Open-vocabulary text grounding with bit-exact batched presence gating: `predict_text(...)`
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models_wrapper import ensure_repo_paths
from text_grounding_student import preprocess_squash_512
from unified_student import UnifiedSharedFPNNeck, UnifiedStudentModel, reset_leaked_cuda_autocast


class StandaloneCompactTextEncoder(nn.Module):
    """Rank-192 SVD + 6-layer OpenCLIP ViT-B-32 text tower + residual MLP adapter (29.04M params)."""

    def __init__(self, rank: int = 192, num_layers: int = 6):
        super().__init__()
        import open_clip

        clip_m = open_clip.create_model("ViT-B-32", pretrained=None)
        del clip_m.visual

        vocab_size = clip_m.token_embedding.weight.shape[0]
        width = clip_m.token_embedding.weight.shape[1]
        self.emb_u = nn.Embedding(vocab_size, rank)
        self.emb_u.weight.requires_grad_(False)
        self.emb_v = nn.Linear(rank, width, bias=False)

        self.positional_embedding = nn.Parameter(torch.zeros(32, width))
        tr = clip_m.transformer
        tr.resblocks = nn.ModuleList(list(tr.resblocks)[:num_layers])
        tr.layers = num_layers
        self.transformer = tr
        self.ln_final = clip_m.ln_final
        self.register_buffer("attn_mask", clip_m.attn_mask[:32, :32].detach().clone(), persistent=False)

        self.skip_proj = nn.Linear(width, 256)
        self.mlp_adapter = nn.Sequential(
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, 256),
        )

    def forward_tokens(self, tok_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = tok_ids.shape[1]
        attn_mask_pad = tok_ids == 0
        x = self.emb_v(self.emb_u(tok_ids)) + self.positional_embedding[:seq_len]
        cmask = self.attn_mask[:seq_len, :seq_len].to(x.dtype)
        x = self.transformer(x, attn_mask=cmask)
        x = self.ln_final(x)
        h = self.skip_proj(x) + self.mlp_adapter(x)
        return h.transpose(0, 1), attn_mask_pad


class _DummyVisionBackbone(nn.Module):
    def __init__(self, pos_enc: nn.Module):
        super().__init__()
        self.position_encoding = pos_enc


class _DummyVLBackbone(nn.Module):
    def __init__(self, pos_enc: nn.Module):
        super().__init__()
        self.vision_backbone = _DummyVisionBackbone(pos_enc)


def build_standalone_sam3_head(num_dec_layers: int = 4) -> nn.Module:
    """Construct SAM 3's 6E/4D (21.82M) or 6E/6D (24.51M) grounding head with ZERO weight downloads."""
    from sam3.model.sam3_image import Sam3Image
    from sam3.model_builder import (
        _create_dot_product_scoring,
        _create_geometry_encoder,
        _create_position_encoding,
        _create_sam3_transformer,
        _create_segmentation_head,
    )

    pos_enc = _create_position_encoding()
    backbone = _DummyVLBackbone(pos_enc)
    transformer = _create_sam3_transformer(has_presence_token=True)
    if num_dec_layers < len(transformer.decoder.layers):
        transformer.decoder.layers = nn.ModuleList(list(transformer.decoder.layers)[:num_dec_layers])
        transformer.decoder.num_layers = num_dec_layers
    seg_head = _create_segmentation_head(compile_mode=None)
    geo_enc = _create_geometry_encoder()
    dot_scorer = _create_dot_product_scoring()

    head = Sam3Image(
        backbone=backbone,
        transformer=transformer,
        input_geometry_encoder=geo_enc,
        segmentation_head=seg_head,
        num_feature_levels=1,
        o2m_mask_predict=True,
        dot_prod_scoring=dot_scorer,
        use_instance_query=False,
        multimask_output=True,
        inst_interactive_predictor=None,
    )
    return head


class StandaloneUnifiedSAM3(nn.Module):
    """Single self-contained 106.2M E2E EfficientViT-SAM3 model (no external teacher checkpoint)."""

    def __init__(
        self,
        evit_model: nn.Module,
        num_dec_layers: int = 4,
        text_rank: int = 192,
        text_layers: int = 6,
        repos_dir: str = "/home/harshila/tinyml_sam3/repos",
    ):
        super().__init__()
        self.vision_int = UnifiedStudentModel(evit_model, UnifiedSharedFPNNeck().float(), repos_dir=repos_dir)
        self.text_encoder = StandaloneCompactTextEncoder(rank=text_rank, num_layers=text_layers)
        self.grounding_head = build_standalone_sam3_head(num_dec_layers=num_dec_layers)


class UnifiedSAM3Predictor:
    """User-friendly single-pass interactive + open-vocabulary predictor."""

    def __init__(
        self,
        model: StandaloneUnifiedSAM3,
        tokenizer: Any,
        img_size: int = 768,
        device: str = "cuda",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.img_size = img_size
        self.device = device
        self.orig_hw: tuple[int, int] | None = None
        self.grounding_fpn: list[torch.Tensor] | None = None
        self.int_embed: tuple[torch.Tensor, list[torch.Tensor]] | None = None
        self._text_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    @classmethod
    def from_pretrained(
        cls,
        ckpt_path: str | Path,
        repos_dir: str | Path = "/home/harshila/tinyml_sam3/repos",
        device: str = "cuda",
        img_size: int | None = None,
    ) -> "UnifiedSAM3Predictor":
        ensure_repo_paths(repos_dir)
        import pkg_resources
        from efficientvit.sam_model_zoo import create_efficientvit_sam_model
        from sam3.model.tokenizer_ve import SimpleTokenizer

        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        evit_sam = create_efficientvit_sam_model("efficientvit-sam-l1", pretrained=False)
        model = StandaloneUnifiedSAM3(
            evit_sam,
            num_dec_layers=int(ck.get("num_dec_layers", 4)),
            text_rank=int(ck.get("text_rank", 192)),
            text_layers=int(ck.get("text_layers", 6)),
            repos_dir=str(repos_dir),
        )
        reset_leaked_cuda_autocast()
        model.load_state_dict(ck["state_dict"], strict=True)
        model = model.to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)

        bpe_path = pkg_resources.resource_filename("sam3", "assets/bpe_simple_vocab_16e6.txt.gz")
        tokenizer = SimpleTokenizer(bpe_path=bpe_path)
        use_sz = int(img_size if img_size is not None else ck.get("img_size", 768))
        return cls(model=model, tokenizer=tokenizer, img_size=use_sz, device=device)

    @torch.inference_mode()
    def set_image(self, image_rgb: np.ndarray, compute_grounding: bool = True, img_size: int | None = None) -> None:
        sz = int(img_size if img_size is not None else self.img_size)
        self.orig_hw = image_rgb.shape[:2]
        x = preprocess_squash_512(image_rgb, size=sz).unsqueeze(0).to(self.device)
        dtype_ctx = torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False) if self.device.startswith("cuda") else torch.autocast("cpu", enabled=False)
        if compute_grounding:
            with dtype_ctx:
                fpn, int_e = self.model.vision_int.encode_image(x)
            self.grounding_fpn = [f.to(torch.bfloat16) for f in fpn] if self.device.startswith("cuda") else fpn
            self.int_embed = int_e
        else:
            with dtype_ctx:
                self.int_embed = self.model.vision_int.forward_interactive_embed(x)
            self.grounding_fpn = None

    @torch.inference_mode()
    def predict_box(self, box_xyxy: np.ndarray, multimask_output: bool = True) -> tuple[np.ndarray, float]:
        assert self.int_embed is not None and self.orig_hw is not None
        boxes_t = torch.from_numpy(np.asarray(box_xyxy, dtype=np.float32))[None, :].to(self.device)
        dtype_ctx = torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False) if self.device.startswith("cuda") else torch.autocast("cpu", enabled=False)
        with dtype_ctx:
            low_res, iou_preds = self.model.vision_int.forward_prompts_squash(
                self.int_embed,
                self.orig_hw,
                boxes=boxes_t,
                multimask_output=multimask_output,
                out_mask_size=None,
            )
        best_idx = int(torch.argmax(iou_preds[0]).item())
        full_mask = (
            F.interpolate(low_res[:, best_idx : best_idx + 1].float(), size=self.orig_hw, mode="bilinear", align_corners=False)[0, 0]
            .gt(0.0)
            .cpu()
            .numpy()
        )
        return full_mask, float(iou_preds[0, best_idx].item())

    @torch.inference_mode()
    def predict_points(
        self,
        point_coords: np.ndarray,
        point_labels: np.ndarray,
        multimask_output: bool = True,
    ) -> tuple[np.ndarray, float]:
        assert self.int_embed is not None and self.orig_hw is not None
        c_t = torch.from_numpy(np.asarray(point_coords, dtype=np.float32))[None, :, :].to(self.device)
        l_t = torch.from_numpy(np.asarray(point_labels, dtype=np.int32))[None, :].to(self.device)
        dtype_ctx = torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False) if self.device.startswith("cuda") else torch.autocast("cpu", enabled=False)
        with dtype_ctx:
            low_res, iou_preds = self.model.vision_int.forward_prompts_squash(
                self.int_embed,
                self.orig_hw,
                point_coords=c_t,
                point_labels=l_t,
                multimask_output=multimask_output,
                out_mask_size=None,
            )
        best_idx = int(torch.argmax(iou_preds[0]).item())
        full_mask = (
            F.interpolate(low_res[:, best_idx : best_idx + 1].float(), size=self.orig_hw, mode="bilinear", align_corners=False)[0, 0]
            .gt(0.0)
            .cpu()
            .numpy()
        )
        return full_mask, float(iou_preds[0, best_idx].item())

    @torch.inference_mode()
    def encode_prompts(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        uncached = [p for p in prompts if p not in self._text_cache]
        if uncached:
            tok = self.tokenizer(uncached, context_length=32).to(self.device)
            dtype_ctx = torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False) if self.device.startswith("cuda") else torch.autocast("cpu", enabled=False)
            with dtype_ctx:
                feats, pmask = self.model.text_encoder.forward_tokens(tok)
            for idx, p in enumerate(uncached):
                self._text_cache[p] = (feats[:, idx : idx + 1], pmask[idx : idx + 1])
        lf = torch.cat([self._text_cache[p][0] for p in prompts], dim=1)
        lm = torch.cat([self._text_cache[p][1] for p in prompts], dim=0)
        return lf, lm

    @torch.inference_mode()
    def predict_text(
        self,
        prompts: str | list[str],
        threshold: float = 0.35,
        use_presence_gating: bool = True,
    ) -> list[dict[str, Any]]:
        from sam3.model.data_misc import FindStage

        assert self.grounding_fpn is not None and self.orig_hw is not None, "Call set_image(..., compute_grounding=True) first."
        plist = [prompts] if isinstance(prompts, str) else list(prompts)
        h, w = self.orig_hw
        gh = self.model.grounding_head
        n = len(plist)
        lf, lm = self.encode_prompts(plist)

        dtype_ctx = torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False) if self.device.startswith("cuda") else torch.autocast("cpu", enabled=False)
        with dtype_ctx:
            pos = [gh.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in self.grounding_fpn]
            bb_in = {
                "vision_features": self.grounding_fpn[-1],
                "vision_pos_enc": pos,
                "backbone_fpn": self.grounding_fpn,
                "language_features": lf,
                "language_mask": lm,
            }
            find_in = FindStage(
                img_ids=torch.zeros(n, dtype=torch.long, device=self.device),
                text_ids=torch.arange(n, dtype=torch.long, device=self.device),
                input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
                input_points=None, input_points_mask=None,
            )
            geo = gh._get_dummy_prompt(num_prompts=n)
            if use_presence_gating:
                prompt, prompt_mask, bb_in = gh._encode_prompt(bb_in, find_in, geo)
                bb_in, enc_out, _ = gh._run_encoder(bb_in, find_in, prompt, prompt_mask)
                out: dict[str, Any] = {"encoder_hidden_states": enc_out["encoder_hidden_states"]}
                out, hs = gh._run_decoder(
                    memory=enc_out["encoder_hidden_states"],
                    pos_embed=enc_out["pos_embed"],
                    src_mask=enc_out["padding_mask"],
                    out=out,
                    prompt=prompt,
                    prompt_mask=prompt_mask,
                    encoder_out=enc_out,
                )
                pres = out["presence_logit_dec"].float().sigmoid()
                probs = (out["pred_logits"].float().sigmoid() * pres.unsqueeze(1)).squeeze(-1)
                present_idx = torch.nonzero((probs > threshold).any(dim=1), as_tuple=False).squeeze(-1)
                k = int(present_idx.numel())
                seg_masks_present = None
                if k > 0:
                    seg_out = gh.segmentation_head(
                        backbone_feats=bb_in["backbone_fpn"],
                        obj_queries=hs[-1:, present_idx],
                        image_ids=torch.zeros(k, dtype=torch.long, device=self.device),
                        encoder_hidden_states=enc_out["encoder_hidden_states"][:, present_idx],
                        prompt=enc_out.get("prompt_after_enc", prompt)[:, present_idx],
                        prompt_mask=prompt_mask[present_idx],
                    )
                    seg_masks_present = seg_out["pred_masks"]
            else:
                out = gh.forward_grounding(backbone_out=bb_in, find_input=find_in, geometric_prompt=geo, find_target=None)
                pres = out["presence_logit_dec"].float().sigmoid()
                probs = (out["pred_logits"].float().sigmoid() * pres.unsqueeze(1)).squeeze(-1)
                present_idx = torch.arange(n, dtype=torch.long, device=self.device)
                seg_masks_present = out["pred_masks"]

        idx_to_slot = {int(pi.item()): slot for slot, pi in enumerate(present_idx)} if present_idx.numel() > 0 else {}
        results: list[dict[str, Any]] = []
        for i, ptxt in enumerate(plist):
            keep = probs[i] > threshold
            if i not in idx_to_slot or not keep.any() or seg_masks_present is None:
                results.append({
                    "prompt": ptxt,
                    "present": False,
                    "presence_score": float(pres[i, 0].item()),
                    "masks": np.zeros((0, h, w), dtype=bool),
                    "union_mask": np.zeros((h, w), dtype=bool),
                    "scores": np.zeros((0,), dtype=np.float32),
                    "boxes": np.zeros((0, 4), dtype=np.float32),
                })
                continue
            slot = idx_to_slot[i]
            raw_m = seg_masks_present[slot, keep]
            masks = (
                F.interpolate(raw_m.unsqueeze(1).float(), size=(h, w), mode="bilinear", align_corners=False)
                .sigmoid()
                .gt(0.5)
                .squeeze(1)
                .cpu()
                .numpy()
            )
            union = masks.any(axis=0)
            boxes_xyxy = out["pred_boxes"][i, keep].float().cpu().numpy()
            results.append({
                "prompt": ptxt,
                "present": True,
                "presence_score": float(pres[i, 0].item()),
                "masks": masks,
                "union_mask": union,
                "scores": probs[i, keep].float().cpu().numpy(),
                "boxes": boxes_xyxy,
            })
        return results
