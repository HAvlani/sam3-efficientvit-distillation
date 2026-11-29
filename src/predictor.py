"""Self-Contained Unified EfficientViT-SAM3 (`UnifiedSAM3Predictor`, Single `768^2` Pass).
Unifies all four SAM 3 image prompt modalities from ONE shared `[288^2, 144^2, 72^2]` vision pass
around SAM 3's 100%-intact frozen grounding interface (`6E/6D` DETR + `segmentation_head` + `geometry_encoder`):
  1. Interactive points (`predict_points`, supporting stateful `mask_input` refinement)
  2. Interactive bounding boxes (`predict_box`, `predict_boxes_batch`)
  3. Zero-shot visual exemplars (`predict_exemplar`: 1 exemplar box -> all instances of that visual concept)
  4. Open-vocabulary text (`predict_text`, with optional bit-exact presence gating)
Zero `ScaleAdapterBlock`, zero `0.5/0.5` ensemble heuristics.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models_wrapper import ensure_repo_paths
from unified_student import (
    DEFAULT_REPOS_DIR,
    UnifiedSharedFPNNeck,
    UnifiedSquashPredictor,
    UnifiedStudentModel,
    reset_leaked_cuda_autocast,
)


class StandaloneCompactTextEncoder(nn.Module):
    """
    Rank-`r` SVD + `num_layers` OpenCLIP ViT-B-32 text tower (`num_loops=1` standard, `num_loops=2`
    weight-shared recursive `6L x 2` executing `2 * num_layers` sequential self-attention passes).
    """

    def __init__(self, rank: int = 192, num_layers: int = 6, num_loops: int = 1):
        super().__init__()
        import open_clip

        clip_m = open_clip.create_model("ViT-B-32", pretrained=None)
        del clip_m.visual

        vocab_size = clip_m.token_embedding.weight.shape[0]
        width = clip_m.token_embedding.weight.shape[1]
        self.rank = rank
        self.num_layers = num_layers
        self.num_loops = num_loops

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

        if num_loops > 1:
            self.loop_embed = nn.Parameter(torch.zeros(num_loops, 1, width))
        else:
            self.register_parameter("loop_embed", None)

        self.skip_proj = nn.Linear(width, 256)
        self.mlp_adapter = nn.Sequential(
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, 256),
        )
        nn.init.zeros_(self.mlp_adapter[-1].weight)
        nn.init.zeros_(self.mlp_adapter[-1].bias)

    @staticmethod
    def _fast_svd_factors(w_emb: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
        w64 = w_emb.detach().to(torch.float64).cpu()
        gram = w64.T @ w64
        evals, evecs = torch.linalg.eigh(gram)
        idx = torch.argsort(evals, descending=True)[:rank]
        v_r = evecs[:, idx]
        s_r = torch.sqrt(torch.clamp(evals[idx], min=1e-12))
        u_r = (w64 @ v_r) / s_r.unsqueeze(0)
        sv_t = (v_r * s_r.unsqueeze(0)).to(torch.float32).contiguous()
        return u_r.to(torch.float32).contiguous(), sv_t

    @classmethod
    def from_openclip_svd(
        cls,
        cache_dir: str,
        rank: int = 192,
        layer_indices: tuple[int, ...] | list[int] = (0, 2, 4, 6, 9, 11),
        num_loops: int = 1,
    ) -> "StandaloneCompactTextEncoder":
        """Construct and warm-initialize from OpenCLIP ViT-B-32 weights + exact rank-`r` SVD."""
        import open_clip

        inst = cls(rank=rank, num_layers=len(layer_indices), num_loops=num_loops)
        clip_m, _, _ = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k", cache_dir=cache_dir
        )
        del clip_m.visual

        u_r, sv_t = cls._fast_svd_factors(clip_m.token_embedding.weight, rank=rank)
        inst.emb_u.weight.data.copy_(u_r)
        inst.emb_u.weight.requires_grad_(False)
        inst.emb_v.weight.data.copy_(sv_t)

        inst.positional_embedding.data.copy_(clip_m.positional_embedding[:32].detach().clone())
        inst.transformer.resblocks = nn.ModuleList([copy.deepcopy(clip_m.transformer.resblocks[i]) for i in layer_indices])
        inst.transformer.layers = len(layer_indices)
        inst.ln_final.load_state_dict(clip_m.ln_final.state_dict())
        inst.attn_mask.copy_(clip_m.attn_mask[:32, :32].detach())
        return inst

    def forward_tokens(self, tok_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = tok_ids.shape[1]
        attn_mask_pad = tok_ids == 0
        x = self.emb_v(self.emb_u(tok_ids)) + self.positional_embedding[:seq_len]
        cmask = self.attn_mask[:seq_len, :seq_len].to(x.dtype)
        if self.num_loops == 1:
            x = self.transformer(x, attn_mask=cmask)
        else:
            for lp in range(self.num_loops):
                x = x + self.loop_embed[lp].to(x.dtype)
                for blk in self.transformer.resblocks:
                    x = blk(x, attn_mask=cmask)
        x = self.ln_final(x)
        h = self.skip_proj(x) + self.mlp_adapter(x)
        return h.transpose(0, 1), attn_mask_pad


CompactTextEncoder = StandaloneCompactTextEncoder


class _DummyVisionBackbone(nn.Module):
    def __init__(self, pos_enc: nn.Module):
        super().__init__()
        self.position_encoding = pos_enc


class _DummyVLBackbone(nn.Module):
    def __init__(self, pos_enc: nn.Module):
        super().__init__()
        self.vision_backbone = _DummyVisionBackbone(pos_enc)


def build_standalone_sam3_head(num_dec_layers: int = 6) -> nn.Module:
    """Construct SAM 3's intact `6E/6D` (`24.53M` text-active) + `8.22M` `geometry_encoder` (`32.75M` total)."""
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

    return Sam3Image(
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


class StandaloneUnifiedSAM3(nn.Module):
    """Single self-contained unified EfficientViT-SAM3 model (no external teacher checkpoint)."""

    def __init__(
        self,
        evit_model: nn.Module,
        num_dec_layers: int = 6,
        text_rank: int = 192,
        text_layers: int = 6,
        text_loops: int = 1,
        repos_dir: str = DEFAULT_REPOS_DIR,
    ):
        super().__init__()
        self.vision_int = UnifiedStudentModel(evit_model, UnifiedSharedFPNNeck().float(), repos_dir=repos_dir)
        self.text_encoder = StandaloneCompactTextEncoder(
            rank=text_rank, num_layers=text_layers, num_loops=text_loops
        )
        self.grounding_head = build_standalone_sam3_head(num_dec_layers=num_dec_layers)


class UnifiedSAM3Predictor:
    """Canonical single-pass (`768^2`) predictor across points, boxes, visual exemplars, and text."""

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
        self.amp_dtype = torch.bfloat16
        self._vis_pred = UnifiedSquashPredictor(model.vision_int, img_size=img_size, device=device)
        self._text_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    @property
    def orig_hw(self) -> tuple[int, int] | None:
        return self._vis_pred.orig_hw

    @property
    def grounding_fpn(self) -> list[torch.Tensor] | None:
        return self._vis_pred.grounding_fpn

    @property
    def int_embed(self) -> tuple[torch.Tensor, list[torch.Tensor]] | None:
        return self._vis_pred.int_embed

    @classmethod
    def from_pretrained(
        cls,
        ckpt_path: str | Path,
        repos_dir: str | Path = DEFAULT_REPOS_DIR,
        device: str = "cuda",
    ) -> "UnifiedSAM3Predictor":
        ensure_repo_paths(repos_dir)
        import pkg_resources
        from efficientvit.sam_model_zoo import create_efficientvit_sam_model
        from sam3.model.tokenizer_ve import SimpleTokenizer

        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        evit_sam = create_efficientvit_sam_model("efficientvit-sam-l1", pretrained=False)
        model = StandaloneUnifiedSAM3(
            evit_sam,
            num_dec_layers=int(ck.get("num_dec_layers", 6)),
            text_rank=int(ck.get("text_rank", 192)),
            text_layers=int(ck.get("text_layers", 6)),
            text_loops=int(ck.get("text_loops", 1)),
            repos_dir=str(repos_dir),
        )
        reset_leaked_cuda_autocast()
        model.load_state_dict(ck["state_dict"], strict=True)
        model = model.to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)

        bpe_path = pkg_resources.resource_filename("sam3", "assets/bpe_simple_vocab_16e6.txt.gz")
        tokenizer = SimpleTokenizer(bpe_path=bpe_path)
        return cls(model=model, tokenizer=tokenizer, img_size=768, device=device)

    def _ctx(self):
        if self.device.startswith("cuda"):
            return torch.autocast("cuda", dtype=self.amp_dtype, cache_enabled=False)
        return torch.autocast("cpu", enabled=False)

    @torch.inference_mode()
    def set_image(self, image_rgb: np.ndarray, compute_grounding: bool = True) -> None:
        with self._ctx():
            self._vis_pred.set_image(image_rgb, compute_grounding=compute_grounding)
        if compute_grounding and self._vis_pred.grounding_fpn is not None and self.device.startswith("cuda"):
            self._vis_pred.grounding_fpn = [f.to(torch.bfloat16) for f in self._vis_pred.grounding_fpn]

    @torch.inference_mode()
    def predict_box(
        self,
        box_xyxy: np.ndarray,
        multimask_output: bool = True,
        mask_input: np.ndarray | torch.Tensor | None = None,
        return_logits: bool = False,
    ):
        with self._ctx():
            return self._vis_pred.predict_box(
                box_xyxy, multimask_output=multimask_output, mask_input=mask_input, return_logits=return_logits
            )

    @torch.inference_mode()
    def predict_boxes_batch(
        self,
        boxes_xyxy: np.ndarray,
        multimask_output: bool = True,
        chunk_size: int = 32,
    ) -> tuple[np.ndarray, np.ndarray]:
        with self._ctx():
            return self._vis_pred.predict_boxes_batch(boxes_xyxy, multimask_output=multimask_output, chunk_size=chunk_size)

    @torch.inference_mode()
    def predict_points(
        self,
        point_coords: np.ndarray,
        point_labels: np.ndarray,
        multimask_output: bool = True,
        mask_input: np.ndarray | torch.Tensor | None = None,
        return_logits: bool = False,
    ):
        with self._ctx():
            return self._vis_pred.predict_points(
                point_coords,
                point_labels,
                multimask_output=multimask_output,
                mask_input=mask_input,
                return_logits=return_logits,
            )

    @torch.inference_mode()
    def encode_prompts(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        uncached = [p for p in prompts if p not in self._text_cache]
        if uncached:
            tok = self.tokenizer(uncached, context_length=32).to(self.device)
            with self._ctx():
                feats, pmask = self.model.text_encoder.forward_tokens(tok)
            for idx, p in enumerate(uncached):
                self._text_cache[p] = (feats[:, idx : idx + 1], pmask[idx : idx + 1])
        lf = torch.cat([self._text_cache[p][0] for p in prompts], dim=1)
        lm = torch.cat([self._text_cache[p][1] for p in prompts], dim=0)
        return lf, lm

    @torch.inference_mode()
    def predict_exemplar(
        self,
        boxes_xyxy: np.ndarray,
        box_labels: list[int | bool] | np.ndarray | None = None,
        threshold: float = 0.50,
        use_presence_gating: bool = True,
    ) -> dict[str, Any]:
        """
        Zero-shot visual-exemplar concept segmentation matching SAM 3's `Sam3Processor.add_geometric_prompt`:
        prompts `geometry_encoder` with one or more exemplar boxes (in pixel `xyxy` format) plus `"visual"`
        token placeholder to detect and segment ALL instances of that visual concept in the image.
        """
        res = self.predict_text(
            prompts=["visual"],
            threshold=threshold,
            boxes_xyxy=boxes_xyxy,
            box_labels=box_labels,
            use_presence_gating=use_presence_gating,
        )
        return res[0]

    @torch.inference_mode()
    def predict_text(
        self,
        prompts: str | list[str],
        threshold: float = 0.50,
        boxes_xyxy: np.ndarray | None = None,
        box_labels: list[int | bool] | np.ndarray | None = None,
        use_presence_gating: bool = True,
    ) -> list[dict[str, Any]]:
        """Open-vocabulary text and visual-exemplar concept segmentation via SAM 3's frozen `6E/6D` head."""
        from sam3.model.data_misc import FindStage

        assert self.grounding_fpn is not None and self.orig_hw is not None, (
            "Call set_image(..., compute_grounding=True) first."
        )
        plist = [prompts] if isinstance(prompts, str) else list(prompts)
        h, w = self.orig_hw
        gh = self.model.grounding_head
        n = len(plist)
        lf, lm = self.encode_prompts(plist)
        scale_xyxy = torch.tensor([float(w), float(h), float(w), float(h)], device=self.device, dtype=torch.float32)

        with self._ctx():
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
            if boxes_xyxy is not None:
                b_arr = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
                k_b = len(b_arr)
                if k_b > 0:
                    cx = (0.5 * (b_arr[:, 0] + b_arr[:, 2])) / float(w)
                    cy = (0.5 * (b_arr[:, 1] + b_arr[:, 3])) / float(h)
                    bw = np.maximum(1e-4, b_arr[:, 2] - b_arr[:, 0]) / float(w)
                    bh = np.maximum(1e-4, b_arr[:, 3] - b_arr[:, 1]) / float(h)
                    cxcywh = np.stack([cx, cy, bw, bh], axis=-1)
                    b_t = torch.from_numpy(cxcywh).to(device=self.device, dtype=torch.float32).unsqueeze(1).expand(k_b, n, 4)
                    if box_labels is None:
                        l_t = torch.ones((k_b, n), dtype=torch.bool, device=self.device)
                    else:
                        l_arr = np.asarray(box_labels, dtype=bool).reshape(k_b)
                        l_t = torch.from_numpy(l_arr).to(device=self.device).unsqueeze(1).expand(k_b, n)
                    geo.append_boxes(b_t, l_t)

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

                boxes_px = out["pred_boxes_xyxy"][i, keep].float().clamp(0.0, 1.0) * scale_xyxy
                slot = idx_to_slot[i]
                raw_m = seg_masks_present[slot, keep]
                masks = (
                    F.interpolate(raw_m.unsqueeze(1).float(), size=(h, w), mode="bilinear", align_corners=False)
                    .gt(0.0)
                    .squeeze(1)
                    .cpu()
                    .numpy()
                )
                results.append({
                    "prompt": ptxt,
                    "present": True,
                    "presence_score": float(pres[i, 0].item()),
                    "masks": masks,
                    "union_mask": masks.any(axis=0),
                    "scores": probs[i, keep].float().cpu().numpy(),
                    "boxes": boxes_px.cpu().numpy(),
                })
        return results
