"""Self-Contained Single-Decoder Unified EfficientViT-SAM3 (`UnifiedSAM3Predictor`, Single `768^2` Pass).
Unifies ALL FIVE SAM 3 prompt capabilities from ONE shared `[288^2, 144^2, 72^2]` vision pass
and ONE universal high-resolution `MaskDecoder` (`segmentation_head` deleted!):
  1. Interactive points (`predict_points`, supporting stateful `mask_input` refinement)
  2. Interactive bounding boxes (`predict_box`, `predict_boxes_batch`)
  3. Open-vocabulary text (`predict_text`: frozen `6E/6D` DETR box proposer -> shared `MaskDecoder`)
  4. Zero-shot 1-box visual exemplars (`predict_exemplar`: exact `1.5 KB` control-token register +
     `geometry_encoder` + `6E/6D` DETR -> shared `MaskDecoder`, zero runtime text-encoder call!)
  5. Emergent `1-Click Find-All` (`predict_click_find_all`: 1 click -> `MaskDecoder` resolves part/whole
     into seed mask & box -> `geometry_encoder` discovers & segments all sibling instances!)
Runs cleanly on NVIDIA `cuda`, Apple Silicon `mps`, and `cpu` with zero `sam3.pt` or OpenCLIP downloads.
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


class _DummyVisionBackbone(nn.Module):
    def __init__(self, pos_enc: nn.Module):
        super().__init__()
        self.position_encoding = pos_enc


class _DummyVLBackbone(nn.Module):
    def __init__(self, pos_enc: nn.Module):
        super().__init__()
        self.vision_backbone = _DummyVisionBackbone(pos_enc)


def _patch_sam3_device_portability() -> None:
    """Patch SAM 3's two hardcoded `cuda` / `pin_memory()` assumptions so `mps` and `cpu` run natively."""
    import torchvision
    from sam3.model.box_ops import box_cxcywh_to_xyxy
    from sam3.model.geometry_encoders import SequenceGeometryEncoder

    if getattr(SequenceGeometryEncoder, "_portable_patched", False):
        return

    def _portable_encode_boxes(self, boxes, boxes_mask, boxes_labels, img_feats):
        boxes_embed = None
        n_boxes, bs = boxes.shape[:2]
        if self.boxes_direct_project is not None:
            boxes_embed = self.boxes_direct_project(boxes)
        if self.boxes_pool_project is not None:
            h_f, w_f = img_feats.shape[-2:]
            boxes_xyxy = box_cxcywh_to_xyxy(boxes)
            scale = torch.tensor([w_f, h_f, w_f, h_f], dtype=boxes_xyxy.dtype, device=boxes_xyxy.device).view(1, 1, 4)
            boxes_xyxy = boxes_xyxy * scale
            # Run roi_align in float32 (CPU fallback if device lacks roi_align kernel)
            roi_dev = img_feats.device
            if roi_dev.type == "mps":
                sampled = torchvision.ops.roi_align(
                    img_feats.float().cpu(),
                    [b.cpu() for b in boxes_xyxy.float().transpose(0, 1).unbind(0)],
                    self.roi_size,
                ).to(device=roi_dev, dtype=img_feats.dtype)
            else:
                sampled = torchvision.ops.roi_align(
                    img_feats.float(),
                    list(boxes_xyxy.float().transpose(0, 1).unbind(0)),
                    self.roi_size,
                ).to(dtype=img_feats.dtype)
            proj = self.boxes_pool_project(sampled).view(bs, n_boxes, self.d_model).transpose(0, 1)
            boxes_embed = proj if boxes_embed is None else (boxes_embed + proj)
        if self.boxes_pos_enc_project is not None:
            cx, cy, w, h = boxes.unbind(-1)
            enc = self.pos_enc.encode_boxes(cx.flatten(), cy.flatten(), w.flatten(), h.flatten())
            enc = enc.view(boxes.shape[0], boxes.shape[1], enc.shape[-1])
            proj = self.boxes_pos_enc_project(enc)
            boxes_embed = proj if boxes_embed is None else (boxes_embed + proj)
        type_embed = self.label_embed(boxes_labels.long())
        return type_embed + boxes_embed, boxes_mask

    SequenceGeometryEncoder._encode_boxes = _portable_encode_boxes
    SequenceGeometryEncoder._portable_patched = True


def build_standalone_sam3_head(
    num_dec_layers: int = 6,
    include_segmentation_head: bool = False,
    prune_unused_mask_encoder: bool = True,
) -> nn.Module:
    """
    Construct SAM 3's frozen `6E/6D` DETR box/presence proposer (`22.22M`) + `geometry_encoder`
    (`6.54M` box/point RoI encoder with unused `mask_encoder` pruned, or `8.22M` unpruned).
    Constructed completely device-agnostically (`resolution=None` avoids CUDA-only init in `TransformerDecoder`).
    """
    _patch_sam3_device_portability()
    from sam3.model.decoder import TransformerDecoder, TransformerDecoderLayer
    from sam3.model.model_misc import MultiheadAttention, TransformerWrapper
    from sam3.model.sam3_image import Sam3Image
    from sam3.model_builder import (
        _create_dot_product_scoring,
        _create_geometry_encoder,
        _create_position_encoding,
        _create_segmentation_head,
        _create_transformer_encoder,
    )

    pos_enc = _create_position_encoding(precompute_resolution=None)
    backbone = _DummyVLBackbone(pos_enc)
    encoder = _create_transformer_encoder(use_fa3=False)
    dec_layer = TransformerDecoderLayer(
        activation="relu",
        d_model=256,
        dim_feedforward=2048,
        dropout=0.1,
        cross_attention=MultiheadAttention(num_heads=8, dropout=0.1, embed_dim=256, use_fa3=False),
        n_heads=8,
        use_text_cross_attention=True,
    )
    decoder = TransformerDecoder(
        layer=dec_layer,
        num_layers=num_dec_layers,
        num_queries=200,
        return_intermediate=True,
        box_refine=True,
        num_o2m_queries=0,
        dac=True,
        boxRPB="log",
        d_model=256,
        frozen=False,
        interaction_layer=None,
        dac_use_selfatt_ln=True,
        resolution=None,
        stride=None,
        use_act_checkpoint=False,
        presence_token=True,
    )
    transformer = TransformerWrapper(encoder=encoder, decoder=decoder, d_model=256)
    seg_head = _create_segmentation_head(compile_mode=None) if include_segmentation_head else None
    geo_enc = _create_geometry_encoder()
    if prune_unused_mask_encoder and getattr(geo_enc, "mask_encoder", None) is not None:
        geo_enc.mask_encoder = None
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
    """
    True Single-Decoder Unified EfficientViT-SAM3 (`106.50M` text-active / `113.04M` bundled 5-mode):
      - `vision_int`: `55.22M` (`38.04M` `EfficientViT-L1` + `11.22M` shared pyramid + `5.95M` interactive branch)
      - `grounding_head`: `22.22M` frozen `6E/6D` DETR box/presence proposer + `6.54M` box/RoI `geometry_encoder`
        (`segmentation_head`, `out_p0/out_p1`, and unused `mask_encoder` cleanly eliminated!)
      - `text_encoder`: `29.04M` 1-stage SVD-192 `6L` text tower (`47.96M` `12L` optional)
      - `visual_control_feat` / `visual_control_mask`: exact `1.5 KB` (`3 x 256`) SAM 3 `"visual"` mode-switch register
    """

    def __init__(
        self,
        evit_model: nn.Module,
        num_dec_layers: int = 6,
        text_rank: int = 192,
        text_layers: int = 6,
        text_loops: int = 1,
        single_decoder_only: bool = True,
        repos_dir: str = DEFAULT_REPOS_DIR,
    ):
        super().__init__()
        self.single_decoder_only = single_decoder_only
        self.vision_int = UnifiedStudentModel(
            evit_model,
            UnifiedSharedFPNNeck(single_decoder_only=single_decoder_only).float(),
            repos_dir=repos_dir,
        )
        self.text_encoder = StandaloneCompactTextEncoder(
            rank=text_rank, num_layers=text_layers, num_loops=text_loops
        )
        self.grounding_head = build_standalone_sam3_head(
            num_dec_layers=num_dec_layers,
            include_segmentation_head=(not single_decoder_only),
            prune_unused_mask_encoder=single_decoder_only,
        )
        # Exact 3-token `<SOT> visual <EOT>` mode-switch control register (`3 x 1 x 256` = 1.5 KB in BF16)
        self.register_buffer("visual_control_feat", torch.zeros(3, 1, 256, dtype=torch.float32))
        self.register_buffer("visual_control_mask", torch.zeros(1, 3, dtype=torch.bool))


class UnifiedSAM3Predictor:
    """Single-pass (`768^2`), single-decoder predictor across points, boxes, text, exemplars, and `1-Click Find-All`."""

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
        self.amp_dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self._vis_pred = UnifiedSquashPredictor(model.vision_int, img_size=img_size, device=device)
        self._vis_pred.amp_dtype = self.amp_dtype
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

    @staticmethod
    def default_device() -> str:
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    @classmethod
    def from_pretrained(
        cls,
        ckpt_path: str | Path,
        repos_dir: str | Path = DEFAULT_REPOS_DIR,
        device: str | None = None,
    ) -> "UnifiedSAM3Predictor":
        if device is None:
            device = cls.default_device()
        ensure_repo_paths(repos_dir)
        from efficientvit.sam_model_zoo import create_efficientvit_sam_model
        from sam3.model.tokenizer_ve import SimpleTokenizer

        ckpt_file = Path(ckpt_path)
        if not ckpt_file.exists():
            ckpt_file.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://github.com/HAvlani/sam3-efficientvit-distillation/releases/download/v1.0/{ckpt_file.name}"
            print(f"Downloading checkpoint from {url} -> {ckpt_file} ...")
            torch.hub.download_url_to_file(url, str(ckpt_file))

        ck = torch.load(str(ckpt_file), map_location="cpu", weights_only=False)
        single_dec = bool(ck.get("single_decoder_only", True))
        evit_sam = create_efficientvit_sam_model("efficientvit-sam-l1", pretrained=False)
        model = StandaloneUnifiedSAM3(
            evit_sam,
            num_dec_layers=int(ck.get("num_dec_layers", 6)),
            text_rank=int(ck.get("text_rank", 192)),
            text_layers=int(ck.get("text_layers", 6)),
            text_loops=int(ck.get("text_loops", 1)),
            single_decoder_only=single_dec,
            repos_dir=str(repos_dir),
        )
        reset_leaked_cuda_autocast()
        model.load_state_dict(ck["state_dict"], strict=True)
        if not device.startswith("cuda"):
            # Cast BF16 weights cleanly to FP32 for Apple Silicon MPS / CPU execution
            model = model.float()
        model = model.to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        bpe_candidates = list(Path(repos_dir).glob("**/bpe_simple_vocab_16e6.txt.gz"))
        if bpe_candidates:
            bpe_path = str(bpe_candidates[0])
        else:
            import pkg_resources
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
        multimask_output: bool = False,
        chunk_size: int = 32,
    ) -> tuple[np.ndarray, np.ndarray]:
        with self._ctx():
            return self._vis_pred.predict_boxes_batch(
                boxes_xyxy, multimask_output=multimask_output, chunk_size=chunk_size
            )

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
    ) -> dict[str, Any]:
        """
        Zero-shot visual-exemplar concept segmentation using SAM 3's exact `1.5 KB` `visual_control_feat`
        mode-switch register + `geometry_encoder` + `6E/6D` DETR + shared `MaskDecoder`
        (zero runtime text-encoder execution!).
        """
        lf = self.model.visual_control_feat.to(device=self.device)
        lm = self.model.visual_control_mask.to(device=self.device)
        if self.device.startswith("cuda"):
            lf = lf.to(self.amp_dtype)
        res = self._run_concept_proposer_and_decode(
            prompt_names=["visual_exemplar"],
            lf=lf,
            lm=lm,
            threshold=threshold,
            boxes_xyxy=boxes_xyxy,
            box_labels=box_labels,
        )
        return res[0]

    @torch.inference_mode()
    def predict_click_find_all(
        self,
        point_coords: np.ndarray,
        point_labels: np.ndarray | None = None,
        threshold: float = 0.40,
    ) -> dict[str, Any]:
        """
        Emergent `1-Click Find-All`:
          1. Resolves ambiguous point click(s) into a crisp whole-object seed mask & tight bounding box
             via our high-res `MaskDecoder` (`2.4 ms`),
          2. Feeds that predicted box into `predict_exemplar` to discover & segment ALL instances of
             that visual concept across the entire scene!
        """
        pts = np.asarray(point_coords, dtype=np.float32).reshape(-1, 2)
        if point_labels is None:
            lbls = np.ones((len(pts),), dtype=np.int32)
        else:
            lbls = np.asarray(point_labels, dtype=np.int32).reshape(-1)

        seed_mask, seed_iou = self.predict_points(pts, lbls, multimask_output=(len(pts) == 1))
        ys, xs = np.where(seed_mask)
        assert self.orig_hw is not None
        h, w = self.orig_hw
        if len(xs) >= 4:
            seed_box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)
        else:
            x0, y0 = float(pts[0, 0]), float(pts[0, 1])
            seed_box = np.array([max(0.0, x0 - 8.0), max(0.0, y0 - 8.0), min(float(w), x0 + 8.0), min(float(h), y0 + 8.0)], dtype=np.float32)

        ex_out = self.predict_exemplar(seed_box, threshold=threshold)
        ex_out["seed_mask"] = seed_mask
        ex_out["seed_box"] = seed_box
        ex_out["seed_iou_pred"] = float(seed_iou)
        # Ensure the clicked seed object itself is always cleanly included in `union_mask`
        ex_out["union_mask"] = np.logical_or(ex_out["union_mask"], seed_mask)
        return ex_out

    @torch.inference_mode()
    def predict_text(
        self,
        prompts: str | list[str],
        threshold: float = 0.50,
        boxes_xyxy: np.ndarray | None = None,
        box_labels: list[int | bool] | np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """Open-vocabulary text concept segmentation via frozen `6E/6D` DETR -> shared `MaskDecoder`."""
        plist = [prompts] if isinstance(prompts, str) else list(prompts)
        lf, lm = self.encode_prompts(plist)
        return self._run_concept_proposer_and_decode(
            prompt_names=plist,
            lf=lf,
            lm=lm,
            threshold=threshold,
            boxes_xyxy=boxes_xyxy,
            box_labels=box_labels,
        )

    def _run_concept_proposer_and_decode(
        self,
        prompt_names: list[str],
        lf: torch.Tensor,
        lm: torch.Tensor,
        threshold: float,
        boxes_xyxy: np.ndarray | None = None,
        box_labels: list[int | bool] | np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        from sam3.model.box_ops import box_cxcywh_to_xyxy
        from sam3.model.data_misc import FindStage

        assert self.grounding_fpn is not None and self.orig_hw is not None, (
            "Call set_image(..., compute_grounding=True) first."
        )
        h, w = self.orig_hw
        gh = self.model.grounding_head
        n = len(prompt_names)
        scale_xyxy = torch.tensor([float(w), float(h), float(w), float(h)], device=self.device, dtype=torch.float32)

        with self._ctx():
            fpn_top = [self.grounding_fpn[-1]]
            pos_top = [gh.backbone.vision_backbone.position_encoding(fpn_top[0]).to(fpn_top[0].dtype)]
            bb_in = {
                "vision_features": fpn_top[0],
                "vision_pos_enc": pos_top,
                "backbone_fpn": fpn_top if self.model.single_decoder_only else self.grounding_fpn,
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

            # Extract normalized xyxy boxes from DETR output (`pred_boxes_xyxy` or `pred_boxes` cxcywh)
            if "pred_boxes_xyxy" in out:
                boxes_norm_all = out["pred_boxes_xyxy"].float().clamp(0.0, 1.0)
            else:
                boxes_norm_all = box_cxcywh_to_xyxy(out["pred_boxes"].float()).clamp(0.0, 1.0)

            results: list[dict[str, Any]] = []
            for i, ptxt in enumerate(prompt_names):
                keep = probs[i] > threshold
                if not keep.any():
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

                boxes_px = (boxes_norm_all[i, keep] * scale_xyxy).cpu().numpy()
                scores_np = probs[i, keep].float().cpu().numpy()
                if self.model.single_decoder_only or gh.segmentation_head is None:
                    # Decode all surviving DETR concept boxes through our single universal high-res MaskDecoder!
                    masks, _ = self._vis_pred.predict_boxes_batch(boxes_px, multimask_output=False)
                else:
                    seg_out = gh.segmentation_head(
                        backbone_feats=self.grounding_fpn,
                        obj_queries=hs[-1:, i : i + 1],
                        image_ids=torch.zeros(1, dtype=torch.long, device=self.device),
                        encoder_hidden_states=enc_out["encoder_hidden_states"][:, i : i + 1],
                        prompt=enc_out.get("prompt_after_enc", prompt)[:, i : i + 1],
                        prompt_mask=prompt_mask[i : i + 1],
                    )
                    raw_m = seg_out["pred_masks"][0, keep]
                    masks = (
                        F.interpolate(raw_m.unsqueeze(1).float(), size=(h, w), mode="bilinear", align_corners=False)
                        .gt(0.0).squeeze(1).cpu().numpy()
                    )

                results.append({
                    "prompt": ptxt,
                    "present": True,
                    "presence_score": float(pres[i, 0].item()),
                    "masks": masks,
                    "union_mask": masks.any(axis=0),
                    "scores": scores_np,
                    "boxes": boxes_px,
                })
        return results
