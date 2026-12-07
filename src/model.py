"""Unified EfficientViT-SAM3 student model, checkpoint loader, and preprocessing utilities."""
from __future__ import annotations

import io
import os
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from io_utils import (
    CLIP_MEAN,
    CLIP_STD,
    IMAGENET_MEAN,
    IMAGENET_STD,
    LazyZipReader,
    boxes_lb_to_orig_xyxy,
    build_sam3_tokenizer,
    collate_text_cache,
    letterbox_rgb,
    preprocess_letterbox,
    unpack_grounding_outputs,
    unpad_mask_logits,
)

from portability import (
    AUTO_DATA_DIR,
    AUTO_REPOS_DIR,
    _mps_adaptive_avg_pool2d,
    _mps_roi_align_2d,
    _patch_decoder_layers_on_module,
    _patch_sam3_device_portability,
    cuda_supports_hw_bf16,
    ensure_repo_paths,
    reset_leaked_cuda_autocast,
)
from encoders import (
    BACKBONE_CHANNELS,
    NECK_VARIANTS,
    ConvNeXtGNBlock,
    DualPyramidNeck,
    PyramidNeck,
    ResConvGN,
    SharedLitePyramidNeck,
    SpatialReductionAttention,
    StandaloneCompactTextEncoder,
    VisionTrunk,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
VISUAL_PROMPT_TOKENS: tuple[int, int, int] = (49406, 7195, 49407)
















def build_compact_detr_head(
    num_enc_layers: int = 6,
    num_dec_layers: int = 6,
    repos_dir: str = AUTO_REPOS_DIR,
) -> nn.Module:
    """Build SAM 3 DETR (`num_enc_layers` E / `num_dec_layers` D) + `SequenceGeometryEncoder` (pruned `mask_encoder`)."""
    ensure_repo_paths(repos_dir)
    _patch_sam3_device_portability()
    from sam3.model.decoder import TransformerDecoder, TransformerDecoderLayer
    from sam3.model.encoder import TransformerEncoderFusion, TransformerEncoderLayer
    from sam3.model.model_misc import MultiheadAttention, TransformerWrapper
    from sam3.model.sam3_image import Sam3Image
    from sam3.model_builder import _create_dot_product_scoring, _create_geometry_encoder, _create_position_encoding

    pos_enc = _create_position_encoding(precompute_resolution=None)

    class _DummyVision(nn.Module):
        def __init__(self, pe: nn.Module):
            super().__init__()
            self.position_encoding = pe

    class _DummyVL(nn.Module):
        def __init__(self, pe: nn.Module):
            super().__init__()
            self.vision_backbone = _DummyVision(pe)

    enc_layer = TransformerEncoderLayer(
        activation="relu", d_model=256, dim_feedforward=2048, dropout=0.1,
        pos_enc_at_attn=True, pos_enc_at_cross_attn_keys=False, pos_enc_at_cross_attn_queries=False, pre_norm=True,
        self_attention=MultiheadAttention(num_heads=8, dropout=0.1, embed_dim=256, batch_first=True, use_fa3=False),
        cross_attention=MultiheadAttention(num_heads=8, dropout=0.1, embed_dim=256, batch_first=True, use_fa3=False),
    )
    encoder = TransformerEncoderFusion(
        layer=enc_layer, num_layers=num_enc_layers, d_model=256, num_feature_levels=1,
        frozen=False, use_act_checkpoint=True, add_pooled_text_to_img_feat=False, pool_text_with_mask=True,
    )
    dec_layer = TransformerDecoderLayer(
        activation="relu", d_model=256, dim_feedforward=2048, dropout=0.1,
        cross_attention=MultiheadAttention(num_heads=8, dropout=0.1, embed_dim=256, use_fa3=False),
        n_heads=8, use_text_cross_attention=True,
    )
    decoder = TransformerDecoder(
        layer=dec_layer, num_layers=num_dec_layers, num_queries=200, return_intermediate=True,
        box_refine=True, num_o2m_queries=0, dac=True, boxRPB="log", d_model=256, frozen=False,
        interaction_layer=None, dac_use_selfatt_ln=True, resolution=None, stride=None,
        use_act_checkpoint=True, presence_token=True,
    )
    transformer = TransformerWrapper(encoder=encoder, decoder=decoder, d_model=256)
    geo_enc = _create_geometry_encoder()
    if getattr(geo_enc, "mask_encoder", None) is not None:
        geo_enc.mask_encoder = None
    gh = Sam3Image(
        backbone=_DummyVL(pos_enc), transformer=transformer, input_geometry_encoder=geo_enc,
        segmentation_head=None, num_feature_levels=1, o2m_mask_predict=True,
        dot_prod_scoring=_create_dot_product_scoring(), use_instance_query=False,
        multimask_output=True, inst_interactive_predictor=None,
    )
    _patch_decoder_layers_on_module(gh)
    return gh


def build_sam3_grounding_with_seg_head(
    num_enc_layers: int = 6,
    num_dec_layers: int = 6,
    repos_dir: str = AUTO_REPOS_DIR,
    pixel_decoder_stages: int = 3,
) -> nn.Module:
    """Build SAM 3 DETR + `SequenceGeometryEncoder` + `UniversalSegmentationHead` (`1`, `2`, or `3` `PixelDecoder` stages)."""
    from sam3.model_builder import _create_segmentation_head

    stages = int(pixel_decoder_stages)
    if stages not in (1, 2, 3):
        raise ValueError(f"Unsupported pixel_decoder_stages={stages}; expected 1, 2, or 3")
    gh = build_compact_detr_head(num_enc_layers=num_enc_layers, num_dec_layers=num_dec_layers, repos_dir=repos_dir)
    seg_head = _create_segmentation_head(compile_mode=None, use_fa3=False)
    if stages < 3:
        pd = seg_head.pixel_decoder
        pd.conv_layers = nn.ModuleList(list(pd.conv_layers)[:stages])
        pd.norms = nn.ModuleList(list(pd.norms)[:stages])
        pd.num_upsampling_stages = stages
        seg_head.upsampling_stages = stages
        _orig_seg_load = seg_head.load_state_dict

        def _load_seg_sd(sd: Mapping[str, Any], strict: bool = True, assign: bool = False):
            if any(k.startswith(f"pixel_decoder.conv_layers.{stages}.") for k in sd):
                sd = {
                    k: v for k, v in sd.items()
                    if not (
                        k.startswith(("pixel_decoder.conv_layers.", "pixel_decoder.norms."))
                        and k.split(".")[2].isdigit()
                        and int(k.split(".")[2]) >= stages
                    )
                }
            return _orig_seg_load(sd, strict=strict, assign=assign)

        seg_head.load_state_dict = _load_seg_sd  # type: ignore[method-assign]
    gh.segmentation_head = seg_head
    _patch_decoder_layers_on_module(gh)
    return gh


def build_sam3_interactive_heads(
    repos_dir: str = AUTO_REPOS_DIR,
) -> tuple[nn.Module, nn.Module]:
    """Construct SAM 3's native `PromptEncoder(72^2, 1008^2)` and high-res `MaskDecoder` (`4.22M`)."""
    ensure_repo_paths(repos_dir)
    from sam3.sam.mask_decoder import MaskDecoder
    from sam3.sam.prompt_encoder import PromptEncoder
    from sam3.sam.transformer import TwoWayTransformer

    prompt_encoder = PromptEncoder(
        embed_dim=256,
        image_embedding_size=(72, 72),
        input_image_size=(1008, 1008),
        mask_in_chans=16,
    )
    mask_decoder = MaskDecoder(
        num_multimask_outputs=3,
        transformer=TwoWayTransformer(
            depth=2,
            embedding_dim=256,
            mlp_dim=2048,
            num_heads=8,
        ),
        transformer_dim=256,
        iou_head_depth=3,
        iou_head_hidden_dim=256,
        use_high_res_features=True,
        iou_prediction_use_sigmoid=True,
        pred_obj_scores=True,
        pred_obj_scores_mlp=True,
        use_multimask_token_for_obj_ptr=True,
        dynamic_multimask_via_stability=True,
        dynamic_multimask_stability_delta=0.05,
        dynamic_multimask_stability_thresh=0.98,
    )
    return prompt_encoder, mask_decoder


class SAM3StudentModel(nn.Module):
    """Clean Dual-Head SAM 3 Student (`UniversalSegmentationHead` for concepts + pure `MaskDecoder` for interactivity)."""

    def __init__(
        self,
        backbone_name: str = "efficientvit_l1",
        img_size: int = 896,
        neck_variant: str = "dual",
        num_enc_layers: int = 6,
        num_dec_layers: int = 6,
        text_rank: int = 192,
        text_layers: int = 12,
        text_loops: int = 1,
        use_padding_mask: bool = False,
        dynamic_multimask_stability: bool = False,
        pixel_decoder_stages: int | None = None,
        repos_dir: str = AUTO_REPOS_DIR,
    ):
        super().__init__()
        if neck_variant not in NECK_VARIANTS:
            raise ValueError(f"Unsupported neck_variant={neck_variant!r}; expected {NECK_VARIANTS}")
        ensure_repo_paths(str(repos_dir))
        _patch_sam3_device_portability()

        self.backbone_name = backbone_name
        self.img_size = int(img_size)
        self.grid_size = self.img_size // 16
        self.neck_variant = neck_variant
        self.num_enc_layers = int(num_enc_layers)
        self.num_dec_layers = int(num_dec_layers)
        self.text_rank = int(text_rank)
        self.text_layers = int(text_layers)
        self.text_loops = int(text_loops)
        self.use_padding_mask = bool(use_padding_mask)
        self.dynamic_multimask_stability = bool(dynamic_multimask_stability)
        self.pixel_decoder_stages = (
            (2 if neck_variant == "shared_global" else 3)
            if pixel_decoder_stages is None
            else int(pixel_decoder_stages)
        )
        self._visual_text_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        self._pos_enc_cache: dict[tuple[Any, ...], torch.Tensor] = {}

        self.trunk = VisionTrunk(backbone_name=backbone_name, repos_dir=str(repos_dir))
        self.neck = PyramidNeck(in_channels=self.trunk.in_channels, variant=neck_variant)
        self.grounding_head = build_sam3_grounding_with_seg_head(
            num_enc_layers=self.num_enc_layers,
            num_dec_layers=self.num_dec_layers,
            repos_dir=str(repos_dir),
            pixel_decoder_stages=self.pixel_decoder_stages,
        )
        self.text_encoder = StandaloneCompactTextEncoder(
            rank=self.text_rank, num_layers=self.text_layers, num_loops=self.text_loops
        )
        self.prompt_encoder, self.mask_decoder = build_sam3_interactive_heads(repos_dir=str(repos_dir))
        reset_leaked_cuda_autocast()

        self.prompt_encoder.image_embedding_size = (self.grid_size, self.grid_size)
        self.prompt_encoder.input_image_size = (self.img_size, self.img_size)
        self.prompt_encoder.mask_input_size = (4 * self.grid_size, 4 * self.grid_size)
        self.mask_decoder.dynamic_multimask_via_stability = self.dynamic_multimask_stability

    def _clear_runtime_caches(self) -> None:
        self._visual_text_cache = None
        if isinstance(getattr(self, "_pos_enc_cache", None), dict):
            self._pos_enc_cache.clear()
        for m in self.modules():
            for attr in ("cache", "coord_cache", "_layer0_rpb_cache", "_enc_meta_cache"):
                d = getattr(m, attr, None)
                if isinstance(d, dict):
                    d.clear()
            if hasattr(m, "compilable_cord_cache"):
                m.compilable_cord_cache = None
            if hasattr(m, "compilable_stored_size"):
                m.compilable_stored_size = None
            if hasattr(m, "_device"):
                m._device = None

    def _apply(self, fn, recurse: bool = True):
        out = super()._apply(fn, recurse=recurse)
        self._clear_runtime_caches()
        return out

    def train(self, mode: bool = True):
        if mode:
            self._clear_runtime_caches()
        return super().train(mode)

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False):
        self._clear_runtime_caches()
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def encode_visual_prompt(self, tokenizer: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return FP32 `(3, 1, 256)` embedding and `(1, 3)` padding mask for the constant `"visual"` prompt."""
        dev = self.text_encoder.positional_embedding.device
        if (
            self._visual_text_cache is None
            or self._visual_text_cache[0].device != dev
            or self._visual_text_cache[0].dtype != torch.float32
        ):
            tok_t = (
                tokenizer(["visual"], context_length=32)[:, :3].to(dev)
                if tokenizer is not None
                else torch.tensor([VISUAL_PROMPT_TOKENS], dtype=torch.long, device=dev)
            )
            with torch.no_grad(), torch.amp.autocast(device_type=dev.type, enabled=False):
                lf, lm = self.text_encoder.forward_tokens(tok_t)
            self._visual_text_cache = (lf.float().detach(), lm.detach())
        return self._visual_text_cache

    def encode_vision(self, x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor, list[torch.Tensor]]:
        return self.neck(self.trunk(x))

    def encode_vision_interactive(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        bb = self.trunk(x)
        p2_mid, fpn2 = self.neck.encode_p2(bb)
        return self.neck.encode_interactive(bb, p2_mid, fpn2)

    def encode_vision_concept(self, x: torch.Tensor) -> list[torch.Tensor]:
        bb = self.trunk(x)
        p2_mid, fpn2 = self.neck.encode_p2(bb)
        return self.neck.encode_concept(bb, p2_mid, fpn2, need_p0=(self.pixel_decoder_stages > 1))

    @staticmethod
    def build_seq_padding_mask(
        valid_hw56: list[tuple[int, int]],
        grid_h: int,
        grid_w: int,
        img_ids: torch.Tensor,
        device: torch.device,
    ) -> list[torch.Tensor]:
        """Build sequence-first `(H*W, N)` boolean `src_key_padding_mask` (`True` on letterbox padding)."""
        b = len(valid_hw56)
        pad_2d = torch.zeros((b, grid_h, grid_w), dtype=torch.bool, device=device)
        for bi, (vh, vw) in enumerate(valid_hw56):
            vh_c, vw_c = max(1, min(grid_h, int(vh))), max(1, min(grid_w, int(vw)))
            if vh_c < grid_h:
                pad_2d[bi, vh_c:, :] = True
            if vw_c < grid_w:
                pad_2d[bi, :, vw_c:] = True
        return [pad_2d[img_ids].permute(1, 2, 0).reshape(grid_h * grid_w, img_ids.numel())]

    def forward_grounding(
        self,
        concept_fpn: list[torch.Tensor] | torch.Tensor,
        lf: torch.Tensor,
        lm: torch.Tensor,
        valid_hw56: list[tuple[int, int]] | None = None,
        img_ids: torch.Tensor | None = None,
        boxes_cxcywh: torch.Tensor | None = None,
        box_labels: torch.Tensor | None = None,
        cached_dummy_geo: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[dict[str, Any], torch.Tensor]:
        from sam3.model.data_misc import FindStage

        fpns = concept_fpn if isinstance(concept_fpn, list) else [concept_fpn]
        fpn2 = fpns[-1]
        n = lf.shape[1]
        dev = fpn2.device
        lf = lf.to(device=dev, dtype=fpn2.dtype)
        lm = lm.to(device=dev)
        img_ids_default = img_ids is None
        if img_ids is None:
            img_ids = torch.zeros(n, dtype=torch.long, device=dev)

        gh = self.grounding_head
        enc, dec = gh.transformer.encoder, gh.transformer.decoder
        enc.num_layers = self.num_enc_layers = len(enc.layers)
        dec.num_layers = self.num_dec_layers = len(dec.layers)

        pe_key = (int(fpn2.shape[0]), int(fpn2.shape[-2]), int(fpn2.shape[-1]), dev, fpn2.dtype)
        pe_cache = getattr(self, "_pos_enc_cache", None)
        if not self.training and not torch.is_grad_enabled() and isinstance(pe_cache, dict):
            pe_t = pe_cache.get(pe_key)
            if pe_t is None:
                pe_t = gh.backbone.vision_backbone.position_encoding(fpn2).to(fpn2.dtype).detach()
                pe_cache[pe_key] = pe_t
            pos2 = [pe_t]
        else:
            pos2 = [gh.backbone.vision_backbone.position_encoding(fpn2).to(fpn2.dtype)]
        has_boxes = boxes_cxcywh is not None and boxes_cxcywh.numel() > 0
        single_img = (not has_boxes) and n >= 1 and (
            img_ids_default or fpn2.shape[0] == 1 or int(img_ids.min().item()) == int(img_ids.max().item())
        )
        h56, w56 = pos2[0].shape[-2:]
        src_kpm = (
            self.build_seq_padding_mask(valid_hw56, h56, w56, img_ids, dev)
            if (self.use_padding_mask and valid_hw56 is not None)
            else None
        )

        dummy_geo_out: tuple[torch.Tensor, torch.Tensor] | None = None
        if single_img:
            i0 = 0 if (img_ids_default or fpn2.shape[0] == 1) else int(img_ids[0].item())
            f1_seq = fpn2[i0 : i0 + 1].flatten(2).permute(2, 0, 1)
            p1_seq = pos2[0][i0 : i0 + 1].flatten(2).permute(2, 0, 1)
            vis_feat_sizes = [(h56, w56)]
            if cached_dummy_geo is not None:
                geo_1, geo_m1 = cached_dummy_geo
            else:
                geo_1, geo_m1 = gh.geometry_encoder(
                    geo_prompt=gh._get_dummy_prompt(num_prompts=1),
                    img_feats=[f1_seq],
                    img_sizes=vis_feat_sizes,
                    img_pos_embeds=[p1_seq],
                )
            dummy_geo_out = (geo_1, geo_m1)
            prompt = torch.cat([lf, geo_1.expand(-1, n, -1)], dim=0)
            prompt_mask = torch.cat([lm, geo_m1.expand(n, -1)], dim=1)
            if not enc.training and src_kpm is None:
                img_feats = [f1_seq.expand(-1, n, -1)]
                img_pos_embeds = [p1_seq.expand(-1, n, -1)]
            else:
                img_feats = [fpn2[img_ids].flatten(2).permute(2, 0, 1)]
                img_pos_embeds = [pos2[0][img_ids].flatten(2).permute(2, 0, 1)]
        else:
            bb_in = {
                "vision_features": fpn2,
                "vision_pos_enc": pos2,
                "backbone_fpn": fpns,
                "language_features": lf,
                "language_mask": lm,
            }
            find_in = FindStage(
                img_ids=img_ids,
                text_ids=torch.arange(n, dtype=torch.long, device=dev),
                input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
                input_points=None, input_points_mask=None,
            )
            geo = gh._get_dummy_prompt(num_prompts=n)
            if has_boxes:
                assert boxes_cxcywh is not None
                lbl = box_labels.long() if box_labels is not None else torch.ones(boxes_cxcywh.shape[:2], dtype=torch.long, device=dev)
                geo.append_boxes(boxes_cxcywh, lbl)
            prompt, prompt_mask, bb_in = gh._encode_prompt(bb_in, find_in, geo)
            _, img_feats, img_pos_embeds, vis_feat_sizes = gh._get_img_feats(bb_in, img_ids)

        if fpn2.dtype in (torch.float16, torch.bfloat16) and prompt.dtype != fpn2.dtype:
            prompt = prompt.to(dtype=fpn2.dtype)

        mem = enc(
            src=img_feats.copy(),
            src_key_padding_mask=src_kpm,
            src_pos=img_pos_embeds.copy(),
            prompt=prompt,
            prompt_pos=None,
            prompt_key_padding_mask=prompt_mask,
            feat_sizes=vis_feat_sizes,
        )
        mem["spatial_shapes"]._py_hw = (int(h56), int(w56))
        if src_kpm is None:
            mem["valid_ratios"]._all_ones = True
        enc_out = {
            "encoder_hidden_states": mem["memory"],
            "pos_embed": mem["pos_embed"],
            "padding_mask": mem["padding_mask"],
            "level_start_index": mem["level_start_index"],
            "spatial_shapes": mem["spatial_shapes"],
            "valid_ratios": mem["valid_ratios"],
            "vis_feat_sizes": vis_feat_sizes,
            "prompt_after_enc": mem.get("memory_text", prompt),
            "prompt_mask": prompt_mask,
            "img_ids": img_ids,
        }
        out: dict[str, Any] = {"encoder_hidden_states": enc_out["encoder_hidden_states"], "_enc_out": enc_out}
        out, hs = gh._run_decoder(
            pos_embed=enc_out["pos_embed"],
            memory=enc_out["encoder_hidden_states"],
            src_mask=enc_out["padding_mask"],
            out=out,
            prompt=prompt,
            prompt_mask=prompt_mask,
            encoder_out=enc_out,
        )
        num_o2o = dec.num_queries
        out["_hs_all"] = hs[:, :, :num_o2o]
        if dummy_geo_out is not None:
            out["_dummy_geo"] = dummy_geo_out
        return out, hs[-1, :, :num_o2o]

    def decode_concept_masks(
        self,
        concept_fpn: list[torch.Tensor],
        out: dict[str, Any],
        prompt_indices: torch.Tensor | list[int] | None = None,
        query_indices: list[torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        """Run pretrained `UniversalSegmentationHead` (`O(1)` dot-product masks; active-query-only when `query_indices` is set)."""
        enc = out["_enc_out"]
        hs_all, ehs = out["_hs_all"], enc["encoder_hidden_states"]
        pa, pm, im_ids = enc["prompt_after_enc"], enc["prompt_mask"], enc["img_ids"]
        if prompt_indices is not None:
            idx = torch.as_tensor(prompt_indices, dtype=torch.long, device=ehs.device)
            hs_all, ehs, pa, pm, im_ids = hs_all[:, idx], ehs[:, idx], pa[:, idx], pm[idx], im_ids[idx]

        seg_head = self.grounding_head.segmentation_head
        bb_feats = concept_fpn[-2:] if (self.pixel_decoder_stages == 1 and len(concept_fpn) >= 3) else concept_fpn
        if self.training:
            return seg_head(
                backbone_feats=bb_feats, obj_queries=hs_all, image_ids=im_ids,
                encoder_hidden_states=ehs, prompt=pa, prompt_mask=pm,
            )
        if seg_head.cross_attend_prompt is not None:
            ehs = ehs + seg_head.cross_attend_prompt(
                query=seg_head.cross_attn_norm(ehs), key=pa, value=pa, key_padding_mask=pm
            )[0]
        pixel_embed = seg_head._embed_pixels(backbone_feats=bb_feats, image_ids=im_ids, encoder_hidden_states=ehs)
        inst_emb = seg_head.instance_seg_head(pixel_embed)
        if query_indices is not None and not seg_head.aux_masks:
            hs_last = hs_all[-1]
            raw_max_k = max(max(1, int(q.numel())) for q in query_indices)
            max_k = next((b for b in (1, 8, 32, 64, 200) if b >= raw_max_k), raw_max_k)
            gathered = []
            for li, q_idx in enumerate(query_indices):
                q_t = q_idx.to(device=hs_last.device, dtype=torch.long)
                n_q = int(q_t.numel())
                if n_q == 0:
                    gathered.append(hs_last[li, :1].expand(max_k, -1))
                elif n_q < max_k:
                    gathered.append(torch.cat([hs_last[li, q_t], hs_last[li, q_t[:1]].expand(max_k - n_q, -1)], dim=0))
                else:
                    gathered.append(hs_last[li, q_t])
            qe = seg_head.mask_predictor.mask_embed(torch.stack(gathered, dim=0))
            mp = torch.bmm(qe, inst_emb.to(dtype=qe.dtype).flatten(2)).view(
                qe.shape[0], max_k, inst_emb.shape[-2], inst_emb.shape[-1]
            )
            return {
                "pred_masks": mp,
                "pred_masks_list": [mp[li, : int(q.numel())] for li, q in enumerate(query_indices)],
            }
        mask_pred = seg_head.mask_predictor(hs_all, inst_emb) if seg_head.aux_masks else seg_head.mask_predictor(hs_all[-1], inst_emb)
        return {"pred_masks": mask_pred}

    def decode_interactive(
        self,
        emb2: torch.Tensor,
        hr_feats: list[torch.Tensor],
        points: tuple[torch.Tensor, torch.Tensor] | None = None,
        boxes: torch.Tensor | None = None,
        mask_input: torch.Tensor | None = None,
        multimask_output: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure SAM 3 interactive mask decoding (`concat_points` `[2, 3]` box encoding, zero concept-bridge glue)."""
        if boxes is not None:
            box_coords = boxes.reshape(-1, 2, 2)
            box_labels = torch.tensor([[2, 3]], dtype=torch.int64, device=boxes.device).expand(box_coords.shape[0], -1)
            points = (
                (torch.cat([box_coords, points[0]], dim=1), torch.cat([box_labels, points[1].long()], dim=1))
                if points is not None
                else (box_coords, box_labels)
            )
            boxes = None

        if mask_input is not None and not torch.is_autocast_enabled(emb2.device.type) and mask_input.dtype != emb2.dtype:
            mask_input = mask_input.to(dtype=emb2.dtype)
        sparse, dense = self.prompt_encoder(points=points, boxes=boxes, masks=mask_input)
        if not torch.is_autocast_enabled(emb2.device.type):
            if sparse.dtype != emb2.dtype:
                sparse = sparse.to(dtype=emb2.dtype)
            if dense.dtype != emb2.dtype:
                dense = dense.to(dtype=emb2.dtype)
        pe = self.prompt_encoder.get_dense_pe().to(device=emb2.device, dtype=emb2.dtype)
        low_res_masks, iou_preds, _, _ = self.mask_decoder(
            image_embeddings=emb2,
            image_pe=pe,
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=multimask_output,
            repeat_image=(emb2.shape[0] == 1 and sparse.shape[0] > 1),
            high_res_features=hr_feats,
        )
        return low_res_masks, iou_preds


def _infer_ckpt_arch_dims(ck: Mapping[str, Any]) -> tuple[int, int, int, int, int, int]:
    """Resolve `(num_enc_layers, num_dec_layers, text_rank, text_layers, text_loops, pixel_decoder_stages)`."""
    sd = ck.get("state_dict")
    sd_map = sd if isinstance(sd, Mapping) else {}

    enc_ids = {int(k.split(".")[4]) for k in sd_map if k.startswith("grounding_head.transformer.encoder.layers.")}
    dec_ids = {int(k.split(".")[4]) for k in sd_map if k.startswith("grounding_head.transformer.decoder.layers.")}
    txt_ids = {int(k.split(".")[3]) for k in sd_map if k.startswith("text_encoder.transformer.resblocks.")}
    pd_ids = {
        int(k.split(".")[4])
        for k in sd_map
        if k.startswith("grounding_head.segmentation_head.pixel_decoder.conv_layers.") and k.split(".")[4].isdigit()
    }

    num_enc = len(enc_ids) if enc_ids else int(ck.get("num_enc_layers", 6))
    num_dec = len(dec_ids) if dec_ids else int(ck.get("num_dec_layers", 6))
    text_rank = int(sd_map["text_encoder.emb_u.weight"].shape[1]) if "text_encoder.emb_u.weight" in sd_map else int(ck.get("text_rank", 192))
    text_layers = len(txt_ids) if txt_ids else int(ck.get("text_layers", 12))
    text_loops = (
        int(sd_map["text_encoder.loop_embed"].shape[0])
        if ("text_encoder.loop_embed" in sd_map and sd_map["text_encoder.loop_embed"] is not None)
        else int(ck.get("text_loops", 1))
    )
    default_pd = 2 if str(ck.get("neck_variant", "dual")) == "shared_global" else 3
    pd_stages = len(pd_ids) if pd_ids else int(ck.get("pixel_decoder_stages", default_pd))
    return num_enc, num_dec, text_rank, text_layers, text_loops, pd_stages


def load_student_model(
    ckpt_path: str | Path,
    repos_dir: str | Path = AUTO_REPOS_DIR,
    device: str = "cpu",
    eval_mode: bool = True,
) -> tuple[SAM3StudentModel, dict[str, Any]]:
    """Load `SAM3StudentModel` checkpoint (`4E–6E`/`4D–6D`, `12L`/`6L` text, `2`/`3` PixelDecoder stages) strictly."""
    ensure_repo_paths(str(repos_dir))
    _patch_sam3_device_portability()

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    num_enc, num_dec, text_rank, text_layers, text_loops, pd_stages = _infer_ckpt_arch_dims(ck)
    model = SAM3StudentModel(
        backbone_name=str(ck.get("backbone_name", "efficientvit_l1")),
        img_size=int(ck.get("img_size", 896)),
        neck_variant=str(ck.get("neck_variant", "dual")),
        num_enc_layers=num_enc,
        num_dec_layers=num_dec,
        text_rank=text_rank,
        text_layers=text_layers,
        text_loops=text_loops,
        use_padding_mask=bool(ck.get("use_padding_mask", False)),
        dynamic_multimask_stability=bool(ck.get("dynamic_multimask_stability", False)),
        pixel_decoder_stages=pd_stages,
        repos_dir=str(repos_dir),
    )
    model.load_state_dict(ck["state_dict"], strict=True)
    if not str(device).startswith("cuda"):
        model = model.float()
    model = model.to(device)
    if eval_mode:
        model.eval()
    return model, ck




# Re-export high-level predictor and deployment helpers for backward-compatible imports
from predictor import (  # noqa: E402, F401
    DEFAULT_HF_REPO,
    DEFAULT_RELEASE_CKPT_NAME,
    SAM3StudentPredictor,
    _to_mps_optimal_dtypes,
    fuse_eval_conv_bn,
)
