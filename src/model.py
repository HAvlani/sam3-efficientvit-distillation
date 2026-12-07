"""Unified EfficientViT-SAM3 student model, head builders, and checkpoint loader."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from encoders import (  # noqa: F401
    BACKBONE_CHANNELS, NECK_VARIANTS, PyramidNeck, ResConvGN,
    SpatialReductionAttention, StandaloneCompactTextEncoder, VisionTrunk,
)
from io_utils import (  # noqa: F401
    CLIP_MEAN, CLIP_STD, IMAGENET_MEAN, IMAGENET_STD, LazyZipReader,
    boxes_lb_to_orig_xyxy, build_sam3_tokenizer, collate_text_cache,
    letterbox_rgb, preprocess_letterbox, unpack_grounding_outputs, unpad_mask_logits,
)
from portability import (  # noqa: F401
    AUTO_DATA_DIR, AUTO_REPOS_DIR, _patch_decoder_layers_on_module,
    _patch_sam3_device_portability, cuda_supports_hw_bf16, ensure_repo_paths, reset_leaked_cuda_autocast,
)

VISUAL_PROMPT_TOKENS: tuple[int, int, int] = (49406, 7195, 49407)


def build_sam3_grounding_with_seg_head(num_enc_layers: int = 6, num_dec_layers: int = 6, repos_dir: str = AUTO_REPOS_DIR) -> nn.Module:
    """Build SAM 3 DETR + `SequenceGeometryEncoder` + `UniversalSegmentationHead`."""
    ensure_repo_paths(repos_dir)
    _patch_sam3_device_portability()
    from sam3.model.decoder import TransformerDecoder, TransformerDecoderLayer
    from sam3.model.encoder import TransformerEncoderFusion, TransformerEncoderLayer
    from sam3.model.model_misc import MultiheadAttention, TransformerWrapper
    from sam3.model.sam3_image import Sam3Image
    from sam3.model_builder import _create_dot_product_scoring, _create_geometry_encoder, _create_position_encoding, _create_segmentation_head

    class _DummyVL(nn.Module):
        def __init__(self, pe: nn.Module):
            super().__init__()
            self.vision_backbone = nn.Module()
            self.vision_backbone.position_encoding = pe

    enc = TransformerEncoderFusion(
        layer=TransformerEncoderLayer(
            activation="relu", d_model=256, dim_feedforward=2048, dropout=0.1, pos_enc_at_attn=True,
            pos_enc_at_cross_attn_keys=False, pos_enc_at_cross_attn_queries=False, pre_norm=True,
            self_attention=MultiheadAttention(num_heads=8, dropout=0.1, embed_dim=256, batch_first=True, use_fa3=False),
            cross_attention=MultiheadAttention(num_heads=8, dropout=0.1, embed_dim=256, batch_first=True, use_fa3=False),
        ),
        num_layers=num_enc_layers, d_model=256, num_feature_levels=1, frozen=False,
        use_act_checkpoint=True, add_pooled_text_to_img_feat=False, pool_text_with_mask=True,
    )
    dec = TransformerDecoder(
        layer=TransformerDecoderLayer(
            activation="relu", d_model=256, dim_feedforward=2048, dropout=0.1,
            cross_attention=MultiheadAttention(num_heads=8, dropout=0.1, embed_dim=256, use_fa3=False),
            n_heads=8, use_text_cross_attention=True,
        ),
        num_layers=num_dec_layers, num_queries=200, return_intermediate=True, box_refine=True, num_o2m_queries=0,
        dac=True, boxRPB="log", d_model=256, frozen=False, interaction_layer=None, dac_use_selfatt_ln=True,
        resolution=None, stride=None, use_act_checkpoint=True, presence_token=True,
    )
    geo = _create_geometry_encoder()
    if getattr(geo, "mask_encoder", None) is not None:
        geo.mask_encoder = None
    gh = Sam3Image(
        backbone=_DummyVL(_create_position_encoding(precompute_resolution=None)),
        transformer=TransformerWrapper(encoder=enc, decoder=dec, d_model=256),
        input_geometry_encoder=geo, segmentation_head=_create_segmentation_head(compile_mode=None, use_fa3=False),
        num_feature_levels=1, o2m_mask_predict=True, dot_prod_scoring=_create_dot_product_scoring(),
        use_instance_query=False, multimask_output=True, inst_interactive_predictor=None,
    )
    _patch_decoder_layers_on_module(gh)
    return gh


class SAM3StudentModel(nn.Module):
    """Dual-head SAM 3 student (`UniversalSegmentationHead` for concepts + `MaskDecoder` for interactivity)."""

    def __init__(
        self, backbone_name: str = "efficientvit_l1", img_size: int = 896, neck_variant: str = "dual",
        num_enc_layers: int = 6, num_dec_layers: int = 6, text_rank: int = 192, text_layers: int = 12,
        text_loops: int = 1, use_padding_mask: bool = False, dynamic_multimask_stability: bool = False,
        repos_dir: str = AUTO_REPOS_DIR,
    ):
        super().__init__()
        if neck_variant not in NECK_VARIANTS:
            raise ValueError(f"Unsupported neck_variant={neck_variant!r}")
        ensure_repo_paths(str(repos_dir))
        _patch_sam3_device_portability()
        self.backbone_name, self.img_size, self.grid_size = backbone_name, int(img_size), int(img_size) // 16
        self.neck_variant, self.num_enc_layers, self.num_dec_layers = neck_variant, int(num_enc_layers), int(num_dec_layers)
        self.text_rank, self.text_layers, self.text_loops = int(text_rank), int(text_layers), int(text_loops)
        self.use_padding_mask, self.dynamic_multimask_stability = bool(use_padding_mask), bool(dynamic_multimask_stability)
        self._visual_text_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        self._pos_enc_cache: dict[tuple[Any, ...], torch.Tensor] = {}

        self.trunk = VisionTrunk(backbone_name=backbone_name, repos_dir=str(repos_dir))
        self.neck = PyramidNeck(in_channels=self.trunk.in_channels, variant=neck_variant)
        self.grounding_head = build_sam3_grounding_with_seg_head(self.num_enc_layers, self.num_dec_layers, str(repos_dir))
        self.text_encoder = StandaloneCompactTextEncoder(self.text_rank, self.text_layers, self.text_loops)
        from sam3.sam.mask_decoder import MaskDecoder
        from sam3.sam.prompt_encoder import PromptEncoder
        from sam3.sam.transformer import TwoWayTransformer
        self.prompt_encoder = PromptEncoder(embed_dim=256, image_embedding_size=(self.grid_size, self.grid_size), input_image_size=(self.img_size, self.img_size), mask_in_chans=16)
        self.prompt_encoder.mask_input_size = (4 * self.grid_size, 4 * self.grid_size)
        self.mask_decoder = MaskDecoder(
            num_multimask_outputs=3, transformer=TwoWayTransformer(depth=2, embedding_dim=256, mlp_dim=2048, num_heads=8),
            transformer_dim=256, iou_head_depth=3, iou_head_hidden_dim=256, use_high_res_features=True, iou_prediction_use_sigmoid=True,
            pred_obj_scores=True, pred_obj_scores_mlp=True, use_multimask_token_for_obj_ptr=True,
            dynamic_multimask_via_stability=self.dynamic_multimask_stability, dynamic_multimask_stability_delta=0.05, dynamic_multimask_stability_thresh=0.98,
        )
        reset_leaked_cuda_autocast()

    def _clear_runtime_caches(self) -> None:
        self._visual_text_cache = None
        self._pos_enc_cache.clear()
        for m in self.modules():
            for attr in ("cache", "coord_cache", "_layer0_rpb_cache", "_enc_meta_cache"):
                if isinstance(getattr(m, attr, None), dict):
                    getattr(m, attr).clear()
            for attr in ("compilable_cord_cache", "compilable_stored_size", "_device"):
                if hasattr(m, attr):
                    setattr(m, attr, None)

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
        dev = self.text_encoder.positional_embedding.device
        if self._visual_text_cache is None or self._visual_text_cache[0].device != dev or self._visual_text_cache[0].dtype != torch.float32:
            tok_t = tokenizer(["visual"], context_length=32)[:, :3].to(dev) if tokenizer is not None else torch.tensor([VISUAL_PROMPT_TOKENS], dtype=torch.long, device=dev)
            with torch.no_grad(), torch.amp.autocast(device_type=dev.type, enabled=False):
                lf, lm = self.text_encoder.forward_tokens(tok_t)
            self._visual_text_cache = (lf.float().detach(), lm.detach())
        return self._visual_text_cache

    def encode_vision(self, x: torch.Tensor):
        return self.neck(self.trunk(x))

    @staticmethod
    def build_seq_padding_mask(valid_hw56: list[tuple[int, int]], grid_h: int, grid_w: int, img_ids: torch.Tensor, device: torch.device) -> list[torch.Tensor]:
        pad = torch.zeros((len(valid_hw56), grid_h, grid_w), dtype=torch.bool, device=device)
        for bi, (vh, vw) in enumerate(valid_hw56):
            pad[bi, max(1, min(grid_h, int(vh))) :, :] = True
            pad[bi, :, max(1, min(grid_w, int(vw))) :] = True
        return [pad[img_ids].permute(1, 2, 0).reshape(grid_h * grid_w, img_ids.numel())]

    def forward_grounding(
        self, concept_fpn: list[torch.Tensor] | torch.Tensor, lf: torch.Tensor, lm: torch.Tensor,
        valid_hw56: list[tuple[int, int]] | None = None, img_ids: torch.Tensor | None = None,
        boxes_cxcywh: torch.Tensor | None = None, box_labels: torch.Tensor | None = None,
        cached_dummy_geo: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[dict[str, Any], torch.Tensor]:
        from sam3.model.data_misc import FindStage

        fpns = concept_fpn if isinstance(concept_fpn, list) else [concept_fpn]
        fpn2, n, dev = fpns[-1], lf.shape[1], fpns[-1].device
        lf, lm = lf.to(device=dev, dtype=fpn2.dtype), lm.to(device=dev)
        img_ids_default = img_ids is None
        img_ids = torch.zeros(n, dtype=torch.long, device=dev) if img_ids is None else img_ids

        gh = self.grounding_head
        enc, dec = gh.transformer.encoder, gh.transformer.decoder
        enc.num_layers, dec.num_layers = len(enc.layers), len(dec.layers)
        pe_key = (int(fpn2.shape[0]), int(fpn2.shape[-2]), int(fpn2.shape[-1]), dev, fpn2.dtype)
        if not self.training and not torch.is_grad_enabled():
            if pe_key not in self._pos_enc_cache:
                self._pos_enc_cache[pe_key] = gh.backbone.vision_backbone.position_encoding(fpn2).to(fpn2.dtype).detach()
            pos2 = [self._pos_enc_cache[pe_key]]
        else:
            pos2 = [gh.backbone.vision_backbone.position_encoding(fpn2).to(fpn2.dtype)]

        has_boxes = boxes_cxcywh is not None and boxes_cxcywh.numel() > 0
        single_img = (not has_boxes) and n >= 1 and (img_ids_default or fpn2.shape[0] == 1 or int(img_ids.min().item()) == int(img_ids.max().item()))
        h56, w56 = pos2[0].shape[-2:]
        src_kpm = self.build_seq_padding_mask(valid_hw56, h56, w56, img_ids, dev) if (self.use_padding_mask and valid_hw56 is not None) else None
        dummy_geo_out = None

        if single_img:
            i0 = 0 if (img_ids_default or fpn2.shape[0] == 1) else int(img_ids[0].item())
            f1, p1, vis_sz = fpn2[i0 : i0 + 1].flatten(2).permute(2, 0, 1), pos2[0][i0 : i0 + 1].flatten(2).permute(2, 0, 1), [(h56, w56)]
            geo_1, geo_m1 = cached_dummy_geo if cached_dummy_geo is not None else gh.geometry_encoder(geo_prompt=gh._get_dummy_prompt(1), img_feats=[f1], img_sizes=vis_sz, img_pos_embeds=[p1])
            dummy_geo_out = (geo_1, geo_m1)
            prompt, prompt_mask = torch.cat([lf, geo_1.expand(-1, n, -1)], dim=0), torch.cat([lm, geo_m1.expand(n, -1)], dim=1)
            img_feats = [f1.expand(-1, n, -1)] if (not enc.training and src_kpm is None) else [fpn2[img_ids].flatten(2).permute(2, 0, 1)]
            img_pos = [p1.expand(-1, n, -1)] if (not enc.training and src_kpm is None) else [pos2[0][img_ids].flatten(2).permute(2, 0, 1)]
        else:
            bb_in = {"vision_features": fpn2, "vision_pos_enc": pos2, "backbone_fpn": fpns, "language_features": lf, "language_mask": lm}
            find_in = FindStage(img_ids=img_ids, text_ids=torch.arange(n, dtype=torch.long, device=dev), input_boxes=None, input_boxes_mask=None, input_boxes_label=None, input_points=None, input_points_mask=None)
            geo = gh._get_dummy_prompt(num_prompts=n)
            if has_boxes:
                geo.append_boxes(boxes_cxcywh, box_labels.long() if box_labels is not None else torch.ones(boxes_cxcywh.shape[:2], dtype=torch.long, device=dev))
            prompt, prompt_mask, bb_in = gh._encode_prompt(bb_in, find_in, geo)
            _, img_feats, img_pos, vis_sz = gh._get_img_feats(bb_in, img_ids)

        if fpn2.dtype in (torch.float16, torch.bfloat16) and prompt.dtype != fpn2.dtype:
            prompt = prompt.to(dtype=fpn2.dtype)
        mem = enc(src=img_feats.copy(), src_key_padding_mask=src_kpm, src_pos=img_pos.copy(), prompt=prompt, prompt_pos=None, prompt_key_padding_mask=prompt_mask, feat_sizes=vis_sz)
        mem["spatial_shapes"]._py_hw = (int(h56), int(w56))
        if src_kpm is None:
            mem["valid_ratios"]._all_ones = True
        enc_out = {
            "encoder_hidden_states": mem["memory"], "pos_embed": mem["pos_embed"], "padding_mask": mem["padding_mask"],
            "level_start_index": mem["level_start_index"], "spatial_shapes": mem["spatial_shapes"], "valid_ratios": mem["valid_ratios"],
            "vis_feat_sizes": vis_sz, "prompt_after_enc": mem.get("memory_text", prompt), "prompt_mask": prompt_mask, "img_ids": img_ids,
        }
        out: dict[str, Any] = {"encoder_hidden_states": enc_out["encoder_hidden_states"], "_enc_out": enc_out}
        out, hs = gh._run_decoder(pos_embed=enc_out["pos_embed"], memory=enc_out["encoder_hidden_states"], src_mask=enc_out["padding_mask"], out=out, prompt=prompt, prompt_mask=prompt_mask, encoder_out=enc_out)
        out["_hs_all"] = hs[:, :, : dec.num_queries]
        if dummy_geo_out is not None:
            out["_dummy_geo"] = dummy_geo_out
        return out, hs[-1, :, : dec.num_queries]

    def decode_concept_masks(
        self, concept_fpn: list[torch.Tensor], out: dict[str, Any],
        prompt_indices: torch.Tensor | list[int] | None = None, query_indices: list[torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        enc = out["_enc_out"]
        hs_all, ehs, pa, pm, im_ids = out["_hs_all"], enc["encoder_hidden_states"], enc["prompt_after_enc"], enc["prompt_mask"], enc["img_ids"]
        if prompt_indices is not None:
            idx = torch.as_tensor(prompt_indices, dtype=torch.long, device=ehs.device)
            hs_all, ehs, pa, pm, im_ids = hs_all[:, idx], ehs[:, idx], pa[:, idx], pm[idx], im_ids[idx]
        sh = self.grounding_head.segmentation_head
        if self.training:
            return sh(backbone_feats=concept_fpn, obj_queries=hs_all, image_ids=im_ids, encoder_hidden_states=ehs, prompt=pa, prompt_mask=pm)
        if sh.cross_attend_prompt is not None:
            ehs = ehs + sh.cross_attend_prompt(query=sh.cross_attn_norm(ehs), key=pa, value=pa, key_padding_mask=pm)[0]
        inst_emb = sh.instance_seg_head(sh._embed_pixels(backbone_feats=concept_fpn, image_ids=im_ids, encoder_hidden_states=ehs))
        if query_indices is not None and not sh.aux_masks:
            hs_last = hs_all[-1]
            raw_k = max(max(1, int(q.numel())) for q in query_indices)
            max_k = next((b for b in (1, 8, 32, 64, 200) if b >= raw_k), raw_k)
            gathered = []
            for li, q_idx in enumerate(query_indices):
                qt = q_idx.to(device=hs_last.device, dtype=torch.long)
                nq = int(qt.numel())
                gathered.append(hs_last[li, :1].expand(max_k, -1) if nq == 0 else (torch.cat([hs_last[li, qt], hs_last[li, qt[:1]].expand(max_k - nq, -1)], 0) if nq < max_k else hs_last[li, qt]))
            qe = sh.mask_predictor.mask_embed(torch.stack(gathered, dim=0))
            mp = torch.bmm(qe, inst_emb.to(dtype=qe.dtype).flatten(2)).view(qe.shape[0], max_k, inst_emb.shape[-2], inst_emb.shape[-1])
            return {"pred_masks": mp, "pred_masks_list": [mp[li, : int(q.numel())] for li, q in enumerate(query_indices)]}
        return {"pred_masks": sh.mask_predictor(hs_all if sh.aux_masks else hs_all[-1], inst_emb)}

    def decode_interactive(
        self, emb2: torch.Tensor, hr_feats: list[torch.Tensor], points: tuple[torch.Tensor, torch.Tensor] | None = None,
        boxes: torch.Tensor | None = None, mask_input: torch.Tensor | None = None, multimask_output: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if boxes is not None:
            bc = boxes.reshape(-1, 2, 2)
            bl = torch.tensor([[2, 3]], dtype=torch.int64, device=boxes.device).expand(bc.shape[0], -1)
            points, boxes = ((torch.cat([bc, points[0]], 1), torch.cat([bl, points[1].long()], 1)) if points is not None else (bc, bl)), None
        no_ac = not torch.is_autocast_enabled(emb2.device.type)
        if mask_input is not None and no_ac and mask_input.dtype != emb2.dtype:
            mask_input = mask_input.to(dtype=emb2.dtype)
        sparse, dense = self.prompt_encoder(points=points, boxes=boxes, masks=mask_input)
        if no_ac:
            sparse, dense = sparse.to(dtype=emb2.dtype), dense.to(dtype=emb2.dtype)
        pe = self.prompt_encoder.get_dense_pe().to(device=emb2.device, dtype=emb2.dtype)
        low_res, iou, _, _ = self.mask_decoder(
            image_embeddings=emb2, image_pe=pe, sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
            multimask_output=multimask_output, repeat_image=(emb2.shape[0] == 1 and sparse.shape[0] > 1), high_res_features=hr_feats,
        )
        return low_res, iou


def load_student_model(ckpt_path: str | Path, repos_dir: str | Path = AUTO_REPOS_DIR, device: str = "cpu", eval_mode: bool = True) -> tuple[SAM3StudentModel, dict[str, Any]]:
    ensure_repo_paths(str(repos_dir))
    _patch_sam3_device_portability()
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ck.get("state_dict") if isinstance(ck.get("state_dict"), Mapping) else {}
    n_idx = lambda pref, pos: len({int(k.split(".")[pos]) for k in sd if k.startswith(pref)})
    model = SAM3StudentModel(
        backbone_name=str(ck.get("backbone_name", "efficientvit_l1")), img_size=int(ck.get("img_size", 896)),
        neck_variant=str(ck.get("neck_variant", "dual")),
        num_enc_layers=n_idx("grounding_head.transformer.encoder.layers.", 4) or int(ck.get("num_enc_layers", 6)),
        num_dec_layers=n_idx("grounding_head.transformer.decoder.layers.", 4) or int(ck.get("num_dec_layers", 6)),
        text_rank=int(sd["text_encoder.emb_u.weight"].shape[1]) if "text_encoder.emb_u.weight" in sd else int(ck.get("text_rank", 192)),
        text_layers=n_idx("text_encoder.transformer.resblocks.", 3) or int(ck.get("text_layers", 12)),
        text_loops=int(sd["text_encoder.loop_embed"].shape[0]) if sd.get("text_encoder.loop_embed") is not None else int(ck.get("text_loops", 1)),
        use_padding_mask=bool(ck.get("use_padding_mask", False)),
        dynamic_multimask_stability=bool(ck.get("dynamic_multimask_stability", False)), repos_dir=str(repos_dir),
    )
    model.load_state_dict(ck["state_dict"], strict=True)
    if not str(device).startswith("cuda"):
        model = model.float()
    model = model.to(device)
    return (model.eval() if eval_mode else model), ck


from predictor import (  # noqa: E402, F401
    DEFAULT_HF_REPO, DEFAULT_RELEASE_CKPT_NAME, SAM3StudentPredictor, _to_mps_optimal_dtypes, fuse_eval_conv_bn,
)
