"""Clean Standalone Dual-Head SAM 3 Student Architecture (`896²` / `1024²` Letterbox, Dual & SharedLite Pyramids).

Key design (100% standalone — zero intra-`src/` legacy module dependencies):
  1. Decoupled Concept vs. Interactive Mask Decoding (zero custom `MaskDecoder` bridge glue):
     - Concept/Exemplar path uses SAM 3's pretrained `UniversalSegmentationHead` (`PixelDecoder` + `MaskPredictor`
       + `cross_attend_prompt` + `semantic_seg_head`, `2.30M` params), decoding all 200 DETR queries in `O(1)` (`<1.5 ms`).
     - Interactive path uses pure SAM 3 `PromptEncoder` + `MaskDecoder` (`dynamic_multimask_via_stability`
       configured per checkpoint metadata, default `False`; `concat_points` `[2, 3]` box encoding).
  2. Exact Letterbox `src_key_padding_mask` inside `TransformerEncoderFusion` & `TransformerDecoder`, plus
     runtime `TransformerDecoderLayer` fused C++ SDPA (`need_weights=False`) and native AMP FFN execution.
  3. Pluggable Hierarchical Vision Trunk (`"efficientvit_l1"` `38M` or `"convnext_base_w"` `87.5M` OpenCLIP LAION-2B),
     compact `6E/4D` or `6E/6D` DETR decoder, and `6L` / `12L` rank-`192` SVD OpenCLIP text tower.
"""
from __future__ import annotations

import contextlib
import copy
import io
import os
import sys
import types
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

DEFAULT_REPOS_DIR = os.environ.get("TINYML_REPOS_DIR", "/home/harshila/tinyml_sam3/repos")
DEFAULT_DATA_DIR = os.environ.get("TINYML_DATA_DIR", "/home/harshila/orcd/pool/tinyml_sam3")

_ROOT_DIR = Path(__file__).resolve().parent.parent
AUTO_REPOS_DIR = str(_ROOT_DIR / "repos") if (_ROOT_DIR / "repos").exists() else DEFAULT_REPOS_DIR
AUTO_DATA_DIR = str(_ROOT_DIR) if (_ROOT_DIR / "datasets").exists() else DEFAULT_DATA_DIR

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

BACKBONE_CHANNELS: dict[str, tuple[int, int, int, int, int]] = {
    "efficientvit_l1": (32, 64, 128, 256, 512),
    "convnext_base_w": (0, 128, 256, 512, 1024),
}

NECK_VARIANTS: tuple[str, ...] = ("dual", "shared_lite")
VISUAL_PROMPT_TOKENS: tuple[int, int, int] = (49406, 7195, 49407)


def ensure_repo_paths(repos_dir: str | Path = AUTO_REPOS_DIR) -> None:
    """Register `efficientvit` and `sam3` repo paths and lightweight `triton`/`onnx` shims when absent."""
    try:
        import triton  # noqa: F401
    except ImportError:
        if "triton" not in sys.modules:
            tl_mod = types.ModuleType("triton.language")
            tl_mod.constexpr = int  # type: ignore[attr-defined]
            tr_mod = types.ModuleType("triton")
            tr_mod.jit = lambda fn=None, **_kw: (fn if fn is not None else (lambda f: f))  # type: ignore[attr-defined]
            tr_mod.autotune = lambda **_kw: (lambda f: f)  # type: ignore[attr-defined]
            tr_mod.heuristics = lambda *_a, **_kw: (lambda f: f)  # type: ignore[attr-defined]
            tr_mod.Config = lambda *_a, **_kw: None  # type: ignore[attr-defined]
            tr_mod.cdiv = lambda x, y: (x + y - 1) // y  # type: ignore[attr-defined]
            tr_mod.next_power_of_2 = lambda n: 1 << (max(1, n) - 1).bit_length()  # type: ignore[attr-defined]
            tr_mod.language = tl_mod  # type: ignore[attr-defined]
            sys.modules["triton"] = tr_mod
            sys.modules["triton.language"] = tl_mod

    try:
        import onnx  # noqa: F401
    except Exception:
        if "onnx" not in sys.modules:
            sys.modules["onnx"] = types.ModuleType("onnx")

    repos_path = Path(repos_dir)
    for sub in ("efficientvit", "sam3"):
        p = str(repos_path / sub)
        if p not in sys.path:
            sys.path.insert(0, p)


def reset_leaked_cuda_autocast() -> None:
    """Unwind any leaked global `torch.autocast('cuda').__enter__()` from SAM 3 imports/builders."""
    def _nesting() -> int:
        n1 = torch.autocast_increment_nesting()
        torch.autocast_decrement_nesting()
        return n1 - 1

    while _nesting() > 0:
        torch.autocast_decrement_nesting()
    if torch.cuda.is_available():
        torch.set_autocast_enabled("cuda", False)
    torch.set_autocast_enabled("cpu", False)
    torch.set_autocast_cache_enabled(True)
    torch.clear_autocast_cache()
    if torch.cuda.is_available():
        assert not torch.is_autocast_enabled("cuda"), "Failed to clear leaked CUDA autocast!"


def cuda_supports_hw_bf16() -> bool:
    """Return True only on Ampere+ (`sm_80+`) GPUs with native BF16 Tensor Cores.

    PyTorch 2.6+ defaults `torch.cuda.is_bf16_supported(including_emulation=True)` to True on Volta
    (`sm_70`), which crashes ConvNeXt 7x7 depthwise convs in cuDNN 9 and disables native FP16 Tensor Cores.
    """
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


class LazyZipReader:
    """Process-safe lazy ZipFile reader (opens one handle per PID for multi-worker DataLoaders)."""

    def __init__(self, zip_path: str | Path):
        self.zip_path = str(zip_path)
        self._zf: zipfile.ZipFile | None = None
        self._pid: int | None = None

    def _get_zf(self) -> zipfile.ZipFile:
        pid = os.getpid()
        if self._zf is None or self._pid != pid:
            if self._zf is not None:
                with contextlib.suppress(Exception):
                    self._zf.close()
            self._zf = zipfile.ZipFile(self.zip_path, "r")
            self._pid = pid
        return self._zf

    def namelist(self) -> list[str]:
        return self._get_zf().namelist()

    def read_rgb(self, member: str) -> np.ndarray:
        raw = self._get_zf().read(member)
        with Image.open(io.BytesIO(raw)) as im:
            return np.array(im.convert("RGB"), dtype=np.uint8)

    def read_mask(self, member: str) -> np.ndarray:
        raw = self._get_zf().read(member)
        with Image.open(io.BytesIO(raw)) as im:
            arr = np.array(im.convert("L"), dtype=np.uint8)
        return arr > 127


def _patch_sam3_device_portability() -> None:
    """Patch SAM 3 RoIAlign portability, half-precision DETR encoder/decoder + caches, and eval SDPA fast-path."""
    import torchvision
    from sam3.model.box_ops import box_cxcywh_to_xyxy
    from sam3.model.decoder import TransformerDecoder, TransformerDecoderLayer
    from sam3.model.encoder import TransformerEncoderFusion, TransformerEncoderLayer, pool_text_feat
    from sam3.model.geometry_encoders import SequenceGeometryEncoder
    from sam3.model.model_misc import AttentionType, MultiheadAttention, gen_sineembed_for_position, inverse_sigmoid

    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)

    if not getattr(SequenceGeometryEncoder, "_portable_patched", False):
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

    if not getattr(MultiheadAttention, "_eval_sdpa_patched", False):
        MultiheadAttention._orig_forward = MultiheadAttention.forward

        def _fast_mha_forward(
            self,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            key_padding_mask: torch.Tensor | None = None,
            need_weights: bool = False,
            attn_mask: torch.Tensor | None = None,
            average_attn_weights: bool = True,
            attn_bias: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            if (
                not self.training
                and not need_weights
                and query.dim() == 3
                and self.attn_type == AttentionType.Vanilla
                and self.bias_k is None
                and self.bias_v is None
                and not self.add_zero_attn
                and not self.use_fa3
            ):
                num_heads = self.num_heads
                head_dim = self.head_dim
                embed_dim = self.embed_dim
                if self._qkv_same_embed_dim:
                    q, k, v = F._in_projection_packed(query, key, value, self.in_proj_weight, self.in_proj_bias)
                else:
                    if self.in_proj_bias is None:
                        b_q = b_k = b_v = None
                    else:
                        b_q, b_k, b_v = self.in_proj_bias.chunk(3)
                    q, k, v = F._in_projection(
                        query, key, value, self.q_proj_weight, self.k_proj_weight, self.v_proj_weight, b_q, b_k, b_v
                    )

                if self.batch_first:
                    bsz, tgt_len, _ = q.shape
                    src_len = k.shape[1]
                    q = q.reshape(bsz, tgt_len, num_heads, head_dim).transpose(1, 2)
                    k = k.reshape(bsz, src_len, num_heads, head_dim).transpose(1, 2)
                    v = v.reshape(bsz, src_len, num_heads, head_dim).transpose(1, 2)
                else:
                    tgt_len, bsz, _ = q.shape
                    src_len = k.shape[0]
                    q = q.contiguous().view(tgt_len, bsz, num_heads, head_dim).permute(1, 2, 0, 3)
                    k = k.contiguous().view(src_len, bsz, num_heads, head_dim).permute(1, 2, 0, 3)
                    v = v.contiguous().view(src_len, bsz, num_heads, head_dim).permute(1, 2, 0, 3)

                q_dt = q.dtype
                if attn_mask is not None:
                    if attn_mask.dtype == torch.uint8:
                        attn_mask = attn_mask.to(torch.bool)
                    if attn_mask.dim() == 2:
                        attn_mask = attn_mask.view(1, 1, tgt_len, src_len)
                    elif attn_mask.dim() == 3:
                        if attn_mask.size(0) == 1:
                            attn_mask = attn_mask.unsqueeze(0)
                        else:
                            attn_mask = attn_mask.view(bsz, num_heads, tgt_len, src_len)
                    else:
                        raise RuntimeError(f"attn_mask's dimension {attn_mask.dim()} is not supported")

                if key_padding_mask is not None:
                    if key_padding_mask.dtype == torch.bool:
                        kpm = key_padding_mask.view(bsz, 1, 1, src_len)
                        if attn_mask is None:
                            attn_mask = torch.zeros((bsz, 1, 1, src_len), dtype=q_dt, device=q.device).masked_fill_(
                                kpm, float("-inf")
                            )
                        elif attn_mask.dtype == torch.bool:
                            attn_mask = attn_mask.logical_or(kpm)
                        else:
                            attn_mask = attn_mask.to(dtype=q_dt).masked_fill(kpm, float("-inf"))
                    else:
                        kpm_f = key_padding_mask.to(dtype=q_dt).view(bsz, 1, 1, src_len)
                        attn_mask = kpm_f if attn_mask is None else (attn_mask.to(dtype=q_dt) + kpm_f)

                if attn_mask is not None:
                    if attn_mask.dtype == torch.bool:
                        attn_mask = torch.zeros_like(attn_mask, dtype=q_dt).masked_fill_(attn_mask, float("-inf"))
                    elif attn_mask.dtype != q_dt:
                        attn_mask = attn_mask.to(dtype=q_dt)

                if attn_bias is not None:
                    bias_q = attn_bias.to(dtype=q_dt)
                    attn_mask = bias_q if attn_mask is None else (attn_mask + bias_q)

                attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask, 0.0, False)
                if self.batch_first:
                    attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, tgt_len, embed_dim)
                else:
                    attn_out = attn_out.permute(2, 0, 1, 3).contiguous().view(tgt_len, bsz, embed_dim)
                return F.linear(attn_out, self.out_proj.weight, self.out_proj.bias), None

            return MultiheadAttention._orig_forward(
                self,
                query,
                key,
                value,
                key_padding_mask=key_padding_mask,
                need_weights=need_weights,
                attn_mask=attn_mask,
                average_attn_weights=average_attn_weights,
                attn_bias=attn_bias,
            )

        MultiheadAttention.forward = _fast_mha_forward
        MultiheadAttention._eval_sdpa_patched = True

    if not getattr(TransformerDecoderLayer, "_sdpa_amp_patched", False):
        TransformerDecoderLayer._orig_forward_ffn = TransformerDecoderLayer.forward_ffn
        TransformerDecoderLayer._orig_forward = TransformerDecoderLayer.forward

        def _fast_decoder_layer_ffn(self, tgt: torch.Tensor) -> torch.Tensor:
            in_dt = tgt.dtype
            tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
            tgt = tgt + self.dropout4(tgt2)
            out = self.norm3(tgt)
            return out.to(dtype=in_dt) if (in_dt in (torch.float16, torch.bfloat16) and out.dtype != in_dt) else out

        def _fast_decoder_layer_forward(
            self,
            tgt: torch.Tensor | None,
            tgt_query_pos: torch.Tensor | None = None,
            tgt_query_sine_embed: torch.Tensor | None = None,
            tgt_key_padding_mask: torch.Tensor | None = None,
            tgt_reference_points: torch.Tensor | None = None,
            memory_text: torch.Tensor | None = None,
            text_attention_mask: torch.Tensor | None = None,
            memory: torch.Tensor | None = None,
            memory_key_padding_mask: torch.Tensor | None = None,
            memory_level_start_index: torch.Tensor | None = None,
            memory_spatial_shapes: torch.Tensor | None = None,
            memory_pos: torch.Tensor | None = None,
            self_attn_mask: torch.Tensor | None = None,
            cross_attn_mask: torch.Tensor | None = None,
            dac: bool = False,
            dac_use_selfatt_ln: bool = True,
            presence_token: torch.Tensor | None = None,
            identity: float = 0.0,
            **kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            assert tgt is not None
            half_dt = memory.dtype if (memory is not None and memory.dtype in (torch.float16, torch.bfloat16)) else None
            if half_dt is not None:
                if tgt.dtype != half_dt:
                    tgt = tgt.to(dtype=half_dt)
                if presence_token is not None and presence_token.dtype != half_dt:
                    presence_token = presence_token.to(dtype=half_dt)
                if tgt_query_pos is not None and tgt_query_pos.dtype != half_dt:
                    tgt_query_pos = tgt_query_pos.to(dtype=half_dt)
                if cross_attn_mask is not None and cross_attn_mask.is_floating_point() and cross_attn_mask.dtype != half_dt:
                    cross_attn_mask = cross_attn_mask.to(dtype=half_dt)
                if memory_text is not None and memory_text.is_floating_point() and memory_text.dtype != half_dt:
                    memory_text = memory_text.to(dtype=half_dt)
                if memory_pos is not None and memory_pos.is_floating_point() and memory_pos.dtype != half_dt:
                    memory_pos = memory_pos.to(dtype=half_dt)

            if self.self_attn is not None:
                if dac:
                    assert tgt.shape[0] % 2 == 0
                    num_o2o_queries = tgt.shape[0] // 2
                    tgt_o2o = tgt[:num_o2o_queries]
                    tgt_query_pos_o2o = tgt_query_pos[:num_o2o_queries] if tgt_query_pos is not None else None
                    tgt_o2m = tgt[num_o2o_queries:]
                else:
                    tgt_o2o = tgt
                    tgt_query_pos_o2o = tgt_query_pos

                if presence_token is not None:
                    tgt_o2o = torch.cat([presence_token, tgt_o2o], dim=0)
                    if tgt_query_pos_o2o is not None:
                        tgt_query_pos_o2o = torch.cat([torch.zeros_like(presence_token), tgt_query_pos_o2o], dim=0)
                    if tgt_query_pos is not None:
                        tgt_query_pos = torch.cat([torch.zeros_like(presence_token), tgt_query_pos], dim=0)

                q = k = self.with_pos_embed(tgt_o2o, tgt_query_pos_o2o)
                tgt2 = self.self_attn(q, k, tgt_o2o, attn_mask=self_attn_mask, need_weights=False)[0]
                tgt_o2o = tgt_o2o + self.dropout2(tgt2)
                if dac:
                    if not dac_use_selfatt_ln:
                        tgt_o2o = self.norm2(tgt_o2o)
                    tgt = torch.cat((tgt_o2o, tgt_o2m), dim=0)
                    if dac_use_selfatt_ln:
                        tgt = self.norm2(tgt)
                else:
                    tgt = self.norm2(tgt_o2o)
                if half_dt is not None and tgt.dtype != half_dt:
                    tgt = tgt.to(dtype=half_dt)

            if self.use_text_cross_attention:
                tgt2 = self.ca_text(
                    self.with_pos_embed(tgt, tgt_query_pos),
                    memory_text,
                    memory_text,
                    key_padding_mask=text_attention_mask,
                    need_weights=False,
                )[0]
                tgt = tgt + self.catext_dropout(tgt2)
                tgt = self.catext_norm(tgt)
                if half_dt is not None and tgt.dtype != half_dt:
                    tgt = tgt.to(dtype=half_dt)

            if presence_token is not None and cross_attn_mask is not None:
                presence_token_mask = torch.zeros_like(cross_attn_mask[:, :1, :])
                cross_attn_mask = torch.cat([presence_token_mask, cross_attn_mask], dim=1)

            tgt2 = self.cross_attn(
                query=self.with_pos_embed(tgt, tgt_query_pos),
                key=self.with_pos_embed(memory, memory_pos),
                value=memory,
                attn_mask=cross_attn_mask,
                key_padding_mask=(
                    memory_key_padding_mask.transpose(0, 1)
                    if memory_key_padding_mask is not None
                    else None
                ),
            )[0]
            tgt = tgt + self.dropout1(tgt2)
            tgt = self.norm1(tgt)
            if half_dt is not None and tgt.dtype != half_dt:
                tgt = tgt.to(dtype=half_dt)
            tgt = self.forward_ffn(tgt)

            presence_token_out = None
            if presence_token is not None:
                presence_token_out = tgt[:1]
                tgt = tgt[1:]
            return tgt, presence_token_out

        TransformerDecoderLayer.forward_ffn = _fast_decoder_layer_ffn
        TransformerDecoderLayer.forward = _fast_decoder_layer_forward
        TransformerDecoderLayer._sdpa_amp_patched = True

    if not getattr(TransformerDecoder, "_layer0_rpb_patched", False):
        TransformerDecoder._orig_forward = TransformerDecoder.forward

        def _fast_decoder_forward(
            self, tgt: torch.Tensor, memory: torch.Tensor, tgt_mask: torch.Tensor | None = None,
            memory_mask: torch.Tensor | None = None, tgt_key_padding_mask: torch.Tensor | None = None,
            memory_key_padding_mask: torch.Tensor | None = None, pos: torch.Tensor | None = None,
            reference_boxes: torch.Tensor | None = None, level_start_index: torch.Tensor | None = None,
            spatial_shapes: torch.Tensor | None = None, valid_ratios: torch.Tensor | None = None,
            memory_text: torch.Tensor | None = None, text_attention_mask: torch.Tensor | None = None,
            apply_dac: bool | None = None, is_instance_prompt: bool = False,
            decoder_extra_kwargs: dict[str, Any] | None = None, obj_roi_memory_feat: Any = None,
            obj_roi_memory_mask: Any = None, box_head_trk: Any = None,
        ):
            if self.compilable_cord_cache is not None and self.compilable_cord_cache[0].device != memory.device:
                self.compilable_cord_cache = None
                self.compilable_stored_size = None
                if isinstance(getattr(self, "coord_cache", None), dict):
                    self.coord_cache.clear()

            eff_dac = apply_dac if apply_dac is not None else self.dac
            if self.training or not self.box_refine or eff_dac or box_head_trk is not None:
                return TransformerDecoder._orig_forward(
                    self, tgt=tgt, memory=memory, tgt_mask=tgt_mask, memory_mask=memory_mask,
                    tgt_key_padding_mask=tgt_key_padding_mask, memory_key_padding_mask=memory_key_padding_mask,
                    pos=pos, reference_boxes=reference_boxes, level_start_index=level_start_index,
                    spatial_shapes=spatial_shapes, valid_ratios=valid_ratios, memory_text=memory_text,
                    text_attention_mask=text_attention_mask, apply_dac=apply_dac,
                    is_instance_prompt=is_instance_prompt, decoder_extra_kwargs=decoder_extra_kwargs,
                    obj_roi_memory_feat=obj_roi_memory_feat, obj_roi_memory_mask=obj_roi_memory_mask,
                    box_head_trk=box_head_trk,
                )

            if memory_mask is not None:
                assert self.boxRPB == "none", "inputting a memory_mask in the presence of boxRPB is unexpected"

            bs = tgt.shape[1]
            if reference_boxes is None:
                starts_from_ref_weight = True
                reference_boxes = self.reference_points.weight.unsqueeze(1).repeat(1, bs, 1).sigmoid()
            else:
                ref0 = self.reference_points.weight.unsqueeze(1).sigmoid()
                starts_from_ref_weight = (
                    reference_boxes.shape == (ref0.shape[0], bs, 4)
                    and reference_boxes.device == ref0.device
                    and float((reference_boxes - ref0).abs().max().item()) == 0.0
                )
            intermediate_ref_boxes = [reference_boxes]

            hw_py: tuple[int, int] | None = None
            if spatial_shapes is not None and spatial_shapes.shape[0] == 1:
                hw_py = getattr(spatial_shapes, "_py_hw", None)
                if hw_py is None:
                    hw_py = (int(spatial_shapes[0, 0]), int(spatial_shapes[0, 1]))
                    spatial_shapes._py_hw = hw_py

            vr_cat: torch.Tensor | None = None
            vr_is_unit = memory_key_padding_mask is None and (
                valid_ratios is None
                or getattr(valid_ratios, "_all_ones", False)
                or valid_ratios.is_cuda
                or bool((valid_ratios == 1).all())
            )

            output = tgt
            has_pres = self.presence_token is not None and is_instance_prompt is False
            presence_out = self.presence_token.weight[None].expand(1, bs, -1) if has_pres else None
            box_head = (
                self.instance_bbox_embed
                if (is_instance_prompt and self.instance_bbox_embed is not None)
                else self.bbox_embed
            )
            out_norm = self.instance_norm if (is_instance_prompt and self.instance_norm is not None) else self.norm

            intermediate: list[torch.Tensor] = []
            intermediate_presence_logits: list[torch.Tensor] = []
            presence_feats = None
            extra_kw = decoder_extra_kwargs or {}
            n_layers = len(self.layers)

            for layer_idx, layer in enumerate(self.layers):
                if layer_idx == 0 and starts_from_ref_weight and hw_py is not None:
                    cache_dt = memory.dtype if memory.dtype in (torch.float16, torch.bfloat16) else torch.float32
                    rpb_cache = getattr(self, "_layer0_rpb_cache", None)
                    if rpb_cache is None:
                        rpb_cache = {}
                        self._layer0_rpb_cache = rpb_cache
                    cache_key = (hw_py[0], hw_py[1], memory.device, cache_dt)
                    if cache_key not in rpb_cache:
                        ref_b1 = self.reference_points.weight.unsqueeze(1).sigmoid()
                        q_pos_0 = self.ref_point_head(gen_sineembed_for_position(ref_b1, self.d_model))
                        if cache_dt in (torch.float16, torch.bfloat16) and q_pos_0.dtype != cache_dt:
                            q_pos_0 = q_pos_0.to(dtype=cache_dt)
                        if self.boxRPB != "none":
                            rpb_0_b1 = self._get_rpb_matrix(ref_b1, hw_py)
                            if cache_dt in (torch.float16, torch.bfloat16) and rpb_0_b1.dtype != cache_dt:
                                rpb_0_b1 = rpb_0_b1.to(dtype=cache_dt)
                            rpb_0_b1 = rpb_0_b1.detach()
                        else:
                            rpb_0_b1 = None
                        rpb_cache[cache_key] = (q_pos_0.detach(), rpb_0_b1)
                    q_pos_0, rpb_0_b1 = rpb_cache[cache_key]
                    if vr_is_unit:
                        reference_points_input = query_sine_embed = None
                        query_pos = q_pos_0.expand(-1, bs, -1)
                    else:
                        if vr_cat is None:
                            vr_cat = torch.cat([valid_ratios, valid_ratios], -1)[None, :]
                        reference_points_input = reference_boxes[:, :, None] * vr_cat
                        query_sine_embed = gen_sineembed_for_position(reference_points_input[:, :, 0, :], self.d_model)
                        query_pos = self.ref_point_head(query_sine_embed)
                    if rpb_0_b1 is not None:
                        memory_mask = (
                            rpb_0_b1.squeeze(0)
                            if bs == 1
                            else rpb_0_b1.expand(bs, -1, -1, -1).reshape(
                                bs * rpb_0_b1.shape[1], rpb_0_b1.shape[2], rpb_0_b1.shape[3]
                            )
                        )
                else:
                    if vr_cat is None:
                        vr_cat = torch.cat([valid_ratios, valid_ratios], -1)[None, :]
                    reference_points_input = reference_boxes[:, :, None] * vr_cat
                    query_sine_embed = gen_sineembed_for_position(reference_points_input[:, :, 0, :], self.d_model)
                    query_pos = self.ref_point_head(query_sine_embed)
                    if self.boxRPB != "none" and reference_boxes is not None:
                        assert spatial_shapes is not None and spatial_shapes.shape[0] == 1
                        rpb_hw = hw_py if hw_py is not None else (spatial_shapes[0, 0], spatial_shapes[0, 1])
                        memory_mask = self._get_rpb_matrix(reference_boxes, rpb_hw).flatten(0, 1)

                output, presence_out = layer(
                    tgt=output, tgt_query_pos=query_pos, tgt_query_sine_embed=query_sine_embed,
                    tgt_key_padding_mask=tgt_key_padding_mask, tgt_reference_points=reference_points_input,
                    memory_text=memory_text, text_attention_mask=text_attention_mask, memory=memory,
                    memory_key_padding_mask=memory_key_padding_mask, memory_level_start_index=level_start_index,
                    memory_spatial_shapes=spatial_shapes, memory_pos=pos, self_attn_mask=tgt_mask,
                    cross_attn_mask=memory_mask, dac=False, dac_use_selfatt_ln=self.dac_use_selfatt_ln,
                    presence_token=presence_out, **extra_kw, obj_roi_memory_feat=obj_roi_memory_feat,
                    obj_roi_memory_mask=obj_roi_memory_mask,
                )

                reference_before_sigmoid = inverse_sigmoid(reference_boxes)
                normed_out = out_norm(output)
                delta_unsig = box_head(normed_out if self.use_normed_output_consistently else output)
                new_reference_points = (delta_unsig + reference_before_sigmoid).sigmoid()
                reference_boxes = new_reference_points.detach()
                if layer_idx != n_layers - 1:
                    intermediate_ref_boxes.append(new_reference_points)

                intermediate.append(normed_out)
                if has_pres:
                    layer_pres = self.presence_token_head(self.presence_token_out_norm(presence_out)).squeeze(-1)
                    if self.clamp_presence_logits:
                        layer_pres.clamp(min=-self.clamp_presence_logit_max_val, max=self.clamp_presence_logit_max_val)
                    intermediate_presence_logits.append(layer_pres)
                    presence_feats = presence_out.clone()

            return (
                torch.stack(intermediate),
                torch.stack(intermediate_ref_boxes),
                torch.stack(intermediate_presence_logits) if has_pres else None,
                presence_feats,
            )

        TransformerDecoder.forward = _fast_decoder_forward
        TransformerDecoder._layer0_rpb_patched = True

    if not getattr(TransformerEncoderLayer, "_sdpa_amp_patched", False):
        TransformerEncoderLayer._orig_forward = TransformerEncoderLayer.forward

        def _fast_encoder_layer_forward(
            self,
            tgt: torch.Tensor,
            memory: torch.Tensor,
            dac: bool = False,
            tgt_mask: torch.Tensor | None = None,
            memory_mask: torch.Tensor | None = None,
            tgt_key_padding_mask: torch.Tensor | None = None,
            memory_key_padding_mask: torch.Tensor | None = None,
            pos: torch.Tensor | None = None,
            query_pos: torch.Tensor | None = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            if self.training or kwargs:
                return TransformerEncoderLayer._orig_forward(
                    self,
                    tgt,
                    memory,
                    dac=dac,
                    tgt_mask=tgt_mask,
                    memory_mask=memory_mask,
                    tgt_key_padding_mask=tgt_key_padding_mask,
                    memory_key_padding_mask=memory_key_padding_mask,
                    pos=pos,
                    query_pos=query_pos,
                    **kwargs,
                )

            half_dt = tgt.dtype if tgt.dtype in (torch.float16, torch.bfloat16) else None
            if half_dt is not None:
                if memory.dtype != half_dt:
                    memory = memory.to(dtype=half_dt)
                if query_pos is not None and query_pos.dtype != half_dt:
                    query_pos = query_pos.to(dtype=half_dt)
                if pos is not None and pos.dtype != half_dt:
                    pos = pos.to(dtype=half_dt)
                if tgt_mask is not None and tgt_mask.is_floating_point() and tgt_mask.dtype != half_dt:
                    tgt_mask = tgt_mask.to(dtype=half_dt)
                if memory_mask is not None and memory_mask.is_floating_point() and memory_mask.dtype != half_dt:
                    memory_mask = memory_mask.to(dtype=half_dt)

            if self.pre_norm:
                if dac:
                    assert tgt.shape[0] % 2 == 0
                    half_q = tgt.shape[0] // 2
                    other_tgt = tgt[half_q:]
                    tgt = tgt[:half_q]
                tgt2 = self.norm1(tgt)
                if half_dt is not None and tgt2.dtype != half_dt:
                    tgt2 = tgt2.to(dtype=half_dt)
                q = k = (tgt2 + query_pos) if (self.pos_enc_at_attn and query_pos is not None) else tgt2
                tgt2 = self.self_attn(
                    q, k, value=tgt2, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask, need_weights=False
                )[0]
                if half_dt is not None and tgt2.dtype != half_dt:
                    tgt2 = tgt2.to(dtype=half_dt)
                tgt = tgt + tgt2
                if dac:
                    tgt = torch.cat((tgt, other_tgt), dim=0)

                tgt2 = self.norm2(tgt)
                if half_dt is not None and tgt2.dtype != half_dt:
                    tgt2 = tgt2.to(dtype=half_dt)
                ca_q = (tgt2 + query_pos) if (self.pos_enc_at_cross_attn_queries and query_pos is not None) else tgt2
                ca_k = (memory + pos) if (self.pos_enc_at_cross_attn_keys and pos is not None) else memory
                tgt2 = self.cross_attn_image(
                    query=ca_q,
                    key=ca_k,
                    value=memory,
                    attn_mask=memory_mask,
                    key_padding_mask=memory_key_padding_mask,
                    need_weights=False,
                )[0]
                if half_dt is not None and tgt2.dtype != half_dt:
                    tgt2 = tgt2.to(dtype=half_dt)
                tgt = tgt + tgt2

                tgt2 = self.norm3(tgt)
                if half_dt is not None and tgt2.dtype != half_dt:
                    tgt2 = tgt2.to(dtype=half_dt)
                tgt2 = self.linear2(self.activation(self.linear1(tgt2)))
                if half_dt is not None and tgt2.dtype != half_dt:
                    tgt2 = tgt2.to(dtype=half_dt)
                return tgt + tgt2

            q = k = (tgt + query_pos) if (self.pos_enc_at_attn and query_pos is not None) else tgt
            tgt2 = self.self_attn(
                q, k, value=tgt, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask, need_weights=False
            )[0]
            if half_dt is not None and tgt2.dtype != half_dt:
                tgt2 = tgt2.to(dtype=half_dt)
            tgt = self.norm1(tgt + tgt2)
            if half_dt is not None and tgt.dtype != half_dt:
                tgt = tgt.to(dtype=half_dt)

            ca_q = (tgt + query_pos) if (self.pos_enc_at_cross_attn_queries and query_pos is not None) else tgt
            ca_k = (memory + pos) if (self.pos_enc_at_cross_attn_keys and pos is not None) else memory
            tgt2 = self.cross_attn_image(
                query=ca_q,
                key=ca_k,
                value=memory,
                attn_mask=memory_mask,
                key_padding_mask=memory_key_padding_mask,
                need_weights=False,
            )[0]
            if half_dt is not None and tgt2.dtype != half_dt:
                tgt2 = tgt2.to(dtype=half_dt)
            tgt = self.norm2(tgt + tgt2)
            if half_dt is not None and tgt.dtype != half_dt:
                tgt = tgt.to(dtype=half_dt)

            tgt2 = self.linear2(self.activation(self.linear1(tgt)))
            if half_dt is not None and tgt2.dtype != half_dt:
                tgt2 = tgt2.to(dtype=half_dt)
            tgt = self.norm3(tgt + tgt2)
            if half_dt is not None and tgt.dtype != half_dt:
                tgt = tgt.to(dtype=half_dt)
            return tgt

        TransformerEncoderLayer.forward = _fast_encoder_layer_forward
        TransformerEncoderLayer._sdpa_amp_patched = True

    if not getattr(TransformerEncoderFusion, "_fast_eval_patched", False):
        TransformerEncoderFusion._orig_forward = TransformerEncoderFusion.forward
        TransformerEncoderFusion._orig_apply = TransformerEncoderFusion._apply

        def _fast_encoder_fusion_apply(self, fn, recurse: bool = True):
            out = TransformerEncoderFusion._orig_apply(self, fn, recurse=recurse)
            cache = getattr(self, "_enc_meta_cache", None)
            if isinstance(cache, dict):
                cache.clear()
            return out

        def _fast_encoder_fusion_forward(
            self,
            src: list[torch.Tensor],
            prompt: torch.Tensor,
            src_key_padding_mask: list[torch.Tensor] | None = None,
            src_pos: list[torch.Tensor] | None = None,
            prompt_key_padding_mask: torch.Tensor | None = None,
            prompt_pos: torch.Tensor | None = None,
            feat_sizes: list[tuple[int, int]] | None = None,
            encoder_extra_kwargs: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            if (
                self.training
                or len(src) != 1
                or self.num_feature_levels != 1
                or src_key_padding_mask is not None
                or src_pos is None
                or len(src_pos) != 1
                or encoder_extra_kwargs is not None
            ):
                return TransformerEncoderFusion._orig_forward(
                    self,
                    src=src,
                    prompt=prompt,
                    src_key_padding_mask=src_key_padding_mask,
                    src_pos=src_pos,
                    prompt_key_padding_mask=prompt_key_padding_mask,
                    prompt_pos=prompt_pos,
                    feat_sizes=feat_sizes,
                    encoder_extra_kwargs=encoder_extra_kwargs,
                )

            s0 = src[0]
            p0 = src_pos[0]
            if feat_sizes is not None:
                assert len(feat_sizes) == 1
                h_i, w_i = int(feat_sizes[0][0]), int(feat_sizes[0][1])
                bs = int(s0.shape[1])
                src_flatten = s0.transpose(0, 1)
                lvl_pos_embed_flatten = p0.transpose(0, 1)
            else:
                assert s0.dim() == 4, "expected (bs, c, h, w) tensor when feat_sizes is None"
                bs, _, h_i, w_i = int(s0.shape[0]), int(s0.shape[1]), int(s0.shape[2]), int(s0.shape[3])
                src_flatten = s0.flatten(2).transpose(1, 2)
                lvl_pos_embed_flatten = p0.flatten(2).transpose(1, 2)

            if self.level_embed is not None:
                lvl_pos_embed_flatten = lvl_pos_embed_flatten + self.level_embed[0].view(1, 1, -1).to(
                    dtype=lvl_pos_embed_flatten.dtype
                )

            if self.add_pooled_text_to_img_feat:
                pooled_text = pool_text_feat(prompt, prompt_key_padding_mask, self.pool_text_with_mask)
                proj_dt = self.text_pooling_proj.weight.dtype
                if not torch.is_autocast_enabled(pooled_text.device.type) and pooled_text.dtype != proj_dt:
                    pooled_text = pooled_text.to(dtype=proj_dt)
                pooled_text = self.text_pooling_proj(pooled_text).to(dtype=src_flatten.dtype)
                src_flatten = src_flatten + pooled_text.unsqueeze(1)

            dev = src_flatten.device
            meta_cache = getattr(self, "_enc_meta_cache", None)
            if meta_cache is None:
                meta_cache = {}
                self._enc_meta_cache = meta_cache
            meta_key = (h_i, w_i, bs, dev)
            meta = meta_cache.get(meta_key)
            if meta is None:
                spatial_shapes = torch.tensor([(h_i, w_i)], dtype=torch.long, device=dev)
                spatial_shapes._py_hw = (h_i, w_i)
                level_start_index = torch.zeros((1,), dtype=torch.long, device=dev)
                valid_ratios = torch.ones((bs, 1, 2), dtype=torch.float32, device=dev)
                valid_ratios._all_ones = True
                meta = (spatial_shapes, level_start_index, valid_ratios)
                meta_cache[meta_key] = meta
            spatial_shapes, level_start_index, valid_ratios = meta

            prompt_b = prompt.transpose(0, 1)
            if src_flatten.dtype in (torch.float16, torch.bfloat16):
                if prompt_b.dtype != src_flatten.dtype:
                    prompt_b = prompt_b.to(dtype=src_flatten.dtype)
                q_pos = (
                    lvl_pos_embed_flatten.to(dtype=src_flatten.dtype)
                    if lvl_pos_embed_flatten.dtype != src_flatten.dtype
                    else lvl_pos_embed_flatten
                )
            else:
                q_pos = lvl_pos_embed_flatten

            output = src_flatten
            for layer in self.layers:
                output = layer(
                    tgt=output,
                    memory=prompt_b,
                    tgt_key_padding_mask=None,
                    memory_key_padding_mask=prompt_key_padding_mask,
                    query_pos=q_pos,
                )

            return {
                "memory": output.transpose(0, 1),
                "padding_mask": None,
                "pos_embed": lvl_pos_embed_flatten.transpose(0, 1),
                "memory_text": prompt,
                "level_start_index": level_start_index,
                "spatial_shapes": spatial_shapes,
                "valid_ratios": valid_ratios,
            }

        TransformerEncoderFusion._apply = _fast_encoder_fusion_apply
        TransformerEncoderFusion.forward = _fast_encoder_fusion_forward
        TransformerEncoderFusion._fast_eval_patched = True


def _patch_decoder_layers_on_module(module: nn.Module) -> None:
    """Ensure every SAM 3 encoder/decoder/attention submodule on `module` dispatches to patched fast methods."""
    _patch_sam3_device_portability()
    from sam3.model.decoder import TransformerDecoder, TransformerDecoderLayer
    from sam3.model.encoder import TransformerEncoderFusion, TransformerEncoderLayer
    from sam3.model.model_misc import MultiheadAttention

    for sub in module.modules():
        if isinstance(sub, TransformerDecoderLayer):
            sub.__dict__.pop("forward", None)
            sub.__dict__.pop("forward_ffn", None)
        elif isinstance(sub, (TransformerDecoder, TransformerEncoderFusion, TransformerEncoderLayer, MultiheadAttention)):
            sub.__dict__.pop("forward", None)


def build_sam3_tokenizer(repos_dir: str | Path = AUTO_REPOS_DIR) -> Any:
    """Build SAM 3's exact BPE `SimpleTokenizer` directly from `sam3/assets` without loading `sam3.pt`."""
    ensure_repo_paths(str(repos_dir))
    import sam3 as _sam3_pkg
    from sam3.model.tokenizer_ve import SimpleTokenizer

    bpe_path = Path(_sam3_pkg.__file__).resolve().parent / "assets" / "bpe_simple_vocab_16e6.txt.gz"
    return SimpleTokenizer(bpe_path=str(bpe_path))


def letterbox_rgb(
    rgb: np.ndarray,
    img_size: int = 896,
) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
    """Resize aspect-preservingly so `max(h, w) == img_size` and zero-pad bottom/right to `(img_size, img_size)`."""
    h, w = rgb.shape[:2]
    scale = float(img_size) / float(max(h, w))
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
    canvas = np.zeros((img_size, img_size, 3), dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas, (nh, nw), (h, w)


def preprocess_letterbox(
    rgb: np.ndarray,
    img_size: int = 896,
) -> tuple[torch.Tensor, tuple[int, int], tuple[int, int]]:
    """Resize aspect-preservingly so `max(h, w) == img_size`, ImageNet-normalize, and zero-pad bottom/right."""
    h, w = rgb.shape[:2]
    scale = float(img_size) / float(max(h, w))
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    if not rgb.flags.writeable:
        rgb = np.ascontiguousarray(rgb)
    t = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)
    t = F.interpolate(t.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False).squeeze(0)
    t = TF.normalize(t, IMAGENET_MEAN, IMAGENET_STD)
    pad_b, pad_r = img_size - nh, img_size - nw
    if pad_b > 0 or pad_r > 0:
        t = F.pad(t, (0, pad_r, 0, pad_b), value=0.0)
    return t, (nh, nw), (h, w)


def unpad_mask_logits(
    logits_224: torch.Tensor,
    nh: int,
    nw: int,
    orig_h: int,
    orig_w: int,
    img_size: int = 896,
    max_chunk: int = 16,
) -> np.ndarray:
    """Official SAM/EfficientViT-SAM two-step mask unpadding (`224 -> img_size -> [:nh, :nw] -> (orig_h, orig_w)`)."""
    n = logits_224.shape[0]
    if n == 0:
        return np.zeros((0, orig_h, orig_w), dtype=bool)
    parts = []
    for s in range(0, n, max_chunk):
        c = logits_224[s : min(n, s + max_chunk)].unsqueeze(1).float()
        up_pad = F.interpolate(c, size=(img_size, img_size), mode="bilinear", align_corners=False)
        cropped = up_pad[:, :, : max(1, nh), : max(1, nw)]
        orig = F.interpolate(cropped, size=(orig_h, orig_w), mode="bilinear", align_corners=False).squeeze(1)
        parts.append((orig > 0.0).cpu().numpy())
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)


def boxes_lb_to_orig_xyxy(
    bx_norm: torch.Tensor,
    nh: int,
    nw: int,
    orig_h: int,
    orig_w: int,
    img_size: int = 896,
) -> np.ndarray:
    """Convert `[0, 1]` letterbox-normalized `xyxy` boxes `(N, 4)` to original image pixel `[x1, y1, x2, y2]`."""
    sx = float(img_size) / max(1, nw)
    sy = float(img_size) / max(1, nh)
    b = bx_norm.float().cpu().numpy().copy()
    b[:, [0, 2]] = np.clip(b[:, [0, 2]] * sx * orig_w, 0.0, orig_w)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]] * sy * orig_h, 0.0, orig_h)
    return b


def unpack_grounding_outputs(
    out: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract `(pres_prob (N,), cond_prob (N, Q), joint_prob (N, Q), boxes_xyxy_norm (N, Q, 4))` in float32."""
    from sam3.model.box_ops import box_cxcywh_to_xyxy

    pres = out["presence_logit_dec"].float().sigmoid().squeeze(-1)
    cond = out["pred_logits"].float().sigmoid().squeeze(-1)
    joint = cond * pres.unsqueeze(1)
    boxes = (
        out["pred_boxes_xyxy"].float()
        if "pred_boxes_xyxy" in out
        else box_cxcywh_to_xyxy(out["pred_boxes"].float())
    ).clamp(0.0, 1.0)
    return pres, cond, joint, boxes


class ResConvGN(nn.Module):
    """Batch-size-independent residual block (`3x3 Conv + GroupNorm + GELU + 3x3 Conv + GroupNorm`)."""

    def __init__(self, channels: int, num_groups: int = 16, dilation: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(num_groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups, channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class StandaloneCompactTextEncoder(nn.Module):
    """Rank-`r` SVD + `num_layers` OpenCLIP ViT-B-32 text tower (`num_loops=1` standard, `num_loops=2` recursive)."""

    def __init__(self, rank: int = 192, num_layers: int = 6, num_loops: int = 1):
        super().__init__()
        import open_clip

        clip_m = open_clip.create_model("ViT-B-32", pretrained=None)
        del clip_m.visual

        vocab_size = clip_m.token_embedding.weight.shape[0]
        width = clip_m.token_embedding.weight.shape[1]
        self.rank = int(rank)
        self.num_layers = int(num_layers)
        self.num_loops = int(num_loops)

        self.emb_u = nn.Embedding(vocab_size, self.rank)
        self.emb_u.weight.requires_grad_(False)
        self.emb_v = nn.Linear(self.rank, width, bias=False)

        self.positional_embedding = nn.Parameter(torch.zeros(32, width))
        tr = clip_m.transformer
        tr.resblocks = nn.ModuleList(list(tr.resblocks)[: self.num_layers])
        tr.layers = self.num_layers
        self.transformer = tr
        self.ln_final = clip_m.ln_final
        self.register_buffer("attn_mask", clip_m.attn_mask[:32, :32].detach().clone(), persistent=False)

        if self.num_loops > 1:
            self.loop_embed = nn.Parameter(torch.zeros(self.num_loops, 1, width))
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


def _conv_dw_forward_volta_safe(self: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """Run ConvNeXt 7x7 depthwise conv in FP32 on `<sm_80` CUDA (or FP16 autocast) while keeping MLP in FP16."""
    if not cuda_supports_hw_bf16():
        dev_type = x.device.type
        if (
            x.is_cuda
            or x.dtype == torch.float16
            or (torch.is_autocast_enabled(dev_type) and torch.get_autocast_dtype(dev_type) == torch.float16)
        ):
            with torch.autocast(device_type=dev_type, enabled=False):
                w = self.weight if self.weight.dtype == torch.float32 else self.weight.float()
                b = None if self.bias is None else (self.bias if self.bias.dtype == torch.float32 else self.bias.float())
                out = F.conv2d(x.to(dtype=torch.float32), w, b, self.stride, self.padding, self.dilation, self.groups)
            return out.to(dtype=x.dtype)
    return F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)


class VisionTrunk(nn.Module):
    """Unified hierarchical `[4, 8, 16, 32]` stride wrapper for `EfficientViT-L1` or `OpenCLIP ConvNeXt-Base`."""

    def __init__(self, backbone_name: str = "efficientvit_l1", repos_dir: str = AUTO_REPOS_DIR):
        super().__init__()
        if backbone_name not in BACKBONE_CHANNELS:
            raise ValueError(f"Unsupported backbone_name={backbone_name!r}; expected {list(BACKBONE_CHANNELS)}")
        self.backbone_name = backbone_name
        self.in_channels = BACKBONE_CHANNELS[backbone_name]
        self._freeze_bn = False

        if backbone_name == "efficientvit_l1":
            ensure_repo_paths(repos_dir)
            _patch_sam3_device_portability()
            from efficientvit.sam_model_zoo import create_efficientvit_sam_model

            evit = create_efficientvit_sam_model("efficientvit-sam-l1", pretrained=False)
            self.body = evit.image_encoder.backbone
        else:
            import open_clip

            oc = open_clip.create_model("convnext_base_w", pretrained=None)
            self.body = oc.visual.trunk
            # Wrap spatial `Conv2d`s (`conv_dw` 7x7 depthwise + stem/downsample, ~6% FLOPs) for `<sm_80` FP32 safety
            # while keeping all 72 `mlp` `1x1` pointwise `Linear`s (~94% FLOPs) on Volta FP16 Tensor Cores.
            for mod in self.body.modules():
                if isinstance(mod, nn.Conv2d):
                    mod.forward = types.MethodType(_conv_dw_forward_volta_safe, mod)
            # Exact affine map from ImageNet-normalized `preprocess_letterbox` inputs to OpenCLIP normalization
            scale = torch.tensor([s_im / s_cl for s_im, s_cl in zip(IMAGENET_STD, CLIP_STD)], dtype=torch.float32).view(1, 3, 1, 1)
            shift = torch.tensor([(m_im - m_cl) / s_cl for m_im, m_cl, s_cl in zip(IMAGENET_MEAN, CLIP_MEAN, CLIP_STD)], dtype=torch.float32).view(1, 3, 1, 1)
            self.register_buffer("_in_scale", scale, persistent=False)
            self.register_buffer("_in_shift", shift, persistent=False)

    def set_freeze_bn(self, freeze: bool = True) -> None:
        self._freeze_bn = bool(freeze)
        for m in self.body.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval() if self._freeze_bn else m.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self._freeze_bn:
            for m in self.body.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.is_cuda and x.ndim == 4:
            x = x.contiguous(memory_format=torch.channels_last)
        if self.backbone_name == "efficientvit_l1":
            bb = self.body(x)
            return {
                "s0": bb["stage0"],
                "s1": bb["stage1"],
                "s2": bb["stage2"],
                "s3": bb["stage3"],
                "s4": bb["stage4"],
            }
        x_cl = x * self._in_scale.to(device=x.device, dtype=x.dtype) + self._in_shift.to(device=x.device, dtype=x.dtype)
        if x_cl.is_cuda and x_cl.ndim == 4:
            x_cl = x_cl.contiguous(memory_format=torch.channels_last)
        ac_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
            if (
                x_cl.is_cuda
                and not cuda_supports_hw_bf16()
                and torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") == torch.bfloat16
            )
            else contextlib.nullcontext()
        )
        with ac_ctx:
            f1, f2, f3, f4 = self.body.forward_intermediates(x_cl, indices=(0, 1, 2, 3), intermediates_only=True)
        return {"s1": f1, "s2": f2, "s3": f3, "s4": f4}


class DualPyramidNeck(nn.Module):
    """
    Produces two native `[224², 112², 56²]` pyramids from shared trunk features:
      1. `encode_concept`: `[fpn0 (224², 256), fpn1 (112², 256), fpn2 (56², 256)]` -> SAM 3 DETR + `UniversalSegmentationHead`.
      2. `encode_interactive`: `emb2 (56², 256), [hr0 (224², 32), hr1 (112², 64)]` -> pure SAM 3 `MaskDecoder`.
    """

    def __init__(
        self,
        in_channels: tuple[int, int, int, int, int] = (32, 64, 128, 256, 512),
        mid_dim: int = 384,
        d_model: int = 256,
    ):
        super().__init__()
        c0, c1, c2, c3, c4 = in_channels
        self.has_s0 = c0 > 0

        # Shared 56x56 semantic neck (`encode_p2`)
        self.lat_s2 = nn.Sequential(nn.Conv2d(c2, mid_dim, 1, bias=False), nn.GroupNorm(24, mid_dim))
        self.lat_s3 = nn.Sequential(nn.Conv2d(c3, mid_dim, 1, bias=False), nn.GroupNorm(24, mid_dim))
        self.lat_s4 = nn.Sequential(nn.Conv2d(c4, mid_dim, 1, bias=False), nn.GroupNorm(24, mid_dim))
        self.fuse_p2 = nn.Sequential(
            ResConvGN(mid_dim, num_groups=24, dilation=1),
            ResConvGN(mid_dim, num_groups=24, dilation=1),
            ResConvGN(mid_dim, num_groups=24, dilation=2),
            ResConvGN(mid_dim, num_groups=24, dilation=1),
        )
        self.norm_p2 = nn.GroupNorm(24, mid_dim)
        self.out_p2 = nn.Conv2d(mid_dim, d_model, kernel_size=1, bias=True)

        # High-res 256-d concept FPN (`112²` fpn1 & `224²` fpn0) for `UniversalSegmentationHead`
        self.cfpn1_lat = nn.Conv2d(c2, d_model, 1, bias=False)
        self.cfpn1_top = nn.Conv2d(mid_dim, d_model, 1, bias=False)
        self.cfpn1_norm = nn.GroupNorm(16, d_model)
        self.cfpn1_out = nn.Sequential(
            nn.Conv2d(d_model, d_model, 3, padding=1, bias=False),
            nn.GroupNorm(16, d_model),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, 1, bias=True),
        )

        self.cfpn0_lat = nn.Conv2d(c1, d_model, 1, bias=False)
        self.cfpn0_top = nn.Conv2d(d_model, d_model, 1, bias=False)
        self.cfpn0_norm = nn.GroupNorm(16, d_model)
        self.cfpn0_out = nn.Sequential(
            nn.Conv2d(d_model, d_model, 3, padding=1, bias=False),
            nn.GroupNorm(16, d_model),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, 1, bias=True),
        )

        # Pure interactive skip pyramid (`emb2`, `hr1`, `hr0`) for `MaskDecoder`
        self.int_proj = nn.Conv2d(d_model, d_model, kernel_size=1, bias=True)
        self.lat_s1 = nn.Conv2d(c2, d_model, 1, bias=False)
        self.top_p1 = nn.Conv2d(mid_dim, d_model, 1, bias=False)
        self.norm_p1 = nn.GroupNorm(16, d_model)
        self.hr1 = nn.Sequential(
            nn.Conv2d(d_model, 64, 3, padding=1, bias=False),
            nn.GroupNorm(16, 64),
            nn.GELU(),
            nn.Conv2d(64, 64, 1, bias=True),
        )
        self.lat_s0 = nn.Conv2d(c1, 128, 1, bias=False)
        self.top_p0 = nn.Conv2d(d_model, 128, 1, bias=False)
        self.norm_p0 = nn.GroupNorm(16, 128)
        self.hr0 = nn.Sequential(
            nn.Conv2d(128, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 32, 1, bias=True),
        )
        if self.has_s0:
            self.s0_edge = nn.Conv2d(c0, 32, kernel_size=3, stride=2, padding=1, bias=True)
            nn.init.zeros_(self.s0_edge.weight)
            nn.init.zeros_(self.s0_edge.bias)

    def encode_p2(self, bb: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        s2, s3, s4 = bb["s2"], bb["s3"], bb["s4"]
        h3, w3 = s3.shape[-2:]
        p2_in = (
            F.interpolate(self.lat_s2(s2), size=(h3, w3), mode="bilinear", align_corners=False)
            + self.lat_s3(s3)
            + F.interpolate(self.lat_s4(s4), size=(h3, w3), mode="bilinear", align_corners=False)
        )
        p2_mid = self.fuse_p2(p2_in)
        fpn2 = self.out_p2(self.norm_p2(p2_mid))
        return p2_mid, fpn2

    def encode_concept(self, bb: dict[str, torch.Tensor], p2_mid: torch.Tensor, fpn2: torch.Tensor) -> list[torch.Tensor]:
        s1, s2 = bb["s1"], bb["s2"]
        h2, w2 = s2.shape[-2:]
        c1_mid = F.gelu(
            self.cfpn1_norm(self.cfpn1_lat(s2) + F.interpolate(self.cfpn1_top(p2_mid), size=(h2, w2), mode="bilinear", align_corners=False))
        )
        fpn1 = self.cfpn1_out(c1_mid)

        h1, w1 = s1.shape[-2:]
        c0_mid = F.gelu(
            self.cfpn0_norm(self.cfpn0_lat(s1) + F.interpolate(self.cfpn0_top(c1_mid), size=(h1, w1), mode="bilinear", align_corners=False))
        )
        fpn0 = self.cfpn0_out(c0_mid)
        return [fpn0, fpn1, fpn2]

    def encode_interactive(
        self, bb: dict[str, torch.Tensor], p2_mid: torch.Tensor, fpn2: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        s1, s2 = bb["s1"], bb["s2"]
        emb2 = self.int_proj(fpn2)
        h2, w2 = s2.shape[-2:]
        p1_mid = F.gelu(
            self.norm_p1(self.lat_s1(s2) + F.interpolate(self.top_p1(p2_mid), size=(h2, w2), mode="bilinear", align_corners=False))
        )
        hr1 = self.hr1(p1_mid)
        h1, w1 = s1.shape[-2:]
        p0_mid = F.gelu(
            self.norm_p0(self.lat_s0(s1) + F.interpolate(self.top_p0(p1_mid), size=(h1, w1), mode="bilinear", align_corners=False))
        )
        hr0 = self.hr0(p0_mid)
        if self.has_s0 and "s0" in bb:
            hr0 = hr0 + self.s0_edge(bb["s0"])
        return emb2, [hr0, hr1]

    def concept_highres_modules(self) -> list[nn.Module]:
        return [
            self.cfpn1_lat, self.cfpn1_top, self.cfpn1_norm, self.cfpn1_out,
            self.cfpn0_lat, self.cfpn0_top, self.cfpn0_norm, self.cfpn0_out,
        ]

    def interactive_modules(self) -> list[nn.Module]:
        mods: list[nn.Module] = [
            self.int_proj,
            self.lat_s1, self.top_p1, self.norm_p1, self.hr1,
            self.lat_s0, self.top_p0, self.norm_p0, self.hr0,
        ]
        if self.has_s0:
            mods.append(self.s0_edge)
        return mods

    def forward(self, bb: dict[str, torch.Tensor]) -> tuple[list[torch.Tensor], torch.Tensor, list[torch.Tensor]]:
        p2_mid, fpn2 = self.encode_p2(bb)
        concept_fpn = self.encode_concept(bb, p2_mid, fpn2)
        emb2, hr_feats = self.encode_interactive(bb, p2_mid, fpn2)
        return concept_fpn, emb2, hr_feats


class SharedLitePyramidNeck(nn.Module):
    """Lightweight shared-stem stride-`[4, 8, 16]` (`[224², 112², 56²]` at `896²`, `[256², 128², 64²]` at `1024²`) neck.

    Shares a single top-down high-res stem (`p1_mid` stride-8 256-ch, `p0_mid` stride-4 128-ch, plus an optional
    zero-initialized stride-2 `s0_edge` boundary skip when `c0 > 0`) between BOTH:
      1. Interactive heads (`emb2` 256-ch, `hr1` 64-ch, `hr0` 32-ch) -> pure SAM 3 `MaskDecoder`.
      2. Concept heads (`fpn1 = cfpn1_proj(p1_mid)` 1x1+GN, `fpn0 = cfpn0_proj(p0_mid)` 1x1+GN) -> `UniversalSegmentationHead`.
    """

    def __init__(
        self,
        in_channels: tuple[int, int, int, int, int] = (32, 64, 128, 256, 512),
        mid_dim: int = 384,
        d_model: int = 256,
    ):
        super().__init__()
        c0, c1, c2, c3, c4 = in_channels
        self.has_s0 = c0 > 0

        self.lat_s2 = nn.Sequential(nn.Conv2d(c2, mid_dim, 1, bias=False), nn.GroupNorm(24, mid_dim))
        self.lat_s3 = nn.Sequential(nn.Conv2d(c3, mid_dim, 1, bias=False), nn.GroupNorm(24, mid_dim))
        self.lat_s4 = nn.Sequential(nn.Conv2d(c4, mid_dim, 1, bias=False), nn.GroupNorm(24, mid_dim))
        self.fuse_p2 = nn.Sequential(
            ResConvGN(mid_dim, num_groups=24, dilation=1),
            ResConvGN(mid_dim, num_groups=24, dilation=1),
            ResConvGN(mid_dim, num_groups=24, dilation=2),
            ResConvGN(mid_dim, num_groups=24, dilation=1),
        )
        self.norm_p2 = nn.GroupNorm(24, mid_dim)
        self.out_p2 = nn.Conv2d(mid_dim, d_model, kernel_size=1, bias=True)

        self.lat_s1 = nn.Conv2d(c2, d_model, 1, bias=False)
        self.top_p1 = nn.Conv2d(mid_dim, d_model, 1, bias=False)
        self.norm_p1 = nn.GroupNorm(16, d_model)

        self.lat_s0 = nn.Conv2d(c1, 128, 1, bias=False)
        self.top_p0 = nn.Conv2d(d_model, 128, 1, bias=False)
        self.norm_p0 = nn.GroupNorm(16, 128)
        if self.has_s0:
            self.s0_edge = nn.Conv2d(c0, 128, kernel_size=3, stride=2, padding=1, bias=True)
            nn.init.zeros_(self.s0_edge.weight)
            nn.init.zeros_(self.s0_edge.bias)

        self.cfpn1_proj = nn.Sequential(nn.Conv2d(d_model, d_model, 1, bias=False), nn.GroupNorm(16, d_model))
        self.cfpn0_proj = nn.Sequential(nn.Conv2d(128, d_model, 1, bias=False), nn.GroupNorm(16, d_model))

        self.int_proj = nn.Conv2d(d_model, d_model, kernel_size=1, bias=True)
        self.hr1 = nn.Sequential(
            nn.Conv2d(d_model, 64, 3, padding=1, bias=False),
            nn.GroupNorm(16, 64),
            nn.GELU(),
            nn.Conv2d(64, 64, 1, bias=True),
        )
        self.hr0 = nn.Sequential(
            nn.Conv2d(128, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 32, 1, bias=True),
        )

    def encode_p2(self, bb: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        s2, s3, s4 = bb["s2"], bb["s3"], bb["s4"]
        h3, w3 = s3.shape[-2:]
        p2_in = (
            F.interpolate(self.lat_s2(s2), size=(h3, w3), mode="bilinear", align_corners=False)
            + self.lat_s3(s3)
            + F.interpolate(self.lat_s4(s4), size=(h3, w3), mode="bilinear", align_corners=False)
        )
        p2_mid = self.fuse_p2(p2_in)
        fpn2 = self.out_p2(self.norm_p2(p2_mid))
        return p2_mid, fpn2

    def encode_shared_highres(self, bb: dict[str, torch.Tensor], p2_mid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s1, s2 = bb["s1"], bb["s2"]
        h2, w2 = s2.shape[-2:]
        p1_mid = F.gelu(
            self.norm_p1(self.lat_s1(s2) + F.interpolate(self.top_p1(p2_mid), size=(h2, w2), mode="bilinear", align_corners=False))
        )
        h1, w1 = s1.shape[-2:]
        p0_mid = F.gelu(
            self.norm_p0(self.lat_s0(s1) + F.interpolate(self.top_p0(p1_mid), size=(h1, w1), mode="bilinear", align_corners=False))
        )
        if self.has_s0 and "s0" in bb:
            p0_mid = p0_mid + self.s0_edge(bb["s0"])
        return p1_mid, p0_mid

    def encode_concept(
        self,
        bb: dict[str, torch.Tensor],
        p2_mid: torch.Tensor,
        fpn2: torch.Tensor,
        shared_hr: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> list[torch.Tensor]:
        p1_mid, p0_mid = self.encode_shared_highres(bb, p2_mid) if shared_hr is None else shared_hr
        fpn1 = self.cfpn1_proj(p1_mid)
        fpn0 = self.cfpn0_proj(p0_mid)
        return [fpn0, fpn1, fpn2]

    def encode_interactive(
        self,
        bb: dict[str, torch.Tensor],
        p2_mid: torch.Tensor,
        fpn2: torch.Tensor,
        shared_hr: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        p1_mid, p0_mid = self.encode_shared_highres(bb, p2_mid) if shared_hr is None else shared_hr
        emb2 = self.int_proj(fpn2)
        return emb2, [self.hr0(p0_mid), self.hr1(p1_mid)]

    def concept_proj_modules(self) -> list[nn.Module]:
        """Pure concept 1x1+GN projections (`99.3K` params); keeps shared `[lat_s1..s0_edge]` stem 100% locked."""
        return [self.cfpn1_proj, self.cfpn0_proj]

    def concept_highres_modules(self) -> list[nn.Module]:
        mods: list[nn.Module] = [
            self.lat_s1, self.top_p1, self.norm_p1,
            self.lat_s0, self.top_p0, self.norm_p0,
            self.cfpn1_proj, self.cfpn0_proj,
        ]
        if self.has_s0:
            mods.append(self.s0_edge)
        return mods

    def interactive_modules(self) -> list[nn.Module]:
        return [self.int_proj, self.hr1, self.hr0]

    def forward(self, bb: dict[str, torch.Tensor]) -> tuple[list[torch.Tensor], torch.Tensor, list[torch.Tensor]]:
        p2_mid, fpn2 = self.encode_p2(bb)
        shared_hr = self.encode_shared_highres(bb, p2_mid)
        concept_fpn = self.encode_concept(bb, p2_mid, fpn2, shared_hr=shared_hr)
        emb2, hr_feats = self.encode_interactive(bb, p2_mid, fpn2, shared_hr=shared_hr)
        return concept_fpn, emb2, hr_feats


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
        activation="relu",
        d_model=256,
        dim_feedforward=2048,
        dropout=0.1,
        pos_enc_at_attn=True,
        pos_enc_at_cross_attn_keys=False,
        pos_enc_at_cross_attn_queries=False,
        pre_norm=True,
        self_attention=MultiheadAttention(num_heads=8, dropout=0.1, embed_dim=256, batch_first=True, use_fa3=False),
        cross_attention=MultiheadAttention(num_heads=8, dropout=0.1, embed_dim=256, batch_first=True, use_fa3=False),
    )
    encoder = TransformerEncoderFusion(
        layer=enc_layer,
        num_layers=num_enc_layers,
        d_model=256,
        num_feature_levels=1,
        frozen=False,
        use_act_checkpoint=True,
        add_pooled_text_to_img_feat=False,
        pool_text_with_mask=True,
    )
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
        use_act_checkpoint=True,
        presence_token=True,
    )
    transformer = TransformerWrapper(encoder=encoder, decoder=decoder, d_model=256)
    geo_enc = _create_geometry_encoder()
    if getattr(geo_enc, "mask_encoder", None) is not None:
        geo_enc.mask_encoder = None
    dot_scorer = _create_dot_product_scoring()

    gh = Sam3Image(
        backbone=_DummyVL(pos_enc),
        transformer=transformer,
        input_geometry_encoder=geo_enc,
        segmentation_head=None,
        num_feature_levels=1,
        o2m_mask_predict=True,
        dot_prod_scoring=dot_scorer,
        use_instance_query=False,
        multimask_output=True,
        inst_interactive_predictor=None,
    )
    _patch_decoder_layers_on_module(gh)
    return gh


def build_sam3_grounding_with_seg_head(
    num_enc_layers: int = 6,
    num_dec_layers: int = 6,
    repos_dir: str = AUTO_REPOS_DIR,
) -> nn.Module:
    """Build SAM 3 DETR + `SequenceGeometryEncoder` + pretrained `UniversalSegmentationHead`."""
    from sam3.model_builder import _create_segmentation_head

    gh = build_compact_detr_head(num_enc_layers=num_enc_layers, num_dec_layers=num_dec_layers, repos_dir=repos_dir)
    gh.segmentation_head = _create_segmentation_head(compile_mode=None, use_fa3=False)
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
        self._visual_text_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        self._visual_prompt_override: torch.Tensor | None = None

        self.trunk = VisionTrunk(backbone_name=backbone_name, repos_dir=str(repos_dir))
        neck_cls = DualPyramidNeck if neck_variant == "dual" else SharedLitePyramidNeck
        self.neck: DualPyramidNeck | SharedLitePyramidNeck = neck_cls(in_channels=self.trunk.in_channels)
        self.grounding_head = build_sam3_grounding_with_seg_head(
            num_enc_layers=self.num_enc_layers, num_dec_layers=self.num_dec_layers, repos_dir=str(repos_dir)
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
        if self._visual_prompt_override is not None:
            moved = fn(self._visual_prompt_override)
            if isinstance(moved, torch.Tensor):
                self._visual_prompt_override = moved.to(dtype=torch.float32).detach()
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
        if self._visual_prompt_override is not None:
            if (
                self._visual_prompt_override.device != dev
                or self._visual_prompt_override.dtype != torch.float32
                or self._visual_prompt_override.shape != (3, 1, 256)
            ):
                self._visual_prompt_override = (
                    self._visual_prompt_override.to(device=dev, dtype=torch.float32).detach().reshape(3, 1, 256)
                )
            return self._visual_prompt_override, torch.zeros((1, 3), dtype=torch.bool, device=dev)
        if (
            self._visual_text_cache is None
            or self._visual_text_cache[0].device != dev
            or self._visual_text_cache[0].dtype != torch.float32
        ):
            if tokenizer is not None:
                tok_t = tokenizer(["visual"], context_length=32)[:, :3].to(dev)
            else:
                tok_t = torch.tensor([VISUAL_PROMPT_TOKENS], dtype=torch.long, device=dev)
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
        return self.neck.encode_concept(bb, p2_mid, fpn2)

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
        pad_p = pad_2d[img_ids]
        return [pad_p.permute(1, 2, 0).reshape(grid_h * grid_w, img_ids.numel())]

    def forward_grounding(
        self,
        concept_fpn: list[torch.Tensor] | torch.Tensor,
        lf: torch.Tensor,
        lm: torch.Tensor,
        valid_hw56: list[tuple[int, int]] | None = None,
        img_ids: torch.Tensor | None = None,
        boxes_cxcywh: torch.Tensor | None = None,
        box_labels: torch.Tensor | None = None,
    ) -> tuple[dict[str, Any], torch.Tensor]:
        from sam3.model.data_misc import FindStage

        fpns = concept_fpn if isinstance(concept_fpn, list) else [concept_fpn]
        fpn2 = fpns[-1]
        n = lf.shape[1]
        dev = fpn2.device
        lf = lf.to(device=dev, dtype=fpn2.dtype)
        lm = lm.to(device=dev)
        if img_ids is None:
            img_ids = torch.zeros(n, dtype=torch.long, device=dev)

        gh = self.grounding_head
        enc = gh.transformer.encoder
        enc.num_layers = len(enc.layers)
        self.num_enc_layers = enc.num_layers
        dec = gh.transformer.decoder
        dec.num_layers = len(dec.layers)
        self.num_dec_layers = dec.num_layers

        pos2 = [gh.backbone.vision_backbone.position_encoding(fpn2).to(fpn2.dtype)]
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
        if boxes_cxcywh is not None and boxes_cxcywh.numel() > 0:
            lbl = box_labels.long() if box_labels is not None else torch.ones(boxes_cxcywh.shape[:2], dtype=torch.long, device=dev)
            geo.append_boxes(boxes_cxcywh, lbl)
        prompt, prompt_mask, bb_in = gh._encode_prompt(bb_in, find_in, geo)
        if fpn2.dtype in (torch.float16, torch.bfloat16) and prompt.dtype != fpn2.dtype:
            prompt = prompt.to(dtype=fpn2.dtype)

        _, img_feats, img_pos_embeds, vis_feat_sizes = gh._get_img_feats(bb_in, img_ids)
        h56, w56 = vis_feat_sizes[-1]
        src_kpm = (
            self.build_seq_padding_mask(valid_hw56, h56, w56, img_ids, dev)
            if (self.use_padding_mask and valid_hw56 is not None)
            else None
        )
        mem = gh.transformer.encoder(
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
        out: dict[str, Any] = {
            "encoder_hidden_states": enc_out["encoder_hidden_states"],
            "_enc_out": enc_out,
        }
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
        return out, hs[-1, :, :num_o2o]

    def decode_concept_masks(
        self,
        concept_fpn: list[torch.Tensor],
        out: dict[str, Any],
        prompt_indices: torch.Tensor | list[int] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run pretrained `UniversalSegmentationHead` (`O(1)` dot-product masks for all 200 queries per selected prompt)."""
        enc = out["_enc_out"]
        hs_all = out["_hs_all"]
        ehs = enc["encoder_hidden_states"]
        pa = enc["prompt_after_enc"]
        pm = enc["prompt_mask"]
        im_ids = enc["img_ids"]

        if prompt_indices is not None:
            idx = torch.as_tensor(prompt_indices, dtype=torch.long, device=ehs.device)
            hs_all = hs_all[:, idx]
            ehs = ehs[:, idx]
            pa = pa[:, idx]
            pm = pm[idx]
            im_ids = im_ids[idx]

        return self.grounding_head.segmentation_head(
            backbone_feats=concept_fpn,
            obj_queries=hs_all,
            image_ids=im_ids,
            encoder_hidden_states=ehs,
            prompt=pa,
            prompt_mask=pm,
        )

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

        sparse, dense = self.prompt_encoder(points=points, boxes=boxes, masks=mask_input)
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


def _infer_ckpt_arch_dims(ck: Mapping[str, Any]) -> tuple[int, int, int, int, int]:
    """Resolve `(num_enc_layers, num_dec_layers, text_rank, text_layers, text_loops)` with legacy defaults & state_dict check."""
    sd = ck.get("state_dict")
    sd_map = sd if isinstance(sd, Mapping) else {}

    enc_ids = {int(k.split(".")[4]) for k in sd_map if k.startswith("grounding_head.transformer.encoder.layers.")}
    dec_ids = {int(k.split(".")[4]) for k in sd_map if k.startswith("grounding_head.transformer.decoder.layers.")}
    txt_ids = {int(k.split(".")[3]) for k in sd_map if k.startswith("text_encoder.transformer.resblocks.")}

    num_enc = len(enc_ids) if enc_ids else int(ck.get("num_enc_layers", 6))
    num_dec = len(dec_ids) if dec_ids else int(ck.get("num_dec_layers", 6))
    if "text_encoder.emb_u.weight" in sd_map:
        text_rank = int(sd_map["text_encoder.emb_u.weight"].shape[1])
    else:
        text_rank = int(ck.get("text_rank", 192))
    text_layers = len(txt_ids) if txt_ids else int(ck.get("text_layers", 12))
    if "text_encoder.loop_embed" in sd_map and sd_map["text_encoder.loop_embed"] is not None:
        text_loops = int(sd_map["text_encoder.loop_embed"].shape[0])
    else:
        text_loops = int(ck.get("text_loops", 1))
    return num_enc, num_dec, text_rank, text_layers, text_loops


def load_student_model(
    ckpt_path: str | Path,
    repos_dir: str | Path = AUTO_REPOS_DIR,
    device: str = "cpu",
    eval_mode: bool = True,
) -> tuple[SAM3StudentModel, dict[str, Any]]:
    """Load `SAM3StudentModel` checkpoint (`4E–6E`/`4D–6D`, `12L`/`6L` text, optional `visual_prompt_embed`) strictly."""
    ensure_repo_paths(str(repos_dir))
    _patch_sam3_device_portability()

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    num_enc, num_dec, text_rank, text_layers, text_loops = _infer_ckpt_arch_dims(ck)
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
        repos_dir=str(repos_dir),
    )
    model.load_state_dict(ck["state_dict"], strict=True)
    if ck.get("visual_prompt_embed") is not None:
        model._visual_prompt_override = (
            torch.as_tensor(ck["visual_prompt_embed"], dtype=torch.float32).detach().clone().reshape(3, 1, 256)
        )
    if not str(device).startswith("cuda"):
        model = model.float()
    model = model.to(device)
    if eval_mode:
        model.eval()
    return model, ck


def apply_box_prior_and_nms(
    mask_logits: torch.Tensor,
    boxes_xyxy: torch.Tensor | np.ndarray,
    scores: torch.Tensor | np.ndarray | None = None,
    *,
    box_dilate: float = 0.10,
    outside_penalty: float = 4.0,
    nms_iou: float = 0.0,
    valid_hw: tuple[int, int] | None = None,
    boxes_normalized: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attenuate mask logits outside `box_dilate`-expanded predicted boxes and optionally run score-sorted mask/box NMS.

    Args:
        mask_logits: `(K, H, W)` 2D mask logits (either full square letterbox `(K, S, S)` or cropped `(K, vh, vw)`).
        boxes_xyxy: `(K, 4)` boxes in `[0, 1]` letterbox-canvas-normalized coords (`boxes_normalized=True`)
            or mask-grid pixel coords (`boxes_normalized=False`).
        scores: Optional `(K,)` confidence scores for descending NMS tie-breaking (defaults to input order `0..K-1`).
        box_dilate: Fractional box expansion per side before applying `outside_penalty` (default `0.10`).
        outside_penalty: Logit penalty subtracted outside the dilated box (`<= 0` disables box-prior gating).
        nms_iou: Duplicate mask/box IoU threshold (`<= 0` disables NMS).
        valid_hw: Optional `(vh, vw)` unpadded region height/width inside `mask_logits`.
        boxes_normalized: Whether `boxes_xyxy` are normalized in `[0, 1]` relative to the letterbox canvas.

    Returns:
        `(gated_logits, keep_idx)` where `keep_idx` is a 1D `torch.long` tensor on `mask_logits.device`.
    """
    k = int(mask_logits.shape[0])
    dev = mask_logits.device
    if k == 0:
        return mask_logits, torch.zeros((0,), dtype=torch.long, device=dev)

    do_gate = float(outside_penalty) > 0.0
    do_nms = float(nms_iou) > 0.0
    if not do_gate and not do_nms:
        return mask_logits, torch.arange(k, dtype=torch.long, device=dev)

    hm, wm = int(mask_logits.shape[-2]), int(mask_logits.shape[-1])
    b_t = torch.as_tensor(boxes_xyxy, dtype=torch.float32, device=dev).reshape(k, 4)
    if boxes_normalized and not (max(hm, wm) > 2 and float(b_t.max().item()) > 1.5):
        # Letterbox preprocessing always aligns top-left with longer side == square canvas side `S = max(H, W)`.
        # Using `canvas_s = max(hm, wm, vh, vw)` maps `[0, 1]` letterbox boxes accurately on BOTH full `(S, S)`
        # and cropped `(:vh, :vw)` mask grids with zero vertical/horizontal shift.
        v_max = max(int(valid_hw[0]), int(valid_hw[1])) if valid_hw is not None else 0
        canvas_s = float(max(hm, wm, v_max))
        b_m = b_t * canvas_s
    else:
        b_m = b_t

    logits = mask_logits
    if do_gate:
        xs = torch.arange(wm, device=dev, dtype=torch.float32).view(1, 1, wm) + 0.5
        ys = torch.arange(hm, device=dev, dtype=torch.float32).view(1, hm, 1) + 0.5
        x1 = b_m[:, 0].view(k, 1, 1)
        y1 = b_m[:, 1].view(k, 1, 1)
        x2 = b_m[:, 2].view(k, 1, 1)
        y2 = b_m[:, 3].view(k, 1, 1)
        bw = (x2 - x1).clamp(min=1.0)
        bh = (y2 - y1).clamp(min=1.0)
        dil = max(0.0, float(box_dilate))
        in_box = (
            (xs >= (x1 - dil * bw))
            & (xs <= (x2 + dil * bw))
            & (ys >= (y1 - dil * bh))
            & (ys <= (y2 + dil * bh))
        )
        pen = logits.new_tensor(float(outside_penalty))
        logits = torch.where(in_box, logits, logits - pen)

    if not do_nms or k <= 1:
        return logits, torch.arange(k, dtype=torch.long, device=dev)

    vh = hm if valid_hw is None else max(1, min(hm, int(valid_hw[0])))
    vw = wm if valid_hw is None else max(1, min(wm, int(valid_hw[1])))
    m_flat = (logits[:, :vh, :vw] > 0.0).reshape(k, -1).float()
    inter = m_flat @ m_flat.t()
    areas = m_flat.sum(dim=1)
    union = areas.unsqueeze(1) + areas.unsqueeze(0) - inter

    ix1 = torch.maximum(b_m[:, None, 0], b_m[None, :, 0])
    iy1 = torch.maximum(b_m[:, None, 1], b_m[None, :, 1])
    ix2 = torch.minimum(b_m[:, None, 2], b_m[None, :, 2])
    iy2 = torch.minimum(b_m[:, None, 3], b_m[None, :, 3])
    b_inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
    b_area = (b_m[:, 2] - b_m[:, 0]).clamp(min=0.0) * (b_m[:, 3] - b_m[:, 1]).clamp(min=0.0)
    b_union = b_area.unsqueeze(1) + b_area.unsqueeze(0) - b_inter
    box_ious = torch.where(b_union > 0.0, b_inter / b_union.clamp(min=1e-6), torch.zeros_like(b_inter))

    ious = torch.where(union > 0.0, inter / union.clamp(min=1e-6), box_ious)
    ious_cpu = ious.detach().cpu().numpy()
    if scores is None:
        order = np.arange(k, dtype=np.int64)
    else:
        sc_t = torch.as_tensor(scores, dtype=torch.float32, device=dev).reshape(k)
        order = torch.argsort(sc_t, descending=True, stable=True).detach().cpu().numpy()
    thr = float(nms_iou)
    kept: list[int] = []
    while order.size > 0:
        i = int(order[0])
        kept.append(i)
        if order.size == 1:
            break
        rem = order[1:]
        order = rem[ious_cpu[i, rem] <= thr]
    keep_idx = torch.tensor(kept, dtype=torch.long, device=dev)
    return logits[keep_idx], keep_idx


class SAM3StudentPredictor:
    """5-mode research predictor for `SAM3StudentModel` on CUDA / MPS / CPU."""

    def __init__(
        self,
        model: SAM3StudentModel,
        tokenizer: Any,
        device: str,
        box_mask_gate: bool = False,
        box_mask_dilate: float = 0.10,
        box_mask_penalty: float = 4.0,
        mask_nms_iou: float = 0.0,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self._device = torch.device(device)
        self.device = str(device)
        is_cuda = self._device.type == "cuda"
        self._amp_dtype = (
            torch.bfloat16
            if (is_cuda and cuda_supports_hw_bf16())
            else (torch.float16 if is_cuda else torch.float32)
        )
        self.box_mask_gate = bool(box_mask_gate)
        self.box_mask_dilate = float(box_mask_dilate)
        self.box_mask_penalty = float(box_mask_penalty)
        self.mask_nms_iou = float(mask_nms_iou)
        self._state: dict[str, Any] = {}
        self._text_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def _autocast(self):
        if self._device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=self._amp_dtype, enabled=True)
        return contextlib.nullcontext()

    def _require_image(self) -> None:
        if not self._state:
            raise RuntimeError("Call set_image(rgb) before calling predict_*().")

    def clear_text_cache(self, include_visual: bool = False) -> None:
        self._text_cache.clear()
        if include_visual:
            self.model._visual_text_cache = None

    @classmethod
    def from_pretrained(
        cls,
        ckpt_path: str | Path,
        repos_dir: str | Path = AUTO_REPOS_DIR,
        device: str | None = None,
    ) -> "SAM3StudentPredictor":
        if device is None:
            device = "cuda" if torch.cuda.is_available() else ("mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu")
        model, _ = load_student_model(ckpt_path, repos_dir=repos_dir, device=device, eval_mode=True)
        return cls(model=model, tokenizer=build_sam3_tokenizer(repos_dir), device=device)

    def _encode_tokens(self, phrases: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        normed = [p.strip() for p in phrases]
        if len(normed) == 1 and normed[0] == "visual":
            return self.model.encode_visual_prompt(self.tokenizer)
        missing = [p for p in dict.fromkeys(normed) if p not in self._text_cache]
        if missing:
            if len(self._text_cache) > 2048:
                self._text_cache.clear()
            tok_t = self.tokenizer(missing, context_length=32).to(self.device)
            with self._autocast():
                lf_m, lm_m = self.model.text_encoder.forward_tokens(tok_t)
            for i, p in enumerate(missing):
                self._text_cache[p] = (lf_m[:, i : i + 1], lm_m[i : i + 1])
        return (
            torch.cat([self._text_cache[p][0] for p in normed], dim=1),
            torch.cat([self._text_cache[p][1] for p in normed], dim=0),
        )

    @torch.inference_mode()
    def set_image(self, rgb: np.ndarray) -> None:
        x, (nh, nw), orig_hw = preprocess_letterbox(rgb, img_size=self.model.img_size)
        x = x.unsqueeze(0).to(self.device)
        hw56 = [(max(1, round(nh / 16.0)), max(1, round(nw / 16.0)))]
        with self._autocast():
            bb = self.model.trunk(x)
            p2_mid, fpn2 = self.model.neck.encode_p2(bb)
        self._state = {
            "bb": bb,
            "p2_mid": p2_mid,
            "fpn2": fpn2,
            "shared_hr": None,
            "concept_fpn": None,
            "interactive_feats": None,
            "lb_hw": (nh, nw),
            "hw56": hw56,
            "orig_hw": orig_hw,
        }

    def _get_shared_hr(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        if not hasattr(self.model.neck, "encode_shared_highres"):
            return None
        if self._state["shared_hr"] is None:
            with self._autocast():
                self._state["shared_hr"] = self.model.neck.encode_shared_highres(
                    self._state["bb"], self._state["p2_mid"]
                )
        return self._state["shared_hr"]

    def _get_interactive_feats(self) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if self._state["interactive_feats"] is None:
            shared_hr = self._get_shared_hr()
            with self._autocast():
                if shared_hr is not None:
                    self._state["interactive_feats"] = self.model.neck.encode_interactive(
                        self._state["bb"], self._state["p2_mid"], self._state["fpn2"], shared_hr=shared_hr
                    )
                else:
                    self._state["interactive_feats"] = self.model.neck.encode_interactive(
                        self._state["bb"], self._state["p2_mid"], self._state["fpn2"]
                    )
        return self._state["interactive_feats"]

    def _get_concept_fpn(self) -> list[torch.Tensor]:
        if self._state["concept_fpn"] is None:
            shared_hr = self._get_shared_hr()
            with self._autocast():
                if shared_hr is not None:
                    self._state["concept_fpn"] = self.model.neck.encode_concept(
                        self._state["bb"], self._state["p2_mid"], self._state["fpn2"], shared_hr=shared_hr
                    )
                else:
                    self._state["concept_fpn"] = self.model.neck.encode_concept(
                        self._state["bb"], self._state["p2_mid"], self._state["fpn2"]
                    )
        return self._state["concept_fpn"]

    @torch.inference_mode()
    def predict_points(
        self,
        point_coords: np.ndarray,
        point_labels: np.ndarray,
        mask_input: torch.Tensor | None = None,
        multimask_output: bool = True,
    ) -> tuple[np.ndarray, float, torch.Tensor]:
        self._require_image()
        nh, nw = self._state["lb_hw"]
        oh, ow = self._state["orig_hw"]
        pts = np.asarray(point_coords, dtype=np.float32).reshape(-1, 2).copy()
        pts[:, 0] *= float(nw) / max(1, ow)
        pts[:, 1] *= float(nh) / max(1, oh)
        pt_t = torch.from_numpy(pts).unsqueeze(0).to(self.device)
        lb_t = torch.as_tensor(np.asarray(point_labels, dtype=np.int64).reshape(-1), dtype=torch.int64, device=self.device).unsqueeze(0)
        if mask_input is not None:
            mask_input = mask_input.to(device=self.device)
        emb2, hr_feats = self._get_interactive_feats()
        with self._autocast():
            m, iou = self.model.decode_interactive(
                emb2, hr_feats,
                points=(pt_t, lb_t), mask_input=mask_input, multimask_output=multimask_output,
            )
        best = int(iou[0].argmax().item()) if multimask_output else 0
        mask_np = unpad_mask_logits(m[0, best : best + 1], nh, nw, oh, ow, img_size=self.model.img_size)[0]
        return mask_np, float(iou[0, best].item()), m[:, best : best + 1].clamp(-32.0, 32.0)

    @torch.inference_mode()
    def predict_box(self, box_xyxy: np.ndarray, multimask_output: bool = False) -> tuple[np.ndarray, float]:
        self._require_image()
        nh, nw = self._state["lb_hw"]
        oh, ow = self._state["orig_hw"]
        b = np.asarray(box_xyxy, dtype=np.float32).reshape(4).copy()
        b[[0, 2]] *= float(nw) / max(1, ow)
        b[[1, 3]] *= float(nh) / max(1, oh)
        emb2, hr_feats = self._get_interactive_feats()
        with self._autocast():
            m, iou = self.model.decode_interactive(
                emb2, hr_feats,
                boxes=torch.from_numpy(b).unsqueeze(0).to(self.device), multimask_output=multimask_output,
            )
        best = int(iou[0].argmax().item()) if multimask_output else 0
        mask_np = unpad_mask_logits(m[0, best : best + 1], nh, nw, oh, ow, img_size=self.model.img_size)[0]
        return mask_np, float(iou[0, best].item())

    def _decode_grounding(
        self,
        out: dict[str, Any],
        threshold: float,
        max_inst: int = 50,
    ) -> list[dict[str, Any]]:
        pres, _, probs, boxes_n = unpack_grounding_outputs(out)
        nh, nw = self._state["lb_hw"]
        oh, ow = self._state["orig_hw"]
        s_f = float(self.model.img_size)
        pos_p = [bi for bi in range(probs.shape[0]) if bool((probs[bi] > threshold).any().item())]
        seg_by_bi: dict[int, torch.Tensor] = {}
        if pos_p:
            cfpn = self._get_concept_fpn()
            with self._autocast():
                seg_out = self.model.decode_concept_masks(cfpn, out, prompt_indices=pos_p)
            for local_i, bi in enumerate(pos_p):
                seg_by_bi[bi] = seg_out["pred_masks"][local_i]

        results = []
        for bi in range(probs.shape[0]):
            if bi not in seg_by_bi:
                results.append({
                    "present": False,
                    "presence_score": float(pres[bi].item()),
                    "masks": np.zeros((0, oh, ow), dtype=bool),
                    "union_mask": np.zeros((oh, ow), dtype=bool),
                    "boxes": np.zeros((0, 4), dtype=np.float32),
                    "scores": np.zeros((0,), dtype=np.float32),
                })
                continue
            k_idx = torch.nonzero(probs[bi] > threshold, as_tuple=False).squeeze(-1)
            if len(k_idx) > max_inst:
                k_idx = k_idx[torch.topk(probs[bi, k_idx], max_inst).indices]
            logits_k = seg_by_bi[bi][k_idx]
            boxes_k = boxes_n[bi, k_idx]
            scores_k = probs[bi, k_idx]
            if self.box_mask_gate or self.mask_nms_iou > 0.0:
                hm, wm = int(logits_k.shape[-2]), int(logits_k.shape[-1])
                vh_m = max(1, min(hm, int(round(nh * hm / s_f))))
                vw_m = max(1, min(wm, int(round(nw * wm / s_f))))
                logits_k, keep_k = apply_box_prior_and_nms(
                    logits_k,
                    boxes_k,
                    scores_k,
                    box_dilate=self.box_mask_dilate,
                    outside_penalty=self.box_mask_penalty if self.box_mask_gate else 0.0,
                    nms_iou=self.mask_nms_iou,
                    valid_hw=(vh_m, vw_m),
                    boxes_normalized=True,
                )
                boxes_k = boxes_k[keep_k]
                scores_k = scores_k[keep_k]
            masks_np = unpad_mask_logits(logits_k, nh, nw, oh, ow, img_size=self.model.img_size)
            results.append({
                "present": True,
                "presence_score": float(pres[bi].item()),
                "masks": masks_np,
                "union_mask": masks_np.any(axis=0),
                "boxes": boxes_lb_to_orig_xyxy(boxes_k, nh, nw, oh, ow, img_size=self.model.img_size),
                "scores": scores_k.float().cpu().numpy(),
            })
        return results

    @torch.inference_mode()
    def predict_text(
        self,
        phrases: list[str],
        threshold: float = 0.35,
        max_inst: int = 50,
        chunk_size: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        self._require_image()
        if not phrases:
            return {}
        results: dict[str, dict[str, Any]] = {}
        default_chunk = 40 if self._device.type == "cuda" else 16
        step = max(1, int(default_chunk if chunk_size is None else chunk_size))
        for s in range(0, len(phrases), step):
            chunk = phrases[s : s + step]
            lf, lm = self._encode_tokens(chunk)
            with self._autocast():
                out, _ = self.model.forward_grounding([self._state["fpn2"]], lf, lm, valid_hw56=self._state["hw56"])
            for phrase, res in zip(chunk, self._decode_grounding(out, threshold=threshold, max_inst=max_inst)):
                results[phrase] = res
        return results

    @torch.inference_mode()
    def predict_exemplar(self, seed_box_xyxy: np.ndarray, threshold: float = 0.35, max_inst: int = 50) -> dict[str, Any]:
        self._require_image()
        nh, nw = self._state["lb_hw"]
        oh, ow = self._state["orig_hw"]
        s = float(self.model.img_size)
        x1, y1, x2, y2 = [float(v) for v in np.asarray(seed_box_xyxy, dtype=np.float32).reshape(4)]
        x1n = max(0.0, min(1.0, (x1 * nw / max(1, ow)) / s))
        x2n = max(0.0, min(1.0, (x2 * nw / max(1, ow)) / s))
        y1n = max(0.0, min(1.0, (y1 * nh / max(1, oh)) / s))
        y2n = max(0.0, min(1.0, (y2 * nh / max(1, oh)) / s))
        box_c = torch.tensor([[[0.5 * (x1n + x2n), 0.5 * (y1n + y2n), max(1e-3, x2n - x1n), max(1e-3, y2n - y1n)]]], device=self.device)
        with self._autocast():
            lf, lm = self.model.encode_visual_prompt(self.tokenizer)
            out, _ = self.model.forward_grounding(
                [self._state["fpn2"]], lf, lm, valid_hw56=self._state["hw56"],
                boxes_cxcywh=box_c, box_labels=torch.ones((1, 1), dtype=torch.long, device=self.device),
            )
        return self._decode_grounding(out, threshold=threshold, max_inst=max_inst)[0]

    @torch.inference_mode()
    def predict_click_find_all(
        self,
        click_xy: tuple[float, float] | np.ndarray,
        point_labels: np.ndarray | None = None,
        threshold: float = 0.35,
    ) -> dict[str, Any]:
        self._require_image()
        pts = np.asarray(click_xy, dtype=np.float32).reshape(-1, 2)
        lbls = np.ones((len(pts),), dtype=np.int64) if point_labels is None else np.asarray(point_labels, dtype=np.int64).reshape(-1)
        seed_mask, seed_iou, _ = self.predict_points(pts, lbls, multimask_output=(len(pts) == 1))
        oh, ow = self._state["orig_hw"]
        ys, xs = np.where(seed_mask)
        if len(xs) >= 4:
            seed_box = np.array([float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)], dtype=np.float32)
        else:
            x0, y0 = float(pts[0, 0]), float(pts[0, 1])
            seed_box = np.array([max(0.0, x0 - 8.0), max(0.0, y0 - 8.0), min(float(ow), x0 + 8.0), min(float(oh), y0 + 8.0)], dtype=np.float32)
        ex_out = self.predict_exemplar(seed_box, threshold=threshold)
        ex_out["seed_mask"] = seed_mask
        ex_out["union_mask"] = np.logical_or(ex_out["union_mask"], seed_mask)
        return ex_out
