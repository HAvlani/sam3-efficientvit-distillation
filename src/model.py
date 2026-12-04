"""Clean Standalone Dual-Head SAM 3 Student Architecture (`896²` / `1024²` Letterbox, Unified `PyramidNeck`).

Key design (100% standalone — zero intra-`src/` legacy module dependencies, zero post-processing heuristics):
  1. Decoupled Concept vs. Interactive Mask Decoding (zero custom `MaskDecoder` bridge glue):
     - Concept/Exemplar path uses SAM 3's pretrained `UniversalSegmentationHead` (`PixelDecoder` + `MaskPredictor`
       + `cross_attend_prompt` + `semantic_seg_head`), decoding all 200 DETR queries in `O(1)` (`<1.5 ms`).
     - Interactive path uses pure SAM 3 `PromptEncoder` + `MaskDecoder` (`dynamic_multimask_via_stability`
       configured per checkpoint metadata, default `False`; `concat_points` `[2, 3]` box encoding).
  2. Exact Letterbox `src_key_padding_mask` inside `TransformerEncoderFusion` & `TransformerDecoder`, single-pass
     dummy `GeometryEncoder` broadcast, and runtime C++ SDPA (`need_weights=False`) + native AMP FFN execution.
  3. Pluggable Hierarchical Vision Trunk (`"efficientvit_l1"` `38M` or `"convnext_base_w"` `87.5M` OpenCLIP LAION-2B),
     unified `PyramidNeck` (`"dual"`, `"shared_lite"`, `"shared_global"`), compact DETR, and SVD OpenCLIP text tower.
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

NECK_VARIANTS: tuple[str, ...] = ("dual", "shared_lite", "shared_global", "dual_global")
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


def _mps_roi_align_2d(
    img_feats: torch.Tensor,
    rois: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
    roi_size: int | tuple[int, int],
) -> torch.Tensor:
    """Exact GPU-native `roi_align(..., spatial_scale=1.0, sampling_ratio=-1, aligned=False)` via `F.grid_sample`."""
    ph, pw = (int(roi_size), int(roi_size)) if isinstance(roi_size, int) else (int(roi_size[0]), int(roi_size[1]))
    bs, c, h, w = img_feats.shape
    dev = img_feats.device
    rois_is_tensor = isinstance(rois, torch.Tensor)
    if rois_is_tensor:
        b_col = rois[:, 0].to(torch.long)
        row_indices = [torch.nonzero(b_col == b, as_tuple=False).squeeze(-1) for b in range(bs)]
        rois_list = [rois[idx, 1:5] for idx in row_indices]
        total_boxes = int(rois.shape[0])
    else:
        row_indices = []
        rois_list = list(rois)
        total_boxes = sum(int(r.shape[0]) for r in rois_list)
    if total_boxes == 0:
        return img_feats.new_zeros((0, c, ph, pw), dtype=torch.float32)

    with torch.autocast(device_type=dev.type, enabled=False):
        feats_f = img_feats.float()
        all_boxes = torch.cat([r.float() for r in rois_list if r.shape[0] > 0], dim=0)
        bw_all = (all_boxes[:, 2] - all_boxes[:, 0]).clamp(min=1.0)
        bh_all = (all_boxes[:, 3] - all_boxes[:, 1]).clamp(min=1.0)
        gh_gw_all = torch.stack(
            [
                torch.ceil(bh_all / float(ph)).to(torch.int64).clamp(min=1),
                torch.ceil(bw_all / float(pw)).to(torch.int64).clamp(min=1),
            ],
            dim=-1,
        ).tolist()

        outs: list[tuple[int, torch.Tensor]] = []
        offset = 0
        for b_idx, boxes in enumerate(rois_list):
            nb = int(boxes.shape[0])
            if nb == 0:
                continue
            feat_b = feats_f[b_idx : b_idx + 1]
            bx = all_boxes[offset : offset + nb]
            bw = bw_all[offset : offset + nb]
            bh = bh_all[offset : offset + nb]
            gh_gw_b = gh_gw_all[offset : offset + nb]
            offset += nb

            bin_w = bw / float(pw)
            bin_h = bh / float(ph)
            x1, y1 = bx[:, 0], bx[:, 1]

            groups: dict[tuple[int, int], list[int]] = {}
            for i, (gh, gw) in enumerate(gh_gw_b):
                groups.setdefault((int(gh), int(gw)), []).append(i)

            res_b = torch.empty((nb, c, ph, pw), device=dev, dtype=torch.float32) if len(groups) > 1 else None
            for (gh, gw), idxs in groups.items():
                if len(groups) == 1:
                    x1_g, y1_g, bin_w_g, bin_h_g = x1, y1, bin_w, bin_h
                    idx_t = None
                else:
                    idx_t = torch.tensor(idxs, device=dev, dtype=torch.long)
                    x1_g, y1_g, bin_w_g, bin_h_g = x1[idx_t], y1[idx_t], bin_w[idx_t], bin_h[idx_t]
                k_cnt = int(x1_g.shape[0])
                oy = (torch.arange(ph * gh, device=dev, dtype=torch.float32) + 0.5) / float(gh)
                ox = (torch.arange(pw * gw, device=dev, dtype=torch.float32) + 0.5) / float(gw)
                ys = y1_g[:, None] + oy[None, :] * bin_h_g[:, None]
                xs = x1_g[:, None] + ox[None, :] * bin_w_g[:, None]
                valid = ((ys >= -1.0) & (ys <= float(h)))[:, :, None] & ((xs >= -1.0) & (xs <= float(w)))[:, None, :]
                ys_c = ys.clamp(0.0, float(max(0, h - 1)))
                xs_c = xs.clamp(0.0, float(max(0, w - 1)))
                gx = (2.0 * xs_c / float(max(1, w - 1)) - 1.0) if w > 1 else torch.zeros_like(xs_c)
                gy = (2.0 * ys_c / float(max(1, h - 1)) - 1.0) if h > 1 else torch.zeros_like(ys_c)
                grid = torch.stack(
                    [gx[:, None, :].expand(k_cnt, ph * gh, pw * gw), gy[:, :, None].expand(k_cnt, ph * gh, pw * gw)],
                    dim=-1,
                ).reshape(1, k_cnt * ph * gh, pw * gw, 2)
                samp = F.grid_sample(feat_b, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
                samp = samp.view(c, k_cnt, ph * gh, pw * gw).permute(1, 0, 2, 3)
                samp = samp * valid.unsqueeze(1).to(dtype=samp.dtype)
                pooled = samp.view(k_cnt, c, ph, gh, pw, gw).mean(dim=(3, 5))
                if res_b is None:
                    res_b = pooled
                else:
                    assert idx_t is not None
                    res_b[idx_t] = pooled
            assert res_b is not None
            outs.append((b_idx, res_b))
        if rois_is_tensor:
            out_t = img_feats.new_zeros((total_boxes, c, ph, pw), dtype=torch.float32)
            for b_idx, res_b in outs:
                out_t[row_indices[b_idx]] = res_b
            return out_t
        return outs[0][1] if len(outs) == 1 else torch.cat([res_b for _, res_b in outs], dim=0)


def _patch_sam3_device_portability() -> None:
    """Patch SAM 3 RoIAlign portability, half-precision DETR encoder/decoder + caches, and eval SDPA fast-path."""
    import torchvision
    from sam3.model.box_ops import box_cxcywh_to_xyxy
    from sam3.model.decoder import TransformerDecoder, TransformerDecoderLayer
    from sam3.model.encoder import TransformerEncoderFusion, TransformerEncoderLayer, pool_text_feat
    from sam3.model.geometry_encoders import SequenceGeometryEncoder
    from sam3.model.model_misc import AttentionType, MultiheadAttention, gen_sineembed_for_position, inverse_sigmoid
    from sam3.model.sam3_image import Sam3Image
    from sam3.sam.prompt_encoder import PositionEmbeddingRandom

    _HALF = (torch.float16, torch.bfloat16)

    def _to_dt(dt: torch.dtype | None, *xs: torch.Tensor | None) -> Any:
        if dt is None:
            return xs[0] if len(xs) == 1 else xs
        res = tuple((x.to(dtype=dt) if (x is not None and x.is_floating_point() and x.dtype != dt) else x) for x in xs)
        return res[0] if len(res) == 1 else res

    def _merge_sdpa_masks(
        attn_mask: torch.Tensor | None,
        key_padding_mask: torch.Tensor | None,
        attn_bias: torch.Tensor | None,
        bsz: int,
        num_heads: int,
        tgt_len: int,
        src_len: int,
        q_dt: torch.dtype,
        dev: torch.device,
    ) -> torch.Tensor | None:
        if attn_mask is None and key_padding_mask is None and attn_bias is None:
            return None
        if attn_mask is not None:
            if attn_mask.dtype == torch.uint8:
                attn_mask = attn_mask.to(torch.bool)
            if attn_mask.dim() == 2:
                attn_mask = attn_mask.view(1, 1, tgt_len, src_len)
            elif attn_mask.dim() == 3:
                attn_mask = attn_mask.unsqueeze(0) if attn_mask.size(0) == 1 else attn_mask.view(bsz, num_heads, tgt_len, src_len)
            else:
                raise RuntimeError(f"attn_mask's dimension {attn_mask.dim()} is not supported")
        if key_padding_mask is not None:
            if key_padding_mask.dtype == torch.bool:
                kpm = key_padding_mask.view(bsz, 1, 1, src_len)
                if attn_mask is None:
                    attn_mask = torch.zeros((bsz, 1, 1, src_len), dtype=q_dt, device=dev).masked_fill_(kpm, float("-inf"))
                elif attn_mask.dtype == torch.bool:
                    attn_mask = attn_mask.logical_or(kpm)
                else:
                    attn_mask = attn_mask.to(dtype=q_dt).masked_fill(kpm, float("-inf"))
            else:
                kpm_f = key_padding_mask.to(dtype=q_dt).view(bsz, 1, 1, src_len)
                attn_mask = kpm_f if attn_mask is None else (attn_mask.to(dtype=q_dt) + kpm_f)
        if attn_mask is not None:
            attn_mask = (
                torch.zeros_like(attn_mask, dtype=q_dt).masked_fill_(attn_mask, float("-inf"))
                if attn_mask.dtype == torch.bool
                else _to_dt(q_dt, attn_mask)
            )
        if attn_bias is not None:
            bias_q = attn_bias.to(dtype=q_dt)
            attn_mask = bias_q if attn_mask is None else (attn_mask + bias_q)
        return attn_mask

    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)

    try:
        from efficientvit.models.nn.ops import LiteMLA

        if not getattr(LiteMLA, "_mps_fp32_patched", False):
            LiteMLA._orig_relu_linear_att = LiteMLA.relu_linear_att
            LiteMLA._orig_relu_quadratic_att = LiteMLA.relu_quadratic_att

            def _portable_relu_linear_att(self, qkv: torch.Tensor) -> torch.Tensor:
                if qkv.device.type == "mps":
                    with torch.autocast(device_type="mps", enabled=False):
                        return LiteMLA._orig_relu_linear_att(self, qkv.float())
                return LiteMLA._orig_relu_linear_att(self, qkv)

            def _portable_relu_quadratic_att(self, qkv: torch.Tensor) -> torch.Tensor:
                if qkv.device.type == "mps":
                    with torch.autocast(device_type="mps", enabled=False):
                        return LiteMLA._orig_relu_quadratic_att(self, qkv.float()).to(dtype=qkv.dtype)
                return LiteMLA._orig_relu_quadratic_att(self, qkv)

            LiteMLA.relu_linear_att = _portable_relu_linear_att
            LiteMLA.relu_quadratic_att = _portable_relu_quadratic_att
            LiteMLA._mps_fp32_patched = True
    except ImportError:
        pass

    if not getattr(PositionEmbeddingRandom, "_dtype_safe_patched", False):
        def _dtype_safe_pe_encoding(self, coords: torch.Tensor) -> torch.Tensor:
            coords = 2 * coords - 1
            mat = self.positional_encoding_gaussian_matrix
            if mat.dtype != coords.dtype:
                mat = mat.to(dtype=coords.dtype)
            coords = 2 * np.pi * (coords @ mat)
            return torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1)

        PositionEmbeddingRandom._pe_encoding = _dtype_safe_pe_encoding
        PositionEmbeddingRandom._dtype_safe_patched = True

    if not getattr(SequenceGeometryEncoder, "_portable_patched", False):
        SequenceGeometryEncoder._orig_encode_points = SequenceGeometryEncoder._encode_points

        def _portable_encode_points(self, points, points_mask, points_labels, img_feats):
            if img_feats is not None and img_feats.dtype != points.dtype:
                points = points.to(dtype=img_feats.dtype)
            return SequenceGeometryEncoder._orig_encode_points(self, points, points_mask, points_labels, img_feats)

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
                rois = boxes_xyxy.float().transpose(0, 1).unbind(0)
                if roi_dev.type == "mps":
                    sampled = _mps_roi_align_2d(img_feats, rois, self.roi_size).to(dtype=img_feats.dtype)
                else:
                    sampled = torchvision.ops.roi_align(img_feats.float(), list(rois), self.roi_size).to(dtype=img_feats.dtype)
                proj = self.boxes_pool_project(sampled).view(bs, n_boxes, self.d_model).transpose(0, 1)
                boxes_embed = proj if boxes_embed is None else (boxes_embed + proj)
            if self.boxes_pos_enc_project is not None:
                cx, cy, w, h = boxes.unbind(-1)
                enc = self.pos_enc.encode_boxes(cx.flatten(), cy.flatten(), w.flatten(), h.flatten())
                proj = self.boxes_pos_enc_project(enc.view(boxes.shape[0], boxes.shape[1], enc.shape[-1]))
                boxes_embed = proj if boxes_embed is None else (boxes_embed + proj)
            return self.label_embed(boxes_labels.long()) + boxes_embed, boxes_mask

        SequenceGeometryEncoder._encode_points = _portable_encode_points
        SequenceGeometryEncoder._encode_boxes = _portable_encode_boxes
        SequenceGeometryEncoder._portable_patched = True

    if not getattr(MultiheadAttention, "_eval_sdpa_patched", False):
        MultiheadAttention._orig_forward = MultiheadAttention.forward

        def _fast_mha_forward(
            self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
            key_padding_mask: torch.Tensor | None = None, need_weights: bool = False,
            attn_mask: torch.Tensor | None = None, average_attn_weights: bool = True,
            attn_bias: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            if (
                not self.training and not need_weights and query.dim() == 3
                and self.attn_type == AttentionType.Vanilla and self.bias_k is None
                and self.bias_v is None and not self.add_zero_attn and not self.use_fa3
            ):
                nh, hd, ed = self.num_heads, self.head_dim, self.embed_dim
                if self._qkv_same_embed_dim:
                    q, k, v = F._in_projection_packed(query, key, value, self.in_proj_weight, self.in_proj_bias)
                else:
                    b_q, b_k, b_v = (None, None, None) if self.in_proj_bias is None else self.in_proj_bias.chunk(3)
                    q, k, v = F._in_projection(
                        query, key, value, self.q_proj_weight, self.k_proj_weight, self.v_proj_weight, b_q, b_k, b_v
                    )
                if self.batch_first:
                    bsz, tgt_len, src_len = q.shape[0], q.shape[1], k.shape[1]
                    q = q.reshape(bsz, tgt_len, nh, hd).transpose(1, 2)
                    k = k.reshape(bsz, src_len, nh, hd).transpose(1, 2)
                    v = v.reshape(bsz, src_len, nh, hd).transpose(1, 2)
                else:
                    tgt_len, bsz, src_len = q.shape[0], q.shape[1], k.shape[0]
                    q = q.contiguous().view(tgt_len, bsz, nh, hd).permute(1, 2, 0, 3)
                    k = k.contiguous().view(src_len, bsz, nh, hd).permute(1, 2, 0, 3)
                    v = v.contiguous().view(src_len, bsz, nh, hd).permute(1, 2, 0, 3)
                mask = _merge_sdpa_masks(attn_mask, key_padding_mask, attn_bias, bsz, nh, tgt_len, src_len, q.dtype, q.device)
                out = F.scaled_dot_product_attention(q, k, v, mask, 0.0, False)
                out = (
                    out.transpose(1, 2).contiguous().view(bsz, tgt_len, ed)
                    if self.batch_first
                    else out.permute(2, 0, 1, 3).contiguous().view(tgt_len, bsz, ed)
                )
                return F.linear(out, self.out_proj.weight, self.out_proj.bias), None
            return MultiheadAttention._orig_forward(
                self, query, key, value, key_padding_mask=key_padding_mask, need_weights=need_weights,
                attn_mask=attn_mask, average_attn_weights=average_attn_weights, attn_bias=attn_bias,
            )

        MultiheadAttention.forward = _fast_mha_forward
        MultiheadAttention._eval_sdpa_patched = True

    if not getattr(TransformerDecoderLayer, "_sdpa_amp_patched", False):
        TransformerDecoderLayer._orig_forward_ffn = TransformerDecoderLayer.forward_ffn
        TransformerDecoderLayer._orig_forward = TransformerDecoderLayer.forward

        def _fast_decoder_layer_ffn(self, tgt: torch.Tensor) -> torch.Tensor:
            in_dt = tgt.dtype if tgt.dtype in _HALF else None
            tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
            return _to_dt(in_dt, self.norm3(tgt + self.dropout4(tgt2)))

        def _fast_decoder_layer_forward(
            self, tgt: torch.Tensor | None, tgt_query_pos: torch.Tensor | None = None,
            tgt_query_sine_embed: torch.Tensor | None = None, tgt_key_padding_mask: torch.Tensor | None = None,
            tgt_reference_points: torch.Tensor | None = None, memory_text: torch.Tensor | None = None,
            text_attention_mask: torch.Tensor | None = None, memory: torch.Tensor | None = None,
            memory_key_padding_mask: torch.Tensor | None = None, memory_level_start_index: torch.Tensor | None = None,
            memory_spatial_shapes: torch.Tensor | None = None, memory_pos: torch.Tensor | None = None,
            self_attn_mask: torch.Tensor | None = None, cross_attn_mask: torch.Tensor | None = None,
            dac: bool = False, dac_use_selfatt_ln: bool = True, presence_token: torch.Tensor | None = None,
            identity: float = 0.0, **kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            if dac:
                return TransformerDecoderLayer._orig_forward(
                    self, tgt=tgt, tgt_query_pos=tgt_query_pos, tgt_query_sine_embed=tgt_query_sine_embed,
                    tgt_key_padding_mask=tgt_key_padding_mask, tgt_reference_points=tgt_reference_points,
                    memory_text=memory_text, text_attention_mask=text_attention_mask, memory=memory,
                    memory_key_padding_mask=memory_key_padding_mask, memory_level_start_index=memory_level_start_index,
                    memory_spatial_shapes=memory_spatial_shapes, memory_pos=memory_pos, self_attn_mask=self_attn_mask,
                    cross_attn_mask=cross_attn_mask, dac=dac, dac_use_selfatt_ln=dac_use_selfatt_ln,
                    presence_token=presence_token, identity=identity, **kwargs,
                )
            assert tgt is not None
            half_dt = memory.dtype if (memory is not None and memory.dtype in _HALF) else None
            tgt, presence_token, tgt_query_pos, cross_attn_mask, memory_text, memory_pos = _to_dt(
                half_dt, tgt, presence_token, tgt_query_pos, cross_attn_mask, memory_text, memory_pos
            )
            if self.self_attn is not None:
                if presence_token is not None:
                    tgt = torch.cat([presence_token, tgt], dim=0)
                    if tgt_query_pos is not None:
                        tgt_query_pos = torch.cat([torch.zeros_like(presence_token), tgt_query_pos], dim=0)
                q = k = self.with_pos_embed(tgt, tgt_query_pos)
                tgt2 = self.self_attn(q, k, tgt, attn_mask=self_attn_mask, need_weights=False)[0]
                tgt = _to_dt(half_dt, self.norm2(tgt + self.dropout2(tgt2)))

            if self.use_text_cross_attention:
                tgt2 = self.ca_text(
                    self.with_pos_embed(tgt, tgt_query_pos), memory_text, memory_text,
                    key_padding_mask=text_attention_mask, need_weights=False,
                )[0]
                tgt = _to_dt(half_dt, self.catext_norm(tgt + self.catext_dropout(tgt2)))

            if presence_token is not None and cross_attn_mask is not None and cross_attn_mask.shape[-2] != tgt.shape[0]:
                cross_attn_mask = torch.cat([torch.zeros_like(cross_attn_mask[:, :1, :]), cross_attn_mask], dim=1)

            tgt2 = self.cross_attn(
                query=self.with_pos_embed(tgt, tgt_query_pos),
                key=self.with_pos_embed(memory, memory_pos),
                value=memory,
                attn_mask=cross_attn_mask,
                key_padding_mask=memory_key_padding_mask.transpose(0, 1) if memory_key_padding_mask is not None else None,
            )[0]
            tgt = self.forward_ffn(_to_dt(half_dt, self.norm1(tgt + self.dropout1(tgt2))))
            if presence_token is not None:
                return tgt[1:], tgt[:1]
            return tgt, None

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
                or (not valid_ratios.is_cuda and bool((valid_ratios == 1).all()))
            )

            output = tgt
            has_pres = self.presence_token is not None and is_instance_prompt is False
            presence_out = self.presence_token.weight[None].expand(1, bs, -1) if has_pres else None
            box_head = self.instance_bbox_embed if (is_instance_prompt and self.instance_bbox_embed is not None) else self.bbox_embed
            out_norm = self.instance_norm if (is_instance_prompt and self.instance_norm is not None) else self.norm

            intermediate: list[torch.Tensor] = []
            intermediate_presence_logits: list[torch.Tensor] = []
            presence_feats = None
            extra_kw = decoder_extra_kwargs or {}
            n_layers = len(self.layers)

            for layer_idx, layer in enumerate(self.layers):
                if layer_idx == 0 and starts_from_ref_weight and hw_py is not None:
                    cache_dt = memory.dtype if memory.dtype in _HALF else torch.float32
                    rpb_cache = getattr(self, "_layer0_rpb_cache", None)
                    if rpb_cache is None:
                        rpb_cache = {}
                        self._layer0_rpb_cache = rpb_cache
                    cache_key = (hw_py[0], hw_py[1], memory.device, cache_dt, bool(has_pres))
                    if cache_key not in rpb_cache:
                        ref_b1 = self.reference_points.weight.unsqueeze(1).sigmoid()
                        half_c = cache_dt if cache_dt in _HALF else None
                        q_pos_0 = _to_dt(half_c, self.ref_point_head(gen_sineembed_for_position(ref_b1, self.d_model))).detach()
                        rpb_0_b1 = (
                            _to_dt(half_c, self._get_rpb_matrix(ref_b1, hw_py, pad_presence=bool(has_pres))).detach()
                            if self.boxRPB != "none"
                            else None
                        )
                        rpb_cache[cache_key] = (q_pos_0, rpb_0_b1)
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
                            else rpb_0_b1.expand(bs, -1, -1, -1).reshape(bs * rpb_0_b1.shape[1], rpb_0_b1.shape[2], rpb_0_b1.shape[3])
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
                        memory_mask = self._get_rpb_matrix(reference_boxes, rpb_hw, pad_presence=bool(has_pres)).flatten(0, 1)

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

                normed_out = out_norm(output)
                if layer_idx != n_layers - 1:
                    delta_unsig = box_head(normed_out if self.use_normed_output_consistently else output)
                    new_reference_points = (delta_unsig + inverse_sigmoid(reference_boxes)).sigmoid()
                    reference_boxes = new_reference_points.detach()
                    intermediate_ref_boxes.append(new_reference_points)
                intermediate.append(normed_out)
                if has_pres and (torch.is_grad_enabled() or getattr(self, "_capture_aux_layers", False) or layer_idx == n_layers - 1):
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

        TransformerDecoder._orig_get_rpb_matrix = TransformerDecoder._get_rpb_matrix
        _INV_LOG2_8 = 1.0 / 3.0

        def _fast_get_rpb_matrix(
            self,
            reference_boxes: torch.Tensor,
            feat_size: tuple[int, int],
            pad_presence: bool = False,
        ) -> torch.Tensor:
            if self.training:
                raw = TransformerDecoder._orig_get_rpb_matrix(self, reference_boxes, feat_size)
                if not pad_presence:
                    return raw
                out = torch.zeros((raw.shape[0], raw.shape[1], 1 + raw.shape[2], raw.shape[3]), dtype=raw.dtype, device=raw.device)
                out[:, :, 1:, :] = raw
                return out
            H, W = int(feat_size[0]), int(feat_size[1])
            dev = reference_boxes.device
            dt = (
                torch.get_autocast_dtype(dev.type)
                if torch.is_autocast_enabled(dev.type) and torch.get_autocast_dtype(dev.type) in _HALF
                else reference_boxes.dtype
            )
            boxes_xyxy = box_cxcywh_to_xyxy(reference_boxes).transpose(0, 1).to(dt)
            bs, num_queries, _ = boxes_xyxy.shape
            rc = getattr(self, "_fast_rpb_coord_cache", None)
            if rc is None:
                rc = {}
                self._fast_rpb_coord_cache = rc
            ck = (H, W, dev, dt)
            coords = rc.get(ck)
            if coords is None:
                coords = (
                    (torch.arange(0, H, device=dev, dtype=torch.float32) / float(H)).to(dt).view(1, 1, H, 1),
                    (torch.arange(0, W, device=dev, dtype=torch.float32) / float(W)).to(dt).view(1, 1, W, 1),
                )
                rc[ck] = coords
            ch, cw = coords
            dy = ch - boxes_xyxy[:, :, None, 1:4:2]
            dx = cw - boxes_xyxy[:, :, None, 0:3:2]
            if self.boxRPB in ("log", "both"):
                dx_l = torch.sign(dx) * torch.log2(torch.abs(dx * 8.0) + 1.0) * _INV_LOG2_8
                dy_l = torch.sign(dy) * torch.log2(torch.abs(dy * 8.0) + 1.0) * _INV_LOG2_8
                dx = dx_l if self.boxRPB == "log" else torch.cat([dx, dx_l], dim=-1)
                dy = dy_l if self.boxRPB == "log" else torch.cat([dy, dy_l], dim=-1)
            ex = self.boxRPB_embed_x(dx).permute(0, 3, 1, 2)
            ey = self.boxRPB_embed_y(dy).permute(0, 3, 1, 2)
            rpb = (ey.unsqueeze(-1) + ex.unsqueeze(-2)).reshape(bs, ex.shape[1], num_queries, H * W)
            if not pad_presence:
                return rpb
            out = torch.zeros((bs, ex.shape[1], 1 + num_queries, H * W), dtype=rpb.dtype, device=dev)
            out[:, :, 1:, :] = rpb
            return out

        TransformerDecoder._get_rpb_matrix = _fast_get_rpb_matrix
        TransformerDecoder.forward = _fast_decoder_forward
        TransformerDecoder._layer0_rpb_patched = True

    if not getattr(TransformerEncoderLayer, "_sdpa_amp_patched", False):
        TransformerEncoderLayer._orig_forward = TransformerEncoderLayer.forward

        def _fast_encoder_layer_forward(
            self, tgt: torch.Tensor, memory: torch.Tensor, dac: bool = False,
            tgt_mask: torch.Tensor | None = None, memory_mask: torch.Tensor | None = None,
            tgt_key_padding_mask: torch.Tensor | None = None, memory_key_padding_mask: torch.Tensor | None = None,
            pos: torch.Tensor | None = None, query_pos: torch.Tensor | None = None, **kwargs: Any,
        ) -> torch.Tensor:
            if self.training or dac or not self.pre_norm or kwargs:
                return TransformerEncoderLayer._orig_forward(
                    self, tgt, memory, dac=dac, tgt_mask=tgt_mask, memory_mask=memory_mask,
                    tgt_key_padding_mask=tgt_key_padding_mask, memory_key_padding_mask=memory_key_padding_mask,
                    pos=pos, query_pos=query_pos, **kwargs,
                )
            half_dt = tgt.dtype if tgt.dtype in _HALF else None
            memory, query_pos, pos, tgt_mask, memory_mask = _to_dt(half_dt, memory, query_pos, pos, tgt_mask, memory_mask)

            tgt2 = _to_dt(half_dt, self.norm1(tgt))
            q = k = (tgt2 + query_pos) if (self.pos_enc_at_attn and query_pos is not None) else tgt2
            tgt = tgt + _to_dt(
                half_dt, self.self_attn(q, k, value=tgt2, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask, need_weights=False)[0]
            )

            tgt2 = _to_dt(half_dt, self.norm2(tgt))
            ca_q = (tgt2 + query_pos) if (self.pos_enc_at_cross_attn_queries and query_pos is not None) else tgt2
            ca_k = (memory + pos) if (self.pos_enc_at_cross_attn_keys and pos is not None) else memory
            tgt = tgt + _to_dt(
                half_dt,
                self.cross_attn_image(
                    query=ca_q, key=ca_k, value=memory, attn_mask=memory_mask,
                    key_padding_mask=memory_key_padding_mask, need_weights=False,
                )[0],
            )

            tgt2 = _to_dt(half_dt, self.norm3(tgt))
            return tgt + _to_dt(half_dt, self.linear2(self.activation(self.linear1(tgt2))))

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
            self, src: list[torch.Tensor], prompt: torch.Tensor,
            src_key_padding_mask: list[torch.Tensor] | None = None, src_pos: list[torch.Tensor] | None = None,
            prompt_key_padding_mask: torch.Tensor | None = None, prompt_pos: torch.Tensor | None = None,
            feat_sizes: list[tuple[int, int]] | None = None, encoder_extra_kwargs: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            if (
                self.training or len(src) != 1 or self.num_feature_levels != 1
                or src_key_padding_mask is not None or src_pos is None
                or len(src_pos) != 1 or encoder_extra_kwargs is not None
            ):
                return TransformerEncoderFusion._orig_forward(
                    self, src=src, prompt=prompt, src_key_padding_mask=src_key_padding_mask, src_pos=src_pos,
                    prompt_key_padding_mask=prompt_key_padding_mask, prompt_pos=prompt_pos,
                    feat_sizes=feat_sizes, encoder_extra_kwargs=encoder_extra_kwargs,
                )

            s0, p0 = src[0], src_pos[0]
            if feat_sizes is not None:
                assert len(feat_sizes) == 1
                h_i, w_i, bs = int(feat_sizes[0][0]), int(feat_sizes[0][1]), int(s0.shape[1])
                src_flatten, lvl_pos_embed_flatten = s0.transpose(0, 1), p0.transpose(0, 1)
            else:
                assert s0.dim() == 4, "expected (bs, c, h, w) tensor when feat_sizes is None"
                bs, _, h_i, w_i = int(s0.shape[0]), int(s0.shape[1]), int(s0.shape[2]), int(s0.shape[3])
                src_flatten, lvl_pos_embed_flatten = s0.flatten(2).transpose(1, 2), p0.flatten(2).transpose(1, 2)

            if self.level_embed is not None:
                lvl_pos_embed_flatten = lvl_pos_embed_flatten + self.level_embed[0].view(1, 1, -1).to(dtype=lvl_pos_embed_flatten.dtype)

            if self.add_pooled_text_to_img_feat:
                pooled_text = pool_text_feat(prompt, prompt_key_padding_mask, self.pool_text_with_mask)
                proj_dt = self.text_pooling_proj.weight.dtype
                if not torch.is_autocast_enabled(pooled_text.device.type) and pooled_text.dtype != proj_dt:
                    pooled_text = pooled_text.to(dtype=proj_dt)
                src_flatten = src_flatten + self.text_pooling_proj(pooled_text).to(dtype=src_flatten.dtype).unsqueeze(1)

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

            half_dt = src_flatten.dtype if src_flatten.dtype in _HALF else None
            prompt_b, q_pos = _to_dt(half_dt, prompt.transpose(0, 1), lvl_pos_embed_flatten)
            output = src_flatten
            for layer in self.layers:
                output = layer(
                    tgt=output, memory=prompt_b, tgt_key_padding_mask=None,
                    memory_key_padding_mask=prompt_key_padding_mask, query_pos=q_pos,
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

    if not getattr(Sam3Image, "_eval_final_layer_patched", False):
        from sam3.model.sam3_image import _update_out

        Sam3Image._orig_run_decoder = Sam3Image._run_decoder
        Sam3Image._orig_update_scores_and_boxes = Sam3Image._update_scores_and_boxes

        def _fast_run_decoder(self, *args: Any, **kwargs: Any):
            dec = getattr(getattr(self, "transformer", None), "decoder", None)
            if dec is not None:
                dec._capture_aux_layers = bool(getattr(self, "_capture_aux_layers", False))
            return Sam3Image._orig_run_decoder(self, *args, **kwargs)

        def _fast_update_scores_and_boxes(
            self,
            out: dict[str, Any],
            hs: torch.Tensor,
            reference_boxes: torch.Tensor,
            prompt: torch.Tensor,
            prompt_mask: torch.Tensor,
            dec_presence_out: torch.Tensor | None = None,
            is_instance_prompt: bool = False,
            **kwargs: Any,
        ):
            capture_aux = torch.is_grad_enabled() or bool(getattr(self, "_capture_aux_layers", False))
            if not self.training and not capture_aux:
                hs = hs[-1:]
                reference_boxes = reference_boxes[-1:]
                if dec_presence_out is not None:
                    dec_presence_out = dec_presence_out[-1:]
                return Sam3Image._orig_update_scores_and_boxes(
                    self,
                    out=out,
                    hs=hs,
                    reference_boxes=reference_boxes,
                    prompt=prompt,
                    prompt_mask=prompt_mask,
                    dec_presence_out=dec_presence_out,
                    is_instance_prompt=is_instance_prompt,
                    **kwargs,
                )

            apply_dac = self.transformer.decoder.dac and self.training
            num_o2o = (hs.size(2) // 2) if apply_dac else hs.size(2)
            num_o2m = hs.size(2) - num_o2o
            assert num_o2m == (num_o2o if apply_dac else 0)
            out["queries"] = hs[-1][:, :num_o2o]

            if self.use_dot_prod_scoring:
                scoring_head = (
                    self.instance_dot_prod_scoring
                    if (is_instance_prompt and self.instance_dot_prod_scoring is not None)
                    else self.dot_prod_scoring
                )
                outputs_class = scoring_head(hs, prompt, prompt_mask)
            else:
                cls_head = (
                    self.instance_class_embed
                    if (is_instance_prompt and self.instance_class_embed is not None)
                    else self.class_embed
                )
                outputs_class = cls_head(hs)

            box_head = (
                self.transformer.decoder.instance_bbox_embed
                if (is_instance_prompt and self.transformer.decoder.instance_bbox_embed is not None)
                else self.transformer.decoder.bbox_embed
            )
            outputs_coord = (inverse_sigmoid(reference_boxes) + box_head(hs)).sigmoid()
            outputs_boxes_xyxy = box_cxcywh_to_xyxy(outputs_coord)

            if dec_presence_out is not None:
                _update_out(out, "presence_logit_dec", dec_presence_out, update_aux=self.training)

            if self.supervise_joint_box_scores:
                assert dec_presence_out is not None
                prob_pres = dec_presence_out.clone().sigmoid()
                if self.detach_presence_in_joint_score:
                    prob_pres = prob_pres.detach()
                outputs_class = inverse_sigmoid(outputs_class.sigmoid() * prob_pres.unsqueeze(2)).clamp(min=-10.0, max=10.0)

            pred_logits_all = outputs_class[:, :, :num_o2o]
            pred_boxes_all = outputs_coord[:, :, :num_o2o]
            pred_boxes_xyxy_all = outputs_boxes_xyxy[:, :, :num_o2o]
            _update_out(out, "pred_logits", pred_logits_all, update_aux=self.training)
            _update_out(out, "pred_boxes", pred_boxes_all, update_aux=self.training)
            _update_out(out, "pred_boxes_xyxy", pred_boxes_xyxy_all, update_aux=self.training)
            if num_o2m > 0 and self.training:
                _update_out(out, "pred_logits_o2m", outputs_class[:, :, num_o2o:], update_aux=self.training)
                _update_out(out, "pred_boxes_o2m", outputs_coord[:, :, num_o2o:], update_aux=self.training)
                _update_out(out, "pred_boxes_xyxy_o2m", outputs_boxes_xyxy[:, :, num_o2o:], update_aux=self.training)

            if capture_aux:
                out["_all_pred_logits"] = pred_logits_all
                out["_all_pred_boxes_xyxy"] = pred_boxes_xyxy_all
                if dec_presence_out is not None:
                    out["_all_presence_logit_dec"] = dec_presence_out

        Sam3Image._run_decoder = _fast_run_decoder
        Sam3Image._update_scores_and_boxes = _fast_update_scores_and_boxes
        Sam3Image._eval_final_layer_patched = True


def _patch_decoder_layers_on_module(module: nn.Module) -> None:
    """Ensure every SAM 3 encoder/decoder/attention submodule on `module` dispatches to patched fast methods."""
    _patch_sam3_device_portability()
    from sam3.model.decoder import TransformerDecoder, TransformerDecoderLayer
    from sam3.model.encoder import TransformerEncoderFusion, TransformerEncoderLayer
    from sam3.model.model_misc import MultiheadAttention
    from sam3.model.sam3_image import Sam3Image

    for sub in module.modules():
        if isinstance(sub, TransformerDecoderLayer):
            sub.__dict__.pop("forward", None)
            sub.__dict__.pop("forward_ffn", None)
        elif isinstance(sub, TransformerDecoder):
            sub.__dict__.pop("forward", None)
            sub.__dict__.pop("_get_rpb_matrix", None)
        elif isinstance(sub, Sam3Image):
            sub.__dict__.pop("_run_decoder", None)
            sub.__dict__.pop("_update_scores_and_boxes", None)
        elif isinstance(sub, (TransformerEncoderFusion, TransformerEncoderLayer, MultiheadAttention)):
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
    nh = min(img_size, max(1, int(round(h * scale))))
    nw = min(img_size, max(1, int(round(w * scale))))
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
    nh = min(img_size, max(1, int(round(h * scale))))
    nw = min(img_size, max(1, int(round(w * scale))))
    if not rgb.flags.writeable:
        rgb = np.ascontiguousarray(rgb).copy()
    t = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)
    t = F.interpolate(
        t.unsqueeze(0),
        size=(nh, nw),
        mode="bilinear",
        align_corners=False,
        antialias=(t.device.type != "mps"),
    ).squeeze(0)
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
    if logits_224.device.type == "mps":
        logits_224 = logits_224.float().cpu()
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
        from open_clip.layers import LayerNorm
        from open_clip.transformer import Transformer

        vocab_size = 49408
        width = 512
        self.rank = int(rank)
        self.num_layers = int(num_layers)
        self.num_loops = int(num_loops)

        self.emb_u = nn.Embedding(vocab_size, self.rank)
        self.emb_u.weight.requires_grad_(False)
        self.emb_v = nn.Linear(self.rank, width, bias=False)

        self.positional_embedding = nn.Parameter(torch.zeros(32, width))
        self.transformer = Transformer(width=width, layers=self.num_layers, heads=8, act_layer=nn.GELU, norm_layer=LayerNorm)
        self.ln_final = LayerNorm(width)
        self.register_buffer(
            "attn_mask",
            torch.triu(torch.full((32, 32), float("-inf"), dtype=torch.float32), diagonal=1),
            persistent=False,
        )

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
        if not self.training and tok_ids.shape[1] > 2:
            nz = (tok_ids != 0).any(dim=0).nonzero(as_tuple=False)
            if nz.numel() > 0:
                active_len = min(int(tok_ids.shape[1]), max(2, int(nz[-1].item()) + 1))
                if active_len < tok_ids.shape[1]:
                    tok_ids = tok_ids[:, :active_len]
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
            try:
                from efficientvit.models.efficientvit.backbone import efficientvit_backbone_l1
                from efficientvit.models.nn.norm import set_norm_eps

                self.body = efficientvit_backbone_l1()
                set_norm_eps(self.body, 1e-6)
            except ImportError:
                from efficientvit.sam_model_zoo import create_efficientvit_sam_model

                self.body = create_efficientvit_sam_model("efficientvit-sam-l1", pretrained=False).image_encoder.backbone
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


class ConvNeXtGNBlock(nn.Module):
    """Volta/MPS-safe `7x7` depthwise ConvNeXt-GN block (`DW7x7(d) + GN(16) + 1x1 MLP(d -> 3d -> d)`)."""

    def __init__(self, dim: int = 256, mlp_ratio: int = 3, num_groups: int = 16):
        super().__init__()
        hidden = dim * mlp_ratio
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=False)
        self.norm = nn.GroupNorm(num_groups, dim)
        self.pw1 = nn.Conv2d(dim, hidden, kernel_size=1, bias=True)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(hidden, dim, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(_conv_dw_forward_volta_safe(self.dwconv, x))
        return x + self.pw2(self.act(self.pw1(h)))


_MPS_ADAPTIVE_POOL_CACHE: dict[tuple[int, int, int, int, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}


def _mps_adaptive_avg_pool2d(x: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
    """Exact GPU-native 2D adaptive average pooling on MPS via cached 1D bin-averaging matrices (`0` CPU syncs)."""
    h, w = int(x.shape[-2]), int(x.shape[-1])
    kh, kw = int(output_size[0]), int(output_size[1])
    if (h, w) == (kh, kw):
        return x
    dev = x.device
    dt = torch.float32
    key = (h, w, kh, kw, dev, dt)
    mats = _MPS_ADAPTIVE_POOL_CACHE.get(key)
    if mats is None:
        w_h = torch.zeros((kh, h), dtype=dt)
        for i in range(kh):
            s = (i * h) // kh
            e = ((i + 1) * h + kh - 1) // kh
            w_h[i, s:e] = 1.0 / float(max(1, e - s))
        w_w = torch.zeros((w, kw), dtype=dt)
        for j in range(kw):
            s = (j * w) // kw
            e = ((j + 1) * w + kw - 1) // kw
            w_w[s:e, j] = 1.0 / float(max(1, e - s))
        mats = (w_h.to(device=dev), w_w.to(device=dev))
        if len(_MPS_ADAPTIVE_POOL_CACHE) > 128:
            _MPS_ADAPTIVE_POOL_CACHE.clear()
        _MPS_ADAPTIVE_POOL_CACHE[key] = mats
    w_h, w_w = mats
    with torch.autocast(device_type=dev.type, enabled=False):
        out = torch.matmul(torch.matmul(w_h, x.float()), w_w)
    return out.to(dtype=x.dtype) if out.dtype != x.dtype else out


class SpatialReductionAttention(nn.Module):
    """Portable `16x16` spatial-reduction global SDPA block (`q` at `H×W`, pooled `k, v` at `16×16`)."""

    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 8,
        kv_heads: int = 4,
        pool_size: int = 16,
        num_groups: int = 16,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.kv_heads = kv_heads
        self.head_dim = dim // num_heads
        self.pool_size = pool_size
        self.norm_q = nn.GroupNorm(num_groups, dim)
        self.norm_kv = nn.GroupNorm(num_groups, dim)
        self.q_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.kv_proj = nn.Conv2d(dim, 2 * kv_heads * self.head_dim, kernel_size=1, bias=False)
        self.out_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q = self.q_proj(self.norm_q(x))
        kh, kw = min(h, self.pool_size), min(w, self.pool_size)
        if (h, w) == (kh, kw):
            x_sr = x
        elif x.device.type == "mps" and (h % kh != 0 or w % kw != 0):
            x_sr = _mps_adaptive_avg_pool2d(x, (kh, kw))
        else:
            x_sr = F.adaptive_avg_pool2d(x, (kh, kw))
        k, v = self.kv_proj(self.norm_kv(x_sr)).chunk(2, dim=1)
        q = q.flatten(2).view(b, self.num_heads, self.head_dim, h * w).transpose(2, 3)
        k = k.flatten(2).view(b, self.kv_heads, self.head_dim, kh * kw).transpose(2, 3)
        v = v.flatten(2).view(b, self.kv_heads, self.head_dim, kh * kw).transpose(2, 3)
        if self.kv_heads != self.num_heads:
            rep = self.num_heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        if k.dtype != q.dtype:
            k, v = k.to(dtype=q.dtype), v.to(dtype=q.dtype)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(2, 3).reshape(b, c, h, w)
        return x + self.out_proj(attn)


class PyramidNeck(nn.Module):
    """Unified multi-scale `[4, 8, 16]` pyramid neck supporting `"dual"`, `"shared_lite"`, and `"shared_global"`.

    Registers the exact same submodule attribute names for `"dual"` and `"shared_lite"` (`0` `state_dict` key changes),
    and adds `"shared_global"` (`2x DW7x7 ConvNeXt-GN + 16x16 global SDPA` on `256`-d `p2`, `-9.68M` params).
    """

    def __init__(
        self,
        in_channels: tuple[int, int, int, int, int] = (32, 64, 128, 256, 512),
        variant: str = "dual",
        mid_dim: int = 384,
        d_model: int = 256,
    ):
        super().__init__()
        if variant not in NECK_VARIANTS:
            raise ValueError(f"Unsupported neck variant={variant!r}; expected {NECK_VARIANTS}")
        c0, c1, c2, c3, c4 = in_channels
        self.variant = variant
        self.has_s0 = c0 > 0
        self.shares_highres = variant in ("shared_lite", "shared_global")

        if variant == "shared_global":
            p2_dim = d_model
            self.lat_s2 = nn.Sequential(nn.Conv2d(c2, d_model, 1, bias=False), nn.GroupNorm(16, d_model))
            self.lat_s3 = nn.Sequential(nn.Conv2d(c3, d_model, 1, bias=False), nn.GroupNorm(16, d_model))
            self.lat_s4 = nn.Sequential(nn.Conv2d(c4, d_model, 1, bias=False), nn.GroupNorm(16, d_model))
            self.fuse_p2 = nn.Sequential(
                ConvNeXtGNBlock(d_model, mlp_ratio=3, num_groups=16),
                ConvNeXtGNBlock(d_model, mlp_ratio=3, num_groups=16),
                SpatialReductionAttention(d_model, num_heads=8, kv_heads=4, pool_size=16, num_groups=16),
            )
            self.norm_p2 = nn.GroupNorm(16, d_model)
            self.out_p2 = nn.Conv2d(d_model, d_model, kernel_size=1, bias=True)
        else:
            p2_dim = mid_dim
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

        if variant == "dual_global":
            self.p2_global: nn.Module | None = SpatialReductionAttention(
                d_model, num_heads=8, kv_heads=4, pool_size=16, num_groups=16
            )
            nn.init.zeros_(self.p2_global.out_proj.weight)
            nn.init.zeros_(self.p2_global.out_proj.bias)
        else:
            self.p2_global = None

        if variant in ("dual", "dual_global"):
            self.cfpn1_lat = nn.Conv2d(c2, d_model, 1, bias=False)
            self.cfpn1_top = nn.Conv2d(p2_dim, d_model, 1, bias=False)
            self.cfpn1_norm = nn.GroupNorm(16, d_model)
            self.cfpn1_out = nn.Sequential(
                nn.Conv2d(d_model, d_model, 3, padding=1, bias=False), nn.GroupNorm(16, d_model),
                nn.GELU(), nn.Conv2d(d_model, d_model, 1, bias=True),
            )
            self.cfpn0_lat = nn.Conv2d(c1, d_model, 1, bias=False)
            self.cfpn0_top = nn.Conv2d(d_model, d_model, 1, bias=False)
            self.cfpn0_norm = nn.GroupNorm(16, d_model)
            self.cfpn0_out = nn.Sequential(
                nn.Conv2d(d_model, d_model, 3, padding=1, bias=False), nn.GroupNorm(16, d_model),
                nn.GELU(), nn.Conv2d(d_model, d_model, 1, bias=True),
            )
            self.int_proj = nn.Conv2d(d_model, d_model, kernel_size=1, bias=True)

        self.lat_s1 = nn.Conv2d(c2, d_model, 1, bias=False)
        self.top_p1: nn.Module = nn.Identity() if variant == "shared_global" else nn.Conv2d(p2_dim, d_model, 1, bias=False)
        self.norm_p1 = nn.GroupNorm(16, d_model)
        if variant in ("dual", "dual_global"):
            self.hr1 = nn.Sequential(
                nn.Conv2d(d_model, 64, 3, padding=1, bias=False), nn.GroupNorm(16, 64),
                nn.GELU(), nn.Conv2d(64, 64, 1, bias=True),
            )
        self.lat_s0 = nn.Conv2d(c1, 128, 1, bias=False)
        self.top_p0 = nn.Conv2d(d_model, 128, 1, bias=False)
        self.norm_p0 = nn.GroupNorm(16, 128)
        if variant in ("dual", "dual_global"):
            self.hr0 = nn.Sequential(
                nn.Conv2d(128, 32, 3, padding=1, bias=False), nn.GroupNorm(8, 32),
                nn.GELU(), nn.Conv2d(32, 32, 1, bias=True),
            )
        if self.has_s0:
            s0_out = 128 if self.shares_highres else 32
            self.s0_edge = nn.Conv2d(c0, s0_out, kernel_size=3, stride=2, padding=1, bias=True)
            nn.init.zeros_(self.s0_edge.weight)
            nn.init.zeros_(self.s0_edge.bias)
        if self.shares_highres:
            self.cfpn1_proj = nn.Sequential(nn.Conv2d(d_model, d_model, 1, bias=False), nn.GroupNorm(16, d_model))
            self.cfpn0_proj = nn.Sequential(nn.Conv2d(128, d_model, 1, bias=False), nn.GroupNorm(16, d_model))
            self.int_proj = nn.Conv2d(d_model, d_model, kernel_size=1, bias=True)
            self.hr1 = nn.Sequential(
                nn.Conv2d(d_model, 64, 3, padding=1, bias=False), nn.GroupNorm(16, 64),
                nn.GELU(), nn.Conv2d(64, 64, 1, bias=True),
            )
            self.hr0 = nn.Sequential(
                nn.Conv2d(128, 32, 3, padding=1, bias=False), nn.GroupNorm(8, 32),
                nn.GELU(), nn.Conv2d(32, 32, 1, bias=True),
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
        if self.p2_global is not None:
            fpn2 = self.p2_global(fpn2)
        return p2_mid, fpn2

    def encode_shared_highres(
        self,
        bb: dict[str, torch.Tensor],
        p2_mid: torch.Tensor,
        need_p0: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        s1, s2 = bb["s1"], bb["s2"]
        h2, w2 = s2.shape[-2:]
        p1_mid = F.gelu(
            self.norm_p1(self.lat_s1(s2) + F.interpolate(self.top_p1(p2_mid), size=(h2, w2), mode="bilinear", align_corners=False))
        )
        if not need_p0:
            return p1_mid, None
        h1, w1 = s1.shape[-2:]
        p0_mid = F.gelu(
            self.norm_p0(self.lat_s0(s1) + F.interpolate(self.top_p0(p1_mid), size=(h1, w1), mode="bilinear", align_corners=False))
        )
        if self.shares_highres and self.has_s0 and "s0" in bb:
            p0_mid = p0_mid + self.s0_edge(bb["s0"])
        return p1_mid, p0_mid

    def encode_concept(
        self,
        bb: dict[str, torch.Tensor],
        p2_mid: torch.Tensor,
        fpn2: torch.Tensor,
        shared_hr: tuple[torch.Tensor, torch.Tensor | None] | None = None,
        need_p0: bool = True,
    ) -> list[torch.Tensor]:
        if self.shares_highres:
            if shared_hr is None:
                p1_mid, p0_mid = self.encode_shared_highres(bb, p2_mid, need_p0=need_p0)
            else:
                p1_mid, p0_mid = shared_hr
                if need_p0 and p0_mid is None:
                    _, p0_mid = self.encode_shared_highres(bb, p2_mid, need_p0=True)
            if not need_p0:
                return [self.cfpn1_proj(p1_mid), fpn2]
            assert p0_mid is not None
            return [self.cfpn0_proj(p0_mid), self.cfpn1_proj(p1_mid), fpn2]
        s1, s2 = bb["s1"], bb["s2"]
        h2, w2 = s2.shape[-2:]
        c1_mid = F.gelu(
            self.cfpn1_norm(self.cfpn1_lat(s2) + F.interpolate(self.cfpn1_top(p2_mid), size=(h2, w2), mode="bilinear", align_corners=False))
        )
        if not need_p0:
            return [self.cfpn1_out(c1_mid), fpn2]
        h1, w1 = s1.shape[-2:]
        c0_mid = F.gelu(
            self.cfpn0_norm(self.cfpn0_lat(s1) + F.interpolate(self.cfpn0_top(c1_mid), size=(h1, w1), mode="bilinear", align_corners=False))
        )
        return [self.cfpn0_out(c0_mid), self.cfpn1_out(c1_mid), fpn2]

    def encode_interactive(
        self,
        bb: dict[str, torch.Tensor],
        p2_mid: torch.Tensor,
        fpn2: torch.Tensor,
        shared_hr: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        p1_mid, p0_mid = self.encode_shared_highres(bb, p2_mid) if shared_hr is None else shared_hr
        emb2 = self.int_proj(fpn2)
        hr0 = self.hr0(p0_mid)
        if not self.shares_highres and self.has_s0 and "s0" in bb:
            hr0 = hr0 + self.s0_edge(bb["s0"])
        return emb2, [hr0, self.hr1(p1_mid)]

    def concept_proj_modules(self) -> list[nn.Module]:
        return [self.cfpn1_proj, self.cfpn0_proj] if self.shares_highres else self.concept_highres_modules()

    def concept_highres_modules(self) -> list[nn.Module]:
        if not self.shares_highres:
            return [
                self.cfpn1_lat, self.cfpn1_top, self.cfpn1_norm, self.cfpn1_out,
                self.cfpn0_lat, self.cfpn0_top, self.cfpn0_norm, self.cfpn0_out,
            ]
        mods: list[nn.Module] = [
            self.lat_s1, self.top_p1, self.norm_p1,
            self.lat_s0, self.top_p0, self.norm_p0,
            self.cfpn1_proj, self.cfpn0_proj,
        ]
        if self.has_s0:
            mods.append(self.s0_edge)
        return mods

    def interactive_modules(self) -> list[nn.Module]:
        if self.shares_highres:
            return [self.int_proj, self.hr1, self.hr0]
        mods: list[nn.Module] = [
            self.int_proj, self.lat_s1, self.top_p1, self.norm_p1, self.hr1,
            self.lat_s0, self.top_p0, self.norm_p0, self.hr0,
        ]
        if self.has_s0:
            mods.append(self.s0_edge)
        return mods

    def forward(self, bb: dict[str, torch.Tensor]) -> tuple[list[torch.Tensor], torch.Tensor, list[torch.Tensor]]:
        p2_mid, fpn2 = self.encode_p2(bb)
        shared_hr = self.encode_shared_highres(bb, p2_mid) if self.shares_highres else None
        return (
            self.encode_concept(bb, p2_mid, fpn2, shared_hr=shared_hr),
            *self.encode_interactive(bb, p2_mid, fpn2, shared_hr=shared_hr),
        )


class DualPyramidNeck(PyramidNeck):
    def __init__(self, in_channels: tuple[int, int, int, int, int] = (32, 64, 128, 256, 512), mid_dim: int = 384, d_model: int = 256):
        super().__init__(in_channels=in_channels, variant="dual", mid_dim=mid_dim, d_model=d_model)


class SharedLitePyramidNeck(PyramidNeck):
    def __init__(self, in_channels: tuple[int, int, int, int, int] = (32, 64, 128, 256, 512), mid_dim: int = 384, d_model: int = 256):
        super().__init__(in_channels=in_channels, variant="shared_lite", mid_dim=mid_dim, d_model=d_model)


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


def collate_text_cache(
    pairs: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenate cached `(lf_i (L_i, 1, D), lm_i (1, L_i))` pairs safely when causal trimming produces variable `L_i`."""
    max_l = max(int(p[0].shape[0]) for p in pairs)
    if all(int(p[0].shape[0]) == max_l for p in pairs):
        return (
            torch.cat([p[0] for p in pairs], dim=1),
            torch.cat([p[1] for p in pairs], dim=0),
        )
    lfs, lms = [], []
    for lf_i, lm_i in pairs:
        li = int(lf_i.shape[0])
        if li < max_l:
            pad_n = max_l - li
            lf_i = F.pad(lf_i, (0, 0, 0, 0, 0, pad_n), value=0.0)
            lm_i = F.pad(lm_i, (0, pad_n), value=True)
        lfs.append(lf_i)
        lms.append(lm_i)
    return torch.cat(lfs, dim=1), torch.cat(lms, dim=0)


DEFAULT_RELEASE_CKPT_NAME = "efficientvit_sam3_136m.pt"
DEFAULT_RELEASE_CKPT_URL = (
    "https://github.com/HAvlani/sam3-efficientvit-distillation/releases/download/v3.0/efficientvit_sam3_136m.pt"
)


def fuse_eval_conv_bn(module: nn.Module) -> int:
    """Algebraically fuse eval-mode `ConvLayer` (`Conv2d + BatchNorm2d`) pairs for zero-overhead inference."""
    try:
        from efficientvit.models.nn.ops import ConvLayer
    except ImportError:
        return 0
    n_fused = 0
    for sub in module.modules():
        if (
            isinstance(sub, ConvLayer)
            and isinstance(getattr(sub, "conv", None), nn.Conv2d)
            and isinstance(getattr(sub, "norm", None), nn.BatchNorm2d)
        ):
            sub.conv = torch.nn.utils.fuse_conv_bn_eval(sub.conv.eval(), sub.norm.eval())
            sub.norm = None
            n_fused += 1
    return n_fused


def _to_mps_optimal_dtypes(module: nn.Module) -> nn.Module:
    """Store Conv/Linear/Embedding weights in FP16 (3x lower MPS RAM, 0 autocast cache duplication) while keeping Norms FP32."""
    module.half()
    for sub in module.modules():
        if isinstance(sub, (nn.LayerNorm, nn.GroupNorm, nn.modules.batchnorm._BatchNorm)):
            sub.float()
    return module


class SAM3StudentPredictor:
    """5-mode research predictor for `SAM3StudentModel` on CUDA / MPS / CPU."""

    def __init__(self, model: SAM3StudentModel, tokenizer: Any, device: str):
        self._device = torch.device(device)
        self.device = str(device)
        is_cuda = self._device.type == "cuda"
        is_mps = self._device.type == "mps"
        model = model.eval()
        fuse_eval_conv_bn(model)
        if is_mps:
            _to_mps_optimal_dtypes(model)
        elif not is_cuda:
            model = model.float()
        self.model = model.to(self._device).eval()
        self.tokenizer = tokenizer
        self._amp_dtype = (
            torch.bfloat16
            if (is_cuda and cuda_supports_hw_bf16())
            else (torch.float16 if (is_cuda or is_mps) else torch.float32)
        )
        self._state: dict[str, Any] = {}
        self._text_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._x_buf: torch.Tensor | None = None

    def _autocast(self):
        if self._device.type in ("cuda", "mps"):
            return torch.autocast(device_type=self._device.type, dtype=self._amp_dtype, enabled=True)
        return contextlib.nullcontext()

    def _require_image(self) -> None:
        if not self._state:
            raise RuntimeError("Call set_image(rgb) before calling predict_*().")

    def clear_text_cache(self, include_visual: bool = False) -> None:
        self._text_cache.clear()
        if include_visual:
            self.model._visual_text_cache = None

    def set_resolution(self, img_size: int) -> None:
        """Dynamically switch inference resolution (e.g. `896` for max speed or `1024` for high-res)."""
        s = int(img_size)
        if s <= 0 or (s % 16) != 0:
            raise ValueError(f"img_size must be a positive multiple of 16, got {img_size}")
        g = s // 16
        self.model.img_size = s
        self.model.grid_size = g
        pe = self.model.prompt_encoder
        pe.image_embedding_size = (g, g)
        pe.input_image_size = (s, s)
        pe.mask_input_size = (4 * g, 4 * g)
        self._state.clear()
        self._x_buf = None

    @classmethod
    def from_pretrained(
        cls,
        ckpt_path: str | Path = Path("checkpoints") / DEFAULT_RELEASE_CKPT_NAME,
        repos_dir: str | Path = AUTO_REPOS_DIR,
        device: str | None = None,
        auto_download: bool = True,
        img_size: int | None = None,
    ) -> "SAM3StudentPredictor":
        ckpt_p = Path(ckpt_path)
        if not ckpt_p.exists() and auto_download and ckpt_p.name == DEFAULT_RELEASE_CKPT_NAME:
            import urllib.request

            ckpt_p.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = ckpt_p.with_suffix(".pt.download")
            print(f"[EfficientViT-SAM3] Downloading {DEFAULT_RELEASE_CKPT_NAME} -> {ckpt_p} ...", flush=True)
            try:
                urllib.request.urlretrieve(DEFAULT_RELEASE_CKPT_URL, str(tmp_p))
                os.replace(tmp_p, ckpt_p)
            except Exception as exc:
                if tmp_p.exists():
                    tmp_p.unlink()
                raise RuntimeError(
                    f"Checkpoint not found at {ckpt_p} and auto-download from {DEFAULT_RELEASE_CKPT_URL} failed: {exc}"
                ) from exc
        if device is None:
            device = "cuda" if torch.cuda.is_available() else ("mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu")
        load_dev = "cpu" if str(device) == "mps" else device
        model, _ = load_student_model(ckpt_p, repos_dir=repos_dir, device=load_dev, eval_mode=True)
        inst = cls(model=model, tokenizer=build_sam3_tokenizer(repos_dir), device=device)
        if img_size is not None and int(img_size) != int(inst.model.img_size):
            inst.set_resolution(int(img_size))
        return inst

    @torch.inference_mode()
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
        return collate_text_cache([self._text_cache[p] for p in normed])

    @torch.inference_mode()
    def set_image(self, rgb: np.ndarray) -> None:
        s = self.model.img_size
        x, (nh, nw), orig_hw = preprocess_letterbox(rgb, img_size=s)
        if self._device.type == "mps":
            if self._x_buf is None or self._x_buf.shape[-2:] != (s, s) or self._x_buf.device != self._device:
                self._x_buf = torch.empty((1, 3, s, s), dtype=torch.float32, device=self._device)
            self._x_buf.copy_(x.unsqueeze(0))
            x_in = self._x_buf
        else:
            x_in = x.unsqueeze(0).to(self.device)
        hw56 = [(max(1, round(nh / 16.0)), max(1, round(nw / 16.0)))]
        with self._autocast():
            bb = self.model.trunk(x_in)
            p2_mid, fpn2 = self.model.neck.encode_p2(bb)
        self._state = {
            "bb": bb,
            "p2_mid": p2_mid,
            "fpn2": fpn2,
            "shared_hr": None,
            "concept_fpn": None,
            "interactive_feats": None,
            "dummy_geo": None,
            "lb_hw": (nh, nw),
            "hw56": hw56,
            "orig_hw": orig_hw,
        }

    @torch.inference_mode()
    def _get_shared_hr(self, need_p0: bool = True) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        if self.model.neck.shares_highres:
            cur = self._state["shared_hr"]
            if cur is None or (need_p0 and cur[1] is None):
                with self._autocast():
                    self._state["shared_hr"] = self.model.neck.encode_shared_highres(
                        self._state["bb"], self._state["p2_mid"], need_p0=need_p0
                    )
        return self._state["shared_hr"]

    @torch.inference_mode()
    def _get_interactive_feats(self) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if self._state["interactive_feats"] is None:
            hr = self._get_shared_hr(need_p0=True)
            with self._autocast():
                self._state["interactive_feats"] = self.model.neck.encode_interactive(
                    self._state["bb"], self._state["p2_mid"], self._state["fpn2"], shared_hr=hr
                )
        return self._state["interactive_feats"]

    @torch.inference_mode()
    def _get_concept_fpn(self) -> list[torch.Tensor]:
        if self._state["concept_fpn"] is None:
            need_p0 = self.model.pixel_decoder_stages > 1
            hr = self._get_shared_hr(need_p0=need_p0)
            with self._autocast():
                self._state["concept_fpn"] = self.model.neck.encode_concept(
                    self._state["bb"], self._state["p2_mid"], self._state["fpn2"], shared_hr=hr, need_p0=need_p0
                )
        return self._state["concept_fpn"]

    @torch.inference_mode()
    def predict_points(
        self,
        point_coords: np.ndarray,
        point_labels: np.ndarray,
        mask_input: torch.Tensor | None = None,
        multimask_output: bool = True,
        return_all_masks: bool = False,
        return_logits_only: bool = False,
    ) -> tuple[Any, ...]:
        self._require_image()
        nh, nw = self._state["lb_hw"]
        oh, ow = self._state["orig_hw"]
        pts = np.asarray(point_coords, dtype=np.float32).reshape(-1, 2).copy()
        pts[:, 0] = np.clip(pts[:, 0], 0.0, float(ow)) * (float(nw) / max(1, ow))
        pts[:, 1] = np.clip(pts[:, 1], 0.0, float(oh)) * (float(nh) / max(1, oh))
        pt_t = torch.from_numpy(pts).unsqueeze(0).to(self.device)
        lb_t = torch.as_tensor(np.asarray(point_labels, dtype=np.int64).reshape(-1), dtype=torch.int64, device=self.device).unsqueeze(0)
        if mask_input is not None:
            mask_input = torch.as_tensor(mask_input, dtype=torch.float32, device=self.device)
            if mask_input.ndim == 2:
                mask_input = mask_input[None, None]
            elif mask_input.ndim == 3:
                mask_input = mask_input.unsqueeze(1)
            mask_input = mask_input.clamp(-32.0, 32.0)
        emb2, hr_feats = self._get_interactive_feats()
        with self._autocast():
            m, iou = self.model.decode_interactive(
                emb2, hr_feats, points=(pt_t, lb_t), mask_input=mask_input, multimask_output=multimask_output
            )
        best = int(iou[0].argmax().item()) if multimask_output else 0
        low_res_best = m[:, best : best + 1].clamp(-32.0, 32.0)
        if return_all_masks:
            all_masks = unpad_mask_logits(m[0], nh, nw, oh, ow, img_size=self.model.img_size)
            all_ious = iou[0].float().cpu().numpy()
            return all_masks, all_ious, best, low_res_best
        if return_logits_only:
            return None, float(iou[0, best].item()), low_res_best
        mask_np = unpad_mask_logits(m[0, best : best + 1], nh, nw, oh, ow, img_size=self.model.img_size)[0]
        return mask_np, float(iou[0, best].item()), low_res_best

    @torch.inference_mode()
    def predict_box(self, box_xyxy: np.ndarray, multimask_output: bool = False) -> tuple[np.ndarray, float]:
        self._require_image()
        nh, nw = self._state["lb_hw"]
        oh, ow = self._state["orig_hw"]
        x1, y1, x2, y2 = [float(v) for v in np.asarray(box_xyxy, dtype=np.float32).reshape(4)]
        x1, x2 = max(0.0, min(float(ow), min(x1, x2))), max(0.0, min(float(ow), max(x1, x2)))
        y1, y2 = max(0.0, min(float(oh), min(y1, y2))), max(0.0, min(float(oh), max(y1, y2)))
        b = np.array([x1, y1, x2, y2], dtype=np.float32)
        b[[0, 2]] *= float(nw) / max(1, ow)
        b[[1, 3]] *= float(nh) / max(1, oh)
        emb2, hr_feats = self._get_interactive_feats()
        with self._autocast():
            m, iou = self.model.decode_interactive(
                emb2, hr_feats, boxes=torch.from_numpy(b).unsqueeze(0).to(self.device), multimask_output=multimask_output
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
        pos_p: list[int] = []
        k_idx_by_bi: dict[int, torch.Tensor] = {}
        for bi in range(probs.shape[0]):
            k_raw = torch.nonzero(probs[bi] > threshold, as_tuple=False).squeeze(-1)
            if k_raw.numel() > 0:
                pos_p.append(bi)
                k_idx_by_bi[bi] = k_raw[torch.argsort(probs[bi, k_raw], descending=True)[:max_inst]]
        seg_by_bi: dict[int, torch.Tensor] = {}
        if pos_p:
            cfpn = self._get_concept_fpn()
            with self._autocast():
                seg_out = self.model.decode_concept_masks(
                    cfpn, out, prompt_indices=pos_p, query_indices=[k_idx_by_bi[bi] for bi in pos_p]
                )
            for local_i, bi in enumerate(pos_p):
                seg_by_bi[bi] = seg_out["pred_masks_list"][local_i]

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
            k_idx = k_idx_by_bi[bi]
            masks_np = unpad_mask_logits(seg_by_bi[bi], nh, nw, oh, ow, img_size=self.model.img_size)
            results.append({
                "present": True,
                "presence_score": float(pres[bi].item()),
                "masks": masks_np,
                "union_mask": masks_np.any(axis=0),
                "boxes": boxes_lb_to_orig_xyxy(boxes_n[bi, k_idx], nh, nw, oh, ow, img_size=self.model.img_size),
                "scores": probs[bi, k_idx].float().cpu().numpy(),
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
                out, _ = self.model.forward_grounding(
                    [self._state["fpn2"]], lf, lm,
                    valid_hw56=self._state["hw56"],
                    cached_dummy_geo=self._state.get("dummy_geo"),
                )
            if self._state.get("dummy_geo") is None and "_dummy_geo" in out:
                self._state["dummy_geo"] = out["_dummy_geo"]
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
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        x1n = max(0.0, min(1.0, (x1 * nw / max(1, ow)) / s))
        x2n = max(0.0, min(1.0, (x2 * nw / max(1, ow)) / s))
        y1n = max(0.0, min(1.0, (y1 * nh / max(1, oh)) / s))
        y2n = max(0.0, min(1.0, (y2 * nh / max(1, oh)) / s))
        box_c = torch.tensor([[[0.5 * (x1n + x2n), 0.5 * (y1n + y2n), max(1e-4, x2n - x1n), max(1e-4, y2n - y1n)]]], device=self.device)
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
        max_inst: int = 50,
    ) -> dict[str, Any]:
        self._require_image()
        pts = np.asarray(click_xy, dtype=np.float32).reshape(-1, 2)
        lbls = np.ones((len(pts),), dtype=np.int64) if point_labels is None else np.asarray(point_labels, dtype=np.int64).reshape(-1)
        seed_mask, seed_iou, _ = self.predict_points(pts, lbls, multimask_output=(len(pts) == 1))
        oh, ow = self._state["orig_hw"]
        ys, xs = np.where(seed_mask)
        if len(xs) > 0:
            seed_box = np.array([float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())], dtype=np.float32)
        else:
            x0, y0 = float(pts[0, 0]), float(pts[0, 1])
            seed_box = np.array([max(0.0, x0 - 8.0), max(0.0, y0 - 8.0), min(float(ow), x0 + 8.0), min(float(oh), y0 + 8.0)], dtype=np.float32)
        ex_out = self.predict_exemplar(seed_box, threshold=threshold, max_inst=max_inst)
        ex_out["seed_mask"] = seed_mask
        ex_out["seed_box"] = seed_box
        ex_out["seed_iou"] = float(seed_iou)
        ex_out["union_mask"] = np.logical_or(ex_out["union_mask"], seed_mask)
        if bool(seed_mask.any()):
            ex_out["present"] = True
        return ex_out
