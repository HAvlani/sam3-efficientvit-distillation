"""Runtime device-portability and Apple Silicon MPS fast-path patches for upstream SAM 3."""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT_DIR = Path(__file__).resolve().parent.parent
AUTO_REPOS_DIR = os.environ.get("TINYML_REPOS_DIR", str(_ROOT_DIR / "repos"))
AUTO_DATA_DIR = os.environ.get("TINYML_DATA_DIR", str(_ROOT_DIR / "data"))
_MPS_POOL_CACHE: dict[tuple[int, int, str, torch.dtype], torch.Tensor] = {}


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
