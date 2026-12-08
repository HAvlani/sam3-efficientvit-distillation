"""Runtime device-portability and MPS/CUDA fast-path patches for upstream SAM 3."""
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
_MPS_POOL_CACHE: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}
_HALF = (torch.float16, torch.bfloat16)


def ensure_repo_paths(repos_dir: str | Path = AUTO_REPOS_DIR) -> None:
    """Register `efficientvit`/`sam3` paths and lightweight `triton`/`onnx` shims when absent."""
    try:
        import triton  # noqa: F401
    except ImportError:
        if "triton" not in sys.modules:
            # Import torchvision before shimming triton so torch._inductor detects triton as absent cleanly.
            try:
                import torchvision.ops  # noqa: F401
            except Exception:
                pass
            tl = types.ModuleType("triton.language")
            tl.constexpr = int  # type: ignore[attr-defined]
            tl.dtype = type("dtype", (), {})  # type: ignore[attr-defined]
            tr = types.ModuleType("triton")
            tr.__path__ = []  # type: ignore[attr-defined]
            tr.jit = lambda fn=None, **_kw: (fn if fn is not None else (lambda f: f))  # type: ignore[attr-defined]
            tr.autotune = tr.heuristics = lambda *_a, **_kw: (lambda f: f)  # type: ignore[attr-defined]
            tr.Config = lambda *_a, **_kw: None  # type: ignore[attr-defined]
            tr.cdiv = lambda x, y: (x + y - 1) // y  # type: ignore[attr-defined]
            tr.next_power_of_2 = lambda n: 1 << (max(1, n) - 1).bit_length()  # type: ignore[attr-defined]
            tr.language = tl  # type: ignore[attr-defined]
            sys.modules["triton"], sys.modules["triton.language"] = tr, tl
    try:
        import onnx  # noqa: F401
    except Exception:
        sys.modules.setdefault("onnx", types.ModuleType("onnx"))
    for sub in ("efficientvit", "sam3"):
        p = str(Path(repos_dir) / sub)
        if p not in sys.path:
            sys.path.insert(0, p)


def reset_leaked_cuda_autocast() -> None:
    """Unwind any leaked global `torch.autocast('cuda')` from SAM 3 imports/builders."""
    while True:
        n1 = torch.autocast_increment_nesting()
        torch.autocast_decrement_nesting()
        if n1 - 1 <= 0:
            break
        torch.autocast_decrement_nesting()
    if torch.cuda.is_available():
        torch.set_autocast_enabled("cuda", False)
    torch.set_autocast_enabled("cpu", False)
    torch.set_autocast_cache_enabled(True)
    torch.clear_autocast_cache()


def cuda_supports_hw_bf16() -> bool:
    """True only on Ampere+ (`sm_80+`) GPUs with native BF16 Tensor Cores."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def _mps_roi_align_2d(
    img_feats: torch.Tensor, rois: list[torch.Tensor] | tuple[torch.Tensor, ...], roi_size: int | tuple[int, int]
) -> torch.Tensor:
    """Exact GPU-native `roi_align(spatial_scale=1.0, sampling_ratio=-1, aligned=False)` via `F.grid_sample`."""
    ph, pw = (int(roi_size), int(roi_size)) if isinstance(roi_size, int) else (int(roi_size[0]), int(roi_size[1]))
    _, c, h, w = img_feats.shape
    dev = img_feats.device
    rois_list = list(rois)
    if sum(int(r.shape[0]) for r in rois_list) == 0:
        return img_feats.new_zeros((0, c, ph, pw), dtype=torch.float32)

    with torch.autocast(device_type=dev.type, enabled=False):
        feats_f = img_feats.float()
        all_boxes = torch.cat([r.float() for r in rois_list if r.shape[0] > 0], dim=0)
        bw_all, bh_all = (all_boxes[:, 2] - all_boxes[:, 0]).clamp(min=1.0), (all_boxes[:, 3] - all_boxes[:, 1]).clamp(min=1.0)
        gh_gw_all = torch.stack([torch.ceil(bh_all / ph).long().clamp(min=1), torch.ceil(bw_all / pw).long().clamp(min=1)], -1).tolist()
        outs: list[torch.Tensor] = []
        off = 0
        for b_idx, boxes in enumerate(rois_list):
            nb = int(boxes.shape[0])
            if nb == 0:
                continue
            bx, bw, bh, gh_gw_b = all_boxes[off : off + nb], bw_all[off : off + nb], bh_all[off : off + nb], gh_gw_all[off : off + nb]
            off += nb
            bin_w, bin_h, x1, y1 = bw / pw, bh / ph, bx[:, 0], bx[:, 1]
            groups: dict[tuple[int, int], list[int]] = {}
            for i, (gh, gw) in enumerate(gh_gw_b):
                groups.setdefault((int(gh), int(gw)), []).append(i)
            res_b = torch.empty((nb, c, ph, pw), device=dev, dtype=torch.float32) if len(groups) > 1 else None
            for (gh, gw), idxs in groups.items():
                idx_t = None if len(groups) == 1 else torch.tensor(idxs, device=dev, dtype=torch.long)
                x1_g, y1_g, bw_g, bh_g = (x1, y1, bin_w, bin_h) if idx_t is None else (x1[idx_t], y1[idx_t], bin_w[idx_t], bin_h[idx_t])
                k = int(x1_g.shape[0])
                ys = y1_g[:, None] + ((torch.arange(ph * gh, device=dev, dtype=torch.float32) + 0.5) / gh)[None, :] * bh_g[:, None]
                xs = x1_g[:, None] + ((torch.arange(pw * gw, device=dev, dtype=torch.float32) + 0.5) / gw)[None, :] * bw_g[:, None]
                valid = ((ys >= -1.0) & (ys <= float(h)))[:, :, None] & ((xs >= -1.0) & (xs <= float(w)))[:, None, :]
                gx = (2.0 * xs.clamp(0.0, max(0, w - 1)) / max(1, w - 1) - 1.0) if w > 1 else torch.zeros_like(xs)
                gy = (2.0 * ys.clamp(0.0, max(0, h - 1)) / max(1, h - 1) - 1.0) if h > 1 else torch.zeros_like(ys)
                grid = torch.stack([gx[:, None, :].expand(k, ph * gh, pw * gw), gy[:, :, None].expand(k, ph * gh, pw * gw)], -1).reshape(1, k * ph * gh, pw * gw, 2)
                samp = F.grid_sample(feats_f[b_idx : b_idx + 1], grid, mode="bilinear", padding_mode="zeros", align_corners=True)
                pooled = (samp.view(c, k, ph * gh, pw * gw).permute(1, 0, 2, 3) * valid.unsqueeze(1)).view(k, c, ph, gh, pw, gw).mean(dim=(3, 5))
                if res_b is None:
                    res_b = pooled
                else:
                    res_b[idx_t] = pooled
            outs.append(res_b)  # type: ignore[arg-type]
        return outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)


def _to_dt(dt: torch.dtype | None, *xs: torch.Tensor | None) -> Any:
    if dt is None:
        return xs[0] if len(xs) == 1 else xs
    res = tuple((x.to(dtype=dt) if (x is not None and x.is_floating_point() and x.dtype != dt) else x) for x in xs)
    return res[0] if len(res) == 1 else res


def _merge_sdpa_masks(attn_mask, kpm, attn_bias, bsz: int, nh: int, tgt_len: int, src_len: int, q_dt: torch.dtype, dev: torch.device):
    if attn_mask is None and kpm is None and attn_bias is None:
        return None
    if attn_mask is not None:
        attn_mask = attn_mask.to(torch.bool) if attn_mask.dtype == torch.uint8 else attn_mask
        attn_mask = attn_mask.view(1, 1, tgt_len, src_len) if attn_mask.dim() == 2 else (
            attn_mask.unsqueeze(0) if attn_mask.size(0) == 1 else attn_mask.view(bsz, nh, tgt_len, src_len)
        )
    if kpm is not None:
        if kpm.dtype == torch.bool:
            km = kpm.view(bsz, 1, 1, src_len)
            if attn_mask is None:
                attn_mask = torch.zeros((bsz, 1, 1, src_len), dtype=q_dt, device=dev).masked_fill_(km, float("-inf"))
            elif attn_mask.dtype == torch.bool:
                attn_mask = attn_mask.logical_or(km)
            else:
                attn_mask = attn_mask.to(dtype=q_dt).masked_fill(km, float("-inf"))
        else:
            kf = kpm.to(dtype=q_dt).view(bsz, 1, 1, src_len)
            attn_mask = kf if attn_mask is None else (attn_mask.to(dtype=q_dt) + kf)
    if attn_mask is not None:
        attn_mask = torch.zeros_like(attn_mask, dtype=q_dt).masked_fill_(attn_mask, float("-inf")) if attn_mask.dtype == torch.bool else _to_dt(q_dt, attn_mask)
    return attn_mask if attn_bias is None else (attn_bias.to(dtype=q_dt) if attn_mask is None else attn_mask + attn_bias.to(dtype=q_dt))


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

    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)

    try:
        from efficientvit.models.nn.ops import LiteMLA
        if not getattr(LiteMLA, "_mps_fp32_patched", False):
            LiteMLA._orig_relu_linear_att, LiteMLA._orig_relu_quadratic_att = LiteMLA.relu_linear_att, LiteMLA.relu_quadratic_att
            def _lin(self, qkv):
                if qkv.device.type == "mps":
                    with torch.autocast(device_type="mps", enabled=False):
                        return LiteMLA._orig_relu_linear_att(self, qkv.float())
                return LiteMLA._orig_relu_linear_att(self, qkv)
            def _quad(self, qkv):
                if qkv.device.type == "mps":
                    with torch.autocast(device_type="mps", enabled=False):
                        return LiteMLA._orig_relu_quadratic_att(self, qkv.float()).to(dtype=qkv.dtype)
                return LiteMLA._orig_relu_quadratic_att(self, qkv)
            LiteMLA.relu_linear_att, LiteMLA.relu_quadratic_att, LiteMLA._mps_fp32_patched = _lin, _quad, True
    except ImportError:
        pass

    if not getattr(PositionEmbeddingRandom, "_dtype_safe_patched", False):
        def _pe_enc(self, coords: torch.Tensor) -> torch.Tensor:
            coords = 2 * np.pi * ((2 * coords - 1) @ self.positional_encoding_gaussian_matrix.to(dtype=coords.dtype))
            return torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1)
        PositionEmbeddingRandom._pe_encoding, PositionEmbeddingRandom._dtype_safe_patched = _pe_enc, True

    if not getattr(SequenceGeometryEncoder, "_portable_patched", False):
        SequenceGeometryEncoder._orig_encode_points = SequenceGeometryEncoder._encode_points
        def _enc_pts(self, points, points_mask, points_labels, img_feats):
            return SequenceGeometryEncoder._orig_encode_points(self, points.to(dtype=img_feats.dtype) if img_feats is not None else points, points_mask, points_labels, img_feats)
        def _enc_boxes(self, boxes, boxes_mask, boxes_labels, img_feats):
            n_boxes, bs = boxes.shape[:2]
            embed = self.boxes_direct_project(boxes) if self.boxes_direct_project is not None else None
            if self.boxes_pool_project is not None:
                h_f, w_f = img_feats.shape[-2:]
                b_xyxy = box_cxcywh_to_xyxy(boxes) * torch.tensor([w_f, h_f, w_f, h_f], dtype=boxes.dtype, device=boxes.device).view(1, 1, 4)
                rois = b_xyxy.float().transpose(0, 1).unbind(0)
                sampled = (_mps_roi_align_2d(img_feats, rois, self.roi_size) if img_feats.device.type == "mps" else torchvision.ops.roi_align(img_feats.float(), list(rois), self.roi_size)).to(dtype=img_feats.dtype)
                proj = self.boxes_pool_project(sampled).view(bs, n_boxes, self.d_model).transpose(0, 1)
                embed = proj if embed is None else (embed + proj)
            if self.boxes_pos_enc_project is not None:
                cx, cy, w, h = boxes.unbind(-1)
                enc = self.pos_enc.encode_boxes(cx.flatten(), cy.flatten(), w.flatten(), h.flatten())
                proj = self.boxes_pos_enc_project(enc.view(n_boxes, bs, enc.shape[-1]))
                embed = proj if embed is None else (embed + proj)
            return self.label_embed(boxes_labels.long()) + embed, boxes_mask
        SequenceGeometryEncoder._encode_points, SequenceGeometryEncoder._encode_boxes, SequenceGeometryEncoder._portable_patched = _enc_pts, _enc_boxes, True

    if not getattr(MultiheadAttention, "_eval_sdpa_patched", False):
        MultiheadAttention._orig_forward = MultiheadAttention.forward
        def _fast_mha(self, query, key, value, key_padding_mask=None, need_weights=False, attn_mask=None, average_attn_weights=True, attn_bias=None):
            if (not self.training and not need_weights and query.dim() == 3 and self.attn_type == AttentionType.Vanilla
                    and self.bias_k is None and self.bias_v is None and not self.add_zero_attn and not self.use_fa3):
                nh, hd, ed = self.num_heads, self.head_dim, self.embed_dim
                if self._qkv_same_embed_dim:
                    q, k, v = F._in_projection_packed(query, key, value, self.in_proj_weight, self.in_proj_bias)
                else:
                    bq, bk, bv = (None, None, None) if self.in_proj_bias is None else self.in_proj_bias.chunk(3)
                    q, k, v = F._in_projection(query, key, value, self.q_proj_weight, self.k_proj_weight, self.v_proj_weight, bq, bk, bv)
                if self.batch_first:
                    bsz, tlen, slen = q.shape[0], q.shape[1], k.shape[1]
                    q, k, v = q.reshape(bsz, tlen, nh, hd).transpose(1, 2), k.reshape(bsz, slen, nh, hd).transpose(1, 2), v.reshape(bsz, slen, nh, hd).transpose(1, 2)
                else:
                    tlen, bsz, slen = q.shape[0], q.shape[1], k.shape[0]
                    q, k, v = q.contiguous().view(tlen, bsz, nh, hd).permute(1, 2, 0, 3), k.contiguous().view(slen, bsz, nh, hd).permute(1, 2, 0, 3), v.contiguous().view(slen, bsz, nh, hd).permute(1, 2, 0, 3)
                out = F.scaled_dot_product_attention(q, k, v, _merge_sdpa_masks(attn_mask, key_padding_mask, attn_bias, bsz, nh, tlen, slen, q.dtype, q.device), 0.0, False)
                out = out.transpose(1, 2).contiguous().view(bsz, tlen, ed) if self.batch_first else out.permute(2, 0, 1, 3).contiguous().view(tlen, bsz, ed)
                return F.linear(out, self.out_proj.weight, self.out_proj.bias), None
            return MultiheadAttention._orig_forward(self, query, key, value, key_padding_mask=key_padding_mask, need_weights=need_weights, attn_mask=attn_mask, average_attn_weights=average_attn_weights, attn_bias=attn_bias)
        MultiheadAttention.forward, MultiheadAttention._eval_sdpa_patched = _fast_mha, True

    if not getattr(TransformerDecoderLayer, "_sdpa_amp_patched", False):
        TransformerDecoderLayer._orig_forward_ffn, TransformerDecoderLayer._orig_forward = TransformerDecoderLayer.forward_ffn, TransformerDecoderLayer.forward
        def _dec_ffn(self, tgt):
            return _to_dt(tgt.dtype if tgt.dtype in _HALF else None, self.norm3(tgt + self.dropout4(self.linear2(self.dropout3(self.activation(self.linear1(tgt)))))))
        def _dec_layer(self, tgt, tgt_query_pos=None, tgt_query_sine_embed=None, tgt_key_padding_mask=None, tgt_reference_points=None,
                       memory_text=None, text_attention_mask=None, memory=None, memory_key_padding_mask=None, memory_level_start_index=None,
                       memory_spatial_shapes=None, memory_pos=None, self_attn_mask=None, cross_attn_mask=None, dac=False,
                       dac_use_selfatt_ln=True, presence_token=None, identity=0.0, **kw):
            if dac:
                return TransformerDecoderLayer._orig_forward(
                    self, tgt=tgt, tgt_query_pos=tgt_query_pos, tgt_query_sine_embed=tgt_query_sine_embed, tgt_key_padding_mask=tgt_key_padding_mask,
                    tgt_reference_points=tgt_reference_points, memory_text=memory_text, text_attention_mask=text_attention_mask, memory=memory,
                    memory_key_padding_mask=memory_key_padding_mask, memory_level_start_index=memory_level_start_index, memory_spatial_shapes=memory_spatial_shapes,
                    memory_pos=memory_pos, self_attn_mask=self_attn_mask, cross_attn_mask=cross_attn_mask, dac=dac, dac_use_selfatt_ln=dac_use_selfatt_ln,
                    presence_token=presence_token, identity=identity, **kw)
            hdt = memory.dtype if (memory is not None and memory.dtype in _HALF) else None
            tgt, presence_token, tgt_query_pos, cross_attn_mask, memory_text, memory_pos = _to_dt(hdt, tgt, presence_token, tgt_query_pos, cross_attn_mask, memory_text, memory_pos)
            if self.self_attn is not None:
                if presence_token is not None:
                    tgt = torch.cat([presence_token, tgt], dim=0)
                    if tgt_query_pos is not None:
                        tgt_query_pos = torch.cat([torch.zeros_like(presence_token), tgt_query_pos], dim=0)
                q = k = self.with_pos_embed(tgt, tgt_query_pos)
                tgt = _to_dt(hdt, self.norm2(tgt + self.dropout2(self.self_attn(q, k, tgt, attn_mask=self_attn_mask, need_weights=False)[0])))
            if self.use_text_cross_attention:
                tgt = _to_dt(hdt, self.catext_norm(tgt + self.catext_dropout(self.ca_text(self.with_pos_embed(tgt, tgt_query_pos), memory_text, memory_text, key_padding_mask=text_attention_mask, need_weights=False)[0])))
            if presence_token is not None and cross_attn_mask is not None and cross_attn_mask.shape[-2] != tgt.shape[0]:
                cross_attn_mask = torch.cat([torch.zeros_like(cross_attn_mask[:, :1, :]), cross_attn_mask], dim=1)
            tgt2 = self.cross_attn(
                query=self.with_pos_embed(tgt, tgt_query_pos), key=self.with_pos_embed(memory, memory_pos), value=memory,
                attn_mask=cross_attn_mask, key_padding_mask=memory_key_padding_mask.transpose(0, 1) if memory_key_padding_mask is not None else None,
            )[0]
            tgt = self.forward_ffn(_to_dt(hdt, self.norm1(tgt + self.dropout1(tgt2))))
            return (tgt[1:], tgt[:1]) if presence_token is not None else (tgt, None)
        TransformerDecoderLayer.forward_ffn, TransformerDecoderLayer.forward, TransformerDecoderLayer._sdpa_amp_patched = _dec_ffn, _dec_layer, True

    if not getattr(TransformerDecoder, "_layer0_rpb_patched", False):
        TransformerDecoder._orig_forward, TransformerDecoder._orig_get_rpb_matrix = TransformerDecoder.forward, TransformerDecoder._get_rpb_matrix
        def _fast_rpb(self, reference_boxes, feat_size, pad_presence: bool = False):
            if self.training:
                raw = TransformerDecoder._orig_get_rpb_matrix(self, reference_boxes, feat_size)
                if not pad_presence:
                    return raw
                out = torch.zeros((raw.shape[0], raw.shape[1], 1 + raw.shape[2], raw.shape[3]), dtype=raw.dtype, device=raw.device)
                out[:, :, 1:, :] = raw
                return out
            H, W, dev = int(feat_size[0]), int(feat_size[1]), reference_boxes.device
            dt = torch.get_autocast_dtype(dev.type) if (torch.is_autocast_enabled(dev.type) and torch.get_autocast_dtype(dev.type) in _HALF) else reference_boxes.dtype
            b_xyxy = box_cxcywh_to_xyxy(reference_boxes).transpose(0, 1).to(dt)
            bs, nq, _ = b_xyxy.shape
            rc = self.__dict__.setdefault("_fast_rpb_coord_cache", {})
            ck = (H, W, dev, dt)
            if ck not in rc:
                rc[ck] = (
                    (torch.arange(H, device=dev, dtype=torch.float32) / H).to(dt).view(1, 1, H, 1),
                    (torch.arange(W, device=dev, dtype=torch.float32) / W).to(dt).view(1, 1, W, 1),
                )
            ch, cw = rc[ck]
            dy, dx = ch - b_xyxy[:, :, None, 1:4:2], cw - b_xyxy[:, :, None, 0:3:2]
            if self.boxRPB in ("log", "both"):
                dx_l = torch.sign(dx) * torch.log2(torch.abs(dx * 8.0) + 1.0) / 3.0
                dy_l = torch.sign(dy) * torch.log2(torch.abs(dy * 8.0) + 1.0) / 3.0
                dx, dy = (dx_l, dy_l) if self.boxRPB == "log" else (torch.cat([dx, dx_l], -1), torch.cat([dy, dy_l], -1))
            ex, ey = self.boxRPB_embed_x(dx).permute(0, 3, 1, 2), self.boxRPB_embed_y(dy).permute(0, 3, 1, 2)
            rpb = (ey.unsqueeze(-1) + ex.unsqueeze(-2)).reshape(bs, ex.shape[1], nq, H * W)
            if not pad_presence:
                return rpb
            out = torch.zeros((bs, ex.shape[1], 1 + nq, H * W), dtype=rpb.dtype, device=dev)
            out[:, :, 1:, :] = rpb
            return out

        def _fast_dec(self, tgt, memory, tgt_mask=None, memory_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=None,
                      pos=None, reference_boxes=None, level_start_index=None, spatial_shapes=None, valid_ratios=None,
                      memory_text=None, text_attention_mask=None, apply_dac=None, is_instance_prompt=False,
                      decoder_extra_kwargs=None, obj_roi_memory_feat=None, obj_roi_memory_mask=None, box_head_trk=None):
            if self.compilable_cord_cache is not None and self.compilable_cord_cache[0].device != memory.device:
                self.compilable_cord_cache = self.compilable_stored_size = None
                if isinstance(getattr(self, "coord_cache", None), dict):
                    self.coord_cache.clear()
            if self.training or not self.box_refine or (apply_dac if apply_dac is not None else self.dac) or box_head_trk is not None:
                return TransformerDecoder._orig_forward(
                    self, tgt=tgt, memory=memory, tgt_mask=tgt_mask, memory_mask=memory_mask, tgt_key_padding_mask=tgt_key_padding_mask,
                    memory_key_padding_mask=memory_key_padding_mask, pos=pos, reference_boxes=reference_boxes, level_start_index=level_start_index,
                    spatial_shapes=spatial_shapes, valid_ratios=valid_ratios, memory_text=memory_text, text_attention_mask=text_attention_mask,
                    apply_dac=apply_dac, is_instance_prompt=is_instance_prompt, decoder_extra_kwargs=decoder_extra_kwargs,
                    obj_roi_memory_feat=obj_roi_memory_feat, obj_roi_memory_mask=obj_roi_memory_mask, box_head_trk=box_head_trk)
            bs = tgt.shape[1]
            if reference_boxes is None:
                starts_from_ref, reference_boxes = True, self.reference_points.weight.unsqueeze(1).repeat(1, bs, 1).sigmoid()
            else:
                ref0 = self.reference_points.weight.unsqueeze(1).sigmoid()
                starts_from_ref = reference_boxes.shape == (ref0.shape[0], bs, 4) and reference_boxes.device == ref0.device and float((reference_boxes - ref0).abs().max().item()) == 0.0
            hw_py = (getattr(spatial_shapes, "_py_hw", None) or (int(spatial_shapes[0, 0]), int(spatial_shapes[0, 1]))) if (spatial_shapes is not None and spatial_shapes.shape[0] == 1) else None
            if hw_py is not None:
                spatial_shapes._py_hw = hw_py
            vr_cat, vr_unit = None, memory_key_padding_mask is None and (valid_ratios is None or getattr(valid_ratios, "_all_ones", False) or (not valid_ratios.is_cuda and bool((valid_ratios == 1).all())))
            output, has_pres = tgt, self.presence_token is not None and not is_instance_prompt
            pres_out = self.presence_token.weight[None].expand(1, bs, -1) if has_pres else None
            box_head = self.instance_bbox_embed if (is_instance_prompt and self.instance_bbox_embed is not None) else self.bbox_embed
            out_norm = self.instance_norm if (is_instance_prompt and self.instance_norm is not None) else self.norm
            inter, inter_ref, inter_pres, pres_feats, extra_kw = [], [reference_boxes], [], None, decoder_extra_kwargs or {}

            for li, layer in enumerate(self.layers):
                if li == 0 and starts_from_ref and hw_py is not None:
                    cdt, rc = (memory.dtype if memory.dtype in _HALF else torch.float32), self.__dict__.setdefault("_layer0_rpb_cache", {})
                    ck = (hw_py[0], hw_py[1], memory.device, cdt, bool(has_pres))
                    if ck not in rc:
                        r1, hc = self.reference_points.weight.unsqueeze(1).sigmoid(), (cdt if cdt in _HALF else None)
                        rc[ck] = (_to_dt(hc, self.ref_point_head(gen_sineembed_for_position(r1, self.d_model))).detach(), _to_dt(hc, self._get_rpb_matrix(r1, hw_py, pad_presence=bool(has_pres))).detach() if self.boxRPB != "none" else None)
                    q_pos_0, rpb_0 = rc[ck]
                    if vr_unit:
                        ref_in, q_sine, q_pos = None, None, q_pos_0.expand(-1, bs, -1)
                    else:
                        vr_cat = vr_cat if vr_cat is not None else torch.cat([valid_ratios, valid_ratios], -1)[None, :]
                        ref_in = reference_boxes[:, :, None] * vr_cat
                        q_sine = gen_sineembed_for_position(ref_in[:, :, 0, :], self.d_model)
                        q_pos = self.ref_point_head(q_sine)
                    if rpb_0 is not None:
                        memory_mask = rpb_0.squeeze(0) if bs == 1 else rpb_0.expand(bs, -1, -1, -1).reshape(bs * rpb_0.shape[1], rpb_0.shape[2], rpb_0.shape[3])
                else:
                    vr_cat = vr_cat if vr_cat is not None else torch.cat([valid_ratios, valid_ratios], -1)[None, :]
                    ref_in = reference_boxes[:, :, None] * vr_cat
                    q_sine = gen_sineembed_for_position(ref_in[:, :, 0, :], self.d_model)
                    q_pos = self.ref_point_head(q_sine)
                    if self.boxRPB != "none" and reference_boxes is not None:
                        memory_mask = self._get_rpb_matrix(reference_boxes, hw_py or (spatial_shapes[0, 0], spatial_shapes[0, 1]), pad_presence=bool(has_pres)).flatten(0, 1)
                output, pres_out = layer(
                    tgt=output, tgt_query_pos=q_pos, tgt_query_sine_embed=q_sine, tgt_key_padding_mask=tgt_key_padding_mask, tgt_reference_points=ref_in,
                    memory_text=memory_text, text_attention_mask=text_attention_mask, memory=memory, memory_key_padding_mask=memory_key_padding_mask,
                    memory_level_start_index=level_start_index, memory_spatial_shapes=spatial_shapes, memory_pos=pos, self_attn_mask=tgt_mask, cross_attn_mask=memory_mask,
                    dac=False, dac_use_selfatt_ln=self.dac_use_selfatt_ln, presence_token=pres_out, **extra_kw, obj_roi_memory_feat=obj_roi_memory_feat, obj_roi_memory_mask=obj_roi_memory_mask)
                normed = out_norm(output)
                if li != len(self.layers) - 1:
                    new_ref = (box_head(normed if self.use_normed_output_consistently else output) + inverse_sigmoid(reference_boxes)).sigmoid()
                    reference_boxes = new_ref.detach()
                    inter_ref.append(new_ref)
                inter.append(normed)
                if has_pres and (torch.is_grad_enabled() or li == len(self.layers) - 1):
                    inter_pres.append(self.presence_token_head(self.presence_token_out_norm(pres_out)).squeeze(-1))
                    pres_feats = pres_out.clone()
            return torch.stack(inter), torch.stack(inter_ref), (torch.stack(inter_pres) if has_pres else None), pres_feats

        TransformerDecoder._get_rpb_matrix, TransformerDecoder.forward, TransformerDecoder._layer0_rpb_patched = _fast_rpb, _fast_dec, True

    if not getattr(TransformerEncoderLayer, "_sdpa_amp_patched", False):
        TransformerEncoderLayer._orig_forward = TransformerEncoderLayer.forward
        def _enc_layer(self, tgt, memory, dac=False, tgt_mask=None, memory_mask=None, tgt_key_padding_mask=None,
                       memory_key_padding_mask=None, pos=None, query_pos=None, **kw):
            if self.training or dac or not self.pre_norm or kw:
                return TransformerEncoderLayer._orig_forward(self, tgt, memory, dac=dac, tgt_mask=tgt_mask, memory_mask=memory_mask, tgt_key_padding_mask=tgt_key_padding_mask, memory_key_padding_mask=memory_key_padding_mask, pos=pos, query_pos=query_pos, **kw)
            hdt = tgt.dtype if tgt.dtype in _HALF else None
            memory, query_pos, pos, tgt_mask, memory_mask = _to_dt(hdt, memory, query_pos, pos, tgt_mask, memory_mask)
            t2 = _to_dt(hdt, self.norm1(tgt))
            q = k = (t2 + query_pos) if (self.pos_enc_at_attn and query_pos is not None) else t2
            tgt = tgt + _to_dt(hdt, self.self_attn(q, k, value=t2, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask, need_weights=False)[0])
            t2 = _to_dt(hdt, self.norm2(tgt))
            ca_q = (t2 + query_pos) if (self.pos_enc_at_cross_attn_queries and query_pos is not None) else t2
            ca_k = (memory + pos) if (self.pos_enc_at_cross_attn_keys and pos is not None) else memory
            tgt = tgt + _to_dt(hdt, self.cross_attn_image(query=ca_q, key=ca_k, value=memory, attn_mask=memory_mask, key_padding_mask=memory_key_padding_mask, need_weights=False)[0])
            return tgt + _to_dt(hdt, self.linear2(self.activation(self.linear1(_to_dt(hdt, self.norm3(tgt))))))
        TransformerEncoderLayer.forward, TransformerEncoderLayer._sdpa_amp_patched = _enc_layer, True

    if not getattr(TransformerEncoderFusion, "_fast_eval_patched", False):
        TransformerEncoderFusion._orig_forward, TransformerEncoderFusion._orig_apply = TransformerEncoderFusion.forward, TransformerEncoderFusion._apply
        def _enc_apply(self, fn, recurse=True):
            out = TransformerEncoderFusion._orig_apply(self, fn, recurse=recurse)
            if isinstance(getattr(self, "_enc_meta_cache", None), dict):
                self._enc_meta_cache.clear()
            return out
        def _enc_fwd(self, src, prompt, src_key_padding_mask=None, src_pos=None, prompt_key_padding_mask=None, prompt_pos=None, feat_sizes=None, encoder_extra_kwargs=None):
            if self.training or len(src) != 1 or self.num_feature_levels != 1 or src_key_padding_mask is not None or src_pos is None or len(src_pos) != 1 or encoder_extra_kwargs is not None:
                return TransformerEncoderFusion._orig_forward(self, src=src, prompt=prompt, src_key_padding_mask=src_key_padding_mask, src_pos=src_pos, prompt_key_padding_mask=prompt_key_padding_mask, prompt_pos=prompt_pos, feat_sizes=feat_sizes, encoder_extra_kwargs=encoder_extra_kwargs)
            s0, p0 = src[0], src_pos[0]
            if feat_sizes is not None:
                h_i, w_i, bs = int(feat_sizes[0][0]), int(feat_sizes[0][1]), int(s0.shape[1])
                sf, pf = s0.transpose(0, 1), p0.transpose(0, 1)
            else:
                bs, _, h_i, w_i = int(s0.shape[0]), int(s0.shape[1]), int(s0.shape[2]), int(s0.shape[3])
                sf, pf = s0.flatten(2).transpose(1, 2), p0.flatten(2).transpose(1, 2)
            if self.level_embed is not None:
                pf = pf + self.level_embed[0].view(1, 1, -1).to(dtype=pf.dtype)
            if self.add_pooled_text_to_img_feat:
                pt = pool_text_feat(prompt, prompt_key_padding_mask, self.pool_text_with_mask)
                pt = pt.to(dtype=self.text_pooling_proj.weight.dtype) if not torch.is_autocast_enabled(pt.device.type) else pt
                sf = sf + self.text_pooling_proj(pt).to(dtype=sf.dtype).unsqueeze(1)
            dev = sf.device
            mc = self.__dict__.setdefault("_enc_meta_cache", {})
            if (h_i, w_i, bs, dev) not in mc:
                ss = torch.tensor([(h_i, w_i)], dtype=torch.long, device=dev)
                ss._py_hw = (h_i, w_i)
                vr = torch.ones((bs, 1, 2), dtype=torch.float32, device=dev)
                vr._all_ones = True
                mc[(h_i, w_i, bs, dev)] = (ss, torch.zeros((1,), dtype=torch.long, device=dev), vr)
            ss, lsi, vr = mc[(h_i, w_i, bs, dev)]
            hdt = sf.dtype if sf.dtype in _HALF else None
            pb, qp = _to_dt(hdt, prompt.transpose(0, 1), pf)
            out = sf
            for layer in self.layers:
                out = layer(tgt=out, memory=pb, tgt_key_padding_mask=None, memory_key_padding_mask=prompt_key_padding_mask, query_pos=qp)
            return {"memory": out.transpose(0, 1), "padding_mask": None, "pos_embed": pf.transpose(0, 1), "memory_text": prompt, "level_start_index": lsi, "spatial_shapes": ss, "valid_ratios": vr}
        TransformerEncoderFusion._apply, TransformerEncoderFusion.forward, TransformerEncoderFusion._fast_eval_patched = _enc_apply, _enc_fwd, True

    if not getattr(Sam3Image, "_eval_final_layer_patched", False):
        Sam3Image._orig_update_scores_and_boxes = Sam3Image._update_scores_and_boxes
        def _fast_upd(self, out, hs, reference_boxes, prompt, prompt_mask, dec_presence_out=None, is_instance_prompt=False, **kw):
            if not self.training and not torch.is_grad_enabled():
                hs, reference_boxes = hs[-1:], reference_boxes[-1:]
                dec_presence_out = dec_presence_out[-1:] if dec_presence_out is not None else None
            return Sam3Image._orig_update_scores_and_boxes(self, out=out, hs=hs, reference_boxes=reference_boxes, prompt=prompt, prompt_mask=prompt_mask, dec_presence_out=dec_presence_out, is_instance_prompt=is_instance_prompt, **kw)
        Sam3Image._update_scores_and_boxes, Sam3Image._eval_final_layer_patched = _fast_upd, True


def _patch_decoder_layers_on_module(module: nn.Module) -> None:
    """Clear any instance-bound methods so patched class fast-paths always run."""
    _patch_sam3_device_portability()
    from sam3.model.decoder import TransformerDecoder, TransformerDecoderLayer
    from sam3.model.encoder import TransformerEncoderFusion, TransformerEncoderLayer
    from sam3.model.model_misc import MultiheadAttention
    from sam3.model.sam3_image import Sam3Image
    for sub in module.modules():
        if isinstance(sub, (TransformerDecoderLayer, TransformerDecoder, Sam3Image, TransformerEncoderFusion, TransformerEncoderLayer, MultiheadAttention)):
            for attr in ("forward", "forward_ffn", "_get_rpb_matrix", "_run_decoder", "_update_scores_and_boxes"):
                sub.__dict__.pop(attr, None)


def _mps_adaptive_avg_pool2d(x: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
    """Exact GPU-native 2D adaptive average pooling on MPS via cached 1D bin matrices."""
    h, w, kh, kw = int(x.shape[-2]), int(x.shape[-1]), int(output_size[0]), int(output_size[1])
    if (h, w) == (kh, kw):
        return x
    dev, key = x.device, (h, w, kh, kw, x.device)
    if key not in _MPS_POOL_CACHE:
        wh, ww = torch.zeros((kh, h)), torch.zeros((w, kw))
        for i in range(kh):
            s, e = (i * h) // kh, ((i + 1) * h + kh - 1) // kh
            wh[i, s:e] = 1.0 / max(1, e - s)
        for j in range(kw):
            s, e = (j * w) // kw, ((j + 1) * w + kw - 1) // kw
            ww[s:e, j] = 1.0 / max(1, e - s)
        if len(_MPS_POOL_CACHE) > 128:
            _MPS_POOL_CACHE.clear()
        _MPS_POOL_CACHE[key] = (wh.to(dev), ww.to(dev))
    wh, ww = _MPS_POOL_CACHE[key]
    with torch.autocast(device_type=dev.type, enabled=False):
        out = torch.matmul(torch.matmul(wh, x.float()), ww)
    return out.to(dtype=x.dtype) if out.dtype != x.dtype else out
