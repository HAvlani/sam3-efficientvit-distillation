"""Compressed vision backbone, global-context multi-scale FPN, and rank-192 SVD text encoder."""
from __future__ import annotations

import contextlib
import copy
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from io_utils import CLIP_MEAN, CLIP_STD, IMAGENET_MEAN, IMAGENET_STD
from portability import AUTO_REPOS_DIR, _mps_adaptive_avg_pool2d, _patch_sam3_device_portability, cuda_supports_hw_bf16, ensure_repo_paths

BACKBONE_CHANNELS: dict[str, tuple[int, int, int, int, int]] = {
    "efficientvit_l1": (32, 64, 128, 256, 512),
    "convnext_base_w": (0, 128, 256, 512, 1024),
}
NECK_VARIANTS: tuple[str, ...] = ("dual", "dual_global")


def _conv_gn_gelu_conv(c_in: int, c_out: int, groups: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.GroupNorm(groups, c_out),
        nn.GELU(), nn.Conv2d(c_out, c_out, 1, bias=True),
    )


class ResConvGN(nn.Module):
    def __init__(self, channels: int, num_groups: int = 16, dilation: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(num_groups, channels), nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups, channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class StandaloneCompactTextEncoder(nn.Module):
    """Rank-`r` SVD + `num_layers` OpenCLIP ViT-B-32 text tower."""

    def __init__(self, rank: int = 192, num_layers: int = 6, num_loops: int = 1):
        super().__init__()
        from open_clip.layers import LayerNorm
        from open_clip.transformer import Transformer

        width = 512
        self.rank, self.num_layers, self.num_loops = int(rank), int(num_layers), int(num_loops)
        self.emb_u = nn.Embedding(49408, self.rank)
        self.emb_u.weight.requires_grad_(False)
        self.emb_v = nn.Linear(self.rank, width, bias=False)
        self.positional_embedding = nn.Parameter(torch.zeros(32, width))
        self.transformer = Transformer(width=width, layers=self.num_layers, heads=8, act_layer=nn.GELU, norm_layer=LayerNorm)
        self.ln_final = LayerNorm(width)
        self.register_buffer("attn_mask", torch.triu(torch.full((32, 32), float("-inf")), diagonal=1), persistent=False)
        if self.num_loops > 1:
            self.loop_embed = nn.Parameter(torch.zeros(self.num_loops, 1, width))
        else:
            self.register_parameter("loop_embed", None)
        self.skip_proj = nn.Linear(width, 256)
        self.mlp_adapter = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 256))
        nn.init.zeros_(self.mlp_adapter[-1].weight)
        nn.init.zeros_(self.mlp_adapter[-1].bias)

    @classmethod
    def from_openclip_svd(cls, cache_dir: str, rank: int = 192, layer_indices: tuple[int, ...] = (0, 2, 4, 6, 9, 11), num_loops: int = 1):
        import open_clip

        inst = cls(rank=rank, num_layers=len(layer_indices), num_loops=num_loops)
        clip_m, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k", cache_dir=cache_dir)
        del clip_m.visual
        w64 = clip_m.token_embedding.weight.detach().to(torch.float64).cpu()
        evals, evecs = torch.linalg.eigh(w64.T @ w64)
        idx = torch.argsort(evals, descending=True)[:rank]
        v_r, s_r = evecs[:, idx], torch.sqrt(torch.clamp(evals[idx], min=1e-12))
        inst.emb_u.weight.data.copy_(((w64 @ v_r) / s_r.unsqueeze(0)).float().contiguous())
        inst.emb_u.weight.requires_grad_(False)
        inst.emb_v.weight.data.copy_((v_r * s_r.unsqueeze(0)).float().contiguous())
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
                tok_ids = tok_ids[:, : min(int(tok_ids.shape[1]), max(2, int(nz[-1].item()) + 1))]
        seq_len = tok_ids.shape[1]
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
        return (self.skip_proj(x) + self.mlp_adapter(x)).transpose(0, 1), (tok_ids == 0)


def _conv_dw_forward_volta_safe(self: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    if not cuda_supports_hw_bf16() and (
        x.is_cuda or x.dtype == torch.float16 or (torch.is_autocast_enabled(x.device.type) and torch.get_autocast_dtype(x.device.type) == torch.float16)
    ):
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = F.conv2d(x.float(), self.weight.float(), None if self.bias is None else self.bias.float(), self.stride, self.padding, self.dilation, self.groups)
        return out.to(dtype=x.dtype)
    return F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)


class VisionTrunk(nn.Module):
    """Unified hierarchical `[4, 8, 16, 32]` stride wrapper for `EfficientViT-L1` or `ConvNeXt-Base`."""

    def __init__(self, backbone_name: str = "efficientvit_l1", repos_dir: str = AUTO_REPOS_DIR):
        super().__init__()
        if backbone_name not in BACKBONE_CHANNELS:
            raise ValueError(f"Unsupported backbone_name={backbone_name!r}")
        self.backbone_name, self.in_channels, self._freeze_bn = backbone_name, BACKBONE_CHANNELS[backbone_name], False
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

            self.body = open_clip.create_model("convnext_base_w", pretrained=None).visual.trunk
            for mod in self.body.modules():
                if isinstance(mod, nn.Conv2d):
                    mod.forward = types.MethodType(_conv_dw_forward_volta_safe, mod)
            self.register_buffer("_in_scale", torch.tensor([a / b for a, b in zip(IMAGENET_STD, CLIP_STD)]).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("_in_shift", torch.tensor([(a - b) / c for a, b, c in zip(IMAGENET_MEAN, CLIP_MEAN, CLIP_STD)]).view(1, 3, 1, 1), persistent=False)

    def set_freeze_bn(self, freeze: bool = True) -> None:
        self._freeze_bn = bool(freeze)
        for m in self.body.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval() if self._freeze_bn else m.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self._freeze_bn:
            self.set_freeze_bn(True)
        return self

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.is_cuda and x.ndim == 4:
            x = x.contiguous(memory_format=torch.channels_last)
        if self.backbone_name == "efficientvit_l1":
            bb = self.body(x)
            return {f"s{i}": bb[f"stage{i}"] for i in range(5)}
        x_cl = x * self._in_scale.to(device=x.device, dtype=x.dtype) + self._in_shift.to(device=x.device, dtype=x.dtype)
        if x_cl.is_cuda and x_cl.ndim == 4:
            x_cl = x_cl.contiguous(memory_format=torch.channels_last)
        use_fp16 = x_cl.is_cuda and not cuda_supports_hw_bf16() and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
        with (torch.autocast("cuda", dtype=torch.float16) if use_fp16 else contextlib.nullcontext()):
            f1, f2, f3, f4 = self.body.forward_intermediates(x_cl, indices=(0, 1, 2, 3), intermediates_only=True)
        return {"s1": f1, "s2": f2, "s3": f3, "s4": f4}


class SpatialReductionAttention(nn.Module):
    """Portable `16x16` spatial-reduction global SDPA block."""

    def __init__(self, dim: int = 256, num_heads: int = 8, kv_heads: int = 4, pool_size: int = 16, num_groups: int = 16):
        super().__init__()
        self.num_heads, self.kv_heads, self.head_dim, self.pool_size = num_heads, kv_heads, dim // num_heads, pool_size
        self.norm_q, self.norm_kv = nn.GroupNorm(num_groups, dim), nn.GroupNorm(num_groups, dim)
        self.q_proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.kv_proj = nn.Conv2d(dim, 2 * kv_heads * self.head_dim, 1, bias=False)
        self.out_proj = nn.Conv2d(dim, dim, 1, bias=True)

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
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        if k.dtype != q.dtype:
            k, v = k.to(dtype=q.dtype), v.to(dtype=q.dtype)
        return x + self.out_proj(F.scaled_dot_product_attention(q, k, v).transpose(2, 3).reshape(b, c, h, w))


class PyramidNeck(nn.Module):
    """Multi-scale `[4, 8, 16]` dual-stream pyramid neck (`"dual"` or `"dual_global"`)."""

    def __init__(self, in_channels: tuple[int, int, int, int, int] = (32, 64, 128, 256, 512), variant: str = "dual", mid_dim: int = 384, d_model: int = 256):
        super().__init__()
        if variant not in NECK_VARIANTS:
            raise ValueError(f"Unsupported neck variant={variant!r}")
        c0, c1, c2, c3, c4 = in_channels
        self.variant, self.has_s0 = variant, c0 > 0
        self.lat_s2 = nn.Sequential(nn.Conv2d(c2, mid_dim, 1, bias=False), nn.GroupNorm(24, mid_dim))
        self.lat_s3 = nn.Sequential(nn.Conv2d(c3, mid_dim, 1, bias=False), nn.GroupNorm(24, mid_dim))
        self.lat_s4 = nn.Sequential(nn.Conv2d(c4, mid_dim, 1, bias=False), nn.GroupNorm(24, mid_dim))
        self.fuse_p2 = nn.Sequential(*[ResConvGN(mid_dim, 24, d) for d in (1, 1, 2, 1)])
        self.norm_p2, self.out_p2 = nn.GroupNorm(24, mid_dim), nn.Conv2d(mid_dim, d_model, 1, bias=True)
        self.p2_global: nn.Module | None = SpatialReductionAttention(d_model) if variant == "dual_global" else None
        if self.p2_global is not None:
            nn.init.zeros_(self.p2_global.out_proj.weight)
            nn.init.zeros_(self.p2_global.out_proj.bias)

        self.cfpn1_lat, self.cfpn1_top, self.cfpn1_norm, self.cfpn1_out = nn.Conv2d(c2, d_model, 1, bias=False), nn.Conv2d(mid_dim, d_model, 1, bias=False), nn.GroupNorm(16, d_model), _conv_gn_gelu_conv(d_model, d_model, 16)
        self.cfpn0_lat, self.cfpn0_top, self.cfpn0_norm, self.cfpn0_out = nn.Conv2d(c1, d_model, 1, bias=False), nn.Conv2d(d_model, d_model, 1, bias=False), nn.GroupNorm(16, d_model), _conv_gn_gelu_conv(d_model, d_model, 16)
        self.int_proj = nn.Conv2d(d_model, d_model, 1, bias=True)
        self.lat_s1, self.top_p1, self.norm_p1, self.hr1 = nn.Conv2d(c2, d_model, 1, bias=False), nn.Conv2d(mid_dim, d_model, 1, bias=False), nn.GroupNorm(16, d_model), _conv_gn_gelu_conv(d_model, 64, 16)
        self.lat_s0, self.top_p0, self.norm_p0, self.hr0 = nn.Conv2d(c1, 128, 1, bias=False), nn.Conv2d(d_model, 128, 1, bias=False), nn.GroupNorm(16, 128), _conv_gn_gelu_conv(128, 32, 8)
        if self.has_s0:
            self.s0_edge = nn.Conv2d(c0, 32, 3, stride=2, padding=1, bias=True)
            nn.init.zeros_(self.s0_edge.weight)
            nn.init.zeros_(self.s0_edge.bias)

    @staticmethod
    def _up_fuse(lat: nn.Module, top: nn.Module, norm: nn.Module, x_lat: torch.Tensor, x_top: torch.Tensor) -> torch.Tensor:
        return F.gelu(norm(lat(x_lat) + F.interpolate(top(x_top), size=x_lat.shape[-2:], mode="bilinear", align_corners=False)))

    def encode_p2(self, bb: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        s2, s3, s4 = bb["s2"], bb["s3"], bb["s4"]
        sz = s3.shape[-2:]
        p2_mid = self.fuse_p2(
            F.interpolate(self.lat_s2(s2), size=sz, mode="bilinear", align_corners=False)
            + self.lat_s3(s3)
            + F.interpolate(self.lat_s4(s4), size=sz, mode="bilinear", align_corners=False)
        )
        fpn2 = self.out_p2(self.norm_p2(p2_mid))
        return p2_mid, (self.p2_global(fpn2) if self.p2_global is not None else fpn2)

    def encode_concept(self, bb: dict[str, torch.Tensor], p2_mid: torch.Tensor, fpn2: torch.Tensor) -> list[torch.Tensor]:
        c1 = self._up_fuse(self.cfpn1_lat, self.cfpn1_top, self.cfpn1_norm, bb["s2"], p2_mid)
        c0 = self._up_fuse(self.cfpn0_lat, self.cfpn0_top, self.cfpn0_norm, bb["s1"], c1)
        return [self.cfpn0_out(c0), self.cfpn1_out(c1), fpn2]

    def encode_interactive(self, bb: dict[str, torch.Tensor], p2_mid: torch.Tensor, fpn2: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        p1 = self._up_fuse(self.lat_s1, self.top_p1, self.norm_p1, bb["s2"], p2_mid)
        p0 = self._up_fuse(self.lat_s0, self.top_p0, self.norm_p0, bb["s1"], p1)
        hr0 = self.hr0(p0) + (self.s0_edge(bb["s0"]) if (self.has_s0 and "s0" in bb) else 0)
        return self.int_proj(fpn2), [hr0, self.hr1(p1)]

    def forward(self, bb: dict[str, torch.Tensor]) -> tuple[list[torch.Tensor], torch.Tensor, list[torch.Tensor]]:
        p2_mid, fpn2 = self.encode_p2(bb)
        return self.encode_concept(bb, p2_mid, fpn2), *self.encode_interactive(bb, p2_mid, fpn2)
