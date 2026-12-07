"""Compressed vision backbone, global-context multi-scale FPN, and rank-192 SVD text encoder."""
from __future__ import annotations

import contextlib
import math
import types
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from io_utils import CLIP_MEAN, CLIP_STD, IMAGENET_MEAN, IMAGENET_STD
from portability import AUTO_REPOS_DIR, _mps_adaptive_avg_pool2d, _patch_sam3_device_portability, cuda_supports_hw_bf16, ensure_repo_paths

BACKBONE_CHANNELS: dict[str, tuple[int, int, int, int, int]] = {
    "efficientvit_l1": (32, 64, 128, 256, 512),
    "convnext_base_w": (0, 128, 256, 512, 1024),
}
NECK_VARIANTS: tuple[str, ...] = ("dual", "shared_lite", "shared_global", "dual_global")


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
