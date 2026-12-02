"""Clean Dual-Head SAM 3 Student Architecture (`896²` Letterbox, `[224², 112², 56²]` Dual Pyramid).

Key design (re-evaluated from first principles):
  1. Decoupled Concept vs. Interactive Mask Decoding (zero custom `MaskDecoder` bridge glue):
     - Concept/Exemplar path uses SAM 3's pretrained `UniversalSegmentationHead` (`PixelDecoder` + `MaskPredictor`
       + `cross_attend_prompt` + `semantic_seg_head`, `2.30M` params), decoding all 200 DETR queries in `O(1)` (`<1.5 ms`).
     - Interactive path uses pure SAM 3 `PromptEncoder` + `MaskDecoder` (`dynamic_multimask_via_stability`
       configured per checkpoint metadata, default `False` for `v2` fidelity; `concat_points` `[2, 3]` box encoding).
  2. Exact Letterbox `src_key_padding_mask` inside `TransformerEncoderFusion` & `TransformerDecoder` (`valid_ratios`
     and attention masks exclude zero-padded letterbox borders).
  3. Pluggable Hierarchical Vision Trunk (`"efficientvit_l1"` `38M` or `"convnext_base_w"` `87.5M` OpenCLIP LAION-2B)
     with explicit `BatchNorm2d` running-stat freezing (`freeze_bn_stats`) for small/medium batch functional KD.
"""
from __future__ import annotations

import contextlib
import types
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models_wrapper import ensure_repo_paths
from predictor import StandaloneCompactTextEncoder, _patch_sam3_device_portability
from unified_student import ResConvGN, build_sam3_interactive_heads, reset_leaked_cuda_autocast
from v2_model import (
    AUTO_DATA_DIR,
    AUTO_REPOS_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    boxes_lb_to_orig_xyxy,
    build_sam3_tokenizer,
    letterbox_rgb,
    preprocess_letterbox,
    unpack_grounding_outputs,
    unpad_mask_logits,
)

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

BACKBONE_CHANNELS: dict[str, tuple[int, int, int, int, int]] = {
    "efficientvit_l1": (32, 64, 128, 256, 512),
    "convnext_base_w": (0, 128, 256, 512, 1024),
}

NECK_VARIANTS: tuple[str, ...] = ("dual", "shared_lite")
VISUAL_PROMPT_TOKENS: tuple[int, int, int] = (49406, 7195, 49407)


def cuda_supports_hw_bf16() -> bool:
    """Return True only on Ampere+ (`sm_80+`) GPUs with native BF16 Tensor Cores.

    PyTorch 2.6+ defaults `torch.cuda.is_bf16_supported(including_emulation=True)` to True on Volta
    (`sm_70`), which crashes ConvNeXt 7x7 depthwise convs in cuDNN 9 and disables native FP16 Tensor Cores.
    """
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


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
        # On `<sm_80` (Volta), keep FP16 autocast active for `mlp` (88% FLOPs -> FP16 Tensor Cores) while `conv_dw` runs in FP32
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
    """Lightweight shared-stem `[224², 112², 56²]` pyramid neck (`neck_variant="shared_lite"`).

    Shares a single top-down high-res stem (`p1_mid` at `112²` 256-ch, `p0_mid` at `224²` 128-ch, plus an optional
    zero-initialized `448² -> 224²` stride-2 `s0_edge` boundary skip when `c0 > 0`) between BOTH:
      1. Interactive heads (`emb2` 256-ch, `hr1` 64-ch, `hr0` 32-ch) -> pure SAM 3 `MaskDecoder`.
      2. Concept heads (`fpn1 = cfpn1_proj(p1_mid)` 1x1+GN, `fpn0 = cfpn0_proj(p0_mid)` 1x1+GN) -> `UniversalSegmentationHead`.
    Saves ~12-14 ms on V100 by avoiding redundant 256-ch 3x3 convs at `112²`/`224²` while feeding `448²` stride-2 edge
    detail into concept masks (`AP_S`).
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

        # Shared 56x56 semantic neck (`encode_p2`) — identical names/shapes to `DualPyramidNeck`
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

        # Shared top-down high-res stem (`p1_mid` 112² 256-ch, `p0_mid` 224² 128-ch + optional zero-init `s0_edge`)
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

        # Lightweight 1x1+GN concept projections (`UniversalSegmentationHead.pixel_decoder` already runs 3x3 conv+GN+ReLU)
        self.cfpn1_proj = nn.Sequential(nn.Conv2d(d_model, d_model, 1, bias=False), nn.GroupNorm(16, d_model))
        self.cfpn0_proj = nn.Sequential(nn.Conv2d(128, d_model, 1, bias=False), nn.GroupNorm(16, d_model))

        # Pure interactive skip heads (`emb2`, `hr1`, `hr0`) for `MaskDecoder`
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
        # Keep the shared high-res stem frozen during Phase 3 interactive KD for 0.00% concept mask drift
        return [self.int_proj, self.hr1, self.hr0]

    def forward(self, bb: dict[str, torch.Tensor]) -> tuple[list[torch.Tensor], torch.Tensor, list[torch.Tensor]]:
        p2_mid, fpn2 = self.encode_p2(bb)
        shared_hr = self.encode_shared_highres(bb, p2_mid)
        concept_fpn = self.encode_concept(bb, p2_mid, fpn2, shared_hr=shared_hr)
        emb2, hr_feats = self.encode_interactive(bb, p2_mid, fpn2, shared_hr=shared_hr)
        return concept_fpn, emb2, hr_feats


def build_sam3_grounding_with_seg_head(
    num_enc_layers: int = 6,
    num_dec_layers: int = 6,
    repos_dir: str = AUTO_REPOS_DIR,
) -> nn.Module:
    """Build SAM 3 `6E/6D` DETR + `SequenceGeometryEncoder` + pretrained `UniversalSegmentationHead`."""
    from v2_model import build_compact_detr_head
    from sam3.model_builder import _create_segmentation_head

    gh = build_compact_detr_head(num_enc_layers=num_enc_layers, num_dec_layers=num_dec_layers, repos_dir=repos_dir)
    gh.segmentation_head = _create_segmentation_head(compile_mode=None, use_fa3=False)
    return gh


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
        self.img_size = img_size
        self.grid_size = img_size // 16
        self.neck_variant = neck_variant
        self.use_padding_mask = use_padding_mask
        self.dynamic_multimask_stability = bool(dynamic_multimask_stability)
        self._visual_text_cache: tuple[torch.Tensor, torch.Tensor] | None = None

        self.trunk = VisionTrunk(backbone_name=backbone_name, repos_dir=str(repos_dir))
        neck_cls = DualPyramidNeck if neck_variant == "dual" else SharedLitePyramidNeck
        self.neck: DualPyramidNeck | SharedLitePyramidNeck = neck_cls(in_channels=self.trunk.in_channels)
        self.grounding_head = build_sam3_grounding_with_seg_head(
            num_enc_layers=num_enc_layers, num_dec_layers=num_dec_layers, repos_dir=str(repos_dir)
        )
        self.text_encoder = StandaloneCompactTextEncoder(rank=text_rank, num_layers=text_layers, num_loops=1)
        self.prompt_encoder, self.mask_decoder = build_sam3_interactive_heads(repos_dir=str(repos_dir))
        reset_leaked_cuda_autocast()

        self.prompt_encoder.image_embedding_size = (self.grid_size, self.grid_size)
        self.prompt_encoder.input_image_size = (img_size, img_size)
        self.prompt_encoder.mask_input_size = (4 * self.grid_size, 4 * self.grid_size)
        self.mask_decoder.dynamic_multimask_via_stability = self.dynamic_multimask_stability

    def _clear_runtime_caches(self) -> None:
        self._visual_text_cache = None
        for m in self.modules():
            cache = getattr(m, "cache", None)
            if isinstance(cache, dict):
                cache.clear()
            coord_cache = getattr(m, "coord_cache", None)
            if isinstance(coord_cache, dict):
                coord_cache.clear()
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
            self._visual_text_cache = None
        return super().train(mode)

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False):
        self._visual_text_cache = None
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def encode_visual_prompt(self, tokenizer: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cached `(3, 1, 256)` embedding and `(1, 3)` padding mask for the constant `"visual"` prompt."""
        dev = self.text_encoder.positional_embedding.device
        if self._visual_text_cache is None or self._visual_text_cache[0].device != dev:
            if tokenizer is not None:
                tok_t = tokenizer(["visual"], context_length=32)[:, :3].to(dev)
            else:
                tok_t = torch.tensor([VISUAL_PROMPT_TOKENS], dtype=torch.long, device=dev)
            with torch.no_grad():
                lf, lm = self.text_encoder.forward_tokens(tok_t)
            self._visual_text_cache = (lf.detach(), lm.detach())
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
        if img_ids is None:
            img_ids = torch.zeros(n, dtype=torch.long, device=dev)

        gh = self.grounding_head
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
            prompt_pos=torch.zeros_like(prompt),
            prompt_key_padding_mask=prompt_mask,
            feat_sizes=vis_feat_sizes,
        )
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
        num_o2o = gh.transformer.decoder.num_queries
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


def load_student_model(
    ckpt_path: str | Path,
    repos_dir: str | Path = AUTO_REPOS_DIR,
    device: str = "cpu",
    eval_mode: bool = True,
) -> tuple[SAM3StudentModel, dict[str, Any]]:
    """Load `SAM3StudentModel` checkpoint with strict state_dict verification."""
    ensure_repo_paths(str(repos_dir))
    _patch_sam3_device_portability()

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model = SAM3StudentModel(
        backbone_name=str(ck.get("backbone_name", "efficientvit_l1")),
        img_size=int(ck.get("img_size", 896)),
        neck_variant=str(ck.get("neck_variant", "dual")),
        num_enc_layers=int(ck.get("num_enc_layers", 6)),
        num_dec_layers=int(ck.get("num_dec_layers", 6)),
        text_rank=int(ck.get("text_rank", 192)),
        text_layers=int(ck.get("text_layers", 12)),
        use_padding_mask=bool(ck.get("use_padding_mask", False)),
        dynamic_multimask_stability=bool(ck.get("dynamic_multimask_stability", False)),
        repos_dir=str(repos_dir),
    )
    model.load_state_dict(ck["state_dict"], strict=True)
    model = model.to(device)
    if eval_mode:
        model.eval()
    return model, ck


def apply_box_prior_and_nms(
    mask_logits: torch.Tensor,
    boxes_xyxy: torch.Tensor | np.ndarray,
    scores: torch.Tensor | np.ndarray,
    box_dilate: float = 0.10,
    outside_penalty: float = 4.0,
    nms_iou: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Attenuate mask logits outside `box_dilate`-expanded predicted boxes and optionally run score-sorted mask NMS.

    Args:
        mask_logits: `(K, H, W)` raw 2D mask logits.
        boxes_xyxy: `(K, 4)` predicted boxes in `[0, 1]` normalized letterbox coords or `[0, W] x [0, H]` mask pixels.
        scores: `(K,)` detection confidence scores.
        box_dilate: Fractional box expansion per side before applying `outside_penalty` (default `0.10`).
        outside_penalty: Logit penalty subtracted outside the dilated box (`<= 0` disables box-prior gating).
        nms_iou: Duplicate mask IoU threshold in `(0, 1)` (`<= 0` disables NMS).

    Returns:
        `(gated_logits, kept_boxes_xyxy, kept_scores)` on `mask_logits.device`.
    """
    dev = mask_logits.device
    boxes_t = torch.as_tensor(boxes_xyxy, dtype=torch.float32, device=dev).reshape(-1, 4)
    scores_t = torch.as_tensor(scores, dtype=torch.float32, device=dev).reshape(-1)
    k = int(mask_logits.shape[0])
    if k == 0 or (outside_penalty <= 0.0 and nms_iou <= 0.0):
        return mask_logits, boxes_t, scores_t

    h, w = int(mask_logits.shape[-2]), int(mask_logits.shape[-1])
    is_norm = bool(float(boxes_t.max().item()) <= 1.0 + 1e-4 and max(h, w) > 2)
    sx = float(w) if is_norm else 1.0
    sy = float(h) if is_norm else 1.0
    x1 = boxes_t[:, 0] * sx
    y1 = boxes_t[:, 1] * sy
    x2 = boxes_t[:, 2] * sx
    y2 = boxes_t[:, 3] * sy

    gated = mask_logits
    if outside_penalty > 0.0:
        dil = max(0.0, float(box_dilate))
        dx = dil * (x2 - x1).clamp(min=1e-3)
        dy = dil * (y2 - y1).clamp(min=1e-3)
        gx1 = (x1 - dx).clamp(0.0, float(w)).view(k, 1, 1)
        gy1 = (y1 - dy).clamp(0.0, float(h)).view(k, 1, 1)
        gx2 = (x2 + dx).clamp(0.0, float(w)).view(k, 1, 1)
        gy2 = (y2 + dy).clamp(0.0, float(h)).view(k, 1, 1)
        ys = (torch.arange(h, device=dev, dtype=torch.float32) + 0.5).view(1, h, 1)
        xs = (torch.arange(w, device=dev, dtype=torch.float32) + 0.5).view(1, 1, w)
        outside = (xs < gx1) | (xs > gx2) | (ys < gy1) | (ys > gy2)
        gated = gated - outside.to(dtype=gated.dtype) * float(outside_penalty)

    if 0.0 < nms_iou < 1.0 and k > 1:
        order = torch.argsort(scores_t, descending=True)
        m_flat = (gated[order] > 0.0).reshape(k, h * w).to(dtype=torch.float32)
        inter = m_flat @ m_flat.T
        areas = m_flat.sum(dim=1)
        union = areas.unsqueeze(1) + areas.unsqueeze(0) - inter
        mask_ious = torch.where(union > 0.0, inter / union.clamp(min=1e-6), torch.zeros_like(inter))

        bx1, by1, bx2, by2 = x1[order], y1[order], x2[order], y2[order]
        ix1 = torch.maximum(bx1.unsqueeze(1), bx1.unsqueeze(0))
        iy1 = torch.maximum(by1.unsqueeze(1), by1.unsqueeze(0))
        ix2 = torch.minimum(bx2.unsqueeze(1), bx2.unsqueeze(0))
        iy2 = torch.minimum(by2.unsqueeze(1), by2.unsqueeze(0))
        b_inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
        b_areas = (bx2 - bx1).clamp(min=0.0) * (by2 - by1).clamp(min=0.0)
        b_union = b_areas.unsqueeze(1) + b_areas.unsqueeze(0) - b_inter
        box_ious = torch.where(b_union > 0.0, b_inter / b_union.clamp(min=1e-6), torch.zeros_like(b_inter))
        ious = torch.where(union > 0.0, mask_ious, box_ious)

        ious_np = ious.detach().cpu().numpy()
        rem = np.arange(k, dtype=np.int64)
        kept_rel: list[int] = []
        thr = float(nms_iou)
        while rem.size > 0:
            i = int(rem[0])
            kept_rel.append(i)
            if rem.size == 1:
                break
            rem = rem[1:][ious_np[i, rem[1:]] <= thr]
        keep_idx = order[torch.as_tensor(kept_rel, dtype=torch.long, device=dev)]
        gated = gated[keep_idx]
        boxes_t = boxes_t[keep_idx]
        scores_t = scores_t[keep_idx]

    return gated, boxes_t, scores_t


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
            with self._autocast():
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
                logits_k, boxes_k, scores_k = apply_box_prior_and_nms(
                    logits_k,
                    boxes_k,
                    scores_k,
                    box_dilate=self.box_mask_dilate,
                    outside_penalty=self.box_mask_penalty if self.box_mask_gate else 0.0,
                    nms_iou=self.mask_nms_iou,
                )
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
