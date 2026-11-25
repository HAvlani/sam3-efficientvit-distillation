"""Dual-Neck EfficientViT-SAM3-Text architecture: adds a clean, stabilized 3-level Grounding FPN neck
(~6.5M params) to EfficientViT-SAM-L0 so one fast backbone powers both interactive point/box prompts
and SAM 3's open-vocabulary text-grounding head."""
from __future__ import annotations

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import functional as TF


class ResConvGN(nn.Module):
    """Batch-size-independent residual block (3x3 Conv + GroupNorm + GELU + 3x3 Conv + GroupNorm)."""

    def __init__(self, channels: int, num_groups: int = 16):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups, channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class EfficientViTGroundingNeck(nn.Module):
    """
    Lightweight ~6.5M-parameter 3-level FPN neck mapping EfficientViT-L0 multi-scale features:
      stage0: (B,  32, 256, 256)
      stage1: (B,  64, 128, 128)
      stage2: (B, 128,  64,  64)
      stage3: (B, 256,  32,  32)
      stage4: (B, 512,  16,  16)
    into SAM 3's exact 3-level grounding FPN format:
      fpn[0]: (B, 256, 256, 256)  [target std ~ 0.02]
      fpn[1]: (B, 256, 128, 128)  [target std ~ 1.29]
      fpn[2]: (B, 256,  64,  64)  [target std ~ 0.74]
    Uses GroupNorm before each linear output projection (no bilinear scale_p degeneracy).
    """

    def __init__(
        self,
        in_channels: tuple[int, int, int, int, int] = (32, 64, 128, 256, 512),
        d_model: int = 256,
        init_stds: tuple[float, float, float] = (0.02, 1.29, 0.74),
    ):
        super().__init__()
        c0, c1, c2, c3, c4 = in_channels
        self.d_model = d_model

        # Level 2 (64x64): fuse stage2 + stage3 + stage4
        self.lat_s2 = nn.Sequential(nn.Conv2d(c2, d_model, 1, bias=False), nn.GroupNorm(16, d_model))
        self.lat_s3 = nn.Sequential(nn.Conv2d(c3, d_model, 1, bias=False), nn.GroupNorm(16, d_model))
        self.lat_s4 = nn.Sequential(nn.Conv2d(c4, d_model, 1, bias=False), nn.GroupNorm(16, d_model))
        self.fuse_p2 = nn.Sequential(ResConvGN(d_model), ResConvGN(d_model), ResConvGN(d_model))
        self.norm_p2 = nn.GroupNorm(16, d_model)
        self.out_p2 = nn.Conv2d(d_model, d_model, kernel_size=1, bias=True)

        # Level 1 (128x128): top-down fusion with stage1
        self.lat_s1 = nn.Sequential(nn.Conv2d(c1, d_model, 1, bias=False), nn.GroupNorm(16, d_model))
        self.fuse_p1 = nn.Sequential(ResConvGN(d_model), ResConvGN(d_model))
        self.norm_p1 = nn.GroupNorm(16, d_model)
        self.out_p1 = nn.Conv2d(d_model, d_model, kernel_size=1, bias=True)

        # Level 0 (256x256): top-down fusion with stage0
        self.lat_s0 = nn.Sequential(nn.Conv2d(c0, d_model, 1, bias=False), nn.GroupNorm(16, d_model))
        self.fuse_p0 = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, groups=4, bias=False),
            nn.GroupNorm(16, d_model),
            nn.GELU(),
        )
        self.out_p0 = nn.Conv2d(d_model, d_model, kernel_size=1, bias=True)

        # Calibrate initial output Conv weights directly to SAM 3's measured per-level stds
        for conv, target_std in ((self.out_p0, init_stds[0]), (self.out_p1, init_stds[1]), (self.out_p2, init_stds[2])):
            nn.init.normal_(conv.weight, mean=0.0, std=target_std / (d_model ** 0.5))
            nn.init.zeros_(conv.bias)

    def forward(self, backbone_dict: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        s0 = backbone_dict["stage0"]
        s1 = backbone_dict["stage1"]
        s2 = backbone_dict["stage2"]
        s3 = backbone_dict["stage3"]
        s4 = backbone_dict["stage4"]

        h2, w2 = s2.shape[-2:]
        p2_in = (
            self.lat_s2(s2)
            + F.interpolate(self.lat_s3(s3), size=(h2, w2), mode="bilinear", align_corners=False)
            + F.interpolate(self.lat_s4(s4), size=(h2, w2), mode="bilinear", align_corners=False)
        )
        p2_mid = self.fuse_p2(p2_in)
        fpn2 = self.out_p2(self.norm_p2(p2_mid))

        h1, w1 = s1.shape[-2:]
        p1_in = self.lat_s1(s1) + F.interpolate(p2_mid, size=(h1, w1), mode="bilinear", align_corners=False)
        p1_mid = self.fuse_p1(p1_in)
        fpn1 = self.out_p1(self.norm_p1(p1_mid))

        h0, w0 = s0.shape[-2:]
        p0_in = self.lat_s0(s0) + F.interpolate(p1_mid, size=(h0, w0), mode="bilinear", align_corners=False)
        fpn0 = self.out_p0(self.fuse_p0(p0_in))

        return [fpn0, fpn1, fpn2]


def preprocess_squash_512(image_rgb: np.ndarray, size: int = 512) -> torch.Tensor:
    """Direct squash-resize to (512, 512) matching Sam3Processor's (1008, 1008) geometry."""
    pil_im = Image.fromarray(image_rgb)
    resized = TF.resize(pil_im, [size, size])
    t = TF.to_tensor(resized)
    t = TF.normalize(
        t,
        mean=[123.675 / 255.0, 116.28 / 255.0, 103.53 / 255.0],
        std=[58.395 / 255.0, 57.12 / 255.0, 57.375 / 255.0],
    )
    return t


class DualNeckEfficientViTSam3Text(nn.Module):
    """Unified Dual-Neck Student wrapping EfficientViT-SAM-L0 + EfficientViTGroundingNeck."""

    def __init__(self, evit_sam_model: nn.Module, grounding_neck: EfficientViTGroundingNeck | None = None):
        super().__init__()
        self.evit_sam = evit_sam_model
        self.grounding_neck = grounding_neck if grounding_neck is not None else EfficientViTGroundingNeck()

    def forward_both(self, x_512: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        bb_dict = self.evit_sam.image_encoder.backbone(x_512)
        grounding_fpn = self.grounding_neck(bb_dict)
        sam_neck_out = self.evit_sam.image_encoder.neck(bb_dict)
        sam_embed = sam_neck_out["sam_encoder"] if isinstance(sam_neck_out, dict) else sam_neck_out
        return grounding_fpn, sam_embed

    def forward_grounding_fpn(self, x_512: torch.Tensor) -> list[torch.Tensor]:
        bb_dict = self.evit_sam.image_encoder.backbone(x_512)
        return self.grounding_neck(bb_dict)
