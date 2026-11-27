"""Simplified Single-Pass Unified EfficientViT-SAM3 Student (`Unified v2`):
- ONE 768x768 squash input preprocessing & ONE shared EfficientViT-L1 trunk (38.04M)
- ONE shared GroupNorm FPN neck (`UnifiedSharedFPNNeck`, ~15.03M): fuses stages 2/3/4 at 72x72
  (`p2_in`), branching to SAM 3's grounding FPN [288^2, 144^2, 72^2] and a 64x64 interactive adapter
- Lightweight SAM 1 prompt+mask decoder (4.06M) for fast interactive segmentation
  with unpadded linear squash coordinate mapping (zero padding/cropping needed)
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models_wrapper import channel_layer_norm_2d
from text_grounding_student import ResConvGN, preprocess_squash_512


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


def spatial_grad_l1_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    apply_channel_ln: bool = True,
) -> torch.Tensor:
    """First-order finite-difference spatial gradient L1 loss for sharper boundaries."""
    p = channel_layer_norm_2d(pred.float()) if apply_channel_ln else pred.float()
    t = channel_layer_norm_2d(target.float()) if apply_channel_ln else target.float()
    dx_p = p[:, :, :, 1:] - p[:, :, :, :-1]
    dx_t = t[:, :, :, 1:] - t[:, :, :, :-1]
    dy_p = p[:, :, 1:, :] - p[:, :, :-1, :]
    dy_t = t[:, :, 1:, :] - t[:, :, :-1, :]
    return 0.5 * (F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t))


class SafeLayerNorm2d(nn.Module):
    """FP16/BF16-safe channel-wise LayerNorm2d with learnable affine matching EfficientViT's `image_encoder.norm`."""

    def __init__(self, num_channels: int = 256, eps: float = 1e-6):
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    @torch.no_grad()
    def copy_from_evit_norm(self, norm_mod: nn.Module) -> None:
        self.weight.data.copy_(norm_mod.weight.detach().float().view(-1))
        self.bias.data.copy_(norm_mod.bias.detach().float().view(-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = channel_layer_norm_2d(x.float(), eps=self.eps)
        y = y * self.weight.float().view(1, -1, 1, 1) + self.bias.float().view(1, -1, 1, 1)
        return y.to(x.dtype)


class UnifiedSharedFPNNeck(nn.Module):
    """
    Single shared GroupNorm FPN neck (~15.03M params) replacing separate SamNeck (5.55M BN)
    and FastGroundingFPNNeck (11.32M GN). Uses exact FastGroundingFPNNeck attribute names on
    the grounding path so Step-1 weights warm-start cleanly, plus a 3.71M GroupNorm interactive
    adapter reading from the shared 72x72 multi-scale `p2_in` representation (before `fuse_p2`).
    """

    def __init__(
        self,
        in_channels: tuple[int, int, int, int, int] = (32, 64, 128, 256, 512),
        mid_dim: int = 384,
        d_model: int = 256,
        init_stds: tuple[float, float, float] = (0.02, 1.29, 0.74),
    ):
        super().__init__()
        c0, c1, c2, c3, c4 = in_channels
        self.mid_dim = mid_dim
        self.d_model = d_model

        # Shared 72x72 multi-scale fusion core
        self.lat_s2 = nn.Sequential(nn.Conv2d(c2, mid_dim, 1, bias=False), nn.GroupNorm(24, mid_dim))
        self.lat_s3 = nn.Sequential(nn.Conv2d(c3, mid_dim, 1, bias=False), nn.GroupNorm(24, mid_dim))
        self.lat_s4 = nn.Sequential(nn.Conv2d(c4, mid_dim, 1, bias=False), nn.GroupNorm(24, mid_dim))
        self.fuse_p2 = nn.Sequential(
            ResConvGN(mid_dim, num_groups=24, dilation=1),
            ResConvGN(mid_dim, num_groups=24, dilation=1),
            ResConvGN(mid_dim, num_groups=24, dilation=2),
            ResConvGN(mid_dim, num_groups=24, dilation=1),
        )

        # Grounding branch outputs (72^2, 144^2, 288^2)
        self.norm_p2 = nn.GroupNorm(24, mid_dim)
        self.out_p2 = nn.Conv2d(mid_dim, d_model, kernel_size=1, bias=True)

        self.lat_s1 = nn.Conv2d(c1, d_model, 1, bias=False)
        self.top_p1 = nn.Conv2d(mid_dim, d_model, 1, bias=False)
        self.norm_p1 = nn.GroupNorm(16, d_model)
        self.out_p1 = nn.Conv2d(d_model, d_model, kernel_size=1, bias=True)

        self.lat_s0 = nn.Conv2d(c0, 128, 1, bias=False)
        self.top_p0 = nn.Conv2d(d_model, 128, 1, bias=False)
        self.norm_p0 = nn.GroupNorm(16, 128)
        self.out_p0 = nn.Conv2d(128, d_model, kernel_size=1, bias=True)

        for conv, target_std, fan_in in (
            (self.out_p0, init_stds[0], 128),
            (self.out_p1, init_stds[1], d_model),
            (self.out_p2, init_stds[2], mid_dim),
        ):
            nn.init.normal_(conv.weight, mean=0.0, std=target_std / (fan_in ** 0.5))
            nn.init.zeros_(conv.bias)

        # Interactive 64x64 adapter (~3.91M GroupNorm) fed by shared p2_in + high-res stage1/stage2 skips
        self.int_in = nn.Sequential(
            nn.GroupNorm(24, mid_dim),
            nn.Conv2d(mid_dim, d_model, kernel_size=1, bias=False),
            nn.GroupNorm(16, d_model),
            nn.GELU(),
        )
        self.int_lat_s1 = nn.Sequential(
            nn.Conv2d(c1, 128, kernel_size=3, stride=3, padding=0, bias=False),
            nn.GroupNorm(16, 128),
            nn.GELU(),
            nn.Conv2d(128, d_model, kernel_size=1, bias=False),
            nn.GroupNorm(16, d_model),
        )
        self.int_lat_s2 = nn.Sequential(
            nn.Conv2d(c2, d_model, kernel_size=1, bias=False),
            nn.GroupNorm(16, d_model),
        )
        # Zero-initialized gate so Step-1 checkpoint starts bit-identical on interactive branch
        self.int_hr_gate = nn.Conv2d(d_model, d_model, kernel_size=1, bias=True)
        nn.init.zeros_(self.int_hr_gate.weight)
        nn.init.zeros_(self.int_hr_gate.bias)

        self.int_blocks = nn.Sequential(
            ResConvGN(d_model, num_groups=16, dilation=1),
            ResConvGN(d_model, num_groups=16, dilation=2),
            ResConvGN(d_model, num_groups=16, dilation=1),
        )
        self.int_out = nn.Sequential(
            nn.GroupNorm(16, d_model),
            nn.Conv2d(d_model, d_model, kernel_size=1, bias=True),
        )

    def interactive_modules(self) -> list[nn.Module]:
        return [self.int_in, self.int_lat_s1, self.int_lat_s2, self.int_hr_gate, self.int_blocks, self.int_out]

    def interactive_new_hr_modules(self) -> list[nn.Module]:
        return [self.int_lat_s1, self.int_lat_s2, self.int_hr_gate]

    def grounding_calibration_modules(self) -> list[nn.Module]:
        return [
            self.fuse_p2, self.norm_p2, self.out_p2,
            self.lat_s1, self.top_p1, self.norm_p1, self.out_p1,
            self.lat_s0, self.top_p0, self.norm_p0, self.out_p0,
        ]

    def forward_shared_in(self, backbone_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        s2, s3, s4 = backbone_dict["stage2"], backbone_dict["stage3"], backbone_dict["stage4"]
        return (
            F.interpolate(self.lat_s2(s2), size=(72, 72), mode="bilinear", align_corners=False)
            + F.interpolate(self.lat_s3(s3), size=(72, 72), mode="bilinear", align_corners=False)
            + F.interpolate(self.lat_s4(s4), size=(72, 72), mode="bilinear", align_corners=False)
        )

    def forward_shared_mid(self, backbone_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.fuse_p2(self.forward_shared_in(backbone_dict))

    def forward_interactive_from_in(
        self, backbone_dict: dict[str, torch.Tensor], p2_in: torch.Tensor
    ) -> torch.Tensor:
        p_64 = F.interpolate(p2_in, size=(64, 64), mode="bilinear", align_corners=False)
        x = self.int_in(p_64)
        s1_64 = self.int_lat_s1(backbone_dict["stage1"])
        if s1_64.shape[-2:] != (64, 64):
            s1_64 = F.interpolate(s1_64, size=(64, 64), mode="bilinear", align_corners=False)
        s2_64 = F.interpolate(self.int_lat_s2(backbone_dict["stage2"]), size=(64, 64), mode="bilinear", align_corners=False)
        x = x + self.int_hr_gate(F.gelu(s1_64 + s2_64))
        return self.int_out(self.int_blocks(x))

    def forward_grounding_from_mid(
        self, backbone_dict: dict[str, torch.Tensor], p2_mid: torch.Tensor
    ) -> list[torch.Tensor]:
        fpn2 = self.out_p2(self.norm_p2(p2_mid))
        s0, s1 = backbone_dict["stage0"], backbone_dict["stage1"]

        p1_in = (
            F.interpolate(self.lat_s1(s1), size=(144, 144), mode="bilinear", align_corners=False)
            + F.interpolate(self.top_p1(p2_mid), size=(144, 144), mode="bilinear", align_corners=False)
        )
        p1_mid = F.gelu(self.norm_p1(p1_in))
        fpn1 = self.out_p1(p1_mid)

        p0_in = (
            F.interpolate(self.lat_s0(s0), size=(288, 288), mode="bilinear", align_corners=False)
            + F.interpolate(self.top_p0(p1_mid), size=(288, 288), mode="bilinear", align_corners=False)
        )
        p0_mid = F.gelu(self.norm_p0(p0_in))
        fpn0 = self.out_p0(p0_mid)
        return [fpn0, fpn1, fpn2]

    def forward_fpn2_and_int(self, backbone_dict: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        p2_in = self.forward_shared_in(backbone_dict)
        p2_mid = self.fuse_p2(p2_in)
        fpn2 = self.out_p2(self.norm_p2(p2_mid))
        int_embed = self.forward_interactive_from_in(backbone_dict, p2_in)
        return fpn2, int_embed

    def forward_both(self, backbone_dict: dict[str, torch.Tensor]) -> tuple[list[torch.Tensor], torch.Tensor]:
        p2_in = self.forward_shared_in(backbone_dict)
        p2_mid = self.fuse_p2(p2_in)
        grounding_fpn = self.forward_grounding_from_mid(backbone_dict, p2_mid)
        int_embed = self.forward_interactive_from_in(backbone_dict, p2_in)
        return grounding_fpn, int_embed

    def forward_grounding(self, backbone_dict: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        p2_mid = self.forward_shared_mid(backbone_dict)
        return self.forward_grounding_from_mid(backbone_dict, p2_mid)

    def forward_interactive(self, backbone_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        p2_in = self.forward_shared_in(backbone_dict)
        return self.forward_interactive_from_in(backbone_dict, p2_in)

    def forward(self, backbone_dict: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        return self.forward_grounding(backbone_dict)


class UnifiedStudentModel(nn.Module):
    """
    Single-pass unified EfficientViT-SAM3 vision + interactive model:
      - backbone: EfficientViT-L1 trunk (38.04M), single 768x768 squash input
      - shared_neck: UnifiedSharedFPNNeck (15.03M), replaces both SamNeck & FastGroundingFPNNeck
      - prompt_encoder + mask_decoder: EfficientViT-SAM's lightweight SAM 1 interactive head (4.06M)
    Total vision+interactive parameters: ~57.13M (SamNeck 5.55M eliminated).
    """

    def __init__(self, evit_sam_model: nn.Module, shared_neck: UnifiedSharedFPNNeck | None = None):
        super().__init__()
        self.backbone = evit_sam_model.image_encoder.backbone
        self.shared_neck = shared_neck if shared_neck is not None else UnifiedSharedFPNNeck()
        self.int_norm = SafeLayerNorm2d(256)
        self.int_norm.copy_from_evit_norm(evit_sam_model.image_encoder.norm)
        self.prompt_encoder = evit_sam_model.prompt_encoder
        self.mask_decoder = evit_sam_model.mask_decoder

    def encode_image(self, x_768: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        bb_dict = self.backbone(x_768)
        grounding_fpn, raw_int = self.shared_neck.forward_both(bb_dict)
        return grounding_fpn, self.int_norm(raw_int)

    def forward_grounding_fpn(self, x_768: torch.Tensor) -> list[torch.Tensor]:
        bb_dict = self.backbone(x_768)
        return self.shared_neck.forward_grounding(bb_dict)

    def forward_interactive_raw_and_norm(self, x_768: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bb_dict = self.backbone(x_768)
        raw_int = self.shared_neck.forward_interactive(bb_dict)
        return raw_int, self.int_norm(raw_int)

    def forward_interactive_embed(self, x_768: torch.Tensor) -> torch.Tensor:
        bb_dict = self.backbone(x_768)
        raw_int = self.shared_neck.forward_interactive(bb_dict)
        return self.int_norm(raw_int)

    def forward_fpn2_and_int(self, x_768: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bb_dict = self.backbone(x_768)
        return self.shared_neck.forward_fpn2_and_int(bb_dict)

    def forward_prompts_squash(
        self,
        int_embed_64: torch.Tensor,
        orig_hw: tuple[int, int],
        point_coords: torch.Tensor | None = None,
        point_labels: torch.Tensor | None = None,
        boxes: torch.Tensor | None = None,
        multimask_output: bool = True,
        out_mask_size: tuple[int, int] = (256, 256),
        return_all_slots: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Differentiable interactive prompt decoding under unpadded squash geometry.
        Scales pixel coords linearly by (1024/W, 1024/H) and decodes raw unpadded logits.
        """
        orig_h, orig_w = orig_hw
        scale_x = 1024.0 / float(orig_w)
        scale_y = 1024.0 / float(orig_h)

        points_tuple = None
        if point_coords is not None and point_labels is not None:
            c = point_coords.clone().float()
            c[..., 0] = c[..., 0] * scale_x
            c[..., 1] = c[..., 1] * scale_y
            points_tuple = (c, point_labels.int())

        boxes_scaled = None
        if boxes is not None:
            b = boxes.clone().float().reshape(-1, 2, 2)
            b[..., 0] = b[..., 0] * scale_x
            b[..., 1] = b[..., 1] * scale_y
            boxes_scaled = b.reshape(-1, 4)

        sparse_emb, dense_emb = self.prompt_encoder(
            points=points_tuple,
            boxes=boxes_scaled,
            masks=None,
        )
        if return_all_slots:
            low_res_masks, iou_preds = self.mask_decoder.predict_masks(
                image_embeddings=int_embed_64,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_emb,
                dense_prompt_embeddings=dense_emb,
            )
        else:
            low_res_masks, iou_preds = self.mask_decoder(
                image_embeddings=int_embed_64,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_emb,
                dense_prompt_embeddings=dense_emb,
                multimask_output=multimask_output,
            )

        if low_res_masks.shape[-2:] != out_mask_size:
            low_res_masks = F.interpolate(
                low_res_masks, size=out_mask_size, mode="bilinear", align_corners=False
            )
        return low_res_masks, iou_preds


class UnifiedSquashPredictor:
    """
    Drop-in interactive + grounding predictor for UnifiedStudentModel.
    Encodes each image ONCE at 768x768 squash and serves both interactive clicks/boxes
    (via SAM 1 decoder) and text grounding FPN from the cached single-pass features.
    """

    def __init__(self, model: UnifiedStudentModel, img_size: int = 768, device: str = "cuda"):
        self.model = model
        self.img_size = img_size
        self.device = device
        self.orig_hw: tuple[int, int] | None = None
        self.grounding_fpn: list[torch.Tensor] | None = None
        self.int_embed: torch.Tensor | None = None

    @torch.inference_mode()
    def set_image(self, image_rgb: np.ndarray, compute_grounding: bool = False) -> None:
        self.orig_hw = image_rgb.shape[:2]
        x = preprocess_squash_512(image_rgb, size=self.img_size).unsqueeze(0).to(self.device)
        if compute_grounding:
            self.grounding_fpn, self.int_embed = self.model.encode_image(x)
        else:
            self.grounding_fpn = None
            self.int_embed = self.model.forward_interactive_embed(x)

    @torch.inference_mode()
    def predict_box(self, box_xyxy: np.ndarray, multimask_output: bool = True) -> tuple[np.ndarray, float]:
        assert self.int_embed is not None and self.orig_hw is not None
        boxes_t = torch.from_numpy(np.asarray(box_xyxy, dtype=np.float32))[None, :].to(self.device)
        low_res, iou_preds = self.model.forward_prompts_squash(
            self.int_embed,
            self.orig_hw,
            boxes=boxes_t,
            multimask_output=multimask_output,
            out_mask_size=(256, 256),
        )
        best_idx = int(torch.argmax(iou_preds[0]).item())
        full_mask = (
            F.interpolate(low_res[:, best_idx : best_idx + 1].float(), size=self.orig_hw, mode="bilinear", align_corners=False)[0, 0]
            .gt(0.0)
            .cpu()
            .numpy()
        )
        return full_mask, float(iou_preds[0, best_idx].item())

    @torch.inference_mode()
    def predict_points(
        self,
        point_coords: np.ndarray,
        point_labels: np.ndarray,
        multimask_output: bool = True,
    ) -> tuple[np.ndarray, float]:
        assert self.int_embed is not None and self.orig_hw is not None
        c_t = torch.from_numpy(np.asarray(point_coords, dtype=np.float32))[None, :, :].to(self.device)
        l_t = torch.from_numpy(np.asarray(point_labels, dtype=np.int32))[None, :].to(self.device)
        low_res, iou_preds = self.model.forward_prompts_squash(
            self.int_embed,
            self.orig_hw,
            point_coords=c_t,
            point_labels=l_t,
            multimask_output=multimask_output,
            out_mask_size=(256, 256),
        )
        best_idx = int(torch.argmax(iou_preds[0]).item())
        full_mask = (
            F.interpolate(low_res[:, best_idx : best_idx + 1].float(), size=self.orig_hw, mode="bilinear", align_corners=False)[0, 0]
            .gt(0.0)
            .cpu()
            .numpy()
        )
        return full_mask, float(iou_preds[0, best_idx].item())


def build_unified_student_from_ckpt(
    unified_ckpt_path: str,
    init_evit_ckpt: str,
    repos_dir: str = "/home/harshila/tinyml_sam3/repos",
    evit_model: str = "efficientvit-sam-l1",
    device: str = "cuda",
) -> tuple[UnifiedStudentModel, dict[str, Any]]:
    """Build UnifiedStudentModel and load unified_v2 checkpoint (or Step-1 warm-start)."""
    from models_wrapper import EfficientViTSamWrapper

    wrap = EfficientViTSamWrapper(evit_model, init_evit_ckpt, repos_dir, device)
    wrap.model.float()
    student = UnifiedStudentModel(wrap.model, UnifiedSharedFPNNeck().float()).to(device)
    ck = torch.load(str(unified_ckpt_path), map_location="cpu", weights_only=False)
    if "unified_state_dict" in ck:
        missing, unexpected = student.load_state_dict(ck["unified_state_dict"], strict=False)
        assert len(unexpected) == 0, f"Unexpected keys in unified_state_dict: {unexpected[:5]}"
        allowed_prefixes = (
            "shared_neck.int_lat_s1.",
            "shared_neck.int_lat_s2.",
            "shared_neck.int_hr_gate.",
            "int_norm.",
        )
        bad_missing = [k for k in missing if not k.startswith(allowed_prefixes)]
        assert len(bad_missing) == 0, f"Disallowed missing keys in unified_state_dict: {bad_missing[:5]}"
    else:
        if "backbone_state_dict" in ck:
            student.backbone.load_state_dict(ck["backbone_state_dict"], strict=True)
        if "shared_neck_state_dict" in ck:
            student.shared_neck.load_state_dict(ck["shared_neck_state_dict"], strict=True)
        elif "grounding_neck_state_dict" in ck:
            student.shared_neck.load_state_dict(ck["grounding_neck_state_dict"], strict=False)
        if "prompt_encoder_state_dict" in ck:
            student.prompt_encoder.load_state_dict(ck["prompt_encoder_state_dict"], strict=True)
        if "mask_decoder_state_dict" in ck:
            student.mask_decoder.load_state_dict(ck["mask_decoder_state_dict"], strict=True)
    student.eval()
    return student, ck
