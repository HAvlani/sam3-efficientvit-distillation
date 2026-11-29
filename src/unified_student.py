"""Single-Pass Unified EfficientViT-SAM3 Vision & Interactive Model (`55.31M`):
- ONE canonical `768^2` squash input (`[288^2, 144^2, 72^2]` feature grids matching SAM 3's `72^2` layout)
- ONE shared `EfficientViT-L1` trunk (`38.04M`)
- ONE shared `GroupNorm` FPN pyramid (`UnifiedSharedFPNNeck`, `13.05M`):
    1) Canonical `[288^2, 144^2, 72^2]` grounding FPN outputs `[fpn0, fpn1, fpn2]` (`11.32M`)
       feeding SAM 3's 100%-frozen `6E/6D` grounding head + `geometry_encoder`
    2) Native SAM 3 interactive projections (`1.73M`: `sam_hr0 [32ch]`, `sam_hr1 [64ch]`,
       `sam_emb2 [256ch]`) feeding SAM 3's native `PromptEncoder` + high-res `MaskDecoder` (`4.22M`),
       with exact `labels=[2,3]` box-corner encoding and stateful `mask_inputs` click refinement.
Zero `ScaleAdapterBlock`, zero multi-res pooling branches, zero heuristics.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import functional as TF

from models_wrapper import ensure_repo_paths

DEFAULT_REPOS_DIR = os.environ.get("TINYML_REPOS_DIR", "/home/harshila/tinyml_sam3/repos")
DEFAULT_DATA_DIR = os.environ.get("TINYML_DATA_DIR", "/home/harshila/orcd/pool/tinyml_sam3")

IMAGENET_MEAN = [123.675 / 255.0, 116.28 / 255.0, 103.53 / 255.0]
IMAGENET_STD = [58.395 / 255.0, 57.12 / 255.0, 57.375 / 255.0]


def preprocess_image(image_rgb: np.ndarray, size: int = 768) -> torch.Tensor:
    """Squash-resize RGB uint8 image to `(size, size)` and normalize with ImageNet stats."""
    pil_im = Image.fromarray(image_rgb)
    resized = TF.resize(pil_im, [size, size])
    t = TF.to_tensor(resized)
    return TF.normalize(t, mean=IMAGENET_MEAN, std=IMAGENET_STD)


preprocess_squash_512 = preprocess_image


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
    """First-order finite-difference spatial gradient L1 loss for sharper feature/mask alignment."""
    from models_wrapper import channel_layer_norm_2d

    p = channel_layer_norm_2d(pred.float()) if apply_channel_ln else pred.float()
    t = channel_layer_norm_2d(target.float()) if apply_channel_ln else target.float()
    dx_p = p[:, :, :, 1:] - p[:, :, :, :-1]
    dx_t = t[:, :, :, 1:] - t[:, :, :, :-1]
    dy_p = p[:, :, 1:, :] - p[:, :, :-1, :]
    dy_t = t[:, :, 1:, :] - t[:, :, :-1, :]
    return 0.5 * (F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t))


def build_sam3_interactive_heads(
    repos_dir: str = DEFAULT_REPOS_DIR,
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


class UnifiedSharedFPNNeck(nn.Module):
    """
    Single shared GroupNorm FPN neck (`13.05M` params = `11.32M` shared/grounding pyramid + `1.73M`
    native interactive projections). At canonical `768^2` input, produces `[288^2, 144^2, 72^2]`
    feature maps directly serving both SAM 3's frozen grounding head and SAM 3's `MaskDecoder`.
    """

    def __init__(
        self,
        in_channels: tuple[int, int, int, int, int] = (32, 64, 128, 256, 512),
        mid_dim: int = 384,
        d_model: int = 256,
        init_stds: tuple[float, float, float] = (0.02, 1.29, 0.74),
        single_decoder_only: bool = False,
    ):
        super().__init__()
        c0, c1, c2, c3, c4 = in_channels
        self.mid_dim = mid_dim
        self.d_model = d_model
        self.single_decoder_only = single_decoder_only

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

        self.lat_s1 = nn.Conv2d(c1, d_model, 1, bias=False)
        self.top_p1 = nn.Conv2d(mid_dim, d_model, 1, bias=False)
        self.norm_p1 = nn.GroupNorm(16, d_model)
        self.out_p1 = None if single_decoder_only else nn.Conv2d(d_model, d_model, kernel_size=1, bias=True)

        self.lat_s0 = nn.Conv2d(c0, 128, 1, bias=False)
        self.top_p0 = nn.Conv2d(d_model, 128, 1, bias=False)
        self.norm_p0 = nn.GroupNorm(16, 128)
        self.out_p0 = None if single_decoder_only else nn.Conv2d(128, d_model, kernel_size=1, bias=True)

        for conv, target_std, fan_in in (
            (self.out_p0, init_stds[0], 128),
            (self.out_p1, init_stds[1], d_model),
            (self.out_p2, init_stds[2], mid_dim),
        ):
            if conv is not None:
                nn.init.normal_(conv.weight, mean=0.0, std=target_std / (fan_in ** 0.5))
                nn.init.zeros_(conv.bias)

        self.sam_hr0 = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=1, bias=True),
        )
        self.sam_hr1 = nn.Sequential(
            nn.Conv2d(d_model, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, 64),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=1, bias=True),
        )
        self.sam_emb2 = nn.Sequential(
            nn.Conv2d(mid_dim, d_model, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, d_model),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, d_model),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=1, bias=True),
        )

    def shared_pyramid_modules(self) -> list[nn.Module]:
        """Return shared trunk/grounding FPN submodules."""
        mods = [
            self.lat_s2, self.lat_s3, self.lat_s4, self.fuse_p2, self.norm_p2, self.out_p2,
            self.lat_s1, self.top_p1, self.norm_p1,
            self.lat_s0, self.top_p0, self.norm_p0,
        ]
        if self.out_p1 is not None:
            mods.append(self.out_p1)
        if self.out_p0 is not None:
            mods.append(self.out_p0)
        return mods

    def interactive_projection_modules(self) -> list[nn.Module]:
        return [self.sam_hr0, self.sam_hr1, self.sam_emb2]

    def forward_shared_in(self, backbone_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        s2, s3, s4 = backbone_dict["stage2"], backbone_dict["stage3"], backbone_dict["stage4"]
        return (
            F.interpolate(self.lat_s2(s2), size=(72, 72), mode="bilinear", align_corners=False)
            + F.interpolate(self.lat_s3(s3), size=(72, 72), mode="bilinear", align_corners=False)
            + F.interpolate(self.lat_s4(s4), size=(72, 72), mode="bilinear", align_corners=False)
        )

    def forward_pyramid_intermediates(
        self, backbone_dict: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        p2_in = self.forward_shared_in(backbone_dict)
        p2_mid = self.fuse_p2(p2_in)

        s0, s1 = backbone_dict["stage0"], backbone_dict["stage1"]
        p1_in = (
            F.interpolate(self.lat_s1(s1), size=(144, 144), mode="bilinear", align_corners=False)
            + F.interpolate(self.top_p1(p2_mid), size=(144, 144), mode="bilinear", align_corners=False)
        )
        p1_mid = F.gelu(self.norm_p1(p1_in))

        p0_in = (
            F.interpolate(self.lat_s0(s0), size=(288, 288), mode="bilinear", align_corners=False)
            + F.interpolate(self.top_p0(p1_mid), size=(288, 288), mode="bilinear", align_corners=False)
        )
        p0_mid = F.gelu(self.norm_p0(p0_in))
        return p2_in, p2_mid, p1_mid, p0_mid

    def forward_grounding_from_intermediates(
        self, p2_mid: torch.Tensor, p1_mid: torch.Tensor, p0_mid: torch.Tensor
    ) -> list[torch.Tensor]:
        fpn2 = self.out_p2(self.norm_p2(p2_mid))
        if self.single_decoder_only:
            return [fpn2]
        fpn1 = self.out_p1(p1_mid)
        fpn0 = self.out_p0(p0_mid)
        return [fpn0, fpn1, fpn2]

    def forward_interactive_from_intermediates(
        self, p2_in: torch.Tensor, p2_mid: torch.Tensor, p1_mid: torch.Tensor, p0_mid: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        emb2 = self.sam_emb2(p2_in + p2_mid)
        hr0 = self.sam_hr0(p0_mid)
        hr1 = self.sam_hr1(p1_mid)
        return emb2, [hr0, hr1]

    def forward_both(
        self, backbone_dict: dict[str, torch.Tensor]
    ) -> tuple[list[torch.Tensor], tuple[torch.Tensor, list[torch.Tensor]]]:
        p2_in, p2_mid, p1_mid, p0_mid = self.forward_pyramid_intermediates(backbone_dict)
        grounding_fpn = self.forward_grounding_from_intermediates(p2_mid, p1_mid, p0_mid)
        int_feats = self.forward_interactive_from_intermediates(p2_in, p2_mid, p1_mid, p0_mid)
        return grounding_fpn, int_feats

    def forward_grounding(self, backbone_dict: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        _, p2_mid, p1_mid, p0_mid = self.forward_pyramid_intermediates(backbone_dict)
        return self.forward_grounding_from_intermediates(p2_mid, p1_mid, p0_mid)

    def forward_interactive(
        self, backbone_dict: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        p2_in, p2_mid, p1_mid, p0_mid = self.forward_pyramid_intermediates(backbone_dict)
        return self.forward_interactive_from_intermediates(p2_in, p2_mid, p1_mid, p0_mid)

    def forward(self, backbone_dict: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        return self.forward_grounding(backbone_dict)


class UnifiedStudentModel(nn.Module):
    """
    Single-pass unified EfficientViT-SAM3 vision + interactive model (`55.31M`):
      - `backbone`: EfficientViT-L1 trunk (`38.04M`), unpadded `768^2` squash input
      - `shared_neck`: `UnifiedSharedFPNNeck` (`13.05M`), canonical `[288^2, 144^2, 72^2]` pyramid
      - `prompt_encoder` + `mask_decoder`: SAM 3's native high-res interactive head (`4.22M`)
    """

    def __init__(
        self,
        evit_sam_model: nn.Module,
        shared_neck: UnifiedSharedFPNNeck | None = None,
        repos_dir: str = DEFAULT_REPOS_DIR,
    ):
        super().__init__()
        self.backbone = evit_sam_model.image_encoder.backbone
        self.shared_neck = shared_neck if shared_neck is not None else UnifiedSharedFPNNeck()
        self.prompt_encoder, self.mask_decoder = build_sam3_interactive_heads(repos_dir=repos_dir)

    def encode_image(
        self, x_sq: torch.Tensor
    ) -> tuple[list[torch.Tensor], tuple[torch.Tensor, list[torch.Tensor]]]:
        bb_dict = self.backbone(x_sq)
        return self.shared_neck.forward_both(bb_dict)

    def forward_grounding_fpn(self, x_sq: torch.Tensor) -> list[torch.Tensor]:
        bb_dict = self.backbone(x_sq)
        return self.shared_neck.forward_grounding(bb_dict)

    def forward_interactive_embed(self, x_sq: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        bb_dict = self.backbone(x_sq)
        return self.shared_neck.forward_interactive(bb_dict)

    def forward_prompts_squash(
        self,
        int_feats: tuple[torch.Tensor, list[torch.Tensor]],
        orig_hw: tuple[int, int],
        point_coords: torch.Tensor | None = None,
        point_labels: torch.Tensor | None = None,
        boxes: torch.Tensor | None = None,
        mask_inputs: torch.Tensor | None = None,
        multimask_output: bool = True,
        out_mask_size: tuple[int, int] | None = (288, 288),
        return_all_slots: bool = False,
        return_obj_scores: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiable interactive prompt decoding on the canonical `[288^2, 144^2, 72^2]` grid."""
        emb2, high_res = int_feats
        orig_h, orig_w = orig_hw
        scale_x = 1008.0 / float(orig_w)
        scale_y = 1008.0 / float(orig_h)

        concat_points = None
        if point_coords is not None and point_labels is not None:
            c = point_coords.clone().float()
            c[..., 0] = c[..., 0] * scale_x
            c[..., 1] = c[..., 1] * scale_y
            concat_points = (c, point_labels.int())

        if boxes is not None:
            b_pts = boxes.clone().float().reshape(-1, 2, 2)
            b_pts[..., 0] = b_pts[..., 0] * scale_x
            b_pts[..., 1] = b_pts[..., 1] * scale_y
            b_lbl = torch.tensor([[2, 3]], dtype=torch.int32, device=b_pts.device).expand(b_pts.shape[0], -1)
            if concat_points is not None:
                concat_points = (
                    torch.cat([b_pts, concat_points[0]], dim=1),
                    torch.cat([b_lbl, concat_points[1]], dim=1),
                )
            else:
                concat_points = (b_pts, b_lbl)

        mask_in = None
        if mask_inputs is not None:
            mask_in = mask_inputs.to(device=emb2.device)
            if mask_in.ndim == 3:
                mask_in = mask_in.unsqueeze(1)
            if mask_in.shape[-2:] != (288, 288):
                mask_in = F.interpolate(mask_in.float(), size=(288, 288), mode="bilinear", align_corners=False)
            mask_in = mask_in.to(dtype=self.prompt_encoder.mask_downscaling[0].weight.dtype)

        sparse_emb, dense_emb = self.prompt_encoder(
            points=concat_points,
            boxes=None,
            masks=mask_in,
        )
        n_prompts = sparse_emb.shape[0]
        image_pe = self.prompt_encoder.get_dense_pe().to(device=emb2.device, dtype=emb2.dtype)
        dense_emb = dense_emb.to(device=emb2.device, dtype=emb2.dtype)
        sparse_emb = sparse_emb.to(device=emb2.device, dtype=emb2.dtype)

        if emb2.shape[0] == 1 and n_prompts > 1:
            emb_in = emb2.expand(n_prompts, -1, -1, -1)
            hr_in = [h.expand(n_prompts, -1, -1, -1) for h in high_res]
        else:
            emb_in = emb2
            hr_in = high_res

        if return_all_slots:
            low_res_masks, iou_preds, _, obj_scores = self.mask_decoder.predict_masks(
                image_embeddings=emb_in,
                image_pe=image_pe,
                sparse_prompt_embeddings=sparse_emb,
                dense_prompt_embeddings=dense_emb,
                repeat_image=False,
                high_res_features=hr_in,
            )
        else:
            low_res_masks, iou_preds, _, obj_scores = self.mask_decoder(
                image_embeddings=emb_in,
                image_pe=image_pe,
                sparse_prompt_embeddings=sparse_emb,
                dense_prompt_embeddings=dense_emb,
                multimask_output=multimask_output,
                repeat_image=False,
                high_res_features=hr_in,
            )

        if out_mask_size is not None and low_res_masks.shape[-2:] != out_mask_size:
            low_res_masks = F.interpolate(
                low_res_masks, size=out_mask_size, mode="bilinear", align_corners=False
            )
        if return_obj_scores:
            return low_res_masks, iou_preds, obj_scores
        return low_res_masks, iou_preds


class UnifiedSquashPredictor:
    """Interactive + grounding predictor for `UnifiedStudentModel` at canonical `768^2`."""

    def __init__(self, model: UnifiedStudentModel, img_size: int = 768, device: str = "cuda"):
        self.model = model
        self.img_size = img_size
        self.device = device
        self.amp_dtype = torch.bfloat16
        self.orig_hw: tuple[int, int] | None = None
        self.grounding_fpn: list[torch.Tensor] | None = None
        self.int_embed: tuple[torch.Tensor, list[torch.Tensor]] | None = None

    @torch.inference_mode()
    def set_image(self, image_rgb: np.ndarray, compute_grounding: bool = False) -> None:
        self.orig_hw = image_rgb.shape[:2]
        x = preprocess_image(image_rgb, size=self.img_size).unsqueeze(0).to(self.device)
        if compute_grounding:
            self.grounding_fpn, self.int_embed = self.model.encode_image(x)
        else:
            self.grounding_fpn = None
            self.int_embed = self.model.forward_interactive_embed(x)

    @staticmethod
    def _prep_mask_input(mask_input: np.ndarray | torch.Tensor | None, device: str) -> torch.Tensor | None:
        if mask_input is None:
            return None
        if isinstance(mask_input, torch.Tensor):
            m = mask_input.to(device=device, dtype=torch.float32)
        else:
            m = torch.from_numpy(np.asarray(mask_input, dtype=np.float32)).to(device=device)
        if m.ndim == 2:
            m = m[None, None, :, :]
        elif m.ndim == 3:
            m = m[:, None, :, :]
        return m

    @torch.inference_mode()
    def predict_box(
        self,
        box_xyxy: np.ndarray,
        multimask_output: bool = True,
        mask_input: np.ndarray | torch.Tensor | None = None,
        return_logits: bool = False,
    ) -> tuple[np.ndarray, float] | tuple[np.ndarray, float, np.ndarray]:
        assert self.int_embed is not None and self.orig_hw is not None
        boxes_t = torch.from_numpy(np.asarray(box_xyxy, dtype=np.float32))[None, :].to(self.device)
        m_in = self._prep_mask_input(mask_input, self.device)
        low_res, iou_preds = self.model.forward_prompts_squash(
            self.int_embed,
            self.orig_hw,
            boxes=boxes_t,
            mask_inputs=m_in,
            multimask_output=multimask_output,
            out_mask_size=None,
        )
        best_idx = int(torch.argmax(iou_preds[0]).item())
        full_mask = (
            F.interpolate(low_res[:, best_idx : best_idx + 1].float(), size=self.orig_hw, mode="bilinear", align_corners=False)[0, 0]
            .gt(0.0)
            .cpu()
            .numpy()
        )
        best_iou = float(iou_preds[0, best_idx].item())
        if return_logits:
            lr_np = torch.clamp(low_res[0, best_idx].float(), -32.0, 32.0).cpu().numpy()
            return full_mask, best_iou, lr_np
        return full_mask, best_iou

    @torch.inference_mode()
    def predict_boxes_batch(
        self,
        boxes_xyxy: np.ndarray,
        multimask_output: bool = True,
        chunk_size: int = 32,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.int_embed is not None and self.orig_hw is not None
        arr = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        if len(arr) == 0:
            h, w = self.orig_hw
            return np.zeros((0, h, w), dtype=bool), np.zeros((0,), dtype=np.float32)

        masks_out, scores_out = [], []
        for s in range(0, len(arr), chunk_size):
            b_t = torch.from_numpy(arr[s : s + chunk_size]).to(self.device)
            low_res, iou_preds = self.model.forward_prompts_squash(
                self.int_embed,
                self.orig_hw,
                boxes=b_t,
                multimask_output=multimask_output,
                out_mask_size=None,
            )
            best_idx = torch.argmax(iou_preds, dim=1)
            row_idx = torch.arange(len(best_idx), device=low_res.device)
            best_lr = low_res[row_idx, best_idx].unsqueeze(1)
            full_masks = (
                F.interpolate(best_lr.float(), size=self.orig_hw, mode="bilinear", align_corners=False)
                .squeeze(1)
                .gt(0.0)
                .cpu()
                .numpy()
            )
            best_scores = iou_preds[row_idx, best_idx].float().cpu().numpy()
            masks_out.append(full_masks)
            scores_out.append(best_scores)
        return np.concatenate(masks_out, axis=0), np.concatenate(scores_out, axis=0)

    @torch.inference_mode()
    def predict_points(
        self,
        point_coords: np.ndarray,
        point_labels: np.ndarray,
        multimask_output: bool = True,
        mask_input: np.ndarray | torch.Tensor | None = None,
        return_logits: bool = False,
    ) -> tuple[np.ndarray, float] | tuple[np.ndarray, float, np.ndarray]:
        assert self.int_embed is not None and self.orig_hw is not None
        c_t = torch.from_numpy(np.asarray(point_coords, dtype=np.float32))[None, :, :].to(self.device)
        l_t = torch.from_numpy(np.asarray(point_labels, dtype=np.int32))[None, :].to(self.device)
        m_in = self._prep_mask_input(mask_input, self.device)
        low_res, iou_preds = self.model.forward_prompts_squash(
            self.int_embed,
            self.orig_hw,
            point_coords=c_t,
            point_labels=l_t,
            mask_inputs=m_in,
            multimask_output=multimask_output,
            out_mask_size=None,
        )
        best_idx = int(torch.argmax(iou_preds[0]).item())
        full_mask = (
            F.interpolate(low_res[:, best_idx : best_idx + 1].float(), size=self.orig_hw, mode="bilinear", align_corners=False)[0, 0]
            .gt(0.0)
            .cpu()
            .numpy()
        )
        best_iou = float(iou_preds[0, best_idx].item())
        if return_logits:
            lr_np = torch.clamp(low_res[0, best_idx].float(), -32.0, 32.0).cpu().numpy()
            return full_mask, best_iou, lr_np
        return full_mask, best_iou


def warmstart_sam3_interactive_heads(
    student: UnifiedStudentModel,
    sam3_ckpt_path: str = os.path.join(DEFAULT_DATA_DIR, "checkpoints", "sam3.pt"),
) -> None:
    """Load `tracker.sam_prompt_encoder`, `tracker.sam_mask_decoder`, and fold `no_mem_embed` into `sam_emb2`."""
    ck = torch.load(str(sam3_ckpt_path), map_location="cpu", weights_only=True)
    msd = ck.get("model", ck)

    pe_sd = {k[len("tracker.sam_prompt_encoder.") :]: v for k, v in msd.items() if k.startswith("tracker.sam_prompt_encoder.")}
    md_sd = {k[len("tracker.sam_mask_decoder.") :]: v for k, v in msd.items() if k.startswith("tracker.sam_mask_decoder.")}
    assert len(pe_sd) > 0 and len(md_sd) > 0, "Failed to find tracker.sam_{prompt_encoder,mask_decoder} in sam3.pt!"

    student.prompt_encoder.load_state_dict(pe_sd, strict=True)
    student.mask_decoder.load_state_dict(md_sd, strict=True)
    if "tracker.no_mem_embed" in msd:
        with torch.no_grad():
            nme = msd["tracker.no_mem_embed"].detach().float().view(-1)
            student.shared_neck.sam_emb2[-1].bias.data.copy_(nme.to(student.shared_neck.sam_emb2[-1].bias.dtype))


def build_unified_student_from_ckpt(
    unified_ckpt_path: str,
    init_evit_ckpt: str,
    repos_dir: str = DEFAULT_REPOS_DIR,
    evit_model: str = "efficientvit-sam-l1",
    device: str = "cuda",
    sam3_ckpt_path: str = os.path.join(DEFAULT_DATA_DIR, "checkpoints", "sam3.pt"),
) -> tuple[UnifiedStudentModel, dict[str, Any]]:
    """Build `UnifiedStudentModel` (`55.31M`, zero `ScaleAdapterBlock`) and load checkpoint."""
    from models_wrapper import EfficientViTSamWrapper

    wrap = EfficientViTSamWrapper(evit_model, init_evit_ckpt, repos_dir, device)
    wrap.model.float()
    student = UnifiedStudentModel(wrap.model, UnifiedSharedFPNNeck().float(), repos_dir=repos_dir).to(device)
    ck = torch.load(str(unified_ckpt_path), map_location="cpu", weights_only=False)

    sd = ck.get("unified_state_dict", ck.get("state_dict"))
    if sd is not None and any(k.startswith("vision_int.") for k in sd):
        sd = {k[len("vision_int.") :]: v for k, v in sd.items() if k.startswith("vision_int.")}
    if sd is not None:
        # Strip any retired multires_grd_adapter keys cleanly
        sd = {k: v for k, v in sd.items() if not k.startswith("shared_neck.multires_grd_adapter.")}

    if sd is not None and any(k.startswith("mask_decoder.") for k in sd) and any(k.startswith("prompt_encoder.") for k in sd):
        student.load_state_dict(sd, strict=True)
        return student, ck

    if sd is not None:
        filtered = {
            k: v
            for k, v in sd.items()
            if k.startswith("backbone.") or (k.startswith("shared_neck.") and ".int_" not in k)
        }
        missing, unexpected = student.load_state_dict(filtered, strict=False)
        assert len(unexpected) == 0, f"Unexpected keys during trunk warm-start: {unexpected[:5]}"
        allowed_missing = (
            "shared_neck.sam_hr0.",
            "shared_neck.sam_hr1.",
            "shared_neck.sam_emb2.",
            "prompt_encoder.",
            "mask_decoder.",
        )
        bad_missing = [k for k in missing if not k.startswith(allowed_missing)]
        assert len(bad_missing) == 0, f"Missing trunk/pyramid keys: {bad_missing[:5]}"

    warmstart_sam3_interactive_heads(student, sam3_ckpt_path=sam3_ckpt_path)
    return student, ck
