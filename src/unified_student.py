"""Simplified Single-Pass Unified EfficientViT-SAM3 Model (~106.2M E2E):
- ONE multi-resolution squash input (`768^2` fast default or `1024^2` high-res) & ONE shared
  EfficientViT-L1 trunk (`38.04M`)
- ONE shared GroupNorm FPN pyramid (`UnifiedSharedFPNNeck`, `13.05M`):
  fuses backbone stages 2/3/4 at `p2` (`72^2` at `768^2`) and builds top-down `[p0, p1, p2]`
  (`[288^2, 144^2, 72^2]`) shared directly by:
    1) Frozen grounding FPN outputs `[fpn0, fpn1, fpn2]` (`11.32M`)
    2) Native SAM 3 interactive projections (`1.73M`: `sam_hr0 [32ch, 288^2]`, `sam_hr1 [64ch, 144^2]`,
       `sam_emb2 [256ch, 72^2]`) feeding SAM 3's own `PromptEncoder` + high-res `MaskDecoder` (`4.22M`).
Zero legacy SAM 1 `64x64` decoder, zero `3.91M` `int_adapter`, zero `SafeLayerNorm2d`, zero heuristics.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models_wrapper import ensure_repo_paths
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
    repos_dir: str = "/home/harshila/tinyml_sam3/repos",
) -> tuple[nn.Module, nn.Module]:
    """Construct SAM 3's native `PromptEncoder(72^2, 1008^2)` and high-res `MaskDecoder` (`4.22M`) on CPU."""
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
    native interactive projections). Computes `[p0_mid (288^2), p1_mid (144^2), p2_in/p2_mid (72^2)]`
    once and feeds both open-vocabulary grounding `[fpn0, fpn1, fpn2]` and SAM 3's interactive head
    `(sam_emb2 [256ch, 72^2], [sam_hr0 [32ch, 288^2], sam_hr1 [64ch, 144^2]])`.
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

        # Shared top-down FPN + grounding projections (72^2, 144^2, 288^2)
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

        # Native SAM 3 interactive projections (~1.73M params) directly on the shared pyramid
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

    def interactive_projection_modules(self) -> list[nn.Module]:
        return [self.sam_hr0, self.sam_hr1, self.sam_emb2]

    @staticmethod
    def _grid_sizes(backbone_dict: dict[str, torch.Tensor]) -> tuple[int, int, int]:
        s0_h = int(backbone_dict["stage0"].shape[-2])
        p2_sz = int(round(s0_h * 72.0 / 384.0))
        p1_sz = 2 * p2_sz
        p0_sz = 4 * p2_sz
        return p2_sz, p1_sz, p0_sz

    def forward_shared_in(self, backbone_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        p2_sz, _, _ = self._grid_sizes(backbone_dict)
        s2, s3, s4 = backbone_dict["stage2"], backbone_dict["stage3"], backbone_dict["stage4"]
        return (
            F.interpolate(self.lat_s2(s2), size=(p2_sz, p2_sz), mode="bilinear", align_corners=False)
            + F.interpolate(self.lat_s3(s3), size=(p2_sz, p2_sz), mode="bilinear", align_corners=False)
            + F.interpolate(self.lat_s4(s4), size=(p2_sz, p2_sz), mode="bilinear", align_corners=False)
        )

    def forward_pyramid_intermediates(
        self, backbone_dict: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, p1_sz, p0_sz = self._grid_sizes(backbone_dict)
        p2_in = self.forward_shared_in(backbone_dict)
        p2_mid = self.fuse_p2(p2_in)

        s0, s1 = backbone_dict["stage0"], backbone_dict["stage1"]
        p1_in = (
            F.interpolate(self.lat_s1(s1), size=(p1_sz, p1_sz), mode="bilinear", align_corners=False)
            + F.interpolate(self.top_p1(p2_mid), size=(p1_sz, p1_sz), mode="bilinear", align_corners=False)
        )
        p1_mid = F.gelu(self.norm_p1(p1_in))

        p0_in = (
            F.interpolate(self.lat_s0(s0), size=(p0_sz, p0_sz), mode="bilinear", align_corners=False)
            + F.interpolate(self.top_p0(p1_mid), size=(p0_sz, p0_sz), mode="bilinear", align_corners=False)
        )
        p0_mid = F.gelu(self.norm_p0(p0_in))
        return p2_in, p2_mid, p1_mid, p0_mid

    def forward_grounding_from_intermediates(
        self, p2_mid: torch.Tensor, p1_mid: torch.Tensor, p0_mid: torch.Tensor
    ) -> list[torch.Tensor]:
        fpn2 = self.out_p2(self.norm_p2(p2_mid))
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
      - `backbone`: EfficientViT-L1 trunk (`38.04M`), unpadded squash input (`768^2` or `1024^2`)
      - `shared_neck`: `UnifiedSharedFPNNeck` (`13.05M`), shared `[288^2, 144^2, 72^2]` FPN
      - `prompt_encoder` + `mask_decoder`: SAM 3's native high-res interactive head (`4.22M`)
    """

    def __init__(
        self,
        evit_sam_model: nn.Module,
        shared_neck: UnifiedSharedFPNNeck | None = None,
        repos_dir: str = "/home/harshila/tinyml_sam3/repos",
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
        multimask_output: bool = True,
        out_mask_size: tuple[int, int] | None = (256, 256),
        return_all_slots: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Differentiable interactive prompt decoding under unpadded squash geometry.
        Scales pixel coords linearly by `(1008/W, 1008/H)` to match SAM 3's `PromptEncoder`
        and decodes native `[288^2, 144^2, 72^2]` high-resolution mask logits.
        """
        emb2, high_res = int_feats
        orig_h, orig_w = orig_hw
        scale_x = 1008.0 / float(orig_w)
        scale_y = 1008.0 / float(orig_h)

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
        gh, gw = emb2.shape[-2:]
        image_pe = self.prompt_encoder.get_dense_pe().to(device=emb2.device, dtype=emb2.dtype)
        if (gh, gw) != image_pe.shape[-2:]:
            image_pe = F.interpolate(image_pe, size=(gh, gw), mode="bilinear", align_corners=False)
        if (gh, gw) != dense_emb.shape[-2:]:
            dense_emb = F.interpolate(dense_emb, size=(gh, gw), mode="bilinear", align_corners=False)
        dense_emb = dense_emb.to(device=emb2.device, dtype=emb2.dtype)
        sparse_emb = sparse_emb.to(device=emb2.device, dtype=emb2.dtype)

        n_prompts = sparse_emb.shape[0]
        if emb2.shape[0] == 1 and n_prompts > 1:
            emb_in = emb2.expand(n_prompts, -1, -1, -1)
            hr_in = [h.expand(n_prompts, -1, -1, -1) for h in high_res]
        else:
            emb_in = emb2
            hr_in = high_res

        if return_all_slots:
            low_res_masks, iou_preds, _, _ = self.mask_decoder.predict_masks(
                image_embeddings=emb_in,
                image_pe=image_pe,
                sparse_prompt_embeddings=sparse_emb,
                dense_prompt_embeddings=dense_emb,
                repeat_image=False,
                high_res_features=hr_in,
            )
        else:
            low_res_masks, iou_preds, _, _ = self.mask_decoder(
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
        return low_res_masks, iou_preds


class UnifiedSquashPredictor:
    """
    Drop-in interactive + grounding predictor for `UnifiedStudentModel`.
    Encodes each image ONCE at `img_size x img_size` squash (`768^2` or `1024^2`) and serves
    both interactive clicks/boxes (SAM 3 high-res decoder) and grounding FPN from one pass.
    """

    def __init__(self, model: UnifiedStudentModel, img_size: int = 768, device: str = "cuda"):
        self.model = model
        self.img_size = img_size
        self.device = device
        self.orig_hw: tuple[int, int] | None = None
        self.grounding_fpn: list[torch.Tensor] | None = None
        self.int_embed: tuple[torch.Tensor, list[torch.Tensor]] | None = None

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
            out_mask_size=None,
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
            out_mask_size=None,
        )
        best_idx = int(torch.argmax(iou_preds[0]).item())
        full_mask = (
            F.interpolate(low_res[:, best_idx : best_idx + 1].float(), size=self.orig_hw, mode="bilinear", align_corners=False)[0, 0]
            .gt(0.0)
            .cpu()
            .numpy()
        )
        return full_mask, float(iou_preds[0, best_idx].item())


def warmstart_sam3_interactive_heads(
    student: UnifiedStudentModel,
    sam3_ckpt_path: str = "/home/harshila/orcd/pool/tinyml_sam3/checkpoints/sam3.pt",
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
    repos_dir: str = "/home/harshila/tinyml_sam3/repos",
    evit_model: str = "efficientvit-sam-l1",
    device: str = "cuda",
    sam3_ckpt_path: str = "/home/harshila/orcd/pool/tinyml_sam3/checkpoints/sam3.pt",
) -> tuple[UnifiedStudentModel, dict[str, Any]]:
    """Build `UnifiedStudentModel` and load a unified_v3 (`strict=True`) or legacy grounding-trunk checkpoint."""
    from models_wrapper import EfficientViTSamWrapper

    wrap = EfficientViTSamWrapper(evit_model, init_evit_ckpt, repos_dir, device)
    wrap.model.float()
    student = UnifiedStudentModel(wrap.model, UnifiedSharedFPNNeck().float(), repos_dir=repos_dir).to(device)
    ck = torch.load(str(unified_ckpt_path), map_location="cpu", weights_only=False)

    sd = ck.get("unified_state_dict", ck.get("state_dict"))
    if sd is not None and any(k.startswith("mask_decoder.transformer.") and "prompt_encoder.pe_layer." in sd for k in sd):
        # Native unified_v3 checkpoint: strict load
        missing, unexpected = student.load_state_dict(sd, strict=True)
        assert not missing and not unexpected
        return student, ck

    if sd is not None:
        # Warm-start frozen backbone + shared grounding FPN from unified_v2_final.pt
        filtered = {
            k: v
            for k, v in sd.items()
            if k.startswith("backbone.")
            or (k.startswith("shared_neck.") and ".int_" not in k)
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
        bad = [k for k in missing if not k.startswith(allowed_missing)]
        assert len(bad) == 0, f"Unexpected missing keys in unified trunk warm-start: {bad[:5]}"
        warmstart_sam3_interactive_heads(student, sam3_ckpt_path=sam3_ckpt_path)
        return student, ck

    raise KeyError(f"Unrecognized unified checkpoint format in {unified_ckpt_path}: keys={list(ck.keys())}")
