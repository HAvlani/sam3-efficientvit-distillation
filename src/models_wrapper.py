"""Unified inference, differentiable training, and speed/MACs wrappers for EfficientViT-SAM and SAM 3."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import functional as TF


def ensure_repo_paths(repos_dir: str | Path) -> None:
    import types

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

    repos_dir = Path(repos_dir)
    for sub in ["efficientvit", "sam3"]:
        p = str(repos_dir / sub)
        if p not in sys.path:
            sys.path.insert(0, p)


def channel_layer_norm_2d(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Apply parameter-free channel-wise Layer Normalization across C for tensor (B, C, H, W)."""
    mean = x.mean(dim=1, keepdim=True)
    var = (x - mean).pow(2).mean(dim=1, keepdim=True)
    return (x - mean) * torch.rsqrt(var + eps)


@torch.no_grad()
def recalibrate_encoder_bn_stats(
    image_encoder: nn.Module,
    manifest: list[dict[str, Any]],
    train_indices: list[int],
    target_img_size: int = 512,
    num_images: int = 512,
    batch_size: int = 32,
    device: str = "cuda",
) -> None:
    """
    Recompute exact cumulative BatchNorm running_mean and running_var (momentum=None)
    on stationary encoder weights over `num_images` training images.
    """
    from datasets_zip import LazyZipReader

    bn_mods: list[tuple[nn.modules.batchnorm._BatchNorm, float | None]] = []
    for mod in image_encoder.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm) and mod.track_running_stats:
            bn_mods.append((mod, mod.momentum))
            mod.reset_running_stats()
            mod.momentum = None

    if not bn_mods:
        image_encoder.eval()
        return

    use_indices = train_indices[: min(num_images, len(train_indices))]
    readers: dict[str, LazyZipReader] = {}
    image_encoder.train()

    for start in range(0, len(use_indices), batch_size):
        batch_ids = use_indices[start : start + batch_size]
        tensors = []
        for idx in batch_ids:
            rec = manifest[idx]
            zp = rec["zip_path"]
            if zp not in readers:
                readers[zp] = LazyZipReader(zp)
            rgb = readers[zp].read_rgb(rec["img_member"])
            tensors.append(preprocess_for_efficientvit_sam(rgb, target_img_size=target_img_size)["tensor"])
        x = torch.stack(tensors, dim=0).to(device, dtype=torch.float32, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=False):
            _ = image_encoder(x)

    for mod, orig_mom in bn_mods:
        mod.momentum = orig_mom
    image_encoder.eval()


class EfficientViTSamWrapper:
    """Inference + differentiable distillation wrapper around EfficientViT-SAM (L0 / L1)."""

    def __init__(
        self,
        model_name: str,
        checkpoint_path: str | Path,
        repos_dir: str | Path = "/home/harshila/tinyml_sam3/repos",
        device: str = "cuda",
    ):
        ensure_repo_paths(repos_dir)
        from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor
        from efficientvit.sam_model_zoo import create_efficientvit_sam_model

        self.model_name = model_name
        self.device = device
        self.model = create_efficientvit_sam_model(model_name, pretrained=False)
        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        elif isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
            state_dict = ckpt["model"]
        else:
            state_dict = ckpt
        # Strip DDP 'module.' prefix if present
        cleaned = {(k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()}
        missing, unexpected = self.model.load_state_dict(cleaned, strict=False)
        if missing:
            print(f"[EfficientViTSamWrapper] Warning: missing keys ({len(missing)}): {missing[:5]}")
        if unexpected:
            print(f"[EfficientViTSamWrapper] Warning: unexpected keys ({len(unexpected)}): {unexpected[:5]}")

        self.model = self.model.to(device).eval()
        self.predictor = EfficientViTSamPredictor(self.model)

    @torch.inference_mode()
    def set_image(self, image_rgb: np.ndarray) -> None:
        self.predictor.set_image(image_rgb, image_format="RGB")

    @torch.inference_mode()
    def predict_box(self, box_xyxy: np.ndarray, multimask_output: bool = True) -> tuple[np.ndarray, float]:
        masks, ious, _ = self.predictor.predict(
            point_coords=None,
            point_labels=None,
            box=np.asarray(box_xyxy, dtype=np.float32),
            multimask_output=multimask_output,
        )
        best_idx = int(np.argmax(ious))
        return masks[best_idx], float(ious[best_idx])

    @torch.inference_mode()
    def predict_points(
        self,
        point_coords: np.ndarray,
        point_labels: np.ndarray,
        multimask_output: bool = True,
    ) -> tuple[np.ndarray, float]:
        masks, ious, _ = self.predictor.predict(
            point_coords=np.asarray(point_coords, dtype=np.float32),
            point_labels=np.asarray(point_labels, dtype=np.int32),
            box=None,
            multimask_output=multimask_output,
        )
        best_idx = int(np.argmax(ious))
        return masks[best_idx], float(ious[best_idx])


def preprocess_for_efficientvit_sam(
    image_rgb: np.ndarray, target_img_size: int = 512, prompt_canvas_size: int = 1024
) -> dict[str, Any]:
    """
    Exact preprocessing matching EfficientViTSam.transform, plus exact valid feature & prompt sizes.
    Returns:
      tensor: float32 (3, target_img_size, target_img_size)
      orig_hw: (H, W)
      input_hw_1024: (nh_1024, nw_1024) used by prompt_encoder & postprocess_masks
      feat_hw_64: (fh, fw) valid unpadded region inside the 64x64 encoder embedding
    """
    h, w = image_rgb.shape[:2]
    scale_512 = float(target_img_size) / float(max(h, w))
    nh_512 = int(h * scale_512 + 0.5)
    nw_512 = int(w * scale_512 + 0.5)

    pil_im = Image.fromarray(image_rgb)
    resized_pil = TF.resize(pil_im, [nh_512, nw_512])
    t = TF.to_tensor(resized_pil)
    t = TF.normalize(
        t,
        mean=[123.675 / 255.0, 116.28 / 255.0, 103.53 / 255.0],
        std=[58.395 / 255.0, 57.12 / 255.0, 57.375 / 255.0],
    )
    padded = F.pad(t, (0, target_img_size - nw_512, 0, target_img_size - nh_512), value=0.0)

    scale_1024 = float(prompt_canvas_size) / float(max(h, w))
    nh_1024 = int(h * scale_1024 + 0.5)
    nw_1024 = int(w * scale_1024 + 0.5)

    stride = target_img_size // 64
    fh = max(1, min(64, int(round(nh_512 / float(stride)))))
    fw = max(1, min(64, int(round(nw_512 / float(stride)))))

    return {
        "tensor": padded,
        "orig_hw": (h, w),
        "input_hw_1024": (nh_1024, nw_1024),
        "feat_hw_64": (fh, fw),
    }


def forward_student_prompts_unpadded(
    sam_model: nn.Module,
    img_embed_1x256x64x64: torch.Tensor,
    orig_hw: tuple[int, int],
    input_hw_1024: tuple[int, int],
    point_coords: torch.Tensor | None = None,
    point_labels: torch.Tensor | None = None,
    boxes: torch.Tensor | None = None,
    multimask_output: bool = True,
    out_mask_size: tuple[int, int] = (256, 256),
    return_all_slots: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Differentiable prompt decoding for EfficientViTSam.
    Accepts pixel coords/boxes in original (orig_h, orig_w) space, decodes masks,
    crops corner padding (:nh_1024, :nw_1024), and resizes to unpadded out_mask_size=(256, 256)
    so student mask logits align pixel-for-pixel with SAM 3's unpadded low_res_masks!
    """
    old_h, old_w = orig_hw
    new_h, new_w = input_hw_1024

    points_tuple = None
    if point_coords is not None and point_labels is not None:
        c = point_coords.clone().float()
        c[..., 0] = c[..., 0] * (float(new_w) / float(old_w))
        c[..., 1] = c[..., 1] * (float(new_h) / float(old_h))
        points_tuple = (c, point_labels.int())

    boxes_scaled = None
    if boxes is not None:
        b = boxes.clone().float().reshape(-1, 2, 2)
        b[..., 0] = b[..., 0] * (float(new_w) / float(old_w))
        b[..., 1] = b[..., 1] * (float(new_h) / float(old_h))
        boxes_scaled = b.reshape(-1, 4)

    sparse_emb, dense_emb = sam_model.prompt_encoder(
        points=points_tuple,
        boxes=boxes_scaled,
        masks=None,
    )
    if return_all_slots:
        low_res_masks, iou_preds = sam_model.mask_decoder.predict_masks(
            image_embeddings=img_embed_1x256x64x64,
            image_pe=sam_model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_emb,
            dense_prompt_embeddings=dense_emb,
        )
    else:
        low_res_masks, iou_preds = sam_model.mask_decoder(
            image_embeddings=img_embed_1x256x64x64,
            image_pe=sam_model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_emb,
            dense_prompt_embeddings=dense_emb,
            multimask_output=multimask_output,
        )
    # Remove corner padding and resize to common unpadded full-image grid (256, 256)
    aligned_masks = sam_model.postprocess_masks(
        low_res_masks,
        input_size=input_hw_1024,
        original_size=out_mask_size,
    )
    return aligned_masks, iou_preds


class SAM3TeacherWrapper:
    """Frozen SAM 3 interactive teacher wrapper exposing identical set_image / predict_box / predict_points API."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        repos_dir: str | Path = "/home/harshila/tinyml_sam3/repos",
        device: str = "cuda",
        use_bf16: bool = True,
    ):
        ensure_repo_paths(repos_dir)
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.device = device
        self.use_bf16 = use_bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        self.model = build_sam3_image_model(
            checkpoint_path=str(checkpoint_path),
            load_from_HF=False,
            device=device,
            eval_mode=True,
            enable_segmentation=True,
            enable_inst_interactivity=True,
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.processor = Sam3Processor(self.model, device=device)
        self.inst = self.model.inst_interactive_predictor
        self.inst._transforms.max_hole_area = 0.0
        self.inst._transforms.max_sprinkle_area = 0.0

        # Guard against leaked global torch.autocast from SAM 3 repo builders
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

    @torch.no_grad()
    def set_image(self, image_rgb: np.ndarray) -> torch.Tensor:
        """Encode single RGB uint8 image and cache interactive features; returns Z_T (1, 256, 72, 72)."""
        pil_im = Image.fromarray(image_rgb)
        orig_h, orig_w = image_rgb.shape[:2]
        ctx = torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False) if self.use_bf16 else torch.autocast("cuda", enabled=False)
        with ctx:
            state = self.processor.set_image(pil_im)
            backbone_out = state["backbone_out"]["sam2_backbone_out"]
            _, vision_feats, _, _ = self.inst.model._prepare_backbone_features(backbone_out)
            vision_feats[-1] = vision_feats[-1] + self.inst.model.no_mem_embed
            feats = [
                feat.permute(1, 2, 0).view(1, -1, *feat_size)
                for feat, feat_size in zip(vision_feats[::-1], self.inst._bb_feat_sizes[::-1])
            ][::-1]
        self.inst._features = {
            "image_embed": feats[-1].float(),
            "high_res_feats": [f.float() for f in feats[:-1]],
        }
        self.inst._is_image_set = True
        self.inst._is_batch = False
        self.inst._orig_hw = [(orig_h, orig_w)]
        return self.inst._features["image_embed"]

    @torch.no_grad()
    def set_image_batch(self, pil_images: list[Image.Image]) -> dict[str, Any]:
        """Batch-encode PIL RGB images on GPU; caches interactive batch features and returns dict."""
        ctx = torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False) if self.use_bf16 else torch.autocast("cuda", enabled=False)
        with ctx:
            state = self.processor.set_image_batch(pil_images)
            backbone_out = state["backbone_out"]["sam2_backbone_out"]
            _, vision_feats, _, _ = self.inst.model._prepare_backbone_features(backbone_out)
            vision_feats[-1] = vision_feats[-1] + self.inst.model.no_mem_embed
            bsz = len(pil_images)
            feats = [
                feat.permute(1, 2, 0).view(bsz, -1, *feat_size)
                for feat, feat_size in zip(vision_feats[::-1], self.inst._bb_feat_sizes[::-1])
            ][::-1]
        self.inst._features = {
            "image_embed": feats[-1].float(),
            "high_res_feats": [f.float() for f in feats[:-1]],
        }
        self.inst._is_image_set = True
        self.inst._is_batch = True
        self.inst._orig_hw = [(im.height, im.width) for im in pil_images]
        return self.inst._features

    @torch.no_grad()
    def set_image_batch_both(self, pil_images: list[Image.Image]) -> tuple[dict[str, Any], list[torch.Tensor]]:
        """Batch-encode PIL images once; return BOTH interactive `_features` and grounding `backbone_fpn`."""
        ctx = torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False) if self.use_bf16 else torch.autocast("cuda", enabled=False)
        with ctx:
            state = self.processor.set_image_batch(pil_images)
            grounding_fpn = [f.float() for f in state["backbone_out"]["backbone_fpn"]]
            backbone_out = state["backbone_out"]["sam2_backbone_out"]
            _, vision_feats, _, _ = self.inst.model._prepare_backbone_features(backbone_out)
            vision_feats[-1] = vision_feats[-1] + self.inst.model.no_mem_embed
            bsz = len(pil_images)
            feats = [
                feat.permute(1, 2, 0).view(bsz, -1, *feat_size)
                for feat, feat_size in zip(vision_feats[::-1], self.inst._bb_feat_sizes[::-1])
            ][::-1]
        self.inst._features = {
            "image_embed": feats[-1].float(),
            "high_res_feats": [f.float() for f in feats[:-1]],
        }
        self.inst._is_image_set = True
        self.inst._is_batch = True
        self.inst._orig_hw = [(im.height, im.width) for im in pil_images]
        return self.inst._features, grounding_fpn

    @torch.no_grad()
    def predict_box(self, box_xyxy: np.ndarray, multimask_output: bool = True) -> tuple[np.ndarray, float]:
        masks, ious, _ = self.inst.predict(
            point_coords=None,
            point_labels=None,
            box=np.asarray(box_xyxy, dtype=np.float32),
            multimask_output=multimask_output,
            return_logits=False,
            normalize_coords=True,
        )
        best_idx = int(np.argmax(ious))
        return masks[best_idx] > 0, float(ious[best_idx])

    @torch.no_grad()
    def predict_points(
        self,
        point_coords: np.ndarray,
        point_labels: np.ndarray,
        multimask_output: bool = True,
    ) -> tuple[np.ndarray, float]:
        masks, ious, _ = self.inst.predict(
            point_coords=np.asarray(point_coords, dtype=np.float32),
            point_labels=np.asarray(point_labels, dtype=np.int32),
            box=None,
            multimask_output=multimask_output,
            return_logits=False,
            normalize_coords=True,
        )
        best_idx = int(np.argmax(ious))
        return masks[best_idx] > 0, float(ious[best_idx])

    @torch.no_grad()
    def query_raw_lowres_for_img_idx(
        self,
        img_idx: int,
        point_coords: np.ndarray | None = None,
        point_labels: np.ndarray | None = None,
        box: np.ndarray | None = None,
        multimask_output: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Query teacher mask decoder for image `img_idx` in a currently set batch/single state.
        Returns (low_res_logits [K, 256, 256], iou_scores [K]) as CPU float16 tensors.
        """
        mask_in, unnorm_coords, labels, unnorm_box = self.inst._prep_prompts(
            point_coords,
            point_labels,
            box,
            None,
            True,
            img_idx=img_idx,
        )
        _, iou_preds, low_res_masks = self.inst._predict(
            unnorm_coords,
            labels,
            unnorm_box,
            mask_in,
            multimask_output=multimask_output,
            return_logits=True,
            img_idx=img_idx,
        )
        if low_res_masks.shape[-2:] != (256, 256):
            low_res_masks = F.interpolate(
                low_res_masks.float(), size=(256, 256), mode="bilinear", align_corners=False
            )
        return (
            low_res_masks.squeeze(0).detach().to(torch.float16).cpu(),
            iou_preds.squeeze(0).detach().to(torch.float16).cpu(),
        )

    @torch.no_grad()
    def query_all_slots_for_img_idx(
        self,
        img_idx: int,
        point_coords: np.ndarray | None = None,
        point_labels: np.ndarray | None = None,
        box: np.ndarray | None = None,
        mask_logits: np.ndarray | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Query ALL 4 raw slots from SAM 3's interactive decoder on GPU (`float32`), matching
        `sam1_task_predictor._predict` prompt encoding (`labels=[2,3]` box corners + `mask_in`).
        Returns `(low_res_4 [4, 288, 288], iou_preds_4 [4], obj_score_logit [1])`.
        """
        mask_in, unnorm_coords, labels, unnorm_box = self.inst._prep_prompts(
            point_coords,
            point_labels,
            box,
            mask_logits,
            True,
            img_idx=img_idx,
        )
        concat_points = (unnorm_coords, labels) if unnorm_coords is not None else None
        if unnorm_box is not None:
            box_coords = unnorm_box.reshape(-1, 2, 2)
            box_labels = torch.tensor([[2, 3]], dtype=torch.int32, device=box_coords.device).repeat(unnorm_box.size(0), 1)
            if concat_points is not None:
                concat_points = (
                    torch.cat([box_coords, concat_points[0]], dim=1),
                    torch.cat([box_labels, concat_points[1]], dim=1),
                )
            else:
                concat_points = (box_coords, box_labels)

        emb = self.inst._features["image_embed"][img_idx].unsqueeze(0)
        gh, gw = int(emb.shape[-2]), int(emb.shape[-1])
        if mask_in is not None and mask_in.shape[-2:] != (4 * gh, 4 * gw):
            mask_in = F.interpolate(mask_in.float(), size=(4 * gh, 4 * gw), mode="bilinear", align_corners=False)

        ctx = torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False) if self.use_bf16 else torch.autocast("cuda", enabled=False)
        with ctx:
            sparse_emb, dense_emb = self.inst.model.sam_prompt_encoder(
                points=concat_points,
                boxes=None,
                masks=mask_in,
            )
            high_res_features = [feat_level[img_idx].unsqueeze(0) for feat_level in self.inst._features["high_res_feats"]]
            batched_mode = concat_points is not None and concat_points[0].shape[0] > 1
            low_res_masks, iou_preds, _, obj_scores = self.inst.model.sam_mask_decoder.predict_masks(
                image_embeddings=emb,
                image_pe=self.inst.model.sam_prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_emb,
                dense_prompt_embeddings=dense_emb,
                repeat_image=batched_mode,
                high_res_features=high_res_features,
            )

        low_res_masks = torch.clamp(low_res_masks.float(), -32.0, 32.0)
        if low_res_masks.shape[-2:] != (288, 288):
            low_res_masks = F.interpolate(low_res_masks, size=(288, 288), mode="bilinear", align_corners=False)
        return (
            low_res_masks.squeeze(0).detach(),
            iou_preds.squeeze(0).detach().float(),
            obj_scores.squeeze(0).detach().float(),
        )


def benchmark_speed_and_complexity(
    wrapper: EfficientViTSamWrapper | SAM3TeacherWrapper,
    warmup_iters: int = 15,
    bench_iters: int = 80,
    batch_size_throughput: int = 8,
) -> dict[str, Any]:
    """Measure parameter count, encoder GMACs (when supported), single-image latency (ms), and throughput (img/s)."""
    is_teacher = isinstance(wrapper, SAM3TeacherWrapper)
    root_mod = wrapper.model
    total_params_m = sum(p.numel() for p in root_mod.parameters()) / 1e6

    if is_teacher:
        enc_params_m = sum(p.numel() for p in root_mod.backbone.vision_backbone.parameters()) / 1e6
    else:
        enc_params_m = sum(p.numel() for p in root_mod.image_encoder.parameters()) / 1e6

    # GMACs measurement for student image_encoder via torchprofile
    encoder_gmacs = None
    if not is_teacher:
        try:
            from torchprofile import profile_macs

            img_sz = root_mod.image_size[1]
            dummy_in = torch.randn(1, 3, img_sz, img_sz, device=wrapper.device)
            with torch.no_grad():
                macs = profile_macs(root_mod.image_encoder, dummy_in)
            encoder_gmacs = float(macs) / 1e9
        except Exception as e:
            print(f"[benchmark] Warning: profile_macs failed: {e}")

    # End-to-end single-image (set_image + 1 box prompt) latency in FP16/BF16
    dummy_rgb = np.random.randint(0, 255, size=(512, 512, 3), dtype=np.uint8)
    dummy_box = np.array([64.0, 64.0, 448.0, 448.0], dtype=np.float32)

    dtype_amp = torch.bfloat16 if is_teacher else torch.float16
    torch.cuda.synchronize()
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype_amp):
        for _ in range(warmup_iters):
            wrapper.set_image(dummy_rgb)
            wrapper.predict_box(dummy_box)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(bench_iters):
            wrapper.set_image(dummy_rgb)
            wrapper.predict_box(dummy_box)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

    e2e_ms = 1000.0 * elapsed / float(bench_iters)

    # Batched encoder throughput (images / sec) in FP16/BF16
    if is_teacher:
        pil_batch = [Image.fromarray(dummy_rgb) for _ in range(batch_size_throughput)]
        with torch.inference_mode(), torch.autocast("cuda", dtype=dtype_amp):
            for _ in range(5):
                wrapper.set_image_batch(pil_batch)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            n_batches = 10
            for _ in range(n_batches):
                wrapper.set_image_batch(pil_batch)
            torch.cuda.synchronize()
            enc_elapsed = time.perf_counter() - t0
        enc_imgs_per_sec = float(n_batches * batch_size_throughput) / enc_elapsed
    else:
        img_sz = root_mod.image_size[1]
        t_batch = torch.randn(batch_size_throughput, 3, img_sz, img_sz, device=wrapper.device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            for _ in range(15):
                _ = root_mod.image_encoder(t_batch)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            n_batches = 40
            for _ in range(n_batches):
                _ = root_mod.image_encoder(t_batch)
            torch.cuda.synchronize()
            enc_elapsed = time.perf_counter() - t0
        enc_imgs_per_sec = float(n_batches * batch_size_throughput) / enc_elapsed

    return {
        "gpu_name": torch.cuda.get_device_name(0),
        "total_params_M": round(total_params_m, 2),
        "image_encoder_params_M": round(enc_params_m, 2),
        "image_encoder_GMACs": round(encoder_gmacs, 2) if encoder_gmacs is not None else None,
        "end_to_end_latency_ms": round(e2e_ms, 2),
        "encoder_throughput_img_per_s": round(enc_imgs_per_sec, 1),
    }
