"""TinyML extensions: EfficientViT-SAM-B0/B1 registration, Conv+BN fusion, and real INT8 / W4A8 quantization."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from models_wrapper import ensure_repo_paths


def register_tiny_sam_models(repos_dir: str | Path = "/home/harshila/tinyml_sam3/repos") -> None:
    """Register `efficientvit-sam-b0` and `efficientvit-sam-b1` into EfficientViT-SAM's model zoo."""
    ensure_repo_paths(repos_dir)
    from efficientvit.models.efficientvit.backbone import efficientvit_backbone_b0, efficientvit_backbone_b1
    from efficientvit.models.efficientvit.sam import (
        EfficientViTSam,
        EfficientViTSamImageEncoder,
        SamNeck,
        build_efficientvit_sam,
    )
    from efficientvit.sam_model_zoo import REGISTERED_EFFICIENTVIT_SAM_MODEL

    def efficientvit_sam_b0(image_size: int = 512, **kwargs: Any) -> EfficientViTSam:
        backbone = efficientvit_backbone_b0(**kwargs)
        neck = SamNeck(
            fid_list=["stage4", "stage3", "stage2"],
            in_channel_list=[128, 64, 32],
            head_width=128,
            head_depth=2,
            expand_ratio=1,
            middle_op="fmb",
            out_dim=256,
        )
        image_encoder = EfficientViTSamImageEncoder(backbone, neck)
        return build_efficientvit_sam(image_encoder, image_size)

    def efficientvit_sam_b1(image_size: int = 512, **kwargs: Any) -> EfficientViTSam:
        backbone = efficientvit_backbone_b1(**kwargs)
        neck = SamNeck(
            fid_list=["stage4", "stage3", "stage2"],
            in_channel_list=[256, 128, 64],
            head_width=192,
            head_depth=3,
            expand_ratio=1,
            middle_op="fmb",
            out_dim=256,
        )
        image_encoder = EfficientViTSamImageEncoder(backbone, neck)
        return build_efficientvit_sam(image_encoder, image_size)

    if "efficientvit-sam-b0" not in REGISTERED_EFFICIENTVIT_SAM_MODEL:
        REGISTERED_EFFICIENTVIT_SAM_MODEL["efficientvit-sam-b0"] = (efficientvit_sam_b0, 1e-6, None)
    if "efficientvit-sam-b1" not in REGISTERED_EFFICIENTVIT_SAM_MODEL:
        REGISTERED_EFFICIENTVIT_SAM_MODEL["efficientvit-sam-b1"] = (efficientvit_sam_b1, 1e-6, None)


def fuse_conv_bn_in_efficientvit(model: nn.Module) -> tuple[nn.Module, int]:
    """
    Algebraically fold every stationary `BatchNorm2d` inside `ConvLayer` (`conv` + `norm`)
    into a single `nn.Conv2d` with bias, replacing `norm` with `nn.Identity()`.
    Zero accuracy loss and removes all BN memory-bandwidth ops at inference.
    """
    fused = copy.deepcopy(model).eval()
    n_fused = 0
    for mod in fused.modules():
        conv = getattr(mod, "conv", None)
        norm = getattr(mod, "norm", None)
        if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
            w = conv.weight.detach().float()
            b = conv.bias.detach().float() if conv.bias is not None else torch.zeros(w.shape[0], device=w.device)
            mean = norm.running_mean.detach().float()
            var = norm.running_var.detach().float()
            gamma = norm.weight.detach().float() if norm.weight is not None else torch.ones_like(mean)
            beta = norm.bias.detach().float() if norm.bias is not None else torch.zeros_like(mean)
            scale = gamma * torch.rsqrt(var + norm.eps)

            w_fused = w * scale.view(-1, 1, 1, 1)
            b_fused = (b - mean) * scale + beta

            new_conv = nn.Conv2d(
                in_channels=conv.in_channels,
                out_channels=conv.out_channels,
                kernel_size=conv.kernel_size,
                stride=conv.stride,
                padding=conv.padding,
                dilation=conv.dilation,
                groups=conv.groups,
                bias=True,
                padding_mode=conv.padding_mode,
            ).to(device=w.device, dtype=conv.weight.dtype)
            new_conv.weight.data.copy_(w_fused.to(conv.weight.dtype))
            new_conv.bias.data.copy_(b_fused.to(conv.weight.dtype))
            mod.conv = new_conv
            mod.norm = nn.Identity()
            n_fused += 1
    return fused, n_fused


class QuantActFake(nn.Module):
    """Per-tensor dynamic INT8 symmetric activation quantizer for Conv2d / Linear inputs."""

    def __init__(self, bits: int = 8):
        super().__init__()
        self.qmax = (1 << (bits - 1)) - 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qmax <= 0:
            return x
        amax = x.detach().abs().amax()
        if amax < 1e-8:
            return x
        scale = amax / float(self.qmax)
        q = torch.clamp(torch.round(x / scale), -self.qmax, self.qmax)
        return (q * scale).to(x.dtype)


def _quantize_weight_int8_per_channel(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric INT8 weight quantization; returns (dequant_w, q_int8, scales_fp16)."""
    wf = w.detach().float()
    flat = wf.view(wf.shape[0], -1)
    amax = flat.abs().amax(dim=1).clamp(min=1e-8)
    scale = amax / 127.0
    q = torch.clamp(torch.round(flat / scale[:, None]), -127, 127).to(torch.int8)
    dq = (q.float() * scale[:, None]).view_as(wf).to(w.dtype)
    return dq, q.view_as(w).cpu(), scale.to(torch.float16).cpu()


def _quantize_weight_int4_grouped(
    w: torch.Tensor, group_size: int = 64
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Symmetric 4-bit [-7, 7] groupwise weight quantization (`group_size=64`).
    Packs two signed 4-bit values (+8 offset -> [1..15]) per `uint8` byte for genuine 4-bit storage!
    """
    wf = w.detach().float()
    orig_shape = wf.shape
    numel = wf.numel()
    pad = (group_size - (numel % group_size)) % group_size
    flat = F.pad(wf.reshape(-1), (0, pad), value=0.0) if pad > 0 else wf.reshape(-1)
    groups = flat.view(-1, group_size)
    amax = groups.abs().amax(dim=1).clamp(min=1e-8)
    scale = amax / 7.0
    q = torch.clamp(torch.round(groups / scale[:, None]), -7, 7).to(torch.int8)
    dq_flat = (q.float() * scale[:, None]).reshape(-1)
    if pad > 0:
        dq_flat = dq_flat[:numel]
    dq = dq_flat.view(orig_shape).to(w.dtype)

    # Pack two 4-bit integers (shifted by +8 into 0..15) per uint8 byte
    q_u8 = (q.reshape(-1) + 8).to(torch.uint8)
    if q_u8.numel() % 2 == 1:
        q_u8 = F.pad(q_u8, (0, 1), value=8)
    packed = ((q_u8[0::2] << 4) | (q_u8[1::2] & 0x0F)).cpu()
    return dq, packed, scale.to(torch.float16).cpu()


def quantize_sam_model(
    model: nn.Module, mode: str = "int8", group_size: int = 64, quant_activations: bool = True
) -> tuple[nn.Module, dict[str, Any]]:
    """
    Fuse `Conv+BN`, quantize all `Conv2d` and `Linear` weights (`mode='int8'` for W8A8 or `mode='w4a8'` for W4A8),
    optionally wrap `Conv2d`/`Linear` inputs with dynamic `INT8` activation quantization, and build a genuinely
    bit-packed checkpoint dictionary to measure exact serialized model size in MB.
    """
    assert mode in ("fp16_fused", "int8", "w4a8"), f"Unsupported mode {mode}"
    qmodel, n_fused = fuse_conv_bn_in_efficientvit(model)
    packed_payload: dict[str, Any] = {"mode": mode, "n_fused_bn": n_fused, "tensors": {}}

    if mode == "fp16_fused":
        for k, v in qmodel.state_dict().items():
            packed_payload["tensors"][k] = v.detach().to(torch.float16).cpu()
        return qmodel, packed_payload

    for name, mod in list(qmodel.named_modules()):
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            # Depthwise 3x3 convs have very few weights (<5% of total) and high sensitivity in 4-bit;
            # keep depthwise convs in INT8 even in W4A8 mode (standard TinyML practice, e.g. SmoothQuant/AWQ/MCUNet)!
            is_dw = isinstance(mod, nn.Conv2d) and mod.groups == mod.in_channels and mod.in_channels > 1
            if mode == "int8" or is_dw or mod.weight.numel() < 256:
                dq, qw, sc = _quantize_weight_int8_per_channel(mod.weight.data)
                mod.weight.data.copy_(dq)
                packed_payload["tensors"][f"{name}.weight.int8"] = qw
                packed_payload["tensors"][f"{name}.weight.scale"] = sc
            else:
                dq, packed4, sc4 = _quantize_weight_int4_grouped(mod.weight.data, group_size=group_size)
                mod.weight.data.copy_(dq)
                packed_payload["tensors"][f"{name}.weight.int4_packed"] = packed4
                packed_payload["tensors"][f"{name}.weight.scale"] = sc4
                packed_payload["tensors"][f"{name}.weight.shape"] = torch.tensor(list(mod.weight.shape), dtype=torch.int32)

            if mod.bias is not None:
                packed_payload["tensors"][f"{name}.bias.fp16"] = mod.bias.detach().to(torch.float16).cpu()

            if quant_activations:
                act_q = QuantActFake(bits=8)

                def _pre_hook(m: nn.Module, inp: tuple[Any, ...], _aq: nn.Module = act_q) -> tuple[Any, ...]:
                    if inp and isinstance(inp[0], torch.Tensor) and inp[0].is_floating_point():
                        return (_aq(inp[0]),) + inp[1:]
                    return inp

                mod.register_forward_pre_hook(_pre_hook)

    # Save remaining non-Conv/Linear parameters (LayerNorm, embeddings, positional tokens) in FP16
    covered_prefixes = {
        k.rsplit(".weight.", 1)[0]
        for k in packed_payload["tensors"]
        if ".weight." in k
    }
    for k, v in qmodel.state_dict().items():
        mod_prefix = k.rsplit(".", 1)[0]
        if mod_prefix not in covered_prefixes:
            packed_payload["tensors"][f"{k}.fp16"] = v.detach().to(torch.float16).cpu()

    return qmodel, packed_payload
