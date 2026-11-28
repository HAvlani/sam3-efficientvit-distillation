"""Fast Straight-Through Estimator (STE) Quantization-Aware Self-Distillation (QAT-KD)
for Conv+BN-fused EfficientViT-SAM models (`int8` 33.6 MB / 5.4 MB and `w4` 4-bit 19.8 MB / 3.1 MB),
followed by genuine bit-packed export and full COCO + HQSeg zero-shot evaluation."""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets_zip import COCOZipValDataset, index_hqseg_zip_splits
from eval_suite import (
    evaluate_coco_points_and_gtbox,
    evaluate_coco_vitdet_boxes,
    evaluate_hqseg_suite,
)
from models_wrapper import EfficientViTSamWrapper, benchmark_speed_and_complexity
from tinyml_models import (
    _quantize_weight_int4_grouped,
    _quantize_weight_int8_per_channel,
    fuse_conv_bn_in_efficientvit,
    register_tiny_sam_models,
)
from train_feature_kd import ChunkImageDataset


class STEQuantConv2d(nn.Module):
    """Conv2d wrapper applying Straight-Through Estimator (STE) weight quantization (`int8` or `w4` g=32) on forward."""

    def __init__(self, conv: nn.Conv2d, bits: int = 8, group_size: int = 32):
        super().__init__()
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        self.kernel_size = conv.kernel_size
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups
        self.bits = bits
        self.group_size = group_size
        self.weight = nn.Parameter(conv.weight.detach().clone())
        if conv.bias is not None:
            self.bias = nn.Parameter(conv.bias.detach().clone())
        else:
            self.register_parameter("bias", None)

    def _ste_weight(self) -> torch.Tensor:
        w = self.weight
        if self.bits == 8:
            wf = w.float().view(w.shape[0], -1)
            sc = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
            dq = (torch.clamp(torch.round(wf / sc), -127.0, 127.0) * sc).view_as(w).to(w.dtype)
        else:
            wf = w.float()
            n = wf.numel()
            pad = (self.group_size - (n % self.group_size)) % self.group_size
            fl = F.pad(wf.reshape(-1), (0, pad)) if pad else wf.reshape(-1)
            g = fl.view(-1, self.group_size)
            sc = g.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 7.0
            dq = (torch.clamp(torch.round(g / sc), -7.0, 7.0) * sc).reshape(-1)[:n].view_as(w).to(w.dtype)
        return w + (dq - w).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(
            x, self._ste_weight(), self.bias, self.stride, self.padding, self.dilation, self.groups
        )


def build_qat_encoder(fused_encoder: nn.Module, mode: str = "int8", group_size: int = 32) -> nn.Module:
    """Replace `nn.Conv2d` modules in `fused_encoder` with `STEQuantConv2d` for QAT self-distillation."""
    qat_enc = copy.deepcopy(fused_encoder)

    def _replace(parent: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Conv2d):
                is_dw = child.groups == child.in_channels and child.in_channels > 1
                is_stem = "stages.0" in full_name or "input_stem" in full_name
                bits = 8 if (mode == "int8" or is_dw or is_stem or child.weight.numel() < 2048) else 4
                setattr(parent, child_name, STEQuantConv2d(child, bits=bits, group_size=group_size))
            else:
                _replace(child, full_name)

    _replace(qat_enc)
    return qat_enc


def bake_and_pack_qat_model(
    fused_base_model: nn.Module, qat_encoder: nn.Module, mode: str = "int8", group_size: int = 32
) -> tuple[nn.Module, dict[str, Any]]:
    """Bake QAT-trained STE weights back into standard `nn.Conv2d`/`nn.Linear` modules and pack int8/int4 tensors."""
    final_model = copy.deepcopy(fused_base_model).eval()
    payload: dict[str, Any] = {"mode": f"qat_{mode}", "tensors": {}}

    # Copy trained weights from qat_encoder back to final_model.image_encoder and quantize-pack
    qat_dict = dict(qat_encoder.named_modules())
    for name, mod in final_model.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            if name.startswith("image_encoder."):
                sub = name[len("image_encoder."):]
                if sub in qat_dict and isinstance(qat_dict[sub], STEQuantConv2d):
                    mod.weight.data.copy_(qat_dict[sub].weight.data)
                    if mod.bias is not None and qat_dict[sub].bias is not None:
                        mod.bias.data.copy_(qat_dict[sub].bias.data)

            is_dw = isinstance(mod, nn.Conv2d) and mod.groups == mod.in_channels and mod.in_channels > 1
            is_stem = "stages.0" in name or "input_stem" in name
            in_dec = name.startswith("mask_decoder") or name.startswith("prompt_encoder")
            if mode == "int8" or is_dw or is_stem or in_dec or mod.weight.numel() < 2048:
                dq, qw, sc = _quantize_weight_int8_per_channel(mod.weight.data)
                mod.weight.data.copy_(dq)
                payload["tensors"][f"{name}.weight.int8"] = qw
                payload["tensors"][f"{name}.weight.scale"] = sc
            else:
                dq, p4, sc4 = _quantize_weight_int4_grouped(mod.weight.data, group_size=group_size)
                mod.weight.data.copy_(dq)
                payload["tensors"][f"{name}.weight.int4_packed"] = p4
                payload["tensors"][f"{name}.weight.scale"] = sc4
                payload["tensors"][f"{name}.weight.shape"] = torch.tensor(list(mod.weight.shape), dtype=torch.int32)

            if mod.bias is not None:
                payload["tensors"][f"{name}.bias.fp16"] = mod.bias.detach().to(torch.float16).cpu()

    covered = {k.rsplit(".weight.", 1)[0] for k in payload["tensors"] if ".weight." in k}
    for k, v in final_model.state_dict().items():
        if k.rsplit(".", 1)[0] not in covered:
            payload["tensors"][f"{k}.fp16"] = v.detach().to(torch.float16).cpu()

    return final_model, payload


def main() -> None:
    parser = argparse.ArgumentParser(description="STE QAT Self-Distillation + Full Zero-Shot Evaluation")
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--model_type", type=str, required=True)
    parser.add_argument("--float_ckpt", type=str, required=True)
    parser.add_argument("--mode", type=str, required=True, choices=["int8", "w4"])
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--qat_images", type=int, default=16000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--save_packed_ckpt", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3")
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    t0 = time.time()
    register_tiny_sam_models(args.repos_dir)
    from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor

    data_dir = Path(args.data_dir)
    wrapper = EfficientViTSamWrapper(args.model_type, args.float_ckpt, repos_dir=args.repos_dir)
    fused_model, n_fused = fuse_conv_bn_in_efficientvit(wrapper.model)
    fused_model = fused_model.cuda().eval()
    for p in fused_model.parameters():
        p.requires_grad_(False)

    qat_enc = build_qat_encoder(fused_model.image_encoder, mode=args.mode, group_size=32).cuda().train()
    for p in qat_enc.parameters():
        p.requires_grad_(True)

    with open(args.manifest, "r") as f:
        manifest = json.load(f)
    indices = list(range(min(args.qat_images, len(manifest) - 1000)))
    ds = ChunkImageDataset(manifest, indices, target_img_size=512)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)

    optimizer = torch.optim.AdamW(qat_enc.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = len(loader)
    warmup = max(20, total_steps // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))),
    )

    print(f"=== [{args.tag}] Running STE QAT Self-Distillation (mode={args.mode}, {len(indices)} images, {total_steps} steps) ===")
    init_mse, final_mse = None, 0.0
    pbar = tqdm(enumerate(loader), total=total_steps, desc=f"QAT-{args.mode}")
    for step_i, (_, img_t) in pbar:
        img_t = img_t.cuda(non_blocking=True)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            z_teach = fused_model.image_encoder(img_t).float()

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            z_stud = qat_enc(img_t).float()
        loss = F.mse_loss(z_stud, z_teach) / (z_teach.pow(2).mean().clamp(min=1e-6))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(qat_enc.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        lv = float(loss.item())
        if init_mse is None:
            init_mse = lv
        final_mse = 0.9 * final_mse + 0.1 * lv if step_i > 0 else lv
        if (step_i + 1) % 50 == 0:
            pbar.set_postfix(rel_mse=f"{final_mse:.5f}")

    qat_enc.eval()
    baked_model, packed_payload = bake_and_pack_qat_model(fused_model.cpu(), qat_enc.cpu(), mode=args.mode, group_size=32)
    packed_payload["n_fused_bn"] = n_fused
    packed_payload["qat_init_rel_mse"] = round(float(init_mse or 0.0), 6)
    packed_payload["qat_final_rel_mse"] = round(float(final_mse), 6)

    sp = Path(args.save_packed_ckpt)
    sp.parent.mkdir(parents=True, exist_ok=True)
    torch.save(packed_payload, sp)
    size_mb = round(sp.stat().st_size / (1024.0 * 1024.0), 2)
    print(
        f"[{args.tag}] Saved QAT `{args.mode}` checkpoint ({size_mb:.2f} MB, rel_mse {init_mse:.5f} -> {final_mse:.5f}) -> {sp}"
    )

    baked_model = baked_model.cuda().eval()
    wrapper.model = baked_model
    wrapper.predictor = EfficientViTSamPredictor(baked_model)

    eff = benchmark_speed_and_complexity(wrapper)
    eff["quant_mode"] = f"qat_{args.mode}"
    eff["checkpoint_size_MB"] = size_mb
    eff["fused_bn_layers"] = n_fused
    eff["qat_init_rel_mse"] = packed_payload["qat_init_rel_mse"]
    eff["qat_final_rel_mse"] = packed_payload["qat_final_rel_mse"]
    print("Efficiency:", eff)

    coco_ds = COCOZipValDataset(
        val_zip_path=data_dir / "datasets" / "val2017.zip",
        instances_json_path=data_dir / "datasets" / "annotations" / "instances_val2017.json",
        vitdet_json_path=data_dir / "datasets" / "coco_vitdet.json",
    )
    coco_box_ap = evaluate_coco_vitdet_boxes(
        wrapper, coco_ds, data_dir / "datasets" / "annotations" / "instances_val2017.json"
    )
    print("COCO ViTDet Box AP:", coco_box_ap)
    coco_pts = evaluate_coco_points_and_gtbox(wrapper, coco_ds, max_clicks=3, max_images=1000)
    print("COCO Interactive:", coco_pts)
    splits = index_hqseg_zip_splits(
        data_dir / "datasets" / "DIS5K.zip",
        data_dir / "datasets" / "thin_object_detection.zip",
        None,
    )
    hq_res = evaluate_hqseg_suite(wrapper, splits)
    print("HQSeg MacroAvg:", hq_res.get("HQSeg_MacroAvg"))

    report = {
        "tag": args.tag,
        "model_type": args.model_type,
        "checkpoint": str(sp),
        "quant_mode": f"qat_{args.mode}",
        "efficiency": eff,
        "coco_vitdet_box": coco_box_ap,
        "coco_interactive": coco_pts,
        "hqseg": hq_res,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"=== Saved QAT evaluation report to {out_p} ===")


if __name__ == "__main__":
    main()
