"""Apples-to-apples H100 speed/MACs benchmark including EfficientViT-SAM-B0, B1, Conv+BN-Fused L0, L0, L1, and SAM 3."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from models_wrapper import EfficientViTSamWrapper, SAM3TeacherWrapper, benchmark_speed_and_complexity
from tinyml_models import fuse_conv_bn_in_efficientvit, register_tiny_sam_models


def main() -> None:
    data = Path("/home/harshila/orcd/pool/tinyml_sam3")
    repos = Path("/home/harshila/tinyml_sam3/repos")
    register_tiny_sam_models(repos)
    from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor
    from efficientvit.sam_model_zoo import create_efficientvit_sam_model

    out_path = data / "results" / "h100_tinyml_speed_benchmark.json"
    results: dict[str, dict] = {}

    # 1. Tiny B0 & B1 (architecture speed depends only on shapes/ops, not trained weights)
    for mtype, key in [("efficientvit-sam-b0", "efficientvit_sam_b0"), ("efficientvit-sam-b1", "efficientvit_sam_b1")]:
        tmp_ckpt = data / "checkpoints" / f"_tmp_arch_{key}.pt"
        if not tmp_ckpt.exists():
            m = create_efficientvit_sam_model(mtype, pretrained=False)
            torch.save(m.state_dict(), tmp_ckpt)
        w = EfficientViTSamWrapper(mtype, tmp_ckpt, repos_dir=repos)
        results[key] = benchmark_speed_and_complexity(w)
        fused_m, n_bn = fuse_conv_bn_in_efficientvit(w.model)
        w.model = fused_m.cuda().eval()
        w.predictor = EfficientViTSamPredictor(w.model)
        f_eff = benchmark_speed_and_complexity(w)
        f_eff["fused_bn_layers"] = n_bn
        results[f"{key}_bn_fused"] = f_eff
        tmp_ckpt.unlink(missing_ok=True)
        print(key, results[key], "-> fused:", f_eff)

    # 2. L0 & Fused L0 & L1
    for mtype, ck, key in [
        ("efficientvit-sam-l0", data / "checkpoints" / "mask_kd_l0" / "mask_kd_best.pt", "efficientvit_sam_l0"),
        ("efficientvit-sam-l1", data / "checkpoints" / "mask_kd_l1" / "mask_kd_best.pt", "efficientvit_sam_l1"),
    ]:
        w = EfficientViTSamWrapper(mtype, ck, repos_dir=repos)
        results[key] = benchmark_speed_and_complexity(w)
        fused_m, n_bn = fuse_conv_bn_in_efficientvit(w.model)
        w.model = fused_m.cuda().eval()
        w.predictor = EfficientViTSamPredictor(w.model)
        f_eff = benchmark_speed_and_complexity(w)
        f_eff["fused_bn_layers"] = n_bn
        results[f"{key}_bn_fused"] = f_eff
        print(key, results[key], "-> fused:", f_eff)

    # 3. SAM 3 Teacher
    wt = SAM3TeacherWrapper(data / "checkpoints" / "sam3.pt", repos_dir=repos)
    results["sam3_teacher"] = benchmark_speed_and_complexity(wt)
    print("sam3_teacher", results["sam3_teacher"])

    payload = {"gpu_name": torch.cuda.get_device_name(0), "models": results}
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved H100 TinyML benchmark to {out_path}")


if __name__ == "__main__":
    main()
