"""Dedicated NVIDIA H100 FP16/BF16 Latency, Throughput, Parameter & GMACs Benchmark."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from models_wrapper import (
    EfficientViTSamWrapper,
    benchmark_speed_and_complexity,
    ensure_repo_paths,
)


def main() -> None:
    data_dir = Path("/home/harshila/orcd/pool/tinyml_sam3")
    repos_dir = Path("/home/harshila/tinyml_sam3/repos")
    ensure_repo_paths(repos_dir)
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Benchmarking Speed & Complexity on {gpu_name} ===")

    results = {"gpu_name": gpu_name, "models": {}}

    for tag, mname, ckpt_name in [
        ("efficientvit_sam_l0", "efficientvit-sam-l0", "efficientvit_sam_l0.pt"),
        ("efficientvit_sam_l1", "efficientvit-sam-l1", "efficientvit_sam_l1.pt"),
    ]:
        wrap = EfficientViTSamWrapper(mname, data_dir / "checkpoints" / ckpt_name, repos_dir=repos_dir)
        # Benchmark both batch=1 latency and batch=16 throughput (matching EfficientViT-SAM paper protocol)
        stats_b16 = benchmark_speed_and_complexity(wrap, warmup_iters=20, bench_iters=100, batch_size_throughput=16)
        results["models"][tag] = stats_b16
        print(tag, stats_b16)
        del wrap
        torch.cuda.empty_cache()

    # Also benchmark SAM 3 interactive architecture latency & throughput on the exact same GPU
    sam3_ckpt = data_dir / "checkpoints" / "sam3.pt"
    sam3_m = build_sam3_image_model(
        checkpoint_path=str(sam3_ckpt) if sam3_ckpt.exists() else None,
        load_from_HF=False,
        device="cuda",
        eval_mode=True,
        enable_segmentation=True,
        enable_inst_interactivity=True,
    )
    sam3_m.eval()
    proc = Sam3Processor(sam3_m, device="cuda")
    inst = sam3_m.inst_interactive_predictor
    inst._transforms.max_hole_area = 0.0
    inst._transforms.max_sprinkle_area = 0.0

    dummy_rgb = np.random.randint(0, 255, size=(512, 512, 3), dtype=np.uint8)
    pil_im = Image.fromarray(dummy_rgb)
    dummy_box = np.array([64.0, 64.0, 448.0, 448.0], dtype=np.float32)

    def _sam3_step():
        st = proc.set_image(pil_im)
        b_out = st["backbone_out"]["sam2_backbone_out"]
        _, v_feats, _, _ = inst.model._prepare_backbone_features(b_out)
        v_feats[-1] = v_feats[-1] + inst.model.no_mem_embed
        feats = [
            f.permute(1, 2, 0).view(1, -1, *fsz)
            for f, fsz in zip(v_feats[::-1], inst._bb_feat_sizes[::-1])
        ][::-1]
        inst._features = {"image_embed": feats[-1].float(), "high_res_feats": [f.float() for f in feats[:-1]]}
        inst._is_image_set = True
        inst._is_batch = False
        inst._orig_hw = [(512, 512)]
        inst.predict(box=dummy_box, multimask_output=True)

    torch.cuda.synchronize()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(8):
            _sam3_step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_it = 30
        for _ in range(n_it):
            _sam3_step()
        torch.cuda.synchronize()
        sam3_ms = 1000.0 * (time.perf_counter() - t0) / n_it

        pil_b8 = [pil_im for _ in range(8)]
        for _ in range(3):
            proc.set_image_batch(pil_b8)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_b = 8
        for _ in range(n_b):
            proc.set_image_batch(pil_b8)
        torch.cuda.synchronize()
        sam3_tp = float(n_b * 8) / (time.perf_counter() - t0)

    total_p = sum(p.numel() for p in sam3_m.parameters()) / 1e6
    vis_p = sum(p.numel() for p in sam3_m.backbone.vision_backbone.parameters()) / 1e6
    results["models"]["sam3_teacher"] = {
        "gpu_name": gpu_name,
        "total_params_M": round(total_p, 2),
        "image_encoder_params_M": round(vis_p, 2),
        "image_encoder_GMACs": None,
        "end_to_end_latency_ms": round(sam3_ms, 2),
        "encoder_throughput_img_per_s": round(sam3_tp, 1),
    }
    print("sam3_teacher", results["models"]["sam3_teacher"])

    out_p = data_dir / "results" / "h100_speed_benchmark.json"
    os.makedirs(out_p.parent, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(f"Saved H100 speed benchmark to {out_p}")


if __name__ == "__main__":
    main()
