"""Benchmark On-Device Edge Latency & Memory Footprint on Apple Silicon (`MPS` & `CPU`).
Auto-detects `EfficientViTSAM3Predictor` (`896²` native letterbox) vs legacy `UnifiedSAM3Predictor` (`768²`) from `--ckpt`.
"""
from __future__ import annotations

import argparse
import gc
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from predictor import UnifiedSAM3Predictor  # noqa: E402
from v2_model import EfficientViTSAM3Predictor  # noqa: E402


def sync_dev(dev: str) -> None:
    if dev == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()
    elif dev.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def bench_fn(fn, dev: str, warmup: int = 4, iters: int = 12) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    sync_dev(dev)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        sync_dev(dev)
        times.append(1000.0 * (time.perf_counter() - t0))
    return round(float(np.median(times)), 2), round(float(np.mean(times)), 2)


def get_chip_name() -> str:
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or platform.machine()


def main() -> None:
    default_ckpt = ROOT_DIR / "checkpoints" / "efficientvit_sam3.pt"
    if not default_ckpt.exists():
        default_ckpt = ROOT_DIR / "checkpoints" / "v2" / "v2_unified_896_bf16.pt"
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=str(default_ckpt))
    parser.add_argument("--repos_dir", type=str, default=str(ROOT_DIR / "repos"))
    parser.add_argument("--out_json", type=str, default=str(ROOT_DIR / "results" / "eval_edge_apple_silicon.json"))
    args = parser.parse_args()

    ck_meta = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    is_native_896 = int(ck_meta.get("img_size", 768)) == 896
    del ck_meta

    rgb = np.random.randint(0, 255, size=(480, 640, 3), dtype=np.uint8)
    pt = np.array([[320.0, 240.0]], dtype=np.float32)
    lb = np.array([1], dtype=np.int64)
    pts_3 = np.array([[320.0, 240.0], [340.0, 250.0], [280.0, 210.0]], dtype=np.float32)
    lbs_3 = np.array([1, 1, 0], dtype=np.int64)
    box = np.array([140.0, 100.0, 420.0, 360.0], dtype=np.float32)

    proc_ps = psutil.Process()
    chip = get_chip_name()
    devices = ["mps", "cpu"] if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else ["cpu"]

    results = {
        "model": "EfficientViTSAM3Predictor (896^2 letterbox)" if is_native_896 else "UnifiedSAM3Predictor (768^2)",
        "ckpt": str(args.ckpt),
        "chip": chip,
        "ram_total_GB": round(psutil.virtual_memory().total / (1024.0 ** 3), 1),
        "pytorch_version": torch.__version__,
        "checkpoint_MB": round(Path(args.ckpt).stat().st_size / (1024.0 ** 2), 2),
        "devices": {},
    }

    for dev in devices:
        gc.collect()
        if dev == "mps":
            torch.mps.empty_cache()
        rss_before = proc_ps.memory_info().rss / (1024.0 ** 2)
        w_iters = (4, 12) if dev == "mps" else (2, 4)

        if is_native_896:
            pred = EfficientViTSAM3Predictor.from_pretrained(args.ckpt, repos_dir=args.repos_dir, device=dev)
            med_vis, mean_vis = bench_fn(lambda: pred.set_image(rgb), dev, *w_iters)
            pred.set_image(rgb)
            m1, _, low1 = pred.predict_points(pt, lb, multimask_output=True)
            assert m1.shape == (480, 640)
            med_1pt, mean_1pt = bench_fn(lambda: pred.predict_points(pt, lb, multimask_output=True), dev, *w_iters)
            med_3pt, mean_3pt = bench_fn(lambda: pred.predict_points(pts_3, lbs_3, mask_input=low1, multimask_output=False), dev, *w_iters)
            med_box, mean_box = bench_fn(lambda: pred.predict_box(box), dev, *w_iters)
            med_txt_cold, mean_txt_cold = bench_fn(lambda: (pred.clear_text_cache(), pred.predict_text(["person"], threshold=0.35)), dev, *w_iters)
            med_txt_warm, mean_txt_warm = bench_fn(lambda: pred.predict_text(["person"], threshold=0.35), dev, *w_iters)
            med_ex, mean_ex = bench_fn(lambda: pred.predict_exemplar(box, threshold=0.35), dev, *w_iters)
            med_cfa, mean_cfa = bench_fn(lambda: pred.predict_click_find_all((320.0, 240.0), threshold=0.35), dev, *w_iters)
            rss_after = proc_ps.memory_info().rss / (1024.0 ** 2)
            results["devices"][dev] = {
                "rss_delta_MB": round(max(0.0, rss_after - rss_before), 1),
                "mps_allocated_MB": round(torch.mps.current_allocated_memory() / (1024.0 ** 2), 1) if dev == "mps" else None,
                "mps_driver_MB": round(torch.mps.driver_allocated_memory() / (1024.0 ** 2), 1) if dev == "mps" else None,
                "encode_vision_ms": {"median": med_vis, "mean": mean_vis},
                "prompt_1click_decoder_ms": {"median": med_1pt, "mean": mean_1pt},
                "prompt_refinement_click_ms": {"median": med_3pt, "mean": mean_3pt},
                "prompt_1box_decoder_ms": {"median": med_box, "mean": mean_box},
                "prompt_text_cold_ms": {"median": med_txt_cold, "mean": mean_txt_cold},
                "prompt_text_cached_ms": {"median": med_txt_warm, "mean": mean_txt_warm},
                "prompt_exemplar_cached_ms": {"median": med_ex, "mean": mean_ex},
                "prompt_1click_find_all_ms": {"median": med_cfa, "mean": mean_cfa},
                "e2e_interactive_1click_ms": round(med_vis + med_1pt, 2),
                "e2e_open_vocab_text_cold_ms": round(med_vis + med_txt_cold, 2),
                "e2e_open_vocab_text_cached_ms": round(med_vis + med_txt_warm, 2),
                "e2e_exemplar_1box_ms": round(med_vis + med_ex, 2),
                "e2e_1click_find_all_ms": round(med_vis + med_cfa, 2),
            }
        else:
            pred = UnifiedSAM3Predictor.from_pretrained(args.ckpt, repos_dir=args.repos_dir, device=dev)
            med_vis_int, mean_vis_int = bench_fn(lambda: pred.set_image(rgb, compute_grounding=False), dev, *w_iters)
            med_vis_all, mean_vis_all = bench_fn(lambda: pred.set_image(rgb, compute_grounding=True), dev, *w_iters)
            pred.set_image(rgb, compute_grounding=True)
            med_1pt, mean_1pt = bench_fn(lambda: pred.predict_points(pt, lb.astype(np.int32), multimask_output=True), dev, *w_iters)
            med_box, mean_box = bench_fn(lambda: pred.predict_box(box, multimask_output=True), dev, *w_iters)
            med_txt, mean_txt = bench_fn(lambda: (pred._text_cache.clear(), pred.predict_text(["person"], threshold=0.50)), dev, *w_iters)
            med_ex, mean_ex = bench_fn(lambda: pred.predict_exemplar(box, threshold=0.50), dev, *w_iters)
            med_cfa, mean_cfa = bench_fn(lambda: pred.predict_click_find_all(pt, lb.astype(np.int32), threshold=0.40), dev, *w_iters)
            rss_after = proc_ps.memory_info().rss / (1024.0 ** 2)
            results["devices"][dev] = {
                "rss_delta_MB": round(max(0.0, rss_after - rss_before), 1),
                "mps_allocated_MB": round(torch.mps.current_allocated_memory() / (1024.0 ** 2), 1) if dev == "mps" else None,
                "mps_driver_MB": round(torch.mps.driver_allocated_memory() / (1024.0 ** 2), 1) if dev == "mps" else None,
                "vision_interactive_only_ms": {"median": med_vis_int, "mean": mean_vis_int},
                "vision_shared_all_modes_ms": {"median": med_vis_all, "mean": mean_vis_all},
                "prompt_1click_decoder_ms": {"median": med_1pt, "mean": mean_1pt},
                "prompt_1box_decoder_ms": {"median": med_box, "mean": mean_box},
                "prompt_text_proposer_decoder_ms": {"median": med_txt, "mean": mean_txt},
                "prompt_exemplar_proposer_decoder_ms": {"median": med_ex, "mean": mean_ex},
                "prompt_1click_find_all_ms": {"median": med_cfa, "mean": mean_cfa},
                "e2e_interactive_1click_ms": round(med_vis_int + med_1pt, 2),
                "e2e_open_vocab_text_ms": round(med_vis_all + med_txt, 2),
                "e2e_exemplar_1box_ms": round(med_vis_all + med_ex, 2),
                "e2e_1click_find_all_ms": round(med_vis_all + med_cfa, 2),
            }
        print(f"[{chip} - {dev}]", json.dumps(results["devices"][dev], indent=2), flush=True)
        del pred

    Path(args.out_json).write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved Apple Silicon edge benchmark to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
