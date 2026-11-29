"""Benchmark Real On-Device Edge Latency & Memory Footprint on Apple Silicon (`MPS` & `CPU`)."""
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=str(ROOT_DIR / "checkpoints" / "unified_efficientvit_sam3_bf16.pt"))
    parser.add_argument("--repos_dir", type=str, default=str(ROOT_DIR / "repos"))
    parser.add_argument("--out_json", type=str, default=str(ROOT_DIR / "results" / "eval_apple_m3_edge.json"))
    args = parser.parse_args()

    rgb = np.random.randint(0, 255, size=(480, 640, 3), dtype=np.uint8)
    pt = np.array([[320.0, 240.0]], dtype=np.float32)
    lb = np.array([1], dtype=np.int32)
    box = np.array([140.0, 100.0, 420.0, 360.0], dtype=np.float32)

    proc_ps = psutil.Process()
    chip = get_chip_name()
    devices = ["mps", "cpu"] if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else ["cpu"]

    results = {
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
        pred = UnifiedSAM3Predictor.from_pretrained(args.ckpt, repos_dir=args.repos_dir, device=dev)

        w_iters = (5, 15) if dev == "mps" else (2, 5)
        med_vis_int, mean_vis_int = bench_fn(lambda: pred.set_image(rgb, compute_grounding=False), dev, *w_iters)
        med_vis_all, mean_vis_all = bench_fn(lambda: pred.set_image(rgb, compute_grounding=True), dev, *w_iters)

        pred.set_image(rgb, compute_grounding=True)
        med_1pt_dec, mean_1pt_dec = bench_fn(lambda: pred.predict_points(pt, lb, multimask_output=True), dev, *w_iters)
        med_box_dec, mean_box_dec = bench_fn(lambda: pred.predict_box(box, multimask_output=True), dev, *w_iters)
        med_txt_dec, mean_txt_dec = bench_fn(
            lambda: (pred._text_cache.clear(), pred.predict_text(["person"], threshold=0.50)), dev, *w_iters
        )
        med_ex_dec, mean_ex_dec = bench_fn(lambda: pred.predict_exemplar(box, threshold=0.50), dev, *w_iters)
        med_cfa_dec, mean_cfa_dec = bench_fn(lambda: pred.predict_click_find_all(pt, lb, threshold=0.40), dev, *w_iters)

        rss_after = proc_ps.memory_info().rss / (1024.0 ** 2)
        mps_alloc_mb = round(torch.mps.current_allocated_memory() / (1024.0 ** 2), 1) if dev == "mps" else None
        mps_driver_mb = round(torch.mps.driver_allocated_memory() / (1024.0 ** 2), 1) if dev == "mps" else None

        results["devices"][dev] = {
            "rss_delta_MB": round(max(0.0, rss_after - rss_before), 1),
            "mps_allocated_MB": mps_alloc_mb,
            "mps_driver_MB": mps_driver_mb,
            "vision_interactive_only_ms": {"median": med_vis_int, "mean": mean_vis_int},
            "vision_shared_all_modes_ms": {"median": med_vis_all, "mean": mean_vis_all},
            "prompt_1click_decoder_ms": {"median": med_1pt_dec, "mean": mean_1pt_dec},
            "prompt_1box_decoder_ms": {"median": med_box_dec, "mean": mean_box_dec},
            "prompt_text_proposer_decoder_ms": {"median": med_txt_dec, "mean": mean_txt_dec},
            "prompt_exemplar_proposer_decoder_ms": {"median": med_ex_dec, "mean": mean_ex_dec},
            "prompt_1click_find_all_ms": {"median": med_cfa_dec, "mean": mean_cfa_dec},
            "e2e_interactive_1click_ms": round(med_vis_int + med_1pt_dec, 2),
            "e2e_open_vocab_text_ms": round(med_vis_all + med_txt_dec, 2),
            "e2e_exemplar_1box_ms": round(med_vis_all + med_ex_dec, 2),
            "e2e_1click_find_all_ms": round(med_vis_all + med_cfa_dec, 2),
        }
        print(f"[{chip} - {dev}]", json.dumps(results["devices"][dev], indent=2))
        del pred

    Path(args.out_json).write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved Apple Silicon edge benchmark to {args.out_json}")


if __name__ == "__main__":
    main()
