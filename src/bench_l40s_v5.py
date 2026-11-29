"""Fast (~90s) apples-to-apples NVIDIA L40S latency & throughput benchmark for `unified_v5_final.pt`
at both `768^2` and `1024^2`, recording `speed_l40s_768` and `speed_l40s_1024` (including `ScaleAdapterBlock`,
`unified_decoder_head_4L_n1_ms`, and `synergistic_head_4L_n1_ms`) plus `l40s_speed` from `eval_v4_ref_supp.json`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from eval_unified_all import bench_head_k_present, time_fn
from models_wrapper import ensure_repo_paths
from train_text_encoder import UNSEEN_EVAL_PHRASES, teacher_forward_tokens
from unified_student import (
    DEFAULT_DATA_DIR,
    DEFAULT_REPOS_DIR,
    build_unified_student_from_ckpt,
    preprocess_image,
    reset_leaked_cuda_autocast,
)


def bench_for_size(student, sam3, proc, FindStage, lf32, lm32, txt_person, img_size: int, device: str = "cuda") -> dict:
    dummy_rgb = np.random.randint(0, 255, size=(640, 480, 3), dtype=np.uint8)
    dx = preprocess_image(dummy_rgb, img_size).unsqueeze(0).to(device)
    bx_t = torch.tensor([[100.0, 100.0, 300.0, 300.0]], device=device)
    m_dummy = torch.zeros((1, 1, 288, 288), device=device, dtype=torch.bfloat16)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        ms_vis_both_n1 = time_fn(lambda: student.encode_image(dx))
        ms_vis_grd_n1 = time_fn(lambda: student.forward_grounding_fpn(dx))
        ms_vis_int_n1 = time_fn(lambda: student.forward_interactive_embed(dx))
        t_b8_both = time_fn(lambda: student.encode_image(dx.repeat(8, 1, 1, 1)), warmup=8, iters=30)
        t_b8_grd = time_fn(lambda: student.forward_grounding_fpn(dx.repeat(8, 1, 1, 1)), warmup=8, iters=30)
        fpn0 = student.forward_grounding_fpn(dx)
        int0 = student.forward_interactive_embed(dx)
        pos0 = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn0]
        bb0 = {"vision_features": fpn0[-1], "vision_pos_enc": pos0, "backbone_fpn": fpn0}
        ms_sam3_dec = time_fn(lambda: student.forward_prompts_squash(int0, (640, 480), boxes=bx_t, multimask_output=True, out_mask_size=None))
        ms_sam3_dec_syn = time_fn(lambda: student.forward_prompts_squash(int0, (640, 480), boxes=bx_t, mask_inputs=m_dummy, multimask_output=False, out_mask_size=None))
        ms_head_n1 = time_fn(lambda: sam3.forward_grounding(backbone_out={**bb0, **txt_person}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None))
        ms_head_no_seg_n1 = time_fn(lambda: bench_head_k_present(sam3, FindStage, bb0, lf32[:, :1], lm32[:1], k_present=0))
        ms_head_n32_25 = time_fn(lambda: bench_head_k_present(sam3, FindStage, bb0, lf32, lm32, k_present=8), warmup=8, iters=30)
    return {
        "gpu_name": torch.cuda.get_device_name(0),
        "single_pass_both_ms": round(ms_vis_both_n1, 2),
        "single_pass_both_b8_img_s": round(8000.0 / t_b8_both, 1),
        "grounding_vision_ms": round(ms_vis_grd_n1, 2),
        "grounding_vision_b8_img_s": round(8000.0 / t_b8_grd, 1),
        "interactive_vision_ms": round(ms_vis_int_n1, 2),
        "sam3_int_decoder_ms": round(ms_sam3_dec, 2),
        "sam3_int_synergistic_decoder_ms": round(ms_sam3_dec_syn, 2),
        "grounding_head_4L_n1_ms": round(ms_head_n1, 2),
        "unified_decoder_head_4L_n1_ms": round(ms_head_no_seg_n1 + ms_sam3_dec, 2),
        "synergistic_head_4L_n1_ms": round(ms_head_n1 + ms_sam3_dec_syn, 2),
        "grounding_head_4L_n32_25hit_ms": round(ms_head_n32_25, 2),
        "batched_concepts_per_sec_32_25hit": round(32000.0 / ms_head_n32_25, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=DEFAULT_REPOS_DIR)
    parser.add_argument("--unified_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/unified_v4/unified_v5_final.pt"))
    parser.add_argument("--ref_supp_json", type=str, default=os.path.join(DEFAULT_DATA_DIR, "results/eval_v4_ref_supp.json"))
    parser.add_argument("--out_json", type=str, default=os.path.join(DEFAULT_DATA_DIR, "results/eval_l40s_speed_v5.json"))
    args = parser.parse_args()

    ensure_repo_paths(args.repos_dir)
    from sam3.model.data_misc import FindStage
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    device = "cuda"
    gpu_name = torch.cuda.get_device_name(0)
    assert "L40S" in gpu_name, f"Expected NVIDIA L40S for canonical speed benchmark, got {gpu_name}"
    data_dir = Path(args.data_dir)
    base_l1 = data_dir / "checkpoints" / "efficientvit_sam_l1.pt"
    student, _ = build_unified_student_from_ckpt(args.unified_ckpt, str(base_l1), args.repos_dir, "efficientvit-sam-l1", device)
    sam3 = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False, device=device, eval_mode=True,
        enable_segmentation=True, enable_inst_interactivity=False,
    ).eval()
    reset_leaked_cuda_autocast()
    sam3.transformer.decoder.layers = sam3.transformer.decoder.layers[:4]
    sam3.transformer.decoder.num_layers = 4
    proc = Sam3Processor(sam3, device=device, confidence_threshold=0.5)
    t_lb = sam3.backbone.language_backbone
    tok = t_lb.tokenizer

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        fp, mp = teacher_forward_tokens(t_lb, tok(["person"], context_length=32).to(device))
        txt_person = {"language_features": fp, "language_mask": mp}
        lfs, lms = [], []
        for i in range(32):
            f_i, m_i = teacher_forward_tokens(t_lb, tok([UNSEEN_EVAL_PHRASES[i % 20]], context_length=32).to(device))
            lfs.append(f_i)
            lms.append(m_i)
        lf32 = torch.cat(lfs, dim=1)
        lm32 = torch.cat(lms, dim=0)

    spd768 = bench_for_size(student, sam3, proc, FindStage, lf32, lm32, txt_person, 768, device)
    spd1024 = bench_for_size(student, sam3, proc, FindStage, lf32, lm32, txt_person, 1024, device)
    supp_spd = json.loads(Path(args.ref_supp_json).read_text())["l40s_speed"] if Path(args.ref_supp_json).exists() else {}

    out = {"gpu_name": gpu_name, "speed_l40s_768": spd768, "speed_l40s_1024": spd1024, "l40s_speed_supp": supp_spd}
    Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n")
    print("Saved L40S speed v5 benchmark to", args.out_json)
    print(json.dumps({"768": spd768, "1024": spd1024}, indent=2))


if __name__ == "__main__":
    main()
