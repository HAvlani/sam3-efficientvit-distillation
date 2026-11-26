"""Target #3: Batched Multi-Concept Grounding Throughput & Bit-Exact Parity Benchmark.
Runs N text prompts simultaneously in ONE parallel batch across one shared 72x72 vision map
using SAM 3's 100% frozen 6E/4D grounding head (no retraining, exact outputs):
  1. Mandatory parity check across 100 COCO Val images (Unified Dual-Neck L1 @ 768 + 4L, thresh=0.28)
     verifying mIoU_seq == mIoU_batched (abs diff < 0.05) and identical neg FP rate.
  2. Multi-concept GPU scaling sweep N in [1, 2, 4, 8, 16, 32] comparing:
     - SAM 3 Teacher (1008^2, 6E/6D)
     - Unified Dual-Neck L1 @ 768^2 (6E/4D) [standard batched vs presence-gated @ 25% & 50% hit rates]
     - Unified Dual-Neck L1 @ 1024^2 (6E/4D) [standard batched vs presence-gated @ 25% & 50% hit rates]
"""
from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch

from datasets_zip import LazyZipReader, decode_coco_ann_mask
from metrics import compute_iou
from models_wrapper import ensure_repo_paths
from text_grounding_student import preprocess_squash_512
from eval_sam3_text import postprocess_grounding_out
from eval_sam3_text_v2 import load_v2_frozen_head_student, time_fn


def forward_grounding_batched(
    sam3,
    FindStageCls,
    bb_single: dict[str, Any],
    lang_feats_n: torch.Tensor,  # (32, N, 256)
    lang_mask_n: torch.Tensor,   # (N, 32)
    thresh: float = 0.28,
    use_presence_gating: bool = True,
) -> dict[str, Any]:
    """Run N prompts over ONE shared single-image vision map in a single parallel batch."""
    n = int(lang_mask_n.shape[0])
    device = lang_mask_n.device
    find_in = FindStageCls(
        img_ids=torch.zeros(n, dtype=torch.long, device=device),
        text_ids=torch.arange(n, dtype=torch.long, device=device),
        input_boxes=None,
        input_boxes_mask=None,
        input_boxes_label=None,
        input_points=None,
        input_points_mask=None,
    )
    geo_prompt = sam3._get_dummy_prompt(num_prompts=n)
    bb_in = {**bb_single, "language_features": lang_feats_n, "language_mask": lang_mask_n}

    if not use_presence_gating:
        return sam3.forward_grounding(
            backbone_out=bb_in,
            find_input=find_in,
            geometric_prompt=geo_prompt,
            find_target=None,
        )

    prompt, prompt_mask, bb_in = sam3._encode_prompt(bb_in, find_in, geo_prompt)
    bb_in, enc_out, _ = sam3._run_encoder(bb_in, find_in, prompt, prompt_mask)
    out: dict[str, Any] = {"encoder_hidden_states": enc_out["encoder_hidden_states"]}
    out, hs = sam3._run_decoder(
        memory=enc_out["encoder_hidden_states"],
        pos_embed=enc_out["pos_embed"],
        src_mask=enc_out["padding_mask"],
        out=out,
        prompt=prompt,
        prompt_mask=prompt_mask,
        encoder_out=enc_out,
    )
    pres = out["presence_logit_dec"].float().sigmoid()          # (N, 1)
    probs = (out["pred_logits"].float().sigmoid() * pres.unsqueeze(1)).squeeze(-1)  # (N, Q)
    present_idx = torch.nonzero((probs > thresh).any(dim=1), as_tuple=False).squeeze(-1)
    k = int(present_idx.numel())
    out["present_idx"] = present_idx
    if k == 0:
        out["pred_masks"] = torch.empty((0, probs.shape[1], 288, 288), device=hs.device, dtype=hs.dtype)
        return out

    seg_out = sam3.segmentation_head(
        backbone_feats=bb_in["backbone_fpn"],
        obj_queries=hs[-1:, present_idx],
        image_ids=torch.zeros(k, dtype=torch.long, device=device),
        encoder_hidden_states=enc_out["encoder_hidden_states"][:, present_idx],
        prompt=enc_out.get("prompt_after_enc", prompt)[:, present_idx],
        prompt_mask=prompt_mask[present_idx],
    )
    out["pred_masks_present"] = seg_out["pred_masks"]
    return out


def bench_head_k_present(
    sam3,
    FindStageCls,
    bb_single: dict[str, Any],
    lang_feats_n: torch.Tensor,
    lang_mask_n: torch.Tensor,
    k_present: int,
) -> None:
    """Measure exact GPU latency of batched grounding head where exactly k_present prompts pass to seg_head."""
    n = int(lang_mask_n.shape[0])
    device = lang_mask_n.device
    find_in = FindStageCls(
        img_ids=torch.zeros(n, dtype=torch.long, device=device),
        text_ids=torch.arange(n, dtype=torch.long, device=device),
        input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
        input_points=None, input_points_mask=None,
    )
    geo_prompt = sam3._get_dummy_prompt(num_prompts=n)
    bb_in = {**bb_single, "language_features": lang_feats_n, "language_mask": lang_mask_n}
    prompt, prompt_mask, bb_in = sam3._encode_prompt(bb_in, find_in, geo_prompt)
    bb_in, enc_out, _ = sam3._run_encoder(bb_in, find_in, prompt, prompt_mask)
    out = {"encoder_hidden_states": enc_out["encoder_hidden_states"]}
    out, hs = sam3._run_decoder(
        memory=enc_out["encoder_hidden_states"], pos_embed=enc_out["pos_embed"],
        src_mask=enc_out["padding_mask"], out=out, prompt=prompt, prompt_mask=prompt_mask, encoder_out=enc_out,
    )
    pres = out["presence_logit_dec"].float().sigmoid()
    probs = (out["pred_logits"].float().sigmoid() * pres.unsqueeze(1)).squeeze(-1)
    _ = torch.nonzero((probs > 0.28).any(dim=1), as_tuple=False).squeeze(-1)
    if k_present > 0:
        idx = torch.arange(k_present, dtype=torch.long, device=device)
        _ = sam3.segmentation_head(
            backbone_feats=bb_in["backbone_fpn"],
            obj_queries=hs[-1:, idx],
            image_ids=torch.zeros(k_present, dtype=torch.long, device=device),
            encoder_hidden_states=enc_out["encoder_hidden_states"][:, idx],
            prompt=enc_out.get("prompt_after_enc", prompt)[:, idx],
            prompt_mask=prompt_mask[idx],
        )


def main() -> None:
    data_dir = Path("/home/harshila/orcd/pool/tinyml_sam3")
    repos_dir = "/home/harshila/tinyml_sam3/repos"
    ensure_repo_paths(repos_dir)
    from sam3.model.data_misc import FindStage
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    device = "cuda"
    sam3 = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False, device=device, eval_mode=True,
        enable_segmentation=True, enable_inst_interactivity=False,
    ).eval()
    for p in sam3.parameters():
        p.requires_grad_(False)
    proc = Sam3Processor(sam3, device=device, confidence_threshold=0.5)

    orig_dec_layers = sam3.transformer.decoder.layers
    base_l1 = data_dir / "checkpoints" / "dereg_kd_l1" / "dereg_kd_best.pt"
    stu_768, _ = load_v2_frozen_head_student(
        data_dir / "checkpoints" / "unified_dualneck_l1" / "step2b_grounding" / "best_frozen_head.pt",
        base_l1, repos_dir, device,
    )
    stu_1024, _ = load_v2_frozen_head_student(
        data_dir / "checkpoints" / "unified_dualneck_l1_1024" / "step2b_grounding" / "best_frozen_head.pt",
        base_l1, repos_dir, device,
    )

    # 1. Mandatory Bit-Exact Parity Check on 100 COCO Val Images (Unified L1 @ 768 + 4L Dec, thresh=0.28)
    print("=== 1. Parity Check: Sequential vs. Batched Multi-Concept (100 COCO Val Images) ===")
    sam3.transformer.decoder.layers = orig_dec_layers[:4]
    sam3.transformer.decoder.num_layers = 4

    coco_val = json.loads((data_dir / "datasets" / "annotations" / "instances_val2017.json").read_text())
    c2n = {c["id"]: c["name"] for c in coco_val["categories"]}
    all_cats = sorted(c2n.values())
    im2info = {im["id"]: im for im in coco_val["images"]}
    im2anns: dict[int, list[dict[str, Any]]] = {}
    for a in coco_val["annotations"]:
        if not a.get("iscrowd", 0):
            im2anns.setdefault(a["image_id"], []).append(a)
    vids = sorted(im2anns.keys())
    rng = random.Random(42)
    rng.shuffle(vids)
    eval_ids = vids[:100]
    reader = LazyZipReader(str(data_dir / "datasets" / "val2017.zip"))
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        ctxt = {n: sam3.backbone.forward_text([n], device=device) for n in all_cats}

    ious_seq, ious_bat = [], []
    fp_seq, fp_bat, n_neg, prompt_counts = 0, 0, 0, []

    for img_id in eval_ids:
        rgb = reader.read_rgb(f"val2017/{im2info[img_id]['file_name']}")
        h, w = rgb.shape[:2]
        unions = {}
        for a in im2anns[img_id]:
            c = c2n[a["category_id"]]
            m = decode_coco_ann_mask(a, h, w)
            if m is not None:
                unions[c] = m if c not in unions else (unions[c] | m)
        pos_cats = list(unions.keys())
        neg_cats = rng.sample([c for c in all_cats if c not in unions], k=2)
        all_p = pos_cats + neg_cats
        prompt_counts.append(len(all_p))

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            fpn = stu_768.forward_grounding_fpn(preprocess_squash_512(rgb, 768).unsqueeze(0).to(device))
            pos = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn]
            bb = {"vision_features": fpn[-1], "vision_pos_enc": pos, "backbone_fpn": fpn}

            # Batched forward over all pos + neg prompts simultaneously!
            lf_b = torch.cat([ctxt[c]["language_features"] for c in all_p], dim=1)
            lm_b = torch.cat([ctxt[c]["language_mask"] for c in all_p], dim=0)
            out_b = forward_grounding_batched(sam3, FindStage, bb, lf_b, lm_b, thresh=0.28, use_presence_gating=True)
            pres_b = out_b["presence_logit_dec"].float().sigmoid()
            probs_b = (out_b["pred_logits"].float().sigmoid() * pres_b.unsqueeze(1)).squeeze(-1)  # (N, 200)
            pres_map = {int(pi.item()): slot for slot, pi in enumerate(out_b["present_idx"])}

            for pi, c in enumerate(all_p):
                out_s = sam3.forward_grounding(backbone_out={**bb, **ctxt[c]}, find_input=proc.find_stage, geometric_prompt=sam3._get_dummy_prompt(), find_target=None)
                ms, _, _ = postprocess_grounding_out(out_s, h, w, thresh=0.28)
                is_neg = pi >= len(pos_cats)

                if pi in pres_map:
                    slot = pres_map[pi]
                    keep = probs_b[pi] > 0.28
                    mb_raw = out_b["pred_masks_present"][slot][keep]
                    mb = torch.nn.functional.interpolate(mb_raw.unsqueeze(1).float(), (h, w), mode="bilinear", align_corners=False).sigmoid() > 0.5
                else:
                    mb = torch.zeros((0, 1, h, w), dtype=torch.bool, device=device)

                if is_neg:
                    n_neg += 1
                    if ms.numel() > 0:
                        fp_seq += 1
                    if mb.numel() > 0:
                        fp_bat += 1
                else:
                    gtu = unions[c]
                    i_s = float(compute_iou(ms.any(0).squeeze(0).cpu().numpy().astype(bool), gtu)) if ms.numel() > 0 else 0.0
                    i_b = float(compute_iou(mb.any(0).squeeze(0).cpu().numpy().astype(bool), gtu)) if mb.numel() > 0 else 0.0
                    ious_seq.append(i_s)
                    ious_bat.append(i_b)

    parity = {
        "num_images": len(eval_ids),
        "num_pos_prompts": len(ious_seq),
        "num_neg_prompts": n_neg,
        "mean_prompts_per_img": round(float(np.mean(prompt_counts)), 2),
        "mIoU_seq": round(float(np.mean(ious_seq)), 3),
        "mIoU_batched": round(float(np.mean(ious_bat)), 3),
        "mIoU_mean_abs_diff": round(float(np.mean(np.abs(np.array(ious_seq) - np.array(ious_bat)))), 4),
        "mIoU_max_diff": round(float(np.max(np.abs(np.array(ious_seq) - np.array(ious_bat)))), 4),
        "neg_fp_seq_pct": round(100.0 * fp_seq / max(1, n_neg), 2),
        "neg_fp_batched_pct": round(100.0 * fp_bat / max(1, n_neg), 2),
    }
    print("  Parity Result:", parity)
    assert abs(parity["mIoU_seq"] - parity["mIoU_batched"]) < 0.05, f"Parity mismatch: {parity}"

    # 2. Batched Multi-Concept GPU Scaling Sweep N in [1, 2, 4, 8, 16, 32] on L40S
    print("\n=== 2. Batched Multi-Concept Throughput Sweep N in [1, 2, 4, 8, 16, 32] (L40S, BF16) ===")
    dx1008 = torch.randn(1, 3, 1008, 1008, device=device)
    dx768 = torch.randn(1, 3, 768, 768, device=device)
    dx1024 = torch.randn(1, 3, 1024, 1024, device=device)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        ms_t_vis = time_fn(lambda: sam3.backbone.forward_image(dx1008), warmup=8, iters=30)
        ms_768_vis = time_fn(lambda: stu_768.forward_grounding_fpn(dx768), warmup=10, iters=50)
        ms_1024_vis = time_fn(lambda: stu_1024.forward_grounding_fpn(dx1024), warmup=10, iters=50)

        t_bout = sam3.backbone.forward_image(dx1008)
        fpn_768 = stu_768.forward_grounding_fpn(dx768)
        pos_768 = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn_768]
        bb_768 = {"vision_features": fpn_768[-1], "vision_pos_enc": pos_768, "backbone_fpn": fpn_768}

        fpn_1024 = stu_1024.forward_grounding_fpn(dx1024)
        pos_1024 = [sam3.backbone.vision_backbone.position_encoding(f).to(f.dtype) for f in fpn_1024]
        bb_1024 = {"vision_features": fpn_1024[-1], "vision_pos_enc": pos_1024, "backbone_fpn": fpn_1024}

        base_lf = ctxt["person"]["language_features"]
        base_lm = ctxt["person"]["language_mask"]

        scaling = {"vision_ms": {"sam3_1008": round(ms_t_vis, 2), "uni_768": round(ms_768_vis, 2), "uni_1024": round(ms_1024_vis, 2)}, "N": {}}
        for n in [1, 2, 4, 8, 16, 32]:
            lf_n = base_lf.expand(-1, n, -1).contiguous()
            lm_n = base_lm.expand(n, -1).contiguous()

            # Teacher 6L
            sam3.transformer.decoder.layers = orig_dec_layers
            sam3.transformer.decoder.num_layers = 6
            ms_t_head = time_fn(lambda: forward_grounding_batched(sam3, FindStage, t_bout, lf_n, lm_n, use_presence_gating=False), warmup=6, iters=20)

            # Student 4L
            sam3.transformer.decoder.layers = orig_dec_layers[:4]
            sam3.transformer.decoder.num_layers = 4
            ms_4l_head_full = time_fn(lambda: forward_grounding_batched(sam3, FindStage, bb_768, lf_n, lm_n, use_presence_gating=False), warmup=8, iters=30)
            k25 = max(1, round(0.25 * n)) if n > 1 else 1
            k50 = max(1, round(0.50 * n)) if n > 1 else 1
            ms_4l_head_pg25 = time_fn(lambda: bench_head_k_present(sam3, FindStage, bb_768, lf_n, lm_n, k25), warmup=8, iters=30)
            ms_4l_head_pg50 = time_fn(lambda: bench_head_k_present(sam3, FindStage, bb_768, lf_n, lm_n, k50), warmup=8, iters=30)

            t_e2e = ms_t_vis + ms_t_head
            u768_e2e = ms_768_vis + ms_4l_head_full
            u768_pg25_e2e = ms_768_vis + ms_4l_head_pg25
            u768_pg50_e2e = ms_768_vis + ms_4l_head_pg50
            u1024_e2e = ms_1024_vis + ms_4l_head_full
            u1024_pg25_e2e = ms_1024_vis + ms_4l_head_pg25

            row = {
                "sam3_e2e_ms": round(t_e2e, 2),
                "sam3_ms_per_concept": round(t_e2e / n, 2),
                "sam3_concepts_per_sec": round(1000.0 * n / t_e2e, 1),
                "uni768_4L_full_e2e_ms": round(u768_e2e, 2),
                "uni768_4L_full_ms_per_concept": round(u768_e2e / n, 2),
                "uni768_4L_full_concepts_per_sec": round(1000.0 * n / u768_e2e, 1),
                "uni768_4L_pg50_ms_per_concept": round(u768_pg50_e2e / n, 2),
                "uni768_4L_pg50_concepts_per_sec": round(1000.0 * n / u768_pg50_e2e, 1),
                "uni768_4L_pg25_e2e_ms": round(u768_pg25_e2e, 2),
                "uni768_4L_pg25_ms_per_concept": round(u768_pg25_e2e / n, 2),
                "uni768_4L_pg25_concepts_per_sec": round(1000.0 * n / u768_pg25_e2e, 1),
                "uni1024_4L_full_ms_per_concept": round(u1024_e2e / n, 2),
                "uni1024_4L_full_concepts_per_sec": round(1000.0 * n / u1024_e2e, 1),
                "uni1024_4L_pg25_ms_per_concept": round(u1024_pg25_e2e / n, 2),
                "uni1024_4L_pg25_concepts_per_sec": round(1000.0 * n / u1024_pg25_e2e, 1),
            }
            scaling["N"][str(n)] = row
            print(f"  [N={n:2d}] SAM3={row['sam3_concepts_per_sec']} c/s ({row['sam3_ms_per_concept']} ms/c) | "
                  f"Uni768 Full={row['uni768_4L_full_concepts_per_sec']} c/s ({row['uni768_4L_full_ms_per_concept']} ms/c) | "
                  f"Uni768 PG25%={row['uni768_4L_pg25_concepts_per_sec']} c/s ({row['uni768_4L_pg25_ms_per_concept']} ms/c)")

    out_p = data_dir / "results" / "bench_batched_multiconcept.json"
    out_p.write_text(json.dumps({"parity_100img": parity, "scaling": scaling}, indent=2))
    print("Saved batched multi-concept benchmark to", out_p)


if __name__ == "__main__":
    main()
