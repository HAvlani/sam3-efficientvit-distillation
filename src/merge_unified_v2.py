"""Disjoint Merge of Parallel Unified v2 Stage-2B (Grounding) + Stage-2A (Interactive):
Asserts bit-exact equality on shared frozen keys (`backbone.*` and `shared_neck.lat_s{2,3,4}.*`)
across `step1_ready.pt`, `step2b_grounding_best.pt`, and `step2a_best.pt`, partitions 100% of
`UnifiedStudentModel.state_dict()` keys into disjoint subsets, merges them, verifies strict=True
loading, and saves `/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_v2/unified_v2_final.pt`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from unified_student import UnifiedSharedFPNNeck, UnifiedStudentModel, build_unified_student_from_ckpt

SHARED_FROZEN_PREFIXES = (
    "backbone.",
    "shared_neck.lat_s2.",
    "shared_neck.lat_s3.",
    "shared_neck.lat_s4.",
)
GROUNDING_CAL_PREFIXES = (
    "shared_neck.fuse_p2.",
    "shared_neck.norm_p2.",
    "shared_neck.out_p2.",
    "shared_neck.lat_s1.",
    "shared_neck.top_p1.",
    "shared_neck.norm_p1.",
    "shared_neck.out_p1.",
    "shared_neck.lat_s0.",
    "shared_neck.top_p0.",
    "shared_neck.norm_p0.",
    "shared_neck.out_p0.",
)
INTERACTIVE_PREFIXES = (
    "shared_neck.int_in.",
    "shared_neck.int_lat_s1.",
    "shared_neck.int_lat_s2.",
    "shared_neck.int_hr_gate.",
    "shared_neck.int_blocks.",
    "shared_neck.int_out.",
    "int_norm.",
    "prompt_encoder.",
    "mask_decoder.",
)


def check_key_partition(state_keys: set[str]) -> tuple[set[str], set[str], set[str]]:
    shared_keys = {k for k in state_keys if k.startswith(SHARED_FROZEN_PREFIXES)}
    grd_keys = {k for k in state_keys if k.startswith(GROUNDING_CAL_PREFIXES)}
    int_keys = {k for k in state_keys if k.startswith(INTERACTIVE_PREFIXES)}
    assert not (shared_keys & grd_keys), f"Overlap shared/grd: {shared_keys & grd_keys}"
    assert not (shared_keys & int_keys), f"Overlap shared/int: {shared_keys & int_keys}"
    assert not (grd_keys & int_keys), f"Overlap grd/int: {grd_keys & int_keys}"
    union = shared_keys | grd_keys | int_keys
    assert union == state_keys, f"Missing keys={state_keys - union}, extra={union - state_keys}"
    return shared_keys, grd_keys, int_keys


def merge_checkpoints(
    step1_sd: dict[str, torch.Tensor],
    step2b_sd: dict[str, torch.Tensor],
    step2a_sd: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    all_keys = set(step2a_sd.keys())
    shared_keys, grd_keys, int_keys = check_key_partition(all_keys)
    assert set(step2b_sd.keys()) == all_keys, f"step2b key mismatch vs step2a: {set(step2b_sd.keys()) ^ all_keys}"

    for k in sorted(shared_keys):
        assert torch.equal(step1_sd[k], step2b_sd[k]), f"step2b mutated shared frozen tensor: {k}"
        assert torch.equal(step1_sd[k], step2a_sd[k]), f"step2a mutated shared frozen tensor: {k}"

    merged: dict[str, torch.Tensor] = {}
    for k in sorted(shared_keys):
        merged[k] = step1_sd[k].clone()
    for k in sorted(grd_keys):
        merged[k] = step2b_sd[k].clone()
    for k in sorted(int_keys):
        merged[k] = step2a_sd[k].clone()

    assert all(torch.equal(merged[k], step2b_sd[k]) for k in (shared_keys | grd_keys)), "Grounding mismatch in merged!"
    assert all(torch.equal(merged[k], step2a_sd[k]) for k in (shared_keys | int_keys)), "Interactive mismatch in merged!"
    return merged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step1_ckpt", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_v2/step1_ready.pt")
    parser.add_argument("--step2b_ckpt", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_v2/step2b_grounding_best.pt")
    parser.add_argument("--step2a_ckpt", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_v2/step2a_best.pt")
    parser.add_argument("--init_evit_ckpt", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/dereg_kd_l1/dereg_kd_best.pt")
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--out_ckpt", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints/unified_v2/unified_v2_final.pt")
    args = parser.parse_args()

    ck1 = torch.load(args.step1_ckpt, map_location="cpu", weights_only=False)
    ck2b = torch.load(args.step2b_ckpt, map_location="cpu", weights_only=False)
    ck2a = torch.load(args.step2a_ckpt, map_location="cpu", weights_only=False)

    merged_sd = merge_checkpoints(ck1["unified_state_dict"], ck2b["unified_state_dict"], ck2a["unified_state_dict"])

    out_path = Path(args.out_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "evit_model": "efficientvit-sam-l1",
        "img_size": int(ck2a.get("img_size", 768)),
        "mutated_frozen_tensors": 0,
        "step2b_val": ck2b.get("val", {}),
        "step2a_step": ck2a.get("step", -1),
        "step2a_val": ck2a.get("val", {}),
        "unified_state_dict": merged_sd,
    }
    torch.save(payload, out_path)

    # Verify strict=True loading on merged checkpoint
    student, _ = build_unified_student_from_ckpt(str(out_path), args.init_evit_ckpt, args.repos_dir, "efficientvit-sam-l1", "cpu")
    missing, unexpected = student.load_state_dict(merged_sd, strict=True)
    assert len(missing) == 0 and len(unexpected) == 0
    print(f"[Merge Verified] Saved {out_path} | strict=True OK | mutated_frozen_tensors=0 | step2b={payload['step2b_val']} | step2a={payload['step2a_val']}")


if __name__ == "__main__":
    main()
