"""End-to-end GPU smoke test verifying SAM 3 architecture + Feature KD + Mask KD + Evaluation before/after weights unlock."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import torch

from datasets_zip import COCOZipValDataset, HQSegZipDataset, index_hqseg_zip_splits
from metrics import InteractiveClicker, compute_boundary_iou, compute_iou
from models_wrapper import (
    EfficientViTSamWrapper,
    channel_layer_norm_2d,
    ensure_repo_paths,
    forward_student_prompts_unpadded,
    preprocess_for_efficientvit_sam,
)
from train_feature_kd import compute_feat_kd_loss
from train_mask_kd import compute_single_prompt_loss, set_bn_eval


def main() -> None:
    data_dir = Path("/home/harshila/orcd/pool/tinyml_sam3")
    repos_dir = Path("/home/harshila/tinyml_sam3/repos")
    ensure_repo_paths(repos_dir)

    from efficientvit.sam_model_zoo import create_efficientvit_sam_model
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    print("=== [Smoke Test 1/4] Verifying Zip Datasets (COCO val & HQSeg-44K) ===")
    coco_val = COCOZipValDataset(
        data_dir / "datasets" / "val2017.zip",
        data_dir / "datasets" / "annotations" / "instances_val2017.json",
        data_dir / "datasets" / "coco_vitdet.json",
        max_images=4,
    )
    assert len(coco_val) == 4, f"Expected 4 COCO images, got {len(coco_val)}"
    sample_coco = coco_val[0]
    print("COCO sample:", sample_coco["image"].shape, "dets:", len(sample_coco["dets"]), "anns:", len(sample_coco["anns"]))

    hq_splits = index_hqseg_zip_splits(
        data_dir / "datasets" / "DIS5K.zip",
        data_dir / "datasets" / "thin_object_detection.zip",
        data_dir / "datasets" / "cascade_psp.zip",
    )
    print("Indexed HQSeg splits:", {k: len(v) for k, v in hq_splits.items()})
    assert len(hq_splits.get("DIS-VD", [])) > 0, "DIS-VD split empty!"
    assert len(hq_splits.get("COIFT", [])) > 0, "COIFT split empty!"
    assert len(hq_splits.get("ThinObject5K-TE", [])) > 0, "ThinObject5K-TE split empty!"
    hq_ds = HQSegZipDataset(hq_splits["COIFT"], max_items=2)
    hq_item = hq_ds[0]
    print("COIFT sample:", hq_item["image"].shape, "bbox:", hq_item["bbox"])

    print("=== [Smoke Test 2/4] Verifying EfficientViT-SAM-L0 Inference & Metrics ===")
    evit_wrap = EfficientViTSamWrapper(
        "efficientvit-sam-l0",
        data_dir / "checkpoints" / "efficientvit_sam_l0.pt",
        repos_dir=repos_dir,
    )
    evit_wrap.set_image(hq_item["image"])
    pred_b, score_b = evit_wrap.predict_box(hq_item["bbox"], multimask_output=False)
    biou = compute_boundary_iou(pred_b, hq_item["gt_mask"])
    miou = compute_iou(pred_b, hq_item["gt_mask"])
    print(f"Pretrained EfficientViT-SAM-L0 on COIFT[0]: IoU={miou:.2f}, BIoU={biou:.2f}, score={score_b:.3f}")

    print("=== [Smoke Test 3/4] Instantiating Full SAM 3 Interactive Model on GPU (load_from_HF=False) ===")
    sam3_ckpt = data_dir / "checkpoints" / "sam3.pt"
    sam3_model = build_sam3_image_model(
        checkpoint_path=str(sam3_ckpt) if sam3_ckpt.exists() else None,
        load_from_HF=False,
        device="cuda",
        eval_mode=True,
        enable_segmentation=True,
        enable_inst_interactivity=True,
    )
    sam3_model.eval()
    proc = Sam3Processor(sam3_model, device="cuda")
    inst = sam3_model.inst_interactive_predictor

    pil_im = Image.fromarray(hq_item["image"])
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        st = proc.set_image_batch([pil_im])
        b_out = st["backbone_out"]["sam2_backbone_out"]
        _, v_feats, _, _ = inst.model._prepare_backbone_features(b_out)
        v_feats[-1] = v_feats[-1] + inst.model.no_mem_embed
        feats = [
            f.permute(1, 2, 0).view(1, -1, *fsz)
            for f, fsz in zip(v_feats[::-1], inst._bb_feat_sizes[::-1])
        ][::-1]
    z_t = feats[-1].float()
    print("SAM 3 interactive image_embed shape:", tuple(z_t.shape))
    assert tuple(z_t.shape) == (1, 256, 72, 72), f"Unexpected Z_T shape {z_t.shape}"

    inst._features = {"image_embed": z_t, "high_res_feats": [f.float() for f in feats[:-1]]}
    inst._is_image_set = True
    inst._is_batch = True
    inst._orig_hw = [(pil_im.height, pil_im.width)]

    mask_in, un_c, lbls, un_b = inst._prep_prompts(
        np.array([[200.0, 200.0]], dtype=np.float32),
        np.array([1], dtype=np.int32),
        None,
        None,
        True,
        img_idx=0,
    )
    with torch.inference_mode():
        _, iou_t, lowres_t = inst._predict(un_c, lbls, un_b, mask_in, multimask_output=True, return_logits=True, img_idx=0)
    print("SAM 3 lowres_t shape:", tuple(lowres_t.shape), "iou_t:", tuple(iou_t.shape))

    print("=== [Smoke Test 4/4] Verifying Differentiable Feature KD + Mask KD Backward Step ===")
    student = create_efficientvit_sam_model("efficientvit-sam-l0", pretrained=False).cuda()
    student.load_state_dict(torch.load(data_dir / "checkpoints" / "efficientvit_sam_l0.pt", map_location="cpu"))
    student.train()
    set_bn_eval(student.image_encoder)
    opt = torch.optim.AdamW(student.parameters(), lr=1e-5)

    prep = preprocess_for_efficientvit_sam(hq_item["image"], target_img_size=512)
    fh, fw = prep["feat_hw_64"]
    z_t_64 = torch.zeros((1, 256, 64, 64), device="cuda")
    z_t_64[:, :, :fh, :fw] = channel_layer_norm_2d(
        torch.nn.functional.interpolate(z_t, size=(fh, fw), mode="bilinear", align_corners=False)
    )

    opt.zero_grad()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z_s = student.image_encoder(prep["tensor"].unsqueeze(0).cuda())
        l_feat = compute_feat_kd_loss(z_s, z_t_64, torch.tensor([[fh, fw]]))
        m_s, u_s = forward_student_prompts_unpadded(
            student,
            z_s,
            prep["orig_hw"],
            prep["input_hw_1024"],
            point_coords=torch.tensor([[[200.0, 200.0]]], device="cuda"),
            point_labels=torch.tensor([[1]], device="cuda", dtype=torch.int32),
            multimask_output=True,
        )
        gt_256 = torch.ones((1, 256, 256), device="cuda")
        l_out, parts = compute_single_prompt_loss(
            m_s, u_s, lowres_t.squeeze(0).float(), iou_t.squeeze(0).float(), gt_256,
            tau=2.0, lambda_kd=2.0, lambda_iou=1.0
        )
        tot = l_feat + l_out
    tot.backward()
    opt.step()
    print(f"Backward step OK! L_feat={l_feat.item():.4f}, L_out={l_out.item():.4f}, parts={parts}")
    print("=== ALL SMOKE TESTS PASSED SUCCESSFULLY! ===")


if __name__ == "__main__":
    main()
