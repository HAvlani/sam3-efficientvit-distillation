"""Stage 2 (v2): Fast Batched (`batch_size=4`) Native-Grid (`896²` Letterbox) Vision Pyramid KD.
Keeps SAM 3's pretrained `6E/6D` DETR and `geometry_encoder` frozen on the `56×56` native grid
(2.7x fewer attention FLOPs than `72×72` with zero DETR retraining collapse), and aligns
`EfficientViT-L1` + `NativeSharedFPNNeck` (`fpn2`, `emb2`, `hr1`, `hr0`) to SAM 3's exact
letterboxed feature pyramid using LayerNorm MSE + spatial gradient loss.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from datasets_zip import LazyZipReader
from models_wrapper import ensure_repo_paths
from train_text_encoder import build_lr_lambda
from unified_student import DEFAULT_DATA_DIR, DEFAULT_REPOS_DIR, reset_leaked_cuda_autocast
from v2_model import UnifiedV2Model, letterbox_rgb, preprocess_letterbox


def feature_kd_loss(
    s_map: torch.Tensor,
    t_map: torch.Tensor,
    valid_hw: list[tuple[int, int]] | None = None,
    pad_weight: float = 0.2,
) -> torch.Tensor:
    """LayerNorm MSE + raw MSE (pins magnitude/offset) + spatial gradient loss, downweighting letterbox padding."""
    b, c_dim, h, w = s_map.shape
    s_f = s_map.float()
    t_res = F.interpolate(t_map.float(), size=(h, w), mode="bilinear", align_corners=False)

    if valid_hw is not None:
        w_mask = torch.full((b, h, w, 1), pad_weight, device=s_map.device, dtype=torch.float32)
        for bi, (vh, vw) in enumerate(valid_hw):
            w_mask[bi, :vh, :vw, :] = 1.0
    else:
        w_mask = torch.ones((b, h, w, 1), device=s_map.device, dtype=torch.float32)
    w_sum = w_mask.sum() * c_dim + 1e-6

    s_bhwc = s_f.permute(0, 2, 3, 1)
    t_bhwc = t_res.permute(0, 2, 3, 1)
    s_ln = F.layer_norm(s_bhwc, (c_dim,))
    t_ln = F.layer_norm(t_bhwc, (c_dim,))

    ln_mse = (((s_ln - t_ln) ** 2) * w_mask).sum() / w_sum
    raw_mse = (((s_bhwc - t_bhwc) ** 2) * w_mask).sum() / w_sum
    gx_s, gy_s = s_ln[:, :, 1:, :] - s_ln[:, :, :-1, :], s_ln[:, 1:, :, :] - s_ln[:, :-1, :, :]
    gx_t, gy_t = t_ln[:, :, 1:, :] - t_ln[:, :, :-1, :], t_ln[:, 1:, :, :] - t_ln[:, :-1, :, :]
    wx = w_mask[:, :, 1:, :]
    wy = w_mask[:, 1:, :, :]
    grad_x = (((gx_s - gx_t) ** 2) * wx).sum() / (wx.sum() * c_dim + 1e-6)
    grad_y = (((gy_s - gy_t) ** 2) * wy).sum() / (wy.sum() * c_dim + 1e-6)
    return ln_mse + 0.25 * raw_mse + 0.5 * (grad_x + grad_y)


def copy_frozen_sam3_grounding(gh: torch.nn.Module, sam3: torch.nn.Module) -> None:
    """Copy SAM 3's pretrained `6E/6D` DETR + `geometry_encoder` weights verbatim."""
    gh.transformer.load_state_dict(sam3.transformer.state_dict(), strict=True)
    gh.dot_prod_scoring.load_state_dict(sam3.dot_prod_scoring.state_dict(), strict=True)
    geo_sd = {k: v for k, v in sam3.geometry_encoder.state_dict().items() if not k.startswith("mask_encoder.")}
    gh.geometry_encoder.load_state_dict(geo_sd, strict=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=DEFAULT_REPOS_DIR)
    parser.add_argument("--text_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/v2/text_12l_svd192_v2.pt"))
    parser.add_argument("--out_ckpt", type=str, default=os.path.join(DEFAULT_DATA_DIR, "checkpoints/v2/v2_stage2a_feat.pt"))
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--max_images", type=int, default=40000)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    data_dir = Path(args.data_dir)
    os.environ["HF_HOME"] = str(data_dir / "checkpoints" / "openclip_cache")
    ensure_repo_paths(args.repos_dir)

    from efficientvit.sam_model_zoo import create_efficientvit_sam_model
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    device = "cuda"
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    sam3 = build_sam3_image_model(
        checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
        load_from_HF=False, device=device, eval_mode=True,
        enable_segmentation=False, enable_inst_interactivity=True,
    ).eval()
    reset_leaked_cuda_autocast()
    for p in sam3.parameters():
        p.requires_grad_(False)
    proc = Sam3Processor(sam3, device=device, confidence_threshold=0.35)

    evit = create_efficientvit_sam_model("efficientvit-sam-l1", pretrained=False)
    init_l1 = torch.load(data_dir / "checkpoints" / "efficientvit_sam_l1.pt", map_location="cpu", weights_only=False)
    evit.load_state_dict(init_l1.get("state_dict", init_l1), strict=False)

    model = UnifiedV2Model(evit, img_size=896, num_enc_layers=6, num_dec_layers=6, text_rank=192, text_layers=12, repos_dir=args.repos_dir)
    model.text_encoder.load_state_dict(torch.load(args.text_ckpt, map_location="cpu", weights_only=True), strict=True)
    copy_frozen_sam3_grounding(model.grounding_head, sam3)
    model = model.to(device).train()

    # Freeze text, DETR grounding, and interactive decoder during Stage 2A vision alignment
    for mod in (model.text_encoder, model.grounding_head, model.prompt_encoder, model.mask_decoder, model.query_to_mask_proj, model.fusion_to_mask):
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)
    model.fusion_gate.requires_grad_(False)
    no_mem = sam3.inst_interactive_predictor.model.no_mem_embed.detach().view(1, 256, 1, 1)

    trainable = [p for p in (*model.image_encoder.parameters(), *model.neck.parameters()) if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(warmup_steps=200, total_steps=args.steps))

    coco_tr = json.loads((data_dir / "datasets" / "annotations" / "instances_train2017.json").read_text())
    imgs = [f"train2017/{im['file_name']}" for im in coco_tr["images"]]
    random.Random(42).shuffle(imgs)
    imgs = imgs[: args.max_images]
    reader = LazyZipReader(str(data_dir / "datasets" / "train2017.zip"))

    bs = args.batch_size
    print(f"Stage 2 v2 batched vision-pyramid KD (bs={bs}, {args.steps} steps = {bs * args.steps} imgs)...", flush=True)
    run_loss = 0.0
    for step in range(1, args.steps + 1):
        start = ((step - 1) * bs) % len(imgs)
        batch_paths = [imgs[(start + i) % len(imgs)] for i in range(bs)]
        pil_batch, x_list = [], []
        hw56, hw112, hw224 = [], [], []
        for rel_path in batch_paths:
            rgb = reader.read_rgb(rel_path)
            lb_rgb, (nh, nw), _ = letterbox_rgb(rgb, img_size=896)
            pil_batch.append(Image.fromarray(lb_rgb))
            x_s, _, _ = preprocess_letterbox(rgb, img_size=896)
            x_list.append(x_s)
            hw56.append((max(1, round(nh / 16.0)), max(1, round(nw / 16.0))))
            hw112.append((max(1, round(nh / 8.0)), max(1, round(nw / 8.0))))
            hw224.append((max(1, round(nh / 4.0)), max(1, round(nw / 4.0))))
        x_batch = torch.stack(x_list, dim=0).to(device)

        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
            stt = proc.set_image_batch(pil_batch)
            t_fpn2 = stt["backbone_out"]["backbone_fpn"][-1]
            t_sam2 = stt["backbone_out"]["sam2_backbone_out"]["backbone_fpn"]
            t_emb2 = t_sam2[2] + no_mem.to(t_sam2[2].dtype)

        with torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
            fpn2, emb2, (hr0, hr1) = model.encode_vision(x_batch)

        loss = (
            1.5 * feature_kd_loss(fpn2, t_fpn2, valid_hw=hw56)
            + 1.0 * feature_kd_loss(emb2, t_emb2, valid_hw=hw56)
            + 0.5 * feature_kd_loss(hr1, t_sam2[1], valid_hw=hw112)
            + 0.5 * feature_kd_loss(hr0, t_sam2[0], valid_hw=hw224)
        )

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run_loss += float(loss.item())

        if step % 200 == 0:
            print(f"[Stage 2 v2] Step {step}/{args.steps} | feat_loss={run_loss / 200.0:.4f}", flush=True)
            run_loss = 0.0

    out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "img_size": 896, "num_enc_layers": 6, "num_dec_layers": 6}, out_p)
    print(f"Saved Stage 2 v2 checkpoint to {out_p}")


if __name__ == "__main__":
    main()
