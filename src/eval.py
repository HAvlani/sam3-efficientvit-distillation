"""Standalone Protocol-Matched Evaluator for `SAM3StudentModel` (`--mode dev | full`).

Uses the exact datasets, RNG seeds, `InteractiveClicker` (`cv2.distanceTransform`), two-step unpadding,
and `CGF1Evaluator` / `COCOeval` protocols across `dev` and `full` benchmark suites with zero legacy `src/` imports.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import pickle
import random
import tempfile
import time
import zipfile
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import Dataset

from model import (
    AUTO_DATA_DIR,
    AUTO_REPOS_DIR,
    VISUAL_PROMPT_TOKENS,
    LazyZipReader,
    SAM3StudentModel,
    StandaloneCompactTextEncoder,
    apply_box_prior_and_nms,
    boxes_lb_to_orig_xyxy,
    build_sam3_tokenizer,
    cuda_supports_hw_bf16,
    ensure_repo_paths,
    load_student_model,
    preprocess_letterbox,
    reset_leaked_cuda_autocast,
    unpack_grounding_outputs,
    unpad_mask_logits,
)

Image.MAX_IMAGE_PIXELS = None


def compute_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute foreground IoU in [0, 100]."""
    pred_b = np.asarray(pred_mask, dtype=bool)
    gt_b = np.asarray(gt_mask, dtype=bool)
    inter = int(np.count_nonzero(pred_b & gt_b))
    union = int(np.count_nonzero(pred_b | gt_b))
    if union == 0:
        return 100.0 if inter == 0 else 0.0
    return 100.0 * float(inter) / float(union)


def _mask_to_boundary(mask: np.ndarray, dilation_ratio: float = 0.02) -> np.ndarray:
    """Convert binary mask (H, W) into a thin boundary band following Cheng et al. (CVPR 2021) / HQ-SAM."""
    mask_u8 = np.asarray(mask, dtype=bool).astype(np.uint8)
    h, w = mask_u8.shape
    img_diag = float(np.sqrt(h * h + w * w))
    dilation = max(1, int(round(dilation_ratio * img_diag)))
    padded = cv2.copyMakeBorder(mask_u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    kernel = np.ones((3, 3), dtype=np.uint8)
    eroded = cv2.erode(padded, kernel, iterations=dilation)[1 : h + 1, 1 : w + 1]
    return (mask_u8 - eroded) > 0


def compute_boundary_iou(pred_mask: np.ndarray, gt_mask: np.ndarray, dilation_ratio: float = 0.02) -> float:
    """Compute Boundary IoU (BIoU) in [0, 100] following HQ-SAM."""
    pred_bd = _mask_to_boundary(pred_mask, dilation_ratio=dilation_ratio)
    gt_bd = _mask_to_boundary(gt_mask, dilation_ratio=dilation_ratio)
    inter = int(np.count_nonzero(pred_bd & gt_bd))
    union = int(np.count_nonzero(pred_bd | gt_bd))
    if union == 0:
        return 100.0 if inter == 0 else 0.0
    return 100.0 * float(inter) / float(union)


def mask_to_bbox_xyxy(mask: np.ndarray) -> np.ndarray | None:
    """Return tight [x0, y0, x1, y1] float32 bounding box of a binary mask, or None if empty."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return np.array([float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())], dtype=np.float32)


def boxes_xyxy_to_gt_ious(pred_xyxy: np.ndarray, gt_xywh: list[list[float]]) -> np.ndarray:
    """Return per-prediction max IoU against any GT box `(N,)`."""
    if len(pred_xyxy) == 0 or not gt_xywh:
        return np.zeros((len(pred_xyxy),), dtype=np.float32)
    gt = np.array([[x, y, x + bw, y + bh] for x, y, bw, bh in gt_xywh], dtype=np.float32)
    px1, py1, px2, py2 = pred_xyxy[:, 0:1], pred_xyxy[:, 1:2], pred_xyxy[:, 2:3], pred_xyxy[:, 3:4]
    ix1 = np.maximum(px1, gt[:, 0][None, :])
    iy1 = np.maximum(py1, gt[:, 1][None, :])
    ix2 = np.minimum(px2, gt[:, 2][None, :])
    iy2 = np.minimum(py2, gt[:, 3][None, :])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    p_area = np.maximum(0.0, px2 - px1) * np.maximum(0.0, py2 - py1)
    g_area = np.maximum(0.0, gt[:, 2] - gt[:, 0]) * np.maximum(0.0, gt[:, 3] - gt[:, 1])
    union = p_area + g_area[None, :] - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1e-6), 0.0)
    return iou.max(axis=1)


def decode_coco_ann_mask(ann: dict[str, Any], h: int, w: int) -> np.ndarray | None:
    """Decode COCO polygon or RLE segmentation annotation into a boolean (H, W) mask."""
    seg = ann.get("segmentation", None)
    if not seg:
        return None
    try:
        if isinstance(seg, list):
            if len(seg) == 0:
                return None
            rle = mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
        elif isinstance(seg, dict) and isinstance(seg.get("counts"), list):
            rle = mask_utils.frPyObjects(seg, h, w)
        elif isinstance(seg, dict):
            rle = seg
        else:
            return None
        m = mask_utils.decode(rle) > 0
        return np.any(m, axis=2) if m.ndim == 3 else m
    except Exception:
        return None


def decode_any_coco_seg(seg: Any, h: int, w: int) -> np.ndarray | None:
    """Decode polygon list or compressed/uncompressed RLE segmentation into a boolean (H, W) mask."""
    if seg is None:
        return None
    if isinstance(seg, list):
        if not seg:
            return None
        rle = mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
    elif isinstance(seg, dict) and "counts" in seg:
        rle = seg if isinstance(seg["counts"], bytes) else mask_utils.frPyObjects(seg, h, w)
    else:
        return None
    m = mask_utils.decode(rle)
    return m.astype(bool) if m is not None else None


class InteractiveClicker:
    """Distance-transform interactive clicker matching SAM / EfficientViT-SAM evaluation protocol."""

    def __init__(self, gt_mask: np.ndarray):
        self.gt_mask = np.asarray(gt_mask, dtype=bool)
        self.h, self.w = self.gt_mask.shape
        self.coords: list[tuple[float, float]] = []
        self.labels: list[int] = []
        self._not_clicked = np.ones((self.h, self.w), dtype=bool)

    def reset(self) -> None:
        self.coords.clear()
        self.labels.clear()
        self._not_clicked.fill(True)

    def _max_dt_point(self, region: np.ndarray) -> tuple[float, int, int]:
        if not np.any(region):
            return 0.0, 0, 0
        padded = np.pad(region.astype(np.uint8), ((1, 1), (1, 1)), mode="constant", constant_values=0)
        dt = cv2.distanceTransform(padded, cv2.DIST_L2, 0)[1 : self.h + 1, 1 : self.w + 1]
        dt = dt * self._not_clicked.astype(np.float32)
        flat_idx = int(np.argmax(dt))
        max_val = float(dt.flat[flat_idx])
        y, x = divmod(flat_idx, self.w)
        return max_val, x, y

    def make_next_click(self, pred_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Add 1 click (initial foreground center if pred_mask is None, else corrective click on largest error)."""
        if pred_mask is None or len(self.coords) == 0:
            _, x, y = self._max_dt_point(self.gt_mask)
            label = 1
        else:
            pred_b = np.asarray(pred_mask, dtype=bool)
            fn_mask = self.gt_mask & (~pred_b) & self._not_clicked
            fp_mask = (~self.gt_mask) & pred_b & self._not_clicked
            fn_dt, fn_x, fn_y = self._max_dt_point(fn_mask)
            fp_dt, fp_x, fp_y = self._max_dt_point(fp_mask)
            if fn_dt >= fp_dt and fn_dt > 0:
                x, y, label = fn_x, fn_y, 1
            elif fp_dt > 0:
                x, y, label = fp_x, fp_y, 0
            else:
                _, x, y = self._max_dt_point(self.gt_mask)
                label = 1

        self.coords.append((float(x), float(y)))
        self.labels.append(int(label))
        y0, y1 = max(0, y - 2), min(self.h, y + 3)
        x0, x1 = max(0, x - 2), min(self.w, x + 3)
        self._not_clicked[y0:y1, x0:x1] = False
        return np.array(self.coords, dtype=np.float32), np.array(self.labels, dtype=np.int32)


def index_hqseg_zip_splits(
    dis_zip_path: str | Path,
    thin_zip_path: str | Path,
) -> dict[str, list[tuple[str, str, str]]]:
    """Auto-index evaluation image/mask pairs (`DIS-VD`, `COIFT`, `ThinObject5K-TE`) inside HQSeg-44K zip archives."""
    splits: dict[str, list[tuple[str, str, str]]] = defaultdict(list)

    def _pair_by_stem(zip_path: str, names: list[str], img_filter, mask_filter) -> list[tuple[str, str, str]]:
        imgs, masks = {}, {}
        for n in names:
            if n.endswith("/") or "__MACOSX" in n:
                continue
            low = n.lower()
            stem = Path(n).stem
            if img_filter(n, low):
                imgs[stem] = n
            elif mask_filter(n, low):
                masks[stem] = n
        common = sorted(set(imgs.keys()) & set(masks.keys()))
        return [(zip_path, imgs[s], masks[s]) for s in common]

    if os.path.exists(dis_zip_path):
        zp = str(dis_zip_path)
        with zipfile.ZipFile(zp, "r") as zf:
            names = zf.namelist()
        splits["DIS-VD"] = _pair_by_stem(
            zp,
            [n for n in names if "DIS-VD/" in n],
            lambda _n, low: "/im/" in low and low.endswith((".jpg", ".jpeg", ".png")),
            lambda _n, low: "/gt/" in low and low.endswith(".png"),
        )

    if os.path.exists(thin_zip_path):
        zp = str(thin_zip_path)
        with zipfile.ZipFile(zp, "r") as zf:
            names = zf.namelist()
        splits["COIFT"] = _pair_by_stem(
            zp,
            [n for n in names if "COIFT/" in n],
            lambda _n, low: ("/imgs/" in low or "/images/" in low or "/im/" in low)
            and low.endswith((".jpg", ".jpeg", ".png")),
            lambda _n, low: ("/masks/" in low or "/gt/" in low) and low.endswith(".png"),
        )
        thin_names = [n for n in names if "ThinObject5K/" in n]
        if thin_names:
            splits["ThinObject5K-TE"] = _pair_by_stem(
                zp,
                [n for n in thin_names if "_test/" in n],
                lambda _n, low: "/images_test/" in low and low.endswith((".jpg", ".jpeg", ".png")),
                lambda _n, low: "/masks_test/" in low and low.endswith(".png"),
            )
    return dict(splits)


class HQSegZipDataset(Dataset):
    """Dataset over `(zip_path, img_member, mask_member)` pairs with lazy per-worker ZipFile handles."""

    def __init__(self, pairs: list[tuple[str, str, str]], max_items: int | None = None):
        self.pairs = pairs[:max_items] if max_items is not None else pairs
        self._readers: dict[str, LazyZipReader] = {zp: LazyZipReader(zp) for zp, _, _ in self.pairs}

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        zp, img_m, msk_m = self.pairs[idx]
        reader = self._readers[zp]
        image = reader.read_rgb(img_m)
        gt_mask = reader.read_mask(msk_m)
        if gt_mask.shape != image.shape[:2]:
            gt_pil = Image.fromarray((gt_mask.astype(np.uint8) * 255)).resize(
                (image.shape[1], image.shape[0]), resample=Image.NEAREST
            )
            gt_mask = np.array(gt_pil) > 127
        return {
            "id": f"{Path(zp).stem}:{img_m}",
            "image": image,
            "gt_mask": gt_mask,
            "bbox": mask_to_bbox_xyxy(gt_mask),
        }


def resolve_device_and_amp() -> tuple[str, torch.dtype]:
    """Select CUDA / MPS / CPU and native AMP dtype (BF16 on sm_80+, FP16 on Volta sm_70, FP32 on MPS/CPU)."""
    if torch.cuda.is_available():
        amp_dtype = torch.bfloat16 if cuda_supports_hw_bf16() else torch.float16
        return "cuda", amp_dtype
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", torch.float32
    return "cpu", torch.float32


def resolve_prompt_chunk(device: str, prompt_chunk: int | None = None) -> int:
    """Resolve prompt batch chunk size (`40` on CUDA, `16` on MPS/CPU when unset or `<= 0`)."""
    if prompt_chunk is not None and int(prompt_chunk) > 0:
        return int(prompt_chunk)
    return 40 if device == "cuda" else 16


def apply_stability_override(
    model: SAM3StudentModel,
    ckpt_meta: dict[str, Any] | None,
    override_stability: str = "auto",
) -> bool:
    """Configure `mask_decoder.dynamic_multimask_via_stability` (`auto` respects checkpoint flag, default False)."""
    if override_stability == "on":
        enabled = True
    elif override_stability == "off":
        enabled = False
    else:
        enabled = bool((ckpt_meta or {}).get("dynamic_multimask_stability", False))
    model.mask_decoder.dynamic_multimask_via_stability = enabled
    model.dynamic_multimask_stability = enabled
    return enabled


def apply_encoder_layers_override(model: SAM3StudentModel, override_enc_layers: int = 0) -> int:
    """Optionally slice `grounding_head.transformer.encoder.layers` to `N` layers (`0` keeps checkpoint depth)."""
    n_req = int(override_enc_layers)
    if n_req < 0:
        raise ValueError(f"--override_enc_layers must be >= 0, got {n_req}")
    enc = model.grounding_head.transformer.encoder
    n_cur = len(enc.layers)
    if n_req == 0:
        n_eff = int(getattr(model, "num_enc_layers", n_cur))
        model.num_enc_layers = n_eff
        return n_eff
    if n_req > n_cur:
        raise ValueError(f"--override_enc_layers={n_req} exceeds checkpoint encoder depth ({n_cur})")
    enc.layers = nn.ModuleList(list(enc.layers)[:n_req])
    enc.num_layers = n_req
    for idx, layer in enumerate(enc.layers):
        if hasattr(layer, "layer_idx"):
            layer.layer_idx = idx
    meta_cache = getattr(enc, "_enc_meta_cache", None)
    if isinstance(meta_cache, dict):
        meta_cache.clear()
    model.num_enc_layers = n_req
    return n_req


def apply_decoder_layers_override(model: SAM3StudentModel, override_dec_layers: int = 0) -> int:
    """Optionally slice `grounding_head.transformer.decoder.layers` to `N` layers (`0` keeps checkpoint depth)."""
    n_req = int(override_dec_layers)
    if n_req < 0:
        raise ValueError(f"--override_dec_layers must be >= 0, got {n_req}")
    dec = model.grounding_head.transformer.decoder
    n_cur = len(dec.layers)
    if n_req == 0:
        n_eff = int(getattr(model, "num_dec_layers", n_cur))
        model.num_dec_layers = n_eff
        return n_eff
    if n_req > n_cur:
        raise ValueError(f"--override_dec_layers={n_req} exceeds checkpoint decoder depth ({n_cur})")
    dec.layers = nn.ModuleList(list(dec.layers)[:n_req])
    dec.num_layers = n_req
    if hasattr(dec, "fine_layers") and isinstance(dec.fine_layers, (list, nn.ModuleList)):
        dec.fine_layers = (
            nn.ModuleList(list(dec.fine_layers)[:n_req])
            if isinstance(dec.fine_layers, nn.ModuleList)
            else list(dec.fine_layers)[:n_req]
        )
    model.num_dec_layers = n_req
    return n_req


def _build_text_encoder_from_raw(raw: Any, ckpt_label: str) -> StandaloneCompactTextEncoder:
    """Construct and load a `StandaloneCompactTextEncoder` from a standalone text or full student checkpoint dict."""
    if isinstance(raw, Mapping) and isinstance(raw.get("state_dict"), Mapping):
        sd_raw = raw["state_dict"]
    elif isinstance(raw, Mapping) and isinstance(raw.get("model"), Mapping):
        sd_raw = raw["model"]
    elif isinstance(raw, Mapping):
        sd_raw = raw
    else:
        raise ValueError(f"Unsupported text checkpoint payload type in {ckpt_label}: {type(raw)!r}")

    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd_raw.items()}
    if "emb_u.weight" not in sd and any(k.startswith("text_encoder.") for k in sd):
        sd = {k[len("text_encoder.") :]: v for k, v in sd.items() if k.startswith("text_encoder.")}
    sd.pop("attn_mask", None)
    if "emb_u.weight" not in sd:
        raise KeyError(f"Missing 'emb_u.weight' in {ckpt_label}")

    rank = int(sd["emb_u.weight"].shape[1])
    blk_idxs = [
        int(k.split(".")[2])
        for k in sd
        if k.startswith("transformer.resblocks.") and len(k.split(".")) > 2 and k.split(".")[2].isdigit()
    ]
    meta = raw if isinstance(raw, Mapping) else {}
    num_layers = (max(blk_idxs) + 1) if blk_idxs else int(meta.get("text_layers", meta.get("num_layers", 6)))
    if "loop_embed" in sd and sd["loop_embed"] is not None:
        num_loops = int(sd["loop_embed"].shape[0])
    else:
        num_loops = int(meta.get("text_loops", meta.get("num_loops", 1)))

    te = StandaloneCompactTextEncoder(rank=rank, num_layers=num_layers, num_loops=num_loops)
    te.load_state_dict(sd, strict=True)
    return te


def apply_text_ckpt_swap(
    model: SAM3StudentModel,
    swap_text_ckpt: str | Path,
    device: str | torch.device | None = None,
) -> StandaloneCompactTextEncoder:
    """Load a standalone SVD text tower (`6L` / `12L` / looped `6Lx2`) into `model.text_encoder` cleanly.

    Preserves `model._visual_prompt_override` (if already present on `model`) while clearing `model._visual_text_cache`.
    """
    saved_vis_override = getattr(model, "_visual_prompt_override", None)
    raw = torch.load(str(swap_text_ckpt), map_location="cpu", weights_only=False)

    if device is not None:
        dev = torch.device(device)
    else:
        first_p = next(model.text_encoder.parameters(), None)
        dev = first_p.device if first_p is not None else torch.device("cpu")

    new_te = _build_text_encoder_from_raw(raw, f"--swap_text_ckpt={swap_text_ckpt}")
    new_te = new_te.to(dev)
    new_te.train(model.training)
    model.text_encoder = new_te
    model.text_rank = new_te.rank
    model.text_layers = new_te.num_layers
    model.text_loops = new_te.num_loops
    model._visual_text_cache = None
    if saved_vis_override is not None:
        model._visual_prompt_override = (
            torch.as_tensor(saved_vis_override, dtype=torch.float32, device=dev).detach().clone().reshape(3, 1, 256)
        )
    return new_te


def apply_visual_embed_from_ckpt(
    model: SAM3StudentModel,
    visual_embed_ckpt: str | Path,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Populate `model._visual_prompt_override` (`(3, 1, 256)` FP32) from `ck['visual_prompt_embed']` or `text_encoder`."""
    if device is not None:
        dev = torch.device(device)
    else:
        first_p = next(model.parameters(), None)
        dev = first_p.device if first_p is not None else torch.device("cpu")

    raw = torch.load(str(visual_embed_ckpt), map_location="cpu", weights_only=False)
    if isinstance(raw, torch.Tensor):
        vis_emb = raw.to(dtype=torch.float32).detach().clone().reshape(3, 1, 256)
    elif isinstance(raw, Mapping) and raw.get("visual_prompt_embed") is not None:
        vis_emb = torch.as_tensor(raw["visual_prompt_embed"], dtype=torch.float32).detach().clone().reshape(3, 1, 256)
    else:
        ref_te = _build_text_encoder_from_raw(raw, f"--visual_embed_from_ckpt={visual_embed_ckpt}").float().eval()
        tok_t = torch.tensor([VISUAL_PROMPT_TOKENS], dtype=torch.long, device="cpu")
        with torch.inference_mode():
            lf, _ = ref_te.forward_tokens(tok_t)
        vis_emb = lf[:3, :1, :].to(dtype=torch.float32).detach().clone().reshape(3, 1, 256)
        del ref_te

    vis_emb = vis_emb.to(device=dev, dtype=torch.float32)
    model._visual_prompt_override = vis_emb
    model._visual_text_cache = None
    return vis_emb


def build_eval_metadata(
    model: SAM3StudentModel,
    ckpt_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return canonical architecture & override metadata (`detr_layers`, `text_encoder`, `visual_prompt_override`)."""
    ck = ckpt_meta or {}
    enc_layers_mod = getattr(getattr(getattr(model, "grounding_head", None), "transformer", None), "encoder", None)
    dec_layers_mod = getattr(getattr(getattr(model, "grounding_head", None), "transformer", None), "decoder", None)
    num_enc = int(
        len(enc_layers_mod.layers)
        if getattr(enc_layers_mod, "layers", None) is not None
        else getattr(model, "num_enc_layers", ck.get("num_enc_layers", 6))
    )
    num_dec = int(
        len(dec_layers_mod.layers)
        if getattr(dec_layers_mod, "layers", None) is not None
        else getattr(model, "num_dec_layers", ck.get("num_dec_layers", 6))
    )
    model.num_enc_layers = num_enc
    model.num_dec_layers = num_dec
    te = getattr(model, "text_encoder", None)
    t_layers = int(getattr(te, "num_layers", getattr(model, "text_layers", ck.get("text_layers", 12))))
    t_rank = int(getattr(te, "rank", getattr(model, "text_rank", ck.get("text_rank", 192))))
    t_loops = int(getattr(te, "num_loops", getattr(model, "text_loops", ck.get("text_loops", 1))))
    text_tag = f"{t_layers}L{'x' + str(t_loops) if t_loops > 1 else ''}_SVD{t_rank}"
    return {
        "detr_layers": f"{model.num_enc_layers}E/{model.num_dec_layers}D",
        "text_encoder": text_tag,
        "visual_prompt_override": bool(getattr(model, "_visual_prompt_override", None) is not None),
    }


def _autocast(device: str, amp_dtype: torch.dtype):
    if device == "cuda":
        return torch.autocast("cuda", dtype=amp_dtype, enabled=True, cache_enabled=False)
    return contextlib.nullcontext()


def _encode_mask_rle(mask_bin: np.ndarray) -> dict[str, Any]:
    rle = mask_utils.encode(np.asfortranarray(mask_bin.astype(np.uint8)))
    if isinstance(rle["counts"], bytes):
        rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def compute_mask_rescored_confidence(
    score: float,
    mask_logits: torch.Tensor,
    power: float = 0.25,
) -> float:
    """Rescore detection confidence by foreground mask quality: `score * sigmoid(mean_fg_logit)^power`.

    Returns `float(score)` when `power <= 0.0` (rescoring disabled), and `0.0` when `power > 0.0` and a
    predicted mask has zero foreground pixels (`mask_logits <= 0` everywhere).
    """
    if power <= 0.0:
        return float(score)
    logits_f = mask_logits.float()
    fg = logits_f > 0.0
    if not bool(fg.any().item()):
        return 0.0
    mean_fg = logits_f[fg].mean()
    mask_conf = float(torch.sigmoid(mean_fg).item())
    return float(score) * (mask_conf ** power)


def run_coco_eval(coco_gt: COCO, preds: list[dict], iou_type: str, img_ids: list[int]) -> dict[str, float]:
    """Hardened COCOeval wrapper: handles empty predictions/img_ids, avoids mutating caller dicts, clamps -1 buckets."""
    zero = {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "AP_S": 0.0, "AP_M": 0.0, "AP_L": 0.0}
    if not preds or not img_ids:
        return zero
    valid_ids = set(img_ids)
    filtered = [dict(p) for p in preds if p.get("image_id") in valid_ids]
    if not filtered:
        return zero
    coco_dt = coco_gt.loadRes(filtered)
    ev = COCOeval(coco_gt, coco_dt, iou_type)
    ev.params.imgIds = list(img_ids)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    s = ev.stats
    return {
        "AP": round(max(0.0, float(s[0])) * 100.0, 2),
        "AP50": round(max(0.0, float(s[1])) * 100.0, 2),
        "AP75": round(max(0.0, float(s[2])) * 100.0, 2),
        "AP_S": round(max(0.0, float(s[3])) * 100.0, 2),
        "AP_M": round(max(0.0, float(s[4])) * 100.0, 2),
        "AP_L": round(max(0.0, float(s[5])) * 100.0, 2),
    }


def _stateful_3click(
    model: SAM3StudentModel,
    emb2: torch.Tensor,
    hr_feats: list[torch.Tensor],
    gt_mask: np.ndarray,
    nh: int,
    nw: int,
    h: int,
    w: int,
    device: str,
    amp_dtype: torch.dtype,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sx, sy = float(nw) / max(1, w), float(nh) / max(1, h)
    clicker = InteractiveClicker(gt_mask)
    cur_pred: np.ndarray | None = None
    cur_logits: torch.Tensor | None = None
    preds: list[np.ndarray] = []
    for k in (1, 2, 3):
        coords, labels = clicker.make_next_click(cur_pred)
        pts = coords.copy()
        pts[:, 0] *= sx
        pts[:, 1] *= sy
        pt_t = torch.from_numpy(pts).unsqueeze(0).to(device)
        lb_t = torch.from_numpy(labels.astype(np.int64)).unsqueeze(0).to(device)
        with torch.inference_mode(), _autocast(device, amp_dtype):
            m_k, iou_k = model.decode_interactive(
                emb2, hr_feats,
                points=(pt_t, lb_t),
                mask_input=None if k == 1 else cur_logits,
                multimask_output=(k == 1),
            )
        best = int(iou_k[0].argmax().item()) if k == 1 else 0
        cur_logits = m_k[:, best : best + 1]
        cur_pred = unpad_mask_logits(m_k[0, best : best + 1], nh, nw, h, w, img_size=model.img_size)[0]
        preds.append(cur_pred)
    return preds[0], preds[1], preds[2]


def eval_interactive_coco(
    model: SAM3StudentModel,
    coco_gt: COCO,
    reader: LazyZipReader,
    img_ids: list[int],
    device: str,
    amp_dtype: torch.dtype,
    max_instances: int | None = None,
) -> dict[str, float]:
    ious_1, bious_1, ious_2, ious_3, bious_3, ious_box, bious_box = [], [], [], [], [], [], []
    count = 0
    for img_id in img_ids:
        if max_instances is not None and count >= max_instances:
            break
        im_info = coco_gt.loadImgs([img_id])[0]
        anns = [a for a in coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[img_id])) if a.get("iscrowd", 0) == 0 and a.get("area", 0) > 0]
        if not anns:
            continue
        rgb = reader.read_rgb(f"val2017/{im_info['file_name']}")
        h, w = rgb.shape[:2]
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=model.img_size)
        x_s = x_s.unsqueeze(0).to(device)
        with torch.inference_mode(), _autocast(device, amp_dtype):
            emb2, hr_feats = model.encode_vision_interactive(x_s)

        sx, sy = float(nw) / max(1, w), float(nh) / max(1, h)
        valid_gts: list[np.ndarray] = []
        valid_boxes: list[list[float]] = []
        for ann in (anns[:3] if max_instances is not None else anns):
            if max_instances is not None and count >= max_instances:
                break
            gt = decode_coco_ann_mask(ann, h, w)
            if gt is None or not np.any(gt):
                continue
            m1, m2, m3 = _stateful_3click(model, emb2, hr_feats, gt, nh, nw, h, w, device, amp_dtype)
            ious_1.append(compute_iou(m1, gt))
            bious_1.append(compute_boundary_iou(m1, gt))
            ious_2.append(compute_iou(m2, gt))
            ious_3.append(compute_iou(m3, gt))
            bious_3.append(compute_boundary_iou(m3, gt))

            bx, by, bw, bh = ann["bbox"]
            valid_gts.append(gt)
            valid_boxes.append([bx * sx, by * sy, (bx + bw) * sx, (by + bh) * sy])
            count += 1

        if valid_boxes:
            boxes_t = torch.tensor(valid_boxes, device=device, dtype=torch.float32)
            with torch.inference_mode(), _autocast(device, amp_dtype):
                mb, _ = model.decode_interactive(emb2, hr_feats, boxes=boxes_t, multimask_output=False)
            preds_b = unpad_mask_logits(mb[:, 0], nh, nw, h, w, img_size=model.img_size)
            for j, gt in enumerate(valid_gts):
                ious_box.append(compute_iou(preds_b[j], gt))
                bious_box.append(compute_boundary_iou(preds_b[j], gt))

    return {
        "instances": count,
        "1pt_mIoU": round(float(np.mean(ious_1)), 2) if ious_1 else 0.0,
        "1pt_BIoU": round(float(np.mean(bious_1)), 2) if bious_1 else 0.0,
        "2pt_mIoU": round(float(np.mean(ious_2)), 2) if ious_2 else 0.0,
        "3pt_mIoU": round(float(np.mean(ious_3)), 2) if ious_3 else 0.0,
        "3pt_BIoU": round(float(np.mean(bious_3)), 2) if bious_3 else 0.0,
        "box_mIoU": round(float(np.mean(ious_box)), 2) if ious_box else 0.0,
        "box_BIoU": round(float(np.mean(bious_box)), 2) if bious_box else 0.0,
    }


def eval_hqseg(
    model: SAM3StudentModel,
    data_dir: Path,
    device: str,
    amp_dtype: torch.dtype,
    eval_splits: tuple[str, ...] = ("COIFT", "ThinObject5K-TE", "DIS-VD"),
) -> dict[str, Any]:
    """Evaluate HQSeg-44K held-out splits (`COIFT`, `ThinObject5K-TE`, `DIS-VD`) matching `v2_eval_and_export.py`."""
    dis_zip = data_dir / "datasets" / "DIS5K.zip"
    thin_zip = data_dir / "datasets" / "thin_object_detection.zip"
    if not dis_zip.exists() and not thin_zip.exists():
        return {}
    splits = index_hqseg_zip_splits(dis_zip, thin_zip)
    results: dict[str, Any] = {}
    for sp_name in eval_splits:
        pairs = splits.get(sp_name, [])
        if not pairs:
            continue
        ds = HQSegZipDataset(pairs)
        c1_i, c2_i, c3_i, c3_b, bx_i, bx_b = [], [], [], [], [], []
        for idx in range(len(ds)):
            item = ds[idx]
            gt = item["gt_mask"]
            bbox = item["bbox"]
            if bbox is None or not np.any(gt):
                continue
            rgb = item["image"]
            h, w = rgb.shape[:2]
            x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=model.img_size)
            x_s = x_s.unsqueeze(0).to(device)
            with torch.inference_mode(), _autocast(device, amp_dtype):
                emb2, hr_feats = model.encode_vision_interactive(x_s)
            m1, m2, m3 = _stateful_3click(model, emb2, hr_feats, gt, nh, nw, h, w, device, amp_dtype)
            c1_i.append(compute_iou(m1, gt))
            c2_i.append(compute_iou(m2, gt))
            c3_i.append(compute_iou(m3, gt))
            c3_b.append(compute_boundary_iou(m3, gt))

            sx, sy = float(nw) / max(1, w), float(nh) / max(1, h)
            b_t = torch.tensor([[bbox[0] * sx, bbox[1] * sy, bbox[2] * sx, bbox[3] * sy]], device=device, dtype=torch.float32)
            with torch.inference_mode(), _autocast(device, amp_dtype):
                mb, _ = model.decode_interactive(emb2, hr_feats, boxes=b_t, multimask_output=False)
            pb = unpad_mask_logits(mb[0, 0:1], nh, nw, h, w, img_size=model.img_size)[0]
            bx_i.append(compute_iou(pb, gt))
            bx_b.append(compute_boundary_iou(pb, gt))

        results[sp_name] = {
            "count": len(c1_i),
            "box_mIoU": round(float(np.mean(bx_i)), 2) if bx_i else 0.0,
            "box_BIoU": round(float(np.mean(bx_b)), 2) if bx_b else 0.0,
            "1click_mIoU": round(float(np.mean(c1_i)), 2) if c1_i else 0.0,
            "2click_mIoU": round(float(np.mean(c2_i)), 2) if c2_i else 0.0,
            "3click_mIoU": round(float(np.mean(c3_i)), 2) if c3_i else 0.0,
            "3click_BIoU": round(float(np.mean(c3_b)), 2) if c3_b else 0.0,
        }
    if results:
        vals = list(results.values())
        results["HQSeg_MacroAvg"] = {
            k: round(float(np.mean([v[k] for v in vals])), 2)
            for k in ("box_mIoU", "box_BIoU", "1click_mIoU", "2click_mIoU", "3click_mIoU", "3click_BIoU")
        }
    return results


def eval_coco_concept(
    model: SAM3StudentModel,
    coco_gt: COCO,
    reader: LazyZipReader,
    img_ids: list[int],
    tokenizer,
    device: str,
    amp_dtype: torch.dtype,
    score_thresh: float = 0.25,
    prompt_chunk: int | None = None,
    box_mask_gate: bool = False,
    box_mask_dilate: float = 0.10,
    box_mask_penalty: float = 4.0,
    mask_nms_iou: float = 0.0,
    rescore_pow: float = 0.25,
) -> dict[str, Any]:
    """Evaluate COCO-80 `det`/`seg` AP (`>0.25` & ranked `top-100/img`) + exact `500`-img Exemplar & 1-Click Find-All."""
    chunk_sz = resolve_prompt_chunk(device, prompt_chunk)
    cats = coco_gt.loadCats(coco_gt.getCatIds())
    cat_names = [c["name"] for c in cats]
    use_postproc = bool(box_mask_gate) or (float(mask_nms_iou) > 0.0)
    t25_cap = 50 if float(mask_nms_iou) > 0.0 else 25

    with torch.inference_mode(), _autocast(device, amp_dtype):
        tok_cats = tokenizer(cat_names, context_length=32).to(device)
        cf, cm = model.text_encoder.forward_tokens(tok_cats)
        vf, vm = model.encode_visual_prompt(tokenizer)
        vf, vm = vf.to(device), vm.to(device)

    det_t25, seg_t25, seg_t25_rescored, det_ranked, seg_ranked, seg_ranked_rescored = [], [], [], [], [], []
    ex_stats = {tau: {"all": [], "multi": [], "non_seed": [], "rec50": []} for tau in (0.50, 0.35)}
    cfa_stats = {tau: {"all": [], "multi": [], "non_seed": [], "rec50": []} for tau in (0.50, 0.35)}
    s_f = float(model.img_size)

    for img_id in img_ids:
        im_info = coco_gt.loadImgs([img_id])[0]
        rgb = reader.read_rgb(f"val2017/{im_info['file_name']}")
        h, w = rgb.shape[:2]
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=model.img_size)
        x_s = x_s.unsqueeze(0).to(device)
        hw56 = [(max(1, round(nh / 16.0)), max(1, round(nw / 16.0)))]
        with torch.inference_mode(), _autocast(device, amp_dtype):
            cfpn, emb2, hr_feats = model.encode_vision(x_s)

        # 1. All-80-class COCO AP: collect top-20 per class + >score_thresh (top-25/class), decode union via O(1) seg head
        chunk_outs: list[tuple[int, dict[str, Any], torch.Tensor, torch.Tensor]] = []
        img_cands: list[tuple[float, int, int, int, list[float]]] = []
        t25_by_p: dict[int, set[int]] = {}
        with torch.inference_mode(), _autocast(device, amp_dtype):
            for s in range(0, len(cats), chunk_sz):
                e = min(len(cats), s + chunk_sz)
                out, _ = model.forward_grounding([cfpn[-1]], cf[:, s:e], cm[s:e], valid_hw56=hw56)
                _, _, probs, boxes_norm = unpack_grounding_outputs(out)
                chunk_outs.append((s, out, probs, boxes_norm))
                for bi in range(e - s):
                    p_idx = s + bi
                    cid = cats[p_idx]["id"]
                    top_v, top_i = torch.topk(probs[bi], k=20)
                    b_top_orig = boxes_lb_to_orig_xyxy(boxes_norm[bi, top_i], nh, nw, h, w, img_size=model.img_size)
                    for j in range(20):
                        x1, y1, x2, y2 = b_top_orig[j].tolist()
                        img_cands.append((float(top_v[j].item()), p_idx, int(top_i[j].item()), cid, [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]))
                    raw_t25_idx = torch.nonzero(probs[bi] > score_thresh, as_tuple=False).squeeze(-1)
                    if len(raw_t25_idx) > 25:
                        raw_t25_idx = raw_t25_idx[torch.topk(probs[bi, raw_t25_idx], 25).indices]
                    if len(raw_t25_idx) > 0:
                        raw_t25_sorted = torch.sort(raw_t25_idx).values
                        b_t25_orig = boxes_lb_to_orig_xyxy(boxes_norm[bi, raw_t25_sorted], nh, nw, h, w, img_size=model.img_size)
                        for j_d, qi_d in enumerate(raw_t25_sorted.tolist()):
                            x1, y1, x2, y2 = b_t25_orig[j_d].tolist()
                            det_t25.append({
                                "image_id": img_id,
                                "category_id": cid,
                                "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                                "score": float(probs[bi, qi_d].item()),
                            })
                    t25_idx = torch.nonzero(probs[bi] > score_thresh, as_tuple=False).squeeze(-1)
                    if len(t25_idx) > t25_cap:
                        t25_idx = t25_idx[torch.topk(probs[bi, t25_idx], t25_cap).indices]
                    if len(t25_idx) > 0:
                        t25_by_p[p_idx] = set(t25_idx.tolist())

            img_cands.sort(key=lambda z: z[0], reverse=True)
            for sc, _, _, cid, bbox_xywh in img_cands[:100]:
                det_ranked.append({"image_id": img_id, "category_id": cid, "bbox": bbox_xywh, "score": sc})

            cand_pool = img_cands[: (200 if float(mask_nms_iou) > 0.0 else 100)]
            need_by_chunk: dict[int, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
            for _, p_idx, q_idx, _, _ in cand_pool:
                need_by_chunk[p_idx // chunk_sz][p_idx % chunk_sz].add(q_idx)
            for p_idx, q_set in t25_by_p.items():
                need_by_chunk[p_idx // chunk_sz][p_idx % chunk_sz].update(q_set)

            rle_lookup: dict[tuple[int, int], dict] = {}
            rescored_lookup: dict[tuple[int, int], float] = {}
            kept_pairs: set[tuple[int, int]] = set()
            eff_penalty = float(box_mask_penalty) if box_mask_gate else 0.0
            for ci_idx, (s_off, out_c, probs_c, boxes_c) in enumerate(chunk_outs):
                if ci_idx not in need_by_chunk:
                    continue
                loc_bis = sorted(need_by_chunk[ci_idx].keys())
                seg_c = model.decode_concept_masks(cfpn, out_c, prompt_indices=loc_bis)["pred_masks"]
                hm, wm = seg_c.shape[-2], seg_c.shape[-1]
                vh_m = max(1, min(hm, int(round(nh * hm / s_f))))
                vw_m = max(1, min(wm, int(round(nw * wm / s_f))))
                for li, loc_bi in enumerate(loc_bis):
                    p_idx = s_off + loc_bi
                    cid = cats[p_idx]["id"]
                    qs = sorted(need_by_chunk[ci_idx][loc_bi])
                    q_t = torch.tensor(qs, dtype=torch.long, device=device)
                    logits_q = seg_c[li, q_t]
                    if use_postproc:
                        logits_q, keep_local = apply_box_prior_and_nms(
                            logits_q,
                            boxes_c[loc_bi, q_t],
                            probs_c[loc_bi, q_t],
                            box_dilate=box_mask_dilate,
                            outside_penalty=eff_penalty,
                            nms_iou=mask_nms_iou,
                            valid_hw=(vh_m, vw_m),
                            boxes_normalized=True,
                        )
                        q_t = q_t[keep_local]
                        qs = q_t.tolist()
                    masks_bin = unpad_mask_logits(logits_q, nh, nw, h, w, img_size=model.img_size)
                    t25_set = t25_by_p.get(p_idx, set())
                    t25_sel: set[int] = set()
                    if t25_set:
                        t25_surv = [qi for qi in qs if qi in t25_set]
                        if len(t25_surv) > 25:
                            surv_t = torch.tensor(t25_surv, dtype=torch.long, device=device)
                            top25_i = torch.topk(probs_c[loc_bi, surv_t], 25).indices.tolist()
                            t25_sel = {t25_surv[k] for k in top25_i}
                        else:
                            t25_sel = set(t25_surv)
                    for j, qi in enumerate(qs):
                        kept_pairs.add((p_idx, qi))
                        rle = _encode_mask_rle(masks_bin[j])
                        rle_lookup[(p_idx, qi)] = rle
                        sc_q = float(probs_c[loc_bi, qi].item())
                        resc_q = compute_mask_rescored_confidence(sc_q, logits_q[j, :vh_m, :vw_m], power=rescore_pow)
                        rescored_lookup[(p_idx, qi)] = resc_q
                        if qi in t25_sel:
                            seg_t25.append({"image_id": img_id, "category_id": cid, "segmentation": rle, "score": sc_q})
                            seg_t25_rescored.append({"image_id": img_id, "category_id": cid, "segmentation": rle, "score": resc_q})

        seg_top100 = [z for z in cand_pool if (z[1], z[2]) in kept_pairs][:100] if float(mask_nms_iou) > 0.0 else img_cands[:100]
        for sc, p_idx, q_idx, cid, _ in seg_top100:
            rle = rle_lookup[(p_idx, q_idx)]
            seg_ranked.append({"image_id": img_id, "category_id": cid, "segmentation": rle, "score": sc})
            seg_ranked_rescored.append({"image_id": img_id, "category_id": cid, "segmentation": rle, "score": rescored_lookup[(p_idx, q_idx)]})

        # 2. Exact `Part B` 1-Box Exemplar & 1-Click Find-All across all category groups in `val2017[:500]`
        anns = [a for a in coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[img_id])) if not a.get("iscrowd", 0)]
        cat_insts: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = {}
        for a in anns:
            m = decode_any_coco_seg(a.get("segmentation"), h, w)
            if m is None or int(m.sum()) < 36:
                continue
            bx, by, bw, bh = a["bbox"]
            if bw < 4 or bh < 4:
                continue
            cat_insts.setdefault(a["category_id"], []).append((int(m.sum()), m, np.array([bx, by, bx + bw, by + bh], dtype=np.float32)))

        sx, sy = float(nw) / max(1, w), float(nh) / max(1, h)
        if cat_insts:
            def _to_cxcywh_lb(b_xyxy: np.ndarray) -> list[float]:
                x1n, x2n = (float(b_xyxy[0]) * sx) / s_f, (float(b_xyxy[2]) * sx) / s_f
                y1n, y2n = (float(b_xyxy[1]) * sy) / s_f, (float(b_xyxy[3]) * sy) / s_f
                return [0.5 * (x1n + x2n), 0.5 * (y1n + y2n), max(1e-4, x2n - x1n), max(1e-4, y2n - y1n)]

            cat_records = []
            box_batch_list = []
            for _, inst_list in cat_insts.items():
                inst_list.sort(key=lambda z: z[0], reverse=True)
                _, seed_gt, seed_xyxy = inst_list[0]
                gt_union = np.logical_or.reduce([z[1] for z in inst_list])
                is_multi = len(inst_list) >= 2
                gt_others = np.logical_or.reduce([z[1] for z in inst_list[1:]]) if is_multi else None

                c_pt, c_lb = InteractiveClicker(seed_gt).make_next_click(None)
                p1_lb = torch.tensor([[[float(c_pt[0, 0]) * sx, float(c_pt[0, 1]) * sy]]], device=device, dtype=torch.float32)
                l1_lb = torch.tensor([[int(c_lb[0])]], device=device, dtype=torch.int64)
                with torch.inference_mode(), _autocast(device, amp_dtype):
                    m1_c, i1_c = model.decode_interactive(emb2, hr_feats, points=(p1_lb, l1_lb), multimask_output=True)
                best_c = int(i1_c[0].argmax().item())
                m_stu_seed = unpad_mask_logits(m1_c[0, best_c : best_c + 1], nh, nw, h, w, img_size=model.img_size)[0]
                b_stu_seed = mask_to_bbox_xyxy(m_stu_seed)
                if b_stu_seed is None:
                    x0, y0 = float(c_pt[0, 0]), float(c_pt[0, 1])
                    b_stu_seed = np.array([max(0.0, x0 - 8.0), max(0.0, y0 - 8.0), min(float(w), x0 + 8.0), min(float(h), y0 + 8.0)], dtype=np.float32)

                box_batch_list.append(_to_cxcywh_lb(seed_xyxy))
                box_batch_list.append(_to_cxcywh_lb(b_stu_seed))
                cat_records.append((seed_gt, gt_union, is_multi, gt_others, m_stu_seed))

            ex_unions: list[tuple[np.ndarray, np.ndarray]] = []
            with torch.inference_mode(), _autocast(device, amp_dtype):
                for s_ex in range(0, len(box_batch_list), chunk_sz):
                    b_chunk = box_batch_list[s_ex : s_ex + chunk_sz]
                    n_ex = len(b_chunk)
                    ex_c = torch.tensor([b_chunk], device=device, dtype=torch.float32)
                    oe_chunk, _ = model.forward_grounding(
                        [cfpn[-1]],
                        vf.expand(-1, n_ex, -1),
                        vm.expand(n_ex, -1),
                        valid_hw56=hw56,
                        boxes_cxcywh=ex_c,
                        box_labels=torch.ones((1, n_ex), dtype=torch.long, device=device),
                    )
                    _, _, pe_chunk, bxe_chunk = unpack_grounding_outputs(oe_chunk)
                    pos_bi = [bi for bi in range(n_ex) if bool((pe_chunk[bi] > 0.35).any().item())]
                    seg_by_bi: dict[int, torch.Tensor] = {}
                    if pos_bi:
                        seg_ex = model.decode_concept_masks(cfpn, oe_chunk, prompt_indices=pos_bi)["pred_masks"]
                        for li, bi in enumerate(pos_bi):
                            seg_by_bi[bi] = seg_ex[li]
                    for bi in range(n_ex):
                        if bi not in seg_by_bi:
                            z = np.zeros((h, w), dtype=bool)
                            ex_unions.append((z, z))
                            continue
                        pr_p = pe_chunk[bi]
                        k_i = torch.nonzero(pr_p > 0.35, as_tuple=False).squeeze(-1)
                        if len(k_i) > t25_cap:
                            k_i = k_i[torch.topk(pr_p[k_i], t25_cap).indices]
                        logits_ex = seg_by_bi[bi][k_i]
                        if use_postproc:
                            hm_e, wm_e = logits_ex.shape[-2], logits_ex.shape[-1]
                            vh_e = max(1, min(hm_e, int(round(nh * hm_e / s_f))))
                            vw_e = max(1, min(wm_e, int(round(nw * wm_e / s_f))))
                            logits_ex, keep_e = apply_box_prior_and_nms(
                                logits_ex,
                                bxe_chunk[bi, k_i],
                                pr_p[k_i],
                                box_dilate=box_mask_dilate,
                                outside_penalty=eff_penalty,
                                nms_iou=mask_nms_iou,
                                valid_hw=(vh_e, vw_e),
                                boxes_normalized=True,
                            )
                            k_i = k_i[keep_e]
                            if len(k_i) > 25:
                                top25_e = torch.topk(pr_p[k_i], 25).indices
                                k_i = k_i[top25_e]
                                logits_ex = logits_ex[top25_e]
                        mb = unpad_mask_logits(logits_ex, nh, nw, h, w, img_size=model.img_size)
                        sc_i = pr_p[k_i].cpu().numpy()
                        u35 = mb.any(axis=0)
                        u50 = mb[sc_i > 0.50].any(axis=0) if (sc_i > 0.50).any() else np.zeros((h, w), dtype=bool)
                        ex_unions.append((u50, u35))

            for ci, (seed_gt, gt_union, is_multi, gt_others, m_stu_seed) in enumerate(cat_records):
                ex_u50, ex_u35 = ex_unions[2 * ci]
                cf_u50_raw, cf_u35_raw = ex_unions[2 * ci + 1]
                for tau, u_ex, u_cf in ((0.50, ex_u50, np.logical_or(cf_u50_raw, m_stu_seed)), (0.35, ex_u35, np.logical_or(cf_u35_raw, m_stu_seed))):
                    for st_d, pm_u in ((ex_stats[tau], u_ex), (cfa_stats[tau], u_cf)):
                        st_d["all"].append(compute_iou(pm_u, gt_union))
                        if is_multi and gt_others is not None and gt_others.any():
                            st_d["multi"].append(compute_iou(pm_u, gt_union))
                            ns = compute_iou(pm_u & (~seed_gt), gt_others)
                            st_d["non_seed"].append(ns)
                            st_d["rec50"].append(100.0 if ns >= 50.0 else 0.0)

    def _pack_ex(st: dict) -> dict:
        return {
            f"t{tau:.2f}": {
                "num_prompts": len(d["all"]),
                "all_union_mIoU": round(float(np.mean(d["all"])), 2) if d["all"] else 0.0,
                "multi_union_mIoU": round(float(np.mean(d["multi"])), 2) if d["multi"] else 0.0,
                "non_seed_discovery_mIoU": round(float(np.mean(d["non_seed"])), 2) if d["non_seed"] else 0.0,
                "non_seed_R50": round(float(np.mean(d["rec50"])), 2) if d["rec50"] else 0.0,
            }
            for tau, d in st.items()
        }

    ex_out = _pack_ex(ex_stats)
    cfa_out = _pack_ex(cfa_stats)
    out_concept: dict[str, Any] = {
        "det": run_coco_eval(coco_gt, det_t25, "bbox", img_ids),
        "seg": run_coco_eval(coco_gt, seg_t25, "segm", img_ids),
        "det_ranked_top100": run_coco_eval(coco_gt, det_ranked, "bbox", img_ids),
        "seg_ranked_top100": run_coco_eval(coco_gt, seg_ranked, "segm", img_ids),
        "seg_ranked_top100_rescored": run_coco_eval(coco_gt, seg_ranked_rescored, "segm", img_ids),
        "exemplar_500": ex_out,
        "one_click_findall_500": cfa_out,
        "exemplar_mIoU_t50": ex_out["t0.50"]["all_union_mIoU"],
        "one_click_findall_mIoU_t50": cfa_out["t0.50"]["all_union_mIoU"],
    }
    if rescore_pow > 0.0:
        out_concept["seg_rescored"] = run_coco_eval(coco_gt, seg_t25_rescored, "segm", img_ids)
    return out_concept


def eval_lvis_subset(
    model: SAM3StudentModel,
    data_dir: Path,
    reader: LazyZipReader,
    tokenizer,
    device: str,
    amp_dtype: torch.dtype,
    prompt_chunk: int | None = None,
    box_mask_gate: bool = False,
    box_mask_dilate: float = 0.10,
    box_mask_penalty: float = 4.0,
) -> dict[str, Any]:
    """Exact `lvis_v1_val2017_300img` (`Random(42)` stratified 300 imgs, `1,253` queries) segmentation mask union mIoU."""
    chunk_sz = resolve_prompt_chunk(device, prompt_chunk)
    s_f = float(model.img_size)
    do_gate = bool(box_mask_gate) and (float(box_mask_penalty) > 0.0)
    lvis_path = data_dir / "datasets" / "annotations" / "lvis_v1_val.json"
    val_zip_path = data_dir / "datasets" / "val2017.zip"
    if not lvis_path.exists() or not val_zip_path.exists():
        return {}
    lvis = json.loads(lvis_path.read_text())
    va_names = set(zipfile.ZipFile(val_zip_path).namelist())
    cat_meta = {c["id"]: {"prompt": c["name"].replace("_", " "), "freq": c["frequency"]} for c in lvis["categories"]}
    im2anns: dict[int, list[dict]] = defaultdict(list)
    for a in lvis["annotations"]:
        im2anns[a["image_id"]].append(a)

    valid_imgs, has_rare = [], []
    for im in lvis["images"]:
        fn = "val2017/" + im["coco_url"].split("/")[-1]
        if fn in va_names and im["id"] in im2anns:
            if any(cat_meta[a["category_id"]]["freq"] == "r" for a in im2anns[im["id"]]):
                has_rare.append((im, fn))
            else:
                valid_imgs.append((im, fn))

    rng = random.Random(42)
    rng.shuffle(has_rare)
    rng.shuffle(valid_imgs)
    eval_imgs = (has_rare[:150] + valid_imgs[: (300 - min(150, len(has_rare)))])[:300]

    needed_cids = sorted({a["category_id"] for im, _ in eval_imgs for a in im2anns[im["id"]]})
    txt_map: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.inference_mode(), _autocast(device, amp_dtype):
        for s in range(0, len(needed_cids), 64):
            c_sub = needed_cids[s : s + 64]
            tok = tokenizer([cat_meta[c]["prompt"] for c in c_sub], context_length=32).to(device)
            lf, lm = model.text_encoder.forward_tokens(tok)
            for j, c in enumerate(c_sub):
                txt_map[c] = (lf[:, j : j + 1], lm[j : j + 1])

    stats = {tau: {"all": [], "r": [], "c": [], "f": [], "rec50": []} for tau in (0.35, 0.50)}
    for im, fn in eval_imgs:
        rgb = reader.read_rgb(fn)
        h, w = rgb.shape[:2]
        cat_gt: dict[int, np.ndarray] = {}
        for a in im2anns[im["id"]]:
            m = decode_any_coco_seg(a.get("segmentation"), h, w)
            if m is not None and m.any():
                cid = a["category_id"]
                cat_gt[cid] = m if cid not in cat_gt else (cat_gt[cid] | m)
        if not cat_gt:
            continue
        cids_im = sorted(cat_gt.keys())
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=model.img_size)
        x_s = x_s.unsqueeze(0).to(device)
        hw56 = [(max(1, round(nh / 16.0)), max(1, round(nw / 16.0)))]
        with torch.inference_mode(), _autocast(device, amp_dtype):
            cfpn, _, _ = model.encode_vision(x_s)
            for s in range(0, len(cids_im), chunk_sz):
                c_chunk = cids_im[s : s + chunk_sz]
                lf_im = torch.cat([txt_map[c][0] for c in c_chunk], dim=1)
                lm_im = torch.cat([txt_map[c][1] for c in c_chunk], dim=0)
                out, _ = model.forward_grounding([cfpn[-1]], lf_im, lm_im, valid_hw56=hw56)
                _, _, probs, boxes_norm = unpack_grounding_outputs(out)
                pos_bi = [bi for bi in range(len(c_chunk)) if bool((probs[bi] > 0.35).any().item())]
                seg_by_bi: dict[int, torch.Tensor] = {}
                if pos_bi:
                    seg_out = model.decode_concept_masks(cfpn, out, prompt_indices=pos_bi)["pred_masks"]
                    for li, bi in enumerate(pos_bi):
                        seg_by_bi[bi] = seg_out[li]

                for bi, cid in enumerate(c_chunk):
                    gt_u = cat_gt[cid]
                    fr = cat_meta[cid]["freq"]
                    if bi in seg_by_bi:
                        k_i = torch.nonzero(probs[bi] > 0.35, as_tuple=False).squeeze(-1)
                        if len(k_i) > 25:
                            k_i = k_i[torch.topk(probs[bi, k_i], 25).indices]
                        logits_k = seg_by_bi[bi][k_i]
                        if do_gate:
                            hm_l, wm_l = int(logits_k.shape[-2]), int(logits_k.shape[-1])
                            vh_l = max(1, min(hm_l, int(round(nh * hm_l / s_f))))
                            vw_l = max(1, min(wm_l, int(round(nw * wm_l / s_f))))
                            logits_k, _ = apply_box_prior_and_nms(
                                logits_k,
                                boxes_norm[bi, k_i],
                                probs[bi, k_i],
                                box_dilate=box_mask_dilate,
                                outside_penalty=box_mask_penalty,
                                nms_iou=0.0,
                                valid_hw=(vh_l, vw_l),
                                boxes_normalized=True,
                            )
                        mb = unpad_mask_logits(logits_k, nh, nw, h, w, img_size=model.img_size)
                        sc_i = probs[bi, k_i].cpu().numpy()
                        u35 = mb.any(axis=0)
                        u50 = mb[sc_i > 0.50].any(axis=0) if (sc_i > 0.50).any() else np.zeros((h, w), dtype=bool)
                    else:
                        u35 = np.zeros((h, w), dtype=bool)
                        u50 = u35
                    for tau, um in ((0.35, u35), (0.50, u50)):
                        iou_v = compute_iou(um, gt_u)
                        stats[tau]["all"].append(iou_v)
                        stats[tau][fr].append(iou_v)
                        stats[tau]["rec50"].append(100.0 if iou_v >= 50.0 else 0.0)

    return {
        f"t{tau:.2f}": {
            "overall_mIoU": round(float(np.mean(d["all"])), 2) if d["all"] else 0.0,
            "rare_mIoU": round(float(np.mean(d["r"])), 2) if d["r"] else 0.0,
            "common_mIoU": round(float(np.mean(d["c"])), 2) if d["c"] else 0.0,
            "frequent_mIoU": round(float(np.mean(d["f"])), 2) if d["f"] else 0.0,
            "recall_at_50": round(float(np.mean(d["rec50"])), 2) if d["rec50"] else 0.0,
            "counts": {"all": len(d["all"]), "r": len(d["r"]), "c": len(d["c"]), "f": len(d["f"])},
        }
        for tau, d in stats.items()
    }


def eval_refcoco(
    model: SAM3StudentModel,
    data_dir: Path,
    tokenizer,
    device: str,
    amp_dtype: torch.dtype,
    max_refs: int = 500,
    prompt_chunk: int | None = None,
    box_mask_gate: bool = False,
    box_mask_dilate: float = 0.10,
    box_mask_penalty: float = 4.0,
) -> dict[str, Any]:
    """Exact `refcoco_val_500refs` (`Random(42)` shuffled 500 val refs) segmentation mask `top1_mIoU`, `cIoU`, `Pr50`."""
    chunk_sz = resolve_prompt_chunk(device, prompt_chunk)
    s_f = float(model.img_size)
    do_gate = bool(box_mask_gate) and (float(box_mask_penalty) > 0.0)
    rp = data_dir / "datasets" / "refcoco" / "refcoco" / "refs(unc).p"
    inst_p = data_dir / "datasets" / "refcoco" / "refcoco" / "instances.json"
    tr_zip = data_dir / "datasets" / "train2017.zip"
    if not rp.exists() or not inst_p.exists() or not tr_zip.exists():
        return {}
    with open(rp, "rb") as f:
        refs = pickle.load(f)
    ref_inst = json.loads(inst_p.read_text())
    ann_by_id = {a["id"]: a for a in ref_inst["annotations"]}
    tr_reader = LazyZipReader(str(tr_zip))

    val_refs = [r for r in refs if r["split"] == "val" and r["ann_id"] in ann_by_id and r.get("sentences")]
    random.Random(42).shuffle(val_refs)
    eval_refs = val_refs[:max_refs]
    refs_by_img: dict[int, list[tuple[str, dict]]] = defaultdict(list)
    for r in eval_refs:
        refs_by_img[r["image_id"]].append((r["sentences"][0]["sent"].strip().lower(), ann_by_id[r["ann_id"]]))

    top1_ious, u35_ious = [], []
    top1_inter, top1_union = 0.0, 0.0
    for img_id, q_list in refs_by_img.items():
        rgb = tr_reader.read_rgb(f"train2017/{img_id:012d}.jpg")
        h, w = rgb.shape[:2]
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=model.img_size)
        x_s = x_s.unsqueeze(0).to(device)
        hw56 = [(max(1, round(nh / 16.0)), max(1, round(nw / 16.0)))]
        with torch.inference_mode(), _autocast(device, amp_dtype):
            cfpn, _, _ = model.encode_vision(x_s)
            for s in range(0, len(q_list), chunk_sz):
                q_chunk = q_list[s : s + chunk_sz]
                sents = [q[0] for q in q_chunk]
                gts = [decode_any_coco_seg(q[1].get("segmentation"), h, w) for q in q_chunk]
                tok = tokenizer(sents, context_length=32).to(device)
                lf, lm = model.text_encoder.forward_tokens(tok)
                out, _ = model.forward_grounding([cfpn[-1]], lf, lm, valid_hw56=hw56)
                _, _, probs, boxes_norm = unpack_grounding_outputs(out)
                valid_bi = [bi for bi, gm in enumerate(gts) if gm is not None and gm.any()]
                if not valid_bi:
                    continue
                seg_out = model.decode_concept_masks(cfpn, out, prompt_indices=valid_bi)["pred_masks"]
                hm_r, wm_r = int(seg_out.shape[-2]), int(seg_out.shape[-1])
                vh_r = max(1, min(hm_r, int(round(nh * hm_r / s_f))))
                vw_r = max(1, min(wm_r, int(round(nw * wm_r / s_f))))
                for li, bi in enumerate(valid_bi):
                    gt_m = gts[bi]
                    top_i = int(probs[bi].argmax().item())
                    k35_idx = torch.nonzero(probs[bi] > 0.35, as_tuple=False).squeeze(-1)
                    if len(k35_idx) > 15:
                        k35_idx = k35_idx[torch.topk(probs[bi, k35_idx], 15).indices]
                    q_ids = sorted(set(k35_idx.tolist()) | {top_i})
                    q_t = torch.tensor(q_ids, device=device, dtype=torch.long)
                    logits_q = seg_out[li, q_t]
                    if do_gate:
                        logits_q, _ = apply_box_prior_and_nms(
                            logits_q,
                            boxes_norm[bi, q_t],
                            probs[bi, q_t],
                            box_dilate=box_mask_dilate,
                            outside_penalty=box_mask_penalty,
                            nms_iou=0.0,
                            valid_hw=(vh_r, vw_r),
                            boxes_normalized=True,
                        )
                    mb = unpad_mask_logits(logits_q, nh, nw, h, w, img_size=model.img_size)
                    top_pos = q_ids.index(top_i)
                    m_top = mb[top_pos]
                    sc_sub = probs[bi, q_t].cpu().numpy()
                    m_u35 = mb[sc_sub > 0.35].any(axis=0) if (sc_sub > 0.35).any() else m_top
                    top1_ious.append(compute_iou(m_top, gt_m))
                    top1_inter += float(np.logical_and(m_top, gt_m).sum())
                    top1_union += float(np.logical_or(m_top, gt_m).sum())
                    u35_ious.append(compute_iou(m_u35, gt_m))

    return {
        "num_refs": len(top1_ious),
        "top1_mIoU": round(float(np.mean(top1_ious)), 2) if top1_ious else 0.0,
        "top1_cIoU": round(100.0 * top1_inter / max(1.0, top1_union), 2),
        "top1_Pr50": round(float(np.mean([100.0 if v >= 50.0 else 0.0 for v in top1_ious])), 2) if top1_ious else 0.0,
        "union_t35_mIoU": round(float(np.mean(u35_ious)), 2) if u35_ious else 0.0,
    }


def eval_saco_split(
    model: SAM3StudentModel,
    tokenizer,
    saco_dir: Path,
    split_name: str,
    img_subdir: str,
    device: str,
    amp_dtype: torch.dtype,
    score_cutoff: float = 0.25,
    eval_thresholds: tuple[float, ...] = (0.50,),
    prompt_chunk: int | None = None,
    box_mask_gate: bool = False,
    box_mask_dilate: float = 0.10,
    box_mask_penalty: float = 4.0,
    mask_nms_iou: float = 0.0,
    rescore_pow: float = 0.25,
) -> dict[str, Any]:
    from sam3.eval.cgf1_eval import CGF1Evaluator

    chunk_sz = resolve_prompt_chunk(device, prompt_chunk)
    use_postproc = bool(box_mask_gate) or (float(mask_nms_iou) > 0.0)
    eff_penalty = float(box_mask_penalty) if box_mask_gate else 0.0
    pre_cap = 50 if float(mask_nms_iou) > 0.0 else 25
    s_f = float(model.img_size)
    gt_paths = [str(saco_dir / "annotations" / f"{split_name}_{t}.json") for t in ("a", "b", "c")]
    gt_a = json.loads(Path(gt_paths[0]).read_text())
    by_file: dict[str, list[dict]] = defaultdict(list)
    for im in gt_a["images"]:
        by_file[im["file_name"]].append(im)

    img_root = saco_dir / "images" / img_subdir
    preds: list[dict] = []
    preds_rescored: list[dict] = []
    txt_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_txt(phrases: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        missing = [p for p in dict.fromkeys(phrases) if p not in txt_cache]
        if missing:
            tok = tokenizer(missing, context_length=32).to(device)
            sf, sm = model.text_encoder.forward_tokens(tok)
            for i, p in enumerate(missing):
                txt_cache[p] = (sf[:, i : i + 1], sm[i : i + 1])
        return torch.cat([txt_cache[p][0] for p in phrases], dim=1), torch.cat([txt_cache[p][1] for p in phrases], dim=0)

    for fname, entries in by_file.items():
        img_path = img_root / fname
        if not img_path.exists():
            continue
        rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=model.img_size)
        x_s = x_s.unsqueeze(0).to(device)
        hw56 = [(max(1, round(nh / 16.0)), max(1, round(nw / 16.0)))]
        with torch.inference_mode(), _autocast(device, amp_dtype):
            cfpn, _, _ = model.encode_vision(x_s)
            for s in range(0, len(entries), chunk_sz):
                chunk = entries[s : s + chunk_sz]
                lf, lm = _get_txt([e["text_input"] for e in chunk])
                out, _ = model.forward_grounding([cfpn[-1]], lf, lm, valid_hw56=hw56)
                _, _, probs, boxes_norm = unpack_grounding_outputs(out)
                pos_bi = [bi for bi in range(len(chunk)) if bool((probs[bi] >= score_cutoff).any().item())]
                if not pos_bi:
                    continue
                seg_out = model.decode_concept_masks(cfpn, out, prompt_indices=pos_bi)["pred_masks"]
                hm, wm = seg_out.shape[-2], seg_out.shape[-1]
                vh_m = max(1, min(hm, int(round(nh * hm / s_f))))
                vw_m = max(1, min(wm, int(round(nw * wm / s_f))))
                for li, bi in enumerate(pos_bi):
                    entry = chunk[bi]
                    eh, ew = int(entry["height"]), int(entry["width"])
                    k_idx = torch.nonzero(probs[bi] >= score_cutoff, as_tuple=False).squeeze(-1)
                    if len(k_idx) > pre_cap:
                        k_idx = k_idx[torch.topk(probs[bi, k_idx], pre_cap).indices]
                    logits_k = seg_out[li, k_idx]
                    if use_postproc:
                        logits_k, keep_k = apply_box_prior_and_nms(
                            logits_k,
                            boxes_norm[bi, k_idx],
                            probs[bi, k_idx],
                            box_dilate=box_mask_dilate,
                            outside_penalty=eff_penalty,
                            nms_iou=mask_nms_iou,
                            valid_hw=(vh_m, vw_m),
                            boxes_normalized=True,
                        )
                        k_idx = k_idx[keep_k]
                        if len(k_idx) > 25:
                            top25_k = torch.topk(probs[bi, k_idx], 25).indices
                            k_idx = k_idx[top25_k]
                            logits_k = logits_k[top25_k]
                    masks_bin = unpad_mask_logits(logits_k, nh, nw, eh, ew, img_size=model.img_size)
                    for j, qi in enumerate(k_idx.tolist()):
                        rle = _encode_mask_rle(masks_bin[j])
                        bbox_xywh = [float(v) for v in mask_utils.toBbox(rle).tolist()]
                        raw_sc = float(probs[bi, qi].item())
                        preds.append({
                            "image_id": entry["id"],
                            "category_id": 1,
                            "bbox": bbox_xywh,
                            "segmentation": rle,
                            "score": raw_sc,
                        })
                        if rescore_pow > 0.0:
                            preds_rescored.append({
                                "image_id": entry["id"],
                                "category_id": 1,
                                "bbox": bbox_xywh,
                                "segmentation": rle,
                                "score": compute_mask_rescored_confidence(
                                    raw_sc, logits_k[j, :vh_m, :vw_m], power=rescore_pow
                                ),
                            })

    ev = CGF1Evaluator(gt_path=gt_paths, iou_type="segm", verbose=False)

    def _eval_by_thr(pred_list: list[dict]) -> dict[str, dict[str, float]]:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
            json.dump(pred_list, tf)
            pred_file = tf.name
        try:
            res_map: dict[str, dict[str, float]] = {}
            for thr in eval_thresholds:
                for ce in ev.coco_evals:
                    ce.threshold = float(thr)
                res = ev.evaluate(pred_file)
                res_map[f"t{thr:.2f}"] = {
                    "cgF1": round(res.get("cgF1_eval_segm_cgF1", 0.0) * 100.0, 2),
                    "cgF1_50": round(res.get("cgF1_eval_segm_cgF1@0.5", 0.0) * 100.0, 2),
                    "pos_micro_F1": round(res.get("cgF1_eval_segm_positive_micro_F1", 0.0) * 100.0, 2),
                    "pos_macro_F1": round(res.get("cgF1_eval_segm_positive_macro_F1", 0.0) * 100.0, 2),
                    "IL_MCC": round(res.get("cgF1_eval_segm_IL_MCC", 0.0) * 100.0, 2),
                    "IL_FPR": round(res.get("cgF1_eval_segm_IL_FPR", 0.0) * 100.0, 2),
                }
            return res_map
        finally:
            os.unlink(pred_file)

    by_thr = _eval_by_thr(preds)
    t50 = by_thr.get("t0.50", next(iter(by_thr.values())))
    out_s: dict[str, Any] = {"n_unique_imgs": len(by_file), "n_pairs": len(gt_a["images"]), "n_preds": len(preds), **t50}
    if len(by_thr) > 1:
        out_s["by_threshold"] = by_thr
    if rescore_pow > 0.0:
        by_thr_r = _eval_by_thr(preds_rescored)
        t50_r = by_thr_r.get("t0.50", next(iter(by_thr_r.values())))
        resc_s: dict[str, Any] = dict(t50_r)
        if len(by_thr_r) > 1:
            resc_s["by_threshold"] = by_thr_r
        out_s["rescored"] = resc_s
    return out_s


def bench_latency(model: SAM3StudentModel, tokenizer, device: str, amp_dtype: torch.dtype, runs: int = 25) -> dict[str, Any]:
    x = torch.randn(1, 3, model.img_size, model.img_size, device=device)
    tok = tokenizer(["person"], context_length=32).to(device)
    mid = float(model.img_size) * 0.5
    pt = (torch.tensor([[[mid, mid]]], device=device), torch.ones((1, 1), device=device, dtype=torch.int64))
    hw56 = [(max(1, round(model.grid_size * 0.75)), model.grid_size)]

    def _sync():
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode(), _autocast(device, amp_dtype):
        for _ in range(5):
            cfpn, emb2, hrs = model.encode_vision(x)
            lf, lm = model.text_encoder.forward_tokens(tok)
            out, _ = model.forward_grounding([cfpn[-1]], lf, lm, valid_hw56=hw56)
            model.decode_concept_masks(cfpn, out, prompt_indices=[0])
            model.decode_interactive(emb2, hrs, points=pt, multimask_output=True)
        _sync()

        def _t(fn):
            t0 = time.perf_counter()
            for _ in range(runs):
                fn()
            _sync()
            return round((time.perf_counter() - t0) * 1000.0 / runs, 2)

        t_vis_int = _t(lambda: model.encode_vision_interactive(x))
        t_vis = _t(lambda: model.encode_vision(x))
        t_vis_concept = _t(lambda: model.encode_vision_concept(x)) if hasattr(model, "encode_vision_concept") else t_vis
        t_txt = _t(lambda: model.text_encoder.forward_tokens(tok))
        t_grd = _t(lambda: model.forward_grounding([cfpn[-1]], lf, lm, valid_hw56=hw56))
        t_cseg = _t(lambda: model.decode_concept_masks(cfpn, out, prompt_indices=[0]))
        t_idec = _t(lambda: model.decode_interactive(emb2, hrs, points=pt, multimask_output=True))
        # UniversalSegmentationHead decodes ALL 200 queries in O(1); slice K=1..100 to verify constant latency!
        many_obj = {f"K={k}": _t(lambda k=k: model.decode_concept_masks(cfpn, out, prompt_indices=[0])["pred_masks"][:, :k]) for k in (1, 10, 50, 100)}

    return {
        "device": torch.cuda.get_device_name(0) if device == "cuda" else device,
        "amp_dtype": str(amp_dtype).replace("torch.", ""),
        "backbone": getattr(model, "backbone_name", "efficientvit_l1"),
        "neck_variant": getattr(model, "neck_variant", "dual"),
        "detr_layers": f"{getattr(model, 'num_enc_layers', 6)}E/{getattr(model, 'num_dec_layers', 6)}D",
        "encode_vision_interactive_ms": t_vis_int,
        "encode_vision_concept_ms": t_vis_concept,
        "encode_vision_full_ms": t_vis,
        "text_encoder_ms": t_txt,
        "detr_grounding_ms": t_grd,
        "concept_seg_head_200q_ms": t_cseg,
        "interactive_decoder_ms": t_idec,
        "many_object_concept_mask_ms": many_obj,
        "interactive_total_ms": round(t_vis_int + t_idec, 2),
        "concept_only_total_ms": round(t_vis_concept + t_txt + t_grd + t_cseg, 2),
        "text_total_ms": round(t_vis + t_txt + t_grd + t_cseg, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if device == "cuda" else 0.0,
    }


def run_dev_eval(
    model: SAM3StudentModel,
    tokenizer,
    data_dir: Path,
    saco_dir: Path,
    device: str,
    amp_dtype: torch.dtype,
    prompt_chunk: int | None = None,
    box_mask_gate: bool = False,
    box_mask_dilate: float = 0.10,
    box_mask_penalty: float = 4.0,
    mask_nms_iou: float = 0.0,
    rescore_pow: float = 0.25,
) -> dict[str, Any]:
    chunk_sz = resolve_prompt_chunk(device, prompt_chunk)
    use_postproc = bool(box_mask_gate) or (float(mask_nms_iou) > 0.0)
    coco_gt = COCO(str(data_dir / "datasets" / "annotations" / "instances_val2017.json"))
    cats = coco_gt.loadCats(coco_gt.getCatIds())
    cat_names = [c["name"] for c in cats]
    cat_by_id = {c["id"]: c["name"] for c in cats}
    all_ids = sorted(coco_gt.getImgIds())
    test_500_files = {coco_gt.loadImgs([i])[0]["file_name"] for i in all_ids[:500]}
    dev_ids = all_ids[4500:4600]
    assert set(dev_ids).isdisjoint(set(all_ids[:500])), "dev_ids must be strictly disjoint from COCO-500 test split"
    reader = LazyZipReader(str(data_dir / "datasets" / "val2017.zip"))

    with torch.inference_mode(), _autocast(device, amp_dtype):
        sf_all, sm_all = model.text_encoder.forward_tokens(tokenizer(cat_names, context_length=32).to(device))
        vf, vm = model.encode_visual_prompt(tokenizer)
        vf, vm = vf.to(device), vm.to(device)

    rng = random.Random(77)
    pos_ious, pos_hit50, pos_pres, neg_fp35, neg_pres, ex_ious = [], [], [], [], [], []
    det_ranked, seg_ranked, seg_ranked_rescored = [], [], []
    s_f = float(model.img_size)

    for img_id in dev_ids:
        im_info = coco_gt.loadImgs([img_id])[0]
        anns = [a for a in coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[img_id])) if a.get("iscrowd", 0) == 0]
        if not anns:
            continue
        gt_by_cat: dict[str, list[dict]] = defaultdict(list)
        for a in anns:
            gt_by_cat[cat_by_id[a["category_id"]]].append(a)
        pos_cats = list(gt_by_cat.keys())[:3]
        neg_cats = rng.sample([c for c in cat_names if c not in gt_by_cat], k=3)
        rgb = reader.read_rgb(f"val2017/{im_info['file_name']}")
        h, w = rgb.shape[:2]
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=model.img_size)
        x_s = x_s.unsqueeze(0).to(device)
        hw56 = [(max(1, round(nh / 16.0)), max(1, round(nw / 16.0)))]

        img_cand = []
        chunk_outs = []
        with torch.inference_mode(), _autocast(device, amp_dtype):
            cfpn, _, _ = model.encode_vision(x_s)
            for s in range(0, len(cats), chunk_sz):
                e = min(len(cats), s + chunk_sz)
                out, _ = model.forward_grounding([cfpn[-1]], sf_all[:, s:e], sm_all[s:e], valid_hw56=hw56)
                pres, _, probs, bx = unpack_grounding_outputs(out)
                chunk_outs.append((s, out, probs, bx))
                for bi in range(e - s):
                    p_idx = s + bi
                    cname, cid = cats[p_idx]["name"], cats[p_idx]["id"]
                    top_v, top_i = torch.topk(probs[bi], k=20)
                    b_top = boxes_lb_to_orig_xyxy(bx[bi, top_i], nh, nw, h, w, img_size=model.img_size)
                    for j in range(20):
                        x1, y1, x2, y2 = b_top[j].tolist()
                        img_cand.append((float(top_v[j].item()), p_idx, int(top_i[j].item()), cid, [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]))
                    if cname in pos_cats:
                        k = probs[bi] > 0.35
                        b_k = boxes_lb_to_orig_xyxy(bx[bi, k], nh, nw, h, w, img_size=model.img_size) if k.any() else np.zeros((0, 4))
                        iou = float(boxes_xyxy_to_gt_ious(b_k, [a["bbox"] for a in gt_by_cat[cname]]).max()) if len(b_k) > 0 else 0.0
                        pos_ious.append(iou)
                        pos_hit50.append(1.0 if iou >= 0.5 else 0.0)
                        pos_pres.append(float(pres[bi].item()))
                    elif cname in neg_cats:
                        neg_fp35.append(1.0 if (probs[bi] > 0.35).any().item() else 0.0)
                        neg_pres.append(float(pres[bi].item()))

            img_cand.sort(key=lambda z: z[0], reverse=True)
            for sc, _, _, cid, bbox in img_cand[:100]:
                det_ranked.append({"image_id": img_id, "category_id": cid, "bbox": bbox, "score": sc})

            cand_pool = img_cand[: (200 if float(mask_nms_iou) > 0.0 else 100)]
            need_by_chunk: dict[int, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
            for _, p_idx, q_idx, _, _ in cand_pool:
                need_by_chunk[p_idx // chunk_sz][p_idx % chunk_sz].add(q_idx)

            rle_map: dict[tuple[int, int], dict] = {}
            rescored_map: dict[tuple[int, int], float] = {}
            kept_pairs: set[tuple[int, int]] = set()
            eff_penalty = float(box_mask_penalty) if box_mask_gate else 0.0
            for ci_idx, (s_off, out_c, probs_c, boxes_c) in enumerate(chunk_outs):
                if ci_idx not in need_by_chunk:
                    continue
                loc_bis = sorted(need_by_chunk[ci_idx].keys())
                seg_c = model.decode_concept_masks(cfpn, out_c, prompt_indices=loc_bis)["pred_masks"]
                hm, wm = seg_c.shape[-2], seg_c.shape[-1]
                vh_m = max(1, min(hm, int(round(nh * hm / s_f))))
                vw_m = max(1, min(wm, int(round(nw * wm / s_f))))
                for li, loc_bi in enumerate(loc_bis):
                    p_idx = s_off + loc_bi
                    qs = sorted(need_by_chunk[ci_idx][loc_bi])
                    q_t = torch.tensor(qs, dtype=torch.long, device=device)
                    logits_q = seg_c[li, q_t]
                    if use_postproc:
                        logits_q, keep_local = apply_box_prior_and_nms(
                            logits_q,
                            boxes_c[loc_bi, q_t],
                            probs_c[loc_bi, q_t],
                            box_dilate=box_mask_dilate,
                            outside_penalty=eff_penalty,
                            nms_iou=mask_nms_iou,
                            valid_hw=(vh_m, vw_m),
                            boxes_normalized=True,
                        )
                        q_t = q_t[keep_local]
                        qs = q_t.tolist()
                    mb = unpad_mask_logits(logits_q, nh, nw, h, w, img_size=model.img_size)
                    for j, qi in enumerate(qs):
                        kept_pairs.add((p_idx, qi))
                        rle_map[(p_idx, qi)] = _encode_mask_rle(mb[j])
                        rescored_map[(p_idx, qi)] = compute_mask_rescored_confidence(
                            float(probs_c[loc_bi, qi].item()), logits_q[j, :vh_m, :vw_m], power=rescore_pow
                        )
            seg_top100 = [z for z in cand_pool if (z[1], z[2]) in kept_pairs][:100] if float(mask_nms_iou) > 0.0 else img_cand[:100]
            for sc, p_idx, q_idx, cid, _ in seg_top100:
                rle = rle_map[(p_idx, q_idx)]
                seg_ranked.append({"image_id": img_id, "category_id": cid, "segmentation": rle, "score": sc})
                seg_ranked_rescored.append({"image_id": img_id, "category_id": cid, "segmentation": rle, "score": rescored_map[(p_idx, q_idx)]})

            a0 = anns[0]
            sx, sy = float(nw) / max(1, w), float(nh) / max(1, h)
            gx, gy, gw, gh = a0["bbox"]
            ex_box = torch.tensor([[[(gx + 0.5 * gw) * sx / s_f, (gy + 0.5 * gh) * sy / s_f, max(1e-3, gw * sx / s_f), max(1e-3, gh * sy / s_f)]]], device=device)
            oe, _ = model.forward_grounding([cfpn[-1]], vf, vm, valid_hw56=hw56, boxes_cxcywh=ex_box, box_labels=torch.ones((1, 1), dtype=torch.long, device=device))
            _, _, pe_all, bxe_all = unpack_grounding_outputs(oe)
            ke = pe_all[0] > 0.30
            same_gt = [a["bbox"] for a in anns if a["category_id"] == a0["category_id"]]
            b_ex = boxes_lb_to_orig_xyxy(bxe_all[0, ke], nh, nw, h, w, img_size=model.img_size) if ke.any() else np.zeros((0, 4))
            ex_ious.append(float(boxes_xyxy_to_gt_ious(b_ex, same_gt).max()) if len(b_ex) > 0 else 0.0)

    lvis_dev = {}
    lvis_path = data_dir / "datasets" / "annotations" / "lvis_v1_val.json"
    if lvis_path.exists():
        lvis = json.loads(lvis_path.read_text())
        cat_lvis = {c["id"]: c for c in lvis["categories"]}
        rare_anns = defaultdict(lambda: defaultdict(list))
        for a in lvis["annotations"]:
            if cat_lvis[a["category_id"]].get("frequency") == "r":
                rare_anns[a["image_id"]][a["category_id"]].append(a["bbox"])
        rare_imgs = [im for im in lvis["images"] if rare_anns[im["id"]] and im.get("coco_url", "").split("/")[-1] not in test_500_files][:80]
        r_ious, r_hit50, r_pres = [], [], []
        for im in rare_imgs:
            fname = im.get("coco_url", "").split("/")[-1]
            try:
                rgb = reader.read_rgb(f"val2017/{fname}")
            except Exception:
                continue
            h, w = rgb.shape[:2]
            x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=model.img_size)
            x_s = x_s.unsqueeze(0).to(device)
            hw56 = [(max(1, round(nh / 16.0)), max(1, round(nw / 16.0)))]
            with torch.inference_mode(), _autocast(device, amp_dtype):
                cfpn, _, _ = model.encode_vision(x_s)
                cids = list(rare_anns[im["id"]].keys())[:2]
                names = [cat_lvis[c]["name"].replace("_", " ") for c in cids]
                lf, lm = model.text_encoder.forward_tokens(tokenizer(names, context_length=32).to(device))
                out, _ = model.forward_grounding([cfpn[-1]], lf, lm, valid_hw56=hw56)
                pres, _, probs, bx = unpack_grounding_outputs(out)
                for bi, cid in enumerate(cids):
                    k = probs[bi] > 0.25
                    b_k = boxes_lb_to_orig_xyxy(bx[bi, k], nh, nw, h, w, img_size=model.img_size) if k.any() else np.zeros((0, 4))
                    iou = float(boxes_xyxy_to_gt_ious(b_k, rare_anns[im["id"]][cid]).max()) if len(b_k) > 0 else 0.0
                    r_ious.append(iou)
                    r_hit50.append(1.0 if iou >= 0.5 else 0.0)
                    r_pres.append(float(pres[bi].item()))
        lvis_dev = {
            "n": len(r_ious),
            "rare_mIoU": round(float(np.mean(r_ious)) * 100.0, 2) if r_ious else 0.0,
            "rare_recall50": round(float(np.mean(r_hit50)) * 100.0, 2) if r_hit50 else 0.0,
            "rare_pres": round(float(np.mean(r_pres)), 3) if r_pres else 0.0,
        }

    saco_dev = {}
    if (saco_dir / "annotations" / "sa1b_dev_a.json").exists():
        saco_dev = eval_saco_split(
            model, tokenizer, saco_dir, "sa1b_dev", "sa1b", device, amp_dtype,
            eval_thresholds=(0.30, 0.35, 0.40, 0.45, 0.50), prompt_chunk=chunk_sz,
            box_mask_gate=box_mask_gate, box_mask_dilate=box_mask_dilate,
            box_mask_penalty=box_mask_penalty, mask_nms_iou=mask_nms_iou, rescore_pow=rescore_pow,
        )

    int_probe = eval_interactive_coco(model, coco_gt, reader, dev_ids, device, amp_dtype, max_instances=100)
    lat = bench_latency(model, tokenizer, device, amp_dtype, runs=15)
    meta = build_eval_metadata(model)

    dev_out: dict[str, Any] = {
        "backbone": model.backbone_name,
        "neck_variant": getattr(model, "neck_variant", "dual"),
        "img_size": model.img_size,
        "detr_layers": meta["detr_layers"],
        "text_encoder": meta["text_encoder"],
        "visual_prompt_override": meta["visual_prompt_override"],
        "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "coco_dev_100": {
            "pos_mIoU": round(float(np.mean(pos_ious)) * 100.0, 2) if pos_ious else 0.0,
            "pos_recall50": round(float(np.mean(pos_hit50)) * 100.0, 2) if pos_hit50 else 0.0,
            "pos_pres": round(float(np.mean(pos_pres)), 3) if pos_pres else 0.0,
            "neg_fp_rate35": round(float(np.mean(neg_fp35)) * 100.0, 2) if neg_fp35 else 0.0,
            "neg_pres": round(float(np.mean(neg_pres)), 3) if neg_pres else 0.0,
            "ranked_det_AP": run_coco_eval(coco_gt, det_ranked, "bbox", dev_ids),
            "ranked_seg_AP": run_coco_eval(coco_gt, seg_ranked, "segm", dev_ids),
            "ranked_seg_AP_rescored": run_coco_eval(coco_gt, seg_ranked_rescored, "segm", dev_ids),
            "exemplar_box_mIoU": round(float(np.mean(ex_ious)) * 100.0, 2) if ex_ious else 0.0,
        },
        "lvis_rare_dev": lvis_dev,
        "saco_sa1b_dev": saco_dev,
        "interactive_probe_dev": int_probe,
        "latency": lat,
    }
    if use_postproc or abs(float(rescore_pow) - 0.25) > 1e-9:
        dev_out["postproc"] = {
            "box_mask_gate": bool(box_mask_gate),
            "box_mask_dilate": float(box_mask_dilate),
            "box_mask_penalty": float(box_mask_penalty),
            "mask_nms_iou": float(mask_nms_iou),
            "rescore_pow": float(rescore_pow),
        }
    return dev_out


def run_full_eval(
    model: SAM3StudentModel,
    tokenizer,
    data_dir: Path,
    saco_dir: Path,
    device: str,
    amp_dtype: torch.dtype,
    ckpt_path: str = "",
    ckpt_meta: dict[str, Any] | None = None,
    num_coco_imgs: int = 500,
    num_interactive_imgs: int = 1000,
    saco_out_json: str | None = None,
    prompt_chunk: int | None = None,
    box_mask_gate: bool = False,
    box_mask_dilate: float = 0.10,
    box_mask_penalty: float = 4.0,
    mask_nms_iou: float = 0.0,
    rescore_pow: float = 0.25,
) -> dict[str, Any]:
    """Protocol-matched full benchmark suite across all 5 prompt modes + SA-Co/Gold."""
    t0 = time.perf_counter()
    chunk_sz = resolve_prompt_chunk(device, prompt_chunk)
    meta = build_eval_metadata(model, ckpt_meta)

    coco_gt = COCO(str(data_dir / "datasets" / "annotations" / "instances_val2017.json"))
    all_val_ids = sorted(coco_gt.getImgIds())
    img_ids_500 = all_val_ids[:num_coco_imgs]
    img_ids_int = all_val_ids[:num_interactive_imgs]
    reader = LazyZipReader(str(data_dir / "datasets" / "val2017.zip"))

    results: dict[str, Any] = {
        "model": "SAM3StudentModel",
        "backbone": model.backbone_name,
        "neck_variant": getattr(model, "neck_variant", "dual"),
        "ckpt": str(ckpt_path),
        "img_size": model.img_size,
        "detr_layers": meta["detr_layers"],
        "text_encoder": meta["text_encoder"],
        "visual_prompt_override": meta["visual_prompt_override"],
        "dynamic_multimask_via_stability": bool(getattr(model.mask_decoder, "dynamic_multimask_via_stability", False)),
        "prompt_chunk": chunk_sz,
        "num_coco_imgs": len(img_ids_500),
        "num_interactive_imgs": len(img_ids_int),
        "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
    }
    if bool(box_mask_gate) or (float(mask_nms_iou) > 0.0) or abs(float(rescore_pow) - 0.25) > 1e-9:
        results["postproc"] = {
            "box_mask_gate": bool(box_mask_gate),
            "box_mask_dilate": float(box_mask_dilate),
            "box_mask_penalty": float(box_mask_penalty),
            "mask_nms_iou": float(mask_nms_iou),
            "rescore_pow": float(rescore_pow),
        }

    results["interactive_coco"] = eval_interactive_coco(model, coco_gt, reader, img_ids_int, device, amp_dtype, max_instances=None)
    print("Interactive COCO:", results["interactive_coco"], flush=True)

    results["hqseg"] = eval_hqseg(model, data_dir, device, amp_dtype)
    print("HQSeg:", results["hqseg"], flush=True)

    results["coco_concept"] = eval_coco_concept(
        model, coco_gt, reader, img_ids_500, tokenizer, device, amp_dtype, prompt_chunk=chunk_sz,
        box_mask_gate=box_mask_gate, box_mask_dilate=box_mask_dilate,
        box_mask_penalty=box_mask_penalty, mask_nms_iou=mask_nms_iou, rescore_pow=rescore_pow,
    )
    print("COCO Concept & Exemplar:", results["coco_concept"], flush=True)

    results["lvis_v1_val2017_300img"] = eval_lvis_subset(
        model,
        data_dir,
        reader,
        tokenizer,
        device,
        amp_dtype,
        prompt_chunk=chunk_sz,
        box_mask_gate=box_mask_gate,
        box_mask_dilate=box_mask_dilate,
        box_mask_penalty=box_mask_penalty,
    )
    print("LVIS 300-img:", results["lvis_v1_val2017_300img"], flush=True)

    results["refcoco_val_500refs"] = eval_refcoco(
        model,
        data_dir,
        tokenizer,
        device,
        amp_dtype,
        prompt_chunk=chunk_sz,
        box_mask_gate=box_mask_gate,
        box_mask_dilate=box_mask_dilate,
        box_mask_penalty=box_mask_penalty,
    )
    print("RefCOCO 500-ref:", results["refcoco_val_500refs"], flush=True)

    results["latency"] = bench_latency(model, tokenizer, device, amp_dtype, runs=30)
    print("Latency:", results["latency"], flush=True)

    if (saco_dir / "annotations").exists():
        saco_out: dict[str, Any] = {}
        tau_star = 0.50
        dev_thrs = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
        if (saco_dir / "annotations" / "sa1b_dev_a.json").exists():
            dev_saco = eval_saco_split(
                model, tokenizer, saco_dir, "sa1b_dev", "sa1b", device, amp_dtype,
                score_cutoff=0.25, eval_thresholds=dev_thrs, prompt_chunk=chunk_sz,
                box_mask_gate=box_mask_gate, box_mask_dilate=box_mask_dilate,
                box_mask_penalty=box_mask_penalty, mask_nms_iou=mask_nms_iou, rescore_pow=rescore_pow,
            )
            best_k = max(dev_saco["by_threshold"].items(), key=lambda kv: kv[1]["cgF1"])[0]
            tau_star = float(best_k[1:])
            saco_out["sa1b_dev_calibration"] = {"selected_tau": tau_star, **dev_saco}
            print(f"SA-Co sa1b_dev selected tau*={tau_star:.2f}:", dev_saco["by_threshold"][best_k], flush=True)

        eval_thrs = (0.50,) if abs(tau_star - 0.50) < 1e-6 else (0.50, tau_star)
        score_cut = min(0.25, tau_star)
        for split_name, img_sub in (("sa1b_test", "sa1b"), ("attributes_test", "metaclip"), ("metaclip_test", "metaclip")):
            if (saco_dir / "annotations" / f"{split_name}_a.json").exists():
                saco_out[split_name] = eval_saco_split(
                    model, tokenizer, saco_dir, split_name, img_sub, device, amp_dtype,
                    score_cutoff=score_cut, eval_thresholds=eval_thrs, prompt_chunk=chunk_sz,
                    box_mask_gate=box_mask_gate, box_mask_dilate=box_mask_dilate,
                    box_mask_penalty=box_mask_penalty, mask_nms_iou=mask_nms_iou, rescore_pow=rescore_pow,
                )
                print(f"SA-Co {split_name}:", saco_out[split_name], flush=True)
        if saco_out:
            results["saco_gold"] = saco_out
            if saco_out_json:
                sp = Path(saco_out_json)
                sp.parent.mkdir(parents=True, exist_ok=True)
                sp.write_text(json.dumps(saco_out, indent=2) + "\n")

    results["eval_seconds"] = round(time.perf_counter() - t0, 1)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=("dev", "full"), default="dev")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--tag", type=str, default="student")
    parser.add_argument("--data_dir", type=str, default=AUTO_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=AUTO_REPOS_DIR)
    parser.add_argument("--saco_dir", type=str, default=os.path.join(AUTO_DATA_DIR, "datasets/saco_gold"))
    parser.add_argument("--override_padding_mask", type=str, choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--override_stability", type=str, choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--override_enc_layers", type=int, default=0, help="Override DETR encoder layer count N (0 keeps checkpoint num_enc_layers)")
    parser.add_argument("--override_dec_layers", type=int, default=0, help="Override DETR decoder layer count N (0 keeps checkpoint num_dec_layers)")
    parser.add_argument("--swap_text_ckpt", type=str, default="", help="Standalone SVD text tower checkpoint to swap into model.text_encoder")
    parser.add_argument("--visual_embed_from_ckpt", type=str, default="", help="Checkpoint to load ck['visual_prompt_embed'] or encode 'visual' into model._visual_prompt_override")
    parser.add_argument("--prompt_chunk", type=int, default=None, help="Prompts per DETR forward (default: 40 on CUDA, 16 on MPS/CPU)")
    parser.add_argument("--box_mask_gate", action="store_true", default=False, help="Softly attenuate mask logits outside dilated predicted boxes")
    parser.add_argument("--box_mask_dilate", type=float, default=0.10, help="Relative box dilation fraction per side for --box_mask_gate")
    parser.add_argument("--box_mask_penalty", type=float, default=4.0, help="Logit penalty subtracted outside dilated box when --box_mask_gate is enabled")
    parser.add_argument("--mask_nms_iou", type=float, default=0.0, help="Class-wise duplicate mask/box NMS IoU threshold (0.0 disables NMS)")
    parser.add_argument("--rescore_pow", type=float, default=0.25, help="Power alpha for score * sigmoid(mean_fg_logit)^alpha rescoring")
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--saco_out_json", type=str, default="")
    parser.add_argument("--num_coco_imgs", type=int, default=500)
    parser.add_argument("--num_interactive_imgs", type=int, default=1000)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    data_dir = Path(args.data_dir)
    os.environ["HF_HOME"] = str(data_dir / "checkpoints" / "openclip_cache")
    ensure_repo_paths(args.repos_dir)
    reset_leaked_cuda_autocast()

    device, amp_dtype = resolve_device_and_amp()
    prompt_chunk = resolve_prompt_chunk(device, args.prompt_chunk)
    tokenizer = build_sam3_tokenizer(args.repos_dir)
    model, ck = load_student_model(args.ckpt, repos_dir=args.repos_dir, device=device, eval_mode=True)
    if ck.get("visual_prompt_embed") is not None and getattr(model, "_visual_prompt_override", None) is None:
        model._visual_prompt_override = (
            torch.as_tensor(ck["visual_prompt_embed"], dtype=torch.float32, device=device).detach().clone().reshape(3, 1, 256)
        )
    if args.override_padding_mask != "auto":
        model.use_padding_mask = (args.override_padding_mask == "on")
    apply_stability_override(model, ck, args.override_stability)
    apply_encoder_layers_override(model, args.override_enc_layers)
    apply_decoder_layers_override(model, args.override_dec_layers)
    if args.swap_text_ckpt:
        apply_text_ckpt_swap(model, args.swap_text_ckpt, device=device)
    if args.visual_embed_from_ckpt:
        apply_visual_embed_from_ckpt(model, args.visual_embed_from_ckpt, device=device)

    if args.mode == "dev":
        entry = run_dev_eval(
            model,
            tokenizer,
            data_dir,
            Path(args.saco_dir),
            device,
            amp_dtype,
            prompt_chunk=prompt_chunk,
            box_mask_gate=args.box_mask_gate,
            box_mask_dilate=args.box_mask_dilate,
            box_mask_penalty=args.box_mask_penalty,
            mask_nms_iou=args.mask_nms_iou,
            rescore_pow=args.rescore_pow,
        )
    else:
        entry = run_full_eval(
            model,
            tokenizer,
            data_dir,
            Path(args.saco_dir),
            device,
            amp_dtype,
            ckpt_path=args.ckpt,
            ckpt_meta=ck,
            num_coco_imgs=args.num_coco_imgs,
            num_interactive_imgs=args.num_interactive_imgs,
            saco_out_json=args.saco_out_json or None,
            prompt_chunk=prompt_chunk,
            box_mask_gate=args.box_mask_gate,
            box_mask_dilate=args.box_mask_dilate,
            box_mask_penalty=args.box_mask_penalty,
            mask_nms_iou=args.mask_nms_iou,
            rescore_pow=args.rescore_pow,
        )
    entry["ckpt"] = args.ckpt
    entry["detr_layers"] = f"{model.num_enc_layers}E/{model.num_dec_layers}D"
    entry["visual_prompt_override"] = bool(getattr(model, "_visual_prompt_override", None) is not None)
    if args.override_enc_layers > 0:
        entry["override_enc_layers"] = int(args.override_enc_layers)
    if args.override_dec_layers > 0:
        entry["override_dec_layers"] = int(args.override_dec_layers)
    if args.swap_text_ckpt:
        entry["swap_text_ckpt"] = str(args.swap_text_ckpt)
    if args.visual_embed_from_ckpt:
        entry["visual_embed_from_ckpt"] = str(args.visual_embed_from_ckpt)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "dev":
        existing = json.loads(out_p.read_text()) if out_p.exists() else {}
        existing[args.tag] = entry
        out_p.write_text(json.dumps(existing, indent=2) + "\n")
    else:
        out_p.write_text(json.dumps(entry, indent=2) + "\n")
    print(f"=== [{args.mode}] {args.tag} ===", flush=True)
    print(json.dumps(entry, indent=2), flush=True)


if __name__ == "__main__":
    main()
